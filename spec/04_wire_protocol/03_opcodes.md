# 04.03 Opcodes

The opcode is a big-endian `u16` in the frame header (bytes 5–6). The high byte is a **namespace** (`0x00` substrate primitives — connection management, cognitive ops, txn, subscribe, admin; `0x01` typed-graph operations — schema, entity, statement, relation, query, extraction admin; `0x02–0xFF` reserved). Within a namespace the low byte's high bit selects direction: low byte `< 0x80` is server-bound (C → S); low byte `≥ 0x80` is client-bound (S → C).

> The opcode is a `u16` and `flags` is a `u8` (see [`02_wire_format.md`](02_wire_format.md) §1). Substrate opcodes use the low byte; `ENCODE_REQ` is `0x0020`. Typed-graph opcodes use the `0x01xx` namespace; `ENTITY_CREATE` is `0x0130`. The wire version is documented in §"Versioning" below.

## 1. The complete table

### 1.1 Connection management

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0001 | `HELLO` | C → S | Initial frame; client identity and supported versions |
| 0x0081 | `WELCOME` | S → C | Reply to HELLO; server identity, negotiated version, connection_id, server features |
| 0x0002 | `AUTH` | C → S | Authentication credentials |
| 0x0082 | `AUTH_OK` | S → C | Authentication success; binds the connection to a `(namespace, space_id)` and returns its permissions |
| 0x0010 | `PING` | C → S | Keepalive |
| 0x0090 | `PONG` | S → C | Response to PING |
| 0x0091 | `SERVER_PING` | S → C | Server-initiated keepalive |
| 0x0011 | `CLIENT_PONG` | C → S | Response to SERVER_PING |
| 0x001F | `BYE` | bidirectional | Graceful close |

### 1.2 Operations

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0020 | `ENCODE_REQ` | C → S | Encode a memory |
| 0x00A0 | `ENCODE_RESP` | S → C | Encode result (memory_id) |
| 0x0021 | `RECALL_REQ` | C → S | Recall memories matching a cue |
| 0x00A1 | `RECALL_RESP` | S → C | Recall result — one frame carrying the whole answer set, with EOS |
| 0x0022 | `PLAN_REQ` | C → S | Plan from start to goal |
| 0x00A2 | `PLAN_RESP` | S → C | Plan result (streaming; one frame per scored path plus a terminal frame) |
| 0x0023 | `REASON_REQ` | C → S | Reason about an observation |
| 0x00A3 | `REASON_RESP` | S → C | Reason result (streaming; one frame per inference step) |
| 0x0024 | `FORGET_REQ` | C → S | Forget a memory |
| 0x00A4 | `FORGET_RESP` | S → C | Forget result (acknowledgment) |
| 0x0025 | `LINK_REQ` | C → S | Create an edge between two memories |
| 0x00A5 | `LINK_RESP` | S → C | Link acknowledgment |
| 0x0026 | `UNLINK_REQ` | C → S | Remove an edge between two memories |
| 0x00A6 | `UNLINK_RESP` | S → C | Unlink acknowledgment |
| 0x0027 | `MEMORY_LIST_REQ` | C → S | Paginated enumeration of the caller's memories (non-ranked) |
| 0x00A7 | `MEMORY_LIST_RESP` | S → C | Enumeration page + keyset cursor |
| 0x0028 | `MEMORY_INSPECT_REQ` | C → S | Fetch one memory's durable write-artifact bundle |
| 0x00A8 | `MEMORY_INSPECT_RESP` | S → C | Text + per-stage artifact bundle (vector, record, keywords, HyPE, graph) |
| 0x002A | `ENCODE_VECTOR_DIRECT_REQ` | C → S | Power-user encode with pre-supplied vector |
| 0x00AA | `ENCODE_VECTOR_DIRECT_RESP` | S → C | (Same response shape as ENCODE_RESP) |

### 1.3 Subscription

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0030 | `SUBSCRIBE_REQ` | C → S | Subscribe to memory events |
| 0x00B0 | `SUBSCRIBE_EVENT` | S → C | Push event matching subscription |
| 0x0031 | `UNSUBSCRIBE_REQ` | C → S | Stop a subscription |
| 0x00B1 | `UNSUBSCRIBE_RESP` | S → C | Acknowledgment |

### 1.3a Capability introspection

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0032 | `GET_CAPABILITIES_REQ` | C → S | Query the shard's enabled features (rerank, extractor tiers, schema namespaces, vector dim) |
| 0x00B2 | `GET_CAPABILITIES_RESP` | S → C | Capability descriptor |

`GET_CAPABILITIES` is available to every authenticated client — not admin-only. Clients call it after `WELCOME` to avoid issuing requests the shard can't serve (e.g. `request.rerank = true` against a shard with `rerank.enabled = false`). The response carries explicit booleans per capability plus the set of currently-active schema namespaces; there is no "feature flag" fallback — capabilities that are disabled by config or unavailable on this shard are surfaced concretely.

### 1.4 Transactions

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0040 | `TXN_BEGIN` | C → S | Begin transaction |
| 0x00C0 | `TXN_BEGIN_RESP` | S → C | Confirm transaction id |
| 0x0041 | `TXN_COMMIT` | C → S | Commit transaction |
| 0x00C1 | `TXN_COMMIT_RESP` | S → C | Confirm commit |
| 0x0042 | `TXN_ABORT` | C → S | Abort transaction |
| 0x00C2 | `TXN_ABORT_RESP` | S → C | Confirm abort |

### 1.5 Stream control

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0050 | `CANCEL_STREAM` | C → S | Cancel an in-flight stream |
| 0x00D0 | `CANCEL_STREAM_ACK` | S → C | Acknowledge cancellation |

### 1.6 Admin operations

**Read this table as a numbering record, not as a menu.** The operator control
plane is the HTTP admin listener; these numbers are kept so the admin range
never has to be renumbered, and the dispatcher refuses all of them with
*"admin operations are served over the HTTP admin listener, not the wire
protocol"*. That is a permanent rejection, not a `NotYetImplemented`: the
plane is wrong, not the version. The one admin op that IS dispatched —
`ADMIN_LIST_PENDING_CONTRADICTIONS`, 0x0178 — sits with the typed-graph family
in §2.6, because it is a genuine per-shard read.

The `Status` column says which of three things a number is:

- **rejected** — request and response bodies exist, the opcode decodes, and
  the dispatcher refuses it, naming the route that serves it instead.
- **number only** — no request or response body is defined and there is no
  dispatch arm. A frame carrying one decodes its header and is then refused.
- **dispatched** — a live wire op (none in this section; see §1.7).

| Opcode | Name | Direction | Purpose | Status |
|---|---|---|---|---|
| 0x0060 | `ADMIN_STATS_REQ` | C → S | Request stats | rejected — `GET /metrics`, `GET /v1/diagnostics/debug-snapshot?shard=N` |
| 0x00E0 | `ADMIN_STATS_RESP` | S → C | Stats response | rejected |
| 0x0061 | `ADMIN_SNAPSHOT_REQ` | C → S | Take a snapshot | rejected — `POST /v1/snapshots` |
| 0x00E1 | `ADMIN_SNAPSHOT_RESP` | S → C | Snapshot result | rejected |
| 0x0062 | `ADMIN_RESTORE_REQ` | C → S | Restore from snapshot | rejected — `POST /v1/snapshots/{id}/restore` |
| 0x00E2 | `ADMIN_RESTORE_RESP` | S → C | Restore result | rejected |
| 0x0063 | `ADMIN_INTEGRITY_CHECK_REQ` | C → S | Run integrity check | rejected — no standalone route; integrity is verified inside snapshot restore |
| 0x00E3 | `ADMIN_INTEGRITY_CHECK_RESP` | S → C | Integrity result | rejected |
| 0x0064 | `ADMIN_MIGRATE_EMBEDDINGS_REQ` | C → S | Re-embed all memories | rejected — embedding migration is unbuilt ([07.06](../07_embedding/06_migration.md)) |
| 0x00E4 | `ADMIN_MIGRATE_EMBEDDINGS_RESP` | S → C | Migration progress (streaming) | rejected |
| 0x0065 | `ADMIN_CREATE_SESSION_REQ` | C → S | Create a named session with metadata | rejected — `SESSION_CREATE` (§1.6a) is the live op |
| 0x00E5 | `ADMIN_CREATE_SESSION_RESP` | S → C | Session creation ack | rejected |
| 0x0066 | `ADMIN_RENAME_SESSION_REQ` | C → S | Rename a session | rejected — nothing renames a session on either plane |
| 0x00E6 | `ADMIN_RENAME_SESSION_RESP` | S → C | Rename ack | rejected |
| 0x0067 | `ADMIN_MOVE_MEMORY_REQ` | C → S | Move a memory between sessions | rejected — unimplemented anywhere |
| 0x00E7 | `ADMIN_MOVE_MEMORY_RESP` | S → C | Move ack | rejected |
| 0x0068 | `ADMIN_RECLASSIFY_REQ` | C → S | Change a memory's kind | rejected — nearest live path is `POST /v1/extract/backfill` |
| 0x00E8 | `ADMIN_RECLASSIFY_RESP` | S → C | Reclassify ack | rejected |
| 0x0069 | `ADMIN_LIST_TOMBSTONED_REQ` | C → S | List tombstoned memories (debug) | rejected — `MEMORY_LIST`'s `include_tombstoned` is honoured at the row level, but the timeline index holds no tombstoned rows to surface |
| 0x00E9 | `ADMIN_LIST_TOMBSTONED_RESP` | S → C | List response (streaming) | rejected |
| 0x006A | `ADMIN_TOKENIZE_REQ` | C → S | Tokenize text for inspection | number only |
| 0x00EA | `ADMIN_TOKENIZE_RESP` | S → C | Tokenizer output | number only |
| 0x006B | `ADMIN_REGISTER_MODEL_REQ` | C → S | Register an additional embedding-model fingerprint | number only |
| 0x00EB | `ADMIN_REGISTER_MODEL_RESP` | S → C | Registration ack | number only |
| 0x006C | `ADMIN_ABORT_MIGRATION_REQ` | C → S | Abort an in-progress embedding migration | number only |
| 0x00EC | `ADMIN_ABORT_MIGRATION_RESP` | S → C | Abort ack | number only |
| 0x006D | `ADMIN_RETIRE_FINGERPRINT_REQ` | C → S | Retire a model fingerprint after a completed migration | number only |
| 0x00ED | `ADMIN_RETIRE_FINGERPRINT_RESP` | S → C | Retire ack | number only |
| 0x006E | `ADMIN_BACKFILL_REQ` | C → S | Submit a backfill run (re-run extractors over a memory range) | rejected — `POST /v1/backfill`, which returns the run id |
| 0x00EE | `ADMIN_BACKFILL_RESP` | S → C | Backfill submission ack (id + initial progress) | rejected — `GET /v1/backfill` |
| 0x006F | `ADMIN_BACKFILL_CANCEL_REQ` | C → S | Cancel an in-flight backfill run by id | rejected — `DELETE /v1/backfill/{id}` |
| 0x00EF | `ADMIN_BACKFILL_CANCEL_RESP` | S → C | Cancel ack (final progress snapshot) | rejected |

The backfill pair is worth singling out, because it is the one admin family
with a live per-shard worker behind it: the HTTP routes reach the same
resumable `BackfillWorker` handle through the shard's message loop. The wire
opcodes are refused all the same — the control plane is the listener, not the
protocol.

The admin plane's full route table is
[05.06 Admin operations](../05_operations/06_admin.md).

### 1.6a Space & session registry

Non-admin registry ops, scoped to the caller's `(namespace, space)` and `act_as`-aware. Allocated from the `0x70–0x75` / `0xF0–0xF5` low-byte range.

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0070 | `SPACE_CREATE_REQ` | C → S | Provision the caller's effective space explicitly (idempotent) |
| 0x00F0 | `SPACE_CREATE_RESP` | S → C | Space row (echoes the space string, `created` flag, counts) |
| 0x0071 | `SPACE_LIST_REQ` | C → S | List the caller's namespace's spaces |
| 0x00F1 | `SPACE_LIST_RESP` | S → C | Space rows + `cross_shard_complete` |
| 0x0072 | `SPACE_DELETE_REQ` | C → S | GDPR erasure of the caller's effective space |
| 0x00F2 | `SPACE_DELETE_RESP` | S → C | Delete ack (`existed`, `memories_forgotten`) |
| 0x0073 | `SESSION_CREATE_REQ` | C → S | Provision a session under the effective space (idempotent) |
| 0x00F3 | `SESSION_CREATE_RESP` | S → C | Session row |
| 0x0074 | `SESSION_LIST_REQ` | C → S | List one space's sessions, newest-first by `last_active` |
| 0x00F4 | `SESSION_LIST_RESP` | S → C | Session rows |
| 0x0075 | `SESSION_DELETE_REQ` | C → S | Remove a session's memories + graph rows (soft by default) |
| 0x00F5 | `SESSION_DELETE_RESP` | S → C | Delete ack (`existed`, `memories_forgotten`) |

These are the **tenant-facing** registry. `ADMIN_CREATE_SESSION` / `ADMIN_RENAME_SESSION` (§1.6) are a separate, admin-gated operator surface that names sessions and is not `act_as`-aware. Spaces and sessions are also created lazily by the first write that names one, so an explicit create is for provisioning metadata ahead of time, not a precondition for writing.

### 1.6b Tenant LLM provider credentials

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x0076 | `LLM_CREDENTIAL_PUT_REQ` | C → S | Register (or replace) this namespace's provider key |
| 0x00F6 | `LLM_CREDENTIAL_PUT_RESP` | S → C | Provider, model, display fingerprint, `replaced` flag |
| 0x0077 | `LLM_CREDENTIAL_GET_REQ` | C → S | What this namespace has installed |
| 0x00F7 | `LLM_CREDENTIAL_GET_RESP` | S → C | A credential view, or absent when none is registered |
| 0x0078 | `LLM_CREDENTIAL_DELETE_REQ` | C → S | Revoke this namespace's key |
| 0x00F8 | `LLM_CREDENTIAL_DELETE_RESP` | S → C | Revoke ack (`existed`) |
| 0x0079 | `LLM_CREDENTIAL_VERIFY_REQ` | C → S | Exercise the registered key against its provider |
| 0x00F9 | `LLM_CREDENTIAL_VERIFY_RESP` | S → C | An outcome, with the provider's own reason on a failure |

**Why these are substrate ops and not typed-graph ops.** A namespace registers
a provider key on a fresh deployment, before any schema has been declared. The
typed-graph namespace (`0x01xx`) activates when a schema is uploaded, so a
credential op placed there would be documented as unavailable in exactly the
state it is first needed. They sit with spaces and sessions because they are
tenant configuration.

**Permission.** All four require `LLM_CREDENTIAL` (bit 7), which is
deliberately neither `ADMIN` nor part of the write bundle: a tenant running
their own extraction budget should not need operator powers, and a key that
can store a memory must not also be able to replace the key that pays for
processing it. The bit is **not delegable**, so an `act_as` request can never
register a credential.

**Transport.** `LLM_CREDENTIAL_PUT` is the only frame in the protocol that
carries a plaintext provider key, and it is refused unless the connection is
TLS, mTLS, or a loopback peer. Sealing covers the key at rest; refusing the
request is what covers it in flight. The reads are not gated this way — they
return a provider, a model and a display fingerprint, and nothing a key can be
rebuilt from.

### 1.6c Tenant embedding credentials

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x007A | `EMBED_CREDENTIAL_PUT_REQ` | C → S | Register (or replace) this namespace's embedding key |
| 0x00FA | `EMBED_CREDENTIAL_PUT_RESP` | S → C | Provider, model, vector space, display fingerprint, `replaced` flag |
| 0x007B | `EMBED_CREDENTIAL_GET_REQ` | C → S | What this namespace resolves |
| 0x00FB | `EMBED_CREDENTIAL_GET_RESP` | S → C | A credential view, or absent when none is registered |
| 0x007C | `EMBED_CREDENTIAL_DELETE_REQ` | C → S | Revoke this namespace's embedding key |
| 0x00FC | `EMBED_CREDENTIAL_DELETE_RESP` | S → C | Revoke ack (`existed`) |

**A tenant brings a key, never a model.** `EMBED_CREDENTIAL_PUT_REQ` carries a
provider name and a key, and no model or dimension field. The provider names
an entry in the operator's embedding-provider registry, and that entry fixes
the endpoint, the model, the width and the vector space. A shard's HNSW
indexes hold vectors from exactly one embedding model — the arena binds one
embedding-model fingerprint and the writer refuses any other — while a shard
hosts many tenants, so two tenants embedding with different models would build
index edges out of cross-model distances. Registration is refused unless the
named provider's vector space is the one this shard is bound to, and the
refusal names both.

**Permission.** These require the same `LLM_CREDENTIAL` bit (bit 7) as §1.6b
and are likewise not delegable: a key that can store a memory must not also be
able to replace the key that pays for embedding it.

**Transport.** `EMBED_CREDENTIAL_PUT` carries a plaintext provider key and is
refused unless the connection is TLS, mTLS, or a loopback peer, exactly as
§1.6b. The reads return a provider, a model, a vector space and a display
fingerprint, and nothing a key can be rebuilt from.

**Scope.** Each request carries a `scope` selector (`Namespace` = 0, `Space` =
1), always encoded. `Space` is accepted by the storage layer but **refused at
the op** while derivation resolves credentials at the namespace: a space-scoped
key would never be used, and accepting one would leave a tenant with a
credential that silently does nothing.

### 1.7 Errors

| Opcode | Name | Direction | Purpose |
|---|---|---|---|
| 0x00FF | `ERROR` | bidirectional | Error frame; can be sent in response to any operation |

The error frame is a single opcode that carries an error code and details. See [`07_error_handling.md`](07_error_handling.md).

## 2. Typed-graph opcodes (`0x01xx` namespace)

All typed-graph opcodes live in the `0x01xx` namespace. Within `0x01xx`, low-byte ranges are partitioned by operation family:

```
0x0100–0x010F   reserved
0x0110–0x011F   reserved future
0x0120–0x012F   schema operations
0x0130–0x013F   entity operations
0x0140–0x014F   statement operations
0x0150–0x015F   relation operations
0x0160–0x016F   query introspection + procedural materialization
0x0170–0x017F   admin operations (extraction + index maintenance)
0x0180–0x018F   reserved future
```

The low byte's high bit selects direction within this namespace, mirroring the substrate convention. For example, `ENTITY_CREATE` is `0x0130` (request) and its response `ENTITY_CREATE_RESP` is `0x01B0`.

### 2.1 Schema operations (0x0120–0x012F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0120 | `SCHEMA_UPLOAD` | schema document (text) | schema_version, validation_errors. Additive-merge: classifies each declared item as Insert / Idempotent / Conflict against the current namespace; one conflict aborts the whole upload. See [`../03_schema/05_versioning.md`](../03_schema/05_versioning.md) §1a. |
| 0x0121 | `SCHEMA_GET` | version_id (latest if 0) | schema document |
| 0x0122 | `SCHEMA_LIST` | (none) | list of versions with timestamps |
| 0x0123 | `SCHEMA_VALIDATE` | schema document | validation_errors (without commit) |
| 0x0124 | `EXTRACTOR_LIST` | (none) | active extractors (read-only introspection) |
| 0x0125 | `SCHEMA_DROP` | target_kind (0 = predicate, 1 = relation_type) + target_name + `force` | namespace, schema_version, target_kind, target_name, dropped, live_rows, validation_errors |
| 0x0127 | `SCHEMA_REPLACE` | schema document + `force_drop_existing: true` | namespace, schema_version, dropped_count, validation_errors |

`SCHEMA_REPLACE` (request `0x0127`, response `0x01A7`) is the destructive counterpart to the additive-merge `SCHEMA_UPLOAD`. It tombstones every schema-declared predicate, relation_type, and extractor row in the target namespace and re-runs the apply path against a clean slate inside a single redb wtxn. Entity types are **not** dropped (they have no drop path; see [`../03_schema/05_versioning.md`](../03_schema/05_versioning.md) §1c). Admin-only; the handler rejects the call unless `force_drop_existing` is exactly `true`. See [`../03_schema/05_versioning.md`](../03_schema/05_versioning.md) §9.

`SCHEMA_DROP` (request `0x0125`, response `0x01A5`) is the *targeted* narrowing: it removes one declared predicate or relation_type from a namespace and re-versions the narrowed document, versus `SCHEMA_REPLACE`, which wipes the whole namespace. Entity types have no drop path and are never removed. An in-use safety gate rejects the drop (`Conflict`) when live (non-tombstoned) rows are still keyed on the target unless `force` is set. Re-dropping an already-absent target is a lenient no-op success (`dropped = false`, version unchanged), matching FORGET's idempotency. Admin-only. Like `SCHEMA_UPLOAD` / `SCHEMA_REPLACE`, it flows through the unified `submit(Write)` path so the mutation is WAL-durable and replayed on recovery (see [`../08_storage/02_wal.md`](../08_storage/02_wal.md) §21). See [`../03_schema/05_versioning.md`](../03_schema/05_versioning.md) §9a.

### 2.2 Entity operations (0x0130–0x013F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0130 | `ENTITY_CREATE` | type, canonical_name, attributes | EntityId |
| 0x0131 | `ENTITY_GET` | EntityId | Entity record |
| 0x0132 | `ENTITY_UPDATE` | EntityId, attribute_deltas | confirmation |
| 0x0133 | `ENTITY_RENAME` | EntityId, new_name, move_to_alias | confirmation |
| 0x0134 | `ENTITY_MERGE` | survivor, merged, confidence | merge audit_id |
| 0x0135 | `ENTITY_UNMERGE` | merged_entity | restored EntityId |
| 0x0136 | `ENTITY_RESOLVE` | candidate_name, session, hint | ResolutionOutcome |
| 0x0137 | `ENTITY_LIST` | filter (type, name_prefix, mention_count_min) | EntityIds |
| 0x0138 | `ENTITY_TOMBSTONE` | EntityId, reason | confirmation |
| 0x0139 | `ENTITY_TYPE_LIST` | (none beyond `act_as`) | the entity-type registry rows a caller may name: `entity_type_id` + `<ns>:<Name>` qname per row, plus a total (resp `0x01B9`) |

### 2.3 Statement operations (0x0140–0x014F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0140 | `STATEMENT_CREATE` | kind, subject, predicate, object, evidence, confidence | StatementId |
| 0x0141 | `STATEMENT_GET` | StatementId | Statement record |
| 0x0142 | `STATEMENT_SUPERSEDE` | old_id, new_statement | new StatementId |
| 0x0143 | `STATEMENT_TOMBSTONE` | StatementId, reason | confirmation |
| 0x0144 | `STATEMENT_RETRACT` | StatementId | confirmation |
| 0x0145 | `STATEMENT_HISTORY` | StatementId or chain_root, limit, cursor | page of versions + next_cursor (keyset) |
| 0x0146 | `STATEMENT_LIST` | filter (subject, predicate, kind, time, confidence) | StatementIds |

### 2.4 Relation operations (0x0150–0x015F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0150 | `RELATION_CREATE` | type, from, to, properties, evidence | RelationId |
| 0x0151 | `RELATION_GET` | RelationId | Relation record |
| 0x0152 | `RELATION_SUPERSEDE` | old_id, new_relation | new RelationId |
| 0x0153 | `RELATION_TOMBSTONE` | RelationId, reason | confirmation |
| 0x0154 | `RELATION_LIST_FROM` | EntityId, type_filter, time_filter | RelationIds |
| 0x0155 | `RELATION_LIST_TO` | EntityId, type_filter, time_filter | RelationIds |
| 0x0156 | `RELATION_TRAVERSE` | start, types, depth, direction | path/subgraph |

### 2.5 Query introspection operations (0x0160–0x016F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0161 | `QUERY_EXPLAIN` | QueryRequest | QueryPlan (no execution) |
| 0x0162 | `QUERY_TRACE` | QueryRequest | QueryResult + per-retriever debug |
| 0x0163 | `GRAPH_FETCH` | cursor, layer toggles, page size | Typed-graph nodes + edges page + keyset cursor (resp `0x01E3`) |
| 0x0164 | `MATERIALIZE_PROCEDURAL` | space_id, session_filter, top_k, min_confidence, categories | ProceduralBlock (rendered system prompt) + the statement ids it was rendered from (resp `0x01E4`) |

`GRAPH_FETCH` (`0x0163` / resp `0x01E3`) is a paginated export of the caller's
whole `(namespace, space)` typed graph as a node/edge set — the read that
backs a graph-explorer UI. It is not `RECALL`: no cue, no ranking. It paginates
over the subject-anchored statement index (the one typed-graph index that is
`(namespace, space)`-prefixed) and derives the entity set from traversal, so a
fully-isolated entity (never a statement subject/object and with no relation to
a statemented entity) does not surface. Nodes are entities (always), plus
value-object statement nodes when `include_statements` and source-memory nodes
when `include_memories`; edges are `Relation` (entity↔entity, relations table),
`Fact` (entity↔entity, from an entity-object statement), `HasStatement`
(entity→value statement), and `Mentions` (memory→entity). With
`include_memory_edges`, the cognitive edge kinds (`Caused`, `FollowedBy`,
`DerivedFrom`, `SimilarTo`, `Contradicts`, `Supports`, `References`, `PartOf`)
are carried in the same edge vocabulary, so one export covers both layers.
An entity reached only through a statement is still emitted as a node even
when no statement *names* it — otherwise the edge that references it would
dangle. The cursor is opaque
and signed over the layer toggles; the response contract is **completeness, not
disjointness** — every node/edge appears in ≥1 page and may repeat across
pages, each carrying a stable 16-byte id for client-side dedup.

There is **no client-facing bulk-query verb.** `RECALL` (`0x0021`) is the sole
primary read; it returns the answer as a membership shape (Single / Many /
None), not a ranked candidate list. `QUERY_EXPLAIN` and `QUERY_TRACE` are the
**operator debug/introspection surface** over the same shared retrieval engine:
EXPLAIN renders the plan without executing, TRACE executes and returns the
per-retriever candidate breakdown for diagnosing "why did the engine rank it
this way." They accept the internal `QueryRequest` (retriever selection, fusion
overrides, filters) precisely because they are a debugging tool, not the agent
read path. Structured typed-graph lookup ("list every statement with predicate
X on entity Y") is served by the LIST ops (`STATEMENT_LIST`, `RELATION_LIST_*`,
`ENTITY_RESOLVE` / `ENTITY_LIST`), not a fused ranked list.

`MATERIALIZE_PROCEDURAL` (`0x0164` request, `0x01E4` response) renders the space's procedural-memory predicates (`brain:behavior_*` — see [`../03_schema/06_system_schema.md`](../03_schema/06_system_schema.md)) into a single system-prompt block the agent can re-inject at conversation start. The response carries the `statement_ids` it was rendered from, so every line traces back to a stored statement. Semantically a read-only structured query under the hood; conceptually a memory primitive because the agent treats the materialised block as a separate handle.

The substrate `RECALL` opcode (`0x0021`) is the primary vector recall. The pipeline (semantic + lexical + memory-edge graph fused by RRF) is the **only** `RECALL` path; every shard runs it on every request. The response always carries `contributing_retrievers` and `fused_score`. Declaring a user schema does not toggle a different retrieval path — it makes typed entity-anchored graph traversal and predicate-vocabulary checking available to callers, and lets extracted typed rows persist; the fan-out, fusion, and filter chain are the same shape regardless.

### 2.6 Admin operations (0x0170–0x017F)

| Opcode | Name | Body | Response |
|---|---|---|---|
| 0x0170 | `ADMIN_LIST_MERGE_PROPOSALS` | limit | the caller's Pending entity-merge proposals |
| 0x0171 | `ADMIN_APPROVE_MERGE` | proposal_id, request_id | proposal_id, merge audit_id |
| 0x0172 | `ADMIN_REJECT_MERGE` | proposal_id, request_id | proposal_id |
| 0x0178 | `ADMIN_LIST_PENDING_CONTRADICTIONS` | limit | list of open Fact-vs-Fact contradictions |

Responses live at `0x01F0–0x01FF`: `0x01F0`, `0x01F1`, `0x01F2` and `0x01F8` respectively.

**These four are the `ADMIN_*` opcodes the dispatcher serves.** Each requires
the `ADMIN` permission bit like the rest of the family, but unlike the
substrate admin numbers in §1.6 none of them is an operational command: the
merge-review trio decides rows in this shard's own entity-ambiguity queue and
the contradiction listing reads this shard's own audit, so they belong on the
plane the shard answers. Everything operational — snapshots, rebuilds,
backfill control, key provisioning — is HTTP.

`0x0173`–`0x0177` are **unallocated**. Backfill is not among them: it is a substrate admin op at `0x006E` / `0x006F` (§1.6), where it is implemented with a scope selector, extractor-id list, dry-run flag and a cancel verb — see [`05_frame_layouts.md`](05_frame_layouts.md) §35.

### 2.7 SUBSCRIBE event types (typed graph)

The SUBSCRIBE primitive (§1.3) carries event types for the typed graph:

- `ENTITY_CREATED` (16), `ENTITY_UPDATED` (17), `ENTITY_RENAMED` (18), `ENTITY_MERGED` (19), `ENTITY_UNMERGED` (20), `ENTITY_TOMBSTONED` (21)
- `STATEMENT_CREATED` (22), `STATEMENT_SUPERSEDED` (23), `STATEMENT_TOMBSTONED` (24)
- `RELATION_CREATED` (25), `RELATION_SUPERSEDED` (26), `RELATION_TOMBSTONED` (30)
- `SCHEMA_UPDATED` (29, with from_version / to_version / backward_compatible)
- `STAGE_COMPLETED` (27) — one async write-derivation stage finished; see [`05_frame_layouts.md`](05_frame_layouts.md) §43.2
- `EDGE_ADDED` (31), `EDGE_REMOVED` (32), `EDGE_SUPERSEDED` (33) — the unified edge change feed; see §43.3 there

There is no `EXTRACTION_COMPLETED` / `EXTRACTION_FAILED` pair. Extraction reports through `STAGE_COMPLETED` with `stage_kind = Extractor`, whose `stage_outcome` separates *ran and produced nothing* (`Empty`) from *could not run* (`Failed`) — a distinction two boolean event types could not carry.

Discriminants are explicit and stable; `28` is unassigned and `RELATION_TOMBSTONED` sits at `30` because both were appended after the earlier variants shipped. Subscribers filter by event type, entity_id, predicate, etc. Event-payload schemas and emission semantics are part of the streaming surface defined in [`06_streaming.md`](06_streaming.md).

### 2.8 Schema as a per-type gate

The server operates the same pipeline whether or not a user namespace has been uploaded. Every shard ships with the seeded `brain:` system namespace, so there is always at least one schema active.

What user declarations control is **per-type acceptance** on explicit typed-graph writes:

- `ENTITY_CREATE` names its type by numeric `entity_type_id`, not by qname, and an id no entity-type registry row answers to → `InvalidArgument` (0x0040). There is no entity-type analogue of the two codes below; the registry row, not the schema document, is what the id is checked against.
- `STATEMENT_CREATE` with an undeclared predicate qname → `PredicateNotInSchema` (or open-vocabulary intern with `SchemaOrigin::ImplicitFromWrite` if the deployment runs in open-vocabulary mode; see §07/error-handling).
- `RELATION_CREATE` with an undeclared relation_type qname → `RelationTypeNotInSchema` (same open-vocabulary rule).

Extracted candidates whose types are not in any active schema are dropped silently (extractor best-effort; see [`../11_extractors/00_purpose.md`](../11_extractors/00_purpose.md)). `RECALL`, the `QUERY_EXPLAIN` / `QUERY_TRACE` introspection ops, and the fan-out pipeline always run regardless of which user namespaces are present.

There is no `SCHEMA_NOT_DECLARED` error: the gate is per-type, not per-namespace.

## 3. Reserved ranges

Within the substrate namespace (`0x00xx`), the following low-byte ranges are reserved:

- 0x70–0x75 / 0xF0–0xF5 — **allocated** to the space & session registry (§1.6a).
- 0x76–0x79 / 0xF6–0xF9 — **allocated** to the tenant LLM provider credential ops (§1.6b).
- 0x7A–0x7C / 0xFA–0xFC — **allocated** to the tenant embedding credential ops (§1.6c).
- 0x7D–0x7F (server-bound, `0x007D–0x007F`) — reserved for future C → S substrate operations.
- 0xFD–0xFE (client-bound, `0x00FD–0x00FE`) — reserved for future S → C substrate operations.

Within the typed-graph namespace (`0x01xx`):

- `0x0100–0x010F` — reserved.
- `0x0110–0x011F` — reserved future.
- `0x0126` — reserved (the schema range allocates `0x0125` `SCHEMA_DROP` and `0x0127` `SCHEMA_REPLACE` around it).
- `0x0173–0x0177` — reserved future (the admin range allocates `0x0170`, `0x0171`, `0x0172` and `0x0178`).
- `0x0180–0x018F` — reserved future.

Receivers MUST treat unknown opcodes as protocol errors (sending `ERROR` with `BadOpcode`) — no silent discarding.

## 4. Symmetry between request and response

For most operations, the request opcode `0x002N` corresponds to the response opcode `0x00AN`. Mnemonic: low byte's high bit set = response, low nibble selects the operation.

For admin operations, the pattern is `0x006N` → `0x00EN`.

Typed-graph opcodes follow the same convention within their `0x01xx` namespace: e.g. `0x0130 ENTITY_CREATE` (request) ↔ `0x01B0 ENTITY_CREATE_RESP`.

For connection management, the pattern is less regular because operations have multiple frames (PING/PONG, BYE bidirectional, etc.).

## 5. Operation dispatch

When the server receives a frame:

1. Validates the header (CRC, magic, version, reserved bytes).
2. Dispatches by opcode and stream_id.
3. For server-bound opcodes (low byte `< 0x80`, in any namespace): processes the operation. Most operations carry a stream_id and the response uses the same stream_id.
4. For client-bound opcodes (low byte `≥ 0x80`): protocol error — clients shouldn't send these. The server answers `BadOpcode` and keeps the connection open, exactly as it does for a value no namespace assigns (§3). There is no separate wrong-direction code.

The reverse on the client side: the client expects only client-bound opcodes from the server.

## 6. Order of frames per opcode

### 6.1 Single-frame request → single-frame response

Examples: `ENCODE_REQ` → `ENCODE_RESP`, `FORGET_REQ` → `FORGET_RESP`.

```
client: REQ (stream_id=N, EOS)
server: RESP (stream_id=N, EOS)
```

The single frame in each direction carries the entire request/response. The stream is one frame long in each direction.

### 6.2 Single-frame request → streaming response

`PLAN` and `REASON` are the only two ops that emit more than one response frame: `PLAN_REQ` → multiple `PLAN_RESP` frames, `REASON_REQ` → multiple `REASON_RESP` frames. `RECALL_REQ` → one `RECALL_RESP` with EOS, and the list ops return one page plus a keyset cursor — pagination, not streaming.

```
client: REQ (stream_id=N, EOS)
server: RESP (stream_id=N, no EOS) [first results]
server: RESP (stream_id=N, no EOS) [more results]
...
server: RESP (stream_id=N, EOS)    [final batch or empty terminator]
```

The server emits intermediate frames as results become available; the EOS frame signals end of stream.

### 6.3 Subscription

```
client: SUBSCRIBE_REQ (stream_id=N, EOS)
server: SUBSCRIBE_EVENT (stream_id=N) [ongoing]
server: SUBSCRIBE_EVENT (stream_id=N) [as events occur]
...

(eventually:)
client: UNSUBSCRIBE_REQ (stream_id=M, EOS) referencing stream N
server: UNSUBSCRIBE_RESP (stream_id=M, EOS)
server: SUBSCRIBE_EVENT (stream_id=N, EOS) [final stream-end frame]
```

The unsubscribe is on a different stream; the original stream's EOS frame is sent when the unsubscribe completes.

### 6.4 Transaction

```
client: TXN_BEGIN (stream_id=N, EOS)
server: TXN_BEGIN_RESP (stream_id=N, EOS) [returns txn_id]

client: ENCODE_REQ (stream_id=M, EOS, with txn_id in payload)
server: ENCODE_RESP (stream_id=M, EOS) [memory buffered, not yet visible]

...more operations...

client: TXN_COMMIT (stream_id=K, EOS, txn_id)
server: TXN_COMMIT_RESP (stream_id=K, EOS) [commit applied]
```

Each operation in a transaction is its own stream. The transaction lifecycle has its own streams. The `txn_id` in the operation payload links them.

## 7. Flow examples

### 7.1 Simple ENCODE flow

```
[connection established, AUTH_OK received]

C → S: ENCODE_REQ(stream_id=1, EOS)
       payload: {text: "Hello world", session_id: 0, request_id: <uuid>}
S → C: ENCODE_RESP(stream_id=1, EOS)
       payload: {memory_id: <id>, status: ok}
```

### 7.2 RECALL flow

```
C → S: RECALL_REQ(stream_id=3, EOS)
       payload: {cue_text: "what about budgets", max_results: 0, ...}

S → C: RECALL_RESP(stream_id=3, EOS)
       payload: {answer_kind: Many, memories: [r1..r5], is_final: true, ...}
```

One request frame, one response frame. The membership band that decides `answer_kind` has to see the whole filtered candidate pool before it can say whether the answer is `Single`, `Many` or `None`, so there is no partial result to emit early. A client that wants incremental frames wants `PLAN` or `REASON`.

### 7.3 PING/PONG

```
C → S: PING(stream_id=0, EOS)
       payload: {client_timestamp: <ns>}
S → C: PONG(stream_id=0, EOS)
       payload: {client_timestamp: <ns>, server_timestamp: <ns>}
```

The client measures RTT from the timestamp difference.

## 8. Opcode evolution

Adding new opcodes is a wire-protocol-version bump (see §"Versioning" below). The protocol's design accommodates additions:

- Reserved ranges in both namespaces (substrate 0x7D–0x7F / 0xFD–0xFE; typed-graph 0x0100–0x011F / 0x0180–0x018F) leave room. `0x70`–`0x7C` and `0xF0`–`0xFC` are allocated (§1.6a, §1.6b, §1.6c), not reserved.
- Existing opcodes are stable; their semantics don't change within a version.
- Negotiation at handshake gives both sides a chance to know what the other supports.

A future major-version bump might add opcodes for replication-related operations, multi-modal operations, etc.

**Per-request identity (`act_as`) adds no opcode.** The `act_as` mechanism (see [`04_handshake.md`](04_handshake.md) §10a) is an **optional field on existing tenant-scoped request bodies** — every data-plane op, the registry ops, and the typed-graph ops carry it; the handshake, liveness, stream-control, mid-transaction and operator-admin frames do not. [`05_frame_layouts.md`](05_frame_layouts.md) §1 lists both sides. It is not a new operation. The `can_act_as` grant is minted over the admin HTTP surface, not a wire op. Because Brain is pre-release with no published wire, the field sits **in place** on those existing requests — no new opcode, and no wire-version bump (the version stays `1`; see [`02_wire_format.md`](02_wire_format.md) §11.3).

## Versioning

The wire protocol carries a single version field. Clients at any other version are rejected at handshake.

### The version byte

Every frame carries a `version: u8` byte at header offset 4 (the header field is named `version`, not `wire_version`; see [`02_wire_format.md`](02_wire_format.md) §3.2). The value is **`1`**. Frames with any other value are protocol errors.

The byte exists so that pre-handshake frames (HELLO, WELCOME) self-identify; a server that reads a HELLO whose header `version` is not 1 closes the connection with no further dialog. The codec's own error for that is `BadVersion`; the frame reader reports it to the peer as `BadFrame` with the received and expected values in the message (see [`07_error_handling.md`](07_error_handling.md) §14.2).

### Handshake

Version negotiation rides the handshake payloads defined in [`04_handshake.md`](04_handshake.md) §2–§3. The negotiation-relevant fields are:

```
struct HelloPayload {
    client_id: String,                  // free-form, e.g. "my-app/1.0"
    supported_versions: Vec<u8>,        // currently [1]
    capabilities: HelloCapabilities,    // the three feature flags
    client_connection_token: Option<[u8; 32]>,
}

struct WelcomePayload {
    server_id: String,                  // e.g. "brain-server/0.1.0"
    chosen_version: u8,                 // highest mutual; 1
    connection_id: [u8; 16],
    capabilities: HelloCapabilities,    // AND-intersection
    server_features: ServerFeatures,
}
```

There is no `wire_version` field in either payload, and neither carries a feature-flag string list — the flags are the three booleans of `HelloCapabilities`. A HELLO frame whose **header** `version` the server does not support is refused at header validation, before the payload is read, so the HELLO's own contents never matter. A HELLO that passes the header check but whose `supported_versions` shares nothing with the server's is `VersionNotSupported`, carrying both maxima, and the connection closes. The header version itself is fixed, not negotiated.

### Feature flags

The HELLO/WELCOME exchange carries feature flags alongside the version. Feature flags are independent of the version: they govern optional semantic capabilities, not byte layouts. The flag set is fixed and small — `streaming`, `compression_zstd`, `server_push` — and is specified in [`04_handshake.md`](04_handshake.md) §2.3. At wire version 1 only `streaming` is live, and it is always `true`; the other two are reserved and no operation consults them.

The client offers its flags in HELLO; the server replies in WELCOME with the AND-intersection of its own. No operation is gated on a negotiated flag, so there is no error code for a flag that was not agreed: a negotiated flag either describes the connection or is reserved.

An optional capability the **operator** turned off is a separate matter from handshake negotiation, and it has no code of its own either. An operation that needs such a capability fails as `InvalidArgument` (0x0040) — the client can fix it without server-side intervention, by dropping the opt-in or by talking to a deployment where the capability is on. The one live instance is the tenant LLM provider credential surface (§1.6b), which answers `InvalidArgument` on a deployment that carries no credential store.

### Frame-version mismatch after handshake

If, after handshake, the server receives a frame whose `wire_version` differs from the server's, the connection is closed with no error frame; an out-of-band log entry records the issue. A post-handshake mismatch indicates something is so wrong that further communication is meaningless.

### Diagnostic surfaces

- `WELCOME.chosen_version` is the wire version a connection settled on, and `WELCOME.server_id` carries the server build. There is no wire op that reports the version separately: `ADMIN_STATS` (`0x0060`) is refused on this plane (§1.6), so the operator's view of a running server is the HTTP admin listener's `GET /metrics` and `GET /v1/diagnostics/debug-snapshot`.
- Logs record connections that fail handshake with a version mismatch.

### Client responsibilities

A conforming client MUST:

- Send a HELLO at the server's wire version.
- Refuse to operate if the server reports a different version.
- Surface version-mismatch errors clearly to the application.

---

*Continue to [`04_handshake.md`](04_handshake.md) for the connection handshake.*
