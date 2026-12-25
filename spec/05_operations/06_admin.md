# 05.06 Admin Operations

Brain's administrative primitives — operational, not agent-facing.

## 1. The category

Admin operations are:

- **Privileged**: require admin auth (a higher level than regular agent auth).
- **Operational**: typically called by operators, dashboards, automation — not by typical agent code.
- **Substrate-state-altering or -reporting**: snapshots, stats, maintenance triggers.

They're separate from cognitive primitives because their failure modes, latency, and access patterns are different.

**They are also on a different plane.** Admin is an HTTP listener on its own
port (`[server] admin_addr`), gated by a bearer admin token (`[admin] token`,
or `BRAIN__ADMIN__TOKEN` from the environment — prefer the environment for a
production secret) — not a family of wire opcodes.

The substrate admin opcode ranges are retired and reserved. Frames carrying
them return `BadOpcode` and leave the connection open. See
[03 Opcodes](../04_wire_protocol/03_opcodes.md) §3.

**Four** `ADMIN_*` opcodes are genuine per-shard wire ops and are dispatched —
the typed-graph admin range: `ADMIN_LIST_MERGE_PROPOSALS` (0x0170),
`ADMIN_APPROVE_MERGE` (0x0171), `ADMIN_REJECT_MERGE` (0x0172) and
`ADMIN_LIST_PENDING_CONTRADICTIONS` (0x0178). Each acts on reconciliation state
a shard itself owns — the merge-review queue and the contradiction audit —
rather than on the deployment, which is why they answer inline rather than on
this listener. The merge-review trio is scoped to the caller's
`(namespace, space)`. Body schemas are in
[`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md)
§"Admin frames".

Where a heading in this section reads `ADMIN_SOMETHING`, the route beneath it is
what exists.

## 2. The catalog

The admin plane, as it is routed today. `?shard=N` selects a shard where the
operation is per-shard; most listings fan out across shards.

| Route | Purpose |
|---|---|
| `GET /healthz` | Liveness — is the admin accept loop running |
| `GET /readyz` | Readiness — at least one shard, and every shard's executor still draining |
| `GET /metrics` | Prometheus exposition for the whole process |
| `GET /v1/diagnostics/debug-snapshot?shard=N` | Point-in-time per-shard runtime state |
| `POST /v1/diagnostics/profile` | On-demand profile capture |
| `POST /v1/snapshots` | Take a snapshot |
| `GET /v1/snapshots` | List snapshots across shards |
| `POST /v1/snapshots/{id}/restore` | Restore a shard from a snapshot (destructive) |
| `DELETE /v1/snapshots/{id}` | Delete a snapshot |
| `POST /v1/rebuild-ann` | Rebuild the memory HNSW |
| `POST /v1/rebuild?index=<target>` | Rebuild a named derived index |
| `POST /v1/extract/backfill` | Re-enqueue memories through the extractor tiers |
| `POST /v1/backfill` / `GET /v1/backfill` / `DELETE /v1/backfill/{id}` | Submit, poll and cancel a backfill run |
| `GET /v1/workers` | Worker inventory and state |
| `POST /v1/workers/{name}/{stop\|start\|run-now}` | Pause, resume or trigger one worker |
| `GET /v1/bounds` | Startup sizing and fixed store limits |
| `GET /v1/config` | Whole config or a subtree (`?key=a.b.c`) |
| `POST /v1/config/reload` | Re-read the file; apply the live-safe subset, report the rest as `requires_restart` |
| `POST /v1/config?key=…&value=…` | Set the one runtime-settable key |
| `GET /v1/audit` / `GET /v1/audit/export` | Extraction and resolution audit rows, paginated or bulk |
| `GET /v1/schema/review` | Predicate review queue — names the corpus coined that no schema declared |
| `POST /v1/api-keys` / `GET /v1/api-keys` / `DELETE /v1/api-keys/{id}` | Mint, list and revoke scope-bound API keys |
| `POST /v1/memories/{id}/restore?namespace=…` | Undo a soft FORGET within grace |
| `POST /v1/erasure` | Erase one subject from every active space of a namespace and record a receipt (§11.1) |
| `GET /v1/shards` / `POST /v1/shards` / `DELETE /v1/shards/{id}` | List, create and delete shards |

Specified in this section and **not built**:

| Named here | Status |
|---|---|
| `ADMIN_RECOVER_METADATA` | No route, no opcode. Metadata is rebuilt only by WAL replay at boot |
| `ADMIN_CONTEXT_RENAME` | Nothing renames a session or a space, on either plane |
| `ADMIN_AGENT_QUOTA_SET` | No quota surface on the admin plane |
| `ADMIN_FLUSH_CACHES` | No route; caches are dropped by restarting |
| `ADMIN_PROMOTE_TO_CONSOLIDATED` | No route or opcode |
| `ADMIN_HEALTH_CHECK`'s detailed report | `/healthz` and `/readyz` answer yes/no; the per-check report below does not exist |
| Per-space statistics and space routes | Authenticated `GET` and `DELETE` requests to `/v1/spaces` receive a 404 `resource.not_found` Problem (§19). Spaces are managed on the data plane (§9) |
| Moving and reclassifying memories | No operator routes. Use `MEMORY_LIST` with `state: forgotten` to page the forgotten lifecycle timeline |
| Token inspection | No operator route |

## 3. Statistics — `GET /metrics` and the debug snapshot

There is no single stats call and no `StatsResponse`. Two surfaces, split by
what they are good at:

```
GET /metrics                                  → Prometheus exposition
GET /v1/diagnostics/debug-snapshot?shard=N    → per-shard runtime state
```

`/metrics` carries the counts and latency histograms — per-operation
request families, storage and WAL gauges, HNSW gauges, worker counters, the
derivation backlog and admission families. It is the only surface with
history, because a scrape interval is what makes a rate. The catalog of
families is [17.01 Signals](../17_observability/01_signals.md); families that
are declared but not yet emitted are marked there and in
[17.03 Alerts](../17_observability/03_alerts.md).

The debug snapshot is a point-in-time structure for one shard with five populated fields: `workers` (the scheduler snapshot), `pending_requests`
(the shard's dispatch-queue depth), `derivation_queue` (the extraction
backlog), `in_memory_state_summary` (HNSW plus storage stats), and
`space_consolidation` (failed consolidation attempts in all and by reason,
clusters given up by reason, and the last failure's reason and Unix time).
`pending_requests` and `derivation_queue` are deliberately separate: the first
is requests waiting milliseconds for the executor, the second is memories
waiting minutes to hours to become graph, and summing them hides both.
`active_tasks` and `recent_errors` are specified and not populated.

**Scopes.** Per-shard works, through `?shard=N`. There is no per-space or
per-session stats surface.

## 4. Snapshot create — `POST /v1/snapshots`

```
POST /v1/snapshots[?shard=N]
```

Creates a backup bundle: one complete, crash-consistent cut of the shard's
durable tree, enough to restore the shard alone into an empty data
directory.

1. Runs a backup checkpoint and allocates the bundle id.
2. Captures, in order, every generation records store, then the whole WAL
   tail, then every other durable file: namespace control stores, LLM
   credential stores, the receipt store, key custody, the namespace catalog,
   space tips and vector segments, and shard metadata. Each file is captured
   after every file that refers to it. `snapshots/`, `derived/`, `.staging/`
   and rebuildable caches and indexes are excluded.
3. Checks the staged bundle against restore's completeness rule (§5), digests
   every file, writes the manifest (LSN, checkpoint id, shard UUID,
   timestamp) and publishes the bundle under a stable name.

A store written in place is captured as its exact content at one instant
without taking its write slot: a reflink where the filesystem supports one,
otherwise a copy during which a writer first preserves the original bytes of
any not-yet-copied range it overwrites. Writers keep committing during the
capture. Every in-place store is on the capture list from the moment it is
opened, before its first write. Replay checkpoints wait for the capture, so
the durable point and the retained WAL cannot move under it.

The bundle can be copied off-machine for backup.

Detailed in [08.06 Snapshots](../08_storage/06_snapshots.md).

## 5. Snapshot restore — `POST /v1/snapshots/{id}/restore`

```
POST /v1/snapshots/<id>/restore?shard=N     body {"confirm": true}
```

Restores an offline shard from a bundle:

1. Verifies the bundle without touching the data directory: every file's
   relative path and BLAKE3 digest, the shard UUID, and completeness (every
   catalog namespace's control store and, for every active placement, the
   generation's `space.json` and `records.redb`).
2. Refuses while the shard is serving: `409` with `status: verified`.
3. Replaces the shard root's durable tree whole with the bundle's and fsyncs
   every placed file and directory. Files the bundle does not carry do not
   survive.
4. On the next spawn, recovery replays the bundled WAL above the bundle's
   checkpoint.

| Status | Meaning |
|---|---|
| `200` | `status: restored`, `shard`, `snapshot_lsn`, `checkpoint_id`, `wal_segments_placed` |
| `400` | Missing or false `confirm`, malformed body, malformed id, missing shard |
| `404` | Shard out of range; bundle or manifest missing |
| `409` | The shard is serving; the bundle verified and nothing was placed |
| `422` | Refused before placing anything: an incomplete bundle or a digest mismatch (`snapshot failed integrity verification`), or a bundle of another shard (`snapshot does not belong to the target shard`) |
| `500` | Placing the files failed |

This is destructive: the shard's current state is lost and the bundle becomes
the new state. For DR scenarios where the current shard is corrupted, this is
the path back.

## 6. Snapshot list and delete

```
GET    /v1/snapshots                  → every shard's snapshots
DELETE /v1/snapshots/<id>[?shard=N]
```

The listing fans out across shards. Delete removes one (frees the underlying
files via reference counting). All four snapshot routes share one
prefix-registered entry point that dispatches on `(method, path)`.

## 7. Index rebuild — `POST /v1/rebuild-ann` and `POST /v1/rebuild`

```
POST /v1/rebuild-ann[?shard=N]            → 201 {"entries":N,"elapsed_ms":N,"shard":N}
POST /v1/rebuild?index=<target>[&shard=N] → 201 {"index":"…","entries":N,"elapsed_ms":N,"shard":N}
```

Two routes, one job. `/v1/rebuild-ann` rebuilds the memory HNSW and names it
in the path; `/v1/rebuild` takes the index to rebuild as `?index=<target>` and
reaches the same machinery. `/v1/rebuild-ann` is exactly
`/v1/rebuild?index=<the memory HNSW>` with the target implied.

**The call is synchronous**, and the response reports what it did — the entry
count and the elapsed milliseconds. There is no rebuild id and nothing to
poll: a caller that returns from this route is a caller whose rebuild has
finished.

Both routes default to shard 0 when `shard` is omitted. Named rebuilds take
`memory_hnsw`, `entity_hnsw`, `all`, `tantivy_memory` or `tantivy_statement`.
Unknown targets, including `hype_hnsw` and `statement_question_hnsw`, return
HTTP 400 with an `application/problem+json` response whose detail is
`unknown index: expected one of memory_hnsw, entity_hnsw, all, tantivy_memory, tantivy_statement`
(`crates/brain-server/src/admin/handlers/rebuild.rs:81-120`).

Use cases:
- After bulk deletions, when tombstone ratio is high.
- Before benchmarks, for fresh graph quality.
- For debugging ANN issues.

## 8. Metadata recovery — not an operation

**Not built, on either plane.** There is no route and no opcode that rebuilds
the metadata store on demand.

What exists is the boot path: a shard replays its WAL into the metadata store
every time it spawns, and refuses to spawn when the log holds damage that
would lose an acked write. The deliberate repair path for that case is
`wal::repair`, a library call with a plan-and-token shape, not an admin
operation. See [18.02 Crash recovery](../18_failure_recovery/02_crash_recovery.md).

A deployment whose metadata is corrupt while its WAL is intact therefore
restores from a snapshot (§5) or restarts the shard on an intact log; it does
not call anything.

## 9. Spaces and sessions — data-plane ops

A **space** is the tenant's store; a **session** is the tier below it
([20. Tenancy](../20_tenancy/00_purpose.md)). Neither is administered by an
`ADMIN_*` operation: both are first-class wire ops, because an agent creates and
lists its own sessions.

```
SPACE_CREATE / SPACE_LIST / SPACE_DELETE          (wire)
SESSION_CREATE / SESSION_LIST / SESSION_DELETE    (wire)
```

The admin plane registers no `/v1/spaces` route. Authenticated `GET` and
`DELETE` requests receive a 404 `resource.not_found` Problem (§19).

**Deleting a space is the data-plane op `SPACE_DELETE` (opcode `0x0072`).** It
takes no space name: it erases the caller's own space, resolved from the API
key or `act_as`. It needs a data-plane key with the `FORGET` permission and no
admin secret (`SPACE_CREATE` needs `ENCODE`, `SPACE_LIST` needs `RECALL`). The
erase is committed through the writer, WAL before ack, and answers
`{space, existed, memories_forgotten}`, where `existed` is false when the space
had no registry row to remove. `SPACE_CREATE` refuses to re-create a deleted
name with `StateConflict`. The apply path reaches no provider credential store,
so the space's own provider overrides are not purged by `SPACE_DELETE` and stay
readable until a caller holding that store removes them; the apply logs the
warning `space delete erased no provider override` when the report shows no
credential purge. There is no confirmation step and no dry run. Clients: the Python SDK's
`delete_space(SpaceDeleteRequest(request_id=...))` and brain-edge's
`DELETE /v1/spaces`.

**Nothing renames a space or a session**, on either plane.

## 10. Identity — the API-key routes

There is no "agent" object to create. Identity enters Brain as a **key**:

```
POST   /v1/api-keys          → mint a key (namespace, permissions, and exactly
                               one of space / space_id; optional user_id /
                               org_id audit tags, neither of which is an
                               identity or authorization field)
GET    /v1/api-keys          → list
DELETE /v1/api-keys/{id}     → revoke
```

Minting interns the namespace and binds the space and permissions to the key,
which is why this route is the bootstrap for everything else (§16). Deleting
an identity's data is the `SPACE_DELETE` in §9, not a separate operation.

**Quotas are not here.** No admin route sets a per-space memory, session or
rate limit. Brain enforces no quota of its own; the `quota:` response header
is populated by the deployment in front of it.

## 11. Undo a soft FORGET — `POST /v1/memories/{id}/restore`

```
POST /v1/memories/<memory_id>/restore?namespace=<name>
```

The id is the 128-bit `MemoryId` as a `u128` in the path. The owning namespace
is named explicitly in the query string, because the admin plane has no API
key to resolve the `(namespace, space)` pair from.

Undoes a Soft FORGET within the grace period. It un-tombstones the memory (making it searchable again) and replays the forget undo log to reverse the soft cascade: for each dependent statement / relation the cascade touched it re-attaches the stripped evidence, re-adds the reverse-index row, recomputes confidence, and un-tombstones rows still carrying reason `SourceMemoryForgotten`. Replay is idempotent — each consumed undo row is deleted in-txn, so a re-run is a structural no-op. See [`../10_metadata/00_purpose.md`](../10_metadata/00_purpose.md) (the additive undo log) for the mechanism.

Fails if:
- The memory was hard-forgotten (no undo log was written — the data is gone).
- The current time is at or after the forget time plus the configured `[memory] forget_grace`, including when reclamation has yet to run.

This is admin-only because it can resurrect data the agent expected to be gone. Compliance-sensitive.

### 11.1 Erase a subject — `POST /v1/erasure`

```
POST /v1/erasure
{"namespace": "<name>", "subject": {"name": "<subject string>"} | {"hex": "<32 hex>"},
 "phase2_deadline_hours": <u64 > 0>, "endpoints": [{"endpoint", "retention", "trains_on_prompts"}] | null}
```

Irreversibly erases one subject from every active space of the namespace. The
order is the guarantee: legal holds are consulted in every active space first,
so a hold anywhere refuses the request with nothing applied; then each space's
generation destroys the subject's key and removes its memories and attributable
state; then one receipt is recorded. A hold that arrives after the first space
was erased preserves the space it covers.

**The subject is named exactly one way.**

- `{"name": …}` is the string the application writes with: 1 to 256 bytes of
  printable ASCII (`0x21`–`0x7E`), matched byte for byte. The engine derives the
  space-scoped subject id in each active space and erases each space under its
  own id. The name is never logged, written to the WAL, stored in the receipt or
  echoed in a reply or refusal; only the derived ids travel past intake.
- `{"hex": …}` is one nonzero 16-byte subject id, applied unchanged in every
  active space, so a hold in any active space refuses it.

`phase2_deadline_hours` is required and never defaulted. `endpoints` states the
provider retention declarations; absent or `null` leaves them unstated, and an
empty list states there are none.

**Success.** `200` with `namespace`, `subjects` — one `{space, subject_id}` pair
in hex per erased space — `spaces` (the same spaces, in the same order),
`receipt_seq`, the erasure counts, `not_reached_count` and `receipt`, the
rendered receipt with one `space [..]: subject [..]` line per pair and the full
not-reached register. The receipt stores the same pairs and nothing erasable.
`207` reports a space that failed or a hold placed mid-run: that space is
listed in `errors` or `holds_arrived_mid_run` and left out of `subjects`,
`spaces` and the receipt.

**Refusals.** A request refusal is an `application/problem+json` Problem with
`type`, `title`, `status`, `code`, `detail`, `instance` (the path, without its
query) and `trace_id` (equal to `x-request-id`), and it writes nothing:

| Status | `code` | When |
|---|---|---|
| 400 | `request.malformed` | The body is not parseable JSON |
| 422 | `validation.failed` | One field error: `required` for a missing `namespace` or `phase2_deadline_hours`; `unknown` for any other key, the retired `subject_hex` included, named without its value; `invalid` for a non-object body, both or neither selector forms, a null or unrecognised selector, an invalid name, a malformed or all-zero hex id, a zero or non-integer deadline, or malformed `endpoints` |

Other outcomes: `401` from the operator gate (§19); `503` when no erasure
driver is configured, answered before the body is read; `413` for a body over
the admin limit; `409` with `error: "legal_hold"` naming every covering hold,
before any change; `404` for an unknown namespace, no active space, or every
space deleted during the run; `500` when no space could be erased, or when
keys were destroyed and the receipt could not be recorded.

**Store prerequisite.** Erasure reads only stores written by the current build.
Receipt chains and settlement data recorded by earlier builds are not read and
are not migrated, so this contract holds on stores this build created.

The handler is `crates/brain-server/src/admin/handlers/erasure.rs`, the shard
side `crates/brain-server/src/admin/subject_eraser.rs`, and the receipt
`crates/brain-metadata/src/erasure_receipt.rs`.

## 12. Plan inspection — `QUERY_EXPLAIN` and `QUERY_TRACE`

Two **data-plane** opcodes, not an admin operation: `QUERY_EXPLAIN` runs the
planner without executing and returns the plan; `QUERY_TRACE` returns what an
executed query actually did. Both are rendered by `brain_planner::explain`.

They are on the data plane because the caller debugging a slow query is the
caller that issued it, and the plan is scoped to their own request. Useful for
debugging slow queries — and for seeing which of the two the engine is doing,
since a plan and a trace disagree exactly where the estimate was wrong.

## 13. Health — `GET /healthz` and `GET /readyz`

Two probes, and the split is the point:

```
GET /healthz   → is the admin accept loop running  (liveness)
GET /readyz    → can this node serve data-plane traffic now  (readiness)
```

A node is ready **iff** it has at least one shard and every shard's executor
loop is still draining requests. Both answer with a status, not a report.

**The per-check report is not built.** Disk space, WAL fsync latency, HNSW
recall estimate and embedder availability are not rolled up into a
`HealthResponse` with a `Degraded` middle state; a reader wanting those looks
at the corresponding metric families, where the HNSW recall estimate is
itself one of the deferred ones. Per-shard liveness is the only one of the
five that reaches a probe, through `/readyz`.

### 13.1 Startup sizing — `GET /v1/bounds`

Supply the operator bearer token. A successful request returns HTTP 200 and a
JSON object with the sizing values resolved at startup. The operator gate
applies the Problem contract in §19. Missing or invalid credentials receive
HTTP 401 with `WWW-Authenticate: Bearer` before method matching. An
authenticated request to this path with an unsupported method receives
HTTP 405 with `Allow: GET`. Every gated response carries `x-request-id`,
which matches `trace_id` in the refusal body.

The limits below are JSON numbers. These fields describe fixed limits for the
life of the process.

Operators can set `[bounds].inflight_memories_ceiling` or
`BRAIN__BOUNDS__INFLIGHT_MEMORIES_CEILING` before startup. Zero resolves to one.
Exact-space preparation reserves up to half of the process derivation budget,
partitioned across shards. The remaining bytes cover provider payloads and
namespace-sweep preparation.

| Field | Limit |
|---|---|
| `inflight_memories_ceiling` | Configured preparation ceiling per shard, default 64 |
| `inflight_memories` | Resolved preparation limit per shard, at most the configured ceiling |
| `namespace_metadata_cache_bytes_per_store` | Bytes per namespace metadata database |
| `shard_metadata_cache_bytes_per_store` | Bytes per shard metadata database |
| `space_records_cache_bytes_per_store` | Bytes per space record database |
| `space_graph_cache_bytes_per_store` | Memory ANN index budget in bytes per shard |
| `space_publication_cache_bytes_per_store` | Bytes per temporary space publication database |
| `aids_cache_bytes_per_store` | Bytes per namespace aid database |
| `credentials_cache_bytes_per_store` | Bytes per namespace LLM credential database |
| `llm_response_cache_bytes_per_store` | Bytes per shard LLM response database |
| `api_keys_cache_bytes_per_store` | Bytes per process API key database |
| `erasure_receipts_cache_bytes_per_store` | Bytes per erasure receipt database during an append |
| `open_namespace_stores_per_shard` | Resident namespace slots per shard, each covering metadata, aids and credentials |
| `stats_rebuild_scans_per_shard` | Dedicated stats rebuild scan slots per shard, at least 1 |
| `stats_rebuild_scan_cache_bytes_per_store` | Bytes of scratch page cache per active stats rebuild scan |

### Erasure receipt custody

The receipt store admits the two typed chain tables together and refuses a
partial or foreign table pair (`crates/brain-metadata/src/erasure_receipt.rs`).
Before initializing an empty chain at cutover, obtain authorization to archive
or dispose of the receipt files and replicas. Remove retained copies from the
runtime path and preserve their audit custody.

## 14. Cache flush — not an operation

**Not built.** No route drops the embedding cache or any other transient
state, so a cold-cache measurement means restarting the process (or, for the
durable LLM response cache, waiting out its TTL — see
[15.06](../15_background_workers/06_typed_graph_workers.md)). Benchmarks in
the tree construct their own caches rather than asking a running server to
forget.

## 15. Promotion to Consolidated — not an operation

To summarize existing memories, write an ordinary memory and link it to them.

## 16. Auth model

Every credential (API key) binds a `(namespace, agent, permissions)` scope plus a non-authoritative `user` audit tag (see [`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md) §10). Namespace is the tenant boundary; agent is the application within it.

- Agent credentials: scoped to one `(namespace, space)`; can only act within that namespace and agent.
- Admin credentials: may act cross-**agent** *within their own namespace* (operational work). **No credential — admin or otherwise — can act across namespaces**; cross-namespace access is rejected at the boundary. Cross-tenant operations require separate provisioning, not a wider key.

**Namespace-scoped operations.** Key-mint provisions a tenant: minting a key for a namespace interns that namespace (creating the tenant). `SCHEMA_UPLOAD` / `SCHEMA_REPLACE` may target only the caller's own namespace; the reserved `brain` namespace is immutable (read-only system vocabulary). `GET_CAPABILITIES.schema_namespaces` returns only the caller's namespace (plus `brain`).

The wire protocol carries the scope + credential type in the connection's session state, derived from the key at AUTH (never client-supplied). A wire op that needs the ADMIN permission bit — the four such data-plane ops are
`ADMIN_LIST_MERGE_PROPOSALS`, `ADMIN_APPROVE_MERGE`, `ADMIN_REJECT_MERGE` and
`ADMIN_LIST_PENDING_CONTRADICTIONS` — returns `PermissionDenied` (0x0030) to a
caller without it (`enforce_permission`,
`crates/brain-ops/src/dispatch.rs:1181-1196`).
`AdminPermissionRequired` (0x0031) exists in `ErrorCodeWire` and nothing raises
it: `enforce_permission` is the only gate on the bit, and it answers
`PermissionDenied` instead.

A write that resolves to no provisioned namespace is rejected fail-closed. The
three namespace invariants — a missing namespace, an unknown one, and a write
into the reserved `brain` namespace — are real and enforced, and **all three
report `PermissionDenied` (0x0030)**. There is no `NamespaceRequired` code and no
`NamespaceUnknown` code on the wire: a distinct code per cause would tell a
prober which namespaces exist. A client switching on the wire code sees one
denial; the reason is in the message.

### 16.1 Key provisioning is the bootstrap

Identity enters Brain in exactly one place: the admin HTTP surface mints API keys, and minting a key is what creates identity. There is no anonymous access and no self-service identity on the data plane — a data-plane connection can only *prove* a key, never *create* one.

Minting a key:

- **Creates / interns its namespace.** The first key minted for a namespace name brings that tenant into existence; later keys for the same name join it. There is no implicit or default namespace.
- **Binds its agent** within that namespace, and **binds its permissions** (including whether the key is admin).
- Returns the opaque key material once, out-of-band, for the operator to hand to the application.

The admin HTTP surface is itself gated by an **operator admin secret**, presented as a request header (the bearer admin token). The operator gate rejects missing or invalid credentials before dispatching provisioning requests (§19). Keys are revoked the same way; a revoked key fails AUTH (`Unauthenticated`).

The data plane never creates identity: no opcode mints, names, or elevates a key, a namespace, or an agent. The full provisioning flow and the header-based admin-secret gate are specified in [`../17_observability/04_admin_ops.md`](../17_observability/04_admin_ops.md).

## 17. What `/v1/audit` actually holds

**There is no admin-operation audit log.** No table records who called which
admin route, when, with what parameters, or to what result. An admin call leaves
whatever its own work left — a snapshot row, a key row, a tombstone — plus
process logs, and nothing that joins them into a trail.

What `GET /v1/audit` and `GET /v1/audit/export` serve is the **extraction and
resolution** audit: the per-memory record of what the extractor tiers produced
and how the entity resolver decided, out of the extractor audit tables. That is
a data-lineage trail, not an operator trail — useful for "why does this
statement exist", not for "who deleted this space".

A deployment that needs operator accountability puts it in front of the admin
listener, where the authentication is: the listener itself holds one shared
operator secret and cannot tell two operators apart.

## 18. Latency

Admin routes vary widely. These are targets and rough shapes, not measurements:

- `GET /metrics`, `GET /readyz`: milliseconds.
- `POST /v1/snapshots`: 1-10 sec, with shard size.
- `POST /v1/snapshots/{id}/restore`: 1-30 sec, with shard size.
- `POST /v1/rebuild-ann`: up to minutes on a large shard — and **the call
  blocks for all of it**, returning the entry count and elapsed time it
  measured. There is no rebuild id to poll.

**One route is asynchronous, and it is the only one.** `POST /v1/backfill`
returns a run id, `GET /v1/backfill` reports progress, and
`DELETE /v1/backfill/{id}` flags the run for cancellation. Every other admin
route completes its work before it answers, so an operator budgets for the
request duration rather than for a polling loop.

## 19. The "no admin in production" anti-pattern

Some admin routes are useful in development and risky in production — a
rebuild that blocks for minutes, a snapshot
restore that discards the shard's current state.

**There is no per-operation switch.** `[admin]` carries exactly one field, the
operator token, and nothing that disables individual routes, so there is no
`OperationDisabled` to return. What the engine does instead is fail closed on
the whole plane: `AdminConfig::has_token()` treats an unset *or whitespace-only*
token as absent (`crates/brain-server/src/config/mod.rs:1473-1480`), and the
boot gate refuses to start on `!has_token()` — because that listener mints
data-plane API keys and a blank secret is no secret at all.

The split that does exist is by listener. `/healthz`, `/readyz` and
`/metrics` are built into a public router that is safe to expose; everything
under `/v1` lives on the token-gated admin listener, and a `/v1` path on the
public listener 404s. Restricting admin in production is therefore a matter of
who can reach that port, not of which routes are compiled in.

The operator gate checks credentials on `/v1` and `/v1/*` before matching
methods or routes.

| Condition | HTTP status | Problem code | Additional header |
| --- | --- | --- | --- |
| Authorization header is missing | 401 | `auth.missing_key` | `WWW-Authenticate: Bearer` |
| Operator credentials are invalid | 401 | `auth.invalid_key` | `WWW-Authenticate: Bearer` |
| Authenticated request names an unknown route | 404 | `resource.not_found` | |
| Authenticated request uses an unsupported method on a known route | 405 | `request.method_not_allowed` | `Allow` lists the supported methods |

Each gate or routing refusal uses `application/problem+json` with `type`,
`title`, numeric `status`, caller-safe `detail`, registry `code`, request-path
`instance`, and `trace_id`. Every gated response carries `x-request-id`.
For these Problems, `trace_id` equals that header. The Bearer challenge is
exclusive to 401. The gate sends `Allow` only on an authenticated 405.

## 20. The future-extension question

The admin set will grow as new operational needs emerge. The distinction from
cognitive primitives is now carried by the **plane** rather than by a name
prefix: admin is HTTP on the operator's port, cognition is the wire protocol
on the data port. A new operational need is normally a new route under `/v1`,
not a new opcode: the twelve substrate `ADMIN_*` numbers that remain in the wire
table are kept for namespace stability and permanently rejected (§1). The
standing exception is per-shard reconciliation, which has to run where the
shard's rows are — that is what the four typed-graph `ADMIN_*` wire ops are,
and §1 names them.

Brain avoids putting agent-facing semantics in admin: there is deliberately no
route that recalls from another space, because reading across the space wall is
exactly what the wall is for. Admin is about substrate operation, not about
cognition.

---

*Continue to [`07_consistency.md`](07_consistency.md) for the consistency model.*
