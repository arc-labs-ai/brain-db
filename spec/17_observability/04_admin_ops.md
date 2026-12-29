# 17.04 Admin Operations

The operational commands available to operators.

## 1. The admin API

Admin operations are exposed as HTTP routes under `/v1/*` on a dedicated **loopback admin listener** (default `127.0.0.1:9092`), kept off the public data-plane port. Any HTTP client works; the examples below use `curl`. Brain ships no CLI — operators administer the database directly over this API.

Authentication is required: admin keys are distinct from agent keys (see §12). Bind the listener to loopback or front it with mTLS; the surface is operationally sensitive.

**Every parameter on this plane is a query parameter, not a JSON body**, except
the routes that genuinely carry one (`POST /v1/api-keys`,
`POST /v1/snapshots/{id}/restore`, `PUT /v1/telemetry`, the backfill routes). A body sent to a
query-parameter route is **read and discarded**, and `?shard=` defaults to
shard 0 — so a `-d '{"shard":3}'` silently operates on shard 0:

```bash
curl -s http://127.0.0.1:9092/v1/shards
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots?shard=3'
```

Health and metrics live on a separate **public listener** (`[server] metrics_addr`, default `127.0.0.1:9091`), which carries exactly three routes and no authentication: `GET /healthz` (liveness — is the accept loop running), `GET /readyz` (readiness — `200` with `{"ready":true,"shards":N,"alive":N}` iff the node has at least one shard and every shard's executor is still draining, `503` otherwise), and `GET /metrics` (Prometheus text exposition). Database-wide counters (shard count, WAL size, HNSW node counts, request rates) come from `GET /metrics`; a dedicated JSON stats-summary route is not implemented.

## 2. The categories

- **Status**: shards, agents, health, info, metrics scrape.
- **Maintenance**: rebuild-ann, gc, vacuum.
- **Snapshots**: create, list, restore.
- **Workers**: list, stop, start, run-now.
- **Configuration**: reload, get, set, runtime telemetry.
- **Audit**: query, export.
- **Diagnostics**: profile, debug-snapshot.

## 3. Status operations

### Stats

Database-wide counters are exposed via `GET /metrics` on the metrics listener (Prometheus text exposition); a dedicated JSON stats-summary route is not yet implemented. Scrape and filter for the counters you need:

```bash
curl -s http://127.0.0.1:9091/metrics | grep '^brain_'
```

The exposition includes `brain_shards_total`, `brain_wal_size_bytes`, `brain_hnsw_node_count`, `brain_hnsw_tombstone_count` / `brain_hnsw_tombstone_ratio`, and `brain_requests_total` and `brain_stage_duration_seconds`, among others. For per-shard detail, use the `GET /v1/shards` route (see §11). The admin plane has no per-space route (see §10).

### Health

Two probes, answering different questions
(`crates/brain-server/src/admin/handlers/healthz.rs`,
`crates/brain-server/src/admin/handlers/readyz.rs`):

```bash
# Liveness: is the admin accept loop running? Plain text, always 200.
$ curl -s http://127.0.0.1:9091/healthz
ok

# Readiness: can this node serve data-plane traffic right now? JSON.
$ curl -s http://127.0.0.1:9091/readyz
{"ready":true,"shards":4,"alive":4}
```

`/readyz` is the one worth wiring to a load balancer. A node is ready only if it
has at least one shard and **every** shard's executor loop is still draining
requests; it flips to `503` the moment a shard thread dies, so the orchestrator
drains the node instead of routing requests that can never be served. The body
is JSON on both the `200` and the `503`, so a probe can log which shards are
missing.

Shards are recovered and spawned before the admin listener binds, so a fresh
process is ready as soon as `/readyz` answers at all — the probe earns its keep
after startup, not during it.

Neither probe reports per-shard identity or a version string. `/healthz`
returns the two bytes `ok`; the build version is on `brain_build_info` in the
metrics exposition, and per-shard detail is on `GET /v1/shards`.

### Info

`GET /v1/config` returns the **loaded configuration** and nothing else (see
§7), with secrets redacted — `admin.token`, `llm.credentials.kek`, and any key
named `api_key` / `token` / `secret` / `password` / `kek` or ending in `_key`,
at any depth. It carries no version and no build info.

Version and build identity come from `brain_build_info{version=,git_commit=}`
in the metrics exposition, or from `brain-server --version` on the host. There
is no `/v1/info` route.

## 4. Maintenance operations

### Rebuild ANN

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
# → 201 {"entries":104233,"elapsed_ms":8411,"shard":3}
```

Rebuilds the shard's memory HNSW from redb — the authoritative write-time
vectors, not the arena, which the live write path never touches.

**The call is synchronous.** It awaits the rebuild and answers `201` with the
result: entry count, elapsed milliseconds, and the shard. There is no job
handle and no job id, so size the client's timeout to the rebuild rather than
expecting to poll. `shard` is a **query parameter**; omitting it rebuilds shard
0, and an index out of range is a `404`.

There is no progress metric — `brain_hnsw_rebuild_*` is a deferred family
(`crates/brain-server/src/metrics/mod.rs:31-40`). From outside the call, watch
`brain_hnsw_node_count` and `brain_hnsw_tombstone_ratio` for the shard; the
tombstone ratio dropping is the confirmation the rebuild did its job.

### GC

Triggers immediate garbage collection — pruning expired idempotency entries, deleting eligible WAL segments, or reclaiming eligible slots — rather than waiting for the scheduled worker. This is the generic worker run-now control plane: `POST /v1/workers/<name>/run-now` on the admin listener, where `<name>` is `idempotency_cleanup`, `wal_retention`, or `slot_reclamation`. (No dedicated GC route — the run-now action on the owning worker is the mechanism.)

### Vacuum

Compacts the metadata store (redb); may take minutes for large stores. For operator-directed reclamation, take and restore a snapshot (`/v1/snapshots`). redb reclaims freed pages within its own file over time, so an explicit compaction route is a convenience, not a correctness requirement.

## 5. Snapshot operations

### Create a snapshot

```bash
# Snapshot shard 3. The shard is a QUERY parameter, not a body field.
curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots?shard=3'
# → {"id":7,"shard":3}
```

Three things to get right here, because each fails quietly:

- The route takes **no request body**. There is no `name` parameter —
  a snapshot is identified by a numeric `id` the shard assigns, returned in the
  response (`crates/brain-server/src/admin/handlers/snapshot/create.rs:22-24`).
- `shard` is a **query parameter** and a **shard index**, parsed as an integer;
  a non-numeric value is rejected with `invalid shard`.
- **Omitting `shard=` snapshots shard 0**, it does not snapshot every shard.
  The parser defaults to zero rather than erroring
  (`crates/brain-server/src/admin/query.rs:11-23`), so a command meant for the
  whole deployment silently covers one shard. Loop over the indices from
  `GET /v1/shards`.

Creates a consistent snapshot. Brain:

1. Triggers a checkpoint.
2. Copies (or reflinks, if supported) the storage files.
3. Records the snapshot's metadata.

### List snapshots

```bash
curl -s http://127.0.0.1:9092/v1/snapshots
```

Lists snapshots:

```json
[
  {"shard": 0, "id": 7, "taken_at_unix_nanos": 1763212800000000000, "size_bytes": 13207224320},
  {"shard": 1, "id": 4, "taken_at_unix_nanos": 1763190000000000000, "size_bytes": 12884901888}
]
```

The listing walks every shard, so it is the one snapshot route that is not
scoped by `?shard=`. A single shard failing to list fails the whole request
with a generic `500` — the per-shard error carries filesystem paths and redb
internals, so it is logged rather than returned
(`crates/brain-server/src/admin/handlers/snapshot/list.rs:43-53`).

### Restore a snapshot

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots/7/restore?shard=3' \
  -H 'content-type: application/json' -d '{"confirm":true}'
```

Restores one shard from one of its own snapshot bundles. **Destructive** — it
overwrites that shard's `arena.bin`, `metadata.redb` and `wal/`, and the next
spawn replays the bundled WAL to the snapshot LSN.

Four things the route insists on, each a different failure:

- The path segment is the **numeric snapshot id**, the `id` the create call
  returned. A name is `400 snapshot id must be a u64` — there are no snapshot
  names anywhere in the API.
- `?shard=N` selects the shard, and **omitting it restores shard 0**.
- The body must be exactly `{"confirm": true}`; an empty body or anything else
  is a `400`.
- **The shard must be offline.** Restore places files and then lets normal
  recovery run; it never hot-swaps a live mmap or an open redb file. While the
  shard is serving it answers **`409 Conflict`** with the offline-restore
  instruction, after verifying the bundle (BLAKE3 of every file plus a
  `shard_uuid` match) without touching the data directory
  (`crates/brain-server/src/admin/handlers/snapshot/restore.rs:1-17`).

A bundle whose `shard_uuid` does not match the target is refused: restore is
same-shard recovery, not a way to move or clone a shard.

### Delete a snapshot

```bash
curl -s -X DELETE 'http://127.0.0.1:9092/v1/snapshots/7?shard=3'
```

Removes one snapshot. Numeric id, and `?shard=N` — omitting it deletes from
shard 0.

## 6. Worker operations

### List workers

```bash
curl -s http://127.0.0.1:9092/v1/workers
# One shard: curl -s 'http://127.0.0.1:9092/v1/workers?shard=0'
```

`shard` is the **integer index**, not a UUID. The response is an object with a
`workers` array (`crates/brain-server/src/admin/handlers/worker/list.rs:83-100`):

```json
{"workers":[
  {"shard":0,"name":"decay","cycles":41,"processed":1203,"errors":0,"panics":0,
   "pending_work":0,"last_cycle_duration_ms":7,"last_run_unix":1763164800,
   "paused":false}
]}
```

There is no `next_run`: a worker's next tick is its interval from `last_run`,
and the fields that matter for triage are `pending_work` (the backlog estimate),
`errors` / `panics`, and `paused`.

Each worker kind has a **built-in default** interval
(`crates/brain-workers/src/config.rs:152-228`), and eleven of them are
**operator-tunable** through `[workers] *_interval_sec`. The key is resolved
against the kind's default by `WorkersConfig::maintenance_worker_configs()`
(`crates/brain-server/src/config/mod.rs:666-674`), ferried into the per-shard
spawn config (`crates/brain-server/src/lib.rs:761`), and applied per worker by
`register_phase8_workers`, which reads the kind off the instance so a cadence
cannot be paired with the wrong worker
(`crates/brain-server/src/shard/mod.rs:2692-2734`). An omitted key leaves its
worker on the built-in cadence. `access_boost` and the replay `checkpoint` worker have no key — eleven
maintenance workers, nine keys.

Two limits on that tunability:

- **It is restart-only.** The scheduler reads the interval once into `cfg`
  before entering its loop and sleeps on `cfg.interval` every iteration
  (`crates/brain-workers/src/scheduler.rs:377`, `:462`), and `POST /v1/config`
  refuses every key but `monitoring.logging.level`. Changing a cadence means
  editing the file and restarting.
- **It moves only the cadence.** A `[workers]` interval cannot enable or
  disable a worker, change its batch size, or change its max runtime; a test
  asserts each of those separately
  (`crates/brain-server/src/config/mod.rs:2146-2286`).

So `GET /v1/config` reporting a cadence key does describe what the scheduler is
doing — as of the last restart.

`run-now` below is the only way to make a worker act off-cadence without one.

The fan-out is **partial-tolerant and says so**. If some shards answer and
others fail, the status is `207 Multi-Status` with a top-level `errors` array
naming the shards that dropped out — a short worker list never arrives as a
clean `200`. Only an all-shard failure is a `500`.

### Stop / start / run a worker now

```bash
curl -s -X POST http://127.0.0.1:9092/v1/workers/decay/stop
curl -s -X POST http://127.0.0.1:9092/v1/workers/decay/start
curl -s -X POST http://127.0.0.1:9092/v1/workers/decay/run-now
```

The path is `/v1/workers/{name}/{action}`, with `{action}` one of `stop`,
`start`, `run-now`. It takes **no body and no shard parameter**: each shard runs
its own instance of every worker, and the action applies to all of them. The
reply reports how many shards took it:

```json
{"worker":"decay","action":"stop","applied_shards":4,"errors":[]}
```

`stop` pauses the loop's work, not the loop: the worker keeps ticking on its
fixed interval and can be resumed without restarting the shard. `start` also
kicks the wake channel, so a resumed worker runs its next cycle without waiting
out the current sleep.

`run-now` is the only way to make a worker act off-cadence. For a worker whose
interval is longer than an incident — the snapshot worker's hour, the daily
sweepers — `run-now` is the remedy, not a config change.

#### The C0 guard — three workers that cannot be paused

```bash
$ curl -s -X POST http://127.0.0.1:9092/v1/workers/extractor/stop
worker `extractor` is C0 always-on and cannot be paused, resumed, or run on demand
```

`extractor`, `forget_cascade` are
refused with `403` for every one of the three actions
(`crates/brain-server/src/admin/handlers/worker/mod.rs:31-36`). They are the
write/read-coherence set: extraction populates the typed graph that
entity-anchored reads fuse over, and pausing it makes those reads quietly answer
from an incomplete graph. A degradation nothing reports is worse than a refusal.

Every other registered worker is controllable, and the controllable set is
derived from the scheduler's **live registration snapshot** rather than a
hand-maintained list — so a newly added maintenance worker is controllable the
day it lands, and no C0 worker becomes pausable by being left off a list. An
unregistered name, including `consolidation` and `statement_embed`, returns
HTTP 400 with an `application/problem+json` response whose detail is
`` unknown worker `<name>` `` (see
`crates/brain-server/src/admin/handlers/worker/control.rs:52-70`).

## 7. Configuration operations

### Reload configuration

```bash
curl -s -X POST http://127.0.0.1:9092/v1/config/reload
```

Reloads configuration from disk. Some settings reload live; others require restart.

### Get configuration

```bash
curl -s http://127.0.0.1:9092/v1/config
# Single key / subtree: curl -s 'http://127.0.0.1:9092/v1/config?key=workers.decay_interval_sec'
```

Returns the current configuration. With a `key` parameter, returns just that key.

### Set configuration — one key

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/config?key=monitoring.logging.level&value=debug'
```

The route is `POST /v1/config` — the same path as the `GET`, distinguished by
method, and it takes the key and value as **query parameters**, not a JSON
body. There is no `/v1/config/set`.

**`POST /v1/config` sets one key: `monitoring.logging.level`**
(`crates/brain-server/src/admin/handlers/config/set.rs:27`). Every other key
answers `501` with a `restart-required` marker naming the key, rather than a
no-op success — a configuration call that reports success and changes nothing
is worse than a refusal, because the operator stops looking. Change anything
else in the file and restart.

Raising the log level live is the case that has to work without a restart: it
is what an operator reaches for while an incident is in progress, and
restarting the process to see more of it destroys the state they were trying to
observe. `BRAIN_LOG` sets the same filter at boot.

### Telemetry

`GET /v1/telemetry` returns the current switches as HTTP 200 JSON.
`PUT /v1/telemetry` takes a partial JSON object with the same fields. It
updates supplied values without a restart, preserves omitted values, and
returns the resulting view as HTTP 200 JSON. Both methods require admin
authentication.

```json
{
  "counters": true,
  "tracing": false,
  "sample_ppm": 10000,
  "slow_threshold_us": 250000
}
```

`counters` and `tracing` are booleans. `sample_ppm` is an integer in
`0..=1000000`. `slow_threshold_us` is an unsigned 32-bit integer in
microseconds. Out-of-range values return HTTP 400 naming the field.

The initial switch values and shard ring capacity are loaded at boot.
`[monitoring.tracing].enabled` supplies the initial tracing switch and
defaults to false.

```toml
[monitoring.telemetry]
counters = true
span_ring_capacity = 4096
sample_ppm = 10000
slow_threshold_us = 250000
```

`span_ring_capacity` is per shard and must be a power of two of at least 2.
Invalid settings refuse startup and name the key. Ring capacity is a boot
setting. Use the telemetry endpoint to change the four runtime fields.

## 8. Audit operations

### Query audit log

```bash
# By time window. since/until are UNIX NANOSECONDS, not dates.
curl -s -G http://127.0.0.1:9092/v1/audit \
  --data-urlencode 'by=time' \
  --data-urlencode 'since=1762000000000000000' \
  --data-urlencode 'until=1763000000000000000' \
  --data-urlencode 'limit=100'

# By memory — always single-shard, since a MemoryId encodes its owner.
curl -s -G http://127.0.0.1:9092/v1/audit --data-urlencode 'by=memory' \
  --data-urlencode 'memory=<hex MemoryId>'
```

`by=` is required and selects the index: `memory` (`memory=<hex MemoryId>`),
`extractor` (`extractor=<u32>`), `time` (`since`/`until` over the extractor
audit) or `resolution` (`since`/`until` over the entity-resolution audit).
`since` defaults to `0` and `until` to `u64::MAX`; `limit` defaults to 100 and
caps at 1000; `cursor=` pages.

**There is no `space=` selector**, and no per-tenant scoping of any kind: the
admin token owns the deployment, so the route is deployment-wide. With
`?shard=N` omitted it fans out to every shard and merges into the global order
the selected index implies, carrying a compound cursor bound to the shard count
the query used. The token carries a type marker and one position per shard.
A position is exhausted, at the start, or at a timestamp and audit ID. Invalid
framing, trailing bytes, and a different shard count return HTTP `400`.
The namespace a row is billed to is a **field on the row**, which is how a
per-tenant total is produced without a tenant filter
(`crates/brain-server/src/admin/handlers/audit/mod.rs:1-46`).

### Export audit log

```bash
curl -s -G http://127.0.0.1:9092/v1/audit/export \
  --data-urlencode 'by=time' \
  --data-urlencode 'since=1762000000000000000' > audit.json
```

A **`GET`** over the same selection, and it writes nothing: there is no
`output` field and no server-side file. The rows come back in the response, so
redirect it yourself. It ignores `limit`, walks fixed 1000-row pages
internally, and returns up to 100 000 rows in one array — a `next_cursor` only
if that ceiling is hit.

## 9. Diagnostic operations

### Profile — not implemented

```bash
$ curl -s -X POST http://127.0.0.1:9092/v1/diagnostics/profile   # → 501
```

The route is registered and answers `501` with a deferred marker
(`crates/brain-server/src/admin/handlers/diagnostics/profile.rs`): an in-process
CPU profiler for a shard's Glommio executor is not built.

Profile from outside the process instead — `perf record` / `perf top` against
the `brain-shard-<id>` thread, which is named precisely so it can be picked out
(`crates/brain-server/src/shard/mod.rs:3164`).

**Target the thread, not a core.** A shard's executor is `Placement::Unbound`
and no configuration key asks for a pinned shard
(`crates/brain-server/src/shard/mod.rs:2948-2952`), so the shard can be
scheduled anywhere and a hot core does not identify a hot shard.

### Debug snapshot

```bash
curl -s 'http://127.0.0.1:9092/v1/diagnostics/debug-snapshot?shard=3' > debug.json
```

A **GET** with a query parameter — no body, and no `output` field; the snapshot
comes back in the response, so redirect it to a file yourself
(`crates/brain-server/src/admin/router.rs:266-272`,
`crates/brain-server/src/admin/handlers/diagnostics/debug_snapshot.rs:1-17`).

It captures a **partial** snapshot of one shard's runtime state, and says so:
the response carries `"partial":true` and a `deferred` array naming the fields
that are not populated. What it does carry is the worker scheduler snapshot,
`pending_requests` from the dispatch-queue depth, `derivation_queue` from the
extraction backlog, and an in-memory state summary from the HNSW and storage
stats — which is where a **live** entry count comes from, since no metric
reports one.

`pending_requests` and `derivation_queue` are deliberately separate: the first
is requests waiting milliseconds for the executor, the second is memories
waiting minutes to hours to become graph.

As with the other `?shard=` routes, omitting the parameter reports on shard 0.

For deep debugging, paired with `perf` from outside the process.

## 10. Space operations

### List spaces / space stats — not routed

```bash
$ curl -s -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
    http://127.0.0.1:9092/v1/spaces                      # → 404
$ curl -s -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
    http://127.0.0.1:9092/v1/spaces/<space-id>           # → 404
```

The admin plane registers no `/v1/spaces` route: an authenticated `GET` or
`DELETE` on either path answers `404` (test `admin_space_routes_are_absent`,
`crates/brain-server/tests/admin.rs`) with the router's `no such route`
Problem:

```json
{"type":"https://errors.arc-labs.ai/resource/not-found","title":"Not Found","status":404,"detail":"no such route","code":"resource.not_found","instance":"/v1/spaces","trace_id":"<request id>"}
```

`trace_id` repeats the response's `x-request-id` header. The operator gate runs
before routing, so the same requests without the header answer `401` with
`WWW-Authenticate: Bearer`, as every `/v1` path does:

```json
{"type":"https://errors.arc-labs.ai/auth/missing-key","title":"Unauthorized","status":401,"detail":"admin requests require Authorization: Bearer <admin token>","code":"auth.missing_key","instance":"/v1/spaces","trace_id":"<request id>"}
```

A header with the wrong token answers `401` with code `auth.invalid_key` and
detail `invalid admin credentials`.

Per-space numbers come from the tenant's
own wire reads (`SPACE_LIST`, `MEMORY_LIST`) rather than from the admin plane.

A space's own identity is still one-way: `space_id` is the `UUIDv5` derived
from the structured string, so the registry row is the only place the string
survives.

### Delete a space

Space deletion is the native data-plane operation `SPACE_DELETE` (opcode
`0x0072`, handled by `handle_space_delete` in
`crates/brain-ops/src/handlers/space.rs`). It takes no space name: it erases
the caller's *own* space, resolved from the API key or `act_as`. It needs a
data-plane key with the `FORGET` permission and no admin secret.

The caller's key selects the space. The native response includes its server
request ID and receipt in the response envelope.

brain-edge exposes the same operation as `DELETE /v1/spaces`, with no id in the
path: it deletes the caller's own space.

The erase is a hard erase, committed through the writer (WAL before ack). The
response is `{space, existed, memories_forgotten}`, where `existed` is false
when the space had no registry row to remove. `SPACE_CREATE` refuses to re-create a deleted name with
`StateConflict`.

There is **no confirmation field and no dry run**. Treat the call itself as the
point of no return.

There is no agent-level admin surface. "Agent" names the client application, not a storage scope; the thing an operator lists, inspects and deletes is a **space**.

## 10a. Extraction and backfill operations

Two distinct routes, easy to confuse:

```bash
# One-shot re-enqueue: push a selector's memories back onto the extraction queue.
curl -s -X POST http://127.0.0.1:9092/v1/extract/backfill -d '{"selector":{"all":{}}}'

# The durable, checkpointed, cancellable BackfillWorker.
curl -s -X POST   http://127.0.0.1:9092/v1/backfill -d '{"scope":{"all":{}},"extractor_ids":[],"dry_run":false}'
curl -s           http://127.0.0.1:9092/v1/backfill
curl -s -X DELETE http://127.0.0.1:9092/v1/backfill/<backfill-id>
```

`POST /v1/extract/backfill` is fire-and-forget: it reports how many memories it enqueued and skipped, and then the normal ExtractorWorker drains them. `POST /v1/backfill` drives the resumable worker — per-`(memory, extractor)` checkpoints, progress accounting, and a cancel verb. Use the first for a small nudge, the second for a real re-extraction run.

Related single-record repair:

```bash
# Un-tombstone a soft-forgotten memory (reverts the FORGET cascade).
curl -s -X POST http://127.0.0.1:9092/v1/memories/<memory-id>/restore

# Open-vocabulary predicates awaiting curation.
curl -s http://127.0.0.1:9092/v1/schema/review

# Rebuild a named index (distinct from /v1/rebuild-ann, which rebuilds the HNSW).
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild?index=tantivy_memory&shard=3'
```

Both parameters are query parameters. Missing or empty `index` returns HTTP
400 with detail `missing required ?index= parameter`. The canonical targets
and accepted aliases are listed below
(`crates/brain-server/src/admin/handlers/rebuild.rs:66-116`).

| Target | Aliases |
| --- | --- |
| `memory_hnsw` | `memory`, `ann` |
| `entity_hnsw` | `entity` |
| `all` | |
| `tantivy_memory` | `memory_text`, `lexical_memory` |
| `tantivy_statement` | `statement_text`, `lexical_statement` |

`all` rebuilds the memory and entity HNSW indexes. Either Tantivy target
rebuilds both lexical indexes (`crates/brain-server/src/shard/mod.rs:3208-3245`).

Unknown targets return HTTP 400 with an `application/problem+json` response
whose detail is `unknown index: expected one of memory_hnsw, entity_hnsw, all, tantivy_memory, tantivy_statement`.
Omitting `shard` selects shard 0. The HTTP 201 response echoes the requested
target and reports the shard, entry count and elapsed milliseconds, for example
`{"index":"tantivy_memory","entries":N,"elapsed_ms":M,"shard":3}`.

## 11. Shard operations

### List shards

```bash
$ curl -s http://127.0.0.1:9092/v1/shards
{"shards":[{"index":0,"shard_id":0},{"index":1,"shard_id":1}]}
```

The one implemented shard route (`crates/brain-server/src/admin/handlers/shard/list.rs`).
It reports the shards this process is running and their runtime ids, and nothing
else — no per-shard counters. Per-shard storage numbers come from `/metrics`,
where every storage and HNSW gauge carries a `shard` label.

### Create / delete a shard — not implemented

```bash
$ curl -s -X POST   http://127.0.0.1:9092/v1/shards        # → 501
$ curl -s -X DELETE http://127.0.0.1:9092/v1/shards/0      # → 501
```

Both routes are registered and both answer `501` with a deferred marker
(`crates/brain-server/src/admin/handlers/shard/create.rs`,
`.../shard/delete.rs`). The shard tier is not elastic: `shard_count` is settled
when the data directory is created, recorded in `layout.json`, and checked on
every open — a `MemoryId` encodes its shard, so serving a directory with a
different count would route every existing id at a shard that does not hold it.

The routes exist rather than 404 so that an operator reaching for expansion is
told it is deferred instead of guessing whether they have the path wrong.
Changing the shard count means a new data directory and a re-ingest; see
[`spec/16_sharding/05_rebalancing_and_replication.md`](../16_sharding/05_rebalancing_and_replication.md) §2.

## 12. Authentication

Admin operations require an admin token, passed as a bearer header:

```bash
export BRAIN__ADMIN__TOKEN="..."
curl -s -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" http://127.0.0.1:9092/v1/shards
```

**One secret, compared whole.** `[admin] token` (or `BRAIN__ADMIN__TOKEN`) is a single string; every `/v1/*` route is gated on a constant-time comparison against it (`authenticate` in `crates/brain-server/src/admin/router.rs`). There is no per-operator token list and no scoping: a request either presents that one secret and may do everything on the admin plane, or it is refused. Fail-closed — with no token configured the listener does not start.

Mint and revoke data-plane keys through the API-key routes, which need the same secret:

```bash
# Mint a key. space_id_hex is required: it is the 16-byte space id as 32 hex
# chars, and it is what every operation issued on this key gets stamped with.
curl -s -X POST http://127.0.0.1:9092/v1/api-keys \
  -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
  -H 'content-type: application/json' \
  -d '{"space_id_hex":"00000000000000000000000000000001",
       "namespace":"acme",
       "permissions":["ENCODE","RECALL"]}'
# Revoke a key, by the hex of its BLAKE3 hash
curl -s -X DELETE http://127.0.0.1:9092/v1/api-keys/<key-hash-hex> \
  -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN"
```

`permissions` is either a list of names or a raw `u32` bitfield. Names are matched case-insensitively and cover **exactly twelve** values — the single bits `ENCODE`, `RECALL`, `FORGET`, `LINK`, `SCHEMA_UPLOAD`, `ADMIN`, `ACT_AS`, `LLM_CREDENTIAL`, plus the bundles `STANDARD_SPACE`, `READ_ONLY`, `READ_WRITE` and `FULL` (`crates/brain-server/src/admin/handlers/api_keys.rs:72-98`). An unknown name is refused rather than silently dropped — there is **no `SUBSCRIBE` permission**, so naming one is a `400`.

The body's whole field set is `namespace` and `permissions` (required),
**exactly one** of `space` or `space_id_hex`, and the optional `org_id_hex`,
`user_id_hex`, `may_act` and `service_principal` (`MintBody` in
`crates/brain-server/src/admin/handlers/api_keys.rs`). `space` is the structured
space string, which the server folds into the 16-byte id with the same
derivation `act_as` uses, so an operator never computes a UUIDv5 by hand;
`space_id_hex` names that id directly. Supplying both, or neither, is refused.
The **nil space id is refused** either way — "nil space id is reserved and a key
must name a real space" — because the all-zero id is byte-identical in every
namespace and so can never be the half that separates tenants.
`org_id_hex` is a reserved audit tag only; it carries no identity or
authorization meaning.
The reply carries the raw secret once and never again — capture it at mint, because
it is unrecoverable afterwards.

**There is no `agent` field and no `user` field on the mint body.** A key names
a space, and the space is the identity; `user_id_hex` and `org_id_hex` are
16-byte audit tags, not identity or authorization fields. The body is not
`deny_unknown_fields`, so an invented `"agent"` key
is silently ignored rather than refused — which is why it is worth stating.

#### The `ACT_AS` permission and the `may_act` allowlist

`permissions` may include `"ACT_AS"` — the service-principal grant that lets a
key run data-plane ops **on behalf of another identity** via the per-request
`act_as` field (defined in
[`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md)
§"Per-request identity (`act_as`)"; backed by the permission bit
`ACT_AS = 1 << 6`). It is held only by a trusted service principal — an edge or
gateway — never a normal agent key.

An `ACT_AS` key MUST carry a **`may_act` allowlist**: the set of namespaces the
principal may impersonate within. It is stored as a field on the key's row in
the `api_keys` table (`crates/brain-metadata/src/tables/api_keys.rs:102`,
alongside `namespace` and `permissions`), and Brain
honors an `act_as` request **only** when the target namespace is in this
allowlist. A principal can never act as a namespace outside its `may_act` set,
and the mint never crosses its own namespace boundary — cross-tenant isolation
stays absolute. Unbounded impersonation, as Kubernetes offers it, is a
God-credential; the `may_act` allowlist is the bound that avoids it.

A single **`"*"` entry** is the **wildcard grant**: the principal may act as
*any* namespace. This is the trusted multi-tenant front-door case — a
gateway/edge that fronts every tenant cannot enumerate an allowlist that grows
with each new signup, so it holds `["*"]` and Brain admits any target namespace
(exactly as a fixed allowlist admits its named members). Named entries and the
wildcard compose: `["*"]` grants all, `["acme", "globex"]` grants those two.
The wildcard is the deliberate, auditable escape hatch for a front-door
principal; it does **not** relax the per-request effective-identity isolation —
each `act_as` op still runs strictly as its own `(namespace, space)`, and the
dual-principal audit records that a `"*"` service key performed it. Grant `"*"`
only to a genuinely trusted service principal, reached over mTLS or a private
transport, never to a tenant key.

```jsonc
// Mint an edge/gateway service principal that may act for two named tenants:
{
  "space_id_hex": "00000000000000000000000000000001",
  "namespace": "edge",                  // the principal's own home namespace
  "permissions": ["ENCODE", "RECALL", "FORGET", "ACT_AS"],
  "may_act": ["acme", "globex"],        // namespaces it may impersonate within
  "service_principal": true
}

// Or a front-door principal that may act for ANY tenant (multi-tenant SaaS):
{
  "space_id_hex": "00000000000000000000000000000001",
  "namespace": "edge",
  "permissions": ["ENCODE", "RECALL", "FORGET", "ACT_AS"],
  "may_act": ["*"],                     // wildcard, resolved per request
  "service_principal": true
}
```

`service_principal: true` is required for the wildcard: it defaults to `false`,
and the customer-facing path refuses `may_act = ["*"]` without it, since a
wildcard customer key is a cross-tenant hole
(`crates/brain-server/src/admin/handlers/api_keys.rs:54-61`).

**Observability.** Emit and track `act_as` ops per
`(service_principal → target namespace)`. A sudden fan-out — one principal
acting across many namespaces, or across namespaces it rarely touches — is the
signature of a compromised edge fanning across tenants; alert on it. This is the
analogue of Kubernetes impersonation auditing.

### 12.1 Scope-bound API keys

Authentication is **mandatory** on every data-plane connection, and identity is derived 100% from the key. There is no anonymous mode, no default space, and no default namespace. The server reads the connection's effective `(namespace, space, permissions)` — plus a non-authoritative `user_id` audit tag — from the key resolved at AUTH; it never trusts a client-supplied `space_id` or `namespace` on the wire. A connection with no key, an unresolvable key, or a revoked key is rejected at AUTH (`Unauthenticated`).

Minting binds the scope to the key at issuance time. The body's real shape:

```jsonc
{
  "space_id_hex": "...",      // 16-byte space id as 32 hex chars; the identity
  "namespace": "acme",        // tenant boundary; interned (created) if new
  "user_id_hex": "...",       // optional 16-byte, non-authoritative audit tag
  "permissions": ["ENCODE", "RECALL"]
}
```

The scope the connection ends up carrying is `(namespace, space,
permissions)`, derived from this row at AUTH.

This closes the impersonation surface: an authenticated client bound to one space cannot construct a request claiming a different space (or another namespace) and have the server honor it. Every shard-side handler reads the bound scope from the connection's session state, not from the request payload. The one sanctioned exception is `act_as`, which needs the `ACT_AS` bit and stays inside the key's `may_act` allowlist.

**Provisioning is the only way identity enters the system.** Minting a key creates/interns its namespace and binds its space; the data plane never creates identity. The mint route itself is gated by the operator admin secret (above), so identity creation is an operator privilege, not a tenant one.

The key store is its own redb file, `api_keys.redb`, directly under the data
directory rather than inside any shard: the table definitions and the
`ApiKeyRow` are `crates/brain-metadata/src/tables/api_keys.rs`, and the mint /
resolve / revoke flow is `crates/brain-metadata/src/api_keys/mod.rs`. The HTTP
surface over it is `crates/brain-server/src/admin/handlers/api_keys.rs`, and
operator UX for key rotation rides on the `/v1/api-keys` routes.

## 13. Dry runs

**The destructive operations have no dry-run mode.** `SPACE_DELETE` carries no
`dry_run` field; it deletes. It is a data-plane operation authorised by a key
with `FORGET`, not an admin route, and the admin listener stays on loopback
because its secret guards the destructive admin routes.

Where a dry run does exist, it is a worker control, not an HTTP flag. Two
sweepers take `dry_run` in their config sections and log what they would reclaim
instead of reclaiming it — the supersession sweeper
(`crates/brain-server/src/config/mod.rs:730`) and the predicate GC
(`:777`):

```toml
[workers.predicate_gc]
enabled = true
dry_run = true

[workers.supersession_sweeper]
enabled = true
dry_run = true
```

That is where a dry run earns its keep — a sweeper decides what to delete from a
rule, and the rule is what an operator wants to check. An explicit `DELETE` of a
named space has nothing to preview: the operator already named the thing.

## 14. Scriptable output

Responses are JSON — ready for scripts. Pipe through `jq`:

```bash
curl -s -H "Authorization: Bearer $BRAIN__ADMIN__TOKEN" \
  http://127.0.0.1:9092/v1/shards | jq .
# {"shards":[{"index":0,"shard_id":0}, ...]}
```

Note the shape: `/v1/shards` returns an **object** with a `shards` array, not a
bare array, so `jq '.shards[]'` rather than `jq '.[]'`. Per-shard counters are
not in it — those are `/metrics` gauges carrying a `shard` label.

## 15. Output piping

The admin API composes with standard Unix tools. Every call needs the bearer
header, so export it once:

```bash
export BRAIN__ADMIN__TOKEN="..."
auth=(-H "Authorization: Bearer $BRAIN__ADMIN__TOKEN")

# Which workers are registered, and when each last ran:
curl -s "${auth[@]}" http://127.0.0.1:9092/v1/workers | jq .

# Run every reclamation worker now, in order:
for w in idempotency_cleanup wal_retention slot_reclamation; do
  curl -s "${auth[@]}" -X POST "http://127.0.0.1:9092/v1/workers/$w/run-now"
done
```

Fan-out over spaces is not scriptable from here: the admin plane has no space
listing (§10), so there is no id list to pipe. Per-space numbers come from the tenant's
own wire reads.

## 16. The "background ops" tracking

**There are no job ids on this plane.** No admin route returns one, and no
status route would accept one. Long operations are of two kinds:

- **Synchronous.** `POST /v1/rebuild-ann` and `POST /v1/rebuild` await the
  rebuild and answer `201` with the result; the snapshot routes answer with the
  snapshot's numeric id. The client's timeout, not a poll loop, is what has to
  be sized for them.

  ```bash
  $ curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
  {"entries":104233,"elapsed_ms":8411,"shard":3}
  ```

- **Worker-backed and separately queryable.** `POST /v1/backfill` drives the
  durable BackfillWorker, `GET /v1/backfill` reports its progress, and
  `DELETE /v1/backfill/<id>` cancels. That is the one resumable, cancellable,
  pollable admin operation, and its id is a backfill id rather than a generic
  job handle.

Everything else is observed through metrics: a rebuild's effect through
`brain_hnsw_node_count` and `brain_hnsw_tombstone_ratio` dropping for that
shard, an extraction nudge through `brain_extraction_queue_depth`. There is no
rebuild-progress metric.

## 16.5. Identity binding for admin keys

Admin operations authenticate with the operator admin secret, which is a different object from a data-plane API key: the secret is a bearer token on an HTTP listener, a data-plane key is presented in the wire AUTH frame and resolves to `(namespace, space, permissions)`.

The admin secret carries **no scope claims**. It is unscoped by construction — one secret, all of `/v1/*` — which is why the listener stays on loopback and why a leaked admin token is a full deployment compromise rather than a bounded one. Scoped operator credentials would need a second credential store on the admin plane and do not exist.

The consequence for callers: an admin route's `space_id` or `shard_id` argument is not checked against claims, because there are none to check against. It is checked for existence and range only.

**So there is no such thing as an admin credential scoped to one space.** A
holder of the secret can rebuild any shard's index and delete any space; the
only authorization decision on the plane is whether the presented bearer token
equals the configured one, compared in constant time. Nor is the action
attributed: the audit trail records extraction and entity resolution, not
operator operations (§17), so reviewing an admin action after the fact means
the process log, not the audit tables.

Data-plane key rotation and revocation flow through the `/v1/api-keys` routes
and take effect on subsequent AUTH attempts. The **admin secret itself** has no
rotation route: it is `[admin] token` / `BRAIN__ADMIN__TOKEN`, so rotating it
is a config change and a restart.

## 17. Admin operations are NOT audit-logged

**There is no audit of admin operations.** Nothing records who called which
admin route, with what parameters, to what result. No `actor` field exists,
because the plane has one unscoped secret and no notion of an operator
identity.

What the audit trail records is **extraction and entity resolution** — which
extractor ran against which memory, at which extractor and schema version,
with what outcome, cost and outputs, plus the namespace it is billed to. See
[17.01 Signals](01_signals.md) §28 for the row shape and
[`00_purpose.md`](00_purpose.md) §11 for what it does and does not prove.

A deployment that needs operator-action audit gets it where the call is made:
the process log, or a proxy in front of the admin listener recording the
requests it forwards. Nothing inside Brain provides it.

---

*Continue to [`05_runbooks.md`](05_runbooks.md) for runbooks.*
