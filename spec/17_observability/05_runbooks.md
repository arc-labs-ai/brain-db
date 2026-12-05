# 17.05 Runbooks

Step-by-step procedures for common operational situations.

> **Two things to know before following any of these.** Brain has **no CLI**:
> the only command-line flags are `--config <PATH>`, `--version` / `-V` and
> `--help` / `-h`, and any other argument is a hard error
> (`crates/brain-server/src/lib.rs:1048-1077`). And **every admin parameter is
> a query parameter**, not a JSON body — a body sent to one of those routes is
> read and discarded, and `?shard=` defaults to shard 0.
>
> Latency figures in these runbooks are **targets**. No percentile has been
> measured on Brain.

---

## RB-1: Brain doesn't start

### Symptoms
Process exits at startup. Logs show errors.

### Common causes

- Configuration error.
- Missing or corrupted data files.
- Port in use.
- Insufficient permissions.

### Steps

1. Check logs. **Brain writes no log files** — it logs to stdout, so read them
   where the supervisor put them:
   ```bash
   journalctl -u brain --no-pager -n 200       # systemd
   docker logs --tail 200 <container>          # container runtime
   ```

2. If "config error": the message names the offending key or parse failure.
   **There is no `--check-config` flag** — an unrecognised argument is itself a
   startup failure. Validate by parsing the TOML and then by starting the
   server, which loads config before touching the data directory:
   ```bash
   python3 -c 'import tomllib,sys; tomllib.load(open(sys.argv[1],"rb"))' /etc/brain/config.toml
   brain-server --config /etc/brain/config.toml      # fails fast on a bad key
   ```
   Every config struct is `#[serde(deny_unknown_fields)]`, so a misspelled or
   invented key is a parse error rather than an ignored line — including
   whole invented sections such as `[replication]`.

3. If "address already in use":
   - Find conflicting process: `lsof -i :9090`
   - Kill or reconfigure port.

4. If the startup error names `storage.shard_count`:
   the data directory was created with a different count and `layout.json` says
   so. Set `storage.shard_count` to the **recorded** value the error quotes, or
   point at an empty directory. Do not rename shard directories into agreement
   — the directory name is the routing position.

5. If "data directory missing":
   - Verify `data_dir` in config exists and is writable.
   - For a fresh deployment, point `data_dir` at an empty writable directory
     and start; Brain initializes `layout.json` and the per-shard files on
     first boot.

6. If "file corruption" or "WAL gap":
   - **Stop**. Don't bring up; risk data loss.
   - **The restore route is not reachable here.** The admin listener binds
     *after* every shard has spawned and recovered, so a process that will not
     start never serves `/v1/*`. And restore requires the target shard to be
     offline anyway — it answers `409 Conflict` against a live one.
   - Restore is therefore an **offline, filesystem** operation on a stopped
     server: place the bundle's `arena.bin`, `metadata.redb` and `wal/` into
     `<data_dir>/<shard_id>/`, confirming the bundle manifest's `shard_uuid`
     matches that directory's `shard.uuid`, then start the server and let
     normal recovery replay the bundled WAL. Snapshots are listed and taken
     over HTTP; this last step is not.
   - Investigate the cause.

### Escalate if
Issue not resolved by above steps. Capture full logs and pre/post state for engineering.

---

## RB-2: High latency on a shard

### Symptoms
`BrainHighLatency` alert — p99 above the shipped **target** threshold of 50 ms,
sustained for 10 minutes. The threshold is a design goal, not a level Brain has
been measured at, so re-set it from this deployment's own baseline before
treating a breach as a regression.

### Steps

1. Identify which operations are slow:
   ```
   histogram_quantile(0.99, sum by (le, op) (rate(brain_request_duration_ms_bucket[5m])))
   ```
   The `by` clause belongs to the inner aggregation, not after
   `histogram_quantile`, and the buckets need `rate()` — a quantile taken over
   raw cumulative buckets answers "since process start", not "right now".
   `op` is the only label on this family besides `le`; there is no `shard`
   label on the request metrics, so a shard cannot be selected here. Pin the
   shard by scraping that instance, or use the per-shard families below.

2. Check for resource exhaustion:
   - CPU: `top`. (`brain_executor_latency_ms` is deferred, not emitted.)
   - Memory: `process_memory_resident_bytes`.
   - Disk I/O: `iostat -x 1`.

3. Check for HNSW degradation:
   ```
   brain_hnsw_tombstone_ratio{shard="<id>"}
   ```
   Above 0.30 the maintenance worker rebuilds on its own, so a ratio sitting
   above it means the worker is not running — check that before rebuilding by
   hand. Between 0.15 and 0.30 the worker logs and does nothing, and a manual
   rebuild is the only remedy. **`shard` is a query parameter and the call is
   synchronous**, so size the client timeout to the rebuild:
   ```bash
   curl -s --max-time 900 -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
   # → 201 {"entries":104233,"elapsed_ms":8411,"shard":3}
   ```
   `brain_hnsw_recall_estimate` is not emitted, and the internal value it would
   carry is hardcoded to `1.0`
   (`crates/brain-workers/src/workers/hnsw_maint.rs:211`), so the tombstone
   ratio is not just the best available signal — it is the only one. It is also
   the right proxy: tombstones are what leave neighbour lists pointing at
   deleted nodes.

4. Check for embedder slowness. The `brain_embedder_*` family is deferred and
   not emitted; an embedder stall surfaces as encode latency:
   ```
   histogram_quantile(0.99, sum by (le) (rate(brain_request_duration_ms_bucket{op="encode"}[5m])))
   ```
   If embedding is the bottleneck, `[embedder] cache_size` is the only knob a
   deployment has: the request-path batch window's width is compiled in, and
   the intra-op width is derived from the core and shard counts at startup.

5. Check for a hot agent. There is no metric path to this: `space_id` is never
   a metric label and neither is `shard` on the request family, so no PromQL
   query can attribute traffic to a tenant. Per-space attribution comes from
   the request logs: every dispatched request opens a `client.request` span
   carrying `brain.space_id` — the effective identity, with the acting
   principal recorded alongside it under delegation
   (`crates/brain-server/src/network/dispatch.rs:873-885`). Run the log
   stream through `jq`, counting that field, to rank callers. The audit trail
   answers the same question over a longer window. The
   cardinality rule behind this is deliberate, not an omission — a `space_id`
   label on a counter multiplies every series by the tenant count.

6. If still unresolved: profile the shard thread from outside the process.
   `POST /v1/diagnostics/profile` answers `501` — the in-process Glommio
   profiler is not built. Shard threads are named `brain-shard-<id>`
   (`crates/brain-server/src/shard/mod.rs:3164`), and `perf -t` takes a
   **thread id**, not a pid, so resolve the tid first:
   ```bash
   pid=$(pgrep -f brain-server | head -1)
   tid=$(ps -L -o tid=,comm= -p "$pid" | awk '$2=="brain-shard-0"{print $1}')
   perf record -g -t "$tid" -- sleep 30
   perf report --sort symbol
   ```
   To profile the whole process instead, use `-p "$pid"`. Shard executors are
   **not** CPU-pinned, so a hot core does not identify a hot shard — pick the
   thread from the per-shard metrics, not from `top`.

### Escalate if
Issue not resolved within 30 minutes. Capture profile, dashboards, recent changes.

---

## RB-3: Memory pressure / OOM

### Symptoms
`BrainMemoryPressure` alert. Process resident memory > 85%. Risk of OOM kill.

### Steps

1. Identify which shard is heavy. Resident memory is a whole-process figure —
   Brain is one process with per-core shards, so there is no per-shard RSS to
   rank. Rank the per-shard footprint gauges instead:
   ```
   topk(3, brain_arena_used_bytes)
   topk(3, brain_hnsw_node_count)
   ```
   Then read the process total alongside them:
   ```
   process_memory_resident_bytes
   ```

2. Check for an ongoing rebuild. `brain_hnsw_rebuild_in_progress` is deferred
   and not emitted; the emitted signal is the maintenance worker's cadence:
   ```
   brain_worker_last_run_unixtime{shard="<id>",worker="hnsw_maintenance"}
   brain_worker_cycles_total{shard="<id>",worker="hnsw_maintenance"}
   ```
   A rebuild in flight means the resident graph is doubled for its duration;
   wait for it and memory will drop.

3. Check arena and HNSW sizes:
   ```
   brain_arena_used_bytes
   brain_hnsw_node_count
   ```
   If grown unexpectedly: investigate write rate.

4. Check for memory leaks:
   - Compare current vs historical baseline.
   - If growing without proportional data growth: possible leak.

5. Mitigations:
   - **Short-term**: restart Brain. Memory drops; recovery from WAL.
   - **Medium-term**: scale up RAM, and raise `[embedder] cache_size` /
     `[shard] arena_capacity_bytes` deliberately rather than letting them
     default into the headroom you just bought.
   - **Long-term**: a **new data directory at a higher `[storage] shard_count`,
     plus a re-ingest**. The count is recorded in `layout.json` and cannot
     change under an existing directory, and `POST /v1/shards` answers `501`,
     so "shard the data" is not an in-place operation.

6. If imminent OOM:
   - Engage backup capacity.
   - Restart Brain ASAP.

### Escalate if
Memory growth is unexplained. Likely a Brain bug worth investigation.

---

## RB-4: Disk filling

### Symptoms
`BrainDiskFilling` alert. Projection: full within 24 hours.

### Steps

1. Identify largest consumers:
   ```bash
   du -sh /var/lib/brain/data/*
   ```

2. Check WAL size:
   ```
   brain_wal_size_bytes
   ```
   If large: the WAL retention worker may be stuck. Force its cycle — this is
   how an operator deletes eligible WAL segments now rather than waiting for
   the scheduled one. **The worker-control routes take no body and no shard
   parameter**; each shard runs its own instance and the action applies to all
   of them:
   ```bash
   curl -s -X POST http://127.0.0.1:9092/v1/workers/wal_retention/run-now
   # → {"worker":"wal_retention","action":"run-now","applied_shards":4,"errors":[]}
   ```
   See [§17.04](04_admin_ops.md) for the generic
   `POST /v1/workers/<name>/<action>` control plane.

3. Rank per-shard footprint. **`GET /v1/spaces` answers `501`** — it needs a
   `space_id` secondary index that does not exist — so there is no per-space
   listing to sort. Use the per-shard gauges and the filesystem:
   ```promql
   topk(3, brain_arena_used_bytes)
   topk(3, brain_wal_size_bytes)
   topk(3, brain_metadata_size_bytes)
   ```
   For per-space attribution, read the request logs (every dispatched request's
   span carries `brain.space_id`) or the audit trail.

4. Mitigations:
   - Free WAL: `POST /v1/workers/wal_retention/run-now`. There is no separate
     "GC route" and no `wal` GC action — the run-now action on the owning
     worker is the whole mechanism.
   - Free retired slots: `POST /v1/workers/slot_reclamation/run-now`.
   - Delete old snapshots: `curl -s http://127.0.0.1:9092/v1/snapshots` to
     list, then `curl -s -X DELETE 'http://127.0.0.1:9092/v1/snapshots/<id>?shard=<N>'`
     — a **numeric** id and an explicit shard, since omitting it deletes from
     shard 0.

   **Reclamation cannot free space held by live memories.** There is no
   eviction anywhere in the engine: nothing drops a memory under pressure, and
   salience decay clamps at `SALIENCE_FLOOR = 0.05` and erases nothing. Space
   comes back only from an explicit `forget` — tombstone, then slot retirement
   after the grace window — and a retired slot id is not recycled.

5. If you can't free enough:
   - Add more disk (LVM extend if possible).
   - **Not an option: moving a shard to another disk.** Every shard's directory
     lives under the one `[storage] data_dir`, there is no per-shard path, and
     the directory name is the routing position.

### Escalate if
Mitigations insufficient.

---

## RB-5: Worker stuck

### Symptoms
`BrainWorkerStuck` alert — `sum(rate(brain_worker_cycles_total[15m])) == 0` for
15 minutes, i.e. **no worker cycle completed anywhere**. The aggregate form is
deliberate: a per-series staleness rule pages once per worker per shard the
first time any infrequent worker's interval exceeds the window. For one worker
on its own, the narrow form is
`time() - brain_worker_last_run_unixtime{worker="<name>"} > <2 × its interval>`.

### Steps

1. Identify which worker:
   ```bash
   curl -s 'http://127.0.0.1:9092/v1/workers?shard=<id>'
   ```

2. Check worker logs. There is **no `logs` command** and no dotted `logger`
   field: the JSON log's `target` is the emitting Rust module path, and the
   message is `fields.message`. Filter on that:
   ```bash
   journalctl -u brain --since '4 hours ago' -o cat \
     | jq -c 'select(.target | startswith("brain_workers")) | {t:.timestamp,l:.level,m:.fields.message}'
   ```
   To get more out of one worker, raise its level live — the one key
   `POST /v1/config` accepts:
   ```bash
   curl -s -X POST 'http://127.0.0.1:9092/v1/config?key=monitoring.logging.level&value=info,brain_workers=debug'
   ```

3. Look for errors in the worker's last cycle. Read `brain_worker_errors_total`
   and `brain_worker_panics_total` beside `last_run`: the timestamp **advances
   on a failed cycle too**, so a worker erroring every cycle still looks alive.
   A stalled worker is the one whose timestamp stops moving.

4. Try cycling the worker. **No body and no shard parameter** — the action
   applies to every shard's instance:
   ```bash
   curl -s -X POST http://127.0.0.1:9092/v1/workers/<worker-name>/stop
   curl -s -X POST http://127.0.0.1:9092/v1/workers/<worker-name>/start
   curl -s -X POST http://127.0.0.1:9092/v1/workers/<worker-name>/run-now
   ```
   `start` also kicks the wake channel, so the worker runs its next cycle
   without waiting out the current sleep. An unregistered name is a `400`.

   **Four workers cannot be stopped, started or run on demand**: `extractor`,
   `forget_cascade`, `schema_migration` and `statement_embed` are the
   write/read-coherence set and every action on them is a `403`
   (`crates/brain-server/src/admin/handlers/worker/mod.rs:31-36`). If one of
   those is the stalled worker, step 4 does not apply — go to step 5.

5. If the worker still won't run, restart the process. A worker's cadence is
   read once before its loop starts, so a cadence change needs a restart too;
   there is no way to restart a single shard.

### Escalate if
Restart doesn't help.

---

## RB-6: HNSW index quality degraded

### Symptoms
`BrainHighTombstoneRatio`. Searches returning fewer or worse hits than the
corpus warrants.

**There is no recall-based trigger for this runbook**, and a rule that waits
for one will wait forever. The maintenance worker stamps
`recall_estimate = 1.0` unconditionally, because query-sample logging is not
wired (`crates/brain-workers/src/workers/hnsw_maint.rs:14-15`, `:211`). Both
recall branches of the decision function compare against that constant
(`:92`, `:95`), so neither can ever be taken. **Tombstone ratio is the only
live signal.**

### Steps

1. Check the tombstone ratio — the one metric that drives maintenance:
   ```
   brain_hnsw_tombstone_ratio
   ```
   Read it against the worker's own thresholds
   (`crates/brain-workers/src/workers/hnsw_maint.rs:68-74`):

   | Ratio | What the worker does |
   |---|---|
   | above 0.30 | rebuilds the index itself, automatically |
   | 0.15 to 0.30 | **nothing reclaimable** — it logs "schedule rebuild soon" and returns |
   | below 0.15 | nothing |

   The middle band is why this runbook exists. `Action::ScheduleRebuildSoon`
   only emits a trace line (`:220-225`); no rebuild is queued and no later pass
   picks it up. A shard sitting at 0.2 will stay there indefinitely, degrading,
   until either the ratio crosses 0.30 or **an operator rebuilds it by hand**.
   That manual rebuild is step 2.

2. Trigger the rebuild. `shard` is a **query parameter**, and the call is
   **synchronous** — it answers `201` with the result rather than a job handle:
   ```bash
   curl -s --max-time 900 -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
   # → 201 {"entries":104233,"elapsed_ms":8411,"shard":3}
   ```
   It rebuilds from redb, not from the arena — the live write path never writes
   the arena, so an arena-sourced rebuild would drop every same-run memory.

3. Monitor progress. `brain_hnsw_rebuild_progress_pct` is deferred and not
   emitted, and the call itself does not stream; watch the counters from
   another shell:
   ```
   brain_worker_cycles_total{shard="<id>",worker="hnsw_maintenance"}
   brain_hnsw_node_count{shard="<id>"}
   ```

4. After the rebuild, verify the tombstone ratio has dropped:
   ```
   brain_hnsw_tombstone_ratio{shard="<id>"}
   ```
   This is the only post-rebuild confirmation available from metrics.
   `brain_hnsw_recall_estimate` is not emitted, and the internal figure it
   would carry is the hardcoded `1.0` described above — so it would confirm
   success whether or not the rebuild helped. **Measuring recall means a
   recall@K run against a known-answer set, not a scrape.**

### Escalate if
The tombstone ratio does not drop after a rebuild, or retrieval quality is poor
with a low tombstone ratio — the latter is not a maintenance problem and this
runbook does not cover it.

---

## RB-7: Recovery from corruption

### Symptoms
- Brain refuses to start: "WAL gap detected" or "metadata corruption".
- Recovery fails partway.

### Steps

1. **Stop**. Don't try to force-restart; preserve evidence.

2. Backup current state:
   ```bash
   tar czf /tmp/corrupt-state.tar.gz /var/lib/brain/data
   ```

3. Identify last known good snapshot:
   ```bash
   curl -s http://127.0.0.1:9092/v1/snapshots
   ```

4. Restore. Which path depends on whether the server is up:
   - **Server running, shard serving** — the route answers `409 Conflict`:
     restore places files and lets recovery run, so it never swaps a bundle out
     from under a live mmap. Stop the server first.
   - **Server stopped** — the route is unreachable (the admin listener binds
     only after every shard has recovered). Place the bundle's `arena.bin`,
     `metadata.redb` and `wal/` into `<data_dir>/<shard_id>/` on the
     filesystem, after confirming the manifest's `shard_uuid` matches that
     directory's `shard.uuid`, then start the server.

   The HTTP form, for the case where the shard is confirmed not serving while
   the process is up, is a **numeric** snapshot id with an explicit shard:
   ```bash
   curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots/7/restore?shard=3' \
     -H 'content-type: application/json' -d '{"confirm":true}'
   ```
   A snapshot **name** is a `400`; there are no snapshot names. Omitting
   `?shard=` restores shard 0.

5. Bring up Brain. Recovery replays the bundled WAL to the snapshot LSN.

6. Investigate the cause of corruption (after recovery):
   - Hardware issues (memory errors, disk problems)?
   - Brain bug?
   - Operational error?

### Escalate if
No good snapshot exists. Engineering must investigate possible recovery from WAL fragments.

---

## RB-8: Brain becoming unresponsive

### Symptoms
Requests timing out. Health endpoint slow or failing.

### Steps

1. Check CPU:
   - 100% on one shard's core: starvation; investigate workers / queries.
   - 100% across all: insufficient capacity.

2. Check executor latency. `brain_executor_latency_ms` is deferred and not
   emitted — Glommio reactor metrics need instrumentation that does not exist
   yet. Go straight to the profile in step 3; a task hogging the executor shows
   up there as a single frame holding the shard thread.

3. Profile the shard thread. **`POST /v1/diagnostics/profile` answers `501`**
   (`crates/brain-server/src/admin/handlers/diagnostics/profile.rs`): there is
   no in-process profiler, so use the host's. Shard threads are named
   `brain-shard-<id>` (`crates/brain-server/src/shard/mod.rs:3164`). They are
   **not** pinned to a core — `Placement::Unbound`, and no config key asks for
   a pinned shard (`:2948-2952`) — so a hot core does not identify a hot shard.
   Pick the thread from the per-shard metrics and target it by tid:
   ```bash
   perf top -t "$(ps -L -o tid=,comm= -p "$(pgrep -f brain-server|head -1)" \
                  | awk '$2=="brain-shard-0"{print $1}')"
   ```
   The hot frame is the answer. A worker shows up as that worker's own
   functions; a query shows up in the retriever or the HNSW search.

4. If profile shows a worker as hot: stop the worker.

5. If the profile shows request handlers, the shard is simply saturated.
   **There is no rate limiter to configure and no load shedding**: at the
   dispatch permit bound the shard parks and back-pressures the connection
   layer, so saturation appears as latency rather than as refusals. Nothing on
   the request path raises `RateLimited`, and `OpError::QuotaExceeded` is
   constructed only in a test (`crates/brain-ops/src/lib.rs:114`). The levers
   are capacity — more cores and a higher `[storage] shard_count`, which means
   a **new data directory and a re-ingest**, since the count is fixed by
   `layout.json` — or a limiter in front of the data plane.

### Escalate if
Issue persists.

---

## RB-9: Mass FORGET tombstone aftermath

### Symptoms
After a large delete operation, performance degrades.

### Steps

1. Check tombstone ratio:
   ```
   brain_hnsw_tombstone_ratio
   ```

2. If > 30%: trigger the rebuild. Tens of seconds for 1M memories is an
   **estimate**, not a measurement; the call is synchronous and reports its own
   `elapsed_ms`, which is the figure to record:
   ```bash
   curl -s --max-time 900 -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=3'
   ```

   A mass FORGET does not free arena space on its own. Removal is
   tombstone → slot retirement after the grace window, run by
   `slot_reclamation`; force it with
   `POST /v1/workers/slot_reclamation/run-now`. Retired slot ids are **not**
   recycled.

3. Monitor the rebuild:
   ```
   brain_worker_cycles_total{shard="<id>",worker="hnsw_maintenance"}
   brain_hnsw_node_count{shard="<id>"}
   ```
   (`brain_hnsw_rebuild_progress_pct` is deferred and not emitted.)

4. After the rebuild, confirm `brain_hnsw_tombstone_ratio` has dropped.

### Escalate if
Rebuild doesn't help.

---

## RB-10: A node is unreachable

### Symptoms
`BrainSubstrateDown`. Scrapes to a node fail while others succeed.

### Steps

1. Identify which nodes are unreachable:
   ```
   up{job="brain-server"} == 0
   ```
   `up` is Prometheus's own scrape-result series and carries `job` and
   `instance`, never `shard` — it tells you which **process** is unreachable.
   Shards are threads inside one process, so they are never individually
   unreachable: either the process answers or none of its shards do.

2. Distinguish unreachable from not-ready. A node that answers `/readyz` with
   `503` is up and refusing traffic because a shard thread died:
   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' http://<node>:9091/readyz
   curl -s http://<node>:9091/readyz
   ```
   `{"ready":false,"shards":4,"alive":3}` is a dead shard thread, not a
   network problem — that is RB-8, not this runbook.

3. Investigate the network:
   - Is the node reachable by ping from the scraper's side?
   - Is DNS resolving?
   - Have firewall rules or security groups changed?
   - Is the metrics listener bound to an interface the scraper can reach?
     It binds `[server] metrics_addr`, separately from the data plane.

4. Check whether clients are affected or only the scraper. The data plane and
   the metrics endpoint are different ports, so a firewall change can blind
   monitoring while traffic still flows — or the reverse, which is worse.

### Escalate if
The node is reachable but not answering, or the network cannot be resolved.
Capture `/readyz`, the scrape error, and the node's own logs.

---

*Continue to [`06_capacity_planning.md`](06_capacity_planning.md) for capacity planning.*
