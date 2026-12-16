# 15.05 Worker Failure Modes

What can go wrong with the background workers and how Brain responds.

## 1. A worker crashes

**Failure mode.** A worker task panics or returns an error.

**Detection.** The scheduler wraps each cycle in `catch_unwind`, so a panic never reaches the task. `brain_worker_panics_total{worker}` rises.

**Response.**
- The panic payload is logged.
- Both `brain_worker_errors_total` and the distinct `brain_worker_panics_total` are bumped — the second so a panic cannot hide among ordinary error cycles.
- `brain_worker_last_run_unixtime` advances anyway, on this arm as on every other, so it reports liveness rather than success.
- **The worker is not restarted**, because its task never died: the loop sleeps its interval and runs the next cycle normally. There is no backoff.
- Other workers are untouched.

Catching a panic and continuing is sound here because no worker holds observable in-memory state across a cycle: durable state is transactional, so a panic mid-cycle drops the write transaction, and derived state is republished wholesale by the worker that owns it. A panicked-then-retried cycle is the same shape as an errored-then-retried one.

**Operator action.** Investigate. A worker panicking every tick keeps running and keeps failing, so `panics_total` rising steadily is the signal — nothing escalates on its own.

## 2. A worker is stuck

**Failure mode.** A worker is alive but not making progress (e.g., waiting on a lock that's held forever).

**Detection.** `brain_worker_last_run_unixtime{worker}` stagnates while `brain_worker_cycles_total{worker}` stops rising. These are the only signals.

**Response.** **None is automatic.** There is no watchdog: nothing compares a worker's last run against its expected interval, nothing logs an alert on a multiple of it, and nothing restarts a worker that has stopped progressing.

A single unit of work that never returns also cannot be interrupted — `max_runtime` is checked *between* units — so a worker wedged inside one unit holds its slot in the worker task queue indefinitely. On a single-threaded executor that also delays every other worker on the shard, though not the request path, which is in the other task queue.

**Operator action.** Compare `last_run_unixtime` against the worker's cadence yourself, from the metrics. `POST /v1/workers/{name}/stop` will not interrupt a cycle already inside a unit; restarting the shard will.

## 3. A worker can't keep up

**Failure mode.** Work accumulates faster than the worker can process. Queue depth or eligible-set grows.

**Detection.** `brain_worker_pending_work{worker}` grows across cycles. For a channel-fed derivation worker, the sharper signal is its own `brain_<worker>_drops_total` moving off zero — that is work already lost, not merely queued.

**Response.**
- The worker continues at its cadence. Nothing adapts.
- **No warning is logged on backlog growth**; there is no threshold to cross.

**Operator action.** Lower the cadence key where one exists, raise the worker's `channel_capacity` where one exists, add shards, or reduce the workload. Batch sizes are code defaults for every maintenance worker, so that lever is usually not available.

## 4. A worker error during cycle

**Failure mode.** A specific cycle fails (e.g., a transient redb error).

**Detection.** The worker's cycle returns an error.

**Response.**
- The worker logs the error.
- Sleeps as normal until next cycle.
- Errors_total counter increments.

**Operator action.** None usually (transient). For repeated errors on a specific worker, investigate.

## 5. The HNSW rebuild OOMs

**Failure mode.** A rebuild needs both the old and the new graph resident and the allocation fails.

**Detection.** There is **no memory limit and no abort path** — no configuration bounds a rebuild's peak ([`02_memory_maintenance.md`](02_memory_maintenance.md) §41). The failure surfaces as an allocation failure inside the cycle, caught as an error or a panic by the scheduler.

**Response.**
- The old generation stays published and keeps serving: `flush_with_rebuild` publishes only on success, so a failed rebuild leaves the index exactly as it was.
- The worker waits out its interval and tries again on the next cycle. If memory pressure persists it keeps failing, at five-minute intervals, forever.
- `brain_worker_errors_total{worker="hnsw_maintenance"}` is the signal.

**Operator action.** Address memory pressure — more RAM, fewer shards per host, a smaller live set per shard. Pause the worker (`POST /v1/workers/hnsw_maintenance/stop`) to stop the retry loop while you do; tombstones accumulate meanwhile, and results stay correct.

## 6. The consolidation summarizer is unavailable

Consolidation reaches its model through a `Summarizer`, which reports two distinguishable conditions. There is no circuit breaker: the distinction below is what a breaker would otherwise approximate, and it is exact.

**No backend at all.** The worker checks `Summarizer::enabled()` once per cycle and returns immediately when it is false, so a deployment without consolidation does no clustering work rather than discovering the absence one `summarize` call in. The substrate default returns `SummarizerError::Disabled`, which also ends the pass.

**Backend present but failing.** `SummarizerError::Failed` is logged at `trace` and that one cluster is skipped; the pass continues with the next cluster, and the next cycle tries again. A cluster whose summary comes back empty is skipped the same way. Nothing escalates and nothing pauses — a failing summarizer costs the summaries it could not produce and nothing else.

Consolidation is billed to the tenant whose memories it consolidates: the namespace is passed to `summarize` rather than inferred, and clustering is strictly within one `(namespace, space, session)`, so every call has exactly one owner.

**Operator action.** Restore the summarization backend, or leave it disabled — consolidation is a no-op without one, not a failure.

### 6.1 Exact-space consolidation fails a cluster

The exact-space consolidation worker summarises each cluster through the namespace's own LLM credential and embeds the summary before committing it. The summary request asks for nothing a model may refuse — the provider's default temperature and reasoning effort, free text, and an output budget of 4096 tokens that leaves room for reasoning — and a reply cut off at that budget is not stored.

**Detection.** Every failed attempt is counted by reason in `brain_space_consolidation_failures_total{shard,reason}`, and the shard's debug snapshot reports `space_consolidation` with the failures by reason, the clusters given up by reason, and the last failure's reason and time. A space entering failure, or failing for a new reason, logs one WARN naming the reason; a repeat of the same reason logs at DEBUG. No provider text is carried: the reason is one of `provider_rejected`, `credential_rejected`, `provider_throttled`, `provider_unavailable`, `malformed_reply`, `truncated`, `empty_reply`, `invalid_summary`, `embedding` or `owner`.

**Response.** A failed attempt commits nothing and defers the space by its fault backoff. A cluster that fails three times for a persistent reason (`provider_rejected`, `malformed_reply`, `truncated`, `empty_reply`, `invalid_summary`) is given up: its memories leave the consolidation queue unconsolidated in one settle-only commit, counted in `brain_space_consolidation_abandoned_total{shard,reason}` with one WARN. A memory given up this way is queued again by the next strong `SimilarTo` edge written to it. A transient reason (`provider_throttled`, `provider_unavailable`, `credential_rejected`, `embedding`, `owner`) never gives a cluster up.

**Operator action.** Read the reason. `provider_rejected` on every attempt means the registered model refuses the request as made; `credential_rejected` means the namespace's key needs replacing.

## 7. The decay worker creates database contention

**Failure mode.** The decay worker's write transaction holds redb's single writer while a client write waits for it.

**Detection.** Write latency rises during decay cycles, correlated with `brain_worker_cycle_duration_ms{worker="decay"}`.

**Response.**
- **Nothing adapts.** The worker does not shrink its batch under load and does not yield more often; nothing samples load at all ([`01_worker_architecture.md`](01_worker_architecture.md) §12).
- What does bound the exposure is structural: the cycle takes its read snapshot and its write transaction separately, and the write transaction covers at most `batch_size` row updates with no await inside it.
- The 250-share worker queue means the request path is scheduled ahead of the worker between its yields — but it cannot preempt the worker inside a write transaction, because that region holds no await.

**Operator action.** Raise `[workers] decay_interval_sec` so cycles are rarer. The batch size is a code default with no key, so making each cycle smaller is not available.

## 8. The reclamation worker leaves dangling state

**Failure mode.** Reclamation crashes mid-way; partial state.

**Detection.** Inconsistencies in metadata (memory deleted but text not, etc.).

**Response.**
- The transaction is atomic — partial commits don't happen.
- If Brain crashes during reclamation, the redb transaction is rolled back.
- Recovery sees the memory as still tombstoned; reclamation is retried.

**Operator action.** None.

## 9. The WAL retention deletes a needed segment

**Failure mode.** A bug or misconfigured retention deletes a segment still needed for recovery.

**Detection.** Recovery fails with "WAL gap detected".

**Response.**
- Brain refuses to start.
- An operator must restore from backup.

**Operator action.** Restore from snapshot. Investigate the misconfiguration. Strict review of retention settings.

## 10. The idempotency sweep races with replays

**Failure mode.** A client retries a request just as the cleanup is deleting the entry. The client's lookup misses; the request is processed as new, possibly producing a duplicate.

**Detection.** Hard to detect in real time. Audit logs may reveal duplicates after the fact.

**Response.**
- The window is microseconds.
- Increasing the TTL reduces the chance.

**Operator action.** None typically. For workloads where this matters, increase TTL.

## 11. Worker metrics not updated

**Failure mode.** A worker is running but its metrics aren't updating (a bug).

**Detection.** Metrics show stale values.

**Response.**
- Logs show the worker is active.
- Metric is wrong but worker is correct.

**Operator action.** Investigate the metric reporting path. The worker's actual function isn't compromised.

## 12. The "all workers paused" scenario

**Failure mode.** Operator pauses all workers (e.g., for debugging).

**Detection.** Operator action; all workers idle.

**Response.**
- Brain continues serving requests.
- Backlog grows: tombstones accumulate, idempotency table grows, salience doesn't decay.
- Performance degrades over time.

**Operator action.** Resume workers when the underlying issue is resolved.

## 13. The "very old shard" recovery

**Failure mode.** A shard hasn't run workers for a long time (was offline). When it comes back online, there's a large backlog.

**Detection.** Worker pending work metrics are very high at startup.

**Response.**
- The workers process the backlog over many cycles.
- Other operations continue at full speed.

**Operator action.** Monitor the backlog drain. May want to temporarily increase worker rates.

## 14. The shard fills with tombstones

**Failure mode.** Mass deletion creates many tombstones. They are filtered at search time, so results stay correct, but every search pays to visit and discard them.

**Detection.** `brain_hnsw_tombstone_ratio{shard}` rises. There is no recall metric to watch — `brain_hnsw_recall_estimate` is a deferred family and `IndexStats.recall_estimate` is pinned to `1.0` ([`02_memory_maintenance.md`](02_memory_maintenance.md) §38).

**Response.**
- Above 0.30 the next maintenance cycle rebuilds, dropping the tombstoned nodes from the new generation.
- Between 0.15 and 0.30 the cycle records `ScheduleRebuildSoon` and **reclaims nothing** — there is no deferred window that picks it up. A workload sitting in that band is checked every five minutes and rebuilt never.

**Operator action.** Watch the ratio, not a recall number. A shard parked in the 0.15–0.30 band needs `POST /v1/rebuild-ann` to clear; nothing will clear it on its own.

## 15. Deadlock between workers

**Failure mode.** Two workers each hold a redb lock; both wait.

**Detection.** Worker `last_run_at` stagnates.

**Response.**
- It cannot happen between two workers. Every worker on a shard runs on one single-threaded executor, and a redb write transaction body holds no await, so a worker inside one cannot yield to another that would then try to open a second.
- **There is no transaction timeout** to fall back on. If an await were introduced into a transaction body, the shard would wedge rather than time out — see [14.05 Concurrency Failure Modes](../14_concurrency/05_failure_modes.md) §9.

**Operator action.** Report the bug and restart the shard. The enforcement mechanism is code review of the transaction body.

## 16. The "config change without restart" path

**Failure mode.** Operator changes a worker's interval without restart; old interval persists.

**Detection.** Configured interval doesn't match actual cycle timing.

**Detection.** None. The configured-vs-actual mismatch is not logged, because nothing re-reads the file to notice it.

**Response.** A cadence is read once, at registration, and kept for the life of the process. **No configuration is reloaded at runtime**, and there is no `SIGHUP` handler.

**Operator action.** Restart the process for any config change. For the specific case of wanting a worker paused, resumed, or run once, the admin plane does that live without a restart: `POST /v1/workers/{name}/{stop|start|run-now}`.

## 17. The cumulative effect

Workers are interdependent:

- Slot reclamation can't run if metadata is inaccessible.
- HNSW rebuild needs metadata + arena.
- Edge scrub needs the metadata's edge tables.

If one core component is unhealthy, multiple workers fail, and the correlation is the diagnostic: a single rising `brain_worker_errors_total` points at a worker, several rising together point at the store beneath them.

`GET /v1/workers` lists each registered worker and whether it is paused. It does not report health — a worker erroring on every cycle still lists as running. Health is read from `brain_worker_errors_total` and `brain_worker_last_run_unixtime`, per worker.

## 18. Recovery's effect on workers

Recovery runs before the shard's receive loop starts, so no worker ever sees un-replayed state.

After a restart:

- Workers are registered fresh and begin their first cycle after their interval.
- **Every scan cursor is in-process and resets**: decay, counter reconciliation, edge scrub and the confidence sweep all restart from the beginning of their table. None is persisted. That is safe because each one's work is idempotent — decay recomputes a closed form over immutable fields, the reconcilers recompute from the authoritative tables — so a re-scan produces the same result rather than compounding.
- **In-flight channel contents are gone.** A derivation enqueue that had not been drained is lost with the channel. The one queue that survives is the statement-embed queue, because it is a redb table.
- The extractor's apply-failure ladder is also in-process and clears, which is the behaviour worth having: a restart is exactly the kind of event that clears the conditions that ladder exists for.
- The state-carrying workers (backfill, FORGET cascade) are the exception: they resume from `worker_checkpoints` and skip items already `Completed`.

Durability of completed work is unaffected either way — every worker's output commits transactionally or not at all.
