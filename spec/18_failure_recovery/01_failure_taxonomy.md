# 18.01 Failure Taxonomy

A categorization of Brain's failure modes.

## 1. Hardware failures

### Disk failure (write errors)

A write to disk returns an error.

- Detection: I/O error code.
- Response: Log critical, fail the operation, may fail-stop the shard.
- Recovery: Replace disk; restore from backup.

### Disk failure (corruption)

A disk silently corrupts data (rare with modern hardware + ECC).

- Detection: CRC mismatches in WAL or arena.
- Response: Refuse to read corrupted data, log critical.
- Recovery: Restore from backup.

### Memory failure (bit flip)

A memory error corrupts in-memory state.

- Detection: ECC RAM detects single-bit; double-bit corrupts. Some reads may detect via invariants.
- Response: Crash via SIGBUS or invariant violation.
- Recovery: Restart; recovery from WAL.

### Network failure

The network is partitioned, slow, or lossy.

- Detection: Connection timeouts; missing keep-alives.
- Response: Operations fail or retry; degraded performance.
- Recovery: Network heals; Brain continues.

### Power loss

The machine loses power.

- Detection: After restart, recovery procedure runs.
- Response: WAL replay restores state.
- Recovery: 1-5 minutes per shard.

### CPU / system failure

The machine crashes or hangs.

- Detection: External monitoring (process supervisor, etc.).
- Response: Auto-restart by supervisor.
- Recovery: WAL replay.

## 2. Software failures

### Process panic

A bug causes the Brain process to panic (crash).

- Detection: Process exits non-zero; supervisor sees.
- Response: Auto-restart.
- Recovery: WAL replay; investigate cause.

### Process hang

A bug causes a deadlock or infinite loop.

- Detection: `GET /readyz` flips to `503` the moment a shard thread stops draining requests; `GET /healthz` answers only for the admin accept loop. The probe is binary and aggregate: ready iff there is at least one shard and **every** shard's executor is alive (`crates/brain-server/src/admin/handlers/readyz.rs:1-17`).
- Response: an external supervisor or orchestrator restarts the process. **There is no internal watchdog** — no `watchdog` symbol exists, and Brain never restarts itself or a shard.
- Recovery: WAL replay at startup.

### Storage layer corruption (logical)

A bug writes inconsistent state (passing internal checks but logically wrong).

- Detection: Invariants firing later, possibly during recovery.
- Response: Logs critical; refuse to proceed.
- Recovery: Restore from backup.

### HNSW corruption

The HNSW index is inconsistent (e.g., dangling references).

- Detection: search returns implausible results. There is no periodic integrity checker — the maintenance worker decides on tombstone ratio, not on graph validity (see [`../19_benchmarks/03_recall_quality.md`](../19_benchmarks/03_recall_quality.md) §8).
- Response: rebuild, via `POST /v1/rebuild?index=<target>` or the `rebuild-ann` alias for the memory HNSW.
- Recovery: **rebuild from redb**, which is the authoritative state. A runtime rebuild joins `MEMORIES_TABLE` for membership and tombstone state with the per-memory artifact bundle for the durable write-time vector (`crates/brain-server/src/shard/adapters.rs:179-193`). It is **not** a rebuild from the arena: the arena is written only by WAL recovery at startup, so a live encode never reaches it and an arena rebuild would silently drop every memory written since the last restart. The arena is the substrate for exactly one rebuild, the memory HNSW's at boot, where it is the freshly-replayed image of every durable memory.

### Metadata corruption

The redb file is corrupt (very rare given redb's design).

- Detection: redb's checksums fail.
- Response: refuse to open; alert.
- Recovery: restore from a snapshot, or reconstruct from the WAL offline. This is the one corruption with no cheap fallback, because redb holds the authoritative state — the memory rows, the texts, the graph, and the durable embedding in `memory_vectors`. The arena cannot stand in for it: it carries vectors and slot metadata only, and only for memories a previous startup replayed into it.

## 3. Operational failures

### Configuration error

A misconfigured value causes errors.

- Detection: Errors at startup or at runtime.
- Response: Log; for fatal misconfigs, refuse to start.
- Recovery: Fix config; restart.

### Sealing key lost or replaced

The `llm_credential_kek` file (or the `[llm.credentials] kek` value) no longer
matches the key that sealed the stored credentials — typically a data directory
restored without it, or a regenerated one.

- Detection: at startup. Brain audits the credential store and counts how many rows open under the loaded key ring.
- Response: when the store holds credentials and **none** open, Brain refuses to start and names the cause. When only some fail, it warns and those namespaces report their credential unavailable.
- Recovery: restore the original sealing key, or set `[llm.credentials] kek` to it. There is no re-derivation path; without it, each namespace registers again with `LLM_CREDENTIAL_PUT`.

### Disk full

The disk fills.

- Detection: Write returns NoSpace.
- Response: Reject new writes; reads continue.
- Recovery: Free space; possibly migrate.

### CPU saturation

The CPU is at 100% sustained.

- Detection: Load metrics; write-stage timers; a shard's durable watermark advancing slowly.
- Response: Backpressure by queueing — the shard's admission permits run out, it parks on its receive channel, and requests wait in arrival order. Latency rises; nothing is rejected.
- Recovery: Reduce load or scale up.

### Memory pressure

RAM usage exceeds capacity.

- Detection: process metrics; the OOM killer in extremis.
- Response: in-flight memory is bounded up front by the per-shard admission permits, the derivation and LLM byte budgets, and the bounded WAL-drain channel, so load does not become unbounded buffering. **Nothing watches total memory and sheds load as a limit approaches**, and no data-plane operation is refused on memory pressure. Under a cgroup limit, exceeding it means the OOM killer, not a graceful refusal, so the limit must be sized above the sum of those budgets.
- Recovery: scale up RAM; investigate the leak.

### Operator mistake (data deletion)

The deletion verbs are `SPACE_DELETE` and `SESSION_DELETE` on the data plane, and `DELETE /v1/spaces/<id>` on the admin plane. `SPACE_DELETE` is always **hard** — a GDPR-erasure deviation from the 7-day grace window — so there is nothing to undo.

The sharp edge is that `SpaceDeleteRequest` carries **no space name**: only `request_id` and `act_as` (`crates/brain-protocol/src/ops/space.rs:85-90`). The target is always the connection's *effective* space, resolved from the API key or from `act_as.space_id`. A caller who believes they are naming some other space is deleting their own, and the response reports `existed: true` because their own space does have a registry row. See [`../20_tenancy/00_purpose.md`](../20_tenancy/00_purpose.md) §4.

- Detection: after the fact. The extraction and resolution audit tables do not record data-plane deletes; the WAL does.
- Response: the operation succeeds. It was authorized.
- Recovery: restore from a snapshot, offline, on the shard that owned the space.

## 4. Capacity failures

### Shard at capacity

A shard's arena approaches `[shard] arena_capacity_bytes`, or its memory count grows past what its index serves well.

- Detection: the `brain_arena_*` gauges — capacity, used, slots used, slots free.
- Response: new writes succeed; latency rises.
- Recovery: **not shipped.** There is no shard split and no rebalance. `shard_id = BLAKE3(space_id) % shard_count`, and `[storage] shard_count` is fixed at boot, so changing it re-routes every existing space. Online shard creation is explicitly unimplemented — `POST /v1/shards` answers `501` naming "cluster expansion via online shard creation" (`crates/brain-server/src/admin/handlers/shard/create.rs:1`). Capacity planning is therefore up front: size the shard count and the arena capacity for the deployment's ceiling.

### HNSW degraded

Tombstone ratio too high; recall dropping.

- Detection: **tombstone ratio only.** The maintenance worker's recall-estimate thresholds never fire: query-sample logging does not exist, the worker stamps `recall_estimate = 1.0` unconditionally, and `brain_hnsw_recall_estimate` is a deferred family `/metrics` does not carry. Tombstone accumulation is a reasonable proxy, because it is the mechanism by which recall decays — but an index degraded for any other reason is not detected. See [`../19_benchmarks/03_recall_quality.md`](../19_benchmarks/03_recall_quality.md) §8.
- Response: the maintenance worker triggers a rebuild above a 0.30 tombstone ratio, and schedules one above 0.15.
- Recovery: the rebuild restores recall. It reads redb, and publishes the new graph as an epoch in one atomic swap, so the serve path is never without an index.

### Embedder overload

More embed work arriving than one shard's lane can retire.

- Detection: latency, not an error rate. `brain_embedder_duration_ms` and `_queue_depth` are deferred families and are never emitted, so there is no embedder queue gauge to watch; the signal is request latency and the shard's in-flight bound saturating.
- Response: **queueing, never rejection.** The shard admits a bounded number of concurrent dispatches and then parks on its receive channel; nothing is shed. What relieves the pressure on the write path is the shard's own embed batch window: every text waiting when the model frees up goes through in one forward pass, so load converts into wider batches rather than more passes (`crates/brain-ops/src/embedding.rs:205-243`).
- Recovery: more shards. A shard's embed lane is one core's worth of model inference, and the fan-out width is settled once per process from cores ÷ shards, so there are no "embedder workers" to add within a shard.

## 5. Distributed-mode failures — **not shipped, and not planned**

Brain is a single-node server. There is no cluster membership, no heartbeat, no replica, no follower promotion, no partition handling and no replication lag, because there is no second node in the system to have any of them. The modes below have **no** detection, response or recovery in Brain, and are listed so a reader looking for them stops looking rather than assuming they exist somewhere else in this chapter:

- **Node failure.** No failover. A failed machine is an outage until the operator restores a snapshot elsewhere and switches traffic. See [`06_disaster_recovery.md`](06_disaster_recovery.md) §9.
- **Network partition.** Not applicable: there is no membership to disagree about.
- **Replication lag.** Not applicable: nothing replicates. Off-site snapshot shipping is the only cross-site data movement, and its staleness is the snapshot interval, not a lag metric.

This is settled, not pending: neither clustering nor an embedded mode ships, so nothing here is waiting on a future version.

## 6. Data-integrity failures

### Idempotency mismatch

A duplicate request with different parameters.

- Detection: Idempotency table check.
- Response: Return Conflict error.
- Recovery: Application uses new RequestId.

### A fresh write missing from the first recall

A recall issued immediately after a successful ENCODE does not return the memory it just wrote.

- Detection: application-side. This is **expected behaviour, not a bug**: measured, a fresh memory is returned by recall on the first call 47 times out of 57.
- Cause: the memory is in the semantic index before the ack — the HNSW insert is synchronous and precedes it (`crates/brain-ops/src/writer/submit.rs:339-349`) — but its lexical entry lands on a **~1 s tantivy group commit**, and the arrival of that entry shifts RRF fusion. A recall racing the commit can rank the fresh memory out of the returned set.
- What *is* guaranteed: the row is committed and the memory is retrievable by id as soon as the caller hears back. Losing an acked write to a read would be a bug; not ranking it into the first recall is not.
- Recovery: none needed. A caller that must see its own write immediately reads it by id.

### Slot version mismatch

A stale MemoryId names a slot that has been retired.

Slot ids are **retired, not recycled**: each ENCODE mints a fresh slot from a monotonic counter, and reclamation pushes nothing onto a free list because there is none. What the version guards is the boot path: removing a reclaimed memory's row takes its slot out of the high-water scan that seeds the writer's counter, so reclamation records the slot's next version in `SLOT_VERSIONS` to hold the mark above it (`crates/brain-workers/src/workers/slot_reclaim.rs:11-27`).

- Detection: slot version check on the read.
- Response: the operation returns NotFound.
- Recovery: the application uses a fresh reference.

## 7. Adversarial failures

### Authentication bypass attempt

A request without valid credentials.

- Detection: Auth fails.
- Response: Reject; log security event.
- Recovery: N/A; Brain behaves correctly.

### Resource exhaustion attack

A client floods Brain.

- Detection: latency and queue depth. There is no error-rate signal, because there is nothing that refuses data-plane work to protect the server.
- Response: **there is no rate limiter and no per-tenant quota.** `QuotaExceeded` exists as an internal code and maps to the wire's `RateLimited`, but nothing in the server raises it — its only construction site is a test. What does exist is one layer out and on connections, not requests: a listener accepts at most `max_connections` (**4096**) and `max_connections_per_ip` (**64**), refusing the rest at accept time and counting them in `brain_connections_rejected_total` (`crates/brain-server/src/network/connection.rs:140-172`). Per connection, `max_concurrent_streams` (**1024**) bounds in-flight requests and subscriptions, over which the server returns `StreamLimitExceeded`.
- Recovery: block the client upstream of Brain, and investigate. Brain itself absorbs the load as latency.

### Malformed input

A request with invalid bytes (fuzzing or attack).

- Detection: Wire-protocol parsing fails.
- Response: Reject; log.
- Recovery: N/A.

## 8. Time-related failures

### Clock skew

Server clocks drift.

- Detection: Time-based features may behave oddly.
- Response: Brain uses monotonic time where possible; absolute time only for timestamps.
- Recovery: NTP / chrony keeps clocks aligned.

### Time-warp

A clock jumps backward (e.g., NTP correction).

- Detection: Internal monotonic check.
- Response: Brain uses monotonic time for ordering; immune to time-warp.
- Recovery: N/A.

## 9. The "interaction" failures

Some failures only manifest when combined:

- Slow disk + many concurrent writes → backpressure cascade.
- Memory pressure + ongoing rebuild → OOM.
- Network blip + retry storm → load spike.

Brain's design handles single failures; combined failures stress it more.

## 10. The "unknown unknowns"

Some failures haven't been seen yet:

- Novel bug paths.
- New hardware quirks.
- Adversarial techniques.

Brain's defensive design (invariants, CRCs, audit) helps catch unknowns. Post-mortems then improve the design.

---

*Continue to [`02_crash_recovery.md`](02_crash_recovery.md) for crash recovery.*
