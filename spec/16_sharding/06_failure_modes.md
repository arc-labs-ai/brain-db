# 16.06 Sharding Failure Modes

What can go wrong with sharding, and how Brain responds.

> **§12 to §20 describe failures of subsystems that do not exist.** Brain does
> not cluster and does not replicate: there is no node, no membership table, no
> primary, no replica and no rebalance. Those sections are kept as a design
> sketch alongside [`04_clustered.md`](04_clustered.md) and
> [`05_rebalancing_and_replication.md`](05_rebalancing_and_replication.md), and
> **none of them can happen**. The real failure modes are §1 to §11.

## 1. Single-shard process crash

**Failure mode.** Brain process crashes; all shards go offline.

**Detection.** Process exits; supervisor (systemd, etc.) detects.

**Response.** Process supervisor restarts. Each shard recovers via WAL replay.

**Operator action.** Investigate the crash via logs. If recurrent, fix the cause.

## 2. Disk failure on shard's data files

**Failure mode.** The disk holding a shard's files fails (read errors, corruption).

**Detection.** I/O errors during shard operations. A WAL fault latches, and the
wire marks the resulting `StorageFaulted` non-retryable.

**Response.** That shard stops serving. `/readyz` turns `503` for the whole
node once its executor is gone, which drains it at the load balancer; the other
shards keep answering until then.

**Operator action.** Replace the disk; restore from a snapshot — which needs
the shard offline and refuses a bundle whose `shard_uuid` does not match. There
is no Brain-level failover to perform, because there is no replica; if the
deployment has block or filesystem replication beneath it, failing that over is
an operation on the whole `data/` directory.

## 3. Wrong-shard request — cannot happen

**Failure mode.** A request reaches a shard that doesn't own the data.

**Why it cannot happen.** The server computes the route itself, from the space
the authenticated key is bound to, and one listener fronts every shard in the
process. There is no second party whose routing could disagree, and no handler
checks whether a space belongs to it.

`WrongShard` is a real wire error code (`0x0032`) that **nothing on the request
path raises**; its handling is named as deferred work
(`crates/brain-server/src/network/routing.rs:12-15`).

## 4. Stale routing table — cannot happen

**Failure mode.** A client's routing table is out of date.

**Why it cannot happen.** **Clients do not route.** No client holds a routing
table, sees a shard index, or has a `WrongShard` retry path. Server-side, the
`RoutingTable` is immutable after construction — there is no dynamic shard
reconfiguration, so it cannot go stale either.

## 5. Shard count mismatch

**Failure mode.** The server is started with a `[storage] shard_count` that
disagrees with what the data directory was created with.

**Detection.** `layout.json` is read on every open and compared
(`crates/brain-server/src/storage_layout.rs:118-128`).

**Response.** Brain **refuses to start**, naming both numbers and what to set.
That refusal is load-bearing: a memory id routes by shard, so serving the
directory at a different count would leave every existing memory intact and
unreachable with nothing to say so.

An **unpinned** count does not fail — it yields to the record rather than
re-deriving itself from the machine, which is what stops a move to a host with
a different core count from silently re-routing everything.

**Operator action.** Set `storage.shard_count` to the recorded value, or point
at an empty data directory. Shard directories cannot be moved or renamed into
agreement: the directory name *is* the routing position.

## 6. An override pinning a space to a non-existent shard

**Failure mode.** The routing override map names a shard outside
`[0, shard_count)`.

**Detection.** At `RoutingTable::new`, not at the first request that hashes to
it (`crates/brain-server/src/network/routing.rs:55-77`).

**Response.** `RoutingError::OverrideOutOfRange`, naming the space, the shard
and the count. There is no `ShardNotFound` error code anywhere in the engine,
and no runtime path that could raise one.

**Operator action.** None in practice: the server builds the table with an
**empty** override map and no config section populates it, so this is
unreachable in a shipped deployment.

## 7. Cross-shard fan-out partial failure

**Failure mode.** A fan-out read succeeds on some shards and fails on others.

**Detection.** The merge step sees mixed results.

**Response.** It depends on the surface, and there is no single `partial` flag:

- `SPACE_LIST` carries `cross_shard_complete: bool`, so a caller is told
  whether it saw the whole deployment.
- `GET /v1/workers` answers `207 Multi-Status` with a top-level `errors` array
  naming the shards that dropped out; only an all-shard failure is a `500`.
- `GET /v1/snapshots` has no partial form: one shard failing to list fails the
  whole request with a generic `500`, and the per-shard reason is logged rather
  than returned.

**Operator action.** None (transient). For sustained failures, investigate the
failing shard.

## 8. Shard with corrupted data

**Failure mode.** A shard's data files are corrupted (bad CRCs, schema violations).

**Detection.** Recovery or operations report corruption.

**Response.** The shard refuses to come online. Other shards continue.

**Operator action.** Restore from snapshot. May need to rebuild metadata from WAL.

## 9. Imbalanced shard load

**Failure mode.** One shard has much more load than others (hot agent, etc.).

**Detection.** Per-shard request latency — `brain_request_duration_ms` by op,
compared across shards.

**Response.**
- The hot shard's request latency rises.
- At saturation the shard **parks**: the main loop awaits a dispatch permit
  (bound 15 at the shipped defaults) and stops taking from its request channel,
  which fills, which back-pressures the connection layer, which narrows the TCP
  window. The client experiences flow control, not an error.

**There is no load shedding and no rate limiter.** Nothing on the request path
raises `RateLimited`, and `OpError::QuotaExceeded` is constructed only in a test
(`crates/brain-ops/src/lib.rs:114`). `Overloaded` exists but belongs to a
different mechanism: it is raised only against a `SUBSCRIBE` consumer that
cannot keep up with its event stream
(`crates/brain-server/src/network/subscribe.rs:707,776`), which is dropped
rather than allowed to hold memory unbounded.

Parking rather than shedding is a choice, not a gap. A shed request has to be
retried by the client to be correct, and a client that retries into a saturated
shard makes it worse; flow control pushes the queue back to where it can be
reasoned about. The cost is that a hot shard shows up as latency, so latency is
what to alert on.

**Operator action.** A space maps to a shard by hash and there is no
configurable override map (§16.02 §7), so the shard a hot space lands on cannot
be changed and the shard cannot be split. The levers are the space layout above
Brain — a tenant hot enough to saturate a core wants its own space set, spread
across more shards — and vertical headroom: more cores and a higher
`[storage] shard_count` so each space's share of a core is larger.

## 10. Shard runs out of disk

**Failure mode.** The volume holding `data_dir` is full; writes fail.

**Detection.** The WAL append fails with the device's `ENOSPC`, which the sink
classifies as a latched storage fault; the wire marks it non-retryable and the
reason is in the gateway log. There is no `NoSpace` error code in the engine.

**Response.**
- Writes to that shard fail.
- Reads continue.
- **Every shard is affected together**, because every shard's directory is
  under the one `data_dir` on the one filesystem.

**Operator action.** Free space or expand the volume. A shard cannot be moved
to another volume: there is no per-shard path, and the directory name is the
routing position. Freeing space means deleting snapshots
(`DELETE /v1/snapshots/{id}?shard=N`), running
`POST /v1/workers/wal_retention/run-now`, and
`POST /v1/workers/slot_reclamation/run-now`.

**Note what reclamation cannot do.** There is **no eviction** anywhere in the
engine: nothing drops a memory under pressure, and salience decay clamps at
`SALIENCE_FLOOR = 0.05` and erases nothing. Space comes back only from an
explicit `forget` — tombstone, then slot retirement after the grace window —
and a retired slot id is **not recycled**. A full volume is a provisioning
problem, not a GC problem.

## 11. A shard's executor fails to start

**Failure mode.** Spawning a shard's Glommio executor fails, or the shard's
recovery does — a WAL the reader cannot open, a `shard_uuid` mismatch on
reopen, a cross-encoder enabled with no model on disk.

**There is no CPU-pinning failure to have.** A shard's executor is
`Placement::Unbound` and no configuration key asks for a pinned shard
(`crates/brain-server/src/shard/mod.rs:2948-2952`), so no `taskset` or cpuset
constraint can refuse a placement Brain never requests. Narrowing the cpuset
reduces `available_parallelism`, which changes the **derived** shard count —
and on an existing data directory that is §5, not this.

**Detection.** The spawn returns a `ShardError` with the reason.

**Response.** The server does not start. Shard spawn happens before the
listeners bind, so a shard that cannot come up is a refusal to start rather
than a partially-serving process.

**Operator action.** Read the reason off the startup error. It names the file
or the capability involved.

---

> **Everything below describes a subsystem that does not exist.** See the note
> at the top of this file.

## 12. Cross-node call timeout — not shipped

**Failure mode.** A call from one node to another times out (network, dest node overloaded).

**Detection.** Timeout fires.

**Response.**
- The call returns an error.
- The originating node tries an alternative (replica, if any).

**Operator action.** Investigate the destination node's health.

## 13. Network partition — not shipped

**Failure mode.** Network split between subsets of nodes.

**Detection.** Heartbeats fail across the partition.

**Response.** Depends on consensus / membership protocol:
- Smaller side: gives up writes (to avoid split-brain).
- Larger side: continues with majority.

**Operator action.** Investigate the network. Once partition is resolved, the smaller side rejoins.

## 14. Promotion failure — not shipped

**Failure mode.** A primary fails; promoting a replica fails (data inconsistency, network issue).

**Detection.** Promotion procedure errors out.

**Response.** Shard remains unavailable. Operator intervention needed.

**Operator action.** Investigate which replica is most current; manually promote.

## 15. Replica lag too high — not shipped

**Failure mode.** A replica falls too far behind the primary.

**Detection.** Lag metric exceeds threshold.

**Response.**
- Replica is marked out-of-sync.
- May be removed from read pool.
- Re-sync via snapshot transfer.

**Operator action.** Investigate why; may need to scale up the replica's resources.

## 16. Membership corruption — not shipped

**Failure mode.** The membership table (in the control plane's Raft log) becomes inconsistent.

**Detection.** Nodes disagree on shard assignments.

**Response.**
- The control plane's Raft protocol resolves via leader election and log truncation.
- If the inconsistency is in committed records: a critical bug.

**Operator action.** Address the bug. May need to manually reset membership.

## 17. The "phantom shard" — not shipped

**Failure mode.** A shard's files exist on a node but the membership table thinks it's elsewhere.

**Detection.** Node startup sees orphaned shard files.

**Response.** Logs warnings; doesn't auto-claim. Operator decides.

**Operator action.** Either delete the orphan or update membership.

## 18. The "single-node to clustered upgrade" failure — not shipped

**There is no clustered release to upgrade to**, and no migration script. The
general upgrade advice stands on its own merits: snapshot before upgrading, and
test on staging first.

## 19. The "rebalance stuck" case — not shipped

**Failure mode.** A rebalance starts but doesn't complete (e.g., source node fails mid-transfer).

**Detection.** Rebalance status is "in progress" indefinitely.

**Response.**
- Operator can manually abort the rebalance.
- Brain keeps the source's data (the destination's partial copy is discarded).

**Operator action.** Investigate; restart the rebalance after fixing the issue.

## 20. The client failure modes

Two of the three usual ones do not apply, because **clients do not route**:
there is no routing table to go stale, no `WrongShard` to retry, and no
bootstrap node list to fall back through. A client opens one connection to one
listener.

**Failure mode.** The client cannot reach the data-plane listener, or its own
retry logic is wrong.

**Detection.** Application-level errors. Connection-side causes are visible in
`brain_connections_rejected_total` (shed at accept by the global or per-IP
admission cap) and in `brain_connections_closed_total{reason=}`, whose five
values are `bye`, `protocol_error`, `timeout`, `eof` and `fatal` — `bye` is
orderly turnover and the other four are not.

**Operator action.** Check the admission caps and that the listener is on an
interface the client can reach; the data plane, admin and metrics listeners
bind separately. Fix the client's retry logic if it is retrying a
non-retryable code.
