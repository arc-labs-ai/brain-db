# 16.05 Rebalancing and Replication — NOT SHIPPED

> ## ⛔ Neither rebalancing nor replication exists.
>
> **There is no rebalance path of any kind.** No automatic one, no manual one,
> no offline procedure. Nothing in the engine moves a space or a shard: no
> admin route, no wire verb, no worker, no script. Grepping `crates/` for
> `rebalance`, `replicat`, `failover` or `follower` finds nothing outside two
> unrelated code comments.
>
> **There is no replication.** No primary, no replica, no log shipping, no
> failover, no `[replication]` config section. A space has one shard and no
> notion of a primary. Losing the host loses availability until it returns or a
> snapshot is restored onto another one.
>
> **§2, §3 and §4 are verified engine behaviour** and the part of this file to
> rely on: there is no split, no merge, and the four reasons why. **Everything
> from §5 onward is a design sketch** — a problem written down, not an
> interface. Where it reads as present tense, read it as "would", and do not
> quote it as behaviour.

## Rebalancing

## 1. Why someone asks for a rebalance

The reasons an operator reaches for one:

- A shard has grown too large for its host.
- Hot spots — one shard handling disproportionate load.
- A desire to use cores the data directory was not created with.

**None of them has a remedy inside Brain.** The levers are the space layout
above Brain, a bigger host, or a new data directory and a re-ingest. §2 is why.

## 2. Shard split

**There is no split, and no procedure to supervise.** `POST /v1/shards` and
`DELETE /v1/shards/{idx}` both answer `501` with a deferred marker; only
`GET /v1/shards` is implemented
(`crates/brain-server/src/admin/handlers/shard/create.rs`,
`.../shard/delete.rs`). `shard_count` is fixed for the life of a data
directory, recorded in `layout.json` on first boot and checked on every open.

That is not a missing tool. Four properties would each have to be given up
first:

1. **Routing is a hash, not a range.** A space lands on
   `u64::from_le_bytes(BLAKE3(space_id)[..8]) % shard_count`, so there is no
   split point to pick: changing `shard_count` re-routes roughly every space,
   not a contiguous half of one shard.
2. **A `MemoryId` encodes its shard.** Moving a memory to another shard changes
   its id, and the id is what clients hold, what edges reference, and what
   evidence lists cite. A split is therefore an id rewrite across the whole
   typed graph, not a file copy.
3. **The arena is a boot-time image, not a live mirror.** Copying "the arena
   entry" would silently drop every memory written since the process started.
   The live encode path writes no vector to the arena at all — the arena's only
   writer is WAL recovery (`crates/brain-storage/src/recovery.rs:18-22,635`),
   which is why *runtime* rebuilds read redb instead
   (`crates/brain-server/src/shard/mod.rs:3926-3940`). redb holds the durable
   write-time vector for the complete live set; the arena holds the set as of
   the last recovery.
4. **Edges would span the split.** Memory A on the old shard with an edge to
   memory B that lands elsewhere leaves a cross-shard edge, which the
   single-node architecture does not support.

So the capacity answer is a bigger shard, not more of them: raise
`[shard] arena_capacity_bytes` and give the host the RAM. Growing a deployment
means a new data directory at the count you want and a re-ingest.

## 3. What a split would require

Each of the four points above is a work item, and together they are the
range-based-sharding direction tracked in
[`ROADMAP.md`](../../ROADMAP.md): ranges in place of the hash so a split moves
one contiguous piece, an indirection between a memory's identity and its
location so an id survives a move, and cross-shard edge resolution. That is a
multi-month design, gated on an operator need the single-node architecture
cannot meet.

Point 3 is the one that bites anything that copies shard files for any reason,
split or not. **A shard's vectors are not fully readable from `arena.bin` while
the shard is running.** Anything that needs the live vector set must go through
redb or through the snapshot routes, which take a consistent bundle; a file
copy of a running shard's arena is missing this run's writes.

## 4. Shard merge

Also absent, for the same four reasons in reverse. Nothing combines two shard
directories.

## 5. Shard migration — sketch, does not exist

**Nothing migrates a shard.** A shard's directory name is its routing position
and its `shard_uuid` is what every bundle is checked against, so a directory
only ever belongs to the deployment that created it. What a migration *would*
look like:

```
1. Mark the shard for migration in the control plane.
2. Snapshot the shard's data.
3. Stream the snapshot to the destination node.
4. Apply the snapshot at the destination.
5. Replay any WAL records that occurred during transfer.
6. Atomic switch: update membership table; clients now route to the new node.
7. Old node removes the shard's files.
```

Writes would have to be held, or applied to both ends. Neither mechanism
exists.

What *does* exist, and is the nearest real thing, is per-shard snapshot and
restore: `POST /v1/snapshots?shard=N` takes a consistent bundle, and
`POST /v1/snapshots/{id}/restore?shard=N` places it — **only onto a shard with
the same `shard_uuid`, and only while that shard is offline**. It is same-shard
recovery, not relocation.

## 6. The downtime tradeoff — sketch

- **Hold writes**: simpler but causes user-visible downtime (10s of seconds to minutes).
- **Sync writes**: complex but no downtime; needs cross-node coordination.

Holding writes would be the simpler first choice. Neither has been built.

## 7. The auto-rebalance algorithm — sketch, does not exist

```
periodically:
  read per-node load metrics
  if std-dev of node loads > threshold:
    pick the most loaded node N_high and least loaded node N_low
    pick a shard on N_high (e.g., one that's not too big)
    schedule migration: shard → N_low
```

Which shard to pick and how to avoid thrashing are unanswered. Nothing
schedules a migration because nothing can perform one.

## 8. The capacity-based placement — sketch, does not exist

A new shard **cannot be created**: `POST /v1/shards` answers `501`. Every shard
a data directory will ever have is created with the directory, so there is no
placement decision to make and no load to weigh it against.

## 9. The "node added" workflow — sketch, does not exist

Adding a node would:

```
1. The node joins the cluster (registers with control plane).
2. The control plane assigns existing shards to balance load.
3. Shards migrate over time (one at a time, to avoid mass disruption).
4. Eventually, the new node has its share of work.
```

Nothing joins a cluster and nothing assigns a shard. Adding capacity to a live
Brain deployment means a new data directory and a re-ingest.

## 10. The "node removed" workflow — sketch, does not exist

Decommissioning would:

```
1. Mark the node for removal in the control plane.
2. Migrate the node's shards to other nodes.
3. Once all shards are off, the node can be safely shut down.
4. Remove from membership.
```

Losing a host loses availability. There are no replicas to recover from —
recovery is restoring a snapshot, or bringing the host back.

## 11. The "shard at capacity" signals — real

This section *is* real, and it is the only part of the rebalancing material an
operator can act on. Per-shard footprint is emitted on `/metrics`, labelled
with the runtime `shard_id`:

- `brain_arena_used_bytes` / `brain_arena_capacity_bytes` — the shipped alert
  fires above 90% of capacity.
- `brain_arena_slots_used` / `brain_arena_slots_free`.
- `brain_hnsw_node_count`.

There is **no live memory-count gauge**, and the slot gauges include
tombstoned slots. When a shard approaches capacity the operator's options are
not what a rebalance story would suggest: a space cannot be moved (no override
map is populated), the shard cannot be split, and no shard can be added. The
real levers are `[shard] arena_capacity_bytes` plus host RAM, or a new data
directory at a higher `shard_count` and a re-ingest.

## 12. The "hot space" problem — real

A single space can generate disproportionate load on one shard, through many
memories or many requests. The constraints are the same:

- **A space cannot be spread** across shards.
- **A space cannot be moved**: its shard is `BLAKE3(space_id) % shard_count`,
  and the override map that would pin it has no configuration surface.
- There are **no per-space load metrics**. `space_id` is never a metric label,
  by design — a tenant label multiplies every series by the tenant count. A hot
  space is identified from the request logs, where every dispatched request's
  span carries `brain.space_id`, and from the audit trail.

The levers are the space layout above Brain — a tenant hot enough to saturate a
core wants its own space set, which hashes across more shards — and vertical
headroom. See [`06_failure_modes.md`](06_failure_modes.md) §9 for what
saturation actually looks like.

## 13. The migration ordering — sketch, does not exist

A multi-step rebalance would have to choose between one-at-a-time and
pipelined. There is no migration to order.

## 14. The rebalance lock — sketch, does not exist

Nothing serialises rebalances, because nothing performs them. There is no
control plane to track a lock in and no stuck state to unlock.

## 15. The rebalance audit — sketch, does not exist

No `shard_migration` event is ever emitted, and the audit trail does not record
operator actions at all: it records extraction and entity resolution — which
extractor ran against which memory, with what outcome, cost and outputs. See
[17.01 Signals](../17_observability/01_signals.md) §28.

## 16. The "no rebalance needed" common case

For most deployments, once the shard count is chosen, there is nothing to
rebalance — which is fortunate, because there is no way to. Choosing it is
therefore a decision made once, when the data directory is created, against the
data the deployment expects rather than the data it has.

## 17. The "manual override" preference — not realised here

The stated design preference is that operators have a manual lever for
everything automated. The shard tier does not honour it: there is no automated
rebalance **and** no manual one. The manual levers that exist are
`POST /v1/workers/{name}/run-now`, `POST /v1/rebuild?index=...`, and the
snapshot routes.

---

## Replication

> ## ⛔ Replication does not exist.
>
> There is no primary, no replica, no `[replication]` config section, no
> replication opcode and no failover. A space has one shard and **no notion of
> a primary**. Losing the host loses availability until it returns or a
> snapshot is restored onto another one.
>
> Everything in this half is a **design sketch**. The `[replication]` TOML in
> §33 is **not a real config section**: every config struct is
> `#[serde(deny_unknown_fields)]`, so putting that block in a config file is a
> boot failure, not a disabled feature.

## 18. The motivation — sketch

Without replication:

- Node failure = shard outage until manual recovery.
- Disk failure = data loss (modulo backups).
- Maintenance windows require accepting downtime or external HA mechanisms.

Replication would address these by maintaining multiple copies of each shard.
Today the answers are whole-volume replication underneath Brain, and snapshots.

## 19. The model — sketch

Each shard **would** have:

- One **primary** — handling writes.
- One or more **replicas** — tracking the primary's state.

```
shard_id_0:
  primary: node_a
  replicas: [node_b, node_c]
```

Brain has neither role. A shard is simply the one place its spaces live.

## 20. The replication protocols — sketch of the options

Several models:

### 20.1 Synchronous replication

The primary acks the write only after all replicas have it.

- Strong consistency.
- High write latency (waits for slowest replica).
- Replica failure during write blocks the write.

### 20.2 Asynchronous replication

The primary acks after writing locally; replicates to replicas in the background.

- Low write latency.
- Risk of data loss on primary failure (replicas may not have the latest writes).
- Eventual consistency on replicas.

### 20.3 Quorum

The primary acks after a majority (e.g., 2 of 3) have the write.

- Balance: tolerates one replica failure without blocking; survives node failure without data loss.
- Used by Raft, Cassandra (with tunable consistency), etc.

## 21. A plausible choice — sketch, not a commitment

**Quorum with 3 replicas** would be the conventional pick:

- Per-shard primary plus 2 replicas.
- Writes ack after 2 of 3 confirm.
- Tolerates one node failure with no data loss and continued availability.

That matches industry practice. Nobody has committed to it, and nothing is
staged for it.

## 22. The wire-protocol level — sketch

A log-shipping design would want a frame from primary to replica carrying a WAL
record, and an ack. **No such opcodes exist**: there is no replication request
type, no replication ack, and no frame a server sends to another server. Do not
treat the names below as protocol.

```
(sketch) primary → replica : one WAL record
(sketch) replica → primary : ack
```

## 23. The replica's role — sketch

A replica would:

- Accepts incoming WAL records from the primary.
- Applies them in order.
- Tracks its applied LSN (so primary can monitor lag).
- Serves read queries (with eventual-consistency semantics).

None of this is implemented.

## 24. Failover — sketch

If a primary failed, a design would:

- The cluster's membership service detects (heartbeat timeout).
- Promotion: pick a replica with the most recent LSN; make it the new primary.
- Clients are redirected.

Promotion in ~5-30 seconds is industry background, not a Brain figure. There
is no promotion path.

## 25. The "split-brain" prevention — sketch

Without care, a partition could create two primaries. A design would:

- Use a consensus protocol (Raft, Paxos) for promotion decisions.
- Only one primary can exist for a shard at a time.

That would require a replicated control plane, which does not exist either.

## 26. Replica reads — sketch

Reads from replicas would be eventual-consistency:

- Replica may be lag behind the primary.
- Lag is typically milliseconds (for healthy replication).
- Can be minutes during heavy load or network issues.

Brain's real read-after-write story is different and worth not confusing with
this: a write's HNSW insert is synchronous and lands before the ack, while its
lexical entry lands on a ~1 s tantivy group commit, so a fresh memory is
returned by the first recall 47 of 57 times.

## 27. The "read-from-replica" option — sketch

A clustered design might let a caller choose a consistency level. **No such
field exists**: no request type carries a `read_consistency`, and there is no
`ReadConsistency` type in the engine. The names below are a sketch, not an API:

```
(sketch) read_consistency = local    // any node
(sketch) read_consistency = strong   // primary only
```

## 28. The replication cost — sketch

Per write:

- Primary's local write: ~0.5 ms.
- Network to replica: ~0.1-1 ms.
- Replica's local apply: ~0.5 ms.
- Total replicated latency: ~1-2 ms.

These are illustrative arithmetic, not measurements of anything.

## 29. The replication lag — sketch

Lag would be `primary_lsn - replica_lsn`. No such metric exists, and no rule in
`config/monitoring/alerts/brain-rules.yml` references one.

Lag would rise when:

- Replica is slower than primary (under-provisioned).
- Network is slow or congested.
- Replica is doing maintenance (rebuilding HNSW, etc.).

Nothing monitors lag, because there is no lag.

## 30. The "lagging replica" handling — sketch

A design would, past some threshold:

- Stop sending it WAL records (to avoid further fall-behind).
- Mark it as "out of sync".
- Trigger a re-sync (full snapshot transfer + WAL catch-up).

## 31. The "new replica" bootstrap — sketch

Adding a replica would:

1. Take a snapshot of the primary.
2. Transfer the snapshot to the new replica.
3. Apply the snapshot.
4. Begin streaming WAL records from the post-snapshot LSN.
5. Once caught up, the replica joins as fully active.

Bootstrap time would scale with data size. Nothing bootstraps.

## 32. The "geographic replication" — sketch

Replicas in other regions would add latency:

- Cross-DC: ~10-50 ms.
- Cross-region: ~50-200 ms.

Cross-region write latency would be dominated by the slowest region. Not
applicable.

## 33. The "config" surface — ⛔ DO NOT COPY THIS INTO A CONFIG FILE

**There is no `[replication]` section.** The config schema has no such key at
any level, and every config struct is `#[serde(deny_unknown_fields)]`, so a
file containing the block below **fails to parse and the server refuses to
start**. It is not a feature switched off; it is an invented name.

```toml
# SKETCH ONLY — none of these keys exist. Writing them is a boot failure.
# [replication]
# enabled = false
# mode = "quorum"
# replicas_per_shard = 2
#
# [replication.placement]
# strategy = "spread"
```

The real sections are `[server]` (with `[server.tls]`), `[storage]`,
`[shard]`, `[hnsw]`, `[embedder]`, `[retrieval]`, `[precision]`, `[workers]`
and its per-worker subsections, `[extractors.*]`, `[index]`,
`[monitoring.logging]`, `[monitoring.tracing]`, `[admin]`, `[summarizer]`,
`[llm]` and `[rerank]` — `config/dev.toml` is the reference.

## 34. What HA actually looks like today

Brain-managed replication does not exist, so HA is assembled underneath it:

- External block-level or filesystem replication (DRBD, a replicated cloud volume).
- Brain sees a single durable disk and knows nothing about the arrangement.
- HA lives in the storage layer, not in Brain.

The granularity is the whole `data/` directory, not a shard — which is also the
only granularity available, since `layout.json` binds the directory to one
process's shard count. Snapshot-and-restore covers the per-shard case, offline
and same-shard only.

This is the approach, not an interim one.

---

*Continue to [`06_failure_modes.md`](06_failure_modes.md) for failure modes.*
