# 16. Sharding

> **TL;DR.** The shard is Brain's unit of partitioning and parallelism. Each shard owns an arena, WAL, metadata store, HNSW indexes, lexical indexes, a writer task, a Glommio executor and a set of workers. A space maps to a shard by `shard_id = BLAKE3(space_id)[..8] as u64 % shard_count`, and **one space's data lives in exactly one shard**. A `MemoryId` carries the 16-bit runtime `shard_id` in its high bits, so routing by id is bit extraction; the shard's durable identity is a separate UUIDv7 `shard_uuid` in `shard.uuid`, used to refuse a snapshot or restore bundle from another shard. `shard_count` is settled when the data directory is created and cannot change under it. **Brain is a single-node server: clustering, replication, failover and rebalancing do not ship, and no flag turns them on.**

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Operators |
| Voice | Hybrid (rationale + normative) |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [08. Storage](../08_storage/00_purpose.md), [14. Concurrency](../14_concurrency/00_purpose.md) |
| Referenced by | [06. Client Interface](../06_sdk/00_purpose.md), [17. Observability](../17_observability/00_purpose.md) |

## What this spec defines

How one Brain process partitions data across the shards it runs: what a shard owns, how a space is routed to one, and what the shard tier does and does not let an operator change.

Brain is a server, not a cluster. [`04_clustered.md`](04_clustered.md) and
[`05_rebalancing_and_replication.md`](05_rebalancing_and_replication.md) are
**design sketches of subsystems that do not exist**, kept so the shape of the
problem is on record; nothing in them describes behaviour a reader can rely on.

## What this document covers

- The shard as Brain's unit of partitioning.
- How a space is assigned to a shard.
- How requests are routed.
- The single-node deployment model.

## What this document does not cover

- **The intra-shard storage details.** Defined in [08. Storage](../08_storage/00_purpose.md), [09. Indexing](../09_indexing/00_purpose.md), and [10. Metadata + Graph Store](../10_metadata/00_purpose.md).
- **The wire protocol for cross-shard calls.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).
- **Operational concerns (deployment, monitoring).** Defined in [17. Observability](../17_observability/00_purpose.md).

## 1. The shard as the unit

Brain's primary scaling lever is **sharding** — splitting data into independent partitions, each handled by its own resources.

A shard:

- Has its own arena, WAL, metadata store, HNSW indexes and lexical indexes.
- Has its own writer task, Glommio executor, and workers.
- Operates independently of other shards.

This makes shards good failure boundaries (one shard's issues don't cascade) and good performance boundaries (each has its own executor and its own files). Shards are **not** an evolution boundary: one process runs one build, and every shard in it is the same code with the same tunables.

## 2. The "everything is per-shard" rule

Within Brain, almost everything is per-shard:

- Identifiers (MemoryId, SessionId) are per-shard (the shard is encoded in the high bits).
- Storage files are per-shard.
- Most metric families are per-shard, labelled with the runtime `shard_id`.
- Workers are per-shard.

The exceptions are process-wide:
- The request, connection and frame metric families, recorded at the connection layer before a request reaches a shard.
- The derivation-admission and LLM in-flight gauges: shards are share-nothing for data, but they face one provider over one connection pool.
- Authentication and authorization — one `api_keys.redb`, directly under the data directory.
- The sealed LLM credential store, shared by every shard.
- Configuration loading.

## 3. The deployment model

Brain runs as a single process on a single machine. Every shard it runs lives in that process:

- Each shard owns a Glommio executor on its own OS thread. The executor is
  **not pinned to a core** — `Placement::Unbound` is what the spawn uses, and
  no configuration key asks for a pinned shard
  (`crates/brain-server/src/shard/mod.rs:2948-2952`).
- Each shard's storage files are a directory beneath the one `data_dir`, so every shard is on the same filesystem.
- Cross-shard work is a channel send to another shard's executor, never a network call.

This is the only deployment mode. There is no embedded mode and no cluster
mode; see [01. System Architecture §Hardware and targets](../01_architecture/05_hardware_and_targets.md).

## 4. The space-shard mapping

All of a space's data is on one shard, and the shard is a pure function of the space id and the shard count — nothing is recorded at first contact and nothing can be moved later.

A space is never split across shards. That is what makes per-shard
linearizability sufficient: every operation on one space is ordered against
every other operation on that space, because they all land on the same
single-writer executor. Multi-shard spaces are named as deferred work in the
routing module and do not exist
(`crates/brain-server/src/network/routing.rs:12-15`).

## 5. Why shard-per-core

With Glommio's thread-per-core model, the natural unit of capacity is one CPU core: one executor, one writer task, one set of workers per shard.

When the operator does not pin `[storage] shard_count`, the server sizes itself
to the machine as `available_parallelism() - 1`, with one core held back for
the network and admin runtimes, which do not run on a shard executor
(`crates/brain-server/src/config/mod.rs:265-281`). On a 16-core host that is
15 shards, not 16. `available_parallelism` reads the cgroup quota on Linux, so
a container limited to two CPUs gets one shard.

## 6. The shard count calibration

How many shards to provision?

- Too few: less parallelism, larger per-shard data, more rebuild cost.
- Too many: more scheduling overhead and smaller per-shard data, so a sparse space's brute-force lane and its HNSW both see less to work with.

One shard per core less one is the shipped default and what the architecture is
designed around. `config/dev.toml` pins `shard_count = 1` so a local corpus
lives in one shard directory and survives restarts without routing skew.

**The count is settled once.** It is recorded in `layout.json` when the data
directory is created and checked on every later open; a pinned count that
disagrees with the record is a refusal to start, because a `MemoryId` routes by
shard and serving the directory with a different count would leave every
existing memory intact and unreachable
(`crates/brain-server/src/storage_layout.rs:1-13,51-61`). Growing a deployment
means a new data directory at the count you want and a re-ingest.

## 7. Cross-shard operations

A space-scoped read touches exactly one shard. Three reads do fan out across all of them:

- **Namespace-wide RECALL.** Each shard returns its own raw candidate pool
  (`ShardRequest::RecallGather`), the connection layer merges the pools, and
  one shard shapes the merged input (`ShardRequest::RecallShapeMerged`) so
  membership and abstention are decided exactly once
  (`crates/brain-server/src/shard/mod.rs:150-171`).
- **`SPACE_LIST`**, which reports `cross_shard_complete` so a caller knows whether it saw the whole deployment.
- **`SUBSCRIBE`**, and the admin listings `GET /v1/shards`, `GET /v1/workers` and `GET /v1/audit`.

Cross-shard fan-out inside the **query planner** does not exist: a plan that
would need it is refused as `PlanError::Unsupported("cross-shard fan-out")`.

## 8. The "shard is independent" guarantee

Shards are independent units:
- A shard whose executor thread dies takes `/readyz` to `503` without stopping the others from serving.
- A shard's directory is a self-contained unit for backup: `shard.uuid`, `arena.bin`, `wal/`, `metadata.redb` and the index files.

A shard cannot be moved to another host. Its `shard_uuid` is the key a restore
bundle is checked against, and its routing position is its integer id, so a
directory only ever belongs to the deployment and the index it was created in.

## 10. The shard ID

Two identifiers, with different jobs.

- **`shard_uuid`** — a UUIDv7 generated on the shard's first open and written
  to `shard.uuid` inside the shard's directory
  (`crates/brain-server/src/shard/mod.rs:5652-5675`). It is the shard's durable
  identity, and it exists to make a bundle refuse the wrong shard: an HNSW
  snapshot header and a restore manifest both carry it, and a mismatch is an
  error rather than a silent cross-shard restore.
- **`shard_id`** — a 16-bit runtime integer, `0..shard_count`
  (`crates/brain-core/src/ids.rs:25-27`). It is the routing-table key, the high
  16 bits of every `MemoryId`, the name of the shard's directory, and the
  `shard` label on every per-shard metric.

The runtime id is **not** mapped to the UUID by configuration. The directory
name *is* the runtime id, so an id resolves to a directory by arithmetic alone,
with no UUID-to-path index to consult first.

## 11. The space id

A space's storage id is a `UUIDv5` derived from the structured space string the
caller presented — non-invertible, which is why the registry row is the only
place the original string survives. Routing hashes that 16-byte id down to a
runtime `shard_id`.

## 12. The routing table

Routing is a small immutable value, not a service:

```rust
pub struct RoutingTable {
    shard_count: u16,
    overrides: HashMap<SpaceId, ShardId>,
}
```

It is consulted on every request and holds nothing else. `shard_count == 0` and
any override naming a shard `>= shard_count` are both rejected at construction
(`crates/brain-server/src/network/routing.rs:45-93`). The server builds the
table with an **empty** override map and the config schema has no section that
would populate it (`crates/brain-server/src/lib.rs:505`), so pinning a named
space to a chosen shard is a mechanism in place, not an operator knob.

The memory-based route is a free function rather than a table method, because it is pure bit extraction and depends on nothing the table holds.

## 13. The MemoryId carries shard info

A `MemoryId` encodes the 16-bit runtime `shard_id` in its high bits (see [02. Data Model: Memory](../02_data_model/02_memory.md)). So `shard_for_memory` is just bit extraction:

```rust
pub fn shard_for_memory(memory_id: MemoryId) -> ShardId {
    memory_id.shard()      // (self.0 >> 112) as u16
}
```

This is O(1), no table lookup needed.

## 14. The space-to-shard hash

```rust
pub fn hash_space_to_shard(space: SpaceId, shard_count: u16) -> ShardId {
    let h = blake3::hash(space.0.as_bytes());            // the 16 UUID bytes
    let hi = u64::from_le_bytes(h.as_bytes()[..8]);       // first 8 bytes, LE
    (hi % u64::from(shard_count)) as ShardId
}
```

Simple, deterministic, well-distributed — BLAKE3 because Brain already uses it
for content addressing, not because the hash is security-critical here. A
`shard_count` of zero is a precondition violation and panics; the typed
`RoutingTable` constructor is what keeps that unreachable.

## 15. The "shard is a logical concept" framing

A shard is:
- A set of files (arena, WAL, metadata, index files).
- A set of in-memory state (the arena's mmap, the HNSW graphs, caches).
- A set of running tasks (executor, writer, workers).

All of a process's shards live in that one process. They are separated by
code-level isolation rather than OS-level: a shard's state is `!Send`, so it
cannot reach another shard's thread, and its files are opened only by its own
storage handles.

## 16. The shard lifecycle

A shard's lifecycle has four states, and no operator action adds a fifth:

- **Created** when the data directory is initialised, for every id in
  `0..shard_count`. The count is recorded in `layout.json` and checked on every
  later boot, because memory ids route by shard.
- **Open** during normal operation.
- **Closed** at shutdown, after a final checkpoint.
- **Gone** when the data directory is removed.

There is no split, no merge and no migration. `POST /v1/shards` and
`DELETE /v1/shards/{idx}` are registered and both answer `501` with a deferred
marker; `GET /v1/shards` is the only implemented shard route. Every shard lives
for the lifetime of the data directory.

---

*Continue to [`01_shard_model.md`](01_shard_model.md) for the shard model.*
