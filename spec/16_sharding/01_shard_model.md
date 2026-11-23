# 16.01 The Shard Model

The internal model of a shard — what makes a shard a shard, and how shards relate to the rest of Brain.

## 1. The shard's contents

A shard owns:

- **Storage files** (names are centralized in
  `crates/brain-storage/src/layout.rs:42-71`, which is the single source of
  truth for production paths):
  - `shard.uuid` — 16 bytes holding the shard's stable UUIDv7.
  - `arena.bin` — vector arena.
  - `wal/` — WAL segments, each named for its sequence number zero-padded to
    ten digits: `0000000001.wal` (`crates/brain-storage/src/wal/wal.rs:780`).
  - `metadata.redb` — substrate and typed-graph tables.
  - `entity.hnsw`, `statement.hnsw` — persisted typed-graph indexes.
  - `statements.tantivy/`, `memory_text.tantivy/` — BM25 indexes.
  - `llm_cache.redb` — the extractor and HyPE response cache.

- **In-memory state**:
  - The arena's mmap.
  - The HNSW index.
  - Caches (cue cache, etc.).
  - The writer task's pending state.

- **Running tasks**:
  - The Glommio executor.
  - The writer task.
  - Background workers.
  - Connection handlers (if connections are accepted directly).

## 2. The shard's directory layout

```
<data_dir>/
├── layout.json                 # shard_count the directory was created with
├── api_keys.redb               # process-wide, not per-shard
└── <shard_id>/                 # "0", "1", ... — the runtime integer id
    ├── shard.uuid
    ├── arena.bin
    ├── wal/
    │   ├── 0000000000.wal
    │   └── ...
    ├── metadata.redb
    ├── entity.hnsw             # plus .hnsw.graph / .hnsw.data siblings
    ├── statement.hnsw
    ├── statements.tantivy/
    ├── memory_text.tantivy/
    └── llm_cache.redb
```

The directory name is the **runtime `shard_id`**, not the UUID: the path is
`cfg.data_dir.join(shard_id.to_string())`
(`crates/brain-server/src/shard/mod.rs:2851`). The UUID lives inside the
directory, in `shard.uuid`.

That is deliberate. A `MemoryId` encodes its `shard_id`, so an id can be
resolved to a directory by arithmetic alone, with no index from UUID to path to
consult first. It is also why `shard_count` cannot change under an existing
directory, and why the count is recorded in `layout.json` and checked on every
open (`crates/brain-server/src/storage_layout.rs:19-47`): a directory served
with a different count routes every id at a shard that does not hold it, with
the data intact and unreachable and nothing to say so.

Listing the data directory lists all shards.

Each file is created by its owning module on first use — HNSW on first insert,
tantivy on first index write, redb on open — so a young shard's directory is
legitimately sparse.

## 3. The shard's identity

A shard has:

- **`shard_uuid`** — a UUIDv7, generated on first open and written to
  `shard.uuid` (`crates/brain-server/src/shard/mod.rs:5652-5675`). Its job is
  to make a bundle refuse the wrong shard: the HNSW snapshot header and the
  restore manifest both carry it, and a mismatch is an error.
- **`shard_id`** — a 16-bit runtime integer (0..`shard_count`) encoded in
  MemoryIds, used as the routing-table key, and used as the shard's directory
  name and its `shard` metric label.

Both are permanent. The `shard_uuid` is written once and never rewritten; the
runtime `shard_id` cannot move, because it is the directory name and the high
bits of every id the shard ever issued. There is no third identifier — a shard
has no name, and `GET /v1/shards` reports exactly `index` and `shard_id`.

## 4. The shard config

There is no per-shard config section. Shard tunables are global and apply to
every shard the server runs
(`crates/brain-server/src/config/mod.rs:243-315`):

```toml
[storage]
data_dir = "/var/lib/brain/data"
# Omit to size to the machine: available_parallelism() - 1, one shard per
# core with one core held back for the network and admin runtimes.
shard_count = 4

[shard]
arena_capacity_bytes = "1GiB"
wal_segment_size_bytes = "64MiB"
wal_retention_segments = 16

[hnsw]
m = 16
ef_construction = 200
ef_search = 64
```

`data_dir` is the **root**; each shard's directory is derived from its id
beneath it, so there is nothing per-shard to point anywhere.

Per-shard divergence is not a deferred feature so much as a thing the design
rules out: shards are interchangeable by construction, which is what lets a
space hash to any of them. A shard with a different arena size or a different
`m` would make the choice of shard a performance decision, and the hash does
not make performance decisions.

Two caveats on the keys above, both enforced:

- Every config struct is `#[serde(deny_unknown_fields)]`. A misspelled or
  invented key is a boot failure with a parse error, not a warning.
- `arena_capacity_bytes` and `wal_segment_size_bytes` are human byte sizes
  (`"1GiB"`, `"64MiB"`), parsed by `deserialize_human_bytes`; `KiB`/`MiB`/`GiB`/
  `TiB` are powers of two and `KB`/`MB`/`GB` are powers of ten.

## 5. The shard's lifecycle

```
1. Provisioned: directory created for every id in 0..shard_count.
2. Initialized: empty arena, empty WAL, empty metadata.
3. Open: tasks running, accepting requests.
4. Closed: tasks stopped after a final checkpoint, files closed.
5. Gone: the data directory is removed.
```

Every shard goes 1→2→3→4 for the life of the data directory. There is no
migration state and no split state: `POST /v1/shards` and
`DELETE /v1/shards/{idx}` both answer `501`, and `shard_count` is fixed by
`layout.json`. 

## 6. The shard's resource budget

Per shard, on commodity hardware — **planning guidelines, not measurements and
not limits the engine enforces**:

- Roughly one CPU core's worth of work, since a shard's executor is the only
  thing that runs its requests and its workers.
- 4-32 GB RAM, depending on data size.
- 50-500 GB disk.

## 7. The shard's capacity targets

**Design targets, not enforced ceilings.** Nothing in the engine refuses a
write for exceeding any of them; what refuses a write is physical — arena
capacity, disk — or a per-field byte cap
(`crates/brain-ops/src/handlers/limits.rs`).

- Up to 10M memories.
- Up to 100M edges.
- Up to 100K spaces (rare; typically 1-100).
- Up to 100K sessions per space.

The structural ceiling is narrower than any of these and is the one that is
real: a slot index is 48 bits, because that is what a `MemoryId` can carry
(`crates/brain-core/src/ids.rs:29-32`).

## 8. The shard split decision — there is none

**A shard cannot be split, merged or grown in number.** The capacity answer for
a shard that has outgrown its host is a bigger host: raise
`[shard] arena_capacity_bytes` and give the machine the RAM. Growing the shard
*count* means a new data directory at the count you want and a re-ingest.

[`05_rebalancing_and_replication.md`](05_rebalancing_and_replication.md) §2
sets out the four properties a split would have to give up first.

## 9. The shard's interface

A shard is reached by a channel send to its executor — `ShardRequest` over a
bounded `flume` channel, awaited by the caller. A shard has no network endpoint
of its own; the one data-plane listener fronts every shard in the process.

## 10. The "shards share a process" model

All shards run in one Brain process:

- Process startup spawns every shard in `0..shard_count`, in parallel.
- Each shard runs on its own OS thread carrying a Glommio executor. The thread
  is named `brain-shard-<id>` (`crates/brain-server/src/shard/mod.rs:3164`) and
  is **not** pinned to a core.
- Shards share the process's address space, but not data — each owns its own files and its own in-memory state.

If the process crashes, all shards crash. Recovery brings them all back up from their WALs.

**A data directory belongs to one process.** Splitting shards across two
processes is not a deployment option: the count in `layout.json` is checked by
whichever process opens the directory, and both would claim the same files.
There is no replication, so there is no redundancy story inside Brain at all —
see §16.03 §17 for what operators use instead.

## 11. The "shard owns its files" rule

A shard's files belong only to it. Other shards don't read or write them.

This invariant is enforced in code: each shard's storage handles only access its own files.

For backup tools, this means a single shard's files can be copied independently — they're a self-contained unit.

## 12. The shard's startup sequence

```
1. Open the data directory; verify ownership.
2. Open the WAL; identify last LSN.
3. Open the metadata store.
4. Open the arena.
5. Replay WAL records from last checkpoint.
6. Build (or restore) the HNSW.
7. Start the writer task.
8. Start workers.
9. Begin accepting requests.
```

Per shard, 10-30 seconds is the startup **target**, depending on data size; it
has not been measured across a range of corpora.

All shards start in parallel, each on its own thread, so total startup time is
dominated by the slowest shard. Shards are spawned and recovered **before** the
admin listener binds, which is why a fresh process is ready as soon as
`/readyz` answers at all.

## 13. The shard's shutdown sequence

```
1. Stop accepting new requests.
2. Drain in-flight requests (with timeout).
3. Stop workers (let them complete current cycles).
4. Stop the writer task (after final commit).
5. Trigger a checkpoint (so recovery is fast next time).
6. Close storage files.
```

Clean shutdown takes a few seconds. If Brain is killed (SIGKILL), recovery on next startup uses the WAL.

## 14. The shard's metrics namespace

Per-shard metrics are tagged with the **runtime `shard_id`** — a small integer
counting from zero, never the UUID
(`crates/brain-server/src/metrics/format.rs:488`):

```
brain_arena_slots_used{shard="0"} 12345
brain_query_latency_ms_bucket{shard="0",le="25"} 9876
```

Not every family carries it. The request, connection and frame families are
recorded at the connection layer before a request reaches a shard, so
`brain_request_duration_ms` carries `op` and nothing else; per-shard read and
write volume comes from `brain_query_*` and `brain_writer_*`. See
[17.01 Signals](../17_observability/01_signals.md) §3.

Aggregation across shards is done at the metrics tooling layer (Prometheus, etc.).

## 15. The shard's logging

A shard-scoped log entry carries the **runtime `shard_id`** as an integer
field, not the UUID. Under `[monitoring.logging] format = "json"` the record is
`tracing-subscriber`'s JSON shape — `timestamp`, `level`, `target`, a `fields`
object holding `message` and the event's own fields, and the enclosing span
list:

```json
{"timestamp":"...","level":"INFO","fields":{"message":"...","shard_id":0},
 "target":"brain_server::shard"}
```

Logs from all shards interleave on stdout; the shard field separates them.

## 16. The "shard is the state" framing

In Brain's architecture, the Brain process is largely a thin runtime that orchestrates shards. The actual durable state, the actual workers, the actual tasks — they're all per-shard.

This framing helps with reasoning: most code paths are shard-scoped; cross-shard code is the exception.

---

*Continue to [`02_routing.md`](02_routing.md) for routing.*
