# 16.03 Single-Node Deployment

Brain's only deployment model: all shards in one process on one machine.

## 1. The model

```
┌──────────────────────────────────────────┐
│  Brain Process                           │
│                                          │
│  ┌────────┐ ┌────────┐ ... ┌────────┐    │
│  │Shard 0 │ │Shard 1 │     │Shard N │    │
│  │thread  │ │thread  │     │thread  │    │
│  └────────┘ └────────┘     └────────┘    │
│                                          │
│  ┌────────────────────────────────────┐  │
│  │ Connection Layer (TCP listener)    │  │
│  └────────────────────────────────────┘  │
└──────────────────────────────────────────┘
            │
            ▼
       ┌────────┐
       │ Disk   │ — arena, WAL, metadata per shard
       └────────┘
```

One process. N shards, one Glommio executor each on its own OS thread.
`[storage] shard_count` sets N; left unset, the server takes
`available_parallelism() - 1`, holding one core back for the network and admin
runtimes. The threads are **not pinned** — `Placement::Unbound`, and no config
key asks for a pinned shard
(`crates/brain-server/src/shard/mod.rs:2948-2952`). The connection layer
dispatches to shards over bounded channels.

## 2. Process startup

```
1. Read config; resolve `shard_count` against the data directory's
   `layout.json` (a pinned count that disagrees is a refusal to start).
2. Open the shared credential store and `api_keys.redb`.
3. For each shard id in `0..shard_count`:
   a. Spawn an OS thread named `brain-shard-<id>`.
   b. Create an unbound Glommio executor on the thread.
   c. Recover from the WAL and restore or rebuild the HNSW.
   d. Spawn the shard's tasks (writer, workers, fanout).
4. Build the `Topology` — shards, `RoutingTable`, capabilities.
5. Bind the admin + metrics listeners, then the data-plane TCP listener.
6. Accept connections; dispatch frames to shards.
```

Shards are recovered before the listeners bind, so `/readyz` answering at all
means the node is ready.

Startup time is dominated by per-shard recovery (WAL replay, HNSW restore).
5-30 seconds for ~1M memories is the **target**, not a measured figure.

## 3. Process shutdown

On `SIGTERM`:

```
1. Close the TCP listener (no new connections).
2. Drain in-flight requests (with timeout, e.g., 30s).
3. Send shutdown signal to each shard's tasks.
4. Each shard:
   a. Stops accepting new requests.
   b. Drains the writer queue.
   c. Triggers a checkpoint.
   d. Stops workers.
   e. Closes storage files.
5. Process exits.
```

Clean shutdown takes a few seconds. On `SIGKILL` or crash, recovery on next startup uses WAL.

## 4. Resource provisioning

Per-machine recommendations:

Planning guidance, not measurements:

| Resource | Recommendation |
|---|---|
| CPU cores | 1 per shard, plus at least 1 for the network and admin runtimes — which is exactly what the default `shard_count` of `available_parallelism() - 1` reserves |
| RAM | 4-32 GB per shard (data-size dependent) |
| Disk | NVMe SSD; ~10× the working data size for headroom |
| Network | 1-10 Gbps |

For a 16-core machine with 1M memories per shard, ~64-128 GB RAM is reasonable.

## 5. The connection layer

A separate component:

```
┌──────────────────────────────────────────┐
│  Connection Layer                         │
│  ┌────────────┐                          │
│  │ TCP Accept │                          │
│  └────────────┘                          │
│       │                                  │
│       ▼                                  │
│  ┌────────────┐                          │
│  │ Frame Parse│                          │
│  └────────────┘                          │
│       │                                  │
│       ▼                                  │
│  ┌────────────────────────────────────┐  │
│  │ Router → dispatch to shard         │  │
│  └────────────────────────────────────┘  │
└──────────────────────────────────────────┘
```

The connection layer handles TCP, TLS, framing. It doesn't have its own data; it dispatches frames to the appropriate shard.

It runs on the Tokio runtime with a **single accept loop**: `SO_REUSEPORT` and
multiple accept threads are not used anywhere in the engine. What bounds it
instead is an admission gate at accept — a global and a per-IP connection cap,
whose refusals are counted by `brain_connections_rejected_total`.

## 6. The "shared-nothing" property

Despite being in one process, shards share **nothing** mutable:

- Each shard's storage files are private.
- Each shard's in-memory state (HNSW, caches) is private.
- Cross-shard work is a channel send carrying an owned `ShardRequest` and a reply sender, never a borrow of another shard's state.

This is enforced by Rust's type system: a shard's `OpsContext` is `!Send`, so it cannot be moved to another thread.

## 7. The cross-shard dispatch

A space-scoped request goes to exactly one shard — a space is never split, so
there is no per-space fan-out. The fan-out that exists is **namespace-wide
RECALL**, and it is a three-stage shape rather than a parallel map over one
operation (`crates/brain-server/src/shard/mod.rs:150-171`):

```
1. ShardRequest::RecallGather      → every shard, in parallel.
                                     Each returns its own RAW candidate pool,
                                     with no membership shaping.
2. The connection layer merges the pools (plus grounded + HyPE inputs).
3. ShardRequest::RecallShapeMerged → one coordinator shard.
                                     Shapes the merged input once, so
                                     membership and abstention are decided
                                     exactly once globally.
```

Shaping once is the point: shaping per shard and then merging would let each
shard commit or abstain on its own slice, and the merged answer would have no
single membership decision behind it.

Each stage is a message to a shard's executor — a channel send, an executor
wakeup, and a reply. Latency of 10-100 µs per message is an **estimate**, not a
measured figure.

`SPACE_LIST` and `SUBSCRIBE` fan out the same way; the query planner does not,
and refuses a plan that would need it.

## 8. Disk layout

```
/var/lib/brain/
├── config.toml
└── data/                       # [storage] data_dir
    ├── layout.json             # the shard_count this directory was created with
    ├── api_keys.redb           # process-wide, not per-shard
    ├── llm_credentials.redb    # tenant provider keys, sealed; shared by all shards
    ├── llm_credential_kek      # generated sealing key, unless [llm.credentials] kek is set
    ├── 0/                      # the runtime shard_id, not the UUID
    │   ├── shard.uuid
    │   ├── arena.bin
    │   ├── wal/
    │   ├── metadata.redb
    │   └── snapshots/
    ├── 1/
    │   └── ...
    └── ...
```

**The directory name is the runtime `shard_id`, an integer counting from
zero** — `cfg.data_dir.join(shard_id.to_string())`
(`crates/brain-server/src/shard/mod.rs:2851`). The UUID lives *inside* the
directory, in `shard.uuid`. A `MemoryId` therefore resolves to a directory by
arithmetic alone, with no UUID-to-path index to consult.

Brain writes no log files, so there is no `logs/`: logging goes to stdout and
the surrounding system decides what to keep.

The data directory contains all shards, so a shard is isolated by path but not
by filesystem.

For HA via filesystem or block replication (DRBD, a replicated cloud volume),
the entire `data/` directory is replicated as one unit. That is the whole
granularity available, because `layout.json` binds the directory to one
process's shard count.

## 9. Filesystem considerations

**Recommended filesystem**: ext4 or xfs.

- xfs: better for very large files (multi-TB arenas).
- ext4: ubiquitous; good general-purpose.

Brain's WAL goes through `glommio::io::BufferedFile`, so every open, write and
fsync is an io_uring operation on the shard's executor; durability is
`write_at` + `fdatasync` (`crates/brain-storage/src/wal/segment.rs:1-21`).
**The WAL does not use `O_DIRECT`.** The arena uses `mmap`/`mremap`. Both
filesystems support all of this; io_uring needs a reasonably recent kernel,
which is a Linux-version requirement rather than a filesystem one.

Per [08. Storage: Snapshots](../08_storage/06_snapshots.md), reflink copies require xfs (with `-m reflink=1`) or btrfs. ext4 doesn't support reflink.

For deployments using snapshots without reflink, Brain falls back to whole-file copies (slower but works on any filesystem).

## 10. NUMA considerations

**Brain has no NUMA awareness and no NUMA configuration.** There is no `numa`
symbol anywhere in `crates/`, shard executors are unbound rather than pinned,
and nothing places a shard's allocations near a socket.

On a multi-socket host the consequence is cross-socket traffic that Brain will
not avoid for you. The operator's lever is outside the process: run one Brain
process per NUMA node under `numactl`, each with its own data directory and its
own `shard_count`, rather than one process spanning all sockets — see
[01. System Architecture §Hardware and targets](../01_architecture/05_hardware_and_targets.md).
On a single-socket host NUMA does not arise.

## 11. Why single-process

Single-node, single-process is the deployment model because:

- Simpler operationally — one process to start, monitor, shut down.
- Fewer failure modes (no network between shards).
- Lower latency for cross-shard work: a channel send, not a hop.
- Adequate for the workload sizes Brain targets.

**Clustering is not on the near roadmap and nothing in the engine is staged for
it.** A workload that exceeds one machine is answered by a bigger machine or by
several independent deployments with the partitioning done above Brain.

## 12. Vertical scaling

To scale a deployment:

- Add more RAM → larger caches, more of the index resident.
- Add more disk → more memories; raise `[shard] arena_capacity_bytes` with it.
- Add more cores → more shards, **but only in a new data directory**:
  `shard_count` is recorded in `layout.json` and cannot change under an
  existing one, so taking advantage of new cores means a re-ingest.

Vertical scaling has limits (max core count per machine, max RAM) and they are
the ceiling, not a staging post: horizontal scale-out does not exist.

## 13. The "binary distribution"

Brain ships as a single executable:

- One Rust binary, `brain-server`.
- One configuration file, named by `--config <PATH>`.
- One data directory.
- Two model directories on disk — the BGE embedder and the classifier.

No external services (no separate Postgres, no Redis, no Kafka), and no
download path at any boot: the server refuses to start if either model is
missing rather than degrading. The published container image carries both at
`/opt/brain/models`, which is what makes `docker run` one command.

So deployment is: place the models, write a config, start. No orchestration of
multiple services.

## 14. Configuration management

Configuration is one TOML file, chosen on the command line, with single fields
overridable from the environment. There is no environment-selector variable and
no file-layering scheme.

```
brain-server --config config/dev.toml     # else BRAIN_CONFIG, else config/dev.toml
```

The repository ships two reference files — `config/dev.toml` (loopback, one
shard) and `config/docker.toml`, which is baked into the image at
`/etc/brain/config.toml`. A deployment either names its own file or bind-mounts
over that path.

Any single field is overridden by `BRAIN__SECTION__FIELD`, double underscore
separating nesting, each component lowercased to match the TOML key:

```
BRAIN__SERVER__LISTEN_ADDR=0.0.0.0:8080
BRAIN__STORAGE__SHARD_COUNT=8
BRAIN__SHARD__ARENA_CAPACITY_BYTES=2GiB
```

The override is applied to the parsed TOML tree before deserialization, and the
leaf is re-typed against a fully-typed reference tree so that a string-valued
field keeps a value that merely looks numeric — an admin token of `48291057`
stays the string `"48291057"`.

Every `BRAIN__` value is trimmed of surrounding whitespace before it is applied,
so `BRAIN__STORAGE__SHARD_COUNT=" 8"` sets `8`. A value that is empty or only
whitespace counts as unset and leaves the TOML value in place. A key naming no
scalar field is refused at startup, naming the variable, and a value that does
not parse as its field's type is refused naming the variable it came from.

The three secrets read from TOML — `[admin] token`, `[llm.credentials] kek` and
`[keystore] signing_seed` — are trimmed when the file is loaded, before env
overrides apply; a blank one counts as unset. The admin gate and the startup
preflight therefore compare the same trimmed token.

`BRAIN_CONFIG` sits outside that scheme: it names the TOML file when
`--config` is absent. The log level is `[monitoring.logging] level`, overridable
like any field by `BRAIN__MONITORING__LOGGING__LEVEL`; `RUST_LOG` is ignored.

Every config struct is `#[serde(deny_unknown_fields)]`, so a key that does not
exist is a startup parse error. A stale field in a hand-written config is a
boot failure, not a silently ignored line.

Configuration is restart-only. The admin plane exposes `GET /v1/config` and a
reload route, but the fields a running server re-reads are a deliberate subset;
shard count, listen addresses and arena geometry are settled at boot.

## 15. Logging

Structured logs to stdout (or a file via redirection):

Under `[monitoring.logging] format = "json"` the record is
`tracing-subscriber`'s own JSON shape — `timestamp`, `level`, `target`, a
`fields` object holding `message` plus the event's fields, and the enclosing
span list. There is no custom formatter, so there is no `ts`, `logger` or `msg`
key:

```json
{"timestamp":"...","level":"INFO","fields":{"message":"encode completed","shard_id":0},
 "target":"brain_server::shard"}
```

Standard tools (jq, Grafana Loki) consume the logs.

Brain emits **no separate audit log stream**. The audit trail is rows in shard
metadata, read over the admin plane at `GET /v1/audit`, and it records
extraction and entity resolution rather than every state-mutating operation —
see [17.01 Signals](../17_observability/01_signals.md) §28.

## 16. Metrics export

Prometheus text exposition on `/metrics`, on the metrics listener
(`[server] metrics_addr`, default port 9091):

```
brain_request_total{op="encode",status="success"} 12345
brain_arena_slots_used{shard="0"} 1000000
```

Mind which families carry `shard`. `brain_request_total` carries `op` and
`status` only — it is recorded at the connection layer, before the request
reaches a shard — while the storage, HNSW, query, writer and worker families
are recorded inside a shard and do carry it.

Alongside the 88 `brain_` series are six standard `process_` gauges read from
`/proc/self`. **Glommio runtime metrics are not emitted**:
`brain_executor_latency_ms` and `brain_executor_tasks_active` are declared
deferred and absent from the body
(`crates/brain-server/src/metrics/mod.rs:31-40`), so executor saturation is
diagnosed by profiling rather than by scraping.

## 17. The HA story (or lack thereof)

single-node, there's no built-in HA:

- One process: process crash = shard outage.
- One machine: hardware failure = all shards down.

**Brain-managed replication does not exist**, and no configuration enables it.
HA is assembled outside the process:

- Process supervisor (systemd, a container runtime) for auto-restart.
- Filesystem replication (DRBD) or block-storage replication for the whole
  `data/` directory, which is the only granularity available.
- Snapshot-and-restore for backup. Restore is per-shard, needs the shard
  offline, and refuses a bundle whose `shard_uuid` does not match.
- A standby machine pointed at the replicated volume, taken over by starting a
  process against it.

These are operational concerns, not Brain features, and nothing in the engine
is staged to make them Brain features.

---

*Continue to [`04_clustered.md`](04_clustered.md) for clustered deployment.*
