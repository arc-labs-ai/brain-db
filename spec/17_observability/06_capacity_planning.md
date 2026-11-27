# 17.06 Capacity Planning

How to size a Brain deployment and plan for growth.

> **Three constraints shape every number below, and all three are structural.**
>
> 1. **There is no eviction.** Nothing in the engine drops a memory under
>    pressure — no `evict` symbol anywhere in `crates/`, the consolidation
>    worker never tombstones, and salience decay clamps at
>    `SALIENCE_FLOOR = 0.05` and erases nothing. Removal is always an explicit
>    `forget` → tombstone → slot retirement after the grace window, and
>    **retired slot ids are not recycled**. A capacity model must therefore be
>    monotonic: plan for everything ever written, not for a steady state a GC
>    maintains.
> 2. **`shard_count` is fixed for the life of a data directory.** It is
>    recorded in `layout.json` and checked on every open, and
>    `POST /v1/shards` answers `501`. Adding shards means a new directory and a
>    re-ingest, so the count is a sizing decision made once, up front.
> 3. **Every latency figure in this chapter is a target.** No percentile has
>    been measured on Brain.

## 1. The dimensions

Plan along these axes:

- **Memory count** — total memories stored.
- **Read rate** — RECALLs per second.
- **Write rate** — ENCODEs per second.
- **Edge density** — edges per memory.
- **Average text size** — bytes per memory.

These determine resource needs.

## 2. Per-shard targets

**Design targets, not enforced limits and not measurements.** Nothing in the
engine refuses a write for exceeding any row below:

| Metric | Recommended | Design ceiling |
|---|---|---|
| Memory count | 10K-10M | 50M |
| Read rate | up to 20K/s | 50K/s |
| Write rate | up to 5K/s | 20K/s |
| Edge density | 1-100 per memory | 1000 per memory |
| Text size | < 8 KB avg | 64 KB |

What *does* refuse a write is physical or per-field: arena capacity, disk, and
the byte caps in `crates/brain-ops/src/handlers/limits.rs`. The one structural
ceiling is the slot index, which is 48 bits because that is what a `MemoryId`
carries (`crates/brain-core/src/ids.rs:29-32`).

**Exceeding a target is not answered by splitting**, because there is no split:
no shard can be added, removed, split or merged. The answers are a bigger host,
or a new data directory at a higher `shard_count` and a re-ingest.

## 3. Resource sizing

For a typical shard at recommended load:

Estimates for planning, not measured figures:

| Resource | Estimate |
|---|---|
| CPU | about 1 core's worth of work. A shard owns a Glommio executor on its own thread, but the thread is **not pinned** to a core |
| RAM | 4-32 GB (data-size dependent) |
| Disk | ~3-10× data size |
| Network | 100 Mbps - 1 Gbps |

## 4. Storage sizing

The arena's geometry is exact, not an estimate
(`crates/brain-storage/src/arena/file.rs:42,54,398`):

```
HEADER_LEN    = 4096 bytes          once per arena file
SLOT_SIZE_V1  = 1600 bytes/slot     = 1536 B vector + 64 B metadata
SLOT_ALIGN    = 64

arena file size = 4096 + capacity_slots × 1600
```

The vector is 1536 bytes because the embedding is **384 dimensions** at `f32`
(`crates/brain-embed/src/model/forward.rs:24`). The 1536 is easy to mistake for
a dimension count — the widely-quoted 1536 **dimensions** belongs to other
providers' models, and assuming it here overstates the vector's footprint
fourfold.

So a 1 GiB arena (`config/dev.toml`'s default
`[shard] arena_capacity_bytes = "1GiB"`) holds
`(1073741824 − 4096) / 1600 = 671,086` slots, and 10M slots need
`4096 + 10e6 × 1600 ≈ 16.0 GB` of arena per shard.

Per memory, across all the stores:

```
Arena slot (fixed):                   1,600 bytes
Metadata in redb:                     ~200-500 bytes      (estimate)
redb memory_vectors (the durable
  full-precision embedding — its
  only durable home):                 ~1,536 bytes + overhead
Edges (avg 5 × ~50 bytes):            ~250 bytes          (estimate)
Text (variable; avg 2 KB):            ~2 KB               (estimate)
Lexical postings (tantivy):           text-dependent      (estimate)
WAL:                                  compiled checkpoint threshold: 1 GiB per shard
                                        (WAL_MAX_TOTAL_BYTES = 4 × 256 MiB)

Total per memory: ~6 KB, of which 3.1 KB is the two exact vector copies
```

The vector is stored **twice**: once in the arena slot and once in redb
`memory_vectors`, which is its durable home and the source every runtime
rebuild reads. Budget both.

For 1M memories: ~6 GB. For 10M: ~60 GB. Plus disk headroom for:
- WAL has a compiled total-bytes threshold of **1 GiB per shard**:
  `WAL_MAX_TOTAL_BYTES = 4 * WAL_SEGMENT_SIZE_BYTES`, where
  `WAL_SEGMENT_SIZE_BYTES = 256 MiB`. Both the multiplier and this segment-size
  constant are hardcoded; the total-bytes threshold is not configurable today.
  `[shard] wal_segment_size_bytes` controls segment rollover size, independently
  of this threshold. A rollover that pushes retained bytes above the threshold
  forces a checkpoint; this is not a strict disk ceiling. A failed checkpoint
  leaves the WAL over the threshold and the next rollover retries it. Retention
  deletes only non-active segments whose last LSN is below `durable_lsn`:
  `retention_extra_lsns` is 0 in every deployment. The highest-sequence (active)
  segment is never deleted and is retained indefinitely if no rollover occurs.
- **Tombstoned slots, which are permanent until an explicit `forget` plus a
  reclamation pass, and whose slot ids are then retired rather than reused.**
  There is no eviction to reclaim them on your behalf.
- Snapshots, if kept.

A useful heuristic: provision 3× the computed data size for working capacity.

## 5. Memory (RAM) sizing

In-memory components:

Estimates, except where noted:

```
HNSW index: ~150 MB per million memories (384-dim vectors plus neighbour lists).
Embedder + classifier models: two model directories, loaded once per process
  and shared by every shard — BGE (bge-small-en-v1.5) and GLiNER
  (gliner_small-v2.1). No cross-encoder is in the image.
Arena mmap: 4096 + capacity_slots × 1600 per shard, exact. Page-cache backed,
  so it is resident in proportion to what is touched — and in production the
  arena is read once per restart, to rebuild the HNSW.
Caches: 100 MB - 1 GB ([embedder] cache_size is the main knob).
Per-connection state: ~100 KB.
Tasks and overhead: ~500 MB.
```

For 1M memories: ~1-2 GB RAM. For 10M: ~3-5 GB.

Plus headroom for:
- An HNSW rebuild, which holds the new graph beside the live one — peak 2× the
  index size. Both the hourly maintenance worker and
  `POST /v1/rebuild-ann` can trigger it.
- Burst caches.
- OS file cache for the arena and redb.

A useful heuristic: 4× the in-memory data size.

## 6. CPU sizing

Each shard wants a core's worth of work, though its thread is unbound rather
than pinned. Plus:

- At least 1 core for the network and admin runtimes, which do not run on a
  shard executor. The **default `shard_count` already reserves exactly one**:
  `available_parallelism() - 1`.
- 1-2 cores for the embedder (or shared with shards).
- 1-2 cores for OS / monitoring.

For a 16-shard deployment: 16 + 4 = 20 cores. **Pin `[storage] shard_count = 16`
explicitly** if that is what you want — on a 20-core host the default would
derive 19.

## 7. Network sizing

Per request:
- ENCODE: ~10 KB request, ~100 bytes response.
- RECALL: ~100 bytes request, ~5 KB response (K=10, no text).
- RECALL with text: ~100 bytes request, ~50 KB response (K=10, text).

For 10K requests/s with mixed workload: ~100-500 Mbps. 1 Gbps NIC is plenty.

## 8. The "watch the trend" approach

Static sizing is one snapshot. Capacity planning is also tracking trends:

- Memory count: linear growth? Exponential?
- Request rate: stable? Growing?
- Storage: matches expectations?

Brain's metrics include enough history (Prometheus retention) for trend analysis.

## 9. Forecast tools

```promql
# Allocated slots in 30 days, linear extrapolation
predict_linear(brain_arena_slots_used[30d], 30 * 86400)

# Disk usage in 30 days
predict_linear(brain_arena_used_bytes[30d], 30 * 86400)
```

There is no live-memory-count gauge. `brain_arena_slots_used` counts allocated
slots, **tombstoned ones included**, which is the right basis for a capacity
forecast anyway: a tombstoned slot occupies arena space until reclamation runs,
and nothing reclaims it without an explicit `forget` first.

A **live** count comes from `GET /v1/diagnostics/debug-snapshot?shard=N`, whose
in-memory state summary carries the HNSW and storage stats for that shard.
**Not** from `GET /v1/spaces`, which answers `501` — it needs a `space_id`
secondary index that does not exist (see §14).

Both gauges rise monotonically between reclamation passes, which is what makes
`predict_linear` meaningful on them — it fits a straight line and extrapolates,
so it is the right function here and `rate()` is not. A reclamation pass bends
the line down and the forecast with it, so read a projection taken across one
as conservative rather than wrong. In a deployment that never calls `forget`,
there is no pass to bend it: the line is the line.

Validate by comparing the actual rate against the forecast.

## 10. Headroom

Don't run at 100% capacity. Headroom is needed for:

- Spikes (handles unexpected load).
- Background work (rebuilds, consolidation).
- Maintenance.

Recommended headroom:

- CPU: stay below 60% average. Spikes to 80% are OK.
- RAM: stay below 70%. Spikes to 90% are OK (RAM doesn't get throttled like CPU).
- Disk: stay below 70%. Spikes to 80% trigger cleanup.

## 11. Scaling triggers

When to scale:

- CPU sustained > 60%: consider adding capacity.
- p99 latency above 50 ms, the **design target** — tune or scale. Nothing has
  measured Brain's p99, so replace that number with this deployment's own
  baseline before treating it as a regression signal.
- Memory growth tracks data growth: normal. If memory grows faster: leak suspected.
- Disk projection: when the forecast says "30 days to full", start sourcing —
  and start early, because the answer may be a new data directory and a
  re-ingest rather than a volume extend.

These are indicators; specifics depend on the SLO.

## 12. Vertical vs horizontal

- **Vertical** is the path: bigger machine, more resources. RAM and disk can
  be added to a running deployment.
- **Horizontal does not exist.** Clustering is not shipped (see
  [16.04](../16_sharding/04_clustered.md), which describes a subsystem that
  does not exist), and more shards means a **new data directory and a
  re-ingest** rather than an in-place change.

Single-node feasibility, as planning estimates:

- Up to ~64 cores per machine.
- 1-2 TB of memory.
- 10-50 TB of disk.

Those are the ceiling, not a staging post. A workload beyond them is answered
by several independent deployments with the partitioning done above Brain.

## 13. The "embarrassment of capacity"

Some workloads:

- High write, low read.
- Or low write, high read.
- Or burst-y.

For burst-y workloads, provision for the peak. Don't average.

For asymmetric workloads (e.g., write-only ingest + occasional read), the bottleneck differs. Profile to find it.

## 14. Multi-tenant capacity

In multi-tenant scenarios tenants share a shard, or have dedicated ones.

Two things an operator will reach for do not exist, and planning has to account
for their absence:

- **There are no per-tenant quotas.** No memory cap, context cap or
  request-rate cap is enforced per space or per namespace — the `spaces`
  registry row has no quota field, and `OpError::QuotaExceeded` is constructed
  only in a test. The limits that do refuse a write are physical or per-field —
  arena capacity, disk, and the byte caps in
  `crates/brain-ops/src/handlers/limits.rs`. One tenant can therefore consume a
  shard's whole arena, and nothing in Brain will stop it — and because there is
  no eviction, nothing will give the space back either.
- **There are no per-tenant metrics.** `space_id` and `namespace` are never
  metric labels, by design: a tenant label multiplies every series by the
  tenant count, and on a shard serving a million spaces that is a
  metrics-system outage rather than a slow dashboard.

So multi-tenant capacity is planned at the shard, enforced outside Brain, and
attributed from the logs and the audit trail rather than from metrics. A
front-door gateway is the natural place to put a rate limit, since it already
holds the per-tenant identity.

**There is no per-space footprint surface on the admin plane.** Both
`GET /v1/spaces` and `GET /v1/spaces/{id}` answer `501` with a
`phase-11/space-index` marker — they need a `space_id` secondary index that
does not exist, because a space-prefixed key lets you scan *within* a space,
not enumerate the set of them. Per-space numbers come from the tenant's own
wire reads (`SPACE_LIST`, `MEMORY_LIST`), from the request logs (every
dispatched request's span carries `brain.space_id`), and from the audit trail,
whose rows carry the namespace they are billed to.

## 15. The "warm-up" planning

A new deployment doesn't have caches warmed up:

- Embedder cache empty.
- File system cache empty.
- HNSW initial state.

First-hour performance is worse than steady state. Plan for ramp-up time when launching a new deployment.

## 16. The "data growth" model

For a typical chatbot agent:

- ~100-1000 memories per active user per day.
- Half are small (single sentence): ~2 KB each.
- Half are larger (paragraphs): ~10 KB each.
- Average: ~6 KB per memory.

For 10K daily active users:
- 1M-10M memories per day.
- ~6-60 GB of data per day.

And none of it is reclaimed: there is no eviction, so day 30 holds thirty days
of writes whatever the access pattern. A retention policy has to be *applied*
— explicit `forget` calls from the application — or the footprint is
cumulative.

Capacity to plan: a single shard at a 1 GiB arena holds ~671k memories, so
this scale fills one in well under a day. **Choose the shard count and the
arena size before the first ingest**, since neither the count nor an
undersized directory can be changed later without a re-ingest.

## 17. The "growth budget"

Buy capacity for growth:

- Plan for 2× current load.
- Keep 50% headroom.
- Plan additional capacity 30-90 days ahead of need.

This avoids "all-hands-on-deck" emergency scaling.

## 18. Cost analysis

Illustrative, for a 16-shard deployment:

- Hardware: 1 machine with ~20 cores, ~128 GB RAM, ~4 TB NVMe. Roughly
  $500-1500/month on a cloud, depending on provider.
- For HA: a second machine. **Not with Brain-managed replication, which does
  not exist** — with block-level or filesystem replication of the whole
  `data/` directory and a standby process pointed at it. Roughly double.

Plus operational cost (engineering time), and the LLM spend that extraction and
HyPE bill to each tenant's own registered credential —
`brain_extractor_llm_micro_usd_spent_total` is the only cost figure Brain emits
directly.

Compare to managed vector databases (~$1-10/M vectors/month).

## 19. The "what if doubled" exercise

For each metric:

- What if memory count doubles? (More disk, more RAM for HNSW, longer rebuilds
  — and no eviction to absorb any of it.)
- What if request rate doubles? (More CPU. **Not more shards**, unless you are
  willing to re-ingest into a new data directory.)
- What if average text size doubles? (More disk and more network, but **not a
  larger arena slot**: `SLOT_SIZE_V1` is fixed at 1600 bytes regardless of text
  length, since the slot holds the 384-dim vector and nothing else.)

Knowing the answer ahead of time prevents surprises.

## 20. The "load test" rhythm

Before major launches:

- Synthetic load test against staging.
- Identify the actual bottleneck.
- Provision accordingly.

After major launches:

- Monitor closely.
- Tune as data emerges.

Capacity planning is iterative; the first plan is rarely the last.
