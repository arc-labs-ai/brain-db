# 18.03 Corruption Recovery

How Brain handles data corruption — detection, mitigation, and recovery.

> **Which store is authoritative decides every procedure here.** redb holds the authoritative state: memory rows, texts, the graph, and the durable full-precision embedding in `memory_vectors`. The arena is **not** a second copy of that: the live encode path never writes it, so it holds only what a previous startup's WAL replay put there, and it is read once per restart to rebuild the memory HNSW. A recovery plan that treats the arena as the source of truth for vectors will come up missing every memory written since the last restart.

## 1. The corruption types

- **Arena corruption**: a slot's vector or metadata bytes are wrong. **Not detected** — see §2.
- **WAL corruption**: a record's CRC fails. Detected on decode.
- **Arena header corruption**: the file header's CRC fails. Detected on open.
- **Metadata corruption**: redb's internal checks fail on open, or rkyv validation fails on a row read — which **panics**.
- **HNSW corruption**: the index references a memory that is gone, or its structure is malformed. Not detected by any scan; detected by its symptoms.

## 2. Detection

### Arena

Each slot carries a `metadata_crc32c` at byte offset 40, covering the 1536 vector bytes plus the metadata that precedes the field — not the field itself and not the reserved tail. Every write refreshes it (`crates/brain-storage/src/arena/slot.rs:14-22,175-196`).

**Nothing verifies it.** `Slot::is_valid` exists and is correct, and has **no production call site**: every arena read path — the startup HNSW rebuild scan and the by-slot vector lookup — skips verification, so a corrupt slot is **served, not rejected** (`crates/brain-storage/src/arena/slot.rs:198-206`). Only tests call it.

So a flipped bit inside an arena slot surfaces as a wrong vector in the memory HNSW after the next restart, with nothing logged and no error returned. The detection that *is* live one level up is the file **header** CRC, checked on open, which covers the geometry fields and refuses the file on a mismatch (`crates/brain-storage/src/arena/file.rs:347-372`).

The blast radius is bounded by what the arena is for: it is read once per restart to rebuild the memory HNSW, and the full-precision embedding's durable home is redb. So a corrupt slot costs one memory's ranking quality until the next rebuild from redb, and costs nothing stored.

### WAL

Each WAL record has a CRC. Replay path checks per record. CRC mismatch halts replay.

### Metadata (redb)

redb verifies the database on open, and a failure there means the shard does not spawn.

Row-level corruption behaves differently and the difference matters operationally: a `MemoryMetadata` row whose bytes fail rkyv validation **panics** rather than returning an error (`crates/brain-metadata/src/tables/memory.rs:605-614`). So corruption that redb's open-time checks miss surfaces as a crash on the read that touches it, not as an error to a caller — which is fail-stop, and preferable to serving the row, but it means a single bad row can crash-loop a shard on every attempt to read it.

Brain does not move or rename a corrupt file; it refuses to use it. Preserving the corrupt state for forensics is the operator's step (§7).

### HNSW

**There is no graph integrity checker.** The maintenance worker wakes on its interval, collects index statistics, and decides on **tombstone ratio** alone: it never walks the graph to check that each node references a live memory, that the graph is connected, or that degrees are in bounds. Its recall-estimate thresholds are dead too — the estimate is stamped at a constant and `brain_hnsw_recall_estimate` is never emitted (see [`../19_benchmarks/03_recall_quality.md`](../19_benchmarks/03_recall_quality.md) §8).

So a structurally corrupt HNSW is detected by its symptoms — implausible results, a node count diverging from the active memory count — and fixed by an operator-triggered rebuild, not by a scan that finds it.

## 3. Response: arena slot corruption

**Brain does nothing, because nothing notices** (§2). There is no corrupt-slot flag in metadata, no `SlotCorruption` error, no log line and no alert: the slot is read and used.

What recovers from it is the ordinary rebuild path rather than a corruption response. A runtime rebuild of the memory HNSW reads **redb**, not the arena, so it replaces a graph built from a corrupt slot with one built from the durable vector:

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=0'
```

The operator's judgement is therefore about the cause, not about the data: a slot corrupting in the arena is a hardware signal worth chasing, and the memory itself was never at risk.

The property worth wanting here — verify the slot CRC on the read paths, treat a mismatch as a missing slot, and log it — is a gap, not a behaviour to document as present.

## 4. Response: WAL corruption

If a WAL record's CRC fails during replay:

```
1. Log critical.
2. Halt replay at that point.
3. Refuse to come up.
4. Alert.
```

Continuing past corruption could miss subsequent records. Brain is conservative.

The operator must:
- Investigate the corruption.
- Restore from backup.
- Or, if the corruption is at the tail (a torn write), accept and restart with truncation.

## 5. Response: metadata corruption

If redb detects corruption:

```
1. Log critical.
2. Refuse to start.
3. Alert.
```

redb's design makes corruption rare (it has internal checks). When it happens, restoration is the path.

## 6. Response: HNSW corruption

```
1. Log.
2. POST /v1/rebuild?index=<target>   (or /v1/rebuild-ann for the memory HNSW)
3. The rebuild constructs a fresh index from the authoritative redb state.
4. It is installed as a new epoch in one atomic swap.
```

The swap is what makes this safe to run on a serving shard: the index lives behind a lock shared with the live retrievers, the write lock is taken only to install the finished replacement, and a rebuild that fails leaves the prior index in place (`crates/brain-server/src/shard/rebuild.rs:14-21`).

A rebuild reads **redb, not the arena** (`crates/brain-server/src/shard/adapters.rs:179-193`). It is far cheaper than restoring a snapshot, and because the HNSW is derived state, most HNSW problems resolve this way with no data at risk.

## 7. Restoration from snapshot

For severe corruption (arena or metadata). Restore is **per shard**, **destructive**, and **refuses to run against a live shard**:

```bash
# Find the snapshot. Ids are u64, not names; directories are <id:020>.
curl -s http://127.0.0.1:9092/v1/snapshots
# -> [{"shard":0,"id":1234,"taken_at_unix_nanos":...,"size_bytes":...}]

# Preserve the corrupt state for forensics before anything overwrites it.
cp -a /var/lib/brain/data /var/lib/brain/data-corrupt

# Stop the shard. Restore places files and lets the next spawn recover;
# it never hot-swaps a running mmap or an open redb file, so while the
# shard is serving it answers 409 Conflict with that instruction.
systemctl stop brain
```

With the shard not serving, the call verifies the bundle and performs the swap. `shard` is required and `{"confirm":true}` is required — anything else is a `400`:

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots/1234/restore?shard=0' \
  -d '{"confirm":true}'
```

Verification runs first and never touches the data directory: every bundle file is BLAKE3-checked against the manifest and the bundle's `shard_uuid` must equal the target shard's, so a corrupt or foreign bundle is rejected before anything is overwritten. Restore is same-shard only (`crates/brain-server/src/shard/restore.rs:1-17`). Then re-spawn the process; recovery replays the bundled WAL to the snapshot LSN and rebuilds the HNSW.

One failure mode to know: a filesystem error *during* the file placement leaves the data directory partially overwritten. That is the one error the API reports as non-recoverable in place — do not re-spawn until the directory is repaired or another bundle is placed.

Data after the snapshot is lost: restore overwrites `arena.bin`, `metadata.redb` **and** `wal/` with the bundle's. RPO is bounded by snapshot frequency.

## 8. The snapshot cadence

For deployments wanting low RPO:

- Snapshot every hour: max 1h data loss on full restore.
- Snapshot every 6 hours: max 6h.
- Daily: max 24h.

Snapshot cost (CPU, disk) is moderate; choose based on RPO requirements.

## 9. The "WAL replay over restored snapshot"

A snapshot bundle captures state at LSN N **and carries its own WAL segments**. Restore replaces the shard's `wal/` with the bundle's, so after a restore there is no post-snapshot WAL to decide about: the next spawn replays the bundled log to N and stops.

That is the source of the RPO. Everything written after N is gone, including the records that described it — restore is not a point-in-time rewind that keeps later history available.

So recovering *past* a snapshot means not restoring it. Keeping the corrupt shard's own WAL and replaying it up to a chosen LSN — stopping short of the bad record — is offline data-file surgery against a stopped shard, outside the admin HTTP surface. **No tool ships for it.** Until one does, it is a manual, engineering-supervised procedure, and the trade it makes is explicit: everything from the bad record onward is lost.

## 10. The "rebuild from arena" fallback

If metadata is corrupt but the arena is intact, the arena holds vectors with embedded slot metadata, and in principle a procedure could scan it and reconstruct redb rows from them.

**No tool ships for this.** It would be offline data-file surgery against a stopped shard, outside the admin HTTP surface, bounded by arena scan time.

Before planning around it, know what the arena actually contains. **The live encode path never writes it.** It is populated by WAL recovery at startup, so it holds exactly the memories some previous startup replayed — and **nothing written since that startup**. A from-arena reconstruction on a shard that has been up for a week recovers the state it booted with, not the week's writes. Those live in redb (the corrupt store) and in the WAL, which is why §11 is the better of the two bad options whenever the WAL is readable.

What is reconstructable from the arena at all: vectors and slot metadata, for memories it holds. Text, edges, statements, entities and relations are redb-only and are not in the arena in any form.

## 11. The "rebuild from WAL"

If both metadata and arena are damaged but WAL is intact:

- The WAL has records of every ENCODE.
- A recovery procedure can rebuild metadata and arena from the WAL.

This is the more complete of the two, because the WAL records every write rather than the subset a past startup materialized — and it is what ordinary startup recovery already does, which is why the apply path for it exists and is tested. What does not ship is a tool to drive it against a damaged data directory with a chosen stopping point.

So, like §10, it is offline data-file surgery against a stopped shard, outside the admin HTTP surface: a manual, engineering-supervised operation, slower than from-arena and bounded by WAL size. Its reach is limited to the segments still on disk. The WAL has a compiled total-bytes checkpoint threshold of **1 GiB per shard**: `WAL_MAX_TOTAL_BYTES = 4 * WAL_SEGMENT_SIZE_BYTES`, with a hardcoded `WAL_SEGMENT_SIZE_BYTES = 256 MiB`. Both factors are hardcoded and the threshold is not configurable today. The live `[shard] wal_segment_size_bytes` setting controls rollover size independently. Rollover above the threshold forces a checkpoint; it is not a strict disk ceiling, and a failed checkpoint leaves the WAL over the threshold until a later retry succeeds. Retention deletes non-active segments whose last LSN is below `durable_lsn`, with `retention_extra_lsns = 0` in every deployment. The highest-sequence active segment is never deleted and remains indefinitely if no rollover occurs. This provides no guaranteed time window of recovery history.

## 12. The "no recovery" worst case

If WAL, metadata and arena are all damaged, and no snapshot exists, the data is lost. There is no fourth copy: **Brain does not replicate**, so "off-shard replication" is not among the defenses to check for.

This is why backups matter. Brain's design provides multiple defenses; at least one must be intact.

## 13. The "data center loss"

For a single-region deployment:

- Disaster (fire, etc.) destroys the data center.
- All in-DC backups are also gone.

For protection, there is one mechanism: **off-site snapshots.** Cross-region replication is **not shipped and not planned**, so the staleness of an off-site copy is the snapshot interval plus its transfer time, and there is no continuous option.

Brain provides the snapshot and the restore; shipping bundles off-site and bringing a second machine into service are the operator's, with standard tools.

## 14. The audit-trail integrity

The audit tables are append-only and time-ordered by their `AuditId`, which is a UUIDv7 — ordering comes from the key (`crates/brain-metadata/src/tables/audit.rs:1-6`).

**They are not hash-chained.** No row carries the previous row's hash, so the audit log detects nothing about its own tampering, and its integrity is whatever the redb file's integrity is. A forensic plan must not rely on a chain check.

What the tables cover is also narrower than "everything that happened": `extractor_audit` records extractions and `entity_resolution_audit` records resolutions. The data-plane write verbs leave WAL records, not audit rows.

For tamper-evident long-term retention, export through `GET /v1/audit/export` into storage that provides it — object-lock or equivalent. The property comes from that store, not from Brain.

## 15. The "post-corruption" investigation

After corruption is recovered:

- Capture forensic data (the corrupt state, dmesg logs, hardware diagnostics).
- Determine the cause:
  - Hardware? (memory errors, disk issues)
  - Operator action?
  - Brain bug?
  - Cosmic rays?
- Adjust posture:
  - Better hardware (ECC, RAID).
  - Better procedures (test before production).
  - Bug fix in Brain.

## 16. The "verify after recovery"

After a recovery from snapshot:

- Run a consistency check across the shard.
- Verify counters against the metrics listener (`curl -s http://127.0.0.1:9091/metrics | grep '^brain_'` — e.g. `brain_hnsw_node_count` against the active memory count, and the `brain_arena_*` gauges). `GET /v1/shards` on the admin listener enumerates the configured shards and their ids and **reports no health**; readiness is `GET /readyz`, which is binary and whole-node (`{"ready":…,"shards":…,"alive":…}`). There is no JSON stats-summary route.
- Test sample queries.

The consistency check (arena/metadata/HNSW agreement plus a sample-query sanity pass) is **not exposed as a single dedicated admin route today** (planned, post-v1). Today an operator runs it as the steps above: compare the metrics-listener counters (`brain_hnsw_node_count`, `brain_shards_total`, storage gauges on `:9091`), check per-shard status via `GET /v1/shards` (`:9092`), and run sample queries. A shard that detects on-disk corruption fails its own CRC checks fail-stop rather than relying on a periodic scan.

Verification gives confidence the recovery worked.

## 17. The "rebuild HNSW after restore"

After restoring metadata, the HNSW may be stale (if from-snapshot was used and the snapshot's HNSW is older).

Trigger a rebuild. The shard is a query parameter, not a body field:

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild-ann?shard=0'          # memory HNSW
curl -s -X POST 'http://127.0.0.1:9092/v1/rebuild?index=<target>&shard=0'
```

The rebuild reads the restored redb state, so the resulting index matches it by construction.

## 18. The corruption rate expectation

Published industry figures, not measurements of Brain:

- Hardware corruption: ~10⁻¹² per byte read, with ECC.
- Software bugs causing corruption: rarer, and not quantifiable from a rate.
- Operator-caused corruption: depends on practices.

Working the first through: at 10⁻¹² a shard sees one corrupt bit per ~10 PB read, which for a shard reading ~10 GB/s is roughly once every ten days. Both terms are hypothetical — Brain has no measured read-bandwidth figure (see [`../19_benchmarks/02_performance_targets.md`](../19_benchmarks/02_performance_targets.md), Resource Targets §6), so treat the arithmetic as a sense of scale rather than a prediction.

In practice, corruption is much rarer due to additional safeguards (filesystem CRCs, drive's own ECC).

When corruption does happen, it's almost always:
- A specific drive failure.
- A memory failure.
- A bug.

Each is recoverable with the procedures above.

---

*Continue to [`04_data_loss_scenarios.md`](04_data_loss_scenarios.md) for data loss scenarios.*
