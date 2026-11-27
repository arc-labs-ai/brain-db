# 08. Storage: Arena & WAL

> **TL;DR.** Per-shard durable storage. The arena is a memory-mapped flat file of fixed-size 1600-byte slots holding vectors, read zero-copy through a `MAP_SHARED` mapping, and filled by **WAL replay at startup** rather than by the live write path — it is the boot-time image of the durable set, read once per restart to rebuild the HNSW. The WAL is a **buffered** append-only log; durability is `write_at` + `fdatasync`, both through io_uring, group-committed. No operation acks until its record is durable *and* its metadata has committed. After a crash, the WAL is replayed from the shard's contiguous durable watermark to rebuild arena and metadata. The WAL is the source of truth; everything else is derived. Reflink-based snapshots provide point-in-time backups without pausing writes.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Storage-layer implementers; operators planning capacity |
| Voice | Hybrid (rationale + normative byte-level requirements) |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [02. Data Model](../02_data_model/00_purpose.md), [07. Embedding Layer](../07_embedding/00_purpose.md) |
| Referenced by | [09. ANN Index](../09_indexing/00_purpose.md), [14. Concurrency](../14_concurrency/00_purpose.md), [15. Background Workers](../15_background_workers/00_purpose.md), [18. Failure Recovery](../18_failure_recovery/00_purpose.md) |

## What this spec defines

Layer L5 of the architecture — the storage layer. It defines:

- The **vector arena**: a memory-mapped flat file holding the vector of every memory that survived a restart. Slot-based, fixed-size, cache-line-aligned.
- The **write-ahead log (WAL)**: an append-only durable log of every state-mutating operation. Brain's source of truth for crash recovery.
- The coordination between arena and WAL during writes — which, for the arena, is almost none.
- The recovery procedure on startup.
- The retention and checkpointing policies.

The metadata store (redb-backed B-tree) is a separate spec ([10. Metadata + Graph Store](../10_metadata/00_purpose.md)), and it is where a live vector actually lives. This spec covers the durability log and the boot-time vector image.

**redb reads are not zero-copy.** `MemoryMetadata`'s `redb::Value::from_bytes` returns an owned value — a full rkyv deserialize — rather than an `&Archived…` view into redb's mapped page, and there is no `rkyv::access` on any redb read path. rkyv is the on-disk encoding here; a read is a deserialization. The zero-copy reads in this chapter are the arena's, and only the arena's.

This document specifies the storage layer's vector arena and write-ahead log. Together they implement durable storage for memory vectors and the durability barrier for all state-mutating operations.

## What this document covers

- The vector arena: a memory-mapped flat file holding a vector per fixed-size slot, filled by replay.
- The WAL: a per-shard append-only log of every state-mutating operation.
- The interaction between arena and WAL during writes.
- The recovery procedure on crash.
- Snapshot creation via reflink-based file copies, with a full-copy fallback.

## What this document does not cover

- **The metadata store.** Defined in [10. Metadata + Graph Store](../10_metadata/00_purpose.md).
- **The HNSW index structure.** Defined in [09. Indexing](../09_indexing/00_purpose.md).
- **The wire-protocol shape of operations.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).
- **The concurrency model.** Defined in [14. Concurrency](../14_concurrency/00_purpose.md).

## 1. The role of the storage layer

Three responsibilities:

1. **Persist mutations** durably before acknowledging operations. The WAL provides this barrier; once an operation's WAL record is `fdatasync`'d, the operation is durable.
2. **Hold the boot-time vector image.** The arena is a slot-addressed mmap'd file of every durable memory's vector, written by replay and read once per restart to rebuild the HNSW. Reads from it are zero-copy `&[f32]` borrows into the mapping.
3. **Coordinate consistency** across the arena and metadata store. After a crash, the WAL is the source of truth; arena and metadata are reconstructed from it.

**The durable home of a live vector is redb, not the arena.** The `memory_vectors` table holds the full-precision embedding for the complete live set, and it is the only such home — the live write path never writes a vector into an arena slot. A runtime rebuild of the vector index must therefore read redb; a rebuild from the arena is correct only at boot, immediately after replay. See [`03_write_path.md`](03_write_path.md) §5.

One exception reaches the arena live: a **hard `forget`** zeroes the slot's floats, so the plaintext-derived embedding is not recoverable from the file without waiting for a restart ([`01_arena.md`](01_arena.md) §8a).

## 2. Per-shard isolation

Each shard has its own arena and its own WAL. Different shards' files are independent — different directories, different file descriptors, different fsyncs.

This design choice is consequential:

- No cross-shard fsync coupling: a slow disk write for shard A doesn't delay shard B's writes.
- Shard rebalancing copies whole files (arena.bin, WAL segments).
- Backups are per-shard.
- Concurrent writes scale with shard count.

## 3. The on-disk layout

For a single shard:

```
data/
├── llm_credentials.redb       # Tenant LLM provider keys, sealed; shared by every shard
├── llm_credential_kek         # Generated sealing key, unless [llm.credentials] kek is set
└── <shard_uuid>/
    ├── shard.uuid             # 16 bytes; the shard's stable UUIDv7
    ├── arena.bin              # Vector arena, mmap'd; its first page is the arena header
    ├── wal/
    │   ├── 0000000000.wal     # WAL segment 0
    │   ├── 0000000001.wal     # WAL segment 1
    │   └── ...
    ├── metadata.redb          # redb metadata store ([10. Metadata + Graph Store])
    ├── namespaces.catalog     # Interned-namespace cache; see §3a
    ├── ns/
    │   └── <namespace_id>/    # Per-namespace stores; reserved, see §3a
    │       ├── memory_text.tantivy/
    │       └── statements.tantivy/
    └── snapshots/
        └── 00000000000000000007/   # One directory per snapshot, named by id
            ├── manifest.json       # Per-file BLAKE3 + the bundle's as-of LSN
            ├── arena.bin
            ├── metadata.redb
            ├── shard.uuid
            ├── hnsw.{graph,data,brain}
            └── wal/                # Every segment at or below the as-of LSN
```

The arena header is not a separate file: it is the first page of `arena.bin`, and the checkpoint sequence `msync`s that page so a grown capacity survives a crash. Checkpoints are likewise not files — a checkpoint is a row in the metadata store plus its `CHECKPOINT_BEGIN` / `CHECKPOINT_END` WAL records.

Derived indexes live beside the substrate in the same directory and are rebuildable rather than durable: `entity.hnsw`, `statement.hnsw`, `statements.tantivy/`, `memory_text.tantivy/`, and `llm_cache.redb`. Each is created by its owning module on first use.

The exact paths and naming conventions are part of the storage format. They MUST be stable within a format version.

### 3a. The namespace catalog

`namespaces.catalog` is a **cache**, not an authority. It is a version-1 JSON
object holding each interned namespace's numeric `id` and human `name`:

```json
{"version":1,"namespaces":[{"id":0,"name":"brain"}]}
```

The authority is the shared shard `metadata.redb`'s namespace-by-name table.
A boot that finds the catalog missing, unreadable or disagreeing with that
table MUST log the condition and rewrite the catalog from the table; none of
those conditions may fail a boot. The catalog takes no part in WAL replay and
MUST NOT be able to make a committed metadata write disappear. This asymmetry
exists because the catalog's purpose is to let a boot enumerate namespaces
*before* opening a namespace store — a need that only becomes load-bearing
when the metadata store itself is split per namespace, at which point the
authority moves here.

Replacement MUST be atomic: write a temporary file in the shard directory,
`fsync` it, rename it over `namespaces.catalog`, then `fsync` the shard
directory. An absent catalog after a crash is therefore harmless.

A namespace's `ns/<id>/` directory is created after its metadata transaction
commits, never inside it: a file write cannot join a redb transaction, and a
catalog naming a namespace the store never committed is the one inconsistency
that would matter. At boot, an entry without a directory gets one.

A numeric `ns/<id>/` directory with neither a catalog entry nor a store row
MUST be reported and left untouched. Reconciliation never deletes an
unrecognised namespace directory: it may hold a tenant's data, and no recovery
path has the standing to discard it.

## 4. The "log is truth" invariant

After any state-mutating operation:

- If the WAL record is fsync'd, the operation is durable. Recovery will replay it.
- If the WAL record is not fsync'd, the operation is treated as never having happened.

The metadata store lags the WAL slightly: its commit happens after the WAL's `fdatasync`, within the same request. The arena lags it entirely — the live write path never writes a vector into a slot, and the arena is populated by replay ([`03_write_path.md`](03_write_path.md) §5). On a crash, recovery replays WAL records to bring both into sync.

This is the standard write-ahead-log invariant. Brain uses it ruthlessly: at no point does Brain consider an operation durable just because it's reflected in the arena or metadata. The WAL's `fdatasync` is the durability barrier; everything else is derived.

One number carries that invariant across a restart: the shard's durable watermark, the highest **contiguous** prefix of WAL records whose metadata commits have landed. Recovery skips at or below it and replays above it, so it must never run ahead of a record that has not committed. See [`04_recovery.md`](04_recovery.md) §3 and [14.02 §13a](../14_concurrency/02_writer_model.md).

## 5. The latency budget

Storage-layer **design targets** per operation. None of these is a measurement, and no percentile in this chapter has ever been measured:

| Operation | Target |
|---|---|
| WAL append (group-committed) | 50–500 µs |
| WAL durability (`write_at` + `fdatasync`) | bound by device write latency |
| Arena slot read (page cache hit) | < 100 ns |
| Arena slot read (page cache miss, NVMe) | 50–200 µs |
| Arena slot write (replay and hard-forget only) | < 1 µs (memcpy into the mapping) |
| Recovery replay (per WAL record) | < 100 µs |

Recovery throughput **target**: at least 100K records/second sustained, which would put a 1 GiB WAL at roughly 30 seconds. Treat it as the number the design aims at, not one a deployment has produced.

## 6. Why mmap for the arena

The arena could have used direct I/O reads. Brain uses mmap because:

- **Zero-copy reads.** The index rebuild reads vectors as `&[f32]` slices directly from the mapping. No copy from kernel buffers.
- **OS-managed working set.** The kernel's page cache decides what's hot and what's cold.
- **Simple growth.** Extend the file with `fallocate`; resize the mapping with `mremap(MREMAP_MAYMOVE)`.
- **Snapshot-friendly.** A point-in-time view of the arena is just the bytes of the file at that instant. Reflink-based snapshots are a single ioctl.

The mapping is `PROT_READ | PROT_WRITE`, `MAP_SHARED`, over the whole file, with `MADV_RANDOM` and `MADV_DONTDUMP` applied as non-fatal hints.

The cost: TLB pressure on very large arenas, and no huge pages to relieve it — Transparent Huge Pages do not apply to a file-backed mapping. Discussed in [01.05 Hardware and Targets](../01_architecture/05_hardware_and_targets.md) §3.3.

## 7. The WAL's I/O model: buffered io_uring, not O_DIRECT

The WAL has the opposite access pattern from the arena: always written sequentially, never read except during recovery, and nothing re-reads a byte it has written.

That pattern argues for `O_DIRECT`, and Brain does **not** use it. A segment is a `glommio::io::BufferedFile`, so every open, write and sync goes through io_uring on the shard's own executor, through the page cache.

Durability is **two io_uring operations**, not one: `write_at` for the batch's bytes, then `fdatasync`. `pwritev2(RWF_DSYNC)` would collapse them into one syscall with the same guarantee, and Glommio's typed `BufferedFile` API does not expose `RWF_DSYNC` — so the equivalent pair is what ships, at the cost of one extra syscall per batch rather than per record.

What buffered I/O costs here is double-buffering and some page-cache pollution from bytes nothing re-reads. What it buys is that the WAL has **no alignment constraints at all**: records are packed back-to-back at byte offsets, no buffer has to be block-aligned, and no flush has to be padded up to a block boundary. The record framing is simpler for it.

## 8. The two parts of this spec

The arena and the WAL are different beasts. The arena is read-once-per-boot, mmap-friendly, no-fsync-on-the-write-path. The WAL is write-heavy, sequential-only, durability-critical.

They are documented separately in this spec but their interaction during a write is what makes Brain durable. The write-path file ([`03_write_path.md`](03_write_path.md)) shows them coordinated.

---

*Continue to [`01_arena.md`](01_arena.md) for the arena.*
