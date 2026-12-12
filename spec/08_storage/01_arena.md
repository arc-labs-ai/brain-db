# 08.01 Arena

The metadata arena: overview, byte-level layout, and growth. Each slot holds
64 bytes of metadata; embeddings remain sealed in redb during live writes
and replay. The arena is included in snapshots and must hold no embedding.

The pre-production format remains version **1**, with `slot_size=64`. The
previous vector-bearing development layout is intentionally unsupported:
there is no migration or backward reader. A development data directory or
snapshot with the old stride is rejected, not silently reinterpreted.

## Overview

### 1. The arena's purpose

The arena materializes replayed occupancy, slot versions, model provenance
and timestamps. The allocator rebuild scans its metadata at startup.
It does not supply vectors to the memory HNSW or the request path. Those
read sealed embeddings from redb through the keyed metadata adapters.

The file is mapped with `MAP_SHARED`; replay writes metadata through exclusive
`&mut Slot` borrows. The WAL and checkpointed metadata carry durable state.
An arena alone is neither a complete memory store nor allocation authority.

### 2. Slots, not records

`arena.bin` contains a 4096-byte header followed by N fixed 64-byte slots.
Slot index i is at `4096 + i*64`. There is no vector prefix or indirection
inside the arena. A slot contains only `SlotMeta`.

Live slot IDs come from the shard-wide persisted high-water cursor in redb.
The writer reserves runs of 1024 before use; unused run tails are skipped
on restart. Reclaimed indices are retired rather than recycled.

### 3. Why 64 bytes per slot

`SlotMeta` is 64 bytes. `Slot` wraps it with `#[repr(C, align(64))]` and
has no implicit padding. Each slot fits exactly one 64-byte cache line.
The stride is independent of the embedding dimension. A capacity of N slots
requires exactly `4096 + 64*N` bytes; CRC refresh hashes 40 bytes per slot.
There is no reserved payload region.

### 4. Slot metadata layout (64 bytes)

```
offset  size  field
─────   ───   ─────
0       4     slot_version: u32
4       4     flags: u32
8       16    embedding_model_fp_short: [u8; 16]
24      8     created_at: u64                     (unix nanoseconds)
32      8     last_modified_at: u64
40      4     metadata_crc32c: u32
44      20    reserved (zeroed)
```

The `flags` field carries:
- `bit 0` — slot occupied (1) or free (0).
- `bit 1` — tombstoned (set after FORGET, before reclaim).
- `bit 2` — pending-write (transient).
- `bit 3` — hard-forgotten (payload purge marker; informational).
- bits 4–31 — reserved.

`embedding_model_fp_short` carries the same 16 bytes as the memory row's `embedding_model_fp`; the field name is a leftover and nothing is truncated. **Nothing reads it to filter anything** — there is no cross-fingerprint exclusion anywhere in the engine ([`../07_embedding/05_fingerprinting.md`](../07_embedding/05_fingerprinting.md) §6). It is provenance for the memory named by the slot; the sealed vector lives in redb.

§3 under Byte-Level Layout is the authoritative table; it and this one must agree.

### 5. The arena header

The first 4096 bytes of `arena.bin` are a header, not a slot. It carries:

```
offset  size  field
─────   ───   ─────
0       4     magic = "BARN"  (Brain ARena)
4       4     format_version: u32
8       16    shard_uuid: [u8; 16]
24      4     vector_dim: u32
28      4     slot_size: u32
32      8     slot_count_capacity: u64
40      8     slot_count_in_use: u64                    (advisory)
48      16    embedding_model_fp_active: [u8; 16]
64      8     created_at_unix_nanos: u64
72      8     last_grow_at_unix_nanos: u64
80      4     header_crc32c: u32
84      4012  reserved (zeroed)
```

The header is read and validated at startup.

- **`slot_count_in_use`** is set to 0 at create and never updated. It is advisory in the strongest sense — it is always 0. The occupancy figure an operator sees (`brain_arena_slots_used`) is the metadata store's memory-row count, not this field and not the allocator's.
- **`embedding_model_fp_active`** is zeroed at create and bound at the first startup that loads an embedding model: `ArenaFile::bind_embedding_model` writes the fingerprint, refreshes the header CRC and `msync`s the header page. A populated arena keeps the model it already holds, and that value is what the write and query paths refuse a different model against — see [`07.05 Model Fingerprinting`](../07_embedding/05_fingerprinting.md).

The arena header is a multiple of the system page size (4096) so that the slot array starts page-aligned.

§2 under Byte-Level Layout is the authoritative table; it and this one must agree.

### 6. Initial sizing

A new shard's arena starts at `DEFAULT_INITIAL_CAPACITY_SLOTS = 1024`:
- 4096 bytes (header) + 64 × 1024 bytes = 69,632 bytes = 68 KiB.

That is the only initial capacity a build uses. `ShardSpawnConfig::arena_initial_capacity_slots` exists and is set to the constant at construction; nothing in the server overrides it, and `[shard] arena_capacity_bytes` does **not** reach it (§9 under Growth).

Because the arena is filled by replay rather than by the live path, the initial capacity barely matters: replay grows it on demand to fit the whole recovered data set, however large.

The default shard count is one per core less one, so per-node arena footprint is a function of the machine's cores and the corpus, not of a fixed shards-per-node figure.

### 7. Mapping into Brain's address space

At startup, Brain:

1. Opens `arena.bin` for read+write, creating it if absent.
2. If the file is empty, creates it: `fallocate` to `4096 + initial_capacity * 64`, map, write the header, `msync` the header page. If it is non-empty, maps it and validates the header (§11).
3. Calls `mmap(NULL, file_size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0)` over the **whole** file.
4. Applies `madvise` hints: `MADV_RANDOM` (the access pattern is not sequential once the rebuild is past) and `MADV_DONTDUMP` (exclude the arena metadata mapping from core dumps). Both are advisory; a failure is logged at warn and ignored.

The mmap is `MAP_SHARED` — writes through the pointer are persisted to the file. Brain does **not** use `MAP_PRIVATE`; that would create a private copy on write.

Larger huge-page mappings are not used:

- `MAP_HUGETLB` requires explicit kernel reservation.
- **Transparent Huge Pages do not apply to the arena at all**, because THP does not back a file-backed mapping on a regular filesystem. There is nothing to enable and nothing to tune.

Brain accepts regular 4 KB pages. Beyond very large arenas the answer is more shards, not huge pages.

### 8. Writes: replay, and one live exception

Replay writes metadata only: Encode and Consolidate set occupancy, version,
fingerprint and timestamps; Forget stamps tombstone flags; Reclaim advances
the retirement version and clears flags unless a newer slot version already
exists; MigrateEmbedding updates fingerprint and timestamp. Each refreshes
the CRC. No operation copies a plaintext or sealed embedding into a slot.

`slot_mut` and `grow_to` require `&mut self`, excluding overlapping borrows.
Slot writes rely on the WAL for durability. Checkpoint calls `msync_all`;
growth and model binding sync the header page separately.

### 8a. Hard forget is a live arena write

`hard_forget_slot(slot_idx, expected_version)` sets
`TOMBSTONED | HARD_FORGOTTEN` and refreshes CRC on an occupied matching slot.
Out-of-range, free and mismatched-version slots are unchanged. Repeating
the marker is idempotent. There is no arena payload to wipe; hard-forget
payload removal takes place in the sealed metadata store.

### 9. Reads via pointer access

`slot(idx) -> &Slot` bounds-checks and returns a borrow into the mapping.
The production allocator reads flags and versions. The per-space arena
vector source returns `None`; it cannot turn metadata into an embedding.

`4096 + n*64` is a multiple of 64 for every index. Compile-time assertions
pin slot size and alignment at 64 and metadata offset at zero.

### 10. The free list exists and serves nothing

`SlotAllocator` holds a free list plus a next-fresh counter, and is rebuilt from the post-replay arena at startup by scanning slot metadata: a slot counts as *used* if `OCCUPIED` or `PENDING_WRITE` is set or its `slot_version` is above zero, and every non-occupied slot below the highest used index goes onto the free list.

**Nothing in production allocates from it.** The shard holds one, and the only path that calls `alloc` is a `ShardRequest::AllocSlot` whose sole callers are tests. The live write path reserves an index from a persisted shard-wide cursor in runs of 1024 instead, and replay writes the index the WAL record already names. Slot reclamation does not push the freed index back, either: it records the slot's next version in `SLOT_VERSIONS` so the index is **retired** rather than freed ([`03_write_path.md`](03_write_path.md) §2).

The allocator is bookkeeping rather than allocation authority. Occupancy metrics
use the metadata store's memory-row count; the allocator's used count reflects
only the arena state materialized by recovery.

The free list is not persisted. If it were ever reconnected, the arena's slot flags would be its source of truth.

### 11. The arena is not the source of truth

The arena is derived metadata. Its header CRC is verified on open, but
production readers currently do not verify slot CRCs. No vector verifier
is needed here because the slot has no vector field.

Do not repair it by deleting the file and assuming ordinary replay can
reconstruct all slots: recovery skips through `durable_lsn`, and older WAL
may have been pruned. A supported future rebuild would need the checkpoint
image or reconstruction from authoritative metadata, preserving indices
and retired versions. This pre-production format change supplies no such
converter; old development directories must be recreated deliberately.

### 12. Single arena per shard

Each shard has exactly one arena file. No sharded sub-files, no rotation, no segment-style splits.

This simplifies things:
- One file descriptor per shard's arena.
- One mmap call.
- One contiguous address range.

The drawback: a single arena can grow to many GBs and never shrinks. `grow_to` refuses a shrink outright with `ShrinkRequested`; there is no hole-punching, no truncation and no compaction path (§8 under Growth). The arena grows monotonically for the life of the data directory.

Arena rotation — splitting the file for snapshot-friendly partitioning — is not designed and not built.

## Byte-Level Layout

The exact bytes in `arena.bin`. Implementers MUST produce this layout; clients of the file (recovery, snapshots, debugging tools) parse it.

### 1. Overall structure

```
[header: 4096 bytes]
[slot 0:  64 bytes]
[slot 1:  64 bytes]
[slot 2:  64 bytes]
...
[slot N-1: 64 bytes]
```

The file's total size is **exactly** `4096 + slot_count_capacity × 64`, and that is an opened-file invariant, not an approximation: `open` stats the file, computes the expected size from the header's `slot_count_capacity`, and refuses the arena with `FileSizeInconsistent` if they differ. The header's capacity therefore never "runs ahead" of the file — growth extends the file with `fallocate` and updates the capacity in the same sequence, and a crash between the two leaves a file the next open refuses rather than silently accepts (§13 under Growth).

### 2. The header (4096 bytes)

| Offset | Size (bytes) | Field | Type |
|---|---|---|---|
| 0 | 4 | magic | ASCII "BARN" (0x42 0x41 0x52 0x4E) |
| 4 | 4 | format_version | u32, little-endian |
| 8 | 16 | shard_uuid | UUIDv7 bytes |
| 24 | 4 | vector_dim | u32 LE, embedding compatibility dimension (1024) |
| 28 | 4 | slot_size | u32 LE (must be 64) |
| 32 | 8 | slot_count_capacity | u64 LE |
| 40 | 8 | slot_count_in_use | u64 LE (advisory) |
| 48 | 16 | embedding_model_fp_active | [u8; 16] |
| 64 | 8 | created_at | u64 LE, unix nanoseconds |
| 72 | 8 | last_grow_at | u64 LE |
| 80 | 4 | header_crc32c | u32 LE, computed over bytes [0..80] |
| 84 | 4012 | reserved | zero |

Endianness is **little-endian** for storage. (The wire protocol uses big-endian; storage uses LE because it matches modern x86_64 and ARM native order.)

The `header_crc32c` covers bytes **`[0..80]`** — every field before the CRC itself, and nothing after it. The boundary is 80 and not 76: 76 would split `last_grow_at_unix_nanos`, which spans bytes 72..80, leaving half a field uncovered for no reason. The constant is `HEADER_CRC_COVERAGE_END = 80`.

Validating the header at open catches accidental header corruption before anything depends on the file, and the CRC is checked **before** the field-by-field comparisons so a corrupted UUID is not reported as a shard mismatch.

### 3. The slot (64 bytes)

The slot is exactly `SlotMeta`, at offset zero, with 64-byte alignment.

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 4 | slot_version, u32 LE |
| 4 | 4 | flags, u32 LE |
| 8 | 16 | embedding_model_fp_short (full 16-byte fingerprint) |
| 24 | 8 | created_at_unix_nanos, u64 LE |
| 32 | 8 | last_modified_at_unix_ns, u64 LE |
| 40 | 4 | metadata_crc32c, u32 LE |
| 44 | 20 | reserved |

CRC32C hashes bytes `[0..40]`, excluding the CRC and reserved tail. Every
slot mutation refreshes it. Slot CRC verification remains test-only.
Flag bits are OCCUPIED=1, TOMBSTONED=2, PENDING_WRITE=4,
HARD_FORGOTTEN=8; higher bits are reserved.

### 4. Cache-line padding consideration

The slot occupies one 64-byte cache line. Both the header and the stride
are multiples of 64; neither metadata nor a slot straddles a cache line.

### 5. Page boundaries and slots

A 4096-byte page holds 64 slots. The 4096-byte header puts slot zero at a
page boundary; with a 64-byte stride no slot straddles a 4096-byte page.

### 6. Vector storage format

There is no vector storage format in an arena slot. The header's
`vector_dim` remains an embedding-compatibility assertion against
`brain_core::VECTOR_DIM` (1024), independently of `slot_size=64`.
The sealed vector representation belongs to the metadata store.

### 7. Slot ID to offset

```rust
fn slot_offset(slot_id: u64) -> usize {
    HEADER_SIZE + (slot_id as usize) * SLOT_SIZE
}

const HEADER_SIZE: usize = 4096;
const SLOT_SIZE: usize = 64;
const VECTOR_DIM: usize = 1024; // compatibility assertion, not slot geometry
```

Slot ID 0 is the first slot at file offset 4096. Slot ID `slot_count - 1` is the last slot at file offset `4096 + (slot_count - 1) × 64`.

### 8. The MemoryId encodes the slot

`MemoryId` packs a namespace (32 bits), slot index (48 bits), version
(32 bits), and reserved low 16 bits. The slot identifies an arena position;
the full ID identifies a redb memory row. Reads resolve the full primary key,
not an arena vector or a separate arena version lookup.

Slot IDs come from the persisted shard-wide reservation cursor and witness.
The namespace's `SLOT_VERSIONS` tracks the current or retired generation.
Reclaim records a monotonic version above the departing occupant, in the
same transaction as row deletion. Exhausted generations stay occupied.
Arena version is used for stale hard-forget and reclaim guards.

### 9. The empty-arena case

A fresh arena has a valid header, capacity 1024 and zero slots. Its logical
length is `4096 + 1024*64 = 69,632` bytes. Zero slots have no initialized
slot CRC. The first live slot reservation starts at 1 and advances the
persistent cursor before handing out any indices.

### 10. Reading slots that haven't been written

Fresh file regions read as zero metadata, with OCCUPIED unset. No payload
can be inferred from an unoccupied slot. Allocation bookkeeping treats
nonzero versions and PENDING_WRITE as accounted-for positions.

### 11. Verification on load

At startup, after the file is mmap'd, Brain checks the header — not optionally, always, in this order:

1. The file is at least `HEADER_LEN` bytes (`FileTooSmall`).
2. The magic bytes are `"BARN"` (`InvalidMagic`).
3. The header CRC32C over `[0..80]` matches (`HeaderCrcMismatch`). This comes **before** the field comparisons, so corrupted bytes are reported as corruption rather than as a mismatch.
4. `format_version` is exactly 1 (`UnsupportedFormatVersion`). There is no supported range and no migration path.
5. `vector_dim` matches `brain_core::VECTOR_DIM` (1024) (`BadVectorDim`).
6. `slot_size` is exactly 64 (`BadSlotSize`).
7. `shard_uuid` equals the shard's own (`ShardUuidMismatch`).
8. The file size equals `4096 + slot_count_capacity × 64` (`FileSizeInconsistent`).

Every one of these fails shard spawn. Brain does not operate with a malformed arena, and it does not repair one.

There is **no slot-level verification**, at startup or in the background. The startup path verifies the header and nothing else; §11 under Overview says what that leaves undetected.

## Growth

The arena grows during **replay**, not during client writes — live ENCODE never materializes a slot, so allocation does not grow the arena (§8 under Overview). This section specifies how growth happens and who triggers it.

### 1. The growth model

`grow_to(new_capacity_slots)` sets an absolute capacity; the doubling policy lives in its caller. `ensure_slot_capacity` in the recovery driver, handed a slot index a WAL record names, doubles the current capacity until that index is addressable and then calls `grow_to` once. So the sequence of capacities a shard passes through is:

```
1024 → 2048 → 4096 → ... → 1M → 2M → 4M → ...
```

Doubling is amortized-O(1): `O(log n)` grows across a replay run, each one `mremap`. Linear growth would be O(n²) in total.

Initial capacity: 1024 slots (§6 under Overview). Maximum: bounded by the 48-bit slot index and, long before that, by the operator's disk.

**Growth is a recovery-time concern.** A shard that ever wrote more memories than its initial slot count could not recover without it — which is the whole reason it exists. No client write path can trigger it.

### 2. The growth procedure

`grow_to` is a five-step sequence under `&mut self`:

1. Return immediately if the capacity is unchanged; return `ShrinkRequested` if it is lower. The arena never shrinks.
2. Extend the file: `fallocate(fd, 0, 0, 4096 + new_capacity × 64)`.
3. Resize the mapping: `mremap(base, old_size, new_size, MREMAP_MAYMOVE)`. The returned pointer replaces the old base.
4. Update the header in the new mapping — `slot_count_capacity`, `last_grow_at_unix_nanos`, then recompute `header_crc32c` — and re-apply the `madvise` hints, which the new region does not inherit on every kernel.
5. `msync(MS_SYNC)` the header page alone, so the new capacity is durable before any slot in the new region is written (§13).

A failure at step 2, 3 or 5 returns `FallocateFailed`, `MremapFailed` or `MsyncFailed` respectively. There is no partial-success state to unwind: the capacity field is only raised after the mapping has already been resized.

Because `grow_to` takes `&mut self`, no reader can hold a slot borrow across it. That is the whole of the concurrency story at this layer (§10).

### 3. fallocate

`fallocate(fd, 0, offset, length)` extends the file. Mode 0 (the default) means "ensure the requested range is allocated"; if the filesystem supports sparse files, this may not actually write blocks until they're modified.

Brain uses mode 0 (not `FALLOC_FL_KEEP_SIZE`) because Brain wants the file's reported size to grow. This is what tools like `du` and `ls -l` report.

For `XFS` and `ext4`, `fallocate` is fast — it allocates extents without zeroing them. For older filesystems or those without extent support, `fallocate` may fall back to writing zeros, which is much slower; Brain accepts this rare case.

The Linux kernel header for fallocate flags is at [`include/uapi/linux/falloc.h`](https://github.com/torvalds/linux/blob/master/include/uapi/linux/falloc.h).

### 4. mremap

After extending the file, Brain resizes the mapping in place:

```rust
let raw = unsafe {
    libc::mremap(self.base.as_ptr(), self.file_size, new_file_size, libc::MREMAP_MAYMOVE)
};
```

`MREMAP_MAYMOVE` lets the kernel relocate the mapping if there is no contiguous space at the old address. The returned pointer becomes the new base.

`mremap` is also why the arena is hand-rolled `libc` rather than `memmap2`: `memmap2` does not expose `mremap`, so going through it would force the unmap-then-mmap fallback instead of resizing one owned region in place.

Relocation needs no reader coordination, because there can be no concurrent reader. `grow_to` takes `&mut self` and `slot` takes `&self`, so the borrow checker makes a stale pointer unrepresentable: no borrow into the old mapping can outlive the call that moved it. There is **no `arc-swap` on the arena** and no generation to publish — those exist on the HNSW and Tantivy index handles, which do have concurrent readers.

### 5. There is no re-mmap fallback

If `mremap` fails, `grow_to` returns `MremapFailed` and the arena keeps its current capacity. Brain does not fall back to mapping a fresh region and swapping. The primary path is the only path, which is what keeps a single owned region as the invariant.

### 6. When growth fails

`fallocate` can fail with `ENOSPC` (out of disk space) or `EFBIG` (file too large for the filesystem); `mremap` can fail for want of address space; `msync` can fail on a failing device.

Response:
- `grow_to` returns the matching error and the arena keeps its old capacity.
- Growth happens during replay, so the caller is recovery, and the failure surfaces as `RecoveryError::ArenaGrow` naming the slot index and the LSN. **The shard does not come up.** That is the correct outcome: a shard whose arena cannot hold the replayed data set has an incomplete metadata image and cannot complete recovery.
- The operator must address the underlying issue — add disk, or move the data directory.

Brain does **not** delete anything to make room, and there is nothing it could delete. **Eviction does not exist.** There is no eviction mechanism anywhere in the engine: no worker evicts, the consolidation worker never tombstones a source, and salience decay clamps at `SALIENCE_FLOOR = 0.05` and erases nothing. A memory leaves a shard exactly one way: an explicit `forget`, which tombstones the row, after which slot reclamation removes it once the grace window has passed and **retires** its slot index (§10 under Overview).

### 7. Write amplification

Growth uses `fallocate`, which doesn't write data — it just reserves blocks. The actual writing happens lazily as new slots are populated.

So growth itself has minimal write cost (some metadata in the filesystem). The cost is paid as slots fill up, distributed over time.

For NVMe SSDs, this is a non-issue. For older storage with significant block-allocation overhead, the cost is bounded.

### 8. Shrinking

The arena never shrinks in place; `grow_to` refuses a lower capacity.
Retired indices leave metadata positions in the file, costing 64 bytes
each. Compaction must not renumber `MemoryId` slots. Removing the file and
running ordinary checkpoint-skipping replay is not a supported compaction
procedure.

### 9. Pre-allocation

There is **no pre-allocation knob**. `[shard.<shard_uuid>]` is not a config section and `initial_arena_slots` is not a key; writing either is a boot failure, because the config is `deny_unknown_fields`.

`[shard] arena_capacity_bytes` is a real key and does **not** size the arena. It is parsed, validated, reported as a `brain_build_info` label and exposed as the `brain_arena_capacity_bytes` gauge's sibling — and never reaches `ArenaFile::open`. Every shard opens at `DEFAULT_INITIAL_CAPACITY_SLOTS = 1024` and grows during replay.

That costs nothing worth a knob: growth happens only during replay, where the doubling sequence reaches any size in `O(log n)` `mremap` calls, and no client write ever waits on one.

### 10. Growth concurrency

There is no lock. `grow_to` takes `&mut self` on the `ArenaFile`, and the shard holds the arena in an `Rc<RefCell<ArenaFile>>` on its own single-threaded executor — so exclusivity is the `RefCell`'s borrow, taken and dropped around a synchronous call with no `.await` inside it.

Growth happens during replay, before the shard accepts requests, so in practice there is nothing to exclude it from. The `&mut self` signature is what makes the stale-pointer class of bug unrepresentable (§4) rather than what serializes against concurrent writers.

Wall time is `fallocate` plus `mremap` plus one 4 KB `msync`. On a large arena `fallocate` dominates, and on an extent-based filesystem it allocates extents without zeroing them.

### 11. Very large shards

Mapping a 100 GB arena is fine on 64-bit Linux; the question is whether a shard that size makes operational sense. Costs that grow with it:

- TLB pressure, with no huge pages available to relieve it — THP does not back a file-backed mapping (§7 under Overview).
- Recovery time, since replay is what fills the arena.
- Snapshot size, since the bundle copies `arena.bin`.

If a deployment needs more capacity, add shards. That is a **single-node** split — more Glommio executors on more cores of the same machine. Brain is a server; there is no clustering, no replication and no cross-node sharding, and none is planned ([01.05 Hardware and Targets](../01_architecture/05_hardware_and_targets.md)).

### 12. Fragmentation

Because indexes are retired rather than recycled, the arena does not become "swiss cheese" through reuse: it fills densely in index order, and a reclaimed index leaves a permanent hole that nothing fills.

Holes cost the boot scan one flag read each. The scan walks every index up to capacity regardless, so a shard that has forgotten heavily pays the same scan as one that has not — a little wasted page-cache residency and nothing else.

### 13. Header sync on growth

After `fallocate` and `mremap`, Brain updates the header to reflect the new capacity. This update is to the mmap'd region; the kernel will writeback eventually.

To make the new capacity durable across a crash, Brain `msync`s the first 4 KB (the header page):

```rust
unsafe {
    libc::msync(
        arena_base as *mut c_void,
        4096,  // header size
        libc::MS_SYNC,
    );
}
```

`MS_SYNC` blocks until the page is durably written. It is the arena's **only** sync outside the checkpoint's `msync_all`; slot writes are left to the kernel's writeback, because the WAL is the durability mechanism.

The ordering matters: the capacity is made durable *before* any slot in the new region is written. A crash the other way round — slots durable, capacity not — would leave a file whose header describes a smaller arena than it contains.

What a crash between `fallocate` and the header `msync` actually leaves is a file **larger** than its header's capacity describes. The next open does not truncate it and does not log an inconsistency: the file-size check refuses the arena with `FileSizeInconsistent`, and the shard fails to spawn. No data is lost — nothing in the new region was written — but the operator has to truncate the file to `4096 + capacity × 64` by hand before the shard will come up. There is no automatic repair for this case.

---

*Continue to [`02_wal.md`](02_wal.md) for the WAL.*
