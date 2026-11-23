# 08.01 Arena

The vector arena: overview, byte-level layout, and growth. The arena is a memory-mapped flat file holding the vector of every memory that survived a restart.

## Overview

### 1. The arena's purpose

The arena is the **boot-time image of the durable vector set**. It exists to answer one question once per restart — "what vectors does this shard hold?" — so the HNSW can be rebuilt without re-embedding or walking redb.

That makes its requirements narrower than they look:

- **Persistent.** Vectors must survive process restarts.
- **Fast to scan.** The boot rebuild walks every occupied slot in index order.
- **Densely packed.** A shard with 1M memories has 1.5 GB of vectors; layout affects page-cache and TLB behaviour during that scan.
- **Crash-consistent with the WAL.** Its contents must be fully reconstructible by replaying the WAL, because that is the only thing that ever fills it.

It meets these by being a contiguous file mapped into Brain's address space with `MAP_SHARED`. Replay writes slots by memcpy into the mapping; the rebuild reads them as `&Slot` borrows. The kernel's page cache handles residency.

**What the arena is not**: it is not where a live vector lives, and it is not read on the request path. The durable home of a live memory's full-precision embedding is redb's `memory_vectors` table, and it is the only one. §11 and [`03_write_path.md`](03_write_path.md) §5 are the full account.

### 2. Slots, not records

The arena is organized as an array of fixed-size **slots**, not as a sequence of variable-length records.

```
arena.bin:
  [header: 4096 B] [slot 0] [slot 1] [slot 2] ...  [slot N-1]
                   ^                          ^
                   64-byte aligned, 1600 B    free (never written, or reclaimed)
```

Each slot is 1600 bytes:
- 1536 bytes — the 384-dim f32 vector.
- 64 bytes — slot metadata (version, flags, fingerprint, timestamps, CRC).

The fixed slot size means:
- Slot index → byte offset is `4096 + slot_id * 1600`. No indirection table.
- Slot indexes are issued from a monotonic per-shard counter and are **retired, not recycled**: a reclaimed index is not handed out again by the live path (§10).
- A slot is therefore written at most once per index per process lifetime, by replay.

Brain does not pack arbitrary lengths into a flat file. Variable-length data (text, edges) lives in the metadata store; the arena is for fixed-size vectors only.

### 3. Why 1600 bytes per slot

The slot size is dictated by:

- Vector size: 384 × 4 = 1536 bytes.
- Metadata: enough to hold version, flags, fingerprint reference, alignment padding.

Brain uses 64 bytes of metadata to:
- Make the slot a multiple of 64 (a cache line). Vectors are SIMD-loaded; alignment matters.
- Pack the version, flags, and small reference fields without overflow.

Total: 1600 bytes = 25 × 64-byte cache lines.

The next-larger natural choice is 2048 bytes (32 cache lines). It was rejected: 28% wasted space, with no operational benefit.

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
- `bit 3` — hard-forgotten (the vector was zeroed; informational).
- bits 4–31 — reserved.

`embedding_model_fp_short` carries the same 16 bytes as the memory row's `embedding_model_fp`; the field name is a leftover and nothing is truncated. **Nothing reads it to filter anything** — there is no cross-fingerprint exclusion anywhere in the engine ([`../07_embedding/05_fingerprinting.md`](../07_embedding/05_fingerprinting.md) §6). It is provenance written beside the vector so the two cannot be separated.

§3.2 under Byte-Level Layout is the authoritative table; it and this one must agree.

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
- 4096 bytes (header) + 1600 × 1024 bytes = 1,642,496 bytes ≈ 1.6 MB.

That is the only initial capacity a build uses. `ShardSpawnConfig::arena_initial_capacity_slots` exists and is set to the constant at construction; nothing in the server overrides it, and `[shard] arena_capacity_bytes` does **not** reach it (§9 under Growth).

Because the arena is filled by replay rather than by the live path, the initial capacity barely matters: replay grows it on demand to fit the whole recovered data set, however large.

The default shard count is one per core less one, so per-node arena footprint is a function of the machine's cores and the corpus, not of a fixed shards-per-node figure.

### 7. Mapping into Brain's address space

At startup, Brain:

1. Opens `arena.bin` for read+write, creating it if absent.
2. If the file is empty, creates it: `fallocate` to `4096 + initial_capacity * 1600`, map, write the header, `msync` the header page. If it is non-empty, maps it and validates the header (§11).
3. Calls `mmap(NULL, file_size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0)` over the **whole** file.
4. Applies `madvise` hints: `MADV_RANDOM` (the access pattern is not sequential once the rebuild is past) and `MADV_DONTDUMP` (keep 1.5 GB of embeddings out of a core dump). Both are advisory; a failure is logged at warn and ignored.

The mmap is `MAP_SHARED` — writes through the pointer are persisted to the file. Brain does **not** use `MAP_PRIVATE`; that would create a private copy on write.

Larger huge-page mappings are not used:

- `MAP_HUGETLB` requires explicit kernel reservation.
- **Transparent Huge Pages do not apply to the arena at all**, because THP does not back a file-backed mapping on a regular filesystem. There is nothing to enable and nothing to tune.

Brain accepts regular 4 KB pages. Beyond very large arenas the answer is more shards, not huge pages.

### 8. Writes: replay, and one live exception

Vectors are written into slots by **WAL replay at startup**, not by the live write path. `write_encoded_slot` copies the vector out of the `EncodePayload`, sets `OCCUPIED`, stamps the slot version, the model fingerprint and the record's timestamps, and refreshes the slot CRC. See [`03_write_path.md`](03_write_path.md) §5.

The mechanism is a memcpy into the mapped region, through `slot_mut(idx) -> &mut Slot`. Exclusive access is enforced by the borrow checker: `slot_mut` and `grow_to` take `&mut self`, while `slot` takes `&self`, so a write cannot coexist with a read at this layer.

The kernel marks the affected pages dirty and writes them back on its own schedule. Brain does not rely on that for durability — the WAL is the durability mechanism, and **no arena write is fsync'd on any request path**. The only `msync` of the slot region is the checkpoint's `msync_all` ([`05_checkpointing.md`](05_checkpointing.md) §3); growth additionally `msync`s the header page alone (§13 under Growth).

### 8a. Hard forget is a live arena write

One operation does reach the arena while the server is running: a **hard `forget`**. `hard_forget_slot(slot_idx, expected_version)` zeroes the slot's 384 floats, sets `TOMBSTONED | HARD_FORGOTTEN`, and refreshes the CRC.

It has to. Hard forget promises the plaintext-derived embedding is no longer recoverable from the file, and because the arena is filled only by replay, a memory encoded in a *prior* run keeps its floats in the mapped file until the next restart — which may never come. Zeroing closes that gap immediately instead of deferring to a replay that mirrors it.

Two guards that the replay path does not need:

- **Occupancy.** A memory encoded in the *current* run has no arena slot, so its index is either out of range or points at an unrelated slot. Only an occupied slot is touched; a same-run hard forget is a no-op here, and that memory's at-rest homes (redb, the lexical index) are purged elsewhere.
- **Slot version.** If a newer memory holds this index, its `slot_version` will not match `expected_version`, and zeroing would destroy live data. A mismatch is a no-op.

The call returns whether it zeroed anything, and is idempotent: a second call on an already-zeroed occupied slot re-zeroes it.

### 9. Reads via pointer access

`slot(&self, idx) -> &Slot` hands out a borrow into the mapping, bounds-checked against `capacity_slots` and panicking past it. The vector is reachable as `&[f32; 384]` with no copy.

This is the chapter's **only** zero-copy read. A redb read of the same memory's metadata is a full deserialize ([`00_purpose.md`](00_purpose.md), "What this spec defines").

Alignment is free: slots start at `4096 + n × 1600`, and both 4096 and 1600 are multiples of 64, so every slot — and therefore every vector — is cache-line-aligned. `Slot` is `#[repr(C, align(64))]` and a compile-time assertion pins its size at 1600 and its alignment at 64.

In production this happens in **exactly one place**: the boot rebuild of the memory HNSW, once per restart ([`04_recovery.md`](04_recovery.md) §8). Nothing on the request path reads a slot.

### 10. The free list exists and serves nothing

`SlotAllocator` holds a free list plus a next-fresh counter, and is rebuilt from the post-replay arena at startup by scanning slot metadata: a slot counts as *used* if `OCCUPIED` or `PENDING_WRITE` is set or its `slot_version` is above zero, and every non-occupied slot below the highest used index goes onto the free list.

**Nothing in production allocates from it.** The shard holds one, and the only path that calls `alloc` is a `ShardRequest::AllocSlot` whose sole callers are tests. The live write path reserves an index from a monotonic `AtomicU64` instead, and replay writes the index the WAL record already names. Slot reclamation does not push the freed index back, either: it records the slot's next version in `SLOT_VERSIONS` so the index is **retired** rather than freed ([`03_write_path.md`](03_write_path.md) §2).

So the allocator's state is built at boot and read by nothing afterwards — which is also why `brain_arena_slots_used` is derived from the metadata store's row count rather than from `used_count()`, which would always report 0.

The free list is not persisted. If it were ever reconnected, the arena's slot flags would be its source of truth.

### 11. The arena is not the source of truth

As stated in [`00_purpose.md`](00_purpose.md) §4: the WAL is the source of truth, not the arena.

The arena is, more precisely, the **boot-time image** of every durable memory: replay fills it, and nothing on the live path adds to it. It is therefore authoritative for the boot-recovery index rebuild and only for that. A rebuild at runtime must read the durable write-time vectors from redb, because a runtime rebuild from the arena would silently drop every memory encoded since the process started.

If the arena is corrupted — a bit flip on disk, a partial write before the kernel's writeback — **Brain does not detect it.** This is worth stating as plainly as the positive claims:

- A slot's `metadata_crc32c` is written on every slot write and **verified by nothing** on a running server. There is no scrubber: none of the 29 `WorkerKind` variants walks arena slots, and `EdgeScrub` walks the edge tables.
- No read recomputes a vector's norm or checks it for finiteness. The boot rebuild inserts what the slot holds.
- The arena **header's** CRC *is* verified, at open, and a mismatch refuses startup (§11). That covers the header's 80 covered bytes and nothing else.

What makes this survivable rather than dangerous is that the arena is derived state. A corrupt slot produces a wrong HNSW edge for that memory, not a wrong stored memory: the vector redb holds is untouched, and the next restart's replay overwrites the slot from the WAL record. Corruption is repaired by replay or by restoring a snapshot, neither of which needs to have noticed it.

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
[slot 0:  1600 bytes]
[slot 1:  1600 bytes]
[slot 2:  1600 bytes]
...
[slot N-1: 1600 bytes]
```

The file's total size is **exactly** `4096 + slot_count_capacity × 1600`, and that is an opened-file invariant, not an approximation: `open` stats the file, computes the expected size from the header's `slot_count_capacity`, and refuses the arena with `FileSizeInconsistent` if they differ. The header's capacity therefore never "runs ahead" of the file — growth extends the file with `fallocate` and updates the capacity in the same sequence, and a crash between the two leaves a file the next open refuses rather than silently accepts (§13 under Growth).

### 2. The header (4096 bytes)

| Offset | Size (bytes) | Field | Type |
|---|---|---|---|
| 0 | 4 | magic | ASCII "BARN" (0x42 0x41 0x52 0x4E) |
| 4 | 4 | format_version | u32, little-endian |
| 8 | 16 | shard_uuid | UUIDv7 bytes |
| 24 | 4 | vector_dim | u32 LE (must be 384) |
| 28 | 4 | slot_size | u32 LE (must be 1600) |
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

### 3. The slot (1600 bytes)

```
+------+------+------+------+ -+
|     vector (1536 bytes)    |  |
|   384 × f32 little-endian  |  |
|                            |  |
+----------------------------+  |  1600 bytes total
|   slot metadata (64 bytes) |  |
+----------------------------+ -+
```

#### 3.1 Vector (1536 bytes)

384 f32 values, little-endian, contiguous. Element 0 is at byte offset 0 within the slot; element 383 is at byte offset 1532.

The values **should** be finite and form a unit-norm vector, and the format does not enforce it. `Slot` derives `bytemuck::Pod`, which admits any bit pattern — f32 includes NaN, Inf and subnormals as representable values — so the arena layer validates neither finiteness nor norm, on write or on read.

Where the invariant is actually established is at the vector's two entry points, both outside this layer: the model's own post-pooling checks, and `ENCODE_VECTOR_DIRECT`'s validation ([`../07_embedding/02_inference_pipeline.md`](../07_embedding/02_inference_pipeline.md) §30–§33). A vector that got into redb satisfied one of them; replay copies it here unexamined. Nothing re-checks it afterwards (§11).

A **hard-forgotten** slot is the deliberate exception: its 384 floats are all zero, which is not a unit vector. `HARD_FORGOTTEN` in the flags is what marks it (§8a).

#### 3.2 Slot metadata (64 bytes)

Slot metadata is at byte offset 1536–1599 within the slot.

| Offset within metadata | Size | Field | Type |
|---|---|---|---|
| 0 | 4 | slot_version | u32 LE |
| 4 | 4 | flags | u32 LE |
| 8 | 16 | embedding_model_fp_short | [u8; 16] |
| 24 | 8 | created_at | u64 LE, unix nanoseconds |
| 32 | 8 | last_modified_at | u64 LE |
| 40 | 4 | metadata_crc32c | u32 LE, computed over metadata bytes [0..40] plus the full 1536 vector bytes |
| 44 | 20 | reserved | zero |

The `metadata_crc32c` covers the slot's vector and every metadata field before the CRC itself, so one value spans the whole slot except the CRC and the reserved tail. The coverage boundary is **40**, not 36: 36 would split `last_modified_at_unix_nanos`, which spans 32..40. The constant is `META_CRC_COVERAGE_END = 40`, matching the header's `[0..80]` for the same reason.

The CRC is **refreshed on every slot write** and **verified by nothing**. Computing it per read would cost more than the read; there is no scrubbing worker to do it in the background, and recovery overwrites a slot rather than checking it (§11). The field is written so that a future verifier has something to compare against, and today nothing compares.

The flags layout:

| Bit | Meaning |
|---|---|
| 0 | Slot occupied (1 = has a memory; 0 = free) |
| 1 | Tombstoned (1 = forgotten, awaiting reclaim) |
| 2 | Pending-write (1 = write in progress; transient) |
| 3 | Hard-forgotten (1 = vector was zeroed; informational) |
| 4–31 | Reserved (zero) |

The combination `bit 0 = 1, bit 1 = 1` is "occupied but tombstoned" — the slot still holds its vector and metadata, but the memory is no longer queryable. Adding `bit 3` says the vector has been zeroed as well (§8a).

A slot's bits never go back to 0 in practice. Reclamation deletes the memory row and retires the index through `SLOT_VERSIONS`; it does not clear the slot's flags, and no later encode is handed that index (§10). The free state exists in the format and is reached only by a slot that was never written.

### 4. Cache-line padding consideration

Slot size 1600 is a multiple of 64 (cache line size). Slot offsets `4096 + n × 1600` are also multiples of 64 because 4096 is, and 1600 is. So slots are naturally cache-line-aligned.

Each slot's vector starts at offset 0 of the slot, which is cache-line-aligned. Each slot's metadata starts at offset 1536, also cache-line-aligned (1536 = 24 × 64).

Padding slots to 1664 (26 cache lines) to align with 4 KB page boundaries every 16 slots was considered and rejected:

- Wastes 64 bytes per slot (4% overhead at 1.5 GB scale = 60 MB of padding for 1M slots).
- Doesn't help TLB utilization meaningfully — the working set during search isn't 16 sequential slots.
- Adds complexity (slot offset computation becomes more error-prone).

Brain sticks with 1600.

### 5. Page boundaries and slots

A slot's bytes may straddle a 4 KB page boundary. With slot size 1600:

- Slot 0 starts at offset 4096 (page-aligned).
- Slot 1 starts at offset 5696 (within the same page).
- Slot 2 starts at offset 7296 (in the next page; specifically, page 8192 starts within slot 2).

This means a single slot may span two pages. For random access patterns (which ANN search has), this is fine — the page cache loads both pages, and access patterns aren't sequential anyway.

For sequential scans (during recovery, scrubbing), reading slots in order accesses pages in order, which the kernel readahead handles efficiently.

### 6. Vector storage format

Each f32 is 4 bytes, little-endian IEEE 754. NaN, ±Inf, and subnormals are technically representable; Brain validates that vectors contain only finite values.

A normalized 384-dim vector has typical f32 element magnitudes of ~0.05 (since 1/sqrt(384) ≈ 0.051). The full IEEE 754 dynamic range is wildly more than needed; Brain uses f32 for SIMD efficiency, not range.

f16 (half precision) is a future possibility:
- 2× storage savings (768 bytes per vector instead of 1536).
- Sufficient precision for cosine similarity at 384 dim.
- But: poorer SIMD support on x86 (gather/scatter required), and the model itself outputs f32.

f32 is the choice: the poorer x86 SIMD support and the f32 model output outweigh the storage saving.

### 7. Slot ID to offset

```rust
fn slot_offset(slot_id: u64) -> usize {
    HEADER_SIZE as usize + (slot_id as usize) * SLOT_SIZE
}

const HEADER_SIZE: u32 = 4096;
const SLOT_SIZE: u32 = 1600;
const VECTOR_DIM: usize = 384;
```

Slot ID 0 is the first slot at file offset 4096. Slot ID `slot_count - 1` is the last slot at file offset `4096 + (slot_count - 1) × 1600`.

### 8. The MemoryId encodes the slot

A `MemoryId` is 16 bytes laid out as ([02.03 Identifiers](../02_data_model/02_memory.md)):

```
[shard_id_runtime: 2 bytes]
[slot_id: 6 bytes]
[slot_version: 4 bytes]
[reserved: 4 bytes]
```

The `slot_id` is 48-bit, allowing up to 2^48 ≈ 281 trillion slots per shard — far beyond any practical limit. The final 4 bytes are reserved and zero in v1.

`slot_version` is 32-bit and lives in redb's `slot_versions` table, keyed by `slot_id`. A never-used index mints version 1. Reclaiming an index stores **one past** the version its departing occupant held, which is the version a next occupant would be minted with — so a stale reference to the old occupant cannot match. At `u32::MAX` the store refuses the write with `Exhausted` rather than wrapping, because wrapping would let one `MemoryId` identify two different memories; the caller decides what to do, and the engine does not auto-retire.

**A `MemoryId` lookup does not touch the arena.** The id is the primary key of the `memories` table in redb: a get either finds the row or does not. The slot version is already baked into the key, so a stale id simply misses — there is no two-step "read the slot, compare the version" validation on any read path, and nothing cross-checks the slot's copy of the version against redb's.

What the arena's copy of `slot_version` is for is the hard-forget guard of §8a, which uses it to refuse zeroing a slot a newer memory holds.

### 9. The empty-arena case

A freshly-initialized arena (no memories yet) has:

- Header populated with zeros except for the magic, format version, shard UUID, and dimensions.
- All slots zeroed (their flags bit 0 = 0, indicating free).
- `slot_count_capacity = 1024` (default initial capacity).
- File on disk: 4096 + 1024 × 1600 = 1,642,496 bytes ≈ 1.6 MB, sparse if the filesystem supports it.

Slot indexes on the live path come from a monotonic counter that starts at 1, so the first encode is slot 1 and subsequent encodes take 2, 3, 4, … in order. Slot index 0 is never issued; the counter is seeded at boot with `fetch_max` from the persisted high-water mark and never moves backwards, so reclaimed indexes are not reissued by the live path and the arena fills densely in index order. ([`03_write_path.md`](03_write_path.md) §2.)

### 10. Reading slots that haven't been written

A slot in the file's reserved-but-not-written region returns zeros when read. The flags' bit 0 is 0 (free), so Brain correctly identifies it as not occupied. The vector bytes are zero, but Brain never reads vectors from free slots.

This depends on the filesystem honoring the sparse-file convention (or initializing zeroes on allocation, which Brain does explicitly via `fallocate` followed by no writes).

### 11. Verification on load

At startup, after the file is mmap'd, Brain checks the header — not optionally, always, in this order:

1. The file is at least `HEADER_LEN` bytes (`FileTooSmall`).
2. The magic bytes are `"BARN"` (`InvalidMagic`).
3. The header CRC32C over `[0..80]` matches (`HeaderCrcMismatch`). This comes **before** the field comparisons, so corrupted bytes are reported as corruption rather than as a mismatch.
4. `format_version` is exactly 1 (`UnsupportedFormatVersion`). There is no supported range and no migration path.
5. `vector_dim` is exactly 384 (`BadVectorDim`).
6. `slot_size` is exactly 1600 (`BadSlotSize`).
7. `shard_uuid` equals the shard's own (`ShardUuidMismatch`).
8. The file size equals `4096 + slot_count_capacity × 1600` (`FileSizeInconsistent`).

Every one of these fails shard spawn. Brain does not operate with a malformed arena, and it does not repair one.

There is **no slot-level verification**, at startup or in the background. The startup path verifies the header and nothing else; §11 under Overview says what that leaves undetected.

## Growth

The arena grows during **replay**, not during client writes — the live path never writes a slot, so it never needs one (§8 under Overview). This section specifies how growth happens and who triggers it.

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
2. Extend the file: `fallocate(fd, 0, 0, 4096 + new_capacity × 1600)`.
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
- Growth happens during replay, so the caller is recovery, and the failure surfaces as `RecoveryError::ArenaGrow` naming the slot index and the LSN. **The shard does not come up.** That is the correct outcome: a shard whose arena cannot hold the replayed data set has an incomplete vector image, and serving from it would silently drop memories.
- The operator must address the underlying issue — add disk, or move the data directory.

Brain does **not** delete anything to make room, and there is nothing it could delete. **Eviction does not exist.** There is no eviction mechanism anywhere in the engine: no worker evicts, the consolidation worker never tombstones a source, and salience decay clamps at `SALIENCE_FLOOR = 0.05` and erases nothing. A memory leaves a shard exactly one way: an explicit `forget`, which tombstones the row, after which slot reclamation removes it once the grace window has passed and **retires** its slot index (§10 under Overview).

### 7. Write amplification

Growth uses `fallocate`, which doesn't write data — it just reserves blocks. The actual writing happens lazily as new slots are populated.

So growth itself has minimal write cost (some metadata in the filesystem). The cost is paid as slots fill up, distributed over time.

For NVMe SSDs, this is a non-issue. For older storage with significant block-allocation overhead, the cost is bounded.

### 8. Shrinking

The arena does not shrink, and `grow_to` refuses to try: a lower capacity returns `ShrinkRequested`.

Slots whose memory was forgotten and reclaimed stay allocated in the file. There is no hole-punching, no truncation and no compaction.

Why:
- Slot indexes are retired rather than recycled, so compacting would have to move live slots and remint their `MemoryId`s — breaking the one identifier guarantee the engine makes.
- The arena is derived state, so the honest way to reclaim its space is to delete the file and let the next boot's replay rebuild a dense one.
- The cost of a dead slot is 1600 bytes.

A compaction tool is not designed and not built.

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

What a crash between `fallocate` and the header `msync` actually leaves is a file **larger** than its header's capacity describes. The next open does not truncate it and does not log an inconsistency: the file-size check refuses the arena with `FileSizeInconsistent`, and the shard fails to spawn. No data is lost — nothing in the new region was written — but the operator has to truncate the file to `4096 + capacity × 1600` by hand before the shard will come up. There is no automatic repair for this case.

---

*Continue to [`02_wal.md`](02_wal.md) for the WAL.*
