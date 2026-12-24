# 09.06 Vector Index Persistence & Recovery

Every vector index of an exact space holds **derived** state. The source of
truth for a memory's vector is its sealed row in the space's vector frames
([`08.03 §7`](../08_storage/03_write_path.md)); membership, liveness and the
embedding model are the memory's row in `MEMORIES_TABLE`. Any index can be
rebuilt from those two. What differs per tier is whether the index survives a
restart, where its bytes live, and what a crash leaves behind.

This file specifies the three tiers of a space generation's memory-vector
index, the on-disk layout of the persisted tier, its publish protocol, its
crash recovery, and the memory budget every tier shares. The probe, the codes
and the planner's choice are in [`07_hnsw_pq.md`](07_hnsw_pq.md).

## 1. The tiers of a generation

| Tier | Structure | Resident | On disk | Survives restart |
|---|---|---|---|---|
| **Exact** | none: the exact scan over the generation's vector frames | nothing beyond the slot's warm set | the vector frames | nothing to survive |
| **RAM ANN** | `MemoryAnn`: an `hnsw_rs` graph whose nodes hold 8-bit RaBitQ codes | the whole graph | nothing | no; rebuilt on demand |
| **Disk IVF** | `DiskIvf`: resident centroids and list directory over sealed RaBitQ code chunks, reranked from the vector frames | manifest (centroids + directory), unflushed tails, cached chunks | manifest, chunk segments, vector frames | yes; restart loads the manifest and rebuilds only the tail |

A generation holds at most one RAM ANN and one disk IVF. Which of them it
builds is decided in bytes against budgets, never in row counts (§2). Which
structure a given recall uses is decided per query by the planner from
estimates ([`07_hnsw_pq.md §5`](07_hnsw_pq.md)).

Plaintext vectors and decrypted codes live only in RAM. No index is ever
read through `mmap`: a page fault blocks the reading thread at an unplanned
point and cannot be batched or bounded.

## 2. Which index a generation builds

Let `n` be the generation's vector rows (an O(1) count held by the resident
records), `A` the shard's `VectorBudget` (§8) and `ann_bytes_per_node` the
RAM ANN node size from its layout (code record + half-width + `2·m × 16`, 1,556 B at `m` 16).

- **No index** while the exact scan is the cheaper path. The planner asks for
  an index (`ann_wanted`) only when a scan's estimate exceeds a probe's
  ([`07_hnsw_pq.md §5`](07_hnsw_pq.md)). Because `exact_row` is measured, a
  faster scan raises this boundary without a code change.
- **RAM ANN** when `n × ann_bytes_per_node` fits what `A` has not reserved for
  other generations.
- **Refused before the build** when `n × ann_bytes_per_node` exceeds `A` less its
  pinned bytes: the RAM ANN moves to `Refused` without building, and is wanted
  again once `n` fits the bytes available then.
- **Disk IVF** when `n × ann_bytes_per_node > A` (it can never fit), or when the
  budget refuses a RAM ANN reservation (`OverBudget`). The disk index is
  persisted, so a refusal never repeats its build.
- **Back to RAM ANN** only when `n × ann_bytes_per_node ≤ A / 2`. Leaving a tier
  costs a rebuild; requiring a factor of two between the switch points bounds
  rebuild work at O(1) amortised per row. The disk index of a generation that
  moved back is kept until compaction drops it.

## 3. On-disk layout of the disk IVF

The disk index lives beside the space's lexical indexes:

```
ns/<uuid>/spaces/<space>/derived/memory_ivf/
  manifest-<seq>     sealed under the space payload key, CRC32C trailer
  chunks/<segment>   append-only chunk segments
```

**Manifest.** One sealed document per published state. It binds:

| Field | Meaning |
|---|---|
| records identity | the space's records database the index was built from |
| generation | the space generation it describes |
| model fingerprint | the embedding model every coded vector was produced by |
| rotation seed | the seed of the randomised Walsh–Hadamard rotation ([`07_hnsw_pq.md §3`](07_hnsw_pq.md)) |
| chunk size | `CHUNK`, measured at build (§3.1) |
| centroids | `nlist × VECTOR_DIM` f32 |
| list directory | per list: chunk pointers, live count, dead count, radius (the largest distance from the centroid to a member) |
| watermark | the vector placement `(segment, offset)` the index has covered |

A manifest whose bound records identity, generation or model fingerprint does
not match the space it is opened for is refused, and the index is `Absent`.

**Chunk segments.** Same segment header and framing as vector segments: a
64-byte CRC32C header, then length-prefixed sealed bodies. One chunk holds at
most `CHUNK` bytes of code rows of **one list under one key domain**, and is
sealed on its own. A list therefore holds one chunk per key domain present in
it. Compaction writes a list's chunks contiguously, so a probe of the list is
one extent.

### 3.1 Chunk size

`CHUNK` is the bandwidth–delay product of the data device: measured latency ×
measured bandwidth, sampled at the first build, rounded up to 4 KiB and
recorded in the manifest. One chunk then costs about one I/O round trip. The
target list size is one chunk of codes, so `nlist = ⌈n × code_row / CHUNK⌉`,
and a list splits when it reaches `2 × CHUNK` (§5).

## 4. Key domains and erasure

**Every code is sealed under the same key as its vector.** A chunk holds rows
of one subject, sealed under that subject's data key, or rows with no subject,
sealed under the space payload key. This is the frame rule
([`08.03 §7`](../08_storage/03_write_path.md)) applied to codes.

- **Subject erasure is immediate.** Destroying a subject's key makes its
  vector rows and its codes unreadable at once. A chunk whose key is destroyed
  fails to open and is skipped by a probe; its rows never take a candidate
  slot.
- **Resident plaintext follows the key.** The chunk cache is keyed by key
  domain. Erasure drops every cached chunk of that domain, and invalidates the
  RAM ANN of every generation holding the subject's rows, so no plaintext of an
  erased subject stays resident.
- **Bytes are reclaimed later.** Compaction rewrites the affected lists and
  deletes the old segments when no pinned reader holds them.

The manifest holds no row data: centroids are means over many rows, and the
directory holds counts and pointers.

## 5. Maintenance

| Event | Effect on the disk IVF |
|---|---|
| Vector record commits | The row is assigned to its nearest centroid, encoded and appended to its list's tail for its key domain. No WAL record: the tail is derived from placements past the watermark. |
| Tail reaches `CHUNK` | The tail is sealed into a chunk, appended to a chunk segment and fsynced; the next manifest publish includes it. |
| Forget / retire | The list's dead count rises. The list is found through `MEMORY_IVF_LIST` (memory id → list, 16 + 4 B), written in the same transaction as the vector pointer. Correctness never depends on it: every candidate is re-read from the query's records snapshot. |
| `dead_bytes ≥ live_bytes` on a list | Compaction rewrites the list into one contiguous extent in a new segment and publishes a manifest. Rewrite cost is O(1) amortised per delete (doubling argument). |
| List reaches `2 × CHUNK` | Split by 2-means into two lists. Rows of neighbouring lists whose nearest centroid changed are reassigned; no other row moves. Lists stay balanced as data grows, so there is no global retrain. |
| Subject erased | §4. |

The initial build, checkpoints, compaction and splits all run as background
jobs on the shard's single build seat, shared with RAM ANN builds. A build step
is sized so its measured time stays within the measured p50 of a foreground
recall, so a foreground recall waits at most one step. Each build logs one
INFO summary: `lists`, `codes`, `bytes`, `build_ms`, `steps` and its outcome.

The initial build samples a reservoir of vectors (sized from the build's
budget reservation) by streaming frames in placement order, trains balanced
centroids on it, then streams every live vector once more to assign, encode
and append. It publishes a manifest whose watermark is the last placement
processed.

## 6. Publish protocol

A manifest becomes visible only through this sequence:

1. Every chunk it references is written and its segment fsynced.
2. The manifest is written to a temporary file, sealed, with its CRC32C
   trailer, and fsynced.
3. It is renamed to `manifest-<seq>` with a no-replace rename.
4. The directory is fsynced.

A manifest is published at build completion, after each compaction or split,
and at a checkpoint whenever the tails hold `CHUNK × nlist` bytes in total.
The previous manifest and any segment it references stay on disk until no
pinned reader holds them (the snapshot-set mechanism vector frames use).

## 7. Crash recovery

| Failure | Behaviour |
|---|---|
| Crash during a chunk write | The chunk is in no published manifest. The segment's torn tail fails framing validation and is truncated at the next open. |
| Crash during a manifest publish | The no-replace rename makes either the old or the new manifest visible, never a mix. |
| Manifest fails its CRC or its open | The index is `Absent` and is rebuilt in the background. |
| Manifest older than the data | The tail is rebuilt: codes for placements past the watermark are recomputed from the frames. The checkpoint rule (§6) bounds this to at most one chunk per list. |
| Manifest bound to other records, generation or model | Refused; `Absent`; rebuilt. |

Chunk AEAD tags authenticate every code byte; the manifest carries a seal and a
CRC32C trailer; segment headers carry CRC32C.

While a disk index is `Absent`, `Building` or `Loading`, the planner serves
the space from the paths that are ready: the RAM ANN if one fits, otherwise
the exact scan bounded by its deadline share, reported `SemanticPartial` when
it stops early. A rebuild of a 1M-row space reads its frames twice at device
bandwidth and runs on the build seat; it never blocks a recall.

**The RAM ANN is not persisted.** After a restart every generation's RAM ANN is
`Absent` and is rebuilt on demand. It is admitted new vectors as their records
commit, tombstones retired ids, and is dropped on invalidation.

## 8. Lazy loading and the shared budget

| Stage | Loaded when | Resident until |
|---|---|---|
| Manifest (centroids + directory) | the first recall that plans the disk IVF on a resident generation (`Loading` costs one manifest read) | its resident view is released |
| Tails | rebuilt at manifest load from placements past the watermark | flushed into a chunk |
| Chunks (decrypted) | on a probe | evicted by GDSF when no probe holds the chunk |
| Full vector rows | per rerank | not cached |
| Records rows | per candidate re-read | the slot's redb page cache |

**One `VectorBudget` per shard**
(`crates/brain-planner/src/executor/vector_cache.rs`) is sized from the
machine's graph-cache share (`MachineBounds::space_graph_cache_bytes_per_store`).
It charges RAM ANN nodes, pinned disk IVF manifest views and cached chunks.
Pinned reservations release their charge on drop. Finished, idle graphs and
unheld chunks share a GreedyDual-Size-Frequency order. A hit increases the
entry's frequency, measured reload cost is divided by its charged bytes, and
each eviction advances the inflation term to the victim's priority. A refused
view reads `OverBudget` and can retry when pinned bytes leave room. Combined
charges never exceed the shard's share.

## 9. Other vector sets

The statement-vector, answered-question and entity sets of an exact space are
warm sets sized from the slot budget, loaded from their sealed frames and never
persisted. A set over its capacity reports `OverCapacity`, and a recall runs
without that lane.

---

*Continue to [`07_hnsw_pq.md`](07_hnsw_pq.md) for the disk index's codes,
probe and planner path, then [`08_failure_modes.md`](08_failure_modes.md) for
failure modes.*
