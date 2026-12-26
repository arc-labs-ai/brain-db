# 08.03 The Full Write Path

This file specifies the durable source write for ENCODE, the memory-vector
write that follows it, the exact-space owner's subsequent assertion
publication and the lifecycle of its projections.

The write path is where the storage layer's pieces — WAL, metadata store, vector frames and the derived vector indexes — coordinate to deliver atomic, durable, isolated writes.

## 1. The ENCODE flow at high level

```
Client --[ENCODE]--> Connection layer
                          |
                          v
                   Routing layer (space_id → shard)
                          |
                          v
                   Per-shard writer handle
                          |
                          v
                   1. Reserve slot index
                   2. Write WAL record
                   3. write_at + fdatasync (durability barrier)
                   4. Commit metadata in redb (with the embed queue entry)
                   5. Resolve the durable watermark
                   6. Publish events; enqueue derivation
                          |
                          v
                   Response back to client
                          :
                          v
                   Embedding stage (text → vector), then the memory-vector write (§7)
```

Steps 1–6 happen in a strict order *for one request*. Step 3 is the durability barrier: after it, the operation is durable; before it, the operation is treated as never having happened.

**ENCODE acknowledges before its embedding.** The ack promises the `Embedding` stage. The memory waits in the space's embed queue, and its vector is written by the memory-vector write (§7) as its own WAL record and redb transaction. Meaning reads, similarity links and temporal links see the memory once that record applies.

The arena appears nowhere in this list. It is written by replay, not by a client write (§5).

Requests do not take these steps one at a time. A shard dispatches a bounded number of them concurrently onto its executor, so one request's step 3 overlaps another's step 2. Step 4 is the exception: the block that opens the redb transaction, applies every phase and commits holds no await point, so on a single-threaded executor only one request can be inside it. See [14.02 Writer Model](../14_concurrency/02_writer_model.md).

## 2. Slot allocation

There are two slot structures, used by different phases.

**On the live path**, `RealWriterHandle` reserves a run of 1024 slot indices
from the shard-level `ARENA_SLOT_CURSOR_TABLE`. The transaction advances the
cursor to the end of the run and creates its persistent witness before any
index is handed out. Restart skips unused run tails. A cursor missing under
a surviving witness is refused; surviving memory rows are not used to lower
or reseed the cursor. Reclamation never deletes this allocation authority.

The version is read from the namespace-local `SLOT_VERSIONS_TABLE`; a fresh
slot mints version 1, and an occupied slot is refused. Reclamation commits a
monotonic retirement version with deletion in that same namespace store.

```
MemoryId = pack(namespace_id, slot_id, slot_version)
```

**The arena's `SlotAllocator`** — the free list plus next-fresh counter, whose `alloc` stamps `PENDING_WRITE` and bumps the slot version, and whose `free` clears flags and pushes the index back — is rebuilt from the post-replay arena at the end of recovery and then **consulted by nothing**. Replay does not allocate from it either: a WAL record names the slot index it belongs to, so replay writes that index directly. The only path that calls `alloc` is a shard request whose sole callers are tests.

This is consistent with §5: the live path writes nothing into the arena at all, so it needs no slot from it.

Arena growth is likewise a recovery-time and capacity concern rather than a step in a client write; see [`01_arena.md`](01_arena.md).

## 3. WAL record construction

The writer validates the request and seals the utterance and optional source
context under the memory's exact-space and subject scope. `SpaceEncodePayload`
carries those bytes with the recorded-at audit clock, inline edges, request
digest and reply. It carries no vector. The transaction writer uses the same body for its
ENCODE member. The body uses the exact-space identity for replay. The WAL
header carries the low 64 bits of the space ID for scanning.

The framing layer computes `payload_crc32c` over the header and entire
payload before appending the record. See [WAL payloads](02_wal.md) for the
source and derivation shapes.

## 4. Group commit and durability

The append:

1. The record is enqueued on the committer's channel; the appender holds an `AppendHandle`.
2. The committer, on taking the first record of a batch, takes every record already queued behind it; records that arrive during the sync form the next batch.
3. It issues one `write_at` for the whole batch, then one `fdatasync` — both via io_uring. There is no `O_DIRECT` and no `pwritev2(RWF_DSYNC)`; [`02_wal.md`](02_wal.md) §2 under Durability says why.
4. On the `fdatasync` completion, every record in the batch is durable.
5. Every pending handle is signalled with its LSN; the appender's `wait()` returns.

Up to step 4, the operation is **not durable**. The buffer is a plain `Vec<u8>` with no alignment and no fixed capacity.

If Brain crashes between the append and step 4, the operation is lost. A client retry with the same `request_id` succeeds as a new operation; idempotency only engages if the original got past step 4 *and* its redb commit landed, since the idempotency row is stamped inside that transaction (§6).

## 5. The arena on the live path

**Live ENCODE does not materialize arena metadata.** It reserves a slot ID
from the persisted cursor, writes sealed text and vector payloads to redb,
and updates the derived indexes through the writer. It does not stamp an
arena slot, set PENDING_WRITE or refresh a slot CRC.

Replay materializes slot metadata only: `write_encoded_slot` sets OCCUPIED,
version, fingerprint and timestamps, then refreshes the CRC over the first
40 bytes. The 64-byte slot has no plaintext or ciphertext embedding region.
Every vector index resolves vectors from the space's vector frames (§7).

A live hard FORGET marks a matching occupied arena slot TOMBSTONED and
HARD_FORGOTTEN, refreshing its CRC. It skips absent/free/stale slots; sealed
payload deletion is performed in redb. See [`01_arena.md`](01_arena.md) §8a.

## 6. Metadata update

Brain then updates the metadata store:

```rust
let txn = metadata_db.begin_write()?;
{
    let mut memories = txn.open_table(MEMORIES_TABLE)?;
    memories.insert(
        memory_id,
        MemoryMetadata {
            space_id: ...,
            session_id: ...,
            kind: ...,
            text_size: ...,
            salience: ...,
            embedding_model_fp: ...,
            created_at: ...,
            // ...
        },
    )?;

    let mut idem = txn.open_table(IDEMPOTENCY_TABLE)?;
    idem.insert(request_id, (memory_id, response_payload))?;

    if !edges.is_empty() {
        let mut edge_table = txn.open_table(EDGES_TABLE)?;
        for edge in edges {
            edge_table.insert(edge.key(), edge.value())?;
        }
    }
}
txn.commit()?;
```

redb handles its own atomicity: the entire transaction either commits or aborts, and every phase plus the idempotency stamp share one write transaction — so a crash between "phases applied" and "idempotency stamped" is impossible.

The source row, its sealed context and the pending derivation work are
published with the memory. Checked citations address the utterance bytes.
Speaker, listener, document, attachment captions and locale stay in source
context. Opening that context requires the memory's exact-space and subject
checks.

If the commit fails (disk full, device error), **the write fails and the client is told so.** It does not proceed to step 6 in a degraded state. The reserved LSN range is abandoned, which lets a later real commit close the contiguous prefix across it, so recovery skips those records rather than applying an operation the client was told had failed (§10).

The exception is a crash: if the failed commit was the last thing to happen, no later commit closed the prefix, so recovery *does* replay the record — and the apply re-derives the same refusal. See [`04_recovery.md`](04_recovery.md) §5a.

## 7. The memory-vector write

A batch of embedded memories from the embed queue is committed as one
memory-vector record on the space's background lane:

1. **Check.** The record is applied in a transaction that is rolled back, to
   learn each entry's settlement (stored, or withdrawn because the memory is
   gone or superseded) before anything is appended.
2. **WAL.** The sealed record is appended and made durable through the same
   group commit as every other record (§4).
3. **Frames.** At its synced LSN the record applies. Each stored vector is
   appended to the space's vector frames under its key domain, and the frame
   segment is fsynced **before** any pointer to it commits.
4. **Pointers.** In one redb transaction: the vector pointer and placement of
   each stored row, the pending IVF placement order, the queue settlement and
   the space's next LSN.
5. **Derived indexes.** After commit, a RAM ANN that is building or ready
   admits the stored vectors. Applied vector writes schedule a background
   refresh of the disk index's resident tails. A disk probe can score the
   pending suffix exactly within its backlog bound. Durable base publication
   takes the generation writer and commits `MEMORY_IVF_LIST` with its applied
   sequence after the manifest is durable. The generation reconciles that
   sequence before offering the base to recalls. These indexes derive from
   the frames and the records ([09.06](../09_indexing/06_persistence.md)).

An unresolved append or a failed apply faults the space; replay reconciles the
record.

### 7a. Vector frame format

A space's vectors live only in its append-only vector segments under
`ns/<uuid>/spaces/<space>/vectors/`; no redb table holds a vector. A segment
starts with a 64-byte CRC32C header, followed by frames.

| Part | Content |
|---|---|
| Frame header | row count, body length, and a random 32-byte salt |
| Row record (repeated, at most `FRAME_MAX_ROWS`) | `[row id u128 | f32 × VECTOR_DIM]`, **sealed on its own**: 16 + 4,096 + 16-byte tag = 4,128 B at `VECTOR_DIM` 1024 |

**Every row in one frame is under one key:** one subject's data key, or the
space payload key for rows with no subject. Each row is sealed with:

- a per-frame subkey derived from that key and the frame binding ‖ salt;
- the row index as nonce, unique under the subkey;
- additional data of the frame binding (segment, frame index, payload class) ‖
  row index ‖ row id.

A row moved within its frame, or into another frame, fails to open.

**Reads.**

- *Exact scan:* one sequential read of a frame, then one open per row.
- *Point read:* `read_row(pointer)` reads the 4,128 bytes at
  `frame_offset + header + row × 4,128` and opens that row alone. Its offset is
  validated against the segment's indexed framing. This is the read the disk
  index's rerank uses.

The pointer is `(segment, frame offset, row, sealing tag)`.

**Erasure.** Destroying a subject's key makes every row of that subject's
frames, and every disk-index code sealed under it, unreadable at once. Frame
bytes remain until compaction.

## 8. Resolving the durable watermark

Immediately after `commit()` returns, the write resolves the LSN range the WAL drain reserved for it. The shard publishes the highest *contiguous* prefix of committed LSNs; see [14.02 §13a](../14_concurrency/02_writer_model.md).

This matters here because concurrent requests do not commit in LSN order. A write that appended earlier may commit later, and until it does, the frontier stays below its first LSN no matter how many later writes have committed.

## 9. Publication and the acknowledgment

After the commit, the write publishes one event per phase that has a wire surface and enqueues its post-commit derivation stages (auto-edge, temporal-edge, extractors). Then the response goes back to the client, carrying the memory id, the durable LSN, and the list of pending background stages.

The ack follows the WAL durability barrier and the redb commit. The record is
durable, and the memory row and its source context are committed. The response
lists the background stages still pending, `Embedding` among them.

**Visibility per lane.** A memory enters the semantic lane when its
memory-vector record commits (§7): every vector path reads the committed
pointers, and an index that has not admitted the row yet can only miss it,
never return a stale one. Its lexical entry lands with the lexical index's own
commit. Whether a fresh memory ranks into a recall's window therefore depends
on which lanes hold it; a caller that needs every lane waits for the space's
settled watermark to pass the write's LSN.

### Assertion-set publication and replay

The exact-space owner reserves a checked monotone derivation generation for
the live memory revision. Detect and compose run off the owner thread against
one captured active schema. Before appending a prepared set, the owner checks
the exact scope, source revision, live reservation and active schema
generation. A repeat of the active committed generation returns the stored
receipt and publication LSN, even if the retry proposes different output.
An older generation, expired reservation or superseded source is refused
before append. Work prepared under a replaced schema must be retried against
the current schema if the source is still live.

The owner stages the validated assertion and receipt rows with the resolved
mutations and settlement. It seals the bounded result into the derivation WAL
and waits for the configured durability barrier. In one owner transaction it
replaces the active set, withdraws the prior generation's contributions and
installs statements, events, occurrence links, qualified relations, forward
and reverse postings, and document rows for the new set. That transaction
also settles the work or rebuild ticket. A completed empty set withdraws the
old projections and installs its own generation and receipt. Readers of an
owner snapshot see one complete set. Lexical and vector publishers consume
the committed document and queue rows through their existing index paths.

A validation refusal, malformed or oversized body, failed sync or aborted
owner transaction exposes no partial set or settlement. An interrupted or
failed attempt leaves the prior complete set available. Recovery of a durable
publication uses its recorded assertions, receipt and resolved effects under
the generation guard. It commits them once if they are still applicable.
It never calls a model or repeats entity binding. Change-feed notifications
report the committed result after apply.

## 10. Failure handling per step

| Step | Failure modes | Response |
|---|---|---|
| 1. Slot reservation | Cursor transaction, missing witnessed cursor, occupied slot, storage error or slot-space exhaustion | Refuse without handing out the ID |
| 2. WAL append | Channel full, transient failure | Await channel capacity; if persistent, return a WAL-sink error |
| 3. WAL durability | Disk error | Latch the shard's `WalFault` (terminal for the process); the write fails non-retryably with `ShardStorageFaulted` |
| 4. Metadata commit | redb commit fails | Fail the write; the reserved LSN range is abandoned, so the frontier closes across it on a later commit |
| 5. Watermark resolve | Cannot fail | (Atomic publish under a short mutex) |
| 6. Publish / enqueue | Background lane at capacity | The memory write has succeeded. Durable pending derivation work remains available to the owner, and settlement distinguishes deferral from a completed empty result. |

An ENCODE failure at step 4 can follow a durable WAL append. Abandoning
its reserved range lets a later committed write close the contiguous prefix
across it. If a crash occurs before that prefix advances, the recovery path
can encounter the record again. The owner checks the recorded attempt before
applying it. See [`04_recovery.md`](04_recovery.md) §5a. Assertion-set replay
uses the explicit publication and generation rules above.

## 11. The FORGET write path

Analogous to ENCODE:

1. Validate the MemoryId belongs to the agent.
2. Construct a FORGET WAL record.
3. Make its batch durable.
4. Commit metadata (mark memory as tombstoned, set forgot_at).
5. Retire the memory in the derived vector indexes. The RAM ANN tombstones
   it and the records update removes its vector placement from active IVF
   membership. The recall snapshot enforces liveness on any indexed candidate.
6. Publish.
7. For hard mode on a memory that has an arena slot: mark an occupied matching-version slot `TOMBSTONED | HARD_FORGOTTEN` and refresh its metadata CRC.

For soft mode, steps 4–5 are sufficient; the data is preserved until reclamation. Step 5 bounds cost only: a forgotten memory never surfaces from any vector path, because every candidate is re-read from the query's records snapshot.

FORGET withdraws the active assertion set, receipts and projection links with
the memory in the owner transaction. Supersession and source revision changes
fence in-flight work and withdraw obsolete source contributions through the
same links. Bounded source-owned reverse keys identify affected postings and
support for shared occurrences. An authorized restore within the undo grace
uses the retained set and its scope checks in the same owner mutation.
Hard erasure removes retained assertion payloads along with the sealed source.

Hard mode promises the plaintext-derived embedding is no longer recoverable.
Subject erasure destroys the subject's key and checkpoints affected IVF
lists under an advanced erasure epoch. An IVF chunk whose domain is erased
returns a typed `Erased` outcome. The generation evicts resident codes for the
erased domain, re-centres and re-encodes the surviving members of affected
lists, and publishes the replacement under the generation writer. Subject
erasure completes after the older disk publications drain and retire durably
([09.06 §4](../09_indexing/06_persistence.md#4-key-domains-and-erasure)).

Step 7 runs at the shard boundary rather than inside the apply, because the apply layer holds only the redb transaction while the arena lives on the shard. It is guarded on occupancy and slot version: a memory encoded in the current run has no arena slot to zero (its at-rest homes are redb and the lexical index, purged in step 5), and if a newer memory has reclaimed the slot index, the version mismatch leaves that memory's vector alone.

A hard FORGET inside a transaction is buffered until `COMMIT_TXN`; rollback
must not publish its marker. Recovery applies the hard-forgotten metadata
flags after replaying a committed record. Payload removal is in the sealed
row store; no arena vector exists to zero.

## 12. The LINK write path

For adding edges to existing memories:

1. Validate source and target endpoints belong to the agent.
2. Construct a LINK WAL record. Its endpoints are `NodeRef` and its label an `EdgeKindRef`, so the same kind carries memory-to-memory, mention and typed-relation edges ([`02_wal.md`](02_wal.md) §7 under Record Formats).
3. Make its batch durable.
4. Commit the metadata's edge table.
5. (No arena change.)
6. Publish.

LINK is lighter than ENCODE; no arena work, no vector work.

## 13. Transactional grouping

For multi-record transactions (e.g., a batch of edges in a single ENCODE):

1. Allocate a TxnId.
2. Write a TXN_BEGIN WAL record.
3. Write each operation's WAL record, carrying the `txn_id` in its payload. **No flag is set** — the only defined flag bit means "subscribe event", and membership is decided by the bracketing ([`02_wal.md`](02_wal.md) §4 under Record Formats).
4. Write a TXN_COMMIT WAL record.
5. One `write_at` + `fdatasync` can cover every record in the transaction, if they fit one batch.

Recovery treats the records atomically: all-or-nothing. If TXN_COMMIT is missing (due to a crash mid-transaction), all the records since TXN_BEGIN are discarded.

Application-side: this is exposed via TXN_BEGIN / TXN_COMMIT opcodes ([04. Wire Protocol](../04_wire_protocol/00_purpose.md) §07).

## 14. End-to-end latency

Per-step **design targets** for an ENCODE on commodity NVMe. None of these is a measurement:

| Step | Target |
|---|---|
| Embedding (cache miss; CPU inference) | CPU- and model-dependent; see the reference measurement below |
| Slot reservation | one `fetch_add` |
| WAL append | buffer copy only |
| Group-commit wait + durability | at most the running sync plus the device's sync |
| Metadata commit (redb) | 0.1-0.5 ms |
| Watermark resolve | atomic publish under a short mutex |
| Publish + stage enqueue | channel sends |
| **Total** | **measure on the deployment** |

The cue cache does not appear in this table on purpose: `ENCODE` goes through the shard's batch window, which is an uncached pass-through, so a passage embed never gets a cache hit ([`../07_embedding/03_caching.md`](../07_embedding/03_caching.md) §11). What the window gives instead is that an ENCODE arriving while a forward pass is running rides that pass's successor rather than opening its own.

These are per-request step costs, not a serial budget. Concurrent requests overlap everything except the metadata commit, so a shard's *throughput* is not the reciprocal of the column's sum; the commit row is the only one that every request must have to itself.

The embedding row and the total are not latency contracts. As a reference
measurement, `bge-small-en-v1.5` (BERT, 33M parameters, f32, 127 MB, 384
dimensions) took 16.8 ms for a 9-word text at an intra-op width of one, and
about 51 ms for the same text at a width of 10, on aarch64 Linux in the
devcontainer with 10 CPUs exposed. A roughly 500-token text took about 652 ms.

The forward pass does not run on the shard's reactor. The embed helper leaves
the reactor through `glommio::executor().spawn_blocking`, and that executor's
blocking pool is a single thread whose CPU set holds the shard's own pinned
CPU. The reactor becomes schedulable again while the model runs, but the two
share one core: going off-reactor buys a thread, not a core.

Widening the intra-op split therefore costs throughput rather than buying it —
the extra pieces run on cores other shards own. Measured in isolation on a
10-CPU box, 4 shards sustained 266, 258, 235 and 203 embeds per second at
intra-op widths of 1, 2, 4 and 8; 9 shards sustained 586, 573 and 551 at widths
of 1, 2 and 4. The width is derived from the machine; it is not an operator
knob.

Shard-side latency is unaffected by a concurrent embed. The same harness
measured a probe p95 inflation of 1.00-1.02 across every arm, which is what the
offload exists to deliver.

Measure on the deployment hardware when sizing the write path.

## 15. Concurrent ENCODEs

Multiple ENCODE operations from different agents (different shards) run independently.

Within a shard they overlap. The shard admits up to `dispatch_permits_per_shard` concurrent dispatches, never fewer than its request lane `requests_per_shard` (the cores' accept rate across two WAL flushes), so while one ENCODE waits on its group-commit fsync, others are appending or committing. What does *not* overlap is the redb transaction: its body holds no await, so on the shard's single-threaded executor the commits run one after another with nothing interleaved. Concurrency between requests, serialization of the transaction.

The ordering consequence is worth stating plainly: two concurrent ENCODEs on one shard may be assigned LSNs in one order and commit in the other. Nothing downstream may assume LSN order implies commit order — which is why the shard's durable watermark tracks a contiguous committed prefix instead of a maximum ([14.02 §13a](../14_concurrency/02_writer_model.md)).

For high-throughput single-shard workloads, throughput is bounded by, in rough order of expected tightness:

- The **embedding forward pass**, which on CPU is the largest single cost and is what the batch window exists to amortise ([`../07_embedding/02_inference_pipeline.md`](../07_embedding/02_inference_pipeline.md) §19).
- The **redb commit**, which is the one step every request must have to itself.
- The **memory-vector write**: frame fsync and pointer commit per batch, on the background lane.
- **WAL durability**, amortised across everything enqueued during the previous sync.

No per-stage throughput figure has been measured on any deployment, so the ordering above is reasoning from the structure rather than from numbers. Measure before sizing.

---

*Continue to [`04_recovery.md`](04_recovery.md) for crash recovery.*
