# 08.03 The Full Write Path

This file specifies the exact sequence of steps for the most common state-mutating operation: ENCODE. Other operations (FORGET, LINK, etc.) follow analogous patterns.

The write path is where the storage layer's pieces — arena, WAL, metadata store, HNSW index — coordinate to deliver atomic, durable, isolated writes.

## 1. The ENCODE flow at high level

```
Client --[ENCODE]--> Connection layer
                          |
                          v
                   Embedding layer (text → vector)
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
                   4. Insert into HNSW
                   5. Commit metadata in redb
                   6. Resolve the durable watermark
                   7. Publish events; enqueue derivation
                          |
                          v
                   Response back to client
```

Steps 1–7 happen in a strict order *for one request*. Step 3 is the durability barrier: after it, the operation is durable; before it, the operation is treated as never having happened.

The arena appears nowhere in this list. It is written by replay, not by a client write (§5).

Requests do not take these steps one at a time. A shard dispatches a bounded number of them concurrently onto its executor, so one request's step 3 overlaps another's step 2. Step 5 is the exception: the block that opens the redb transaction, applies every phase and commits holds no await point, so on a single-threaded executor only one request can be inside it. See [14.02 Writer Model](../14_concurrency/02_writer_model.md).

## 2. Slot allocation

There are two slot structures, used by different phases.

**On the live path**, a slot index is reserved from a monotonic in-process counter — a single `fetch_add`, no free-list consultation and no arena access. The counter is seeded at boot by `fetch_max` from the persisted high-water mark in `SLOT_VERSIONS_TABLE`, so a restart on a non-empty shard never re-issues a live slot index. (Without that seed the counter would restart at 1 and collide `memory_id`s, silently overwriting rows and tripping the extractor's `has_extracted` gate so new writes never extract.) `fetch_max` keeps it monotonic: it only ever moves forward, never below 1.

The slot's version comes from a read of `SLOT_VERSIONS_TABLE`: a fresh index has no row and mints version 1, while an index whose prior occupant was reclaimed carries the post-reclaim bumped version, so stale references to that occupant mismatch on every read path.

```
MemoryId = pack(shard_id_runtime, slot_id, slot_version)
```

**The arena's `SlotAllocator`** — the free list plus next-fresh counter, whose `alloc` stamps `PENDING_WRITE` and bumps the slot version, and whose `free` clears flags and pushes the index back — is rebuilt from the post-replay arena at the end of recovery and then **consulted by nothing**. Replay does not allocate from it either: a WAL record names the slot index it belongs to, so replay writes that index directly. The only path that calls `alloc` is a shard request whose sole callers are tests.

This is consistent with §5: the live path writes nothing into the arena at all, so it needs no slot from it.

Arena growth is likewise a recovery-time and capacity concern rather than a step in a client write; see [`01_arena.md`](01_arena.md).

## 3. WAL record construction

Brain constructs an ENCODE record:

```rust
WalRecord {
    lsn: next_lsn,
    kind: WalRecordKind::Encode,
    flags: 0,                            // FLAG_SUBSCRIBE_EVENT is the only bit
    timestamp_ns: now(),
    space_id_lo64: space_id.low64(),     // low 64 bits only; full id in the payload
    payload: EncodePayload {
        memory_id: reserved_id,
        request_id: request.request_id,
        space_id: request.space_id,
        namespace_id: caller_namespace,
        session_id: resolved_session_id,
        kind: request.kind,
        salience_initial: computed_initial_salience,
        embedding_model_fp: current_fingerprint,
        text: request.text,
        vector: embedded_vector,
        edges: inline_edges,
        request_hash,                    // repopulates the idempotency cache on replay
        response_payload,                // replayed verbatim on an idempotency hit
        deduplicate,
        occurred_at_unix_nanos,
    },
}
```

The footer's `payload_crc32c` is computed by the framing layer at encode time, over the header and payload together. [`02_wal.md`](02_wal.md) §5 under Record Formats explains why the last four payload fields exist.

The full record is serialized into the active segment's append buffer.

## 4. Group commit and durability

The append:

1. The record is enqueued on the committer's channel; the appender holds an `AppendHandle`.
2. The committer, on taking the first record of a batch, waits up to 100 µs for more — or stops early when the buffer reaches 60 KiB.
3. It issues one `write_at` for the whole batch, then one `fdatasync` — both via io_uring. There is no `O_DIRECT` and no `pwritev2(RWF_DSYNC)`; [`02_wal.md`](02_wal.md) §2 under Durability says why.
4. On the `fdatasync` completion, every record in the batch is durable.
5. Every pending handle is signalled with its LSN; the appender's `wait()` returns.

Up to step 4, the operation is **not durable**. The buffer is a plain `Vec<u8>` with no alignment and no fixed capacity.

If Brain crashes between the append and step 4, the operation is lost. A client retry with the same `request_id` succeeds as a new operation; idempotency only engages if the original got past step 4 *and* its redb commit landed, since the idempotency row is stamped inside that transaction (§6).

## 5. The arena on the live path

**The live ENCODE path never touches the arena.** Not to write the vector, and not to allocate: the slot *index* comes from an in-process counter (§2) and no arena slot is stamped, no `PENDING_WRITE` is set, no CRC is refreshed. The arena's involvement in a successful write is nil.

The at-rest homes of a memory encoded in the current run are **redb** — whose `memory_vectors` table holds the durable full-precision embedding for the complete live set, and is the only durable home a live vector has — and, for its text, the lexical index. The arena is filled by WAL replay: `write_encoded_slot` copies the vector out of the `EncodePayload`, sets `OCCUPIED`, stamps the slot version, the model fingerprint and the record's timestamps, and refreshes the slot CRC.

So the arena is the **boot-time image** of every durable memory, not a live mirror. Two consequences follow, and both are load-bearing:

- A rebuild of the ANN index at runtime must read redb, not the arena. A runtime rebuild from the arena would silently drop every memory encoded in the current run. Only the boot-recovery rebuild may use the arena, because at that moment the arena has just been replayed and *is* the durable image. In production the arena is read **exactly once per restart**, for that rebuild.
- A hard FORGET of a same-run memory is a no-op against the arena: there is no slot to zero, and the data's at-rest homes are purged elsewhere. `hard_forget_slot` therefore checks occupancy and slot version, and leaves a slot alone if it is free or has been reclaimed by a newer memory.

A hard FORGET of a **prior-run** memory is the one live write the arena ever takes: it zeroes the slot's 384 floats so the plaintext-derived embedding stops being recoverable from the file without waiting for a restart that may never come ([`01_arena.md`](01_arena.md) §8a).

The arena is not fsync'd on the write path either — including by that zeroing. Its pages go to the page cache and the kernel writes them back lazily; `msync(MS_SYNC)` happens only inside the checkpoint sequence. Durability belongs to the WAL.

This is the "log is truth" invariant in action: the WAL record carries the vector, so the arena is always reconstructible and never has to be correct ahead of recovery.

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

If the commit fails (disk full, device error), **the write fails and the client is told so.** It does not proceed to step 7 in a degraded state. The reserved LSN range is abandoned, which lets a later real commit close the contiguous prefix across it, so recovery skips those records rather than applying an operation the client was told had failed (§10).

The exception is a crash: if the failed commit was the last thing to happen, no later commit closed the prefix, so recovery *does* replay the record — and the apply re-derives the same refusal. See [`04_recovery.md`](04_recovery.md) §5a.

## 7. HNSW insertion

HNSW insertion runs **before** the redb transaction opens — not after it commits. The order is deliberate: the transaction's lifetime stays minimal, and an HNSW failure abandons the write before any metadata commits rather than leaving a committed row with no index point.

The insert is synchronous and lands before the ack, so a fresh memory is in the HNSW by the time the client sees success.

HNSW insertion is in-memory and has no persistence of its own.

The HNSW index is rebuilt at startup from a snapshot plus replay of post-snapshot changes, falling back to a full rebuild. See [09. Indexing](../09_indexing/00_purpose.md) §Recovery and [`04_recovery.md`](04_recovery.md) §8.

## 8. Resolving the durable watermark

Immediately after `commit()` returns, the write resolves the LSN range the WAL drain reserved for it. The shard publishes the highest *contiguous* prefix of committed LSNs; see [14.02 §13a](../14_concurrency/02_writer_model.md).

This matters here because concurrent requests do not commit in LSN order. A write that appended earlier may commit later, and until it does, the frontier stays below its first LSN no matter how many later writes have committed.

## 9. Publication and the acknowledgment

After the commit, the write publishes one event per phase that has a wire surface and enqueues its post-commit derivation stages (auto-edge, temporal-edge, extractors). Then the response goes back to the client, carrying the memory id, the durable LSN, and the list of pending background stages.

A new memory's redb row and HNSW point are both in place before the ack. Publication of the ANN pending buffer into the main graph is a structure-and-cost concern, not a visibility gate — a search merges the pending buffer with the published main graph, so a freshly-inserted vector is found before any publication happens. See [14.02 §17](../14_concurrency/02_writer_model.md) under Atomic Publication.

**The measured first-call visibility guarantee is 47 of 57**, not "immediately visible". A fresh memory is in the semantic lane at ack time, but its lexical entry lands on a Tantivy group commit of roughly a second, and the arrival of that entry shifts RRF fusion — so whether the memory ranks into a recall's result window on the *first* call depends on which lanes have it. State the visibility guarantee as that figure; "visible as soon as the row commits" is true of the row and not of the ranking.

The ack is sent after the redb commit, not after the WAL fsync. The client's success response therefore means all of: the record is fsync'd, the memory row is committed, and the HNSW point is live. Only the derivation stages are left, and the response names them so a client that wants to wait can.

## 10. Failure handling per step

| Step | Failure modes | Response |
|---|---|---|
| 1. Slot reservation | None. A `fetch_add` on an in-process counter cannot fail, and no arena growth is involved | — |
| 2. WAL append | Channel full, transient failure | Await channel capacity; if persistent, return a WAL-sink error |
| 3. WAL durability | Disk error | Latch the shard's `WalFault` (terminal for the process); the write fails non-retryably with `ShardStorageFaulted` |
| 4. HNSW insertion | OOM | Abandon the write before the transaction opens; the reserved LSN range is abandoned by its `Drop` guard |
| 5. Metadata commit | redb commit fails | Fail the write; the reserved LSN range is abandoned, so the frontier closes across it on a later commit |
| 6. Watermark resolve | Cannot fail | (Atomic publish under a short mutex) |
| 7. Publish / enqueue | Channel full | Best-effort: the stage is dropped and counted; the write still succeeded |

Note that only step 7 happens after the client's ack. A failure at step 4 or 5 is reported to the client as a failure even though the write's WAL records are already durable, and that is consistent: abandoning the reserved range lets a later real commit close the contiguous prefix across it, so recovery skips those records rather than applying an operation the client was told had failed. If the failure was the last thing to happen before a crash, no later commit closed the prefix, so recovery does replay the record — and the apply re-derives the same refusal. See [`04_recovery.md`](04_recovery.md) §5a: the log records attempts, not only outcomes.

## 11. The FORGET write path

Analogous to ENCODE:

1. Validate the MemoryId belongs to the agent.
2. Construct a FORGET WAL record.
3. Make its batch durable.
4. Mark the memory tombstoned in HNSW.
5. Commit metadata (mark memory as tombstoned, set forgot_at).
6. Publish.
7. For hard mode on a memory that has an arena slot: zero the slot's vector and set `HARD_FORGOTTEN`.

For soft mode, steps 4–5 are sufficient; the data is preserved until reclamation.

Hard mode promises the plaintext-derived embedding is no longer recoverable from the file. Step 7 runs at the shard boundary rather than inside the apply, because the apply layer holds only the redb transaction while the arena lives on the shard. It is guarded on occupancy and slot version: a memory encoded in the current run has no arena slot to zero (its at-rest homes are redb and the lexical index, purged in step 5), and if a newer memory has reclaimed the slot index, the version mismatch leaves that memory's vector alone.

A hard FORGET inside a transaction is buffered until `COMMIT_TXN`, and a rollback must not leave a zeroed slot, so transactional hard forgets are covered by recovery's replay — which re-zeroes hard-forgotten slots — rather than at the shard boundary.

## 12. The LINK write path

For adding edges to existing memories:

1. Validate source and target endpoints belong to the agent.
2. Construct a LINK WAL record. Its endpoints are `NodeRef` and its label an `EdgeKindRef`, so the same kind carries memory-to-memory, mention and typed-relation edges ([`02_wal.md`](02_wal.md) §7 under Record Formats).
3. Make its batch durable.
4. Commit the metadata's edge table.
5. (No arena change.)
6. Publish.

LINK is lighter than ENCODE; no arena work, no HNSW work.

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
| Group-commit wait + durability | up to 100 µs of window plus the device's sync |
| HNSW insert | 0.5-2 ms |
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

Within a shard they overlap. The shard admits up to 15 concurrent dispatches at the default WAL batch budget, so while one ENCODE waits on its group-commit fsync, others are embedding, appending, or inserting into HNSW. What does *not* overlap is the redb transaction: its body holds no await, so on the shard's single-threaded executor the commits run one after another with nothing interleaved. Concurrency between requests, serialization of the transaction.

The ordering consequence is worth stating plainly: two concurrent ENCODEs on one shard may be assigned LSNs in one order and commit in the other. Nothing downstream may assume LSN order implies commit order — which is why the shard's durable watermark tracks a contiguous committed prefix instead of a maximum ([14.02 §13a](../14_concurrency/02_writer_model.md)).

For high-throughput single-shard workloads, throughput is bounded by, in rough order of expected tightness:

- The **embedding forward pass**, which on CPU is the largest single cost and is what the batch window exists to amortise ([`../07_embedding/02_inference_pipeline.md`](../07_embedding/02_inference_pipeline.md) §19).
- The **redb commit**, which is the one step every request must have to itself.
- **HNSW insertion**, in-memory but not free.
- **WAL durability**, amortised across up to 60 KiB per sync.

No per-stage throughput figure has been measured on any deployment, so the ordering above is reasoning from the structure rather than from numbers. Measure before sizing.

---

*Continue to [`04_recovery.md`](04_recovery.md) for crash recovery.*
