# 10.04 Transactions and Concurrency

> **TL;DR.** redb provides ACID transactions and MVCC concurrency. This section covers transaction semantics (read vs write, isolation, lifetime, retry) and the concurrency model (single writer per shard, snapshot reads, no read-write conflicts in the steady state).

## Transactions

The metadata store provides ACID transactions through redb. This subsection specifies how Brain uses them.


## 1. Two transaction kinds

redb provides:

- **Read transaction** (`db.begin_read()`) — sees a consistent snapshot. Many can be concurrent. No locking.
- **Write transaction** (`db.begin_write()`) — at most one active at a time. Serialized; second `begin_write()` blocks until the first commits or aborts.

Brain uses both.

## 2. Read transactions

Used for:

- Lookups during request handling.
- Iterations over tables (e.g., listing session memories).
- Snapshot views for SUBSCRIBE.

A read transaction sees the database as-of when it began. Modifications by concurrent write transactions are invisible until the read transaction is dropped and a new one is begun.

This is **MVCC** — multi-version concurrency control. Reads don't block writes; writes don't block reads.

## 3. Write transactions

Used for:

- The actual mutation in ENCODE, FORGET, LINK, etc.
- Salience updates (batched).
- Consolidation worker writes.
- Bookkeeping updates (checkpoints, model fingerprints, etc.).

The single-writer-per-shard discipline ([14. Concurrency](../14_concurrency/00_purpose.md)) means there's only one writer per shard, naturally serializing redb's write transactions. No contention; no waiting.

## 4. Transaction granularity

Brain's writes are typically:

- One transaction per state-mutating operation (ENCODE = 1 txn).
- One transaction per batch of related updates (decay worker batches many salience updates per txn).

Smaller transactions: more commits, more fsyncs, slower.
Larger transactions: fewer commits, less observability granularity, larger memory footprint during the transaction.

Brain tunes for "one transaction per request, with batching where natural".

## 5. The encode transaction

A typical ENCODE transaction:

```rust
let mut wtxn = db.begin_write()?;
{
    let mut memories = wtxn.open_table(MEMORIES)?;
    let mut texts = wtxn.open_table(TEXTS)?;
    let mut idem = wtxn.open_table(IDEMPOTENCY)?;
    let mut edges = wtxn.open_table(EDGES_TABLE)?;
    let mut edges_reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;

    memories.insert(&memory_id, &metadata)?;
    texts.insert(&memory_id, &text)?;
    idem.insert(&request_id, &idem_entry)?;

    for edge in &edges {
        edges.insert(&edge.out_key(), &edge.data())?;
        edges_reverse.insert(&edge.in_key(), &edge.data())?;
    }
}
wtxn.commit()?;
```

All writes in one atomic unit. If commit fails, none happen.

## 6. Commit cost

A redb commit:

- Serializes B-tree changes.
- Writes pages to disk.
- Calls fsync (defaulted to sync-on-commit).

Target: 0.1-1 ms on NVMe, with the fsync the main contributor. The ~10K commits/sec per-shard figure is likewise a target, not a measured throughput.

## 7. Transaction abort

A transaction aborts if:

- It's dropped without committing (e.g., panic, early return).
- An explicit `txn.abort()` is called.
- A commit fails (rare; would indicate disk error or similar).

On abort, no changes are applied. The database returns to its pre-transaction state.

## 8. The commit-vs-WAL ordering

An ENCODE goes through four synchronous phases before the ack — validate, embed, reserve, persist — and the persist phase is ordered:

1. Reserve a fresh `MemoryId` from the writer's slot allocator (in-memory).
2. Append the WAL record.
3. fsync WAL.  ← durability barrier
4. Apply to HNSW.
5. Apply to redb: open the wtxn, apply each phase, stamp the durable idempotency row **inside the same wtxn**, commit.
6. Acknowledge.

**The HNSW insert comes before the redb transaction, not after.** That ordering is deliberate twice over: it keeps the wtxn's lifetime minimal, and it means a failed HNSW insert abandons the encode before any metadata commits — so there is no half-written memory to reconcile and no repair worker ([09.02](../09_indexing/02_hnsw_operations.md) §10).

The idempotency stamp sharing the wtxn is the other half of that: a crash between "phases applied" and "idempotency stamped" is impossible, because either both commit or neither does.

**There is no arena write on this path.** The live encode path never touches the arena; the arena's only vector writer is WAL replay during recovery, which is what makes it the boot-time image of the durable set and stale by this run's writes thereafter ([09.06](../09_indexing/06_persistence.md) §2a). The one live write that does reach the arena is a **hard** FORGET, which zeroes the slot's 384 floats so a plaintext-derived embedding is not recoverable from the file without waiting for a restart.

Steps 4–5 happen after the durability barrier. A crash between them loses the redb commit, and recovery replays the WAL record to redo it — and to populate the arena.

The redb commit (step 5) has its own internal sync. This means Brain has two layers of durability:

- The Brain WAL fsync (step 3) — for substrate-level durability.
- The redb commit fsync (step 5) — for redb's internal consistency.

The redb sync isn't strictly necessary for substrate-level durability (the WAL is the source of truth). But it ensures redb's own state is consistent across restarts. Removing redb's sync would risk redb internal corruption.

## 9. The cost of the double sync

For each ENCODE, on the budget's targets: WAL fsync (~0.3 ms) + redb commit (~0.5 ms) = ~0.8 ms of fsync overhead. With the HNSW insert and the rest, a target of ~1-2 ms per encode excluding the embedding. **These are targets, not measurements** — none of them has been measured, and the embedding is the dominant term in practice.

A "redb without sync" mode (where redb relies on the OS for eventual durability and trusts the Brain WAL for actual durability) was considered and rejected:

- redb's internal consistency depends on its own sync; without it, redb may corrupt on crash.
- The cost saving is small (~0.5 ms).
- Operational complexity increases (a custom redb mode).

## 10. Read-after-write within a transaction

A write transaction sees its own changes:

```rust
let mut wtxn = db.begin_write()?;
{
    let mut t = wtxn.open_table(...)?;
    t.insert(&key, &value1)?;
    let v = t.get(&key)?;  // Returns value1
    t.insert(&key, &value2)?;
    let v = t.get(&key)?;  // Returns value2
}
wtxn.commit()?;
```

Concurrent read transactions don't see these intermediate states.

## 11. Multi-table consistency

A single write transaction can update multiple tables atomically:

- The `memories` table.
- The `texts` table.
- The `edges` and `edges_reverse` tables.
- The `idempotency` table.

After commit, all tables reflect the changes. Before commit, none do (from a read transaction's perspective).

## 12. Transaction scope

Brain does not use redb transactions for the entire request handling. The request handler does:

1. Read transaction for lookups (fast, lock-free).
2. Drop the read transaction.
3. Compute/embed/etc.
4. Write transaction for the actual mutation.
5. Commit the write transaction.
6. Acknowledge.

Long-held write transactions would block other writes (single-writer). Brain keeps them brief.

## 13. The Brain-level transaction

Brain's wire protocol exposes TXN_BEGIN/TXN_COMMIT operations ([04.05 Frame Layouts](../04_wire_protocol/05_frame_layouts.md)). These are at a different level than redb transactions:

- A Brain transaction may span multiple operations (ENCODE + LINK + LINK + ...).
- Each operation has its own redb transaction.
- The Brain transaction is reflected in the WAL via TXN_BEGIN/TXN_COMMIT records.
- Recovery applies all-or-nothing across the operations within a Brain transaction.

So Brain transactions provide "logical atomicity" across operations even though each operation has its own underlying redb commit. This works because:

- The WAL is the source of truth.
- Recovery sees the TXN_BEGIN/TXN_COMMIT brackets and applies records atomically.
- If Brain crashes mid-Brain-transaction, recovery sees an unmatched TXN_BEGIN and discards subsequent records.

## 14. The "open table" cost

Each `wtxn.open_table(TABLE_DEF)?` has a small cost (~1-2 µs). For transactions touching many tables, this adds up.

For very-hot paths, Brain caches table handles within a writer task. The cache is invalidated when the schema changes (rare).

## 15. Snapshot reads

`SUBSCRIBE` (and other long-running readers) use a stable read transaction across many records. The read transaction doesn't see updates made after it began.

For SUBSCRIBE, this is correct: the client wants a stable view. New records after the snapshot LSN are delivered via WAL replay; the redb read transaction is for the post-snapshot lookups.

## 16. The "no-progress" risk

If a write transaction is held open for a long time (a bug or misuse), other writers wait. Brain mitigates this:

- The single-writer task discipline ensures only the writer holds write transactions.
- The writer task uses brief transactions; long-running work isn't done within a transaction.
- A timeout (default 30 sec) aborts a write transaction held too long.

## 17. Best practices

For Brain's code:

- Open write transactions briefly. Don't do I/O or compute within them.
- Use read transactions for lookups; drop them before doing anything heavy.
- Batch related writes into a single transaction when natural (e.g., all edges of an ENCODE).
- Don't share transactions across async tasks.

---

## Concurrency

How the metadata store coexists with the rest of Brain's concurrent operations.

## 1. The single-writer-per-shard

Within a shard, only one task writes to the metadata store: the writer task. This matches the broader single-writer-per-shard discipline ([14. Concurrency](../14_concurrency/00_purpose.md)).

The writer's redb transactions don't contend with other writers (because there are none on this shard). The serialization redb provides via "at most one write transaction" is effectively a no-op given the single-writer discipline.

## 2. Many concurrent readers

Many tasks read the metadata store concurrently:

- Request handlers looking up memory metadata for RECALL.
- The query planner reading edges.
- Background workers doing maintenance scans.
- SUBSCRIBE clients tailing the WAL with metadata-driven filters.

Each gets its own read transaction; redb's MVCC keeps them isolated.

## 3. Read-modify-write under MVCC

A common pattern: read a row, modify, write back.

```rust
// Read transaction
let metadata = {
    let rtxn = db.begin_read()?;
    let memories = rtxn.open_table(MEMORIES)?;
    memories.get(&memory_id)?.cloned()
};

// Compute new state
let mut new_metadata = metadata;
new_metadata.salience = 0.95;

// Write transaction
let mut wtxn = db.begin_write()?;
{
    let mut memories = wtxn.open_table(MEMORIES)?;
    memories.insert(&memory_id, &new_metadata)?;
}
wtxn.commit()?;
```

Between the read and the write, another writer could have modified the row. Brain's single-writer-per-shard discipline means this can't happen — only one writer per shard, and it executes serially.

For multi-writer architectures (which Brain doesn't have), this read-modify-write pattern would need explicit conflict detection. Brain does not deal with that.

## 4. Reads during a write

While a write transaction is in progress (between begin_write and commit), reads see the pre-write state. After commit, new reads see the post-write state. In-flight reads (those that began before commit) continue to see pre-write state.

This is standard MVCC. redb implements it correctly.

## 5. Transaction lifetime and Arc

redb's transactions are scoped (Rust lifetimes). Brain doesn't store transactions across async-await boundaries; transactions are completed within one logical "step" of the writer or reader.

For writes: the write transaction is opened, modifications are applied, commit, drop. All within one synchronous block of the writer task.

For reads: a read transaction is opened for one logical operation (e.g., handling a single RECALL). It's dropped after the operation completes.

## 6. Long-running read transactions

Some operations need long-running reads:

- SUBSCRIBE — a long-lived read view of the metadata.
- Maintenance scans — iterating over many rows.

For these, the read transaction is held for the duration. redb's MVCC ensures these don't block writes.

The cost of holding a read transaction: redb retains the snapshot pages, increasing on-disk space until the transaction is dropped. For short reads, this is irrelevant. For very long reads (hours), it can grow.

Brain limits read-transaction duration:

- Default max: 1 hour.
- Long-running readers (SUBSCRIBE) periodically refresh by dropping the old transaction and opening a new one.

## 7. The "stale read" semantics

A read transaction sees the database as-of when it began. If an ENCODE happens during the read transaction, the new memory isn't visible until the read transaction is replaced.

For RECALL, this is fine — the user gets a consistent view, even if a few microseconds stale. For SUBSCRIBE, the WAL stream provides the missing updates.

## 8. The HNSW vs metadata interaction

A search:

1. Calls HNSW for candidate IDs.
2. Looks up each candidate's metadata.

The two steps use different consistency views, and the asymmetry runs one way only.

**A tombstoned candidate can reach the metadata read.** A soft FORGET sets a bit in the index's tombstone bitmap and leaves the node in the graph until the next rebuild, so the graph still offers it as a neighbour. Two gates catch it: the bitmap check inside the search loop, and the `is_active()` check in the per-candidate admission closure that reads the row. Either is sufficient; both run.

**The inverse cannot happen.** A memory added to the metadata is never missing from the index, because the HNSW insert lands *before* the metadata commit and before the ack (§8), and a search merges the pending buffer alongside the published graph. There is no publication interval to wait out — the generation swap folds pending into the main graph on a cost-and-structure cadence, not a visibility one ([09.04](../09_indexing/04_concurrency.md) §6).

So the only cross-view skew that exists is a tombstoned row surviving in the graph, and it is filtered rather than returned.

## 9. The arena vs metadata interaction

Most searches never read the arena at all: the HNSW holds its own full-precision copy of every vector it searches, and redb's `memory_vectors` is the durable home of the embedding.

The one read path that does reach the arena is the single-space exact-scan lane, and it goes through `SpaceVectorSource::vector_at(slot, expected_version)` — the metadata says "memory M is at slot 1234, version 5" and the slot's own metadata must agree. The call returns `None` when the slot is out of range, unoccupied, tombstoned, hard-forgotten, or its stored version differs, and the caller drops that candidate fail-soft rather than erroring.

The version check is what makes a retired slot safe: reclamation records a version above the one it freed in `slot_versions`, so a re-minted slot can never reproduce the old `MemoryId`. Slots are **retired, not recycled** — every ENCODE mints a fresh one from a monotonic counter — so a slot hosting a different memory is a case the check guards against rather than one the allocator produces.

## 10. Cross-shard

Different shards have independent metadata stores. No cross-shard transactions.

For operations that span shards (very rare, e.g., a hypothetical cross-space edge), Brain doesn't support them. Each shard's writes are independent.

## 11. The reader-cache pattern

Within a request handler:

```rust
let rtxn = db.begin_read()?;
let memories = rtxn.open_table(MEMORIES)?;
let m1 = memories.get(&id1)?.cloned();
let m2 = memories.get(&id2)?.cloned();
let m3 = memories.get(&id3)?.cloned();
```

All lookups in one read transaction; consistent with each other.

Brain sometimes caches results across multiple read transactions for the same request, but this introduces consistency questions (the cache may be stale). Generally, a single read transaction is enough for one request.

## 12. The "writer pause" pattern

A long maintenance operation (e.g., session deletion of a large session) might want to pause normal writes briefly. Brain doesn't have a built-in mechanism for this; instead, the maintenance worker does the work in chunks:

- Open a write transaction.
- Process N records.
- Commit.
- Yield to other writes.
- Repeat.

Each chunk is a brief writer-task occupancy; other writes (in progress or pending) get a turn between chunks.

## 13. The cooperative-yield discipline

The writer task on each shard runs on a single Glommio executor. Long-running work blocks other tasks on the same executor. Brain's writer task yields cooperatively:

- Between requests.
- During large transactions.
- During large iterations.

Yielding lets other tasks (request handlers, the embedder, etc.) run on the same core. This is essential for fairness.

## 14. The "one writer at a time" assumption

Brain assumes a single writer per shard. If, due to a bug, two writer tasks tried to commit transactions, redb would serialize them — but Brain's WAL ordering would be broken (the LSN sequence assumes one writer).

The codebase has assertions to catch this; the architecture intentionally creates only one writer per shard. The single-writer discipline is invariant.

## 15. The "writer is idle" optimization

When the writer task has no pending work, it doesn't hold any transaction. This means redb's internal locks (which are minimal, but exist) are released; reads run without any contention.

In practice, the writer is rarely fully idle on busy shards. But the design doesn't add overhead for idle periods.

---

*Continue to [`05_failure_and_audit.md`](05_failure_and_audit.md) for failure modes.*
