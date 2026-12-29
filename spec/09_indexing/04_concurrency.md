# 09.04 Concurrency Model

How reads and writes coexist on the vector indexes. The first part covers the tiers of an exact space generation ([`00_purpose.md §2`](00_purpose.md)); the rest covers the shard-level memory HNSW (`SharedHnsw`) over the namespace store, which no exact-space read or write reaches. The general concurrency story is in [14. Concurrency](../14_concurrency/00_purpose.md).

## The tiers of an exact space

### E1. One generation, one pin

A recall reads one exact space generation. The plan and its execution see one pin of the generation's RAM ANN (`MemoryAnn::pin`, `crates/brain-planner/src/executor/resident_space_vectors/memory_ann.rs`): `PinnedAnn` holds the graph exactly when the state it read was `Ready`, and the graph stays usable for the pin's life whatever happens to the index afterwards (`PinnedAnn`, `memory_ann.rs`). An invalidation that runs meanwhile swaps the slot, and an eviction empties an unpinned graph; neither takes a graph from a recall that pinned it, because eviction passes over any graph a recall holds (`GraphEviction::evict` for `AnnGraph`, `memory_ann.rs`).

The exact scan has no index to race: it reads the generation's sealed vector frames through the query's vector snapshot, and every candidate of every path is re-read from the query's records snapshot ([`00_purpose.md §1`](00_purpose.md)).

### E2. Locks

`MemoryAnn` has two locks, and no code holds the graph lock while taking the slot lock (`MemoryAnn` type docs, `memory_ann.rs`):

- the **slot lock** (`Mutex<Slot>`), held only to read or move the state (`Absent`, `Wanted`, `Building`, `Ready`, `OverBudget`, `Refused`);
- the **graph lock** (`RwLock<Option<GraphState>>` inside `AnnGraph`, `memory_ann.rs`): a probe takes it shared (`AnnGraph::probe`); a build step, an admit and a retire take it exclusive (`AnnGraph::absorb_step`, `AnnGraph::insert`, `AnnGraph::retire`).

The budget's cache of chunks and graphs is a third `Mutex`, held only while it picks and detaches eviction victims (`VectorBudget::make_room`, `crates/brain-planner/src/executor/vector_cache.rs`); eviction takes a graph's pin gate with `try_lock` and its lock with `try_write` and skips a graph whose gate or lock is held, so it never waits on another graph (`GraphEviction::evict` for `AnnGraph`, `memory_ann.rs`). Reservations are an atomic add checked against the capacity (`VectorBudget::try_reserve`, `vector_cache.rs`).

### E3. Writers

There is no insert on the ENCODE path. Three writers touch a generation's RAM ANN, all outside the slot lock:

| Writer | When | What it does |
|---|---|---|
| the build job | after a plan set `ann_wanted` | `begin_build` admits exactly one builder per wanted build (`MemoryAnn::begin_build`, `memory_ann.rs`). Each step reads `WARM_ROWS_PER_STEP` rows on the blocking pool under its own reader and vector snapshot, then inserts them after releasing the snapshot, so recalls keep the frame reader while the graph grows. A step reserves every node it inserts before inserting any, then codes and links its rows on the shard's share of the machine's cores, the step's own blocking lane among them (`CompactHnsw::insert_batch`, `crates/brain-index/src/compact_hnsw.rs`) (`MemoryAnn::read_step`, `MemoryAnn::absorb`, `memory_ann.rs`; `crates/brain-server/src/shard/space_operations/memory_ann_build.rs` module docs) |
| the memory-vector apply | after the memory-vector record commits | `admit` inserts the batch's stored vectors into a `Building` or `Ready` index, skipping ids it holds (`MemoryAnn::admit`, `memory_ann.rs`; `PendingMemoryVectors::finish`, `crates/brain-server/src/shard/space_operations/memory_vectors.rs`) |
| a lane apply that retires memories | after its commit | `MemoryChange::finish` tombstones retired ids, or drops the index on an invalidating write (a restore, a subject erasure) (`MemoryChange::finish`, `crates/brain-planner/src/executor/resident_space_vectors.rs`). A retire during a build withholds the id so no later step inserts it (`AnnGraph::retire`, `MemoryAnn::retire`, `memory_ann.rs`) |

A lane apply that does not finish drops the index rather than leave it unreconciled (`Drop` for `MemoryChange`, `resident_space_vectors.rs`).

### E4. Visibility

A memory enters the semantic lane when its memory-vector record commits ([08.03 §9](../08_storage/03_write_path.md)). Every path reads the committed pointers. An index that has not admitted a committed row can only miss it, never return a stale or erased row, because each candidate is re-read and re-scored from the query's snapshot ([`02_hnsw_operations.md` R3](02_hnsw_operations.md)). There is no pending buffer and no epoch on this tier.

### E5. Invariants

1. A probe returns ids from one graph: the one its pin holds.
2. A tombstoned or withheld id is never returned by a probe, and a returned id is admitted only after the query's own snapshot vouches for it.
3. An invalidation drops the whole graph; no plaintext vector of an erased subject stays resident after the last pin drops.
4. The shard's index budget is never exceeded: a refused reservation evicts colder finished graphs or moves the index to `OverBudget` (`memory_ann.rs` module docs).

## The shard-level memory HNSW

## 1. The single-writer discipline

Within a shard there is exactly one `Writer` handle for the shard-level HNSW. It is not `Clone` (`Writer`, `crates/brain-index/src/shared.rs`), so the type system permits no second one, and every upsert, tombstone and erase goes through it.

Across shards, writers run in parallel — each shard has its own writer.

Reads (searches) are concurrent and lock-free.

## 2. Why single-writer

Multi-writer HNSW would require:
- Lock around the entry point (every insert may update it).
- Lock around each node's edge list (concurrent inserts may modify the same neighbor's edges).
- Coordination to ensure consistency.

The locking adds overhead and complexity; throughput doesn't scale linearly with writer count anyway because of contention on the entry point and dense regions of the graph.

Single-writer-per-shard:
- No writer-vs-writer ordering to arrange within a shard's HNSW.
- Throughput scales with shard count.
- Graph builds run on the blocking pool, never on the shard executor.

## 3. Lock-free reads

A search loads one **read view** with a single atomic load and holds no lock (`SharedHnsw::search`, `shared.rs`):

```rust
struct SharedState {
    view: ArcSwap<ReadView>,            // the published graph and its pending overlay
    capacity: PendingCapacity,          // bound on the overlay's slots
    mutations: Mutex<MutationState>,    // writers and publication only
    ...
}

struct ReadView {
    epoch: Arc<MainEpoch>,              // immutable graph + revocation bits
    pending: PendingView,               // overlay not yet folded into the graph
}
```

(`SharedState`, `ReadView`, `MainEpoch`, `shared.rs`.) The search scores the graph, skipping ids the overlay shadows or erasure revoked, brute-forces the overlay's live vectors at exact cosine, and merges the two (`SharedHnsw::search`, `merge_dedupe_descending`, `shared.rs`).

A reader's view is valid until dropped. A publication or a write swaps in a new view; the reader's `Arc` keeps the old graph and overlay alive until it drops them. A published graph is never mutated except for its revocation bits, which are atomic words set by subject erasure (`MainEpoch::revoke`, `shared.rs`).

## 4. The publication of inserts

A published graph is immutable, so a write cannot modify one. Instead, a write commits its batch to the **pending overlay**: under the `mutations` mutex it clones the current view, applies the batch, and swaps the new view in (`PendingReservation::commit`, `SharedState::update`, `shared.rs`). The overlay is bounded: a write reserves one slot per mutation before its WAL append and is refused retryably (`PendingIndexFull`) when the overlay is full (`Writer::try_reserve`, `shared.rs`; `RealWriterHandle::submit`, `crates/brain-ops/src/writer/submit.rs`).

Publication folds the overlay into a new graph. A publisher claims a lease that captures the current view (`SharedHnsw::try_begin_publication`, `SharedHnsw::try_begin_count_publication`, `shared.rs`), builds the graph on the blocking pool from the durable vectors plus the captured overlay (`PendingPublication::fold_unreadable_and_pending_into`, `PendingPublication::prepare`, `shared.rs`), and `publish` installs it only if no other epoch, erasure or retired epoch intervened; it drops exactly the overlay entries whose revision the build folded, so an entry rewritten while the build ran survives (`PreparedPublication::publish`, `shared.rs`). The retired epoch is reclaimed on the blocking pool once no search pins it (`SharedHnsw::reclaim_retired_epoch`, `shared.rs`).

Nothing in that sequence costs the reader a wait.

## 5. What advances an epoch

Two triggers claim a publication, both through the `hnsw_maintenance` worker (`crates/brain-workers/src/workers/hnsw_maint.rs` module docs):

- **Pending-count demand.** When the overlay holds at least half its capacity (default 1,024 slots, `Default` for `PendingCapacity`, `shared.rs`), or a write was refused and the overlay is not empty, the writer signals the worker, which claims a count publication (`SharedState::has_count_demand`, `SharedHnsw::try_begin_count_publication`, `shared.rs`; `HnswMaintenanceWorker::run_notified_work`, `hnsw_maint.rs`).
- **The maintenance cycle.** Every 300 s by default (`WorkerConfig::defaults_for`, `crates/brain-workers/src/config.rs`; `workers.hnsw_maintenance_interval_sec`) the worker collects the index's entry and tombstone counts and decides (`decide_action`, `hnsw_maint.rs`): tombstone ratio > 0.30 → rebuild now; > 0.15 → record the intent and rebuild nothing; otherwise nothing.

An operator's explicit rebuild op also publishes. No write waits for publication and no read needs it.

## 5a. A tombstone frees nothing until the next generation

Reclamation needs no epoch protocol of its own, and it does not operate per node — in either direction. A FORGET commits a tombstone entry to the overlay; subject erasure sets the id's revocation bit on the published graph without reserving overlay capacity (`Writer::erase_batch`, `shared.rs`). The node stays in the graph with its vector and its edges, and search skips it. There is no per-node free path in the index.

Memory comes back only when the generation is replaced. A rebuild constructs a fresh graph from the live set, which omits the tombstoned and revoked memories, and the old graph is freed once the last search holding its view drops it.

The overlay follows the graph: publication drops exactly the overlay entries the build folded, and keeps any tombstone committed after the capture. So the overlay never shrinks ahead of the graph that makes it redundant.

The capacity consequence: **a FORGET-heavy workload holds the forgotten memories' graph footprint until the next rebuild** — up to one maintenance interval after the tombstone ratio crosses 0.30, and indefinitely below it unless an operator runs the rebuild op.

Nothing in that is a correctness concern: a tombstoned or revoked memory is invisible to search from the moment its write commits (§6).

The general concurrency model is in [14. Concurrency](../14_concurrency/03_lock_free_primitives.md).

## 6. The "see new memory" timing

For a read of the shard-level HNSW to see a newly-encoded memory, the write must commit its overlay batch — and nothing more. **There is no epoch to wait for on the read path.** A search prefers the overlay entry on a collision because its vector is the later write, and a tombstone entry filters the very next search.

The overlay's scan cost is bounded by its capacity, not by corpus size.

## 7. Concurrent reads of the same HNSW

Multiple search tasks read the same HNSW concurrently. Each holds its own `Arc<ReadView>`; reads are independent. All distance computations are pure functions on the graph and the query.

## 8. The HNSW's internal locking

hnsw_rs has its own internal locking for multi-threaded inserts. Brain doesn't use that mode, but the locks still exist. They are taken only where Brain calls into hnsw_rs with a vector: a graph build on the blocking pool, never the write path, which touches the overlay instead.

## 9. The id_map concurrency

The forward and reverse id maps live **inside** the graph they belong to (`HnswIndex`, held by `MainEpoch`). They are built with that graph and never touched again, so a search resolving an internal id reads maps that cannot be concurrently written. The view is published atomically, so the graph and the maps that interpret its ids can never be observed out of step.

An overlay entry carries its `MemoryId` directly and needs no id mapping.

## 10. The pending overlay

```rust
struct PendingView {
    entries: HashMap<MemoryId, PendingEntryState>,  // revision + Vector(Arc<[f32; VECTOR_DIM]>) | Tombstone
    revision: u64,
}
```

(`PendingView`, `PendingView::apply`, `shared.rs`.) Each mutation writes the entry for its id with the next revision, so re-encoding an id leaves exactly one entry — the latest — and a tombstone replaces a buffered vector. A reservation that is dropped without committing releases its slots (`Drop` for `PendingReservation`, `shared.rs`).

## 11. Read-after-write needs no hint

**In the shard-level HNSW, read-after-write is immediate once the write's redb transaction commits.** The overlay batch commits right after the redb commit and before the ack (`RealWriterHandle::submit`, `submit.rs`).

A **fused** RECALL is a weaker guarantee: the lexical entry waits on tantivy's group commit, and its arrival shifts RRF fusion. See [`../10_metadata/06_tantivy_layout.md`](../10_metadata/06_tantivy_layout.md) §3.

To wait for a write's derived state, use `ENCODE(wait: derived)` or match
the encode response's `lsn` to lifecycle `write_lsn` on a subscription
scoped to the memory ID and space. The lifecycle wait ends at `Settled`
or `Halted`. Resume with the journal's `from_cursor`. See
[the consistency model](../05_operations/07_consistency.md#3-what-remains-eventual-and-for-how-long).

## 12. The single-shard execution model

All operations on a shard run on the shard's dedicated executor (Glommio); graph builds and epoch reclamation go to the blocking pool. Requests on a shard are cooperative async tasks that yield to each other.

## 13. Cross-shard concurrency

Operations on different shards run on different executors (different OS threads, different cores). Cross-shard queries submit per-shard searches in parallel and merge results.

## 14. Concurrency invariants

1. A search returns results consistent with one read view: a published graph plus the overlay as it stood when the view was loaded.
2. Upserts are linearizable at the overlay commit, not at publication.
3. Tombstones and erasures are linearizable on the same terms.
4. No partial states: a view is swapped whole, and publication installs the new graph and drops the folded overlay entries in one swap, so a search never sees a vector in neither tier or counted twice.

Invariants 1 and 4 are maintained by publish-via-swap. Invariants 2 and 3 are maintained by the overlay, which is why neither depends on when the next publication runs.

---

*Continue to [`05_filtering.md`](05_filtering.md) for filtering.*
