# 14.01 Principles

The core principles that guide Brain's concurrency design.

## 1. Avoid contention rather than synchronize it

The primary lever: structure the system so concurrent operations don't actually contend on shared mutable state.

- One writer per shard: no writer-vs-writer contention.
- Await-free transaction bodies: commits serialize because the executor cannot interleave them, so no lock is needed to order them.
- Sharding: partition the workload; per-shard contention is local.
- Lock-free reads: readers don't share mutable state with writers.

When contention is unavoidable (e.g., a global counter), use atomic operations rather than locks.

## 2. Predictable latency over peak throughput

Brain prioritizes predictable latency over maximum throughput: given the choice, a tighter tail at a lower rate beats a looser tail at a higher one.

**No p99 has ever been measured.** Every latency and throughput percentile in this chapter is a design target, including the shape of that preference.

This means:
- Brain does not use techniques that add tail latency for throughput gains (e.g., aggressive batching that delays small requests).
- Brain does not share resources in ways that cause contention spikes.

## 3. Cooperative scheduling on a thread

Within a shard, all tasks share one thread. They cooperate via async-await:

- Tasks yield at await points.
- Long-running synchronous work is rare; when needed, explicit yields keep things fair.

No OS-level context switches between tasks on a shard. No preemption. Just "I'm done with my chunk, take the thread."

The flip side is in §3's own terms: a task that does not yield blocks the whole shard, and nothing preempts it. There is no watchdog that detects or aborts one — see [`05_failure_modes.md`](05_failure_modes.md).

## 4. Immutable views from reader's perspective

Readers operate on stable views:

- redb read transactions: a consistent snapshot. The decode is a deserialization, not a zero-copy view.
- `ArcSwap.load()` on the index: a stable reference to one published generation; it is immutable for as long as the reader holds it.

The arena is not a vector read source: it holds 64-byte slot metadata only. Allocator bookkeeping reads flags and versions; live hard FORGET can mark an occupied matching-version slot. Boot and runtime index rebuilds resolve sealed vectors from redb.

The writer may be modifying things, but the reader's specific view is frozen.

## 5. Atomic publication

When the writer wants readers to see new state, it publishes atomically:

- Build the new state in a separate place.
- ArcSwap.store(new_state) — single atomic operation.
- After the swap, future readers see the new state; readers from before the swap continue with the old.

There's never a "half-published" state.

## 6. Defer reclamation

Old states aren't immediately freed. They're freed when no readers hold references, and `Arc`'s reference counting is the whole mechanism:

- A reader takes an `Arc` to the published snapshot it is reading.
- The writer publishes a replacement and drops its own reference.
- The old state is dropped by whichever reader lets go last.

This avoids use-after-free without locking and without a reclamation protocol. It works because the unit of reclamation is the entire published structure — nothing is mutated in place under a reader, so there are no untracked interior references to protect.

## 7. The "no shared mutable state across threads" rule

Different shards run on different threads. They don't share mutable data structures. Communication between shards is via:

- Function calls (in-process; sender is on the source shard, receiver is on the target shard via Glommio's cross-executor calls).
- Network (out-of-process; via the wire protocol).

This means shards are concurrency-independent; one shard's contention doesn't affect another.

## 8. The "no async cancellation in critical sections" rule

Async tasks in Rust can be canceled (the future is dropped). For critical sections (the write commit path), Brain ensures cancellation can't occur mid-section:

- The commit is a single synchronous block with no awaits between `begin_write` and `commit`.
- If the task is canceled, it's at a yield point; the in-progress transaction is aborted (no harm done).

This is correctness-preserving despite Rust's cancellation semantics, and it carries a second load: because several requests are dispatched concurrently onto one executor, the absence of an await inside the transaction body is the *only* thing that stops two of them holding a write transaction at once. The rule is not a convention here; it is the serialization mechanism. An await added between `begin_write` and `commit` would let a second request enter the same region and deadlock on redb's write lock, which nothing else on a single-threaded executor would release.

Cancellation between the WAL append and the commit is also accounted for: the write's reserved LSN range is held by a guard whose `Drop` abandons it, so a dropped future cannot leave the durable watermark pinned below those records forever.

## 9. The "explicit ordering for cross-task communication" rule

When two tasks need to coordinate (e.g., writer and a reader), the coordination is via an explicit primitive:

- Channels: ordered, bounded, with backpressure.
- Atomics: ordered (via memory ordering).
- ArcSwap: atomic ref-counted publication.

Never via shared mutable variables without coordination.

## 10. The "no panicking under load" rule

Concurrent code paths must handle high-load without panicking:

- Allocation failures must be handled (return errors, not panic).
- Channel-full conditions return errors, not panic.
- Out-of-budget conditions return errors.

Panics are reserved for genuine bugs (assertion violations, impossible states).

## 11. Simplicity > theoretical elegance

Brain prefers simple concurrency that's clearly correct over clever schemes that are hard to verify:

- Yes to one writer per shard (simple).
- Yes to ArcSwap (simple primitive, well-understood).
- Yes to redb's MVCC (proven; Brain does not reimplement).

Brain avoid:
- Hand-rolled lock-free data structures (hard to verify).
- Complex distributed protocols within a shard.
- Theoretical concurrency techniques without proven implementations.

## 12. The "stable structures over rebuilding" preference

Where data structures are stable across publications (e.g., the arena's slot layout doesn't change between ENCODE operations), readers can use the same reference for many operations.

For data structures that are rebuilt (e.g., HNSW after a maintenance rebuild), the rebuild produces a new structure; the old is freed.

The rebuild path is rare; the steady-state path uses stable structures. Most operations don't trigger rebuilds.

## 13. Testing the concurrency

The concurrency code is exercised by stress tests — many concurrent reads and writes, checked for crashes, leaks and corruption — and by tests that assert sequential semantics hold under concurrency.

**Loom is not a dependency.** No model-checked test exists for any lock-free code here. That is less of a gap than it would be in a typical lock-free design: the primitives are `ArcSwap` and `Arc`, both from well-tested crates, and Brain hand-rolls no lock-free data structure of its own to model-check (§11, §14). Adding Loom coverage is a design goal, not shipped.

Concurrency bugs are hard to find without disciplined testing, and the structural guarantee of §8 — the absence of an await in the transaction body — has no runtime check behind it at all.

## 14. The "boring" preference

Brain's concurrency is intentionally unexciting:

- Standard primitives (Arc, AtomicUsize, channels).
- Established patterns (one writer per shard, MVCC, refcounted copy-on-publish).
- No exotic algorithms.

Boring is good. Brain does not want to be on the cutting edge of concurrency research; Brain wants a solid foundation that works.

## 15. The "performance scales with shards" model

Brain doesn't try to scale a single shard to many cores. Each shard is one executor on one thread, so its throughput is bounded by what one thread can do; the thread is schedulable on any core rather than pinned to one.

For more throughput, add more shards. The design target is **linear** scaling in shard count — on the order of 5K RPS per shard, so four shards four times that.

**These are targets, not measurements.** No per-shard or aggregate RPS figure has been measured, and neither has the linearity. What makes linearity plausible rather than measured is structural: shards share no mutable state (§16), so there is no cross-shard contention term to grow.

## 16. The "no shared mutable state across shards" reinforced

Reiterating because it's crucial: shards do not share mutable state. Each shard's:

- Arena: independent.
- WAL: independent.
- Metadata store: independent.
- HNSW: independent.
- Writer task: independent.

Cross-shard operations explicitly orchestrate: send a request to shard B, wait for response, etc. Never reach into shard B's memory directly.

This is a hard architectural rule. Violating it would create cross-shard contention and undermine the model.

## 17. The "agents-as-shard-units" framing

For typical deployments, an space's data lives in one shard. Spaces are the natural unit of locality:

- A space's encodes go to its shard.
- A space's recalls happen on its shard.
- A space's edges are within its shard.

This means most operations don't cross shard boundaries. The cross-shard concurrency model is rarely exercised; per-shard concurrency dominates.

## 18. The "concurrency budget" principle

Each shard has a concurrency budget (CPU time, memory, etc.). Brain doesn't oversubscribe:

- Dispatch admission is capped by a permit count derived from the memory share, never below the request lane that keeps the shard's cores busy across a WAL flush.
- Readers compete for the rest.
- Background workers yield generously.

If demand exceeds the budget, the shard parks on its receive channel and requests queue behind it. Latency rises but predictably, and in arrival order; nothing is dropped to make room.

One weighting does exist and is not deferred: background workers run in a separate Glommio task queue at 250 shares against the request queue's 1 000, so derivation is scheduled behind request work. Finer scheduling — per-worker weights, per-operation priorities — is a design goal, not shipped.

Note what the budget does **not** include: there is no CPU budget for background work, no memory cap on an index rebuild, and nothing that samples load to shed work.

---

*Continue to [`02_writer_model.md`](02_writer_model.md) for the writer discipline.*
