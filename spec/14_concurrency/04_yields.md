# 14.04 Cooperative Yielding

How tasks on a shared executor yield CPU time to others.

## 1. The cooperative model

Glommio's executor schedules tasks cooperatively:

- Tasks run until they yield.
- At each yield point, the executor picks the next task to run.
- No preemption; no "I'll cut you off after 10 ms".

This means tasks must yield periodically to be fair. A task that doesn't yield monopolizes the CPU.

## 2. Implicit yields

Most yield points are implicit, at await points:

```rust
async fn read() -> Data {
    let txn = db.begin_read().await?;       // Yield possible here
    let data = txn.fetch().await?;          // Another possible yield
    Ok(data)
}
```

When the await polls the future and it returns Pending, the task yields. The executor can run other tasks until this future is ready.

Brain's request handling has many awaits; yields happen naturally throughout.

## 3. Explicit yields

For long-running synchronous work, explicit yields:

```rust
for item in large_collection {
    process(item);
    if iteration_count % 100 == 0 {
        glommio::executor().yield_if_needed().await;
    }
}
```

`yield_if_needed` checks whether other tasks are waiting and yields only then, so it is nearly free on an idle shard. It is the **only** explicit-yield idiom Brain uses.

Where the call sites actually are:

- **Every worker's loop**, once per cycle, in the shared `Worker` driver.
- **Inside the scans that can be long**: decay, the confidence sweep, edge scrub, slot reclamation, idempotency cleanup, entity GC, WAL retention, and the auto-edge, space-link (similarity and succession) and extractor drains.
- **Two loops on the shard's own path**, in the recovery and fanout code.

**Not in the index search.** Nothing in the vector-index or planner crates yields: an HNSW search runs to completion as one unit of work. §5 is about that.

## 4. The "yield budget"

The intended discipline is on the order of a millisecond of work between yields: beyond that, other tasks on the shard wait.

**It is a convention, not a budget.** Nothing measures time between yields, nothing enforces a ceiling, and nothing reports a violation. Brain's hot paths are designed to fit, and explicit yields are added where a loop would not — but a path that exceeds it does so silently.

## 5. The HNSW search yields

**The HNSW search does not yield.** There is no yield call anywhere in the vector-index or planner crates: a search is synchronous from its entry to its results, visiting however many nodes `ef` implies, and the executor cannot interleave anything into it.

Two things make that acceptable rather than a hazard:

- A search is bounded work. It visits on the order of `ef` times the graph's degree, with no I/O and no unbounded loop, so its duration is a function of parameters the caller set rather than of data volume.
- The pending tier, which *is* a linear scan, is bounded by how much lands between flush rebuilds — which is the operational reason to fold it in rather than let it grow.

The consequence to keep in mind is the tail: a search at a large `ef` is one indivisible unit, so it delays every other task on the shard for its whole duration. No percentile for it has been measured.

Yielding inside the search is a design goal, not shipped; it would need yield points threaded through the graph walk.

## 6. The metadata scan yields

For range scans over many rows — the pattern every sweeper and scan-based worker follows:

```rust
for (key, value) in metadata.range(...)? {
    process(key, value);
    if scanned_count % N == 0 {
        glommio::executor().yield_if_needed().await;
    }
    scanned_count += 1;
}
```

A scan inside a redb **write** transaction is the exception and must not yield at all (§8); those workers take their read snapshot first and apply the deltas in a separate, short, await-free transaction.

## 7. The write path yields

A write yields:

- At the WAL append and the group-commit fsync (the longest yield on the path).
- At its own pre- and post-commit awaits.
- Never between `begin_write` and `commit`.

This means writes don't monopolize the CPU even under sustained load. The fsync yield is also where the concurrency comes from: while one request waits for durability, the shard admits and runs the next, so several records reach the committer's buffer and share one `fdatasync`.

## 8. The "no yields in a critical section" rule

Some sections must not yield:

- Inside a redb write transaction (between `begin_write` and `commit`, no awaits).
- Holding an internal lock (rare; Brain avoids these).

In Brain this is stronger than a convention. Several requests are dispatched concurrently onto one executor, so the absence of an await in the transaction body is what keeps two of them from opening a write transaction at once. An await there would let a second request enter and block on redb's write lock, which on a single-threaded executor nothing can then release — a hang, not a slow path. It is also the usual cancellation hazard: a yield mid-transaction lets a dropped future leave the write half-done.

Brain's convention follows from that: short, synchronous, no-await transaction bodies, kept small enough to read in one pass.

## 9. The yield-cost trade-off

A yield is cheap — saving and restoring task state, tens of nanoseconds — and `yield_if_needed` is cheaper still when nothing else is waiting, because it does not yield at all.

No yield cost has been measured here, and no overhead ratio has been measured. The calibration is a convention: yield often enough that a long loop does not hold the shard, rarely enough that the check is lost in the per-iteration work.

## 10. The "stuck task" detection

If a task fails to yield (a bug or a runaway loop), other tasks on that shard starve: latency rises sharply and no other handler on it makes progress.

**There is no watchdog.** Nothing tracks a task's last run, nothing logs on a threshold, and nothing aborts a task. A non-yielding task holds the shard until it returns or the process is restarted.

What exists instead is per-worker liveness in the metrics: `brain_worker_last_run_unixtime{worker}` stagnating while `brain_worker_cycles_total` stops rising says a worker is not completing cycles. That is a report an operator reads, not a mechanism that acts — and it covers registered workers only, not request tasks.

A task watchdog is a design goal, not shipped.

## 11. The "background worker" generosity

Background workers yield at every point they can: once per cycle in the shared driver, and between rows inside each long scan.

**They do not yield in response to load.** Nothing samples request rate or CPU, and no worker yields more often because the shard is busy. What puts request work ahead of them is the share split — 250 against the request queue's 1 000 (§12) — which binds automatically without anyone measuring anything.

The limit of that: a share split cannot preempt a unit of work that holds no await. A worker inside a redb write transaction, or inside a classifier forward pass, runs to the end of it regardless of request pressure. The forward pass is offloaded to the blocking pool for exactly this reason.

## 12. Task queues and shares

Glommio schedules *task queues*, not individual tasks, and splits CPU between them by share. Each shard runs two:

| Queue | Shares | Latency class | Contents |
|---|---|---|---|
| default | 1000 | latency-sensitive | Connection handlers, request dispatch, the write path |
| `brain-workers` | 250 | `Latency::NotImportant` | Background workers (derivation, extraction, maintenance) |

Under contention the workers get roughly a fifth of the lane. When the request path is idle — which is most of the time on most deployments — they get all of it, because shares only bind when something else wants to run.

The separation is a priority fix, not a width fix. Sharing the request lane ranks a derivation burst and a client's ENCODE as equals, and derivation is not a polite neighbour: each finished provider call brings JSON decode, projection, a redb commit and an HNSW insert back onto the lane. At a 128-wide extractor fan-out, sharing the lane starved the request path badly enough to return `503 engine.unavailable` on 9 of 120 writes.

Priority is the only lever available here. A shard cannot be split across threads to solve it: `OpsContext` is `!Send` by design, so a worker and the requests it competes with necessarily share one executor.

## 13. The "no preemption" gotcha

A task that genuinely doesn't yield (e.g., a tight loop with no awaits) blocks the entire shard:

- No reads are processed.
- No writes are processed.
- The connection layer can't accept new requests.

This is a serious bug, and **nothing catches it at runtime** (§10): for as long as the task runs, the shard is unresponsive, and recovery means restarting the process.

The defences are all ahead of time:
- Stress tests with synthetic long-running tasks.
- Profiling to identify long-running synchronous code.
- Code review focusing on awaits in long iterations — which is also the only enforcement of §8's rule.

## 14. The "io_uring" and yields

io_uring (the kernel async I/O mechanism Glommio uses) provides natural yield points:

- Submit operation.
- Yield (the operation is in flight).
- Resume when the operation completes.

This is Brain's main I/O path. Each WAL fsync, each disk read, is an opportunity to yield.

## 15. The "yield then unyield" cost

A yield marks the task ready-to-run and picks the next one — a handful of atomic operations, tens of nanoseconds, unmeasured here.

Yielding every iteration is wasteful; yielding once per long scan is unfair. Brain's convention is every few tens of iterations, scaled to the per-iteration cost. `yield_if_needed` makes erring toward *more often* cheap, since it is a no-op when nothing is waiting.

## 16. The "yield in critical sections" bug

A subtle bug class: yielding in a place where the task has invariants violated.

Example:

```rust
let lock = self.lock.lock().await;
self.value += 1;
// PROBABLY NEVER write
//   yield_now().await;
self.value += 1;
drop(lock);
```

If you yield while holding a lock, other tasks may try to acquire and stall. Or if you yield while in a transitional state (mid-update), other tasks may observe the broken state.

Brain doesn't use blocking locks (mostly), but the principle applies to any "invariants temporarily broken" state.

## 17. The "explicit yield" idiom

Brain's idiom for explicit yields:

```rust
glommio::executor().yield_if_needed().await;
```

The `yield_if_needed` only yields if other tasks are pending; if not, it's effectively a no-op. Cheap when the shard is idle.

## 18. The "long-running task" pattern

For work that genuinely takes a long time, Brain's answer is not a different yield call — `yield_now` is not used anywhere in the tree — but a bound on the chunk:

```rust
while processed < config.batch_size && start.elapsed() < config.max_runtime {
    do_one_unit().await;
    glommio::executor().yield_if_needed().await;
}
```

The cycle ends at whichever bound trips first and resumes on the next tick, so a long job is spread across cycles rather than forced to yield mid-unit. Both bounds are checked **between** units, which is why a single long unit — an index rebuild, a classifier forward pass — is not covered by either and needs the blocking pool instead.

## 19. The "parallelism via shards" reminder

Cooperative yielding within a shard means that shard's tasks share one thread. For more parallelism, add more shards.

The threads are **not pinned**: a shard runs with `Placement::Unbound`, so the OS schedules it on whatever core is free. A 4-shard server offers four threads' worth of parallelism to the scheduler; which cores they land on is not Brain's decision, and there is no configuration that makes it one.

## 20. The summary

Cooperative yielding is Brain's fairness mechanism on a shared shard. Tasks yield at:

- Implicit await points (most natural).
- Explicit yield calls (in long synchronous sections).

The combination keeps all tasks responsive. No task starves; latency is bounded.

The cost of a yield is small enough not to affect throughput at any sensible cadence — and `yield_if_needed` costs nothing at all when no other task wants the thread.

What the mechanism does **not** cover is worth restating: a single unit of work that holds no await point. An index search, an index rebuild and a classifier forward pass each run to completion with the shard to themselves, and no yield discipline, share split or watchdog changes that.

---

*Continue to [`05_failure_modes.md`](05_failure_modes.md) for failure modes.*
