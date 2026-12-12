# 14.05 Concurrency Failure Modes

What can go wrong with the concurrency model and how Brain handles it.

## 1. Reader sees stale state

**Failure mode.** A reader holds a published index generation older than the one now current.

**Detection.** Not a failure, and not even a staleness window for writes: a reader searches the published generation **merged with the pending buffer**, so a vector written after that generation was published is still found. Publication is a structure-and-cost concern, not a visibility gate.

**Response.** None. The reader's generation is immutable for as long as it holds it, which is the guarantee rather than a limitation.

**Operator action.** None, and **there is no publication interval to tune** — nothing publishes on a timer. The one visibility lag that is real is lexical, not semantic: a memory's tantivy entry waits on the group commit (`[index] tantivy_commit_ms`, 1 s), which is why a write-then-recall returns the new memory 47 times in 57 rather than always.

## 2. Writer can't make progress

**Failure mode.** Writes are stuck — not committing, not draining the WAL channel. In-flight requests hold their admission permits and new ones queue behind the shard's receive.

**Detection.** Write-stage timers (`RedbApply`, `RedbCommit`) stall; the shard's durable watermark stops advancing while the WAL tail keeps moving.

**Response.**
- Backpressure propagates by parking: once every permit is out, the shard stops taking from its receive channel and senders block on a full channel. Nothing is rejected to make room.
- Reads continue only until they too queue behind the parked receive; a saturated shard serves in arrival order.

**Operator action.** Investigate the shard. Possible causes: disk error, redb corruption, an await introduced into the transaction body (which deadlocks the shard outright). May need to restart the shard.

## 3. A superseded index generation held too long

**Failure mode.** A stuck or very slow reader keeps its `Arc` to a superseded published index, so that generation cannot be dropped.

**Detection.** Resident memory holds roughly one extra copy of the graph beyond what the live set needs.

**Response.**
- The old generation stays resident until the last reader drops its `Arc`.
- Nothing accumulates past that. Each publish leaves at most one superseded generation behind, and a new publish cannot stack a third, so a stuck reader costs a bounded amount rather than growing garbage.

**Operator action.** Find the stuck task; restart the shard if necessary. A search holds its reference only for the duration of the search, so a long-lived reference indicates a bug.

## 4. ArcSwap publication failure

**Failure mode.** A publication ("swap to new state") fails — for example, the new state's allocation failed (OOM during state construction).

**Detection.** The writer task's publish operation returns an error.

**Response.**
- The old generation stays published and keeps serving. A publish happens only on success, so a failed one changes nothing.
- The pending buffer is **not** drained, so nothing that was waiting to be folded in is lost. Writes keep landing in it and keep being searched.
- The maintenance worker records the error (`brain_worker_errors_total{worker="hnsw_maintenance"}`) and retries on its next five-minute cycle.

**Operator action.** Address memory pressure. **Nothing bounds a rebuild's memory** — there is no cap and no abort path — so under sustained pressure the rebuild keeps failing on that cadence. The pending tier grows meanwhile and is brute-forced on every search, so read latency degrades gradually rather than reads failing. Pausing the worker stops the retry loop; `POST /v1/rebuild-ann` forces an attempt.

## 5. Cross-task race condition

**Failure mode.** A subtle bug — two tasks that should coordinate don't, leading to inconsistent state.

**Detection.** Hard. Manifests as wrong results, data inconsistency, panics, or memory corruption.

**Response.**
- Memory corruption is not reachable through Brain's own concurrency primitives: no structure is mutated in place under a reader, and no `unsafe` deferred destruction exists to get wrong. A race here produces a wrong answer, not a dangling pointer.
- Rust's type system carries most of the enforcement: the writer handle is deliberately not `Clone`, and `OpsContext` is `!Send`, so neither a second writer nor a cross-thread reach is expressible.
- Counter drift specifically is detected and repaired, by the counter-reconciliation worker. Any nonzero repair rate is a bug signal.

**There is no general invariant-check layer** that fires on inconsistency, and no runtime assertion behind the one-writer rule (§9).

**Operator action.** Report the bug. Restart the shard.

## 6. Deadlock

**Failure mode.** Two tasks each hold a resource the other needs; both wait forever.

**Detection.** Tasks are stuck and no progress is made. For a worker, `brain_worker_last_run_unixtime` stagnates. For a request task, there is no signal at all.

**Response.** **None.** There is no task-level timeout, no configured limit, and no cancellation of a stuck task — those do not exist anywhere in the tree. A deadlocked shard stays deadlocked until the process is restarted.

**Operator action.** Restart the shard, then investigate. Brain's design uses few locks (one writer per shard, lock-free reads), so a classical two-lock deadlock has little surface. The one that is structurally reachable is §9 — an await inside the write transaction — and it is a hang rather than a slow path. Code review of the transaction body is the only thing standing in front of it.

## 7. Reader starvation

**Failure mode.** Concurrent writes monopolize the executor; reads don't run.

**Detection.** Read latency rises sharply; CPU is high.

**Response.**
- The admission bound caps how many writes can be in flight on a shard at once, so the executor always has reader tasks to pick up between write yields.
- Cooperative yields keep things fair.

Brain does not shed write load to let reads catch up. Once the permits are exhausted the shard parks its receive, which queues reads and writes alike in arrival order; the queue is the backpressure signal, and no request is dropped.

**Operator action.** Investigate workload mix. Add capacity if the shard is genuinely overloaded.

## 8. Writer starvation

**Failure mode.** Many concurrent reads consume CPU; writes can't make progress.

**Detection.** Write latency rises; the shard's receive channel backs up.

**Response.**
- Cooperative yields ensure writes get time.
- The WAL fsync is a real yield, so a write waiting on durability does not hold the core.

**Operator action.** Same as above — workload analysis and possibly capacity increase.

## 9. An await inside the write transaction

**Failure mode.** A code change introduces an await point between `begin_write` and `commit`. A second in-flight request reaches the same region while the first is suspended inside it.

**Detection.** The shard wedges: redb's write lock is held by a task that cannot be resumed until the holder of the lock makes progress, and on a single-threaded executor nothing else will release it. Every subsequent request on that shard parks forever.

**Response.** There is no runtime guard. The serialization of writes is the absence of that await point, so violating it is not a degraded mode — it is a hang.

**Operator action.** Report the bug and restart the shard. Code review of the transaction body is the enforcement mechanism; the body is deliberately kept short and synchronous so a reviewer can see the whole of it at once.

## 9a. Durable watermark pinned below the WAL tail

**Failure mode.** A reserved LSN range is never resolved, so the shard's contiguous committed prefix stops advancing even though writes keep committing above it.

**Detection.** The watermark lags the WAL tail without bound; checkpoints keep recording the same `durable_lsn`, so replay windows grow on every restart.

**Response.**
- Every exit from the write path after the WAL append resolves its range: success commits it, and a `Drop` guard abandons it on any other path, including cancellation.
- If the submitting task disappears between the drain's reservation and its reply, the drain abandons the range itself rather than leaving it reserved.
- Checkpoint and subscribe-event records are never reserved, so they cannot pin the frontier.

**Operator action.** A persistently lagging watermark is a bug — some path reserved a range and neither committed nor abandoned it. Report it; the shard remains correct (recovery replays more than it needs to) but recovery time degrades.

## 10. Memory peak across a publish

**Failure mode.** Not a failure — a cost. Between a publish and the moment the last reader drops the previous generation, both the old and the new index are resident. Resident memory peaks across that window.

**Detection.** Memory sawtooths around each flush rebuild, with the peak about one extra graph above the steady state.

**Response.**
- Reclaiming whole generations is the design: there is no per-node free to pace, and no deferred queue that could fall behind.
- The window is bounded by the longest in-flight search, not by a reclamation cadence.

**Operator action.** Size the shard for the peak, not the steady state. A shard whose working set only fits without the extra copy is under-provisioned.

## 11. The `await` deadlock

**Failure mode.** A task awaits something that depends on itself making progress.

**Example bug:**
```rust
let lock = mutex.lock().await;
expensive_op().await;          // expensive_op needs the lock too. Deadlock.
```

**Detection.** Tasks stuck, with no timeout to fire and nothing to report it (§6).

**Response.** None at runtime. The task waits forever and holds whatever it holds.

**Operator action.** Code review and tests catch these ahead of time; that is the whole of the defence. Note that Brain avoids blocking locks almost entirely, so the realistic shape of this bug here is §9's — a yield inside a region whose correctness depends on not yielding — rather than a mutex cycle.

## 12. Glommio executor crash

**Failure mode.** The Glommio executor itself panics or exits.

**Detection.** All tasks on the shard stop; no progress.

**Response.**
- The shard's request channel closes, its receive loop exits, and the shard is gone until the process restarts.
- **There is no auto-restart**, in any configuration: nothing supervises a shard's executor and nothing respawns one.
- A shard that dies *during spawn* is caught: readiness is signalled only once the WAL is open, and an executor thread exiting before it signalled fails the spawn rather than leaving a dead shard serving requests.
- Durability is unaffected. On restart, recovery replays the WAL from the checkpoint's `durable_lsn`, and the watermark's contiguous-prefix property means nothing acked is skipped.

**Operator action.** Restart the Brain process and investigate via logs. A single shard cannot be revived on its own.

## 13. CPU pinning is not used

**Brain does not pin shards to cores.** Every shard's executor is created with `Placement::Unbound`, so the OS schedules its thread on whatever core is free, and there is no pinning failure mode to handle.

`Placement::Fixed` is not reachable from configuration: it was available only through a spawn-config field that defaulted to none, that the spawn path never set, and that no configuration key fed — so no deployment could ask for a pinned shard.

The consequence for capacity planning: a shard is a thread, not a reserved core. Treat shard count as thread count.

Operator-selectable pinning is a design goal, not shipped.

## 14. NUMA placement is not managed

**There is no NUMA-aware code in Brain.** Nothing pins memory allocation to an executor's node, nothing detects a cross-domain access, and nothing warns about one — Glommio's own facilities for this are not used, because the executor is unbound in the first place (§13).

On a multi-socket host, memory and the thread touching it may therefore end up in different domains, and the cost of that would show as a latency regression with no signal from Brain naming the cause. Diagnosing it means external tooling (`numastat`), and mitigating it means constraining the whole process from outside — a `taskset` or a cpuset around Brain, not a Brain setting.

NUMA-aware placement is a design goal, not shipped.

## 15. Shard count versus core count

**Failure mode.** More shards than cores, so shard threads contend for CPU.

**Detection.** Per-shard latency varies; some shards are slower than others.

**Response.**
- The OS scheduler arbitrates, since nothing is pinned (§13). Brain does nothing about it.
- Each shard still has its own executor, arena, WAL, metadata store and index, so correctness is unaffected — only throughput per shard.

**Operator action.** Keep `[storage] shard_count` at or below the core count; one shard per core is the intended ratio. Note that this is a *thread* count, not a reservation: background workers share each shard's thread with its request path rather than getting cores of their own, so there is no separate pool to budget for.

## 16. Recovery from concurrency-related crashes

**Failure mode.** A panic in a concurrency primitive crashes Brain.

**Detection.** Process exits.

**Response.**
- On restart, recovery from the WAL brings the state back.
- The crash itself doesn't lose data (durability is independent of in-memory concurrency).

**Operator action.** Investigate the panic. Brain's WAL design ensures crash safety; the recovered state is consistent.

## 17. The "concurrent maintenance" subtlety

**Failure mode.** A maintenance worker (an index rebuild, a snapshot) and a regular operation overlap.

**Detection.** Not a failure. Nothing needs to be detected.

**Response.** There is no coordination to run, and **that is the design** rather than a gap:

- A rebuild publishes a whole new generation through `ArcSwap`, so a reader sees the pre-rebuild generation or the post-rebuild one, never a mixture, and never a structure being edited underneath it.
- A snapshot takes an `ArcSwap` load with no writer locking. It captures whichever generation it loaded; a rebuild publishing concurrently produces a generation the in-flight snapshot simply does not see. **Neither waits on the other**, and neither pauses writes.
- Mid-rebuild writes are not lost: their inserts are in the pending buffer, which the publish folds in (see [`02_writer_model.md`](02_writer_model.md)).

What *does* couple them is the thread, not correctness: a rebuild is CPU on the same executor, under the worker queue's 250-share allowance, and it is one indivisible unit that neither `max_runtime` nor the share split can interrupt.

**Operator action.** None. Size the shard for the memory peak of §10.
