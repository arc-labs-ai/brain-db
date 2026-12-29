# 12.05 Runtime (Concurrency and Failure Modes)

> **TL;DR.** How the planner / executor behave under concurrency (cross-task and cross-shard fan-out, in-flight scheduling) and how they handle failures (validation errors, embedder errors, search errors, partial results, timeouts).

## Concurrency

How concurrent executions interact within a shard and across shards.

## 1. The Glommio executor model

Each shard runs on a dedicated OS thread. The thread is **not pinned to a core**: placement is unbound, and no configuration key asks for a fixed one. On that thread, a Glommio executor schedules many async tasks.

Tasks include:
- Connection handlers.
- Request executors (one per in-flight request, writes included).
- Background workers (decay, consolidation).

Glommio multiplexes them via cooperative async scheduling. No OS-level session switches; just future-state machine resumption.

## 2. The single-writer pattern

Within a shard:
- Many request executors run concurrently, reads and writes alike.
- One writer handle, which they all call, and at most one open redb write transaction.

Read-only request executors (RECALL, PLAN, REASON) don't touch the writer. They open read transactions on storage and run independently.

Write-bearing request executors (ENCODE, FORGET, LINK) call the writer handle directly, on their own task. Several may be inside it at once at different stages; they do not overlap in the one region that matters — the redb transaction — because that region holds no await and so cannot be left mid-way on a single-threaded executor. The full model is specified in [14. Concurrency](../14_concurrency/02_writer_model.md).

## 3. Admission and backpressure

```rust
// Shard receive loop, per dispatch (admit_and_spawn):
permit_rx.recv_async().await?;          // admit, or wait for a permit
let permit = DispatchPermit(permit_tx); // Drop returns the permit
let work = Box::pin(async move {
    let _permit = permit;               // owned by the request
    future_factory().await;             // the whole dispatch
});
glommio::spawn_local_into(RequestBoundary::run(work), current_queue).detach();
```

A shard admits a bounded number of in-flight dispatches,
`MachineBounds::dispatch_permits_per_shard`: the shard's slice of a sixteenth of
the available memory the process senses (cgroup limit or host memory), at
`REQUEST_DISPATCH_BYTES` (64 KiB, the measured footprint of one in-flight
ENCODE, rounded up) per request, never below `requests_per_shard`. Memory that
could not be sensed lands on that floor. The WAL folds whatever these requests
enqueue during one sync into the next, so concurrency is bounded by memory, not
by a batch size.

The request owns its `DispatchPermit`, and dropping it returns the permit with a non-blocking `try_send`, so the permit comes back when the dispatch completes, panics (the request boundary contains the panic) or is dropped, and returning it never blocks the executor. A full permit channel on return means a permit was returned twice and is logged at ERROR.

A permit is held until the dispatch has completely finished, so a saturated
shard parks its receive loop and stops reading the request channel, which is
where backpressure comes from. Admission is in arrival order: a saturated shard
queues, it does not reorder.

## 4. Group commits

Batching happens in the WAL, not in a queue ahead of the writer. Each write appends its records and awaits durability; the committer folds whatever arrived in the window into one `fdatasync`:

```rust
pub struct GroupCommitConfig {
    /// Time the committer waits for more records once the first
    /// record of a batch has arrived. Default: 100 µs.
    pub commit_window: Duration,
    /// Buffer-size threshold that triggers an early flush.
    /// Default: 60 KiB.
    pub max_batch_bytes: usize,
}
```

This is the await that makes the in-flight bound of §3 worth having: the overlap is what gives the committer more than one record to fold.

The 100 µs window plus 60 KiB budget balance latency vs throughput:
- Light load: ~100 µs added latency per write.
- Heavy load: a batch's worth of records per fsync, amortizing it across all of them.

## 5. Cooperative yielding

Within long-running steps, executors yield:

- At every I/O await point.
- Explicitly via `glommio::executor().yield_if_needed()`, which yields only when the executor says this task has had its turn — the batch loops in the workers and the shard's long scans call it per item.

Yields let other tasks make progress. Without them, a single heavy request could starve others.

## 6. The reader-writer interaction

Readers (executors handling RECALL, etc.):
- Open redb read transactions on storage.
- Run searches and lookups concurrently.
- Don't block writers (MVCC).

Writers:
- Overlap in their awaiting stages; commit one at a time.
- Hold redb write transactions briefly, and hold them across no await.
- Don't block readers (MVCC).

One writer handle per shard means there's no writer-vs-writer contention: writes order themselves by reaching the transaction region, and no lock is taken to arrange them.

## 7. Cross-shard concurrency

Cross-shard queries fan out:

```rust
async fn cross_shard_recall(&self, plan: RecallPlan) -> Result<...> {
    let futures = plan.shards.iter().map(|s| self.search_shard(s));
    let results = futures::future::try_join_all(futures).await?;
    self.merge(results)
}
```

Each shard's search runs on its own Glommio executor (different thread, different core). Truly parallel.

The merge runs on the originating executor (the one handling the request).

## 8. Cross-shard communication

Every shard lives in the same process. A cross-shard call is a direct in-process
call — no serialization, no network — and the connection layer is what
orchestrates a namespace-wide fan-out across them.

**Brain does not cluster.** There is no multi-machine deployment, no
network-transported cross-shard call and no replication or failover; see
[01. Hardware and targets](../01_architecture/05_hardware_and_targets.md).

## 9. The orchestrator pattern

For complex queries (PLAN, REASON), the orchestrator:

```text
execute_path_stream(plan: PathPlan, ..)
  1. for each endpoint that is `ByText`: embed it, then run its RecallSubStep.
     An endpoint given `ByMemoryId` has no recall sub-step at all (its slot in
     the plan is `None`).
  2. traverse between the resolved endpoint sets.
  3. score the paths.
  4. stream frames as they are produced.
```

Sequential steps are awaited in turn; independent steps are joined rather than
awaited one after another.

## 10. Fan out then gather

Fan-out across N shards:

```
Latency = max(per_shard_latency) + merge_overhead
```

The latency is dominated by the slowest shard. If one shard is overloaded, the whole query waits.

There is no per-shard call timeout. A fan-out waits for every shard, so the
slowest one sets the latency and a stalled shard stalls the query.

## 11. Background work scheduling

Background workers (decay, consolidation, maintenance) also run on the same Glommio executors. They yield generously to keep request latency low.

Brain splits them into two Glommio task queues and lets shares decide:
- The default queue (1000 shares) runs request executors, writes included.
- A `brain-workers` queue (250 shares, `Latency::NotImportant`) runs the background workers.

Shares only bind when both queues want to run, so under contention derivation gets roughly a fifth of the lane and an acked write keeps its promise, while on an idle request path the workers get all of it. A shard cannot be split across threads to solve this instead — its ops context is `!Send` by design, so a worker and the requests it competes with necessarily share one executor, and priority is the only lever there is.

## 12. The isolation guarantee

Each shard's state is isolated:

- A shard can't read another shard's storage directly.
- Cross-shard queries go through the wire protocol or a distributed-call interface.
- A shard's failure doesn't cascade to other shards.

This isolation means shards are good failure boundaries.

## 13. Connection-level concurrency

A single TCP connection can carry multiple in-flight requests (different stream IDs). The connection layer demultiplexes and sends responses on the right stream.

Per-connection limits (max concurrent streams) prevent runaway request submission. Default: 1024 streams per connection.

## 14. The "stop the world" rare events

Some operations briefly stop the world on a shard:

- Arena growth: the writer pauses briefly while the arena is mmapped to a new size.
- Snapshot creation: the writer pauses while the metadata is checkpointed.
- HNSW rebuild swap: a microsecond-level swap of the HNSW reference.

These events are rare and brief. They don't affect throughput meaningfully.

## 15. Measurement

The per-shard metric families are in
[17.01](../17_observability/01_signals.md). Concurrency is observed through
them rather than through a dedicated queue-depth gauge; the number that bounds
it is the in-flight permit count of §3, which is a function of the WAL
configuration and not a runtime measurement.

## 16. Concurrency is deliberately small

A shard is **one** core, and its in-flight request bound is 15 at the shipped
defaults (§3) — not hundreds, and not thousands. That is what makes latency
predictable: there is no thread pool to exhaust and no queue whose depth has to
be guessed at.

For higher throughput, add shards. Sharding is the scaling lever, and it is
bounded by the machine's cores.

## 17. The "no shared mutable state across shards" rule

A core invariant: shards do not share mutable state. Each shard's storage, HNSW
and writer task are its own.

Cross-shard work communicates by in-process call, never through shared mutable
memory, and there are no cross-shard locks. Process-global statics do exist —
the metric families are process-wide — but nothing on the data path is.

This makes shards independent failure and scaling units.

---

## Failure Modes

What can go wrong at the planner/executor level and how Brain responds.

## 1. Plan-time error: invalid request

**Failure mode.** The request carries a parameter outside its bounds — a depth
or branch width over the planner's ceiling, a probability gate outside `[0, 1]`,
an empty encode text, a nil `request_id` on a FORGET.

**Detection.** The verb's planning function, or `normalize_recall_request` for
a RECALL.

**Response.** `InvalidArgument` (`0x0040`).

**Operator action.** None; this is client error.

## 2. Admission: too many in-flight requests

**Failure mode.** A client has more streams open than the connection allows, or
a shard is at its in-flight bound.

**Detection.** The connection layer, not the planner — **the planner enforces
no quota** ([01. Planner](01_planner.md) §4).

**Response.** `StreamLimitExceeded` (`0x0074`) for the per-connection cap.
A shard at its bound parks its receive loop instead of answering, so the
request waits rather than failing (§3).

**Operator action.** Raise `max_concurrent_streams`, or widen the shard's WAL
commit budget, which widens its in-flight bound with it.

## 3. Embedder unavailable

**Failure mode.** The embedder service is down, returning errors, or timing out.

**Detection.** Embedder calls return errors.

**Response.** `EmbeddingError` (`0x0083`). There is no `EmbedderUnavailable`
code.

**Operator action.** Investigate the embedder process. It may be CPU-starved, OOM, or have crashed.

## 4. Embedder slow

**Failure mode.** The embedder is responding but slowly (queue building up).

**Detection.** The embedder's own latency metrics.

**Response.** Requests queue on the embedder; a shard whose in-flight bound
fills then parks its receive loop (§3). Nothing fails fast on embedder latency
alone, and there is no `EmbedderOverloaded` code. Cache hits bypass the
embedder and are unaffected.

**Operator action.** Scale embedder capacity, or reduce the offered load.

## 5. Storage unavailable

**Failure mode.** The storage layer is failing — disk full, file not found, redb returning errors.

**Detection.** Storage calls return errors.

**Response.**
- Reads: `StorageError` (`0x0081`), or `MetadataError` (`0x0084`) when it is
  the metadata store.
- Writes: an error to the client, and the WAL record may already be durable —
  durable but unacknowledged.
- A shard whose storage has faulted unrecoverably reports
  `ShardStorageFaulted` (`0x00A0`) and stops serving rather than answering from
  a store it cannot trust. There is no `StorageUnavailable` code.

**Operator action.** Investigate the disk. A faulted shard needs a restart,
not a retry.

## 6. The shard is saturated

**Failure mode.** More writes are in flight than the shard admits.

**Detection.** The in-flight permit channel (§3). There is no separate writer
input queue with its own capacity, and no `WriterOverloaded` code.

**Response.** The shard stops reading the request channel. Requests wait; they
are not refused. What a client sees when overload does surface is `Overloaded`
(`0x0091`).

**Operator action.** Investigate why writes are slow — disk, `fdatasync`, batch
sizing. Widening the WAL commit budget widens the in-flight bound.

## 7. Request routed to the wrong shard

**Failure mode.** A request reaches a shard that does not own the space.

**Detection.** The shard's own scope check.

**Response.** `WrongShard` (`0x0032`). A shard that exists but cannot serve
reports `ShardUnavailable` (`0x0090`), `Restarting` (`0x0092`) or
`Maintenance` (`0x0093`). There is no `ShardNotFound` code and no routing table
to consult: every shard is in this process.

**Operator action.** None if the shard is restarting; otherwise this is a
Brain bug.

## 8. Plan exceeded budget

**Failure mode.** The planner estimates a query above `cost_budget_ms`
(1000.0).

**Detection.** `check_budget` in the planner.

**Response.** `QueryOverBudget` (`0x0161`) on the wire;
`PlanError::QueryTooExpensive` internally, carrying both the estimate and the
budget.

**Operator action.** None; the caller asks for less — a shallower depth, a
narrower branch width.

## 9. Executor task crashed (panic)

**Failure mode.** A panic during execution.

**Detection.** Glommio catches panics; the task is terminated.

**Response.**
- Brain logs the panic.
- The client sees `Internal` (`0x0080`); a fault the shard cannot recover from
  is `UnrecoverableInternal` (`0x00A1`). There is no `InternalError` code.
- Other tasks continue.

**Operator action.** Investigate the panic. This is a Brain bug.

## 10. Idempotency table not found

**Failure mode.** The idempotency table is corrupted or unreadable.

**Detection.** Reads return `redb::Error`.

**Response.**
- The executor proceeds without idempotency check (logs a warning).
- A duplicate request from a client may produce a duplicate memory.

**Operator action.** Fix the idempotency table. Investigate the cause.

Brain fails open here rather than fail-closed: an unreachable idempotency table does not reject the write.

## 11. Read transaction held too long

**Failure mode.** A SUBSCRIBE or a maintenance read holds a redb read
transaction open, which pins the pages its snapshot needs and grows the file.

**Detection.** None automatic. **Nothing ages out a read transaction** — there
is no maximum transaction age, no reaper and no configuration for one. A
transaction lives as long as its holder does.

**Operator action.** Find the holder. A stuck worker or a client that never
finished draining a subscription is what this looks like, and restarting the
shard is what releases it.

## 12. Empty result acceptable vs error

For RECALL, empty results aren't an error — they indicate no matches. The response is a success with 0 results.

For ENCODE, success means the memory was created. There's no "empty success" — you got a MemoryId or you got an error.

For PLAN/REASON, empty results may be expected. The response indicates success with 0 paths/evidence.

## 13. Partial results

There is **no partial-response shape and no `partial_ok` request flag.** A
namespace-scoped recall waits for every shard and merges what they return; a
shard that errors fails the query rather than being reported as a failed member
alongside successful ones.

## 14. The error code system

Error codes are 16-bit values grouped by the leading byte, and every code
belongs to one of **ten** categories: `Protocol`, `Authentication`,
`Authorization`, `Validation`, `NotFound`, `Conflict`, `ResourceExhausted`,
`Internal`, `Unavailable`, `OperatorIntervention`. They are not an HTTP-style
`1xx`/`2xx` scheme.

The authoritative list of codes and categories is
[04. Error handling](../04_wire_protocol/07_error_handling.md); a drift test
holds that chapter to the engine, so names quoted anywhere else should match
it.

## 15. Retry guidance

Retryability is carried by the error's **category**, not by a boolean on the
response. There is no `Retryable` field. What the envelope does carry is an
optional `retry_after_ms`, set when the server knows how long to wait.

The category split is what a client branches on, and the distinction matters
most where two codes look alike: `LlmCredentialMissing` is in a non-retryable
category — a namespace with no key will not acquire one by being asked again —
while `LlmCredentialUnavailable` is retryable, because it means the store could
not be read right now.

## 16. Load shedding

There is **no CPU-driven or memory-pressure-driven shed pathway**, and no
threshold to configure. Nothing samples CPU and starts refusing requests.

Two real mechanisms stand in for it:

- **At accept time**, the connection admission gate sheds connections over the
  global or per-IP cap (`brain_connections_rejected_total`).
- **Per shard**, the in-flight permit bound parks the receive loop (§3), so
  load is absorbed as queueing rather than shed.

So an overloaded Brain slows down and stops accepting new connections; it does
not fail fresh requests fast to protect in-flight ones.
