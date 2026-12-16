# 12.04 The Execution Engine

The executor takes an `ExecutionPlan` and runs it. This file specifies the executor's architecture and runtime behavior.

## 1. The executor's interface

There is no `Executor` object. Execution is a set of free functions over a
cheap-clone context:

```rust
// brain-planner: executor/
#[derive(Clone)]
pub struct ExecutorContext {
    pub embedder: Arc<dyn Dispatcher>,
    pub index: SharedHnsw,
    pub metadata: SharedMetadataDb,
    pub writer: Arc<dyn WriterHandle>,
    /// `Some` only inside a txn-flagged op's request scope.
    pub txn: Option<Arc<TxnSnapshot>>,
    pub caller_namespace: NamespaceId,
    pub caller_space: SpaceId,
    pub caller_space_string: String,
    /// The per-shard by-slot vector source; `None` when not wired.
    pub space_vectors: Option<Rc<dyn SpaceVectorSource>>,
}

pub async fn execute_path_stream(plan: PathPlan, ctx: &ExecutorContext, trace: bool) -> ...;
pub async fn execute_reason_stream(plan: ReasonPlan, ctx: &ExecutorContext, trace: bool) -> ...;
// The handlers call the streamed forms (`handlers/plan.rs:43`,
// `handlers/reason.rs:55`); `execute_path` / `execute_reason` are the
// collected forms, used by tests and in-process callers.
// `trace` is what the request's `trace` flag sets (§02 §15).
```

One `ExecutorContext` is built per shard and cloned per request, where
`brain-ops`'s dispatcher stamps the authenticated caller's namespace and space
onto the clone. Every field is an `Arc` or already cheap to clone, so no
`&mut` and no mutex is involved.

**Only PATH and REASON go through this crate's executor.** ENCODE, RECALL and
FORGET are planned and executed inside their `brain-ops` handlers
(`handlers::encode`, `handlers::recall`, `handlers::forget`), which call into
the retrievers and the writer directly. `ExecutionPlan::Recall` and the RECALL
plan structs survive only as the shape EXPLAIN renders — see
[02. Per-operation planning §5](02_per_op_planning.md).

## 2. Step-by-step execution

Each stage is a discrete async operation, and RECALL's stages are the ones
worth reading as a sequence:

```text
embed the cue  (one vector, reused by every lane)
  -> probe the memory HNSW with the resolved ef        [02 §4]
  -> probe the lexical and statement lanes; the answered-question lane
     (HyPE) scores the generation's resident question vectors against the
     cue and promotes each question's live source memory
  -> fuse the lanes, then apply the precision floors, which ship at 0 and so neither
     abstain nor trim until an operator sets them
  -> resolve metadata rows for the survivors
  -> fetch texts when the request asked for them
  -> build the response
```

The answered-question lane shares the statement allowance as one more
statement lane over the generated-question bucket. The resident question set
warms from the generation's stored rows on first use, holds at most the
statement-vector row cap, and a generation above it scores no questions. Its
trace rows name the `hype` lane with the generated-question bucket. A hard
FORGET removes the memory's questions from the resident set in the commit that
erases their stored rows, so they stop scoring at once; a stale derivation never
restores them. A retired generation releases its resident questions.

The question-subject lane walks the answered-question graph from the cue's
resolved subject entities: each entity reaches the questions that ask about it
through the question-entity index (at most the lane's candidate share per
entity), and each question reaches the memory that answers it. A question that
asks about more of the cue's entities ranks first. The recall admits the lane
only when an entity the cue resolves to is asked about by a question of the
generation; otherwise it takes no share and reports no trace lane. Like the
answered-question lane, it shares the statement allowance over the
generated-question bucket and
promotes only a live, visible source. Its trace rows name the `hype` lane with
the generated-question bucket, so every answered-question contribution reports
in one trace lane.

Sequential stages yield to other tasks at their await points. Where a stage
fans out — several lanes, or several shards for a namespace-scoped recall — it
joins the futures rather than awaiting them in turn.

## 3. Cooperative yields

A request yields at its await points — the embed, the HNSW probe, each read
transaction, the writer handoff. There is **no node-count or row-count yield
inside** a single HNSW search or a single metadata range scan: those run to
completion on the executor.

The explicit `glommio::executor().yield_if_needed()` calls, which yield only
when the executor says this task has had its turn, are in the background
workers' batch loops and the shard's long scans — not on the per-request read
path. Fairness on that path comes from each request's work between awaits being
small, not from pre-emption inside a step.

## 4. Error propagation

Errors propagate via `Result`:

```rust
let cue_vector = self.embedder.embed(...).await?;  // ? propagates errors
```

Each step is fallible. If any fails, the executor:

1. Cancels other in-flight steps (Glommio handles this naturally).
2. Builds an error response.
3. Returns to the request handler.

## 5. The executor's concurrency

Within a single request:

- Sequential steps: one at a time.
- Parallel steps: multiple at once via `try_join_all` or similar.

Across requests:

- Multiple executors run on the same shard, on the same Glommio executor.
- Glommio's cooperative scheduler interleaves them.

## 6. The "executor per request" model

Each incoming request gets its own executor task. The task lives until the response is sent.

For SUBSCRIBE (long-lived), the executor task lives for the duration of the subscription.

For typical requests, the task lives ~10 ms. Brain handles thousands of such tasks per second per core.

## 7. Resource handles

The executor uses handles:

- `metadata: SharedMetadataDb` — the shard's redb store.
- `index: SharedHnsw` — the published HNSW generation.
- `writer: Arc<dyn WriterHandle>` — the shard's single writer.
- `embedder: Arc<dyn Dispatcher>` — the embedder service.
- `space_vectors: Option<Rc<dyn SpaceVectorSource>>` — the per-shard by-slot
  vector source, `None` when not wired.

They are fields of `ExecutorContext` (§1) rather than separate handle types,
and every one is an `Arc` or already cheap to clone. A request gets a clone of
the shard's context with its caller namespace and space stamped on, so there
is no contention and no handle plumbing per call. Metrics are not a handle:
the families are process-global statics ([17.01](../17_observability/01_signals.md)).

## 8. The shared embedder

The embedder is a shared resource. Multiple executor tasks queue requests to it. The embedder handles batching internally ([07. Batching + GPU](../07_embedding/04_batching_gpu.md)).

For a single-CPU embedder: the queue depth determines latency. For a GPU embedder with batching, throughput is higher; latency depends on batch wait time.

## 9. The shared storage

Storage is per-shard; a shard's context talks only to that shard's writer and readers.

For reads (RECALL), the executor opens a read transaction (or uses a pre-existing one). Lock-free, MVCC.

For writes (ENCODE, FORGET), the executor calls the shard's writer handle on its own task. The WAL group commit batches the records; the redb transaction commits them.

## 10. The writer handle interaction

The writer handle is per-shard; only one, and every executor that mutates state calls it:

```rust
let ack = writer.submit(write).await?;
```

One `submit` does:

1. Idempotency lookup — a replay returns the cached ack and stops here.
2. Appends its WAL records and awaits the group commit's fsync.
3. Inserts into the HNSW, before the metadata transaction opens, so a failure here abandons the write with nothing committed.
4. Opens one redb write transaction, applies every phase, stamps the idempotency row, commits — with no await in that whole region.
5. Publishes events and enqueues the derivation stages.

Multiple executors can be inside `submit` at once; each awaits its own ack. Step 4 is the one they cannot share, and the executor's single thread is what keeps them out of it rather than a queue.

## 11. The cancellation behavior

If a request is canceled (client disconnects), the executor:

- For in-flight reads: cancels them (Glommio cancels the future).
- For in-flight writes: doesn't cancel — the write's own detached task runs to completion. The ack is just dropped.

This means writes can't be canceled mid-flight. They complete and become durable, even if the client gave up. Brain doesn't have an "undo" for in-flight writes.

## 12. Timeouts

**There is no per-request execution deadline.** A long-running execution is not
cancelled and no `QueryTimeout` is raised on its behalf.

The two timeouts that exist belong to the connection, not to the executor
(`crates/brain-server/src/network/connection.rs:166,168`):

- `read_timeout`, default 30 s — how long a frame read may stall mid-frame.
- `idle_timeout`, default 300 s — silence after which the server sends a
  SERVER_PING and expects a CLIENT_PONG.

What bounds the cost of a single request is the planner's budget check, which
refuses an estimate above `cost_budget_ms` before any work starts
([03. Cost estimation](03_cost_estimation.md) §5), and the per-verb wall-time
budgets a PLAN or REASON request carries.

## 13. What an execution leaves behind

There is no per-execution structured log entry carrying the plan and a per-step
latency breakdown. What an execution produces is:

- Metrics — the process-global families in
  [17.01](../17_observability/01_signals.md), including RECALL's own
  (`record_recall_metrics`).
- A trace **in the response**, when the request asked for one: `QUERY_TRACE`,
  or `trace = true` on PLAN / REASON, which carries the per-stage data the
  pipeline computed anyway.
- A `warn` from the planner when an estimate exceeded 100 ms.

The per-request breakdown an operator wants is therefore fetched by asking for
it, not found in a log.

## 14. Backpressure

If the executor is overwhelmed, backpressure propagates upstream:

- `max_concurrent_streams` per connection (default 1024) bounds one client's
  in-flight requests; exceeding it is `StreamLimitExceeded`.
- A shard admits a bounded number of in-flight dispatches, and a saturated
  shard **parks its receive loop** rather than failing requests — it stops
  reading the request channel, which is where backpressure comes from
  ([05. Runtime](05_runtime.md) §3).
- Overload that does surface to a client is `Overloaded` (`0x0091`), with
  `ShardUnavailable` and `Restarting` for a shard that cannot serve at all.

There is no `EmbedderOverloaded` and no `WriterOverloaded` error code; an
embedder fault is `EmbeddingError`. The error envelope carries an optional
`retry_after_ms`, which is how a client is told to back off.

## 15. Fast and slow shapes

The executor has no separate code paths; it runs the plan it is given, and the
plan's shape determines the latency. Design targets, not measurements:

- A space-scoped RECALL with an embedding cache hit: 1-2 ms.
- A PLAN at depth 4: 30-100 ms.

## 16. The runtime model

The executor is async on a thread-per-core Glommio runtime: one OS thread per
shard, with many cooperative tasks on it. The thread is **not pinned** — placement
is unbound and no configuration key asks for a fixed core — so what the model
guarantees is that a shard's tasks never migrate between threads, not that they
stay on one core. That is what lets a request waiting on IO hand the thread to
another request without a second thread, and it is why a step that blocks
without awaiting stalls every other request on that shard rather than only
itself.

## 17. The executor's footprint

Design targets, not measurements. A typical executor task holds its plan,
intermediate buffers and futures — on the order of 10 KB — and spends on the
order of 10 ms of wall time, most of it waiting.

---

*Continue to [`05_runtime.md`](05_runtime.md) for cross-task concurrency.*
