# 05.07 Consistency Model

The consistency guarantees Brain provides for its operations.

## 1. The model: per-shard linearizable writes, immediately-visible semantic reads

- **Writes within a shard** are linearizable. Requests overlap on a shard, but their commits do not: the order is the order in which their redb write transactions commit, and a write issued after another's ack sees it.
- **A write's own memory is in the semantic index the moment its ack returns.** The HNSW insert happens inside the write submission, before the metadata commit and before the ack (`crates/brain-ops/src/writer/submit.rs:339-349`), and the index serves a freshly-inserted vector from a pending buffer at exact cosine until a later flush folds it into the main graph. There is no publication lag to wait out and nothing to opt into.
- **That is not a promise that the next RECALL returns it.** RECALL fuses three lanes, and the new memory's lexical entry rides a group commit; when it lands it changes how RRF ranks the whole pool. Measured, a fresh memory comes back on the first recall after its ack **47 times out of 57**. Index membership is immediate; *retrieval* of it on the first attempt is not guaranteed.
- **What is eventual is everything derived from the write**, not the write: the lexical index's group commit, and the three post-ack derivation stages (auto-edge, temporal-edge, extractor) — which are the **three** `StageKind`s, the whole set. `CausalEdge` is a worker, not a stage kind, and emits no `StageCompleted`.

There is **no `consistency` parameter and no `ReadAfterWrite` mode.** It would have nothing to wait for on the path it was designed for, and it could not deliver what it promised on the paths that really are asynchronous — a flag that blocked until extraction finished would turn every read into a write-latency read.

## 2. Why the semantic index is synchronous

The alternative — insert into the index from a background worker and let reads see an epoch-old snapshot — buys a shorter write path and pays for it with a class of bug the caller cannot work around: `encode` returns success, the immediately following `recall` misses, and nothing in either response says why. Every client then grows a sleep or a retry loop.

Inserting on the write path costs the encode a buffer append, which is cheap because the pending buffer is a flat vector searched by brute force. The brute-force scan is bounded by how often the flush runs, not by corpus size, so the cost stays with the writer instead of leaking into every reader's mental model.

A tombstone is visible on the same terms: `FORGET` marks the id in the pending tombstone set, and the very next search filters it out.

## 3. What remains eventual, and for how long

| Derived state | Visible after | Observable via |
|---|---|---|
| Lexical (tantivy) index entry | the group commit — whichever of `tantivy_commit_n` (256 writes) or `tantivy_commit_ms` (1 s) trips first | the lexical lane of a later RECALL |
| `SimilarTo` auto-edges | the auto-edge worker's next cycle (~100 ms) | `StageCompleted(AutoEdge)` |
| `FollowedBy` temporal edges | the temporal-edge worker's next cycle (~100 ms) | `StageCompleted(TemporalEdge)` |
| Entities / statements / relations | the extractor worker's next cycle (~1 s) plus LLM latency | `StageCompleted(Extractor)` |

Each of these announces itself. A client that needs to act when a derivation lands subscribes to that write's `StageCompleted` events — `ENCODE` with `wait: ack`, then `SUBSCRIBE` scoped to `memory_ids: [the id]` — or sets `wait: derived` on the encode and takes the whole timeline in the response. Both are explicit, bounded, and tell the caller *which* stage it is waiting for; a generic consistency flag could do none of those things.

The three stages do **not** complete in a fixed order — they are independent
background workers — so a client counts down its `pending_stages` checklist
rather than assuming a sequence. The whole write is eight stations split by the
WAL-fsync barrier: the four synchronous phases before the ack
(`validate`, `embed`, `reserve`, `persist`) and these four after it.

## 4. The "per-shard" qualifier

Linearizability is per-shard, not global.

A space's data lives on exactly one shard, so for one space there is a clear order over all its operations. Across shards — a namespace-scoped RECALL fanning out, or two spaces that hash differently — each shard has its own ordering and cross-shard ordering is not enforced.

## 5. Why not global linearizability

Global linearizability across shards would require distributed consensus on operation order, coordinated commits, or a global clock. Each adds latency and complexity to every write. Brain's per-shard linearizability plus the space-always-on-one-shard rule sidesteps all three: the only operations that could observe a cross-shard ordering gap are namespace-wide reads, which are rank-merged anyway and have no ordering semantics to violate.

## 6. The transactional consistency

Within a transaction:

- Text ENCODE, LINK, UNLINK, and FORGET are buffered and applied atomically at
  `TXN_COMMIT`.
- Only RECALL sees the transaction's own pending writes (read-your-writes).
- RECALL sees committed state from before the transaction started and excludes
  other transactions' uncommitted writes.

With a valid transaction scope, PLAN and REASON carrying `txn_id` return
`InvalidRequest` with the message “this transaction operation has no
exact-generation WAL representation”. ENCODE_VECTOR_DIRECT is also refused with
`InvalidRequest` when sent as a transaction member. See
[transaction operation semantics](04_transactions.md#5-operation-semantics-within-a-transaction).

This is **read committed** with **read-your-writes** within the transaction.

Brain does not provide stronger isolation (snapshot isolation, serializable). One writer handle per shard, and commits that serialize structurally rather than by locking, remove most of what stronger isolation exists to resolve — see [14. Concurrency](../14_concurrency/02_writer_model.md).

## 7. The SUBSCRIBE consistency

A subscription has two phases, and they carry different ordering guarantees.

**Replay** — everything from the requested `from_lsn` up to the WAL tail — is strictly ordered. The segment is walked record by record, so the client sees those events in the order the WAL holds them.

**The live tail** is ordered with detection. The shard WAL assigns an LSN to every record, including row writes that never publish an event, so the LSNs a subscriber sees are sparse: on receiving LSN 11, a client cannot tell whether 10 is a notification still in flight or a row write that will never arrive. Nothing on the source side can decide when such a gap closes, so the stream neither buffers nor reorders. An event arriving below the highest LSN already delivered terminates the subscription with `ERROR(Overloaded)` and the client resubscribes from a known LSN — the same contract a subscriber gets when it lags past the broadcast buffer.

Events carrying `lsn == 0` are bus-only. They have no WAL record, cannot be replayed, are exempt from the ordering check, and never move the subscription's resume point.

So the client sees:

- All events from the requested `from_lsn` onward.
- In WAL order (per shard) — through replay always, on the live tail or else an `ERROR(Overloaded)` that ends the stream rather than a silent reordering.
- At-least-once.

For a client that wants exactly-once: dedupe by LSN.

For cross-shard SUBSCRIBE: events from each shard arrive under that shard's own guarantee; cross-shard order isn't strict.

## 8. What a client actually observes

### encode then recall — sees it

```
r = brain.encode("hello world")   # returns on the durable ack
brain.recall("hello world")       # usually includes the memory
```

The memory's vector is in the index before `encode` returns. No wait, no flag,
nothing lost.

Whether that first recall *returns* it is a ranking outcome, and the measured
answer is **47 of 57**: the memory's lexical entry may not have group-committed
yet, and the lane's arrival shifts the fusion. A loop that must see its own write
on the first try does not exist — it retries the recall, or it waits for the
write's stages.

What the second call also does *not* yet see is the memory's **derived** state:
the entities extracted from it, or the `SimilarTo` and `FollowedBy` edges to
its neighbours. A recall that depends on those follows the
write's `StageCompleted` events rather than retrying blindly.

### link then plan — may not see it yet

```
brain.link(A, B, Caused)
brain.plan(start, goal)           # may traverse the pre-edge graph
```

`LINK` is durable on return, and the edge row is committed; what lags is the graph retriever's view of it. Use the edge feed (`EdgeAdded`) if the next step depends on the edge being traversable.

### forget then recall — does not see it

```
brain.forget(memory_id)
brain.recall("...")               # excludes the forgotten memory
```

`FORGET` marks the id in the index's tombstone set synchronously, so the very next search filters it. The cascade that tears down the memory's graph rows is asynchronous, so a statement sourced from it may linger for one worker cycle.

## 9. The "wait for my write" pattern

There is no consistency flag to add, because the thing worth waiting for is a named stage, not a generic watermark. Two supported shapes:

```
# Take the whole derivation timeline in the response.
r = brain.encode(text, wait="derived")
r.trace.stages   # per-stage status, latency and artifacts

# Or stay non-blocking and watch it land.
r = brain.encode(text)                      # wait: ack, the default
brain.subscribe(filter={"memory_ids": [r.memory_id]})
#   → StageCompleted(AutoEdge) / (TemporalEdge) / (Extractor)
```

`wait: derived` is bounded by the shard's trace drain window, so a stalled worker cannot hang the call; a straggler is reported as `Timeout` and still lands in `MEMORY_INSPECT` later.

## 10. Idempotency, not re-reads

A client confirming its own write does not need to read at all: `ENCODE` and `FORGET` are idempotent on `request_id`, and the response carries `memory_id` and `lsn`. Re-issuing the same request returns the same answer rather than writing twice.

## 11. Per-request choice

A RECALL carrying `txn_id` includes that transaction's pending writes.

## 12. The "no global timestamps" rule

Brain doesn't have a global timestamp service. Per-shard timestamps come from the local clock; clocks across shards may differ by milliseconds.

For cross-shard ordering questions ("did A on shard X happen before B on shard Y?"), Brain doesn't have a definitive answer. Within a shard, LSN order is the authority.

## 13. The "monotonic" property

For an agent on a single shard:

- The caller's writes are seen in order.
- The caller's reads see a monotonically-advancing view.

In particular: a recall that sees memory X means future recalls will also see X (until X is forgotten).

This is **monotonic reads** for a single client on a single shard. For multi-client or multi-shard, weaker.

## 14. The "session consistency" question

Some systems offer "session consistency" — within a connection, reads always see that connection's own writes.

Brain's index membership is unconditional, and it is the same for every reader,
not just the writing connection: the insert happens before the ack, so there is
no window in which a committed memory is absent from the index. Nothing about
the connection has to carry consistency state, because there is no weaker mode
to upgrade from — and no stronger one either, since the writing connection gets
exactly what everyone else gets.

What a per-connection flag could not give the writer is the thing that actually
varies: whether the first recall *ranks* the new memory into the answer (§8). That
depends on the lexical lane's group commit, which is a shard-wide cadence, not a
per-connection property.

What a connection does **not** automatically see is the derived state of its own write. That is a property of the derivation being asynchronous, not of session scoping, and a per-connection flag could not change it.

## 15. What else propagates asynchronously

There is **no HNSW publication step and no publication interval** — the insert is
on the write path, before the ack (§1). What does propagate behind the request:

- **The lexical index entry**, on the group commit of §3. This is the one that affects whether a read returns a fresh memory.
- **Salience updates.** Decay and access boosts are the `Decay` and `AccessBoost` workers' business, applied on their own cycle. A `MemoryResult` carries both `salience` and `salience_initial`, so a reader can see how much decay has been applied rather than guess whether a cycle has run.
- **Denormalised counters.** `edges_out_count` / `edges_in_count` can drift from the edge tables after a crash; the `CounterReconcile` worker brings them back.

None of these affect correctness — each is recomputable — and none of them is
something a read can wait for.

Planner shard statistics are not on this list: no worker collects them, and the planner runs on the all-zero
`ShardStats::default()` ([cost estimation §10](../12_query_optimizer/03_cost_estimation.md#10-statistics-maintenance)).

## 16. What "eventual" is bounded by

Each eventual thing has its own bound, and none of them is a shard-wide
publication interval:

- **Lexical index entry**: whichever of `[index] tantivy_commit_n` (256 writes) or `tantivy_commit_ms` (1 s) trips first — so at most about a second on an idle shard, sooner under load.
- **Auto-edge / temporal-edge stages**: the worker's next cycle, about 100 ms.
- **Extractor stage**: the worker's next cycle (about 1 s) plus LLM latency, which is the dominant term — see the derivation throughput note in [15. Background workers](../15_background_workers/06_typed_graph_workers.md).
- **HNSW rebuild**: minutes on a large shard, and the old graph serves throughout — `POST /v1/rebuild-ann` blocks for the whole rebuild and swaps when it is done.

So eventual does not mean "could be hours", except for extraction on a slow or
rate-limited provider, where it can.

During recovery it stretches: a shard replays its WAL into the metadata store
before it accepts traffic, and `/readyz` answers no until it has. There is no
partially-ready state in which reads see a stale view — the shard is either
serving or it is not.

## 17. The "consistency cost" guidance

For workloads that don't need read-your-writes:

- Nothing to configure: the memory is searchable on ack.

For workloads where the client immediately checks its own write:

- Prefer not to check at all: `ENCODE` is idempotent on `request_id` and its response already carries `memory_id`, `lsn` and `kind` (§10).
- If you do read, treat a first-call miss as a ranking outcome, not a lost write (§8), and either retry or wait for the stages.
- If the check depends on extraction or edges, subscribe to that write's `StageCompleted` events instead of re-reading.

For workloads that are mostly reads with rare writes:

- Nothing changes. There is no per-read wait to avoid.

## 18. The "SUBSCRIBE" alternative

For applications that need to react to writes — and in particular to the *derived* state of a write, which a read cannot wait for — SUBSCRIBE is the right tool. It is push-based and it names which stage completed, so a consumer reacts to the thing it actually depends on rather than to a timer.

A common architecture:

- Writes happen.
- A SUBSCRIBE consumer mirrors the state to a downstream system.
- The downstream system has the up-to-date view.

This avoids the read-after-write coordination — the consumer is always near-real-time.

## 19. The cross-space consistency

Operations across spaces are not expressible; a space is a hard wall. Brain doesn't coordinate.

For applications that need cross-space coordination, layer logic on top: an external coordination mechanism (a queue, a lock service) ensures order.

## 20. Stronger consistency modes

Brain offers no snapshot isolation, no linearizable cross-shard reads and no
tracked happens-before, and needs none. Within a space — which is one shard —
writes are ordered and immediately visible, and the only genuinely
asynchronous state announces its own completion. Across shards, reads are
rank-merged, which has no ordering semantics to strengthen.
