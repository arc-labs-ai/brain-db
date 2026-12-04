# 15. Background Workers

> **TL;DR.** Per-shard async tasks that maintain state outside the request path. `WorkerKind` has **exactly 32** variants in four families: substrate maintenance (decay, access boost, consolidation, HNSW maintenance, space graph warming, idempotency cleanup, slot reclamation, WAL retention, edge scrub, counter reconciliation, embedder-cache eviction, snapshot — twelve), **write derivation** (auto-edge, temporal-edge, extractor, causal-edge — four), typed-graph maintenance (statement embed, forget cascade, schema migration, supersession sweeper, confidence sweep, ambiguity resolver, entity GC, entity collection, predicate GC, statement reclaim, stale-extraction detector — eleven), and operator-triggered plus housekeeping (backfill, audit-log sweeper, LLM-cache sweeper, frame reclamation, residency — five). HyPE runs inside the extractor worker's cycle. Entity GC, predicate GC, statement reclaim, the supersession sweeper and residency are off by default. Bounded queues that drop on overflow and record it, cooperative yielding, idempotent on restart. Workers run in a task queue of their own with a minority share of the shard's executor, so they are scheduled behind request work.
>
> **No worker removes a memory.** Nothing in the engine evicts: decay only lowers a salience number and clamps at a floor, and consolidation only skips rows already tombstoned. Removal is always explicit — `forget` tombstones, slot reclamation retires the slot after the grace window, and slot ids are retired rather than recycled.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Engine implementers; operators |
| Voice | Third-person factual + RFC2119 normative |
| Depends on | [08. Storage](../08_storage/00_purpose.md), [09. Indexing](../09_indexing/00_purpose.md), [10. Metadata + Graph Store](../10_metadata/00_purpose.md), [14. Concurrency](../14_concurrency/00_purpose.md) |
| Referenced by | [17. Observability](../17_observability/00_purpose.md) |

## What this spec defines

Brain's background work — the periodic tasks that maintain state, decay, consolidate, and clean up. These run alongside the request-handling pipeline but at lower priority.

### The worker roster

**Substrate maintenance**

| Worker | Role |
|---|---|
| Decay | applies time-based decay to memory salience |
| Access boost | applies salience boost from recent accesses |
| Consolidation | clusters recent Episodic memories in one `(namespace, space, session)` and encodes each cluster's summary as a Consolidated memory. **A no-op in the shipped image** — see below |
| HNSW maintenance | folds the pending buffer into the main graph; rebuilds when tombstone ratio degrades it |
| Space graph warming | builds requested per-space HNSW graphs |
| Idempotency cleanup | prunes expired idempotency records |
| Slot reclamation | retires a tombstoned memory's slot after the grace window: deletes the metadata row, its adjacent edges, its text and its write-artifact bundle, and records the slot's next version so the id is never reissued |
| WAL retention | deletes WAL segments older than the checkpoint |
| Edge scrub | removes orphan edges |
| Counter reconciliation | recomputes the denormalized space / session counts from authoritative data |
| Embedder cache eviction | age-prunes the embedder's cue cache. The cache seam is wired to a disabled source, so the worker ticks and prunes nothing |
| Snapshot | hourly snapshot of the memory HNSW graph, which bounds the next restart's WAL replay. On by default |

**Consolidation never fires in a default deployment.** The worker reaches its model through a `Summarizer` seam whose substrate default reports `enabled() == false`; `config/docker.toml` sets `[summarizer] backend = "disabled"`, and a backend at all requires a build with `--features summarizer-llm` or `summarizer-ollama`. A default deployment therefore never produces a `Consolidated` memory. The worker checks the seam once per cycle and returns before clustering.

**Write derivation** — these run after each `ENCODE` and are what `pending_stages` on the encode response refers to. Four of the rows below are `StageKind`s and emit `StageCompleted`: auto-edge (0), temporal-edge (1), extractor (2) and HyPE (3). **Causal-edge is a worker but not a `StageKind`** — it runs downstream of the extractor's commit rather than off the encode directly, and emits no stage event. The post-ack pipeline has eight stations, split by the WAL-fsync barrier.

| Worker | Role |
|---|---|
| Auto-edge | HNSW k-NN of the new vector → `SimilarTo` edges |
| Temporal-edge | per-space timeline walk → `FollowedBy` edges, weighted by the gap, within a session |
| Extractor | the three-tier pipeline (pattern → classifier → LLM) → entities / statements / relations / mention edges |
| HyPE | hypothetical questions generated, embedded locally, inserted into the HyPE HNSW |
| Causal-edge | extractor-produced causal statements → memory→memory `Caused` edges; no-ops where the predicate whitelist resolves empty |

**Typed-graph maintenance**

| Worker | Role |
|---|---|
| Statement embed | drains the statement embed queue into the statement HNSW — without it that corpus stays empty and statement retrieval degenerates to BM25 + graph |
| FORGET cascade | tears down a tombstoned memory's backing graph rows |
| Schema migration | re-validates and migrates rows after a schema change |
| Supersession sweeper *(off by default)* | settles supersession chains |
| Confidence sweep | re-aggregates stored statement confidence (noisy-OR with kind decay) so aged evidence stops over-ranking |
| Ambiguity resolver | re-checks `[0.7, 0.78)`-band merge proposals as the entity index grows; promotes, rejects, or expires them |
| Entity GC *(off by default)* | tombstones entities past their grace window that nothing live references |
| Entity collection | collects expired archived entity data and runs the erasure collection pass |
| Predicate GC *(off by default)* | reclaims coined (`ImplicitFromWrite`) predicates no live statement references |
| Statement reclaim *(off by default)* | physically deletes retracted statement rows after the grace window |
| Stale-extraction detector | flags extractions left incomplete |

**Operator-triggered and housekeeping:** backfill (§"Backfill runs"), audit-log sweeper, LLM-cache sweeper, frame reclamation, residency *(off by default)*.

There are no separate "entity resolver" or "tantivy indexer" workers: resolution happens inside the extractor's own pipeline, and text indexing is a dispatcher on the write path rather than a scheduled worker.

This document specifies Brain's background workers — the asynchronous tasks that maintain state without being directly triggered by client requests.

## What this document covers

- The architecture of the worker infrastructure.
- Each worker's role, scheduling, and behavior.
- Failure handling in workers.
- The interaction between workers and the request-handling pipeline.

## What this document does not cover

- **The data the workers operate on.** Defined in [02. Data Model](../02_data_model/00_purpose.md) and [08. Storage](../08_storage/00_purpose.md) / [10. Metadata + Graph Store](../10_metadata/00_purpose.md).
- **The concurrency rules workers follow.** Defined in [14. Concurrency](../14_concurrency/00_purpose.md).
- **The metrics workers expose.** Defined in [17. Observability](../17_observability/00_purpose.md).

## 1. Why background workers

Some maintenance can't (or shouldn't) happen in the request path:

- **Decay** of salience: doesn't make sense to do on every read. Periodic batch update is right.
- **Consolidation** of memories: an aggregate operation that calls a model per cluster; can't block client requests.
- **HNSW rebuild**: rebuilding a whole index is seconds of work at scale (a design target, never measured); must run async.
- **Idempotency pruning**: a TTL-driven cleanup; doesn't need to happen on every write.

Background workers handle these.

## 2. The worker model

Each worker is a long-running async task on the shard's Glommio executor. It:

- Wakes up periodically (or on a trigger).
- Does its work.
- Sleeps until the next cycle.

```rust
async fn worker_loop(state: Arc<ShardState>) {
    let interval = Duration::from_secs(60);
    loop {
        if let Err(e) = do_one_cycle(&state).await {
            log::warn!("Worker error: {:?}", e);
        }
        sleep(interval).await;
    }
}
```

## 3. Per-shard workers

**Every worker is per-shard.** Each shard owns one `WorkerScheduler` and one instance of each worker kind, living on that shard's single Glommio executor, and operating only on that shard's data. There is no server-global worker and no cross-shard scheduling.

## 4. Worker priority

Workers run behind request handlers, and the mechanism is a task queue rather than a per-task priority — Glommio exposes no per-task priority. `WorkerConfig` has no priority field.

`WorkerScheduler` creates one queue on its first `register` and spawns every worker into it:

```rust
create_task_queue(Shares::Static(250), Latency::NotImportant, "brain-workers")
```

250 shares against the default queue's 1000, where the default queue is the one serving incoming requests. Under contention workers get roughly a fifth of the lane; with the request path idle they get all of it, because shares only bind when something else wants to run. There are exactly these two queues per shard — no medium tier and no third lane.

A shard cannot be split across threads to widen this: `OpsContext` is `!Send` by design, so a worker and the requests it competes with necessarily share one executor. Priority is the only lever that exists here.

## 5. Worker resource limits

Workers consume CPU, disk I/O and — during an HNSW rebuild — enough memory to hold both the old and the new index.

Two soft caps bound a cycle, and they are the only caps: `batch_size` (units of work) and `max_runtime` (wall-clock), both checked **between** units of work. Whichever trips first ends the cycle; the worker sleeps its interval and continues next tick. Neither can interrupt a single unit, which is why the extractor's classifier forward pass is offloaded to Glommio's blocking pool rather than capped.

There is **no CPU budget and no memory cap**. Nothing samples CPU, no worker reduces its batch because the shard is busy, and no rebuild is refused on a memory ceiling. The share split of §4 is the whole of the automatic response to load.

## 6. The "idle" state

When a worker has no work, it sleeps. Wake-ups are timer-based (most common) or event-based (e.g., post-write triggers a deferred consolidation check).

Eleven of the maintenance cadences are settable from `[workers]`, and the derivation and typed-graph workers each have their own section; everything else is a property of the build. See [`01_worker_architecture.md`](01_worker_architecture.md) §16 for the exact surface — the config uses `deny_unknown_fields`, so a key that is not there fails boot.

## 7. Worker observability

Each registered worker exposes the same series, labelled `shard` and `worker`:

```
brain_worker_cycles_total
brain_worker_processed_total
brain_worker_errors_total
brain_worker_panics_total
brain_worker_last_run_unixtime
brain_worker_pending_work
brain_worker_cycle_duration_ms
```

`brain_worker_panics_total` is deliberately separate from `brain_worker_errors_total`: a cycle's panic is caught, counted in both, logged, and the loop survives to the next tick, so a panicking worker must not hide among ordinary error cycles.

These appear on Brain's metrics endpoint. `GET /v1/workers` lists every registered worker with its live state.

## 8. The work-coalescing pattern

Where possible, workers coalesce work:

- The decay worker processes thousands of memories in a single transaction.
- The idempotency sweep processes thousands of expired entries in one batch.

Per-record overhead is amortized; the worker is more efficient.

## 9. The sequencing

Workers are independent. Two workers may run concurrently (on different sub-tasks). They don't coordinate among themselves; the underlying storage's transactions handle isolation.

For workers that conflict (e.g., decay and consolidation both update the same memories), the storage layer's transactions serialize them. Conflicts are rare in practice.

## 10. Recovery after restart

After a Brain restart:

- Workers start fresh.
- They immediately begin their first cycle (or after a brief delay for stagger).
- Any in-progress state from before the crash is lost; the worker re-discovers what to do.

This is OK because workers are idempotent: running the decay worker a second time on the same memory just produces the same result.

## 11. The "no work to do" case

When Brain is empty (no memories), workers don't do much:
- Decay: scans the empty memories table, finds nothing.
- Consolidation: same.
- index maintenance: HNSW is empty.

These all complete quickly with low overhead.

## 12. The "very busy" case

When Brain is under heavy load:
- Workers are scheduled less, because the share split binds.
- Their cycles may extend, and a cycle that reaches `max_runtime` ends early and resumes next tick.

**No worker sheds work.** Nothing samples load and no worker shrinks its batch in response to it; the share split and `max_runtime` are the whole mechanism, and an operator can pause a worker outright. Brain prioritizes serving client requests over keeping workers fully on schedule.

## 13. Worker correctness expectations

Workers should:
- Be **safe to interrupt** at any point (no half-done state corruption).
- Be **idempotent** (running a cycle twice produces the same end state).
- Be **incremental** (large work can be broken into smaller pieces).
- **Yield** generously (per [14.04 Cooperative Yielding](../14_concurrency/04_yields.md)).

## 14. Per-worker chapters

Workers are documented across these files:

- [Worker architecture: registry, scheduling, config surface](01_worker_architecture.md)
- [Memory maintenance: decay, access boost, consolidation, HNSW maintenance](02_memory_maintenance.md)
- [Substrate sweepers: idempotency cleanup, slot reclamation, WAL retention](03_substrate_sweepers.md)
- [Misc workers: edge scrub, counter reconciliation, embedder cache, snapshot](04_misc_workers.md)
- [Typed-graph workers: extractor pipeline, text indexers, the periodic sweepers, the state-carrying workers, entity GC](06_typed_graph_workers.md)
- [Worker failure modes](05_failure_modes.md)

## 15. Typed-graph workers

Every shard runs these — declaring a schema widens the vocabulary they may
write, it does not bring them into existence. They share Brain's worker
scheduling discipline: cooperative yielding, bounded queues with explicit
overflow handling, a per-shard executor with no cross-shard scheduling, and a
shared I/O budget no single worker can monopolize.

### 15.1. Worker inventory

| Worker | Trigger | Backpressure |
|---|---|---|
| **Extractor worker** (pattern → classifier → LLM, with resolution inline) | on ENCODE | bounded queue (1024), drops on overflow with a metric |
| **HyPE** | on ENCODE | shares the extractor worker's cycle and its namespace's LLM credential |
| **Auto-edge** | on ENCODE | bounded queue (1024), drops with a metric |
| **Temporal-edge** | on ENCODE | bounded queue (1024), drops with a metric |
| **Causal-edge** | on extractor commit | bounded queue (1024), drops with a metric |
| **Statement embed** | the durable per-shard `STATEMENT_EMBED_QUEUE` redb table | the queue is a redb table, so it survives restart rather than overflowing |
| **FORGET cascade** | on memory tombstone | none (rare events) |
| **Supersession sweeper** | periodic (daily; off by default, and a zero retention sweeps nothing even when on) | none |
| **Confidence sweep** | periodic (1 h) | none |
| **LLM cache sweeper** | periodic (1 h) | none |
| **Schema migration** | on schema update | none |
| **Entity GC** | periodic (daily; off by default) | none |
| **Predicate GC** | periodic (daily; off by default) | none |
| **Statement reclaim** | periodic (daily; off by default) | none |
| **Ambiguity resolver** | periodic (1 h) | none |
| **Audit log sweeper** | periodic (daily) | none |
| **Stale-extraction detector** | periodic (hourly) | none |

**There is no separate entity-resolver, entity-embedding or tantivy-indexer worker.** Resolution runs inside the extractor's own pipeline, against the resolver gauntlet; entity vectors are written by the same path that creates the entity; and text indexing is a dispatcher on the write path with its own group-commit cadence (`tantivy_commit_n` / `tantivy_commit_ms`), not a scheduled worker. Entity merge is a synchronous admin operation, not a worker at all.

The **drop counters are the ones that matter**. An enqueue dropped because a channel was full means the write succeeded and its derivation silently did not happen — `brain_*_drops_total` should be flat at zero. The `*_skipped_total` counters are the benign counterpart (an enqueue that legitimately produced no edge) and carry a `reason` label.

Detailed mechanics:

- The **extractor pipeline**, the **statement embed worker**, and the **state-carrying workers** (backfill, FORGET cascade, schema migration) are documented in [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md).
- The **periodic typed-graph sweepers** (supersession sweeper, audit log sweeper, LLM cache sweeper, stale-extraction detector, entity GC, confidence sweep) are documented in [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md) under "Sweeper workers". [`./03_substrate_sweepers.md`](./03_substrate_sweepers.md) covers the three *substrate* sweepers — idempotency cleanup, slot reclamation and WAL retention.
- The **ambiguity resolver** is specified with the resolver it serves, in [`../11_extractors/03_resolver.md`](../11_extractors/03_resolver.md); its cadence and knobs are in [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md) §"Sweeper configuration summary".

### 15.2. Pattern extractor

```rust
fn run_pattern_extractor(memory: &Memory, ext: &PatternExtractor) -> Vec<ExtractedItem> {
    let mut out = Vec::new();
    for pattern in &ext.patterns {
        for capture in pattern.find_iter(&memory.text) {
            let candidate = capture.text();
            let resolved = resolve_entity(candidate, &memory.text_context(capture), ext.target_type, &ext.resolver_config);
            out.push(ExtractedItem { ... });
        }
    }
    out
}
```

Runs in the per-shard extractor worker (pattern is the first tier the worker runs), not inline in ENCODE. Cost: tens of µs per memory.

### 15.3. Statement embedding worker

Statements created or updated by an extractor are enqueued onto the per-shard **`STATEMENT_EMBED_QUEUE` redb table** — a durable queue, not a channel, which is why it cannot overflow and survives a restart with its backlog intact. Each cycle the worker drains up to `batch_size` (256) pending rows, embeds each statement's `subject + predicate + object` text through the shared BGE dispatcher the encode path also uses, and inserts the resulting 384-dimension vector into the per-shard **statement HNSW** (parameters in [`../09_indexing/01_hnsw_basics.md`](../09_indexing/01_hnsw_basics.md)). The cycle ticks every second; `max_runtime` caps it at five.

The worker stamps `embedded_at_unix_nanos` on each statement row and removes the queue row, so a re-scan after restart skips already-embedded statements.

Without this worker the statement HNSW stays empty and the SemanticRetriever's statement-corpus mode returns no candidates — retrieval degrades to BM25 + graph only. Populating it is what makes the typed graph pull its weight in RECALL.

### 15.4. Classifier extractor

```rust
fn run_classifier_extractor(memory: &Memory, ext: &ClassifierExtractor) -> Vec<ExtractedItem> {
    let features = ext.feature_extractor.extract(memory);
    let prediction = ext.model.predict(&features);
    if prediction.confidence >= ext.threshold {
        let item = decode_prediction(prediction, ext.target);
        vec![item]
    } else {
        vec![]
    }
}
```

Runs in the extractor worker after the pattern tier. Latency: 1-10 ms per memory. Batched across memories in one backbone forward pass.

### 15.5. LLM extractor

```rust
async fn run_llm_extractor(memory: &Memory, ext: &LLMExtractor) -> Vec<ExtractedItem> {
    let input_hash = blake3(&memory.text);
    let cache_key = (input_hash, ext.id, ext.version, ext.model);
    
    // Cache check
    if let Some(cached) = llm_cache.get(&cache_key)? {
        return parse_extraction(&cached, ext);
    }
    
    // Projected spend — observed, never a gate. BYOK: the tenant's own
    // key is tracked, not rationed.
    tracing::debug!(estimate_micro_usd = pricing.estimate_request_micro_usd(&req));
    
    // LLM call. The response is priced from the provider's reported token
    // usage before anything checks whether it carried usable content, so a
    // billed-but-empty reply still records its cost.
    let response = ext.model.call(&compose_prompt(ext, memory)).await?;
    spend.record(response.cost_micro_usd);
    
    // Schema validation
    let parsed = match validate(&response, &ext.schema) {
        Ok(p) => p,
        Err(e) => {
            // Single retry with error in prompt
            let response2 = ext.model.call(&retry_prompt(ext, memory, &e)).await?;
            validate(&response2, &ext.schema).ok()?
        }
    };
    
    // Cache and decode
    llm_cache.put(&cache_key, &response, ext.cache_ttl)?;
    decode_extraction(parsed, ext)
}
```

Runs in background queue. Latency: 100ms to 10s per memory. Throughput is constrained by external LLM API or local model.

Cost accounting: Brain is BYOK, so spend is tracked and never rationed. There is no per-extractor cap and no global daily cap — nothing can refuse a call on cost. Each call's actual cost is priced from the provider's reported token usage at per-model nano-USD-per-token rates and recorded durably: on the memory's audit row for the extraction tiers, in the `llm_spend` ledger keyed `(namespace, stage)` for HyPE generation, the HyPE refresh sweep and entity disambiguation. A projected figure is logged before each call as an observation only. See [`../11_extractors/01_extractor_tiers.md`](../11_extractors/01_extractor_tiers.md) §22.

Schema validation is strict: malformed outputs are retried once, then dropped. A reply the provider stopped at `max_tokens` is not retried — the prompt is unchanged, so the second call would stop at the same ceiling — and fails once naming the ceiling.

Failures are retried under a bounded, widening budget rather than at the cycle rate, and a memory that exhausts it is abandoned with a durable terminal audit row. See [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md) §"Bounded extraction retries".

### 15.6. Worker queue semantics

The derivation workers are each fed by a bounded `flume` channel from the writer's post-commit step, with `channel_capacity` (default 1 024) per worker. There is no policy enum to choose from — the behaviour on a full channel is fixed per queue, and there are only two:

- **Drop and record.** Auto-edge, temporal-edge, causal-edge and the extractor. The enqueue is non-blocking: a full channel discards the item, bumps `brain_<worker>_drops_total` and logs at warn. The write itself never fails, so the memory is committed and its derivation silently did not happen. **Any nonzero drop counter is signal loss**, and the recovery path is `POST /v1/extract/backfill`.
- **Backpressure.** The memory and statement text indexers await a slot instead of dropping, because lexical recall is a correctness property: a memory present in redb but absent from tantivy would give clients incomplete results with no audit trail. The post-commit step waits; the ack is delayed by the wait.

The statement-embed queue is neither, because it is a redb table rather than a channel: it has no capacity to exceed.

An operator facing a drop counter that is not flat lowers the work (tighter extractor `trigger` conditions), raises that worker's `channel_capacity`, or adds shards.

### 15.7. Idempotency reminders

Everything that produces persistent state must be idempotent on its inputs — the registered workers, and the two text-indexer drain tasks alongside them:

- Pattern extractor: deterministic by regex over text.
- Classifier: deterministic by pinned model + features.
- LLM extractor: deterministic via cache; a cache miss leaves room for drift.
- Statement embedder: deterministic by text → embedding model, and gated on `embedded_at_unix_nanos` so a restart skips what is already embedded.
- Text indexers: `delete_term` then `add_document`, so a replay overwrites a document with the same content.
- Decay: recomputed from immutable `salience_initial` and `created_at_unix_nanos`, so it converges rather than compounding.

Idempotency is enforced by checking existence or staleness before writing. A re-run that produces identical output is a no-op write.

This is what makes the in-process cursors safe. Decay, counter reconciliation, edge scrub and the confidence sweep all lose their cursor on restart and re-scan from the top; the cost is a repeated scan, not a wrong result.

### 15.8. Scheduling priorities and budgets

There are two lanes, not four, and no lane carries a percentage budget:

| Task queue | Shares | Latency class | Contents |
|---|---|---|---|
| default | 1 000 | latency-sensitive | Connection handlers, request dispatch, the write path, both text indexers |
| `brain-workers` | 250 | `Latency::NotImportant` | Every registered worker — derivation, extraction, maintenance, sweepers |

Glommio splits CPU between *queues* by share, so every worker competes with every other worker inside one lane; there is no per-worker or per-family allocation and no preemption. Under contention the worker lane gets roughly a fifth; with the request path idle it gets all of it. Within the lane, each worker's own channel is FIFO.

Neither the shares nor the lane membership is configurable.

### 15.9. Observability

Per-worker metrics, labelled `shard` and `worker` — §7 lists the family in full:
- `brain_worker_cycles_total` / `brain_worker_processed_total` — cycles run and units of work done.
- `brain_worker_pending_work` — gauge of what the worker still has queued.
- `brain_worker_errors_total` / `brain_worker_panics_total` — failed cycles, and the subset that panicked.
- `brain_worker_cycle_duration_ms` / `brain_worker_last_run_unixtime` — per-cycle cost and liveness.

Each derivation worker additionally exports its own `brain_<worker>_drops_total`, `_cycle_duration_seconds` and work counters.

Per-extractor metrics (in addition):
- `brain_extractor_tier_runs_total{shard, tier, status}` — per-tier outcome, `status` ∈ `{ran, skipped, failed}`.
- `brain_extractor_llm_micro_usd_spent_total{shard}` — LLM spend in dollar micro-units. A counter, not a budget.
- `brain_extractor_apply_dropped_total{shard, reason}` — items the apply pass could not persist, and memories the retry ladders abandoned.

The full family, with label values, is in [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md) §"Extractor observability".

### 15.10. Graceful shutdown

On shutdown:
1. The dispatcher stops accepting new work into the channels.
2. Workers drain pending work under a 30 s timeout.

That is all that ships. **Channel-held work that does not drain is lost**, and nothing writes a record of what was in flight; the only queue that survives a restart is the statement-embed queue, because it is a redb table rather than a channel. Writing audit stubs for the undrained remainder is specified and deferred — see [`./06_typed_graph_workers.md`](./06_typed_graph_workers.md) §"Graceful shutdown".

Durability of *completed* work is the WAL's job and is unaffected: every worker's output is committed transactionally or not at all, and every worker recomputes what it needs on the next cycle.

---

*Continue to [`01_worker_architecture.md`](01_worker_architecture.md) for the worker infrastructure.*
