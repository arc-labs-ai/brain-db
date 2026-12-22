# 15.02 Memory Maintenance Workers

The three workers that keep memory salience, consolidation, and the HNSW index healthy: decay, consolidation, and HNSW maintenance.

## Decay Worker

The decay worker applies time-based salience decay to memories. It also handles access-boost (memories accessed recently get a salience bump).

### 1. Why decay

Salience represents how important / relevant a memory is. Without decay, every memory keeps its initial salience forever; the system can't distinguish "still useful" from "long-forgotten".

Decay over time:
- Episodic memories lose salience faster (half-life: 30 days).
- Semantic memories lose salience slower (half-life: 365 days).
- Consolidated memories: 90-day half-life.

**Decay erases nothing.** It writes one number on a metadata row and clamps it at `SALIENCE_FLOOR = 0.05`; a memory that has decayed to the floor stays there, readable and recallable, indefinitely. No salience threshold makes a memory a deletion candidate, and no worker removes a memory.

Removal is always explicit. A client calls `forget`, which tombstones the memory; after the grace window the slot reclamation worker deletes the row and retires the slot id. A memory at salience 0.05 and a memory at salience 1.0 are equally permanent until someone forgets one.

### 2. The decay formula

For a memory with initial salience `s_0`, age `t` (in days), and half-life `h`:

```
salience(t) = s_0 × 2^(-t / h)
```

After one half-life, salience is `s_0 / 2`. After two, `s_0 / 4`. And so on.

Plus access boost: each access multiplies salience by `1 + boost`, capped at 1.0:

```
salience_after_access = min(1.0, salience × 1.1)    // 10% boost
```

The boost decays with the rest of the salience.

### 3. The cycle

Every hour (configurable), the decay worker:

1. Reads the memories table in batches.
2. For each memory, computes the new salience.
3. Writes back the updated salience.

The cycle is incremental: each cycle processes a batch (default 10,000 memories). Large shards take multiple cycles to process all memories; the worker resumes from where it left off.

### 4. The batch processing

```rust
async fn decay_cycle(state: &ShardState) -> Result<()> {
    let now = Timestamp::now();
    let mut last_processed = state.decay_cursor.load();

    let mut batch = Vec::new();
    let rtxn = state.metadata.begin_read()?;
    let memories = rtxn.open_table(MEMORIES)?;
    
    for entry in memories.range_after(&last_processed)? {
        if batch.len() >= 10_000 { break; }
        let (id, m) = entry?;
        let new_salience = compute_decay(&m, now);
        if new_salience != m.salience {
            batch.push((id, new_salience));
        }
    }
    drop(rtxn);

    if !batch.is_empty() {
        let mut wtxn = state.metadata.begin_write()?;
        let mut memories = wtxn.open_table(MEMORIES)?;
        for (id, new_salience) in &batch {
            let mut m = memories.get(id)?.unwrap();
            m.salience = *new_salience;
            memories.insert(id, &m)?;
        }
        wtxn.commit()?;
    }

    state.decay_cursor.store(last_scanned.unwrap_or(last_processed));
    Ok(())
}
```

The cursor lets multiple cycles cover all memories. It advances to the last id **scanned**, not the last id written — see §5.

### 5. The cursor

The decay worker tracks an in-process cursor:

```
cursor at start: None — scan from the beginning of MEMORIES_TABLE.
cursor after one cycle: the last id the cycle *scanned*.
cursor at the end of a full pass: back to None.
```

**The cursor advances to the last scanned id, not the last updated one.** This is load-bearing against the minor-change filter of §6: a run of rows whose salience barely moved produces no writes, and a cursor keyed on the last *write* would not advance past them. The scan would restart on the same prefix every cycle and the rest of the table would never be reached.

The cursor is in-process and lost on restart. That is safe because decay is idempotent (§2 recomputes from immutable fields), so a restart merely re-scans from the top.

A full pass takes (total memories / batch size) cycles — at the 10 000-row batch and hourly tick, a million memories is 100 cycles.

### 6. The "minor changes" optimization

If a memory's computed new salience is very close to its current salience (delta < 0.001), the worker skips the write:

```rust
if (new_salience - m.salience).abs() < 0.001 {
    continue;    // Not worth a write
}
```

This avoids many tiny writes that don't meaningfully change anything.

### 7. The access-boost worker

A separate worker (running every 10 seconds) handles access boosts:

```
1. Drain a buffer of recently-accessed MemoryIds.
2. For each, increment salience by 10% (capped at 1.0).
3. Write back in a single transaction.
```

The buffer is filled by request handlers (RECALL adds the returned memories' IDs).

### 8. The combination of decay and boost

A memory's final salience is:
- Initial salience (set at ENCODE).
- Modified by decay (continuous, applied each decay cycle).
- Modified by access boosts (applied each time the memory is returned in a RECALL).

Both workers can update the same memory. The decay worker reads-then-writes; if a boost happened in between, the decay worker may overwrite it. The two workers' cycles don't coordinate explicitly.

In practice:
- Boost cycle is faster (10s vs 1h).
- Boosts happen per access; decay applies less frequently.
- Net effect: boosts are visible quickly, then slowly decay.

If a memory is boosted just before a decay cycle, the boost is captured. If it's boosted after a decay cycle's read, the boost is overwritten. A subsequent boost cycle re-applies it.

This is acceptable: salience isn't precise; small inaccuracies are fine.

### 9. The salience floor

`decayed_salience` clamps its result at `SALIENCE_FLOOR = 0.05`, with one refinement: a memory created *below* the floor is left where it is rather than raised to it, so the effective floor is `min(0.05, salience_initial)`.

Nothing happens at the floor. There is no auto-forget, no eviction threshold, and no configuration that turns decay into deletion. The floor exists so a very old memory keeps a non-zero score that still participates in ranking.

### 10. Decay constants

The half-lives are **compiled in**, one per `MemoryKind`:

```rust
EPISODIC_HALF_LIFE_DAYS     = 30.0
SEMANTIC_HALF_LIFE_DAYS     = 365.0
CONSOLIDATED_HALF_LIFE_DAYS = 90.0
```

There is no config section for them. An operator can change the decay worker's **cadence** (`[workers] decay_interval_sec`) and nothing else about its arithmetic; the config uses `deny_unknown_fields`, so inventing a key for a half-life fails boot rather than being ignored.

Per-kind half-lives as an operator knob is a design goal, not a shipped feature.

### 11. The "no decay" option

There is no config key that disables the worker. An operator who wants salience frozen pauses it at runtime:

```
POST /v1/workers/decay/stop
```

The worker stays registered and listed; its loop keeps ticking but never calls `run_cycle`. `start` resumes it. The system continues to work either way — salience simply stops moving, and because the formula is a closed form over immutable fields, resuming re-converges on the first cycle rather than replaying the missed ones.

### 12. The cost of decay

A cycle reads up to `batch_size` rows in one read transaction and applies the deltas in one write transaction. The per-memory cost is a float computation and, when the delta clears §6's filter, one row rewrite.

No figure here has been measured. `max_runtime` (5 s) is the only bound that is enforced, and it ends a cycle between rows rather than predicting one.

### 13. The worker as a "soft real-time" task

The decay worker is soft-real-time: missing a cycle is fine. Missing several cycles delays decay slightly but doesn't cause incorrectness.

Operators can tolerate the worker being temporarily paused (e.g., during heavy write load).

### 14. Long-term memories

For very old memories, decay has compounded. A memory with initial salience 1.0, one year old, before the floor is applied:

- Episodic (30-day half-life): `2^(-12.2)` ≈ 0.0002 — **clamped to the 0.05 floor**.
- Semantic (365-day half-life): ≈ 0.5.
- Consolidated (90-day half-life): ≈ 0.06.

Episodic memories therefore reach the floor in a little under five months and sit there. They are not fading toward removal; they are resting at the floor, as recallable as on the day they were written.

For a workload that wants age to stop mattering, write Semantic memories or pause the worker (§11).

### 15. The decay vs RECALL interaction

RECALL doesn't filter by salience by default — even low-salience memories are returned if their similarity is high.

A `min_salience` filter slot exists on the subscribe path's filter type but is reserved and never populated, so no recall or subscription filters on salience today. Salience reaches ranking through scoring, not through a predicate.

Exposing it as a recall filter is a design goal, not a shipped feature.

### 16. The salience boost in RECALL

When a memory is returned in a RECALL response, it's added to the access-boost buffer. The next cycle of the access-boost worker applies the boost.

So accessed memories slowly become more salient. Unaccessed memories slowly become less salient. This is the "use it or lose it" pattern.

### 17. Rich-get-richer effects

A memory that ranks well is returned more often → boosted more often → ranks better. This positive feedback can entrench certain memories.

The boost is bounded above by `MAX_SALIENCE = 1.0`, which caps how far the feedback can run, and the boost factor is a code constant (`DEFAULT_BOOST_FACTOR = 0.10`) with an override on the worker's builder that the shard does not call. There is no configuration surface for it.

## Consolidation Worker

The consolidation worker clusters related Episodic memories and encodes each cluster's summary as a Consolidated memory.

**It is a no-op in the shipped image, and this section describes a worker that does not run in a default deployment.** The summarization seam's substrate default reports `enabled() == false`; `config/docker.toml` sets `[summarizer] backend = "disabled"`; and having a backend at all requires building with `--features summarizer-llm` or `summarizer-ollama`. A default deployment produces **no** `Consolidated` memory, ever. Everything below applies only once a model-backed `Summarizer` is injected.

### 18. The cognitive metaphor

Human memory has a similar process: short-term experiences (episodic) are gradually consolidated into long-term knowledge (semantic). The implementation doesn't claim to model this faithfully — but the abstraction is useful.

In the system:
- Many small Episodic memories accumulate.
- Periodically, clusters of related memories are identified.
- A summary (a Consolidated memory) is generated that captures the cluster.
- The original Episodic memories remain (linked to the consolidated via DERIVED_FROM edges).

### 19. Why consolidate

Without consolidation:
- The space's memory is a flat collection of episodic events.
- RECALL returns relevant episodes one at a time.
- The agent has to re-aggregate insights itself.

With consolidation:
- Higher-level summaries are first-class memories.
- RECALL can return the consolidated memory plus its sources.
- The agent gets pre-aggregated session.

### 20. The cycle

Every 5 minutes (`[workers] consolidation_interval_sec`):

0. Check `Summarizer::enabled()`. When it is false — the default — return immediately, before any clustering. A deployment without consolidation does no scanning work rather than discovering the absence one `summarize` call in.
1. Scan `MEMORIES_TABLE` and bucket candidates by the full `(namespace, space, session)` tuple.
2. Within each bucket, find clusters of memories that warrant consolidation.
3. For each cluster, ask the `Summarizer` for a summary, billing the call to that bucket's namespace.
4. Encode the summary as a Consolidated memory.
5. Add `DerivedFrom` edges to the source memories and stamp each source's `consolidated_at_unix_nanos`.

Step 1's bucket key is the whole tuple, not the session alone: a `SessionId` is unique only within a `(namespace, space)`, two spaces can both carry `SessionId(1)`, and `SessionId(0)` is the shared default every session-less encode uses. Bucketing on the session alone would cluster and summarize two tenants' memories into one row.

### 21. Cluster identification

A cluster is a group of memories that:

- Share a `(namespace, space, session)` bucket.
- Are `Episodic` — `Semantic` and `Consolidated` rows are never candidates.
- Are not tombstoned, and not already stamped `consolidated_at_unix_nanos`.
- Were created within `DEFAULT_RECENCY_WINDOW` (24 h).
- Are similar in vector space: `DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD = 0.6` cosine.

The algorithm is **single-linkage over cosine similarity** (`cluster_by_similarity`), dropping any group below `DEFAULT_MIN_CLUSTER_SIZE = 5`. Each surviving cluster is consolidated independently. All three constants are compiled in; there is no `[workers.consolidation]` section and the only operator knob is the cadence.

Clustering needs vectors, so it is not metadata-only. Each candidate's write-time vector is resolved by id from the **live redb artifact store** — the authoritative in-run vector source. The memory-mapped arena is not used here: it contains metadata only, with no embedding region. A candidate whose stored vector cannot be read (stale, tombstoned, hard-forgotten, never produced) is dropped fail-soft rather than mis-clustered.

### 22. No threshold trigger

The worker runs on its timer and nothing else. There is no episodic-count threshold that schedules a cycle early, and no event that wakes the worker. A large session waits for the next tick like any other.

Accelerating a bucket that has grown fast is a design goal, not a shipped feature; an operator who wants a cycle now uses `POST /v1/workers/consolidation/run-now`.

### 23. The summarization

Generating the summary requires an LLM. Brain doesn't ship with an LLM; it integrates with an external service:

```rust
pub trait Summarizer: Send + Sync + 'static {
    /// Whether this deployment has a summarization backend at all. The
    /// worker checks this once per cycle and skips the whole pass when it
    /// is false, so a deployment without consolidation does no clustering
    /// work rather than discovering the absence one `summarize` call in.
    fn enabled(&self) -> bool;

    /// Summarize `memories`, billing the call to `namespace`. The
    /// namespace is required rather than inferred.
    fn summarize<'a>(
        &'a self,
        namespace: &'a str,
        memories: &'a [&'a str],
    ) -> Pin<Box<dyn Future<Output = Result<String, SummarizerError>> + 'a>>;
}
```

The substrate default implementation reports `enabled() == false` and returns `SummarizerError::Disabled`, so consolidation is a no-op until a model-backed implementation is injected.

Configuration selects a backend, not a credential: the LLM backend resolves per namespace like every other model-backed stage, so a consolidation run is paid for by the tenant whose memories it consolidates. A consumer that cannot name a namespace cannot make the call, and the worker clusters strictly within one `(namespace, space, session)` so every call has exactly one owner. Llama, GPT, or any specific model are not bundled — the integration is pluggable.

For deployments without an LLM, consolidation is disabled. The system works fine without it; clients just don't get Consolidated memories.

### 24. The summarization prompt

The prompt belongs to the `Summarizer` implementation, not to Brain: the trait takes a namespace and a slice of memory texts and returns a string. **There is no prompt configuration key.** `[summarizer]` exposes `backend`, `request_timeout_sec`, `max_summary_chars`, `temperature`, `ollama_base` and `ollama_model` — and nothing else.

An operator who wants a different prompt supplies a different `Summarizer`.

### 25. The encoded consolidated memory

After summarization:

1. The summary text is encoded as a new memory (kind = `Consolidated`).
2. `DerivedFrom` edges are created from the new memory to each source memory.
3. Each source memory's `consolidated_at_unix_nanos` is stamped.

Steps 1–2 commit together; **step 3 is a follow-up write transaction**, so the three are not one atomic unit. Restart-safety comes from a deterministic `RequestId` derived from the sorted set of source ids instead: a retry after a partial crash replays the same encode, the writer's idempotency row returns the same memory id rather than writing a second summary, and the source stamp is set-once so re-stamping is a no-op. No duplicate `Consolidated` memory can be produced.

Making all three one transaction is a design goal, not shipped.

### 26. The Consolidated memory's properties

A Consolidated memory:

- Has its own `MemoryId`.
- Has its own vector (from embedding the summary text).
- Has `DerivedFrom` edges to all source memories.
- Carries the latest said-at (`source_context.created_at`) among its sources as its own `created_at`, in a source context holding only that time. When no source states a said-at it has none, and its relative times resolve against its own recorded ingestion time.
- Starts at `DEFAULT_INITIAL_SALIENCE = 0.7`, with a 90-day half-life — slower decay than Episodic.
- Is searchable like any other memory.

Sources are still searchable too. RECALL returns a Consolidated only as a stand-in for its sources: it ranks no higher than the strongest of its sources among the recall's candidates, keeps its own score when none of its sources is a candidate, and is withheld when every one of them already ranks ahead of it; the trace names it in `filter_chain.dropped_by_summary` ([`03_read_pipeline.md`](../05_operations/03_read_pipeline.md)).

A Consolidated memory is derived like any other memory: detection, composition, admission, entity grounding and HyPE questions run on its text, with its inherited said-at (else its ingestion time) as the reference time.

### 27. The cost

Per cluster the work is: a similarity pass over the bucket's vectors, one provider round-trip, one embed, and one write. The provider round-trip dominates by orders of magnitude.

No figure has been measured. `max_runtime` (10 s per cycle) and `batch_size` (100) are the enforced bounds, and `[summarizer] request_timeout_sec` bounds one call.

### 28. The "skip" cases

The scan skips a memory that is outside the recency window, tombstoned, already stamped `consolidated_at_unix_nanos`, not `Episodic`, or whose vector cannot be read. After clustering, a group smaller than `DEFAULT_MIN_CLUSTER_SIZE` is dropped.

Those are all the skips. There is no near-duplicate test and no coherence test — the similarity threshold is the only shape criterion, and it has one direction.

A group dropped for size may be revisited on a later cycle while its members are still inside the 24-hour window; once they age out, they are never candidates again, because the scan is bounded by recency rather than by consolidation state.

### 29. The "consolidation of consolidations"

**Consolidation does not recurse.** The candidate scan admits `Episodic` rows only, so a `Consolidated` memory is never clustered and no second-order summary is ever produced. There is no recursion depth to cap, because there is no recursion.

Consolidating consolidations is a design goal, not shipped.

### 30. The "session boundary"

Consolidation respects the whole `(namespace, space, session)` boundary, not the session alone:
- Memories from different namespaces, different spaces, or different sessions are never clustered together.
- Each bucket's consolidation is independent, and each `summarize` call has exactly one owning namespace to bill.

The namespace is part of the key because the session is not tenant-unique (§20).

### 31. The "active" filter

Only active (non-tombstoned) memories are consolidated. Tombstoned memories are skipped — they're going away anyway.

If a source memory is FORGOTTEN after its Consolidated derivation:
- The DERIVED_FROM edge points to a tombstoned source.
- The Consolidated memory still exists.
- Eventually, the maintenance worker cleans up the orphaned edge.

The Consolidated memory's text doesn't change — it summarizes what was true at consolidation time.

### 32. No approval workflow

There is no draft mode and no per-session approval setting. A summary the worker produces is encoded as a memory in the same pass; nothing holds it for review.

Human-in-the-loop consolidation is a design goal, not shipped. A deployment that needs it leaves the summarizer disabled — the default — and drives summarization from the client side.

### 33. The disabled state

With no summarization backend, the worker is a no-op: `Summarizer::enabled()` reports false, the cycle returns before any clustering, and the substrate default's `SummarizerError::Disabled` ends any pass that does reach a `summarize` call. A backend that is present but failing is narrower — that one cluster is skipped and the pass continues (see [`./05_failure_modes.md`](./05_failure_modes.md) §6).

The system works fine either way. Just no Consolidated memories.

### 34. The consolidation latency vs freshness trade-off

- More frequent consolidation: more LLM calls, fresher summaries.
- Less frequent: fewer LLM calls, staler summaries (memories that should be consolidated wait).

Operators tune the interval based on:
- LLM cost.
- Workload write rate.
- Acceptable consolidation lag.

### 35. The "quality" question

Auto-generated summary quality depends on the LLM. Brain doesn't validate quality — that's the LLM's job.

If summaries are poor (bad LLM, bad prompt), consolidation can produce noise. Operators may disable consolidation until the quality is acceptable.

For high-quality summaries, the value-add is significant: the agent gets pre-aggregated session.

## HNSW Maintenance Worker

The index maintenance worker monitors index quality and rebuilds when needed. The mechanism is described in [09.03 HNSW Lifecycle](../09_indexing/03_hnsw_lifecycle.md); this section describes the worker side.

### 36. The cycle

Every 5 minutes (`[workers] hnsw_maintenance_interval_sec`), the worker:

1. Reads the index's own counters: `len()` and `tombstone_count()`, and derives `tombstone_ratio`.
2. Evaluates `decide_action(stats, thresholds)`:
   - `None`: no work needed.
   - `ScheduleRebuildSoon`: records that a rebuild is due, and does nothing else.
   - `FullRebuild`: rebuilds now.
3. On `FullRebuild`, asks the injected `RebuildSource` for a `(MemoryId, vector)` snapshot and publishes a new generation.

**`ScheduleRebuildSoon` reclaims nothing.** It traces the decision and returns; there is no deferred queue and no later window that picks it up. A workload sitting in the band between the schedule and full-rebuild thresholds is checked every five minutes and rebuilt never — the interval controls how often the index is *checked*, not how often it is reclaimed.

### 37. Decision criteria (recap)

```rust
fn decide_action(stats: IndexStats, t: RebuildThresholds) -> Action {
    if stats.tombstone_ratio > t.tombstone_full_rebuild {   // 0.30
        return Action::FullRebuild;
    }
    if stats.recall_estimate < t.recall_full_rebuild {      // 0.90
        return Action::FullRebuild;
    }
    if stats.tombstone_ratio > t.tombstone_schedule         // 0.15
        || stats.recall_estimate < t.recall_schedule {      // 0.93
        return Action::ScheduleRebuildSoon;
    }
    Action::None
}
```

The function is pure and unit-tested on all four branches. `RebuildThresholds` has a builder (`with_thresholds`) that **the server never calls**, and there is no `[hnsw]` key for any of the four — so the defaults above are the only values a deployment can have, and the tombstone ratio is in practice the only input that varies (§38).

They are conservative: most shards never trigger a rebuild.

### 38. There is no recall estimation

`IndexStats.recall_estimate` is stamped **`1.0` on every cycle**. Query-sample logging does not exist: nothing records recent queries, nothing re-runs them at a wider `ef`, and nothing compares the two result sets.

The consequence is that both recall branches of §37 are unreachable. `recall_full_rebuild` (0.90) and `recall_schedule` (0.93) are never crossed, and the worker's decision is a function of `tombstone_ratio` alone. The branches exist, and are tested as pure functions, so that wiring the estimate later is a change to one assignment.

Sampled recall estimation is a design goal, not shipped. Treat the recall thresholds as reserved.

### 39. The rebuild process

When a rebuild is decided:

A rebuild sources its vectors from a pluggable `RebuildSource`, and **which source is injected depends on the lifecycle phase**:

| Phase | Source | Why |
|---|---|---|
| Boot recovery | `ArenaRebuildSource` | right after WAL replay the arena *is* the image of every durable memory, so it is authoritative here |
| Runtime — this worker, and `POST /v1/rebuild-ann` | `RedbRebuildSource` | redb holds the durable write-time vector for the complete live set |

**A runtime rebuild must read redb, not the arena.** Both boot and runtime rebuilds resolve sealed vectors from redb. The arena contains 64-byte slot metadata and cannot supply an embedding.

The worker then folds the index's pending buffer into the snapshot and publishes both in one step:

```rust
let flush = index.flush_with_rebuild(|pending_snapshot| {
    let mut combined = snapshot_vectors;                  // from RedbRebuildSource
    for entry in pending_snapshot {
        if entry.tombstoned { continue; }
        // a pending entry shadows a snapshot entry for the same id:
        // the latest vector wins
        upsert(&mut combined, entry.memory_id, entry.vector);
    }
    rebuild_impl(params, combined)
})?;
```

`flush_with_rebuild` atomically swaps the new main in and drains the pending buffer, so no write that landed while the snapshot was being taken is lost. It reports the generation it published, which is how the worker knows its rebuild landed.

### 40. The atomic swap

The swap is a single ArcSwap operation. After the swap:
- New queries see the rebuilt index.
- In-flight queries (using the old index) continue and complete.
- The old index is freed when no readers reference it.

### 41. Memory during rebuild

During rebuild, two HNSW indexes are in memory:
- The active one (still serving queries).
- The new one being built.

**Nothing bounds this.** There is no memory cap on a rebuild, no configuration key for one, and no abort path that fires on memory pressure — a rebuild that does not fit fails the way any allocation failure fails. Sizing the shard for the peak rather than the steady state is the operator's job; see [14.05 Concurrency Failure Modes](../14_concurrency/05_failure_modes.md) §10.

A rebuild memory ceiling is a design goal, not shipped.

### 42. How mid-rebuild writes are not lost

Between starting the rebuild and finishing, new encodes happen. They are not in the redb snapshot the rebuild started from.

**There is no WAL catch-up phase.** Nothing replays records from a build-start LSN; no LSN is even captured. What covers the window is the pending buffer: a write's HNSW insert lands in `pending` synchronously before the ack, and `flush_with_rebuild` folds `pending` into the snapshot inside the same publish (§39), with a pending entry shadowing a snapshot entry for the same id so the newer vector wins.

The effect is the same and the mechanism is smaller — the index's own two-tier structure already holds exactly the set a catch-up would have had to reconstruct.

### 43. The "swap" timing

The swap is a single atomic operation:

```rust
state.hnsw.store(Arc::new(new_index));
```

After this, all new queries use the new index. The pre-swap state is captured by readers' Arc references; their queries complete on the old index, then drop it.

The swap moment is microseconds. Tail latency around the swap may have a brief spike (Arc deallocation), but typically negligible.

### 44. Rebuild duration

The design targets below are **targets, not measurements** — no rebuild has been timed at any of these sizes:

| Memory count | Rebuild duration (target) |
|---|---|
| 100K | ~1 sec |
| 1M | ~10 sec |
| 10M | ~2 min |
| 100M | ~30 min |

The rebuild is **not parallel**. It is one `rebuild_impl` call inside the flush closure, on the shard's single executor, in the worker's task queue. `max_runtime` for this worker is 60 s — the largest of any worker — and it bounds the cycle, not the single `rebuild_impl` unit inside it.

Parallelising the build phase is a design goal, not shipped.

### 45. The "rebuild while running" guarantee

During rebuild:
- Reads continue at full performance against the published generation, merged with the pending tier as usual.
- Writes continue, and their HNSW inserts land in the **pending buffer** — the published generation is immutable and is never applied to. `flush_with_rebuild` folds pending into the new generation at publish time (§42).
- The new index is built in the worker's task queue, which has a minority share of the executor.

Request latencies are not affected by correctness coupling. They are affected by resource sharing: the rebuild is on the same executor, so it competes for CPU under its 250-share allowance, and both graphs are resident for the window.

### 46. The cost

A rebuild costs CPU proportional to the live set, one extra copy of the graph in memory, and a full read of the live set's vectors **from redb** (not the arena — §39).

None of these has been measured. What is structural: the cost is bounded by the live set, it is paid in the worker lane rather than the request lane, and it is paid rarely, because only a tombstone ratio above 0.30 triggers it.

### 47. Monitoring rebuild progress

What an operator can see today is the index's shape and the worker's liveness:

- `brain_hnsw_node_count{shard}` — total entries, tombstones included.
- `brain_hnsw_tombstone_count{shard}` — the numerator of the ratio §37 decides on.
- `brain_hnsw_tombstone_ratio{shard}` — the one input that actually drives the decision.
- `brain_worker_cycles_total{shard,worker="hnsw_maintenance"}` and the rest of the `brain_worker_*` family — that the worker is running at all, and how long its cycles take.
- `brain_worker_processed_total{shard,worker="hnsw_maintenance"}` — `1` for a cycle that rebuilt, `0` for one that decided `None` or `ScheduleRebuildSoon`. This is the only counter that distinguishes a rebuild from a no-op cycle.

The `brain_hnsw_rebuild_*` family — progress percentage, estimated remaining, last duration — is a **deferred** metric family. It does not exist, and neither does `brain_hnsw_recall_estimate`, for the reason in §38. Both are design goals.

A rebuild in progress is therefore visible as a long `brain_worker_cycle_duration_ms` on this worker, not as a dedicated gauge.

### 48. The "manual rebuild" override

`POST /v1/rebuild-ann?shard=N` triggers an immediate rebuild, bypassing the threshold-based scheduling. Use cases:

- After a known degradation event (mass deletion).
- Before a benchmark.
- For debugging.

The operation is async; returns immediately, rebuild runs in the background.

### 49. The "no rebuild" option

There is no `enabled` key for this worker. An operator who needs rebuilds held off pauses it at runtime with `POST /v1/workers/hnsw_maintenance/stop`, and resumes with `start`.

While it is paused:
- Tombstoned nodes accumulate in the published graph. They are filtered at search time, so results stay correct, but every search pays to visit and discard them.
- Nothing else degrades: a tombstoned node is never visited by a reader as freed memory, and the pending tier still answers for recent writes.
- `POST /v1/rebuild-ann` still forces a rebuild on demand.

### 50. The "rebuild backlog"

If the workload generates tombstones faster than rebuilds can remove them, warnings are logged. The cycle of "rebuild → fill with tombstones → trigger another rebuild" can dominate background work.

Operators address this by:
- Reducing tombstone generation rate (less FORGET).
- Increasing parallelism on rebuilds.
- Splitting the shard.

### 51. The interaction with snapshots

A snapshot (`POST /v1/snapshots`, or the snapshot worker's hourly tick) persists the memory HNSW graph with `SharedHnsw::save_snapshot`.

**The two are not serialized, and do not need to be.** `save_snapshot` takes an `ArcSwap` load of the published main — no writer locking — so it captures whichever generation was current when it loaded, and that generation is immutable for as long as it holds the `Arc`. A rebuild publishing concurrently produces a new generation that the in-flight snapshot simply does not see; the next snapshot gets it. Neither waits on the other.

An empty main is skipped silently: `hnsw_rs`'s dump errors on an empty graph, and an empty snapshot has no value over the boot-time rebuild fallback.

### 52. The post-rebuild verification

**There is no post-rebuild verification and no revert path.** The worker traces the stats, the new generation number and the count of entries flushed, and returns. Nothing compares the new node count against redb's active-memory count, nothing re-runs sampled queries, and there is no configuration under which the old index is restored — the previous generation is dropped as soon as its last reader lets go.

A rebuild that produced a wrong graph would be a bug visible in recall, not in a worker alert. Post-rebuild verification is a design goal, not shipped.

---

*Continue to [`03_substrate_sweepers.md`](03_substrate_sweepers.md) for the substrate cleanup workers.*
