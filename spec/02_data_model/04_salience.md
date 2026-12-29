# 02.04 Salience

**Salience** is a single number in [0, 1] representing how important a memory is. It is a ranking signal and a decay target: it contributes to `RECALL` ordering, it rises when a memory is read, and it falls with age at a kind-dependent rate. This file specifies the model: the initial value, the access boost, the decay curve, and the floor.

**Salience never removes anything.** It has no threshold at which a memory becomes a candidate for automatic removal. Decay clamps at a floor and erases nothing; removal is always explicit (`FORGET`), and the only automatic step after that is reclamation once the tombstone grace window passes.

## 1. The role of salience

Salience answers: "of two memories that match this query equally well by similarity, which is the more important?".

Without a salience signal, ranking is purely similarity-based, which is a thin signal. A user's casual mention of a date five years ago has the same similarity to "do you remember that date?" as their wedding date — but the wedding date should rank higher.

Salience captures that "should rank higher". Two things move it — how often the memory is read, and how old it is for its kind — and it acts as a ranking tiebreaker rather than a primary signal.

## 2. The two stored numbers

Every memory row carries two salience fields, and the distinction is what makes the model restart-safe:

- **`salience_initial`** — the value stamped at encode. Immutable for the memory's life.
- **`salience`** — the current value, rewritten by the boost and decay workers.

Decay is a **closed form over the immutable pair** `(salience_initial, created_at)`, not an accumulated subtraction. That is what lets it be recomputed from scratch every cycle: the decay worker is idempotent and a lost cursor costs nothing. The boost is the one genuinely accumulating term, and it re-asserts itself on the next boost cycle.

## 3. Initial salience

On the text `ENCODE` path, initial salience is a **flat constant: 0.5**. There is no hint field, no surprise term, no kind weight and no configurable weighting — `Salience::default()` is 0.5 and `ENCODE` stamps it unconditionally.

The one path that lets a caller choose is `ENCODE_VECTOR_DIRECT`, whose `salience_hint` is validated to `[0, 1]` and stored verbatim as `salience_initial`. A caller that has already embedded its content may therefore set the starting value; a caller sending text may not.

There is **no surprise score.** No centroid of recent vectors is computed, at encode time or anywhere else, and no novelty signal feeds salience.

Kind does not affect the starting value either. It affects only the decay half-life (§5.1). An episodic and a semantic memory encoded in the same second start at the same 0.5 and diverge only as they age.

## 4. Access-based boost

A `RECALL` that returns a memory pushes its id into the shard's access buffer. The access-boost worker drains that buffer on its cycle (default 10 s) and applies a **multiplicative** bump:

```
salience' = min( salience * (1 + boost_factor),  1.0 )
```

`boost_factor` defaults to **0.10** — ten percent per cycle in which the memory was read, not per individual read: a memory read many times inside one cycle is boosted once. Memories already at the 1.0 cap are skipped, as are rows that have disappeared between the enqueue and the drain (a `FORGET`/`RECALL` race).

Because the bump is multiplicative and capped, a low-salience memory gains more absolute salience per cycle than one near the cap, and the sequence converges on 1.0 rather than reaching it in a fixed number of steps. Setting `boost_factor` to `0.0` disables the boost without flipping the worker off.

### 4.1 Why boost on read

The reasoning: memories that get recalled often are useful; they should rank higher in future queries; making them harder to forget over time.

This is *use-it-or-lose-it* dynamics: memories that prove their relevance gain salience, while memories that are never queried decay.

### 4.2 Asynchrony

Access boosts are applied asynchronously. A `RECALL` returns its result immediately; the id is pushed into a per-shard buffer and the salience update lands on the worker's next cycle.

Synchronous updates would tie every read to a write. The cost of deferring is a window in which the read has happened and the salience has not yet moved, bounded by the worker's cycle interval — a default of 10 s, not milliseconds. Nothing correctness-bearing reads salience inside that window.

If the buffer is full the enqueue is dropped with a warning: a boost is a ranking nudge, and losing one is never allowed to fail a read.

## 5. Decay

Salience decays exponentially with the memory's **age**, drawing from the [Ebbinghaus forgetting curve](https://en.wikipedia.org/wiki/Forgetting_curve). The form is closed and reads only immutable fields:

```
salience(M, t) = max( salience_initial(M) * 2^( -age(M, t) / half_life(kind(M)) ),
                      floor(M) )
```

Where:

- `age(M, t) = t - created_at(M)`, saturating at zero.
- `half_life(kind)` is the per-kind half-life (§5.1).
- `floor(M) = min(salience_floor, salience_initial(M))` — the floor is the resting point, but a memory created below it is left where it is rather than raised to it.

Because the inputs are `salience_initial`, `created_at` and `kind` — none of which a later write changes — the result does not depend on when, or how often, decay ran before. Each cycle recomputes the same answer for the same clock, which is what makes the worker idempotent and restart-safe. There is no "last decayed at" timestamp, and no accumulated decay term to drift.

### 5.1 Per-memory decay rate

The decay rate is **kind-dependent**:

| Kind | Half-life (default) |
|---|---|
| Episodic | 30 days |
| Semantic | 365 days |
| Consolidated | 90 days |

Half-life is a real half-life: at `age = half_life` the closed form returns exactly half of `salience_initial`.

These defaults match a rough cognitive intuition — recent events fade quickly, durable knowledge fades slowly, learned patterns somewhere in between. They are compiled-in constants, not configuration: there is no `[...]` TOML key for a half-life, and changing one is a code change. What an operator *can* tune is the decay worker's cadence (`[workers] decay_interval_sec`, default 3600) and its batch size, neither of which changes the curve.

### 5.2 When decay is applied

Decay is applied **only by the decay worker**, on its own cadence (default once an hour). There is no lazy decay on read: a `RECALL` does not recompute or persist a candidate's salience, so between cycles a row's stored `salience` lags its closed-form value by at most one interval.

Each cycle snapshots up to `batch_size` memories above an in-process cursor under one read transaction, then applies the deltas under one write transaction. Rows whose recomputed salience differs from the stored value by less than 0.001 are skipped, to avoid dirtying redb pages for nothing — and the cursor advances to the last *scanned* id rather than the last *updated* one, so that filter cannot stall progress. The cursor is in-process and resets to the start of the table after a full pass; losing it on restart is harmless because the closed form is idempotent. See [15. Background Workers](../15_background_workers/00_purpose.md) §Decay.

### 5.3 The decay floor

Decay never lowers salience below `salience_floor` (default: 0.05). A memory at the floor stays there indefinitely.

There is **no eviction threshold and no eviction path**. Salience has no value at which anything is removed, by the consolidation worker or by any other. The floor is not a staging area for deletion — it is the resting point, and the only ways a memory leaves are an explicit `FORGET` and the reclamation that follows its grace window.

## 6. Recency boost

There is a recency signal, and it is **not** a salience term. It is applied to the fused retrieval score, never to salience, and it is gated.

```
recency_boost(M) = temporal_weight * (1 / (k + 1)) * 0.5^( age / 90 days )
```

Where:

- `age = reference_time - event_time`, with `event_time` the client-supplied `occurred_at` falling back to `created_at`. A future-dated event saturates at full freshness.
- `reference_time` is the query's `as_of` anchor when it has one, otherwise wall-clock now.
- `temporal_weight` is the reserved `temporal` per-retriever weight, default 0.5.
- `k` is the same smoothing constant the fusion pass used — the adaptive value for RRF, not the plan's nominal one, so the term stays on the scale of the retriever contributions it tie-breaks against.
- The half-life is 90 days, sized for "recent means weeks-to-months".

The magnitude is deliberate: one top-ranked retriever contributes `w / (k + 1)` to the fused score, so at the default weight a brand-new memory earns at most half of one top-rank vote. It breaks ties; it never overrides relevance.

**It only fires when the query carries a temporal signal** — a temporal expression or explicit time filter that produced a temporal pushdown, or an `as_of` anchor. Applying it unconditionally would quietly penalise timeless facts ("what's my wife's name"). It is folded in after the filter chain and before rerank, so a fresh hit both enters the rerank window and carries its recency into the rerank blend. Memory hits only: statements and relations carry their own bi-temporal validity, handled by the filter chain.

Nothing persists it, and there is no `effective_salience` anywhere in the engine. Ranking reads the fused score; `salience` is the stored number.

## 7. Confidence vs salience

A common confusion: confidence and salience are different things.

- **Salience** is intrinsic to the memory: how important is M, regardless of any specific query?
- **Confidence** is per-query: given this query, how confident is Brain that M is the right match?

Confidence is computed at query time from the retrieval scores. Calibrating it against ground-truth labels is a quality **target** ([01.05 Hardware and Capacity Targets](../01_architecture/05_hardware_and_targets.md) §4.2), not a measured property of the shipped engine. See [05. Operations](../05_operations/00_purpose.md) §RECALL for the computation.

A high-salience memory may have low confidence for a specific query (it's important but unrelated); a low-salience memory may have high confidence (it's clearly the most relevant of its peers).

## 8. The boundary cases

### 8.1 Salience clamping

If the formula produces a value > 1, it's clamped to 1. If < 0 (unusual but possible with negative hint), clamped to 0.

### 8.2 Salience persistence

Persistent salience is updated on:

- Encode (the initial value, written to both `salience_initial` and `salience`).
- A boost cycle in which the memory was read.
- A decay cycle, when the recomputed value differs by at least 0.001.

Persistent salience is NOT updated on:

- A `RECALL` itself — the read enqueues, it does not write.
- The recency boost, which never touches salience at all.
- A `RECALL` that returned nothing; no memory was accessed.

### 8.3 Concurrent access

If two `RECALL` operations both access the same memory in parallel, both salience boosts are applied (atomically, via the writer queue). The order of application doesn't matter — the formula is order-independent in expectation.

### 8.4 A long gap is not an edge case

If the decay worker has not visited a memory for a long time, the next visit writes the same value it would have written had it visited every hour in between — the closed form depends on age, not on visit history. A long gap therefore produces one large *write*, never a different *answer*. There is no drift to accumulate and no catch-up pass to run.

## 9. What is tunable

Most of the salience model is compiled in. What a deployment can change:

| Knob | Where | Default |
|---|---|---|
| Decay cadence | `[workers] decay_interval_sec` | 3600 |
| Boost cadence and batch | `[workers.access_boost]`-shaped worker config | 10 s |
| Boost factor | worker construction (`with_boost_factor`); `0.0` disables | 0.10 |
| Starting value, on the direct-vector path only | `ENCODE_VECTOR_DIRECT.salience_hint` | — |

The half-lives, the floor, the minimum write delta and the recency half-life are constants in the source. Changing one is a code change, not a configuration change, and a reader should not look for a TOML key that would do it.

## 10. Summary

Salience is a single number in [0, 1] per memory. It starts at a flat 0.5 (or at the caller's hint on the direct-vector path), rises ten percent per cycle in which the memory was read, and falls as a closed-form half-life curve over the memory's age at a rate set by its kind. It rests at a floor of 0.05 and goes no lower. A separate, gated recency term nudges the fused retrieval score for time-sensitive queries without touching the stored number. Nothing in the model removes a memory.

