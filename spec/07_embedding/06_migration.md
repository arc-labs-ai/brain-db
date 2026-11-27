# 07.06 Embedding Migration

The procedure for changing the embedding model on a running deployment.

> **Status: specified, not built.** Nothing in the engine performs an embedding
> migration. The four opcode numbers this section leans on —
> `ADMIN_MIGRATE_EMBEDDINGS` (`0x0064`), `ADMIN_ABORT_MIGRATION` (`0x006C`),
> `ADMIN_REGISTER_MODEL` (`0x006B`) and `ADMIN_RETIRE_FINGERPRINT` (`0x006D`) —
> are allocated in the wire table and have no implementation: the first is
> refused by the dispatcher along with the rest of the substrate admin range,
> and the other three have no request body and no dispatch arm at all. There is
> no admin route either.
>
> **Refusal is built; conversion is not.** A shard's arena holds one
> embedding-model fingerprint, and both the write path and the semantic read
> path refuse any other ([`05_fingerprinting.md`](05_fingerprinting.md) §6). So
> a model swap on a populated deployment is visible immediately — named
> refusals and an `ERROR` at spawn — rather than as quietly degraded recall.
> What is missing is the way *through*: nothing re-embeds the existing corpus,
> so the only paths are to restore the original model or to re-ingest into a
> fresh data set.
>
> **Every configuration key, table column, error name and flag named below is
> part of the design and does not exist.** `[migration]` is not a config
> section; writing one is a boot failure, because the config is
> `deny_unknown_fields`.
>
> Read this file as the design for that work, and as the reason a model swap on
> a populated deployment is currently a re-ingest rather than a migration. Each
> section below describes intended behaviour, not current behaviour.

## 1. Why migrations happen

Operators change the embedding model when:

- A better model is released, or the configured endpoint starts serving one.
- The deployment's needs change (multilingual, domain-specific).
- A bug is discovered in the current model (poor performance on specific input types).

Migrations are infrequent but consequential. The procedure protects against data loss and minimizes downtime.

## 2. The migration model

Conceptually, migration is:

1. Load the new model alongside the old.
2. For each memory, re-embed its text with the new model.
3. Update the memory's vector and fingerprint.
4. Atomically swap the active model.

In practice, this is more careful — Brain stays available throughout, and the migration is resumable.

## 3. Pre-migration checks

Before starting a migration, the operator verifies:

- **Disk space** — re-embedding produces new vectors; if the new model has higher dimensionality, additional storage is needed. What an operator sizes against today is `brain_arena_capacity_bytes`, `brain_arena_used_bytes` and `brain_wal_size_bytes` on `GET /metrics`; no surface projects the figure for a migration that cannot run.
- **Model compatibility** — the width the new model answers in. The engine's width is `brain_core::VECTOR_DIM` = 1024, and it is a constant rather than a default: the dispatcher asserts it on every row, the arena header records it and refuses an arena that disagrees, `[embedder] dimensions` is refused at load for any other value, and it fixes the 4096 plaintext bytes of a sealed redb embedding. Arena slots remain 64 metadata bytes. A model that answers natively at 1024 lanes, or one that truncates to 1024 on request, is in-width; anything else is the §5 case. A width change requires migrating stored vector payloads and compatibility assertions, including the arena header; it does not change arena slot geometry. The loader accepts version 1 and the build's exact dimension, with no backward reader or migration path. §5 is the design for that; it is the heavier half of an operation that does not exist.

  **The engine's width has moved before.** A deployment holding data at an earlier width cannot read its arena at 1024: the loader refuses it with `BadVectorDim`, naming both. That is not the migration below, which re-embeds a corpus the engine can still open; it is a re-ingest into a fresh data set.
- **Backup** — a snapshot taken before migration ensures the old state is recoverable. Always recommended.

## 4. Same-dim migration

If the new model answers at the engine's width (1024 lanes, natively or by truncation), migration is in-place:

1. **Phase 1: Setup.** Operator deploys the new model alongside the old. Both fingerprints are registered in Brain's fingerprint table — which would need a registration path: today the table is written only by WAL recovery, with an empty model name ([`05_fingerprinting.md`](05_fingerprinting.md) §8).
2. **Phase 2: Migration runs.** Background worker re-embeds memories one shard at a time, batch by batch.
3. **Phase 3: Cutover.** Once all memories are re-embedded, the operator updates configuration to use the new model as the active one. Old fingerprint is retired.
4. **Phase 4: Cleanup.** The old endpoint's declaration and its credential are removed, and its recorded reference set with them.

Throughout, Brain is queryable. Queries embed with whichever model is currently active. As migration proceeds, more memories match the active fingerprint; query coverage increases over time.

## 5. Different-dim migration

If the new model has a different output dimensionality, the arena's slot size must change. This is heavier:

1. **Phase 1: Setup.** Deploy new model. Allocate a new arena with the new slot size, alongside the existing one.
2. **Phase 2: Migration.** Background worker re-embeds each memory and writes the new vector to the new arena. The old arena and old vectors stay in place.
3. **Phase 3: Index rebuild.** New HNSW index is built against the new arena.
4. **Phase 4: Cutover.** Configuration is updated; new arena and index become active.
5. **Phase 5: Cleanup.** Old arena and index are deleted.

This is online — Brain is queryable throughout — but it requires roughly 2× disk space during the migration window.

## 6. The migration worker

A background worker performs the actual re-embedding:

```
loop {
    for memory in next_batch_of_unmigrated_memories(shard) {
        let text = read_memory_text(memory.id);
        let new_vector = new_embedding_model.embed(text);
        let new_vector_normalized = normalize(new_vector);

        write_to_new_arena(memory.id, new_vector_normalized);
        update_metadata(memory.id, new_fingerprint);
        atomically_publish_new_vector(memory.id);
    }
}
```

The worker:

- Processes memories in batches (typically 100–1000 at a time).
- Pauses periodically to let request-serving cores breathe.
- Logs progress and exposes it as a metric family.
- Is resumable — interruption doesn't lose progress (each memory's migration is atomic).

## 7. Rate limiting

The migration worker would need a rate limit, so that re-embedding does not take the shard's core away from request-serving. The design shape is a per-second embed budget:

```
# DESIGN ONLY — `[migration]` is not a config section and never has been.
# Writing it into a config file is a boot failure.
[migration]
embeddings_per_second = 100
```

The cost per embed is a round trip to the endpoint, which is a property of that endpoint and the path to it ([`02_inference_pipeline.md`](02_inference_pipeline.md) §18) — so the sizing figure has to be measured on the deployment rather than quoted here. A second cost the local arrangement did not have is the bill: a migration re-embeds the whole corpus, and every one of those embeds is charged.

What a rate limit would actually have to respect is the **endpoint's** limit, not a core's ([`04_batching_gpu.md`](04_batching_gpu.md) §8), which is the harder half: the engine gets no signal about that limit except a throttle on a request it already sent, and nothing in it paces itself today.

Two levers the shipped engine already has would do some of the work: the batch helper, which sends up to 32 texts in one request ([`04_batching_gpu.md`](04_batching_gpu.md) §4), and `max_concurrent_passes`, which bounds the round trips one shard holds open.

## 8. Atomic per-memory updates

Each memory's migration is atomic:

1. New vector written to a temporary location.
2. Metadata updated to point at the new location and update fingerprint.
3. Old vector freed (or marked for cleanup if same-arena migration).

The atomicity ensures that at any instant:

- A query against this memory sees either the old vector (with old fingerprint) or the new (with new fingerprint).
- Never sees a mismatched pair (old vector with new fingerprint, etc.).

The mechanism uses the same epoch-based publication as encode (see [14. Concurrency](../14_concurrency/00_purpose.md)).

## 9. Query behavior during migration

This section assumes a capability the engine does not have. Everything below depends on **cross-fingerprint exclusion**, and there is none ([`05_fingerprinting.md`](05_fingerprinting.md) §6): a query is compared against every candidate regardless of which model wrote it. A migration would have to ship the exclusion filter alongside the re-embedding pass, or the "partial coverage" it trades against would instead be cross-geometry noise.

Given the filter, a query embedded with the new (active) model:

- Matches memories with the new fingerprint.
- Does not match memories with the old fingerprint.

During migration, the matching subset grows as more memories are re-embedded. Query coverage might be 0% at the start, 50% at the midpoint, 100% at completion.

For operationally-sensitive deployments, two strategies:

### 9.1 Migrate before swapping

Run the migration while the old model is still active. The migration produces new-fingerprint vectors as a side effect, but queries continue to use the old model. Once migration is complete, the operator swaps the active model — at which point all memories already have the new fingerprint, and queries see 100% coverage immediately.

This is the recommended approach.

### 9.2 Tolerate partial coverage

For deployments where the migration window is brief and partial coverage is acceptable, just swap the model and let migration catch up. The first few minutes have reduced query results.

## 10. Failure handling

### 10.1 Crash during migration

The migration worker's progress is persisted (per-memory atomic updates plus a "migration cursor" in metadata). On restart, the worker resumes from the cursor.

Memories already migrated stay migrated; memories not yet processed are processed next.

### 10.2 The new endpoint cannot be reached

If the new endpoint refuses the credential, answers in the wrong width, or cannot be reached at all, migration aborts and reports the failure. Brain continues running against the current endpoint.

A migration also has to decide what a **mid-pass** fault means, which a load failure never raised: a throttle or an upstream fault partway through a corpus leaves the corpus half-migrated. The cursor of §10.1 is what a resumable pass would read, and nothing in the engine writes one.

### 10.3 Re-embedding fails for specific memories

If embedding a specific memory's text fails (e.g., the text is corrupted or contains characters the new model can't handle), the migration:

- Logs the failure with the memory ID.
- Marks the memory as deferred. This needs a flag bit on the memory row; the only spare one that names anything close is `STALE` (bit 3), which today nothing sets and one path clears.
- Continues with other memories.

After migration completes, deferred memories can be addressed individually (re-encoded by the agent, hard-deleted, or re-tried with operator intervention).

### 10.4 Disk full during different-dim migration

A different-dim migration may need 2× disk space. If Brain runs out:

- Migration pauses.
- An admin alarm fires.
- The operator addresses the disk situation (add space, delete old data, abort migration).
- Migration resumes once space is available.

## 11. Aborting a migration

Aborting an in-progress migration was to be `ADMIN_ABORT_MIGRATION`. Intended behaviour:

- Same-dim migration: half-migrated memories have the new fingerprint and the new vector; the other half have old fingerprint and old vector. Configuration determines which the active model is. The operator can re-start migration with the same or a different new model.

- Different-dim migration: rolling back means deleting the new arena, freeing the disk space. Memories that were updated to point at the new arena are rolled back to the old. This is invasive and slow; Brain provides a tool but warns it's a heavy operation.

Aborting is rare. The common path is "let it finish".

## 12. There is no fingerprint registry

A migration would need to record *two* models as legitimate for the duration of the pass, and nowhere records more than one: a shard's model is the single fingerprint in its arena header, and the write path refuses anything else ([`05_fingerprinting.md`](05_fingerprinting.md) §6, §8). Whatever admits the second model for the length of a migration is part of the migration, and is not built.

No fingerprint record carries a dimension field either, which is why `ENCODE_VECTOR_DIRECT` checks a submitted vector's length against the server's `VECTOR_DIM` rather than against anything the fingerprint claims.

`ADMIN_REGISTER_MODEL` (`0x006B`) and `ADMIN_RETIRE_FINGERPRINT` (`0x006D`) remain allocated opcode numbers with no request body and no dispatch arm.

## 13. Cross-version migrations

Migrations between major model families (e.g., switching to a multilingual model) would use the same machinery as same-family upgrades. Brain doesn't care about model lineage; it cares about vector spaces and widths. A replacement answering at 1024 lanes is the easy case (§4); any other width is the §5 case, which needs a new arena format version.

A migration would also have to **suspend the startup probe's refusal**. A boot against an endpoint serving another space refuses to start today, naming both spaces ([`02_inference_pipeline.md`](02_inference_pipeline.md) §16) — which is the correct behaviour for every case except a migration, and is therefore another piece whatever admits the second model has to carry.

The risk: very different models may produce dramatically different retrieval quality. Operators should test on a development environment before running the migration in production.

## 14. The end state

After a successful migration:

- All memories carry the new fingerprint.
- The old fingerprint is retired (or kept as historical reference).
- The new model is the active embedder for all subsequent operations.
- Brain's behavior is identical to a fresh deployment with the new model from day one.

There's no "lingering" effect from the old model. Brain is in a clean state, ready for normal operation.

---

*Continue to [`07_failure_modes.md`](07_failure_modes.md) for embedding-layer failure modes.*
