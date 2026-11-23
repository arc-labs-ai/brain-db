# 10. Metadata + Graph Store

> **TL;DR.** Per-shard redb B-tree holding memory metadata, edges, sessions, idempotency, text, entities, statements, relations, predicates, and audit tables. Plus two tantivy indexes (memory text, statement text) and a separate LLM response cache. All of it is present from byte zero; declaring a schema does not create storage. Provides random access, ACID transactions, MVCC isolation. The WAL is the source of truth; the metadata store is a derived representation maintained for fast lookups. Cascading FORGET, confidence aggregation across evidence, supersession chains, and re-extraction live here.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Storage-layer implementers; query planner authors |
| Voice | Hybrid (rationale + normative) |
| Depends on | [02. Data Model](../02_data_model/00_purpose.md), [08. Storage](../08_storage/00_purpose.md) |
| Referenced by | [09. Indexing](../09_indexing/00_purpose.md), [12. Query Optimizer](../12_query_optimizer/00_purpose.md), [15. Background Workers](../15_background_workers/00_purpose.md) |

## What this spec defines

The metadata store: the persistent home for everything that isn't a vector. Memory metadata, edges between memories, sessions, idempotency records, and bookkeeping for sharding.

The store is built on **redb**, a pure-Rust embedded ACID key-value store.

This document specifies the metadata + graph store. Together with the vector arena ([08. Storage](../08_storage/00_purpose.md)) and the WAL, these comprise Brain's persistent state.

## What this document covers

- The role of the metadata store in the architecture.
- The choice of redb as the embedded engine.
- The table layout: memories, edges, sessions, idempotency, sessions.
- How variable-length data (text) is stored.
- Transaction semantics within the metadata store.
- Concurrency between metadata operations and the rest of Brain.

## What this document does not cover

- **Vector storage.** Defined in [08. Storage](../08_storage/00_purpose.md).
- **The query planner that uses the metadata.** Defined in [12. Query Optimizer](../12_query_optimizer/00_purpose.md).
- **Background workers (consolidation, decay, etc.).** Defined in [15. Background Workers](../15_background_workers/00_purpose.md).

## 1. The role of the metadata store

The metadata store holds:

- **Memory metadata** — for each memory, its kind, session, salience, model fingerprint, slot ID, timestamps, etc.
- **Edges** — relationships between memories: CAUSED, FOLLOWED_BY, DERIVED_FROM, SIMILAR_TO, CONTRADICTS, SUPPORTS, REFERENCES, PART_OF.
- **Sessions** — named buckets memories belong to.
- **Idempotency** — for replay protection: maps RequestId to the resulting MemoryId.
- **Text** — memory text content (for ENCODE) and consolidated content.
- **Bookkeeping** — checkpoints, model fingerprints registry, agent metadata.

The store is per-shard: each shard has its own redb file. Cross-shard queries fan out to multiple shards and merge.

## 2. Why a separate store

Brain could have stored metadata in the WAL alone, replaying it on startup to build in-memory structures. Why a separate persistent store?

- **Random access.** Some operations (looking up a memory's metadata) are random-access; a B-tree is fast for this. Replaying the WAL is sequential.
- **Reduced startup time.** With persistent metadata, recovery only replays records since the last checkpoint, not the entire history.
- **Compact representation.** The WAL contains the history of mutations; the metadata store contains only the current state. The metadata store is much smaller.

The cost: an additional persistent structure to keep consistent with the WAL. The WAL is still the source of truth; the metadata store is a derived representation maintained for fast random access.

## 3. ACID requirements

The metadata store provides:

- **Atomicity** — multi-key updates within a transaction either all happen or none do.
- **Consistency** — invariants (e.g., edge endpoints exist) are preserved.
- **Isolation** — concurrent reads see a consistent snapshot.
- **Durability** — committed transactions survive crashes (with the WAL ensuring redb's commits sync correctly).

These are needed because:

- Encoding a memory with edges is multi-key (memory record + edge records); must be atomic.
- Searches concurrent with edits must see a consistent view.
- Crashes shouldn't leave half-applied state.

## 4. The redb dependency

[redb](https://github.com/cberner/redb) is the engine:

- Pure Rust (no native dependencies, no cgo).
- ACID transactions.
- B-tree indexed.
- MVCC for concurrency.
- Good documentation, active maintenance.

Brain uses redb over alternatives in [`01_redb_choice.md`](01_redb_choice.md).

## 5. Per-shard deployment

Each shard's metadata store is a single redb file. The per-shard directory is:

```
data/
  <shard_id>/
    shard.uuid             ── the shard's stable UUIDv7, written on first open
    arena.bin              ── memory slots ([08. Storage](../08_storage/00_purpose.md))
    metadata.redb          ── the redb tables (this section)
    wal/                   ── write-ahead log, a DIRECTORY of segments
                              named 0000000001.wal and up
    statements.tantivy/    ── full-text index over statements
    memory_text.tantivy/   ── full-text index over memory text
    llm_cache.redb         ── LLM extractor result cache
```

`brain_storage::layout` is the single source of truth for these names. It creates the **directories** — the root, `wal/`, and the two tantivy directories — and leaves every file to the module that owns it: redb on `open`, the arena on first slot, tantivy on first index write.

Two names in `layout` are declared and never materialise. `ENTITY_HNSW_FILE` (`entity.hnsw`) and `STATEMENT_HNSW_FILE` (`statement.hnsw`) exist as constants, but both indexes are **in-memory only** — their modules say so — and rebuild from durable redb rows at startup. No file is written at either path. Likewise there is no `memory.hnsw`: the memory HNSW's snapshot is a triple of files inside a snapshot bundle directory, not a file in the shard root ([09.03](../09_indexing/03_hnsw_lifecycle.md) §5.1).

**Two redb files are not per shard.** `api_keys.redb` and `llm_credentials.redb` live at the data-directory root, because a credential's answer is the same for every shard. They are covered in [`02_table_layout.md`](02_table_layout.md) §16.

`metadata.redb` holds every table described in this spec except those three — memory metadata, edges, sessions, idempotency, plus entities, statements, relations, predicates and audit. Different shards have different files; no cross-file or cross-shard queries.

## 6. Latency targets

**Targets, not measurements** — none of these has been measured:

- Memory metadata read (cached): < 1 µs.
- Memory metadata read (cold): < 10 µs.
- Single-row write within a transaction: < 10 µs.
- Transaction commit (with redb's internal sync): 0.1-1 ms.

These match the storage layer's latency budget. The metadata store contributes meaningful but bounded latency to writes; reads are intended to be negligible.

A read is a **deserialization, not a zero-copy view.** Every rkyv-encoded value type runs `rkyv::from_bytes` into an owned struct on the way out of redb; no read path uses `rkyv::access`. The sub-microsecond target above is a target for that deserialization, not for handing back a pointer into a mapped page.

## 7. Size targets

For a typical 1M-memory shard:

| Table | Approx size |
|---|---|
| memories | ~150 MB (150 bytes × 1M) |
| edges | ~200 MB (8 edges/memory × 25 bytes/edge) |
| text | ~1 GB (1 KB/memory) |
| sessions | < 1 MB (few thousand sessions max) |
| idempotency | ~50 MB (50 bytes × 1M, with TTL) |
| **Total** | **~1.4 GB per 1M memories** |

Beyond the redb file: the vector arena is ~1.5 GB on disk, and `memory_vectors` holds the same 1M embeddings again as the durable copy (already counted in the text/metadata figures above as a separate table). The memory HNSW is resident rather than on disk, and it costs ~150 MB of graph **plus** its own 1.5 KB-per-memory `Vec<f32>` copy — so ~1.65 GB resident, not ~150 MB ([09.00](../09_indexing/00_purpose.md) §5).

The typed-graph tables are always present, so this is the same deployment once it is actually being written to: ~1 statement per 2 memories, ~10K entities, ~500 relations.

| Storage | Size | On disk or resident |
|---|---|---|
| Entities table | ~50 MB | disk |
| Statements table | ~150 MB | disk |
| Relation metadata table | ~5 MB | disk |
| Memory tantivy | ~500 MB | disk |
| Statement tantivy | ~100 MB | disk |
| LLM cache | grows with extraction volume; **no size cap exists** | disk |
| Audit logs | ~200 MB, swept at 90 days | disk |
| Entity HNSW | ~50 MB graph + its vector copies | resident only |
| Statement HNSW | at 500K statements, ~150 MB graph at M=32 + ~750 MB of vector copies | resident only |
| HyPE + statement-question pools | graph + vector copies, several questions per memory | resident only |

Roughly doubles per-shard disk. Note that the HNSW figures are **resident, not stored** — none of those four indexes writes a file.

The LLM cache is the one line with no bound. Its rows expire on a per-row TTL (7 days by default) and the sweeper walks the TTL index hourly, but nothing caps the file's size and there is no LRU: a deployment extracting faster than the TTL retires rows grows the cache until the TTL catches up. The cache lives in its own `llm_cache.redb` precisely so it can be deleted without touching `metadata.redb`.

## 8. The interface to the rest of Brain

The metadata store is accessed through a per-shard wrapper, `MetadataDb`, which owns the `redb::Database` and hands out transactions:

```rust
impl MetadataDb {
    fn read_txn(&self) -> Result<ReadTransaction, TransactionError>;
    fn write_txn(&self) -> Result<WriteTransaction, TransactionError>;
    fn schema_version(&self) -> u32;
    fn path(&self) -> &Path;
}
```

Both take `&self`, so one `Arc<MetadataDb>` drives the shard's readers and its writer task without a mutex serialising readers against each other. Many read transactions coexist — redb is MVCC, reads never block writes and writes never block reads.

Single-writer is **not** enforced by the borrow checker here. redb enforces one writer per database file; Brain's discipline is that each shard owns exactly one writer task, and `write_txn` is documented as not to be called from outside it. The `&mut self` form that would make this a compile error stops being expressible once the handle is reached through an `Arc`. The two single-purpose stores that are not shared this way — `ApiKeyDb` and `LlmCredentialDb` — do take `&mut self` on `write_txn`.

Table access is **not** a method on the wrapper. It is free functions in `brain_metadata` taking a transaction and a table definition — `space_get(&rtxn, namespace_id, space_bytes)`, `statement_embed_queue_peek(&rtxn)`, `retire_slot(&mut versions, slot, version)` and so on — one module per table under `crates/brain-metadata/src/tables/`. A caller opens one transaction and runs many of those functions against it, which is what keeps a filtered search's per-candidate reads on a single snapshot.

`&mut self` on `write_txn` is how single-writer-per-shard is enforced at compile time rather than by convention.

## 9. The metadata is not the source of truth

The WAL is the source of truth ([05.00 §4](../08_storage/00_purpose.md)). The metadata store is a derived representation:

- After WAL fsync, the metadata is updated.
- On crash, recovery replays the WAL to bring the metadata back into sync with the WAL.

If the metadata store is corrupted but the WAL is intact, recovery rebuilds the metadata from the WAL. This is slower but correct.

If the WAL is corrupted, recovery is more difficult (the metadata may not be consistent with itself). Backup/restore from snapshot is the answer.

## 10. The text storage decision

Memory text is stored in the metadata store (in a dedicated table) rather than alongside the vector in the arena. This is because:

- Text is variable-length; the arena's fixed-size slots aren't a good fit.
- Text isn't read on every search; metadata-store random access is fine.
- The metadata store's transactional semantics naturally protect text alongside memory metadata.

Detailed in [`03_substrate_tables.md`](03_substrate_tables.md) § Text Storage.

---

*Continue to [`01_redb_choice.md`](01_redb_choice.md) for the engine choice.*


## Provenance


## The provenance invariant

Every Statement, Relation, and Entity here has a traceable chain back to its source. The chain answers: "Where did this come from? Who derived it? When? Why?"

```
Memory(text) ──extracted_by──> Statement ──supersedes──> Statement (current)
                                  │
                                  └──evidence──> [Memory, Memory, Memory]
```

## What is tracked

For every derived record:

| Field | Meaning |
|---|---|
| `evidence: Vec<MemoryId>` | The source memories. |
| `extractor_id: ExtractorId` | Which extractor produced this. |
| `extractor_version: u32` | Pinned at extraction time. |
| `schema_version: u32` | Pinned at extraction time. |
| `extracted_at: u64` | When the extraction ran. |
| `model_metadata: Option<ModelMetadata>` | For LLM extractors: model name/version, token counts, cache hit/miss. |

For supersession chains:
- `chain_root: StatementId` — the first statement in the chain.
- `version: u32` — chain position (1 for root, 2 for first supersession, ...).
- `supersedes: Option<StatementId>` — back-pointer.
- `superseded_by: Option<StatementId>` — forward-pointer.

For tombstones, the statement row carries `tombstoned_at_unix_nanos: Option<u64>` and a `tombstone_reason` byte. There is **no actor field on the row** — who tombstoned a statement is recorded in the audit tables, not on the statement.

`tombstone_reason` is a closed set of six: `SourceMemoryForgotten` 1, `UserRequest` 2, `SchemaInvalidation` 3, `ExtractorRetraction` 4, `Retract` 5, `RetentionExpired` 6.

## The audit tables

There is **no single `AuditEntry` type and no `AuditOp` enum.** Audit is several purpose-built tables, each with its own row shape, and each is append-only:

| Table | Row | Records |
|---|---|---|
| `extractor_audit` | `ExtractionAudit` | One extraction call: audit id, memory id, extractor id + version, schema version, start and completion times, a status byte and free-form reason, the produced `OutputRef`s (capped), `cost_micro_usd`, an rkyv `ModelMetadata` blob, the BLAKE3 of the input text, and the namespace the cost bills to |
| `extractor_audit_by_memory` / `_by_extractor` / `_by_time` | `()` | The three axes an operator queries that log on |
| `entity_resolution_audit` | `ResolutionAudit` | One resolver decision: audit id, candidate name, entity type id, the resolved entity (or `None`), an outcome byte, confidence, creation time, and a blob of the other candidates considered |
| `statement_contradiction_audit` | — | Detected contradictions between statements |
| `extractor_pipeline_audit` | `ExtractorPipelineAuditEntry` | Per-memory pipeline outcome, and the durable retry counters the idempotency probe reads |
| `merge_log` | `MergeRecord` | Entity-merge history, with the per-row diff an unmerge replays |
| `entity_merge_audit_overflow` | `MergeAuditOverflow` | Id lists for merges too large to carry inline |

Every audit id is a `UUIDv7`, and rows are keyed by its 16 big-endian bytes — so redb's byte ordering **is** time ordering and an iteration is roughly oldest-first.

Audit rows are durable because their redb commit is durable. They are not routed through a separate audit WAL.

Retention: `extractor_audit` (with its three indexes) and `entity_resolution_audit` are swept at 90 days by the `AuditLogSweeper`. `merge_log` has no sweeper and is kept forever. See §Retention below.

## Cascading effects of FORGET

When a Memory is forgotten:

```
FORGET memory_x
  │
  ├─ Soft tombstone in the memory store
  │
  ├─ Lookup statements WHERE memory_x ∈ evidence
  │     For each affected statement:
  │       - Remove memory_x from evidence list
  │       - Recompute confidence (down-weighted)
  │       - If evidence list now empty:
  │           * If confidence_after >= threshold: keep, mark "stale_evidence"
  │           * Else: tombstone with reason=SourceMemoryForgotten
  │
  ├─ Lookup relations WHERE memory_x ∈ evidence (same logic)
  │
  ├─ Lookup entity_mentions WHERE memory_id=memory_x: remove
  │
  └─ Write audit entries for each cascade
```

This cascade is performed by a worker (the FORGET cascade worker), not synchronously. The triggering FORGET returns immediately; the cascade processes in background.

### Reversibility: the additive undo log

A soft FORGET (tombstone with a grace window) is reversible within grace via an **additive undo log**, not a pending-tombstone flag. The forward cascade applies its mutations immediately — it strips the forgotten memory from each dependent's evidence, drops the reverse-index row, recomputes confidence, and (when the memory was the sole evidence) tombstones the row with reason `SourceMemoryForgotten`. All of that is lossy, so before mutating each dependent the cascade writes one `ForgetUndoRecord` to the `forget_undo_log` table, capturing exactly what is needed to reverse the change: the stripped evidence entry, the row's prior confidence, its prior `is_current` / `tombstone_reason` / evidence-overflow id, and which outcome the cascade applied.

The undo log is keyed `(forgotten_memory_id, dependent_record_id)`, so every dependent of one forgotten memory forms a contiguous key range that the revert executor prefix-scans cheaply. The table is additive — materialized lazily on open, adding no column to any existing row and requiring no `CURRENT_SCHEMA_VERSION` bump.

An admin restore within the grace window replays these undo records: it re-attaches the evidence entry, re-adds the reverse-index row, recomputes confidence, re-keys the predicate bucket, and un-tombstones each row still carrying `SourceMemoryForgotten`. Each consumed undo row is deleted in the same write txn, so a re-run is a structural no-op (idempotent, crash-safe replay).

A **hard** FORGET writes no undo records and is irreversible by design (the privacy escape hatch). Once the grace window passes and slot reclamation runs, that memory's undo rows are reaped as well — so a soft FORGET also becomes irreversible after grace, and the journal cannot leak.

## Confidence aggregation across evidence

When a Statement has multiple supporting Memories, its confidence is aggregated noisy-OR:

```
confidence(S, now) = 1 - Π_i (1 - c_i * decay(age_i, kind))
```

Where:
- `c_i` is the per-evidence confidence, `confidence_milli / 1000`.
- `decay(age, τ) = exp(-age / τ)`.
- Empty evidence yields `0.0`. A future timestamp saturates to age 0, so no decay. The result is clamped to `[0, 1]`.

**τ is a characteristic time, not a half-life.** `exp(-age/τ)` is `1/e ≈ 0.368` at `age = τ`, not `0.5`; a true half-life would need `exp(-ln 2 · age / τ)`. The config fields are named `fact_half_life_seconds` and `pref_half_life_seconds` — the names are a misnomer, and the parameter they set is a characteristic time.

Per-kind τ:

| Statement kind | τ from | Default |
|---|---|---|
| Fact, Attribute, Relation, Directive, `Custom` | `fact_half_life_seconds` | 365 d (31 536 000 s) |
| Preference | `pref_half_life_seconds` | 60 d (5 184 000 s) |
| Event | — | Does not decay while `event_decay_disabled` (the default, `true`); with it off, Event uses the fact τ |

A shorter τ decays **faster**, so a Preference's confidence decays faster than a Fact's.

**Aggregation only runs when inline evidence carries `confidence_milli > 0`.** A wire caller that supplies no per-evidence metadata keeps the statement-level confidence it supplied; the `ConfidenceSweepWorker` and the FORGET cascade apply the same guard, so neither recomputes such a statement to `0.0`.

When evidence is added or removed, confidence is recomputed — subject to that guard.

This formula:
- Bounded in [0, 1].
- Monotonic: adding consistent evidence raises confidence.
- Diminishing returns: 10 pieces of weak evidence don't equal 1 piece of strong.

## Stale extraction detection

Each Statement carries the `schema_version` and `extractor_version` it was produced under.

When the current `schema.version` or `extractor.version` advances, statements with older versions are flagged `stale`:

```rust
fn is_stale(statement: &Statement, current: &SchemaSnapshot) -> bool {
    statement.schema_version < current.schema_version
    || statement.extractor_version < current.extractor.version_for(statement.extractor_id)
}
```

Stale statements remain queryable, and **nothing surfaces their staleness to a client.** No wire result carries a stale flag and no query parameter admits or excludes on one. The flag's audience is the engine's own re-extraction path: `StaleExtractionDetector` marks rows, and `SchemaMigration` / `Backfill` act on the marks.

## Re-extraction workflow

**There is no `RE_EXTRACT` wire verb.** Re-extraction is driven by the `SchemaMigration` and `Backfill` workers, which enqueue memories for the extractor pipeline; a caller triggers it by admin route, not by an operation. The flow those workers run:

```
re-extract memory_x with extractor_y schema v=5
  │
  ├─ Look up existing statements for (memory_x, extractor_y)
  │
  ├─ Run extractor_y v5 on memory_x
  │     Output: new statements
  │
  ├─ Diff: for each new statement:
  │     If matching old statement (same kind, subject, predicate, object):
  │       confidence_delta = new.confidence - old.confidence
  │       If similar (delta < threshold): mark old as "refreshed", update version
  │       If different (delta >= threshold): supersede old with new
  │     If new but no matching old: create
  │
  │     For each old not matched by new:
  │       Mark as "potentially retracted"; user review or auto-tombstone
  │
  └─ Audit entry written
```

For Events: re-extraction is non-destructive. New Events are added; old Events stay.

For Preferences: supersession applies straightforwardly.

For Facts: tricky. New contradicting Facts trigger a contradiction; same-direction Facts confirm the old.

## Version visibility in queries

By default, queries return current (not superseded), non-tombstoned statements.

The real parameters:

- `include_superseded: bool` — return every version in the chain.
- `include_tombstoned: bool` — return tombstoned rows with their reasons.
- `as_of_record_time_unix_nanos: Option<u64>` — the bi-temporal time-travel anchor. When set, the read resolves against the state the substrate **believed at record time `t`**, statement results are filtered to that as-of view, and `t` also becomes the reference point for recency ranking.
- `age_bound_unix_nanos: Option<u64>` — a lower bound on **event** time, which is a different axis from the anchor above.

So the as-of axis that ships is **record (transaction) time**, not valid time. `RecallTrace` surfaces `after_as_of` and `dropped_by_as_of` so a caller can see what the anchor removed.

**There is no `include_stale` parameter and no staleness field on any wire result.** A statement's `schema_version` and `extractor_version` are stored (see below) and the `StaleExtractionDetector` worker can set the `STALE` flag, but no query admits or excludes rows on it and no response reports it.

## Retention

| Record | Retention default | Mechanism |
|---|---|---|
| Active Statements/Relations/Entities | Forever | — |
| Tombstoned Statements/Relations | **Forever by default** | `StatementReclaim` is **off by default**; an operator opts in via `[workers.statement_reclaim] enabled`, and only then do rows carrying `Retract` or `RetentionExpired` hard-delete after its grace window. Plain tombstones are kept for audit and are never reclaimed |
| Superseded Statements/Relations | Forever (kept for chain history) | `SupersessionSweeper` defaults `retention_seconds = 0`, which disables it |
| Soft-forgotten memories | 7 days, then reclaimed | `SlotReclamation`, `DEFAULT_FORGET_GRACE`. The slot is retired, not reused |
| Extraction audit log | 90 days | `AuditLogSweeper`, which sweeps `extractor_audit` with its three index tables |
| Resolution audit log | 90 days | the same sweeper, over `entity_resolution_audit` |
| Merge logs | Forever | no sweeper touches `merge_log` |
| LLM extractor cache | **7 days** | per-row TTL set at materialization, overridable per extractor by a `cache_ttl` in the schema; the `LlmCacheSweeper` walks the TTL index hourly |

**There is no eviction and no size cap.** Nothing in the engine removes a record for capacity pressure, low salience or cache size — removal is always either an explicit FORGET/retract or a TTL the row carries. Salience decay clamps at a floor of 0.05 and erases nothing.

"Configurable" means per-worker: an interval and, where the worker has one, a retention or grace field under that worker's `[workers.<name>]` section. There is no global retention key.
