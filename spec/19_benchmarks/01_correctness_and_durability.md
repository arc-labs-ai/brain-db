# 19.01 Correctness and Durability

> **TL;DR.** Correctness criteria (wire-protocol, semantic, recovery, idempotency) plus durability criteria (zero data loss on committed writes, RPO=0 / RTO per-shard, CRC + WAL invariants). These are the **lock gates**: they are hardware-independent and run in CI on any box, which is what [`06_complete_acceptance.md`](06_complete_acceptance.md) locks on. The performance criteria of [`02_performance_targets.md`](02_performance_targets.md) are advisory by contrast.

## Correctness Criteria

Brain behaves as specified. This section enumerates correctness requirements that MUST hold.


## 1. Wire-protocol correctness

**MUST**: every frame conforms to the protocol spec ([04. Wire Protocol](../04_wire_protocol/00_purpose.md)).

- Magic bytes "BRNF" present.
- HELLO carries protocol version 1.
- Header CRC32C valid.
- Payload CRC32C valid (when included).
- Length fields match actual payload sizes.

Tests:
- Round-trip every opcode through encode → decode → re-encode; expect equality.
- Malformed frames (bad CRC, wrong magic, length mismatch) are rejected with the correct error code.
- Fuzz testing: 10⁶ random byte sequences as input; the process doesn't crash; only valid frames are accepted.

## 2. ENCODE correctness

**MUST**: ENCODE creates a memory satisfying:

- The vector matches `embed(text, model_version)` (deterministic for a given model).
- The metadata fields match the request (agent, session, salience, kind, etc.).
- A new MemoryId is generated and returned.
- The memory is queryable in subsequent RECALLs.
- The caller's namespace has a registered LLM provider credential. Without one, ENCODE is refused with `LlmCredentialMissing` (0x0066) before the write lands — a correctness property in its own right, and a precondition for every test below.

Tests:
- Encode 1000 memories. Verify each is retrievable by exact-match (RECALL with the original text returns the memory with similarity ≈ 1.0).

## 3. RECALL correctness

**MUST**: RECALL returns memories ranked by relevance.

- The top-1 result is the closest in cosine similarity (modulo HNSW's approximation).
- Filters (agent, session, kind, salience, age) are honored.
- The result count ≤ K (the requested limit).
- By default (`state=current`), RECALL excludes forgotten memories. With
  `state=forgotten`, RECALL can return soft-forgotten memories before their
  restore deadline. They are absent at and after the deadline.
  [State filter](../../crates/brain-ops/src/handlers/recall.rs#L208).

Tests:
- Encode 10K memories with known similarity structure; RECALL with a controlled cue. Verify top-K matches expectations within HNSW's recall bound.

## 4. PLAN correctness

**MUST**: PLAN returns a sequence of memories forming a chain.

- Edges in the chain are FOLLOWED_BY (or other temporally meaningful types).
- Memory order respects edge direction.
- The starting memory matches the request.

Tests:
- Construct a known graph; PLAN from a known starting point; verify the returned chain is correct.

## 5. REASON correctness

**MUST**: REASON returns memories along reasoning paths.

- Edge types (CAUSED, SUPPORTS, etc.) are respected.
- Multi-hop paths are explored within the depth limit.
- Cycles don't cause infinite loops.

Tests:
- Construct a small known graph; REASON returns the expected paths.

## 6. FORGET correctness

**MUST**: FORGET marks memories as tombstoned.

- Soft FORGET: memory is invisible to subsequent RECALLs, and reversible for the 7-day grace window.
- Hard FORGET: the memory's text row is dropped and its arena slot's floats are zeroed; not recoverable.
- The slot is retired after the grace window.

Native `RESTORE` (opcode `0x0038`, [03 Opcodes](../04_wire_protocol/03_opcodes.md)) undoes a soft FORGET within the grace window set by `[memory] forget_grace`. Once the memory's `restore_until` deadline passes, RESTORE is refused with `StateConflict` and lifecycle reason `restore_window_closed`; a hard-forgotten memory is refused with `hard_forgotten` (`crates/brain-ops/src/handlers/restore.rs:48-58`, `crates/brain-server/src/shard/space_operations/admin.rs:574-588`). The admin route `POST /v1/memories/{id}/restore?namespace=<name>&space=<hex>` applies the same deadline and answers `409 Conflict` with `past_grace` (`crates/brain-server/src/admin/handlers/memory/restore.rs:1-29`).

Tests:
- Soft-FORGET, then RECALL: memory not returned. RESTORE it. RECALL: returned again. RESTORE after the deadline: refused with `restore_window_closed`.
- Hard-FORGET; verify the arena slot's floats are zero. This holds only for a memory whose slot the arena actually holds — the arena is populated by WAL recovery at startup, so a memory encoded in the current run has no slot to inspect and the guarantee is carried by the text-row drop plus the recovery replay's re-zero (`crates/brain-storage/src/arena/file.rs:504-515`).

## 7. LINK / UNLINK correctness

**MUST**: edges are created and removed correctly.

- LINK creates an edge between two memories.
- Bidirectional edges (when applicable) are stored both directions.
- UNLINK removes the edge.
- Edge types are respected (CAUSED, FOLLOWED_BY, etc.).

Tests:
- LINK m1 → m2 with type CAUSED. Query edges from m1: includes the edge.
- UNLINK. Query: edge gone.

## 8. Idempotency correctness

**MUST**: a repeated request with the same RequestId returns the same result.

- ENCODE with same RequestId returns the same MemoryId.
- While the request's idempotency row survives, the cached response is served. The stamp is written inside the same redb transaction as the write's phases, so "applied but not stamped" is unreachable.
- Once the `IdempotencyCleanup` worker has swept the row, the same RequestId is a new operation with a new MemoryId. Its interval is `[workers] idempotency_cleanup_interval_sec`, 3600 in `config/dev.toml`.

Tests:
- ENCODE with RequestId X. Returns MemoryId Y.
- ENCODE with RequestId X again (within TTL). Returns Y (not a new memory).
- Verify only one memory was actually created.

## 9. Transaction correctness (TXN_*)

**MUST**: transactions are atomic.

- All operations in a transaction commit together or none commit.
- Reads within a transaction are consistent.
- Aborted transactions leave no trace.

Tests:
- TXN_BEGIN. ENCODE within. ABORT. The encoded memory is not visible.
- TXN_BEGIN. ENCODE. COMMIT. Memory is visible.

## 10. Filter correctness

**MUST**: filters in RECALL / PLAN / REASON are honored.

- Space ID filter: only that space's memories.
- Session filter: only that session's memories.
- Kind filter: only that kind.
- Salience filter: only memories ≥ threshold.
- Time filter: only memories within window.

Tests:
- Encode memories across different agents. RECALL with space filter. Verify only the requested space's memories appear.

## 11. Edge-traversal correctness

**MUST**: graph traversals follow edges correctly.

- Only edges of requested types are traversed.
- Direction is honored (outgoing vs incoming).
- The traversal terminates within depth bound.

Tests: graph fixtures with known structure; verify traversal results match.

## 12. Tombstone correctness

**MUST**: tombstoned memories are correctly handled.

- Visibility: not returned unless explicitly requested.
- Slot retirement: after the grace window, reclamation deletes the memory's rows and records the slot's next version in `SLOT_VERSIONS` so the id is never handed out again. **Slot ids are retired, not recycled** — each ENCODE mints a fresh slot from a monotonic counter, and reclamation pushes nothing onto a free list because there is none (`crates/brain-workers/src/workers/slot_reclaim.rs:11-27`).
- Edges referencing tombstoned memories: don't cause errors.

Tests:
- FORGET m. PLAN through a chain that includes m. Verify m is excluded.
- After the grace window: m's rows are gone and its `SLOT_VERSIONS` row holds the high-water mark above the retired slot.

## 13. Slot version correctness

**MUST**: a stale MemoryId naming a retired slot returns NotFound.

The slot-version field exists because retirement is not perfect erasure of the id space: reclamation takes the memory row out of the high-water scan that seeds the writer's slot counter at boot, so without a recorded next-version a restart could hand the next ENCODE the exact `MemoryId` of the reclaimed memory, and the references reclamation deliberately leaves behind — dangling forward edges, the tombstoned HNSW node, any id a client still holds — would resolve to a different memory (`crates/brain-workers/src/workers/slot_reclaim.rs:15-27`).

There is **no `force_reclaim_now` request field.** `ForgetRequest` carries `memory_id`, `mode`, `request_id`, `txn_id` and `act_as`, and nothing else (`crates/brain-protocol/src/ops/memory.rs:365-379`); reclamation is the worker's, on its own interval, after the grace window.

Tests:
- ENCODE m, get MemoryId M1.
- Hard FORGET m; advance past the grace window; let reclamation run.
- Restart the shard, then ENCODE another memory. Its slot is above the retired one, and its version is above the one just reclaimed.
- RECALL by the new memory's ID: works.
- RECALL by M1: returns NotFound (slot version mismatch).

## 14. Audit-log correctness

**MUST**: every extraction and every entity resolution is audit-logged.

- `extractor_audit`: versions, timestamps, outputs, cost and an input hash, indexed by memory, by extractor and by time. `entity_resolution_audit` records resolutions.
- Entries are append-only and time-ordered by their `AuditId`, which is a UUIDv7 — ordering comes from the key, not from a chain (`crates/brain-metadata/src/tables/audit.rs:1-6`).

**There is no hash chain.** No row carries the previous row's hash, so the audit log detects nothing about its own tampering; its integrity is whatever the redb file's integrity is. A claim that tampering breaks a chain does not hold here.

The scope is also narrower than "every state-mutating operation": the audit tables cover derivation and resolution, not the data-plane write verbs themselves. A FORGET or a LINK leaves a WAL record, not an audit row.

Tests:
- Run 100 memories through extraction; verify each has its audit rows and that all three secondary indexes find them.
- Query them back through `GET /v1/audit` and export through `GET /v1/audit/export`.

## 15. Recovery correctness

**MUST**: after crash + recovery:

- All committed operations are durable.
- No half-committed state.
- All invariants hold.

Tests:
- Apply load, kill the process, restart. Verify final state matches expectation.
- Repeat 1000× at random kill points.

## 16. Configuration correctness

**MUST**: all configuration values are honored.

- Memory limits, retention windows, worker intervals — all do what they say.

Tests: change config, verify behavior changes accordingly.

## 17. Error-code correctness

**MUST**: errors are returned with the correct code.

- NotFound for missing data.
- PermissionDenied for unauthorized.
- InvalidArgument for malformed.
- Conflict for idempotency mismatch.
- Etc.

Tests: trigger each error condition; verify the correct code.

## 18. Active-schema classification

**MUST**: classify statements against the active schema when requested. Statements
whose predicates fall outside that schema remain stored and queryable.

Tests: change the active schema, then verify statement classification and query
results for predicates inside and outside it.

## 19. Determinism (where claimed)

**MUST**: where Brain claims determinism (e.g., for the same input, same output):

- Embeddings are deterministic for a given model version.
- Pure-function operations (like merging filter sets) are deterministic.

Tests: compute the same operation 100×; verify equal results.

## 20. The "no surprises" principle

**MUST**: no observable behavior outside what's specified.

- No undocumented side effects.
- No hidden caches that break consistency.
- No mode where errors are returned but operations still partially apply.

Tests: review the spec; for each statement, write a test verifying it. The full coverage is the union.

---

## Durability Criteria

The criteria Brain must meet for data durability and consistency.

## 1. The core promise

Once an operation receives a success response, its effect is durable:

- Survives Brain process crash.
- Survives OS crash.
- Survives power loss.
- Recoverable upon restart.

This is the foundational property. Many criteria below derive from it.

## 2. Test: WAL durability

For each ENCODE that succeeds:

```
1. Client sends ENCODE.
2. Brain appends the WAL record and makes it durable:
   write_at + fdatasync, both through io_uring on the shard's executor.
3. Brain applies the metadata phases in one redb write transaction
   and commits it.
4. Brain sends success.
5. (Crash here.)
6. After restart: the memory is present.
```

Two properties of that ordering are the ones under test
(`crates/brain-storage/src/wal/segment.rs:8-9`,
`crates/brain-ops/src/writer/submit.rs:363-446`,
`crates/brain-ops/src/handlers/encode.rs:313-316,348-351`):

- **Durability is `write_at` + `fdatasync`, not a per-write `O_DSYNC`-style flag.** The distinction is what makes group commit possible at all: the flush is a separate, batchable operation rather than a property of each append (§3).
- **The ack lands after the redb commit, not after the WAL fsync.** So a success response is a stronger promise than "the log has it": the memory row, the arena slot and the HNSW point are all live by the time the caller hears back, and a reader cannot observe an acked write that a subsequent read misses. The idempotency stamp is written inside that same transaction, so "phases applied but not stamped" is not a reachable state — either both commit or neither.

Tested: kill Brain immediately after success. Verify on restart, the memory exists.

Run 1000 iterations; expect 100% success.

## 3. Test: Group commit durability

When ENCODE responses are batched:

```
1. Multiple clients send ENCODEs concurrently.
2. The committer waits up to 100 µs after the batch's first record for
   more records, or until the buffer reaches 60 KiB, then performs one
   fdatasync for the whole batch.
3. Every appender's ack fires with its LSN.
4. (Crash here.)
5. After restart: all memories are present.
```

The window and the budget are the shipped defaults
(`crates/brain-storage/src/wal/group_commit.rs:41-59`). They are also what
makes this test non-vacuous: batching can only occur while several records
are genuinely in flight at once, and that is true here because a shard
dispatches requests concurrently rather than serially. The per-shard
in-flight bound is derived from this very configuration —
`max_batch_bytes / 4 KiB`, i.e. **15** at shipped defaults — so the
concurrency admitted is exactly the concurrency the fsync-amortisation
window can use (`crates/brain-server/src/shard/mod.rs:4718,4725-4726`).

Errors are sticky by design: after a failed flush the WAL is broken, and
every in-flight handle and every subsequent append receives `WalBroken`
rather than a success that was never made durable.

Tested: 100 concurrent ENCODEs; kill mid-batch. All that received success are durable.

## 4. Test: Crash before fsync

If crash happens between WAL write and fsync:

```
1. Operation in progress.
2. WAL append succeeded but no fsync yet.
3. (Crash.)
4. Client got no response or got error.
5. After restart: the operation may or may not be present.
```

This is acceptable: the client got no success, so it must retry.

Tested: verify that no client got "success" for an operation that wasn't durable.

## 5. Test: Atomicity

For each operation:
- Either fully applies, or doesn't apply at all.
- No partial state.

Tested: kill mid-operation; verify post-restart state is one or the other, not in between.

## 6. Test: Idempotency

For a duplicated request (same RequestId):
- Returns the original result.
- Doesn't create duplicate state.

Tested: send same ENCODE twice. Verify only one memory exists; both responses match.

## 7. Test: Read-after-write

After a successful ENCODE the memory is **stored and indexed**, but it is not guaranteed to be *ranked into* the first recall that follows.

What holds unconditionally: the ack lands after the redb commit (§2), and the HNSW insert is synchronous and lands before the ack (`crates/brain-ops/src/writer/submit.rs:339-349`). So a fresh memory is in the semantic index by the time the caller hears back, and an id-keyed read finds it.

What does not hold: a recall issued immediately afterwards returns it on the **first call 47 times out of 57** — a measured figure, and the only visibility number in this chapter that is a measurement. The cause is the lexical lane: the memory's tantivy entry lands on a **~1 s group commit**, and its arrival shifts RRF fusion, so a recall racing that commit can rank the fresh memory out of the returned set. It is present in the index either way.

Tested: ENCODE; immediately RECALL. The memory is retrievable by id unconditionally; a recall that must return it on the first call has to allow for the lexical commit.

## 8. Test: Read-after-tombstone

After a successful FORGET:
- A subsequent read does not see the memory.

Tested: FORGET; immediately RECALL. Verify the memory is absent.

## 9. Test: Recovery completeness

After restart from any crash:
- All committed operations are present.
- No half-committed state.

Tested: apply 10K operations; kill at random points; restart; verify state matches expected.

## 10. Test: Recovery idempotency

If recovery is interrupted (crash during recovery):
- Re-running recovery is safe.
- Final state is correct.

Tested: kill Brain during WAL replay; restart; verify normal operation resumes.

## 11. Test: WAL retention safety

The WAL retention worker:
- Never deletes records that haven't been checkpointed.
- Verified by invariant: all retained WAL has LSN > last_durable_lsn for that data.

Tested: trigger retention while operations are in flight; verify no data loss.

## 12. Test: Snapshot consistency

A snapshot represents a consistent point-in-time state:
- All operations before the snapshot point are present.
- No operations after are present.
- No partial states.

Tested: snapshot, then verify the snapshot's contents match a consistent moment.

## 13. Test: Backup-restore round-trip

A backup, restored to a fresh Brain node:
- Has all the data the original had.
- Behaves the same as the original — which includes accepting writes. A restore that recovered the shard files but not the tenant-credential store and its sealing key comes up refusing every ENCODE, so "all the data" is not sufficient; both are part of the round-trip.

Tested: backup a node with 100K memories; restore; query both for the same cues; verify identical results.

## 14. Test: Edge durability

Edges are as durable as memories:
- LINK persists across crash.
- UNLINK persists across crash.
- No "missing" edges.

Tested: LINK, kill, restart, verify edge present.

## 15. Test: Audit-log durability

The audit log:
- Entries are redb rows, so they are durable with the transaction that writes them rather than through a per-entry fsync of their own.
- Survives crash.
- Ordering survives restart, because it comes from the UUIDv7 `AuditId` key and not from a chain (§14 of Correctness Criteria — there is no hash chain).

Tested: write audit rows, kill, restart, verify every row is present and that the by-memory / by-extractor / by-time indexes still find them in audit-id order.

## 16. Test: Tombstone durability

A FORGET:
- Marks memory as tombstoned in the WAL.
- Tombstone status persists across crash.

Tested: FORGET, kill, restart, verify memory still tombstoned.

## 17. Test: Slot reclamation safety

Slot reclamation:
- Only reclaims memories whose tombstone grace window has passed.
- Records the slot's next version in `SLOT_VERSIONS`, so a stale reference is detectable.
- Persists the new state.

**There is no free list.** Reclamation deletes the memory row, its adjacent edges, its text and its write-artifact bundle, and retires the slot id; it never touches the arena and never makes a slot available for reuse (`crates/brain-workers/src/workers/slot_reclaim.rs:1-27`).

Tested: tombstone, advance past grace, reclaim, restart, verify the memory's rows are gone and its `SLOT_VERSIONS` row survives to hold the high-water mark.

## 18. Test: Concurrent operations

Many concurrent operations:
- All that succeed are durable.
- No race conditions cause data loss.

Tested: 1000 concurrent ENCODEs; verify all are present; verify count.

## 19. Test: Long-running stability

Continuous load for 48 hours:
- No memory leaks.
- No data corruption.
- All committed data is durable.

Tested: continuous load + periodic crashes + verifications.

## 20. The combined "no data loss" certification

Brain is certified if:

```
Across all the tests above:
  - No data loss for committed operations.
  - No corruption of existing data.
  - No state machine bugs that produce inconsistent state.
```

Run the tests in CI on every release candidate. All must pass.

---

*Continue to [`02_performance_targets.md`](02_performance_targets.md) for performance targets.*
