# 18.04 Data Loss Scenarios

When data loss is possible in Brain, and what bounds it.

## 1. The data-loss promise

Brain's nominal contract:

- An operation that received a "success" response is durable.
- The data survives crash, restart, ordinary failures.

Loss happens only in specific scenarios. This file enumerates them.

## 2. Scenario 1: Operation in-flight at crash

The classic case: Brain crashes between accepting a request and committing it to WAL.

- Client may or may not have received a response.
- The WAL doesn't have the record.
- After recovery, the operation didn't happen.

Loss: bounded by in-flight operations (typically a few microseconds' worth).

Mitigation: client retries (with the same RequestId) succeed if the request is re-submitted.

## 2a. Scenario 1b: WAL durable, metadata commit not yet run

Brain crashes after a write's WAL records are fsync'd but before its metadata transaction commits.

- The client has not received a success response — the ack comes after the commit.
- The records are durable in the WAL.
- The shard's durable watermark sits strictly *below* those records, because the watermark only advances past a reserved LSN range once that range has committed.

Loss: none. Recovery replays the records rather than skipping them, and the write lands.

This is the scenario the watermark exists for, and it is why the watermark is a contiguous prefix rather than the highest LSN seen to commit. Concurrent writes on one shard commit out of LSN order, so a maximum-based watermark could be published *above* these records by some later write that committed first — and recovery's skip would then drop them silently. Nothing in any log would record the loss, which is why it is enumerated here as a scenario Brain is specifically built not to have rather than left implicit.

## 3. Scenario 2: WAL fsync failed

The WAL append succeeded but the OS hasn't synced to disk yet, then a crash happens.

Brain's WAL uses `RWF_DSYNC` per write, which forces sync as part of the write call. So this scenario shouldn't happen with correct operation.

If the OS or disk lies about sync completion (some cheap consumer drives do), data could be lost.

Mitigation: use enterprise-grade SSDs with reliable sync. Verify with `fsync` benchmarking.

## 4. Scenario 3: Single-region disaster

The data center is lost (fire, power, etc.). All on-site state is gone.

Loss: everything since the last off-site backup.

Mitigation: regular snapshots shipped off-site. That is the whole list — **cross-region replication is not shipped and not planned**, so the floor on loss is the snapshot interval plus the transfer, and there is no continuous option.

For a deployment without off-site snapshots, the loss is total.

## 5. Scenario 4: Operator deletes data

`SPACE_DELETE` erases a space. It is **always hard** — a sanctioned deviation from the 7-day tombstone grace, because a deletion request that leaves the data recoverable for a week has not been honoured — so there is nothing to undo.

Loss: all of that space's data, immediately.

The way to do this by accident is worth stating, because the wire shape invites it: `SpaceDeleteRequest` carries **no space name**, only `request_id` and `act_as`. The target is always the connection's *effective* space, so a caller who believes they are naming another space deletes their own, and the response says `existed: true` because their own space does have a registry row. See [`../20_tenancy/00_purpose.md`](../20_tenancy/00_purpose.md) §4.

Recovery:
- Restore the owning shard from a snapshot, offline. RPO is the snapshot's age, and the restore brings back the whole shard, not just the space.
- Without a snapshot: gone.

Brain's safeguards here are thin and should not be over-read: there is no confirmation on the data-plane verb, and the extraction/resolution audit tables do not record data-plane deletes. The WAL does.

## 6. Scenario 5: Soft-FORGET grace period elapses

A soft FORGET is reversible during the grace window — `[memory] forget_grace`, 7 days by default (`ForgetGrace::DEFAULT`, `crates/brain-metadata/src/cascade.rs:86`) — through native `RESTORE` or the admin route `POST /v1/memories/{id}/restore?namespace=<name>&space=<hex>`. Once the memory's `restore_until` deadline passes, RESTORE is refused with `restore_window_closed` (the admin route answers `409` with `past_grace`) whether or not the slot has been reclaimed yet (`crates/brain-server/src/shard/space_operations/admin.rs:574-588`).

After the window, the slot-reclamation worker logs a Reclaim decision before deleting the memory's redb rows: the `MEMORIES` row, its adjacent edges, the plaintext in `TEXTS`, and the write-artifact bundle holding the embedding and derived graph, one write transaction per memory.

**It is not an arena GC.** Reclamation never touches the arena and never frees a slot for reuse: slot ids are **retired, not recycled**, and what it writes instead is the slot's next version into `SLOT_VERSIONS`, while the independent persisted cursor prevents slot reissue (`crates/brain-workers/src/workers/slot_reclaim.rs:11-27`).

Loss: as intended; the FORGET was a delete.

Recovery: not possible after the window, unless a snapshot predating reclamation exists.

## 7. Scenario 6: Hard FORGET

Hard FORGET atomically removes sealed text, embedding and artifact rows with its hard tombstone, and marks matching occupied arena metadata. The arena has no embedding copy. Replay repeats these logical effects; historical file-copy erasure is a separate contract.

**There is no `force_reclaim_now` field.** `ForgetRequest` carries `memory_id`, `mode`, `request_id`, `txn_id` and `act_as`, and nothing else (`crates/brain-protocol/src/ops/memory.rs:365-379`). So a hard FORGET does not shorten the grace window: the remaining rows go when reclamation reaches them, and the only control over that is the worker's interval.

Loss: as intended, and immediate for the text and the embedding.

Recovery: not possible. The route that un-tombstones a soft FORGET refuses a hard one with `409 Conflict`.

## 8. Scenario 7: Backup not yet shipped

A snapshot is taken; before it's shipped off-site, the data center is lost.

Loss: the snapshot is lost along with everything else.

Mitigation: ship snapshots quickly; redundant snapshot destinations.

## 9. Scenario 8: WAL retention deletes uncheckpointed data

A bug or misconfigured retention deletes WAL segments that haven't been fully checkpointed.

Loss: the unchecked WAL data.

Detection: post-restart, recovery sees a gap and refuses.

Recovery: restore from snapshot.

## 10. Scenario 9: Memory corruption that affects metadata

A memory corruption (RAM or hardware) corrupts metadata before checkpoint. The corruption is then written to disk during the checkpoint.

Loss: depends on what was corrupted.

Detection: invariants may catch; the audit log shows pre-corruption state.

Recovery: restore from previous snapshot.

## 11. Scenario 10: Brain bug causes data corruption

A bug in Brain writes wrong data, marks it as committed.

Loss: the wrong data is "durable" but actually wrong.

Detection: depends on the bug. May surface as wrong query results, invariant violations, or data inconsistency.

Recovery: restore from before the bug; investigate; patch.

This is why testing matters.

## 12. Scenario 11: Adversarial corruption

An attacker compromises Brain and tampers with data.

Loss: tampered data is durable.

Detection: the extraction and resolution audit tables show suspicious derivation activity, and the WAL records the writes. Neither is tamper-evident — **the audit tables are not hash-chained** (§20), so an attacker with write access to the data directory can alter both without leaving a signal. Tamper-evidence has to come from an exported copy in storage that provides it.

Recovery: restore from a backup pre-compromise. Investigate breach.

## 13. The bounds

Data loss is bounded by:

| Scenario | Bound |
|---|---|
| Crash with in-flight ops | the un-acked work in flight at the crash |
| Disaster, regular off-site snapshots | RPO = snapshot interval + transfer time |
| Operator deletion | deliberate; a whole space, immediately, and not undoable |
| Forget grace + reclamation | deliberate; bounded by the 7-day grace window |
| Brain bug | all data after the bug, until detection |
| Adversarial | all data within the attacker's window |

Brain's design pushes the envelope of "no loss" as far as engineering allows. Beyond that, operational practices matter.

## 14. The "what Brain does not lose"

Despite the above, Brain protects against:

- **Power loss**: WAL fsync ensures durability.
- **Process crash**: WAL replay restores.
- **A crash between WAL fsync and metadata commit**: the durable watermark keeps the record above the replay floor, so it replays (§2a).
- **Concurrent writes committing out of LSN order**: the watermark is a contiguous prefix, so an early-appending, late-committing write is never skipped by an ordering accident (§2a).
- **Disk failure**, where the storage underneath provides redundancy. That redundancy is the storage layer's; Brain has none of its own and does not replicate.
- **Network failure**: doesn't affect persisted data.
- **Memory pressure / overload**: a saturated shard parks its receive channel and queues in arrival order; it does not shed requests, and committed data is never at risk.

These common failures don't cause loss.

## 15. The "consistent restore" guarantee

When restoring from a snapshot, the snapshot represents a consistent point-in-time:

- Either a memory exists or it doesn't.
- Either an edge exists or it doesn't.
- No half-committed states.

The restore brings back this consistent point.

## 16. The "data is the bottom of the stack" principle

Brain stores data; clients write to Brain. Data loss has cascading effects:

- Lost memories = lost agent session = degraded user experience.
- Lost edges = broken reasoning chains.

Operators understand this. Backups, monitoring, and careful operations are essential.

## 17. The "no surprises" goal

Brain's failure modes are documented. No "and sometimes data just disappears" cases.

If this document doesn't list a scenario, it's because:
- Brain handles it (no loss).
- It's a bug to fix.
- It's a known external limitation (e.g., the operator's responsibility).

One scenario this file does not enumerate above, because it is a configuration
loss rather than a data loss: a deployment that used a *generated* sealing key
and restored its credential store without that key holds ciphertext nothing can
open. See [`06_disaster_recovery.md`](06_disaster_recovery.md) §3a.

If you find an unlisted scenario in production, it's a bug or doc gap. Either way, file an issue.

## 18. The recovery time tradeoff

Faster recovery = less downtime, but may require more frequent backups.

Common settings:

| Backup cadence | RPO | Backup cost |
|---|---|---|
| Hourly snapshots | 1h + transfer | Moderate |
| Daily snapshots | 24h + transfer | Low |

Snapshots are the only cadence available. **A continuous, replication-backed RPO near zero is not an option Brain offers** — nothing replicates — so the floor is the snapshot interval plus the time to get the bundle off the machine.

The snapshot worker takes a backup bundle every `[workers] snapshot_interval_sec`
on shards with indexed memories. The hourly default retains seven bundles,
or about seven hours of backup history. Replay checkpoints independently bound
WAL replay using `[server] boot_replay_budget_ms`. Operators ship the bundles
off-site with their own tools.

## 19. The "data warmup" recovery semantics

After a recovery from snapshot:

- Caches are cold.
- The memory HNSW is rebuilt from the restored arena at startup, or loaded from the bundle's snapshot; the entity, HyPE and statement-question indexes are rebuilt from the restored redb.
- Embedder cache empty, so early RECALLs pay the forward pass.
- Tenant LLM provider credentials are present only if the backup carried `llm_credentials.redb` *and* its sealing key was recovered separately. Without the key, Brain refuses to start rather than serving writes it can never ground.

First few hours have higher latency. Then it recovers to steady state.

This is expected; not data loss.

## 20. The "audit trail is durable too"

Audit rows live in redb, so they are durable with the transaction that writes them — not through a per-entry fsync of their own — and they persist across restart. Their order comes from the UUIDv7 `AuditId` key; there is no hash chain (see [`03_corruption_recovery.md`](03_corruption_recovery.md) §14).

For a deployment that needs the audit trail to survive the machine, export it through `GET /v1/audit/export` to storage outside the node. Brain does not replicate it, and a shard snapshot carries it only as part of that shard's `metadata.redb`.

---

*Continue to [`05_partial_failures.md`](05_partial_failures.md) for partial failure handling.*
