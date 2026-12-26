# 18.06 Disaster Recovery (DR)

Procedures for recovering from disasters that cause significant data loss.

> **There is no failover in Brain.** No clustering, no replica, no follower promotion, no cross-node or cross-region failover — and none is planned. Every procedure here is: restore a snapshot onto a machine, re-spawn, and switch traffic yourself. Where this chapter names a second node, it means a machine an operator restores bundles onto and brings into service by hand, never a standby Brain promotes.

## 1. The DR scenarios

- **Data center loss**: fire, flood, power, etc. The deployment is destroyed.
- **Region failure** (cloud): cloud provider's region is unavailable for hours/days.
- **Catastrophic data corruption**: silent corruption goes undetected; eventually surfaces; backups may be corrupted too.
- **Major operator error**: e.g. `SPACE_DELETE` against the wrong effective space, which is always hard and leaves nothing to undo ([`04_data_loss_scenarios.md`](04_data_loss_scenarios.md) §5).
- **Security breach**: attacker tampers with data and audit.

## 2. The DR objectives

- **RPO (Recovery Point Objective)**: how much data loss is acceptable?
- **RTO (Recovery Time Objective)**: how quickly must service resume?

These vary by deployment. Brain provides mechanisms; operators choose the cadence.

| Tier | RPO | RTO | Reachable with Brain? |
|---|---|---|---|
| Test/Dev | days | hours | yes |
| Standard production | hours | hours | yes — hourly snapshots, shipped off-site |
| Mission-critical | minutes | minutes | no |
| Real-time | seconds | seconds | no |

The floor on RPO is the snapshot interval plus the time to move the bundle off the machine, and the floor on RTO is a restore plus a re-spawn plus a traffic switch. Minutes-scale and seconds-scale tiers need replication, and **replication is not shipped and not planned** — so those two rows are not "later", they are out of scope for this engine. A deployment needing them has to provide redundancy above Brain.

## 3. The backup strategy

Snapshots are the foundation, and the only one — nothing replicates, so a snapshot is the only copy of a shard that exists anywhere but on its own disk.

```
Local bundles (same machine, under <data_dir>/<shard>/snapshots/):
  - Fast restore from corruption on that shard.
  - No protection against losing the machine.

Off-site bundles (another region or DC):
  - The only protection against site loss.
  - Slower to restore: transfer, then place, then re-spawn.
```

Both should be in place for production, and a bundle is per shard — a consistent set means one per shard (§4).

### 3a. Tenant LLM credentials are backed up, their sealing key is not

A snapshot is a per-shard thing — arena, metadata store, WAL segments. Tenant
LLM provider credentials are neither: `llm_credentials.redb` sits at the
data-directory root, because there is one answer per scope and every shard has
to resolve the same one. A DR backup must therefore pick it up explicitly; a
restore without it comes up refusing every ENCODE for every namespace.

Its sealing key, `llm_credential_kek`, is deliberately **excluded**. Shipping
it alongside the rows it seals makes the backup plaintext-equivalent and
defeats the sealing entirely — a stolen backup archive would then yield every
tenant's provider key, which is the single outcome the encryption exists to
prevent.

The consequence is worth stating plainly rather than discovering during a
restore: **a generated sealing key is not a backup-safe configuration.** Left
unset, Brain generates one into the data directory on first boot, which is
right for a fresh install and wrong for anything with a DR plan — the backup
cannot carry it, so the restore cannot read what it restored. An operator who
needs DR sets `[llm.credentials] kek` from their own secret manager, and
recovers it from there rather than from the backup.

Restoring the store under a *different* sealing key is handled rather than
left to be discovered: every row is ciphertext the new key cannot open, so
Brain refuses to start and names the cause. That is deliberate. Resolution
reports an unopenable credential as "could not find out right now", which
**admits** writes — correct in general, since a storage fault is not evidence
of a missing key — so a server that started anyway would accept every write
and fail derivation on all of them, permanently, with nothing a tenant or
operator would notice.

## 4. Snapshot shipping

After a snapshot is created:

Snapshots are **per shard** and carry **no name**: `shard` is a required query parameter, the body is ignored, and the response returns the numeric checkpoint id that names the bundle's directory.

```bash
curl -s -X POST 'http://127.0.0.1:9092/v1/snapshots?shard=0'
# -> 201 {"id":1234,"shard":0}
# Bundle is at <data_dir>/0/snapshots/00000000000000001234/

curl -s http://127.0.0.1:9092/v1/snapshots
# -> [{"shard":0,"id":1234,"taken_at_unix_nanos":...,"size_bytes":...}]
```

A node with N shards needs N calls, and a consistent set means one per shard. Each bundle holds that shard's `arena.bin`, `metadata.redb`, its WAL segments and a manifest with a BLAKE3 per file plus the shard UUID.

The operator ships them:

```bash
aws s3 sync <data_dir>/0/snapshots/00000000000000001234/ \
  s3://my-brain-backups/shard-0/1234/
```

The snapshot worker takes one backup bundle per `[workers] snapshot_interval_sec`.
At the hourly default, seven retained bundles provide about seven hours of
backup history. Replay checkpoints follow `[server] boot_replay_budget_ms` and
leave backup retention alone. Operators use their own tools to ship bundles
off-site.

## 5. Snapshot retention policy

Recommended:

- Keep all snapshots from the last 7 days.
- Keep weekly snapshots for the last 90 days.
- Keep monthly snapshots for the last year.

Storage cost is moderate; the protection is worth it.

## 6. The DR drill

Periodically:

1. Take a current snapshot.
2. Restore it to a separate environment.
3. Verify the restored node works.
4. Document any issues.

Drills surface issues before real disasters. Without drills, DR procedures may not work when needed.

## 7. The DR runbook

When a disaster strikes:

```
1. Confirm the disaster (don't act on a transient outage).
2. Notify stakeholders.
3. Identify the most recent valid backup.
4. Provision recovery environment.
5. Restore from backup.
6. Verify.
7. Switch traffic.
8. Communicate restoration.
```

This is the high-level path; specifics depend on the deployment.

## 8. The "alternate site" preparation

For fast DR:

- Have an alternate site (different data center / region) ready.
- Pre-deploy infrastructure (machines, network, etc.).
- Periodically refresh with current snapshots.

When disaster hits:
- Restore from the most recent off-site snapshot.
- Switch traffic.
- Total downtime: minutes to hours (depending on snapshot transfer time).

## 9. The "secondary node" approach

Run a second Brain on another machine, in another region:

- It receives shipped snapshot bundles on a cadence.
- With its shards stopped, it restores them — restore refuses a live shard with `409 Conflict`, by design, so this is a stop/restore/start cycle rather than a continuous apply.
- It then sits ready, carrying state as of the last bundle it restored.

This costs roughly double the infrastructure and buys RTO, not RPO: the data is still as old as the last bundle.

**It is not a standby, and Brain does not promote it.** There is no replication stream, no heartbeat between the two, and no mechanism that notices the primary is gone. Cutting over is a traffic switch the operator performs, and the two nodes never agree about anything — they are separate deployments, one of which happens to hold a restored copy. Restore is also same-shard only: the bundle's `shard_uuid` must equal the target shard's, so the secondary's shard directories have to be seeded from the primary's rather than freshly initialised.

## 10. The data-only DR

Sometimes only data needs DR; Brain code can be redeployed quickly:

- Data files (arena, WAL, metadata) are backed up.
- The tenant-credential store (`llm_credentials.redb`, at the data-directory
  root) is backed up with them. No shard snapshot contains it.
- Its sealing key (`llm_credential_kek`, same directory) is backed up
  **separately**, somewhere the data backup is not. Together in one archive
  they are plaintext-equivalent for every tenant's provider key; apart,
  neither half is useful alone.
- Brain binary is in version control / artifact storage.

In a disaster:
- Spin up new infrastructure.
- Deploy the Brain version.
- Seed each shard directory, then restore its bundle **with the shard stopped** — `POST /v1/snapshots/<id>/restore?shard=N` with `{"confirm":true}`, which refuses a live shard. Restore is same-shard only, so the bundle's `shard_uuid` must match the target's.
- Place `llm_credentials.redb` at the data-directory root. No shard bundle contains it.
- Restore `llm_credential_kek` from its separate location, or set
  `[llm.credentials] kek` to the same value.
- Start the process. Recovery replays each bundled WAL to its snapshot LSN and rebuilds the derived indexes.

Restoring the store without its key does not degrade quietly — Brain audits the
store at boot and **refuses to start** when it holds credentials that the loaded
sealing key cannot open. That is deliberate: the alternative is a server that
comes up healthy, admits every write, and fails every derivation stage forever
with nothing a tenant or operator would notice.

Total time: a few hours typically.

## 11. What CI covers of this, and what it does not

CI runs the workspace test sweep, which includes the snapshot-and-restore paths and the crash-recovery tests of [`02_crash_recovery.md`](02_crash_recovery.md) §19. That covers the mechanism: bundle integrity verification, the shard-UUID check, the liveness refusal, file placement, and replay-to-snapshot-LSN on the next spawn.

It does not cover the **procedure**. There is no multi-region test environment and no cross-region restore test — shipping bundles off-site, restoring onto different hardware, and switching traffic are all outside the repo, so a regression in those steps is caught only by a drill (§6).

## 12. The "failed DR" path

What if the DR doesn't work?

- The off-site snapshot is corrupt.
- The infrastructure can't be provisioned.
- The restore takes too long.

Mitigations:

- Multiple backup copies (at least 2 off-site destinations).
- Pre-validated restore procedures.
- Capacity reservations for DR infrastructure.

If all fails, data may be permanently lost. The operator's process should plan for this with stakeholders.

## 13. Documentation requirements

For DR:

- Step-by-step procedures.
- Contact lists (who to notify).
- Escalation paths.
- Backup locations and credentials.
- Recovery infrastructure access.

Documentation must be:
- Up-to-date.
- Accessible during a disaster (off-line copies).
- Tested (drills).

## 14. The audit trail in DR

The audit tables help with forensics, within limits worth knowing before relying on them.

They record **extractions and entity resolutions** — not the data-plane write verbs, whose record is the WAL. And they are **not hash-chained**: ordering comes from the UUIDv7 `AuditId` key, and nothing detects tampering with the rows themselves (see [`03_corruption_recovery.md`](03_corruption_recovery.md) §14). So they answer "what did derivation do, and when" and not "was this log altered".

They live in each shard's `metadata.redb`, so a shard bundle carries that shard's. For retention outside the node, export through `GET /v1/audit/export` into storage that provides tamper-evidence itself.

## 15. Communication during DR

During DR:

- Notify users / customers.
- Communicate expected downtime.
- Provide updates as restore progresses.

Clear communication reduces user frustration. Brain doesn't provide tooling; standard incident-management tools (StatusPage, etc.) integrate.

## 16. Post-DR analysis

After restoration:

- Post-mortem.
- Identify root cause.
- Review the DR process — what worked, what didn't.
- Improve procedures.

DR is rare; learning from each instance matters.

## 17. The "incident severity" framing

For incident response, common severity levels:

- SEV-1: full outage; data potentially at risk.
- SEV-2: partial outage; significant impact.
- SEV-3: degraded; minor impact.
- SEV-4: cosmetic; no user impact.

Disasters are typically SEV-1. Procedures, on-call, and communication should match.

## 18. The DR cost analysis

The cost shape, in order of magnitude rather than in prices that go stale:

- Snapshot storage: low. A shard's bundle is roughly its data directory, so the per-shard storage figures in [`../19_benchmarks/02_performance_targets.md`](../19_benchmarks/02_performance_targets.md), Resource Targets §5, are the per-bundle estimate.
- Off-site transfer: moderate, and it sets part of the RPO (§2).
- A second machine (§9): roughly double the infrastructure. It buys RTO only.
- Drills (§6): engineering time, and the cheapest item on the list by a wide margin.

Skipping the first two is what turns a recoverable incident into total loss, because with no replication there is no other copy.

## 19. The "recovery from old snapshot" semantics

If the only snapshot is days old:

- Lots of data loss.
- The space's recent history is gone.
- Application-level recovery: re-encode missing data if available.

For chatbot scenarios, this is recoverable (re-summarize recent conversations). For knowledge bases, it may be a permanent gap.

## 20. The "what cannot be recovered" honest list

Even with good DR:

- Data created between last backup and disaster: lost.
- In-flight operations at the moment of disaster: lost.
- Data that was specifically deleted before the disaster: stays gone (which is correct).
- Tenant LLM provider credentials, when the deployment used a generated
  sealing key: lost, and unrecoverably so. The backup carries the sealed rows
  but never the key (§3a), so the restore holds ciphertext nothing can open.
  Each namespace registers again. Setting `[llm.credentials] kek` ahead of
  time is what moves this out of this list.

Brain's design pushes the "lost" category to be small, but it's not zero. Operators should set expectations accordingly.

---

*Continue to [`07_chaos_testing.md`](07_chaos_testing.md) for chaos testing.*
