# 18.05 Partial Failure Handling

When some shards or components fail but others continue.

## 1. The principle

Brain's design assumes failures are local. A failure in one shard shouldn't take down others.

Brain is a single node, so "local" means per shard:
- One shard may have issues; others continue.
- The connection layer keeps serving requests bound to live shards.

**There is no node tier.** Clustering, replication and failover are not shipped and not planned, so the process is the outermost failure boundary and a lost process is a lost node.

## 2. Single-shard failure

A shard becomes unhealthy:

- Crashes (Glommio executor panics).
- Storage errors (disk failed for that shard).
- Hung worker.

Behavior:
- Operations bound to that shard fail with `ShardUnavailable`.
- Operations on other shards continue normally, **except** a namespace-wide recall, which is fail-closed and fails whole (§8).
- **Brain does not attempt to recover the shard.** There is no in-process restart of a shard's executor and no watchdog; a dead shard thread stays dead until the process restarts (§6).

## 3. The "shard health" detection

**Shard health is binary, and it is reported for the node, not per shard.** There is no five-state health enum: `ShardHandle::is_alive` is the only health signal, and `GET /readyz` aggregates it — ready iff there is at least one shard and **every** shard's executor is still draining requests (`crates/brain-server/src/admin/handlers/readyz.rs:1-17`):

```
GET /readyz  -> 200 {"ready":true,"shards":4,"alive":4}
             -> 503 {"ready":false,"shards":4,"alive":3}
```

`GET /healthz` is narrower still: it answers for the admin accept loop, not for any shard.

`GET /v1/shards` enumerates the configured shards and their ids and **carries no health field at all** (`crates/brain-server/src/admin/handlers/shard/list.rs`). So a reader cannot learn *which* shard died from the admin surface — only that one did, from `/readyz` flipping to `503`, and which one from the shard-scoped log line. A load balancer or orchestrator is the intended consumer: `/readyz` going red drains the node rather than routing requests that cannot be served.

## 4. Per-shard recovery

**Brain performs none of this.** There is no automatic shard recovery: a shard whose executor thread has died is not restarted, not quarantined, and not re-enabled by anything inside the process.

What actually happens:

```
1. The shard's executor stops draining its channel.
2. /readyz flips to 503 for the whole node.
3. Requests bound to that shard fail with ShardUnavailable; a
   namespace-wide recall fails whole (fail-closed).
4. An operator or orchestrator restarts the PROCESS.
5. Startup replays every shard's WAL independently and rebuilds
   each shard's derived indexes.
```

Diagnostics are available before the restart through `POST /v1/diagnostics/profile` and `POST /v1/diagnostics/debug-snapshot`, and the recovery unit is the process, not the shard (§6).

## 5. The "shard quarantine"

**Not shipped.** There is no quarantine state, no repeated-failure counter and no escalation: no `quarantine` mechanism exists anywhere in the engine.

The behaviour a quarantine would provide is partly there by accident of the design: Brain never retries a shard restart, because it never restarts one, so a repeatedly-failing shard cannot produce a restart loop. Requests to a dead shard fail fast with `ShardUnavailable` because its channel is closed, not because anything marked it.

## 6. Operator-triggered shard restart

Restarting a single shard's executor in place — WAL replay bringing it back without touching the other shards — is **not exposed, and not implemented**. The operator-level recovery unit is a full process restart, which replays every shard's WAL independently.

A dead executor is surfaced by `GET /readyz` flipping to `503`, and nowhere else on the admin surface: `GET /v1/shards` reports ids, not health (§3). A per-shard in-place restart would be a convenience, not a correctness requirement — the process restart is already correct.

If the issue is transient (e.g., a stuck task), restart resolves it.

## 7. The "failed shard" client behavior

Clients querying a failed shard see:

- `ShardUnavailable` error.
- The error includes a hint that recovery may be in progress.

Clients can:
- Retry with backoff.
- Fall back to other shards (if data spans).
- Surface to user.

## 8. Cross-shard fan-out: fail-closed, never partial

A namespace-wide RECALL fans the candidate gather out to **every** shard in parallel, merges the pools, and shapes once on the coordinator shard.

If any shard's gather errors, **the whole read fails**:

```
shards 0, 1, 2 -> gather
shard 1 errors

Result: one error frame. ShardUnavailable if the shard is no longer
        accepting requests; otherwise the shard's own error.
```

There is **no `partial: true` flag** on any response, and no partial answer. This is deliberate: a partial result would silently drop a shard's spaces, and the caller would have no way to know which of a tenant's memories were not considered. The tenant wall is enforced per shard on the way in, so the fan-out can never gather another tenant's rows either (`crates/brain-server/src/network/dispatch.rs:1000-1056`).

The client's options are therefore retry or surface the failure. There is nothing to salvage from the response.

## 9. The "graceful degradation" pattern

Some features can degrade gracefully:

- Index maintenance worker stuck → tombstones accumulate in the HNSW and recall quality drifts down. Nothing alerts on it: the detection is the tombstone ratio the stuck worker was supposed to be reading, and `brain_hnsw_recall_estimate` is never emitted.
- Decay worker stuck → salience stops decaying. Functional; decay clamps at `SALIENCE_FLOOR = 0.05` and erases nothing either way, so a stuck decay worker loses no data.
- Extractor / derivation workers stuck → memories are stored and recallable, but the typed graph stops growing. This is the one with user-visible consequence, because statements and relations stop appearing for new writes.
- Consolidation worker stuck → no effect in a default deployment. `[summarizer] backend = "disabled"` in the shipped image and a backend needs a feature-gated build, so no `Consolidated` memory is ever produced regardless.

None of these breaks a request; they stop progress on background work.

## 10. Overload is queueing, not shedding

Under heavy load Brain queues; it does not reject requests to protect itself.

- A shard admits a bounded number of concurrent dispatches. Once the permits are out, the shard parks on its receive channel and requests wait there, served in arrival order.
- Parking the receive parks every request kind on that shard, cheap ones included. In-order service of a saturated shard is preferred to a second scheduling lane with unreasoned starvation behavior.
- Background work yields rather than pausing outright: workers run on a separate task queue with a minority share (250 against the request lane's 1000), so under contention they get roughly a fifth of the core and the request path gets the rest.

Clients see latency, not errors. There is no write or read load-shedder and no general `Overloaded` response: the error code exists, but it is raised only on the SUBSCRIBE path — stream-id exhaustion, the per-server subscriber limit, and consumers too slow to keep up with their change feed.

That is a deliberate trade. Shedding converts a capacity problem into a correctness problem for the caller, who must now decide what a dropped write means. Queueing keeps the answer simple: the write happens, late.

## 11. Embedder failure isolation

If the embedder fails (model unavailable, OOM, etc.):

- A text ENCODE fails; `ENCODE_VECTOR_DIRECT` does not, because the caller supplied the vector.
- A RECALL succeeds on a cached cue and fails on a cache miss.
- Reads by id, graph traversals and the registry verbs are unaffected.

The model is loaded once per process and shared by every shard, so an embedder failure is node-wide rather than per shard — but it does not take the node down: everything that does not need an embedding keeps serving.

## 12. Storage failure isolation

If a shard's storage layer fails:

- Reads on that shard return errors.
- Writes return errors.
- Other shards continue (separate storage).

For multi-shard operations, the failed shard is excluded.

## 13. Network failure isolation

If the network fails:

- New connections fail.
- Existing connections may stall and timeout.
- Internal Brain operations (within process) continue.

Once network heals, normal service resumes.

## 14. Worker failure isolation

If a background worker fails:

- That worker's job isn't progressing.
- Other workers continue.
- Request handling continues.

Workers are independent; one failure doesn't cascade.

## 15. The "blast radius" framing

For each failure type, the blast radius:

| Failure | Blast radius |
|---|---|
| One shard's worker | that worker's background job, on that shard |
| One shard's executor | that shard — plus every namespace-wide recall, which is fail-closed (§8) |
| One shard's storage | that shard, same caveat |
| Embedder | every shard's text ENCODE and every cache-missing RECALL |
| Connection layer | all clients |
| Process | everything |
| Machine | everything |

The process is the outermost row because Brain is a single node: there is no region tier, and nothing survives the machine except the snapshots already shipped off it.

## 16. The "recovery timeline"

For each failure type, expected recovery:

| Failure | Recovery |
|---|---|
| Worker crash | the scheduler's next cycle for that worker |
| Shard executor crash | **a process restart.** Brain does not restart a shard (§4) |
| Brain process crash | a supervisor restart, plus WAL replay and the index rebuilds of [`02_crash_recovery.md`](02_crash_recovery.md) §11 |
| Hardware failure | replacement, then an offline restore on the new machine |
| Disaster | the procedures in [`06_disaster_recovery.md`](06_disaster_recovery.md) |

The times are not in this table on purpose: the only one Brain determines is the startup replay-and-rebuild, and its targets are in [`02_crash_recovery.md`](02_crash_recovery.md) §11, unmeasured. The rest are the operator's provisioning and transfer times.

## 17. The "reduce coupling" principle

Brain reduces coupling across components:

- Shards are independent (no shared mutable state).
- Workers are independent.
- Connection handling is separate from data plane.

When something fails, only its dependents fail. Most of Brain keeps working.

## 18. Dependency failure, without circuit breakers

**There is no circuit breaker anywhere in the engine** — no such mechanism exists for the embedder, for a provider API, or for anything else. A failing dependency fails each call that reaches it; nothing opens a circuit to stop calls from being made.

What bounds the damage instead is admission, not tripping: the per-shard in-flight bound caps how many requests can be waiting on a dependency at once, and the derivation and LLM byte budgets cap what the background stages hold. So a slow dependency shows up as latency against a fixed ceiling rather than as unbounded pile-up.

The one dependency-shaped refusal that does exist is a precondition, not a breaker: a namespace with no registered LLM credential is refused at ENCODE with `LlmCredentialMissing`, before the write lands.

## 19. The "isolated test" pattern

The pattern: inject a failure into one component, verify the others keep serving, verify recovery once it clears.

What exists of it: `crates/brain-storage/tests/io_fault.rs` faults the metadata sink during recovery and checks the error propagates with nothing half-applied, and `crates/brain-server/tests/recall_chaos.rs` tears a shard down with a recall in flight and checks the client sees a clean failure inside a bounded window rather than a hang. Component-level injection against a *running* node is not covered; see [`07_chaos_testing.md`](07_chaos_testing.md).

## 20. The user-facing partial-failure semantics

For agents using Brain:

- A partial failure means some operations work and some don't.
- The agent must handle both states gracefully.
- Brain's errors are clear about which operations failed.

The application doesn't need to model partial node state — just handle errors per operation.

---

*Continue to [`06_disaster_recovery.md`](06_disaster_recovery.md) for DR procedures.*
