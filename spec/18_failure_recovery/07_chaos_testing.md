# 18.07 Chaos Testing

How Brain tests its failure-handling, what ships, and what does not.

## 1. The principle

You can't trust failure-handling code without testing it. What Brain has is a set of **Rust integration tests** that corrupt, truncate, fault-inject and kill against real on-disk state, inside the ordinary `cargo test` sweep CI runs on every PR.

## 2. What is covered, and what is not

| Category | Status |
|---|---|
| Process kills, torn writes | **covered** — `crates/brain-storage/tests/random_kill.rs` |
| Disk I/O failure | **covered at the sink** — `crates/brain-storage/tests/io_fault.rs` faults the metadata sink mid-recovery. Not injected at the syscall or filesystem layer |
| Corruption (bit flips, truncation) | **covered** — `bit_flip.rs`, and `crates/brain-metadata/tests/recovery_chaos.rs` for truncated WAL and a tombstone missing its sidecar |
| Malformed input | **covered** — `fuzz/fuzz_targets/` (frame, request, response, schema parser), via `cargo fuzz` |
| Undefined behaviour in the unsafe byte logic | **covered** — miri over `brain-storage --lib`, its own CI job |
| Shutdown with work in flight | **covered** — `crates/brain-server/tests/recall_chaos.rs` |
| Write-path atomicity under concurrency | **covered** — `schema_apply_chaos.rs`, `random_kill.rs` |
| Network failures (loss, latency, disconnection) | **not covered** at the network layer; an unread peer and a vanished client are covered in `deep_server_edges.rs` (§7) |
| Resource exhaustion (OOM, CPU starvation, disk-full) | **not covered** |
| Time anomalies (clock skew, backward jumps) | **not covered** |
| Concurrency model checking | **not covered** |
| Failure injection against a node under live load | **not covered** |

## 3. The chaos framework

**There is no chaos tool.** No `brain-chaos` binary exists — the workspace has exactly one binary target, `brain-server` — and no harness spins up a Brain instance, drives load against it, injects failures and verifies invariants. Everything in §2's covered column is a `#[test]` against the storage and metadata layers, or against an in-process server, run by `cargo test`.

That shapes what the coverage means: these tests prove the *recovery code* is correct against adversarial on-disk state. They do not prove Brain behaves well while failing **under load**, because nothing drives load. Closing that gap needs the load driver of [`../19_benchmarks/04_benchmark_methodology.md`](../19_benchmarks/04_benchmark_methodology.md) §3, which also does not ship.

## 4. Crash testing

Repeatedly:
1. Start a Brain node.
2. Apply mixed workload (encodes, recalls).
3. At random time during the workload: send SIGKILL.
4. Restart.
5. Verify:
   a. Recovery completes.
   b. All committed operations are durable.
   c. No half-committed state.

The shipped form of this is `crates/brain-storage/tests/random_kill.rs`, which simulates the kill against real WAL and arena files rather than signalling a live process, and runs as part of the sweep. A thousand-iteration campaign against a real process is the part that needs a harness.

The workload must be **concurrent per shard**, not serial. A shard dispatches several requests at once, so WAL append order and commit order can differ, and the interesting crash window is exactly the one a serial workload cannot produce: a kill while an early-appending write is still uncommitted and a later-appending one has already committed. A durable watermark that published a maximum rather than a contiguous prefix would pass every serial iteration of this test and lose the early write on the concurrent one.

## 5. The "kill at every byte" exhaustion

A design goal, not a suite that exists: kill after every byte of a WAL write, every metadata write, and so on, to cover torn writes exhaustively. It would need dedicated infrastructure and would not belong in a per-PR run.

What ships instead samples that space rather than exhausting it: `random_kill.rs` truncates at random offsets and `bit_flip.rs` corrupts in place, both against real segments.

Each iteration:
- Apply a single operation.
- Kill at byte N of the WAL write (or other persistence operation).
- Recover.
- Verify state consistency.

Catches issues at the boundary between "operation succeeded" and "didn't quite finish".

## 6. Disk fault injection

**No filesystem-level fault injection ships.** There is no FUSE layer, no `iox`, no `pfault` — so injected I/O errors at chosen byte offsets and injected slow I/O are both uncovered.

What ships is one layer up: `crates/brain-storage/tests/io_fault.rs` models a healthy WAL with a failing downstream sink, and checks that `recover` propagates the error rather than swallowing it and that **no record past the failure point reaches the sink** — no half-applied state. Corrupted reads are covered separately by the CRC paths that `bit_flip.rs` exercises.

The properties the uncovered half would check remain the right ones: a failed I/O detected by its error code, corruption by CRC, and a response that fails the operation or halts rather than returning wrong data.

## 7. Network fault injection

**Not covered at the network layer.** No `tc` setup and no packet loss or latency injection. Two peer faults are driven over a real socket in `crates/brain-server/tests/deep_server_edges.rs`: a peer that stops reading (`an_unread_peer_is_closed_at_the_write_deadline_and_its_transactions_are_swept`, `a_stalled_writer_wakes_a_reader_waiting_for_the_next_request`) and a client that vanishes mid-write (`a_write_whose_client_vanished_is_applied_once_or_not_at_all`).

The timeouts a network-fault suite would be verifying are `ConnectionLimits` defaults in the binary, not config keys:

- `read_timeout` (30 s) — the rest of a frame must follow its first byte within it.
- `write_timeout` (30 s, the same window) — a socket write or flush that accepts no byte within it closes the connection; any accepted byte restarts it, like nginx's `send_timeout`. On expiry the writer wakes the reader, one `timeout` close is counted, and the connection's open transactions are swept.
- `auth_timeout` (30 s from TCP accept) — covers TLS, HELLO/WELCOME and AUTH together.
- `idle_timeout` (300 s before the server emits a ping) and `ping_timeout` (30 s for the pong).
- `shutdown_drain` (30 s) — in-flight requests drain on shutdown, after which the writer gets one `write_timeout` to flush, so a connection's shutdown budget is drain + write = 60 s.

## 8. Resource exhaustion

**Not covered.** No cgroup-based test suite exists.

Worth knowing before planning one, because it changes what the test would assert: Brain has **no load shedder and no memory-pressure backoff**. In-flight memory is bounded up front by the per-shard admission permits and the derivation and LLM byte budgets, and nothing watches total usage. Under a cgroup memory limit, exceeding it means the OOM killer, not a graceful refusal — so the property to test is that the budgets hold steady-state usage *below* the limit, not that Brain degrades at it.

## 9. Time anomalies

**Not covered, and there is no clock to mock.** No `FakeClock` type exists; the engine reads wall time directly. So no test exercises a clock jumping backward, and the claim that ordering survives one is unverified.

The structural reason it is expected to hold is worth stating separately from the testing gap: ordering on the write path comes from the LSN sequence and the slot counter, both monotonic counters in the shard, not from timestamps. Wall time is recorded on rows — `created_at`, `tombstoned_at`, `last_active` — and that is where a backward jump would show, in salience decay and in the grace-window comparisons that drive reclamation.

## 10. Concurrency testing

What ships:
- **miri**, over `brain-storage --lib`, as its own CI job. It checks the unsafe byte logic — slot and record layout, CRC coverage — and the modules it cannot model (mmap, `fallocate`, the WAL's file I/O) are gated behind `cfg(not(miri))` and covered by the ordinary test job instead.
- Concurrent stress inside the integration tests, where a shard dispatches several requests at once.

**`loom` is not in use.** No crate depends on it, so the concurrency model is not machine-checked, and the two properties below rest on the integration tests plus review.

Two per-shard properties need direct coverage, because neither is enforced by a lock that a tool would notice:

- **The commit region holds no await.** Violating it deadlocks the shard rather than corrupting anything, so the symptom is a hang under concurrent load — which a test must drive concurrently to see at all.
- **The durable watermark is a contiguous prefix.** Exercise reservations resolving out of order (commit a later range first and check the frontier stays below the earlier one), abandonment (a failed range must not block a later commit from closing the prefix across it), and ranges that are never reserved at all (checkpoint and subscribe-event records must not hold the frontier down).

## 11. Corruption injection

Programmatic:
- Flip random bits in WAL files.
- Truncate WAL files at random points.
- Corrupt metadata file.

Brain should:
- Detect via CRC.
- Refuse to continue / fail safely.
- Log appropriately.

## 12. The invariant checker

**There is no continuous invariant checker**, in tests or in production. Individual tests assert the invariants they care about at their own end state; nothing runs alongside and watches.

One of the invariants often written down for a system like this is also simply false here, and a checker built on it would fire constantly: **"each metadata row has a corresponding arena slot" does not hold.** The live encode path never writes the arena, so every memory written since the last restart has a redb row and no arena slot. The relationship is one-directional and only after a restart.

The invariants that do hold, and that a checker could assert:

- Every live HNSW node corresponds to a live redb memory row — which is exactly what a rebuild from redb re-establishes.
- A reclaimed slot's id is never re-minted below the version recorded in `SLOT_VERSIONS`.
- The durable watermark is a contiguous committed prefix, never a maximum (§10).

## 13. The "expected" vs "unexpected" failures

Some failures are expected:
- A killed Brain process, when restarted, should recover — including a kill between a WAL fsync and the matching metadata commit, which must replay rather than vanish.
- Heavy load should queue, not fail: a saturated shard parks its receive and serves in arrival order.

Unexpected failures (panics, hangs, data loss in non-DR scenarios) are bugs.

The chaos suite distinguishes:

- ✓ Failed safely: expected.
- ✗ Crashed unexpectedly: bug.
- ✗ Lost data: bug.
- ✗ Returned wrong results: bug.

## 14. The "production-like" testing

Chaos tests should match production:

- Realistic data sizes.
- Realistic concurrent loads.
- Realistic operation mix.
- Realistic configurations.

Synthetic, undersized tests miss bugs that surface only at scale.

## 15. The CI cadence

There is **one cadence**, not four. Every chaos test in §2 runs in the per-PR sweep, because they are ordinary `#[test]`s; there is no nightly, weekly or pre-release workflow to put a longer suite in. The repo's workflows are CI, image publishing, release-please, and the manual-dispatch perf run.

`cargo fuzz` is the one piece run by hand rather than by CI: the targets live in `fuzz/fuzz_targets/` with a corpus beside them, and a fuzzing campaign is a person's decision about how long to run.

## 16. The "production chaos" (advanced)

Some teams run chaos in production:

- Random shard restarts.
- Synthetic load tests.
- Latency injection.

Brain ships no production-chaos tool and no integration with one. A deployment wanting this builds it outside Brain, against the admin surface and the process lifecycle — and should know that Brain will not help it recover: there is no shard restart, no quarantine and no failover, so a randomly killed process is an outage until a supervisor restarts it.

## 17. The "game days"

Periodically, ops teams practice DR:

- Take a deployment.
- Inject a major failure.
- Recover.
- Document.

Game days ensure:
- DR procedures work.
- The team knows them.
- Tooling is in place.

Brain provides the snapshot and restore mechanism; the practice is the team's. [`06_disaster_recovery.md`](06_disaster_recovery.md) §6 is the drill, and §11 there records which parts of it CI covers — the mechanism, not the procedure.

## 18. The chaos as documentation

The tests document expected behaviour, and each sentence below is backed by one:

- "Killed mid-write, recovery succeeds" — `random_kill.rs`.
- "A failing metadata sink surfaces as an error with nothing half-applied" — `io_fault.rs`.
- "A bit flip in a clean segment is caught by CRC, not replayed" — `bit_flip.rs`.
- "Shutdown with a recall in flight gives the client a clean failure inside a bounded window, not a hang" — `recall_chaos.rs`.

A sentence with no test behind it is a claim, not documentation — which is why §2 separates the two columns.

## 19. The "regression"

When a bug is found and fixed:

- Add a chaos test that reproduces it.
- Verify the fix passes.
- Add to the regression suite.

This prevents the bug from returning.

## 20. The honest claim

Brain's chaos coverage is **deep on the storage layer and absent elsewhere.** The WAL, the arena, recovery and the write path's atomicity are tested against adversarial on-disk state, by tests that run on every PR. Network faults, resource exhaustion, clock anomalies and failure-under-load are untested, and there is no tool to test them with.

So the claim worth making is narrow: committed data survives the failures in §2's covered column, reproducibly. Everything outside that column is reasoned from the design, not demonstrated.

Beyond that: bugs slip through tests, real conditions differ from test conditions, and edge cases compound. Monitoring and the procedures in this chapter are the second line of defense, and with no failover they are the only one.
