# 19.05 Acceptance Test Suite

The structured test suite that v1 must pass for release.

## 1. The structure

Tests are organized into categories:

- **Unit tests** (in-source, per module).
- **Integration tests** (cross-module).
- **End-to-end tests** (full node via wire protocol).
- **Performance tests** (benchmarks).
- **Chaos tests** (failure injection).
- **Soak tests** (long-running).

All categories must pass for release.

## 2. Unit tests

Per-module Rust unit tests:

```bash
cargo nextest run --workspace     # the sweep
cargo test --workspace --doc      # doctests, which nextest does not run
```

Both are required: `nextest` does not execute doctests, so a workspace run that omits the second command leaves every documented example unverified. `just test` runs the pair.

Coverage target: ≥ 70% line coverage on Brain code (excluding test code itself).

Coverage target and the areas it must not miss are design goals: nothing measures line coverage in CI, so the 70% figure is a bar to hold to rather than one that is enforced.

- Wire protocol parsing.
- WAL append and read.
- Arena slot allocation.
- HNSW search.
- Recovery procedures.

## 3. Integration tests

Cross-module tests live in each crate's own `tests/` directory and run in the workspace sweep; there is no `integration_*` naming convention and no separate harness to invoke. The ones that carry this file's weight:

```bash
cargo nextest run -p brain-metadata --test recovery_integration   # WAL records reach metadata
cargo nextest run -p brain-metadata --test recovery_chaos         # truncated / corrupted WAL on replay
cargo nextest run -p brain-storage  --test random_kill            # torn writes at random kill points
cargo nextest run -p brain-storage  --test bit_flip               # in-place corruption of a clean segment
cargo nextest run -p brain-storage  --test io_fault               # a metadata sink that fails mid-recovery
```

## 4. End-to-end tests (E2E)

Full node via wire protocol. These are Rust integration tests against a real server, not a shell harness — they run inside the workspace sweep:

```bash
cargo nextest run -p brain-server
```

Each spins up:
- A real Brain process.
- Multiple concurrent clients.
- Drives various operations.

Verifies:
- Wire protocol correctness.
- Behavior end-to-end.
- Multi-client concurrency.
- Authentication/authorization.

## 5. The "smoke test"

A short, fast check of basic functionality. Two forms of it ship:

- **Release-build smoke** — `cargo build --release --bin brain-server`, part of `just prod-verify` and of CI, which catches a release-only build break that a debug test sweep would miss.
- **Container smoke** — the image-publish workflow starts the built image and waits for its health check to report healthy before the image is pushed, so a container that cannot come up never ships.

The behavioural round trip the steps below describe is covered by the integration tests of §4 rather than by a separate script:

1. Start Brain.
2. Connect a client.
3. ENCODE a memory.
4. RECALL with the same text.
5. Verify the memory is returned.
6. FORGET it.
7. RECALL again.
8. Verify it's gone.
9. Stop Brain.

Run on every PR.

## 6. The "feature parity" tests

For each operation in the spec:
- A test exists.
- It exercises the operation's contract.
- Edge cases are covered.

The list:
The coverage each operation needs, by the shape of its contract rather than by a test count — a count in a spec file drifts the moment someone adds a case:

- ENCODE: basic, with metadata, idempotent retry, credential-missing refusal, error cases.
- RECALL: basic, each filter, with and without text, the membership shape, edge cases.
- PLAN, REASON: known-graph fixtures, depth bounds, cycles.
- FORGET: soft, hard, the grace window, and the cascade. Not a `force_reclaim` case — `ForgetRequest` has no such field, and reclamation is the worker's after the grace window (see [`01_correctness_and_durability.md`](01_correctness_and_durability.md) §13).
- LINK / UNLINK: both directions, symmetric kinds stored both ways.
- TXN_*: begin/commit, begin/abort, reads inside a transaction.
- SUBSCRIBE: stream-id exhaustion, the per-server subscriber limit, a consumer too slow for its feed.
- LLM_CREDENTIAL_*: put / get / delete / verify, scope targeting, permission-bit refusal, transport refusal, non-delegability.
- Admin: every route in the `/v1/*` surface, including the ones that refuse (`restore` against a live shard, a destructive call without `confirm`).

## 7. The "data correctness" tests

Verify data integrity:
- After ENCODE, the data is queryable.
- After FORGET, the data is gone.
- After UNLINK, the edge is gone.
- After restart, all of the above persist.

Each operation has a "round-trip" test: do it, verify the effect, sometimes also verify the inverse.

## 8. The "edge case" tests

For each operation:
- Empty inputs.
- Maximum-size inputs.
- Invalid inputs.
- Concurrent inputs.
- Idempotent retries.
- Authentication failures.

## 9. Concurrency tests

Multi-client scenarios:
- 100 concurrent ENCODEs to the same shard.
- 100 concurrent RECALLs.
- Mixed reads and writes.
- Verify no data corruption, no lost operations.

Run for 10 minutes; verify final state matches expectations.

## 10. Recovery tests

Crash recovery:
- For each persistence operation, kill Brain at random points.
- Verify recovery is correct.
- Run 1000 iterations per operation.

Fault injection during recovery:
- Recovery should be idempotent (multiple attempts converge).
- Test by interrupting recovery itself.

## 11. On-disk format tests

Every persistent artifact carries a format version in its header, and a mismatch is a **refusal, not a best-effort parse**:

- HNSW snapshot: `FORMAT_VERSION = 3`; a differing version returns `HeaderError::UnsupportedVersion` before any payload is parsed, and ahead of the CRC check (`crates/brain-index/src/persistence.rs:53-61,142-163`).
- WAL segment: `WAL_SEGMENT_FORMAT_VERSION_V1 = 1` (`crates/brain-storage/src/wal/segment.rs:56`).
- PQ codebook: `CODEBOOK_FORMAT_VERSION = 1`, written on serialize and refused on decode (`crates/brain-index/src/pq/codebook.rs:223,133,161`).

Tests to hold:
- Load current-format data with the current binary: works.
- Load data whose header version differs: rejected with the version error, naming the version found — never silently reinterpreted under the current layout.
- Corrupt a header's version field and recompute its CRC: still rejected, proving the version gate is independent of the integrity check.

The version check exists so that an incompatible layout fails loudly at open. There is no in-place converter and no conversion tool: a format change means a rebuild of the derived artifact from authoritative state, which §10 of [`06_complete_acceptance.md`](06_complete_acceptance.md) already requires of every derived index.

## 12. Performance tests

The benchmarks defined in [02. Performance Targets](02_performance_targets.md).

**No bench asserts a target, and no bench runs on a schedule.** The perf workflow is manual-dispatch only; every bench reports and leaves regression detection to a machine-local Criterion baseline (see [`04_benchmark_methodology.md`](04_benchmark_methodology.md) §17). Two are singled out only because they are the pair that workflow dispatches and that `just prod-bench` runs locally:

```bash
cargo bench -p brain-planner --bench relation_traverse   # reports p50s for §2.4's paths
cargo bench -p brain-index   --bench lexical_retrieve    # reports p50s for §2.9's paths
```

The rest are operator-run on the same terms:

```
brain-embed       throughput         # embedder latency + concurrent rate
brain-server      embed_contention   # embed vs shard-reactor contention, one executor per shard
brain-server      embed_batch_window # the per-shard embed batch window's widths under load
brain-server      write_path_concurrency
brain-metadata    entity_resolve, statement_ops, relation_ops, schema_ops, audit_ops
brain-extractors  pattern_extract, llm_pipeline
brain-planner     retrieval, vsa_ops
brain-protocol    frame_codec
brain-storage     crc32c
brain-http        router, sse_encoder, end_to_end
```

Three of these carry environment preconditions rather than defaults: `throughput`, `embed_contention` and `embed_batch_window` each need real model weights, so each skips unless an embedding-model directory is named. `embed_contention` is one process per measurement — it reports the intra-op fan-out width the process-wide derivation produced alongside the throughput and shard-side scheduling latency it measures, which is why it is not a Criterion routine. It calls `embed_reactor_safe`, the unbatched helper, so its figure is a per-pass rate; the shard's batch window on the real write path is what `embed_batch_window` exercises.

## 13. Chaos tests

What exists, all of it as Rust integration tests in the ordinary sweep:

- Kill at random points — `crates/brain-storage/tests/random_kill.rs`.
- In-place corruption of a clean WAL segment — `bit_flip.rs`.
- A metadata sink that fails mid-recovery — `io_fault.rs`.
- Truncated / corrupted WAL on replay, and a tombstone without its sidecar — `crates/brain-metadata/tests/recovery_chaos.rs`.
- Atomicity of the `SCHEMA_UPLOAD` write path — `schema_apply_chaos.rs`.
- Shutdown while a recall is in flight — `crates/brain-server/tests/recall_chaos.rs`.
- Wire-protocol fuzz targets — `fuzz/fuzz_targets/` (frame, request, response, schema parser), run through `cargo fuzz`.

Network-failure, memory-pressure and resource-exhaustion injection are **not covered**; see [`../18_failure_recovery/07_chaos_testing.md`](../18_failure_recovery/07_chaos_testing.md) for the full gap list.

## 14. Soak tests

**Not shipped.** No soak harness exists, and no soak run has been done. A soak needs the load driver of [`04_benchmark_methodology.md`](04_benchmark_methodology.md) §3, which does not ship either.

The criteria a soak would check:

- 48 hours of continuous load; a week of moderate load as the longer variant.
- No memory growth past the first hour.
- No accumulating errors.
- No latency drift.

## 15. Compliance tests

For deployments needing compliance:

- Audit log integrity.
- Access control enforcement.
- Encryption at rest (when configured).
- Encryption in transit (TLS).

## 16. Wire-protocol conformance tests

Brain ships no client library; the contract a client must satisfy is the wire protocol itself. The conformance corpus pins that contract:

- **Golden fixtures.** Each fixture is a `(opcode, field-map) → request bytes → response bytes` triple. The request and response payloads are valid CBOR decodable by any standards-conformant CBOR reader — no Brain-supplied library required.
- **Byte-reproducibility.** Under the deterministic profile, encoding a given `(opcode, field-map)` reproduces the golden request bytes exactly, and the same request reproduces the golden response bytes exactly (round-trip byte-for-byte).
- **Cross-client interoperability.** A memory written via one client is readable by any other, because the on-wire bytes are canonical: the fixtures define the one correct encoding, and any conformant client converges on it.

## 17. Documentation tests

Documentation correctness:
- Code examples in docs compile.
- Code examples run and produce expected output.
- Configuration examples are valid.

## 18. Security tests

- Fuzzing the wire protocol.
- Authentication bypass attempts.
- Resource exhaustion attempts.
- Verify Brain handles all gracefully.

## 19. The "release blocker" gating

For release:

```
GATE 1: Unit tests pass (100%).
GATE 2: Integration tests pass.
GATE 3: E2E tests pass.
GATE 4: Smoke test passes.
GATE 5: Performance targets met (or documented exceptions).
GATE 6: Chaos tests pass.
GATE 7: Soak tests pass (at least 48h).
GATE 8: Compliance tests pass.
GATE 9: Documentation tests pass.
GATE 10: Security tests pass (no findings).
```

All gates must pass. Exceptions need explicit waiver from the release manager.

## 20. The CI orchestration

There is one cadence, not four. `.github/workflows/ci.yml` runs on every push to `main` and every PR into `main` or `dev`, and runs the same jobs each time:

- `cargo fmt --all -- --check`.
- `cargo metadata --locked`, proving `Cargo.lock` agrees with the manifest version.
- `cargo build --workspace --all-targets` — which is what compile-checks the benches.
- The test sweep, `--lib --bins --tests`, sequentially linked and single-threaded at runtime because the shard tests each load the embedding model. Benches are deliberately excluded: Criterion harnesses reject `--test-threads`.
- Doctests, clippy with `-D warnings`, and the doc build with `-D warnings`.
- A release-build smoke for `brain-server`.
- Miri on `brain-storage --lib`, and `cargo audit`, as separate jobs.

**There is no nightly, weekly or pre-release workflow.** The perf workflow is manual dispatch and the only other workflows are image publishing and release-please. Anything this chapter describes at a longer cadence — soak, extended chaos, performance verification — is run by a person or not at all.

## 21. Entity layer acceptance

The entity slice of the typed graph carries its own acceptance set; statements, relations and queries carry theirs.

### 21.1 Unit tests

```bash
cargo test -p brain-core knowledge
cargo test -p brain-metadata --lib
cargo test -p brain-protocol --lib
cargo test -p brain-protocol --test conformance
```

Must include:

- One outcome case per **reported** resolver tier — `Exact`, `Alias`, `Embedding`, `Disambiguated`, `Created` (`crates/brain-extractors/src/resolver.rs:187-208`). Five cases, not six: `ResolutionTier::Fuzzy` is **never produced**, so a test asserting it would assert something the resolver cannot return.
- Separately, one case per **step** that reports `Alias`, since one tier covers five distinct mechanisms: the alias index (step 2), trigram fuzzy (4), token-containment coref (5), diminutive coref (6) and retroactive nickname absorption (7). A single `Alias` assertion cannot tell them apart.
- One case for the digit-run guard: `eval-0916` must not resolve onto `eval-0917` through any string-matching step or the embedding auto-alias.
- Resolver adversarial-input cases: Unicode multi-byte, empty / whitespace-only candidates, very-long candidates, and pathological trigram inputs like `"aaaaa..."` — the input class where a trigram index degenerates to a near-full scan.
- `MergeRecord` v2 round-trip (rkyv archive + commit/read).
- `entity_merge_ops::merge_entity` + `unmerge_entity` pre-conditions and happy paths.
- `Person` attribute encode / decode round-trip.
- `ClientErrorEntityExt::entity_error` categorisation.

### 21.2 Integration tests

```bash
cargo test -p brain-server --test knowledge_entity_wire
cargo test -p brain-server --test knowledge_entity_merge_wire
cargo test -p brain-server --test knowledge_entities_phase_exit
cargo test -p brain-server --test knowledge_compat
cargo test -p brain-protocol --test conformance_typed_graph
```

Required to pass:

- Full lifecycle: create → get → update → rename → merge → unmerge → rename → list → tombstone (`knowledge_entities_phase_exit.rs`).
- All 9 wire opcodes end-to-end (`knowledge_entity_wire.rs` + `knowledge_entity_merge_wire.rs`).
- wire-conformance round-trips for every opcode (golden fixtures).
- Schemaless mode regression (`knowledge_compat.rs`) — knowledge tables stay empty when no schema is declared.

### 21.3 Performance benches

```bash
cargo bench -p brain-metadata --bench entity_resolve
```

Targets per [§2.2](02_performance_targets.md) at 100K entities:

- `tier1_exact_lookup`: p50 ≤ 1 ms, p99 ≤ 2 ms.
- `tier1_alias_lookup`: p50 ≤ 1 ms, p99 ≤ 2 ms.
- `tier2_full_resolve`: p50 ≤ 5 ms, p99 ≤ 30 ms.

`entity_resolve` reports; it does not assert. So does every other bench, `relation_traverse` and `lexical_retrieve` included — none asserts a latency bound and none runs on a schedule (§12).

### 21.4 Cross-acceptance

Verify that Brain's existing acceptance suite still passes with the typed graph enabled — `cargo test --workspace` and the existing correctness / performance / durability checks remain green.

---

*Continue to [`06_complete_acceptance.md`](06_complete_acceptance.md) for the combined acceptance gate.*
