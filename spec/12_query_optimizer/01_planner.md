# 12.01 Planner

> **TL;DR.** A request flows through a fixed lifecycle: parse + validate → plan → execute → marshal response. Planning is decision-rule based (no cost-based optimization, no rewriting), targets under 100 µs, and produces a predictable execution profile.

## Planner Overview

The planner converts a typed request into an execution plan. This file describes its architecture and decision-making.

## 1. The planner's input

A planning function takes **its own verb's** typed request plus the planner
context. There is no `enum Request` and no central dispatch: each handler calls
the function for the verb it serves, so nothing has to be kept in step with the
request types (§10).

Each request type carries its own parameters — cue text, bounds, filters,
idempotency key. The authoritative field lists are in
[04. Wire Protocol](../04_wire_protocol/05_frame_layouts.md) and, per verb, in
[`02_per_op_planning.md`](02_per_op_planning.md).

## 2. The planner's output

Each function returns its own plan struct. `ExecutionPlan` is the uniform type
those structs wrap into when a caller wants one value across verbs — **five**
variants, one per cognitive operation:

```rust
pub enum ExecutionPlan {
    Encode(EncodePlan),
    Recall(RecallPlan),
    Plan(PathPlan),      // the PLAN cognitive op; `PlanPlan` would read as a plan of a plan
    Reason(ReasonPlan),
    Forget(ForgetPlan),
}
```

Admin, txn and subscribe plans are deliberately absent: their lifecycles do not
fit the cognitive-operation shape.

Every plan struct carries an `estimated_cost_ms` the cost model filled in, and
the plan is a description of what to do, not the doing itself.

## 3. The planner's logic

Four verbs have a planning function. Each takes the typed request plus the
planner context and returns that verb's plan struct, all under
`crates/brain-planner/src/planner/`:

```rust
plan_encode_inner(&EncodeRequest, &PlannerContext) -> Result<EncodePlan, PlanError>  // encode.rs:50
plan_forget_inner(&ForgetRequest, &PlannerContext) -> Result<ForgetPlan, PlanError>  // forget.rs:19
plan_path_inner  (&PlanRequest,   &PlannerContext) -> Result<PathPlan,   PlanError>  // path.rs:22
plan_reason_inner(&ReasonRequest, &PlannerContext) -> Result<ReasonPlan, PlanError>  // reason.rs:23
```

These functions:

1. Validate the request — the first statement of each is its validation call
   (`encode.rs:54`, `forget.rs:23`, `path.rs:23`, `reason.rs:27`).
2. Estimate the cost and check it against the budget; an over-budget request is
   refused here with `PlanError::QueryTooExpensive`.
3. Fill the plan's step structs — `ef`, candidate counts, traversal depth and
   width, which sub-RECALLs the plan embeds.
4. Return the plan with its `estimated_cost_ms`.

Routing is not among them: `shard` is filled with `0` on every plan, because a
space's data lives on exactly one shard and the connection layer resolved it
before the handler ran. Each function is straightforward; there is no global
optimizer.

Every one of them is called from the live handler, and the two halves of the
plan→execute split are used differently per verb:

- **PLAN and REASON use both halves.** The handler plans, then hands the plan
  to the executor: `crates/brain-ops/src/handlers/plan.rs:41` and
  `crates/brain-ops/src/handlers/reason.rs:53`.
- **ENCODE and FORGET use the planner as a validation gate.** The handler
  calls it for the validation and bounds and then does the work itself.
  `plan_encode_inner` at `crates/brain-ops/src/handlers/encode.rs:151` and
  `:964` binds the plan to `_`; `plan_forget_inner` at
  `crates/brain-ops/src/handlers/forget.rs:30` discards it the same way, while
  `:192` keeps the plan it returns.

**RECALL plans inside its own handler.** There is no planning function for it
under `planner/`: `crates/brain-ops/src/handlers/recall.rs` is a ~6,200-line
pipeline (its tests start at `:4065`) that owns its own planning, because what
it decides does not fit the shape above. It carries a candidate-pool budget
deliberately decoupled from the caller's answer cap, so the membership band in
`build_membership` (`:1316`) decides over the full filtered pool instead of a
window pre-truncated to that cap (`RECALL_CANDIDATE_POOL`, `:64-73`, fed to
the retrieval executor by `build_planner_request` at `:3734`); cross-shard pool
merging by Reciprocal-Rank-Fusion over within-shard ranks, the one
cross-shard-comparable signal (`merge_recall_pools`, `:590`); anchor and
kind-presence abstention (`:736`, `:773`); and its own recall metrics
(`record_recall_metrics`, `:708`, called at `:296` and `:335`).

Where that handler and a standalone planning function would disagree, the
handler's rule is the one that holds. `max_results` is **clamped**, not
refused: `0` is its documented "use the server default" sentinel
(`DEFAULT_RECALL_RESULTS = 50`, `recall.rs:62`) and the cap is a safety bound
(`MAX_RECALL_RESULTS = 1000`, `:56`), so `normalize_recall_request` pulls any
value into `[DEFAULT, MAX]` (`:369-374`). A gate threshold has no such
sentinel — every value in `[0, 1]` is meaningful, so one outside it is a
mistake rather than a shorthand — and is therefore refused
(`validate_probability`, `:345`, applied to `confidence_threshold` and
`salience_floor` at `:366-367`). The same function also forces
`include_text = true` (`:375`), so a caller cannot ask for ids alone.

## 4. The planner context

`PlannerContext` is two fields and nothing else
(`crates/brain-planner/src/context.rs:16-20`):

- `config: PlannerConfig` — `default_ef_search` 64, `max_ef_search` 500,
  `max_candidates_per_search` 1000, `cost_budget_ms` 1000.0, `max_k` 1000,
  `max_edges_per_encode` 64, `max_traversal_depth` 10, `max_plan_results` 100,
  `max_branches_explored` 32. All compile-time defaults; no TOML section
  deserializes into this struct.
- `stats: ShardStats` — memory count, tombstone count and ratio, last HNSW
  rebuild, rolling average search and encode latency. **All zeros in every
  deployment**; see [03. Cost estimation](03_cost_estimation.md) §10.

The space's registry row is **not** in the context. Quota access is deferred
until the wiring is added, so the planner enforces no quota.

The planner has no access to the storage layer. Planning is computation only;
no I/O.

## 5. The planner's invariants

For every request:

- Plan time under 100 µs. A design target, never measured.
- Deterministic given the same request and context. No randomness, no clock
  read, no storage read.

Determinism is what lets the planner be invoked synchronously without yielding
the executor's task, and it is what lets `plan_*_inner` be unit-tested against
a `PlannerContext::default()`.

## 6. Decision-making style

The planner uses fixed rules, not search. The beam picker is representative:
start at `default_ef_search`, bias up for a large index, for a large `k` and
for a tombstone-heavy shard, divide by a low selectivity, cap at
`max_ef_search`. The exact ladder, and which of its biases can actually fire,
is in [03. Cost estimation](03_cost_estimation.md) §4.

No ML, no probing, no cost minimization across alternatives. The coefficients
are hand-tuned constants; if one is wrong it is edited, and the formulas stay.

## 7. The fast-path predicate

The cost model exposes one:
`is_simple_recall(k, no_filter, eventual_consistency)`, true for `k <= 20` with
no filter. It is a predicate a caller can use to skip estimation; it is not a
separate planning path, and the RECALL handler does not consult it.

There is no second code path through the planner. A plan is built the same way
every time, which is where the predictability comes from.

## 8. The plan as a value

The plan is an immutable value passed from planner to executor. This:

- Lets the planner and executor be tested independently.
- Lets `brain_planner::explain` render the plan for `QUERY_EXPLAIN`.
- Would allow plan caching or replay, neither of which is implemented.

## 9. The planner doesn't do work

Embedding, storage I/O, and HNSW search aren't part of planning. The planner only describes them.

This separation matters because:

- Planning is synchronous (no yielding).
- Execution is asynchronous (yields all over).

If planning did I/O, the planner would be async, and request handling would have more layers of indirection.

## 10. The planner's API

There is no planner object. Each verb's planning function is a free function
over `(&Request, &PlannerContext)`, and the config it reads is a field on that
context alongside the shard statistics
(`crates/brain-planner/src/context.rs:16-20`):

```rust
plan_encode_inner(&req, &ctx)?  // -> EncodePlan
plan_forget_inner(&req, &ctx)?  // -> ForgetPlan
plan_path_inner  (&req, &ctx)?  // -> PathPlan
plan_reason_inner(&req, &ctx)?  // -> ReasonPlan
```

A handler calls the function for its own verb directly rather than dispatching
on a request enum, so there is no central `match` to keep in step with the
request types.

`ExecutionPlan` (`crates/brain-planner/src/plan/mod.rs:32-46`) is the uniform
plan type those structs wrap into when a caller wants one value across verbs.
It carries one variant per plan struct, `Recall(RecallPlan)` among them
(`:39`); admin, txn and subscribe plans are deferred, since their lifecycles
differ (`:34-35`). `RecallPlan` (`crates/brain-planner/src/plan/recall.rs:12`)
is a live type on both counts: as that variant, and through its step structs,
which `RecallSubStep` (`plan/common.rs:50-61`) reuses to embed a sub-RECALL
inside a higher-level plan — `PathPlan`'s `starting_recall` and `goal_recall`
(`plan/path.rs:29`, `:31`) and `ReasonPlan`'s `base_recall`
(`plan/reason.rs:29`), each built by its own planner
(`recall_substep_for`, `planner/path.rs:106-150` and
`planner/reason.rs:126-165`).

Synchronous. Pure given input and context. Easy to unit-test:
`crates/brain-planner/tests/plan_reason_regressions.rs` calls
`plan_path_inner` (`:313`, `:342`) and `plan_reason_inner` (`:398`, `:449`,
`:478`, `:532`) against a `PlannerContext::default()` and asserts on the
returned struct.

## 11. The planner doesn't know about networks

The planner doesn't deal with TCP, with retries, with timeouts. It doesn't know whether the executor will run subqueries on the same machine or across the network. The plan is at a level of abstraction above transport.

The executor maps shard references to actual destinations: same-machine (direct call) or cross-machine (RPC). The plan just says "search shard X".

## 12. Static vs dynamic planning

The planner does **static** planning: it decides everything based on the request and pre-computed session. It doesn't:

- Issue test queries to the storage to gauge cost.
- Run a small portion of the work and decide based on early results.
- Adapt during execution.

These would be "dynamic" planning. The simpler static approach suffices for Brain's workloads.

The executor does not re-query with a wider beam when a search returns too
few results, and no alternative branch in the plan says to. A recall's beam is
resolved once, in the semantic retriever, from the configured `ef_search`, the
request's `top_k` and the `ef_factor` — and optionally from index occupancy when
`[retrieval] ef_occupancy_scaling` is on. That resolution happens before the
search, not after it.

## 13. The planner and observability

The planner emits **one** log line: a `warn` on `brain_planner::budget` when an
estimate exceeds the 100 ms threshold. It does not log the plan, the chosen
parameters or its own latency.

The way to see a plan is to ask for it: `QUERY_EXPLAIN` returns the rendered
plan including its `estimated_cost_ms` without executing anything, and
`QUERY_TRACE` returns what an executed query actually did.

## 14. Future enhancements

Possible enhancements (deferred):

- Plan caching: same request shape → cached plan.
- Cost-based plan selection across alternatives.
- Adaptive learning: track per-shard recall vs ef and tune.

The simple rules suffice for current workloads.

---

## Request Lifecycle

The full lifecycle of a request, from connection to response.

## 1. The phases

```
1. Receive frame
2. Validate frame
3. Decode payload
4. Enforce quotas
5. Plan
6. Execute
7. Marshal response
8. Frame response
9. Send response
```

Each phase has its own concerns; failures at any phase result in error responses.

## 2. Phase 1: Receive frame

A connection task reads bytes from the TCP socket and assembles a frame:

- Read the 32-byte fixed header.
- Validate header CRC.
- Read the payload bytes (length specified in header).
- Validate payload CRC.

If validation fails, the connection is closed (the protocol is corrupted).

Latency: < 50 µs typically (network-dependent).

## 3. Phase 2: Validate frame

Higher-level frame validation:

- Magic, version, opcode are all valid.
- Payload length is within limits.
- Stream ID is acceptable.
- The session is in a state where this frame is allowed (e.g., not in handshake).

If validation fails, an error response is sent on the same stream.

## 4. Phase 3: Decode payload

The payload is CBOR-decoded into a typed request:

- `Request::Encode(EncodeRequest)`, etc.

Decoding parses the CBOR payload into the typed request the planner needs.

If decoding fails (malformed payload), an error response is sent.

## 5. Phase 4: Admission

What bounds a connection's load is the connection layer, not a quota check in
the planner:

- `max_concurrent_streams` per connection, default 1024, so a client cannot
  submit unboundedly many in-flight requests.
- A shard's in-flight dispatch permits, derived from the WAL group-commit batch
  budget ([05. Runtime](05_runtime.md) §3). A saturated shard parks its receive
  loop, which is where backpressure comes from.

Exceeding either is reported with `StreamLimitExceeded` or `Overloaded`; the
planner enforces no quota of its own (§4).

## 6. Phase 5: Plan

The planner runs (see [`01_planner.md`](01_planner.md)).

Output: that verb's plan struct, for the four verbs that have a planning
function. RECALL skips this phase; its handler plans as it executes.

If planning fails — an out-of-range parameter, or an estimate above
`cost_budget_ms` — an error response is sent and no work is done.

Latency target: under 100 µs.

## 7. Phase 6: Execute

The executor runs the plan. The work depends on the request kind:

- ENCODE: embed cue, allocate slot, append WAL, fsync, apply, ack.
- RECALL: embed cue, search HNSW, lookup metadata, filter, sort.
- PLAN/REASON: compose multiple RECALLs and edge traversals.
- FORGET: tombstone, ack.
- LINK/UNLINK: edit edge tables.
- ADMIN: per-operation logic.

This is the bulk of the request's latency.

## 8. Phase 7: Marshal response

The execution produces internal data structures (memories, edges, etc.). The marshaller converts them to the wire-protocol response shape.

For RECALL: each result is `(memory_id, score, optional_text, optional_metadata)`.

The marshaller doesn't do work; it copies and rearranges. Fast.

## 9. Phase 8: Frame response

The response payload is CBOR-encoded. The 32-byte frame header is filled in:

- Magic, version, opcode (the response opcode), flags.
- Stream ID matching the request.
- Payload length and CRC.
- Header CRC.

Frame size limits apply: payloads beyond ~16 MiB must be chunked. For RECALL with K=10 and short texts, payloads are typically < 100 KB; far below the limit.

For larger responses (text-heavy, K=1000), the executor may stream multiple frames on the same stream ([04. Streaming](../04_wire_protocol/06_streaming.md)).

## 10. Phase 9: Send response

The framed response is queued for the connection task to send. The connection task:

- Writes bytes to the TCP socket.
- Handles backpressure (if the socket buffer is full, waits).
- May coalesce multiple responses on the same connection.

Latency: < 100 µs typically.

## 11. The cooperative-yield discipline

Each phase yields to other tasks:

- Between phases.
- During phase 6 (execute), at every I/O point.

This lets the executor's task share its core with other request handlers. No phase blocks the core for more than a few microseconds without yielding.

## 12. The request-flow timing

Design targets, not measurements. For a typical RECALL:

| Phase | Latency |
|---|---|
| 1. Receive frame | 20 µs |
| 2. Validate | 5 µs |
| 3. Decode | 5 µs |
| 4. Quotas | 2 µs |
| 5. Plan | 30 µs |
| 6. Execute | 8-12 ms (embed dominated) |
| 7. Marshal | 50 µs |
| 8. Frame | 20 µs |
| 9. Send | 50 µs |
| **Total** | **~10-15 ms** |

The non-execute phases are <0.5 ms total. Execute dominates.

## 13. The error path

If any phase fails:

```
on error in phase N:
    1. Build error response: ErrorResponse {
         code: <wire-protocol error code>,
         message: <human-readable>,
         stream_id: <matching request>,
       }
    2. Frame and send.
    3. Log the error with structured fields.
    4. Increment per-error-code counter metric.
```

The response uses the same stream as the request, with the error opcode. The client sees a structured error response.

## 14. The success path

```
on success:
    1. Build response (specific to request type).
    2. Frame and send.
    3. Log success with structured fields (latency, size).
    4. Increment per-operation success counter.
```

## 15. The streaming case

For SUBSCRIBE and other streaming responses:

- Phase 8-9 are repeated for each frame in the stream.
- The stream is open until the client closes it or an error occurs.
- Each frame is independently framed and sent.

The lifecycle for a streaming request is the same; the response phase is just iterated.

## 16. The transactional case

For TXN_BEGIN/TXN_COMMIT brackets:

- TXN_BEGIN is its own request lifecycle.
- Operations within the transaction are their own request lifecycles, all carrying the transaction ID.
- TXN_COMMIT ties them together.

Each operation is independently planned and executed; the transaction abstraction is at a higher level (see [05. Operations](../05_operations/00_purpose.md) §Transactions).

## 17. The retry from the client

If a client doesn't get a response (network drop), it may retry the request. Brain's idempotency table ([10. Metadata](../10_metadata/00_purpose.md)) handles retries:

- Phase 4 (or 5, depending on implementation) checks the idempotency table.
- If a duplicate, the cached response is returned (skip phases 6-7).
- The same response is framed and sent.

The client can't distinguish a fresh response from a replayed one; both are correct.

## 18. The connection lifecycle (above this)

Connection handling (TCP accept, TLS handshake, protocol handshake) happens before any request is received. The connection is shared across multiple requests; each request has its own stream ID.

After the connection is established, requests flow through the lifecycle described here. The connection persists across many requests.

---

*Continue to [`02_per_op_planning.md`](02_per_op_planning.md) for per-operation planning.*
