# 12. Query Optimizer

> **TL;DR.** Four verbs — ENCODE, FORGET, PLAN and REASON — have a planning function that validates the request, bounds its estimated cost and returns a plan struct. **RECALL has none: it plans inside its own handler.** Planning is decision-rule based — no cost-based optimization, no query rewriting — and its budget is a design target of under 100 µs, not a measurement. The executor runs PLAN and REASON: embed the cue, search HNSW, read metadata, fuse the lanes, marshal the response. The crate also hosts the VSA module: the 512-dim HRR algebra (bind / bundle / unbind), whose executor consumer is REASON, and a 384-dim semantic-centroid helper both PLAN and REASON use. Predictable latency, no surprise plans.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Implementers of the request-handling pipeline |
| Voice | Hybrid (rationale + normative) |
| Depends on | [04. Wire Protocol](../04_wire_protocol/00_purpose.md), [08. Storage](../08_storage/00_purpose.md), [09. Indexing](../09_indexing/00_purpose.md), [10. Metadata + Graph Store](../10_metadata/00_purpose.md) |
| Referenced by | [05. Operations](../05_operations/00_purpose.md) |

## What this spec defines

The pipeline that converts a wire-protocol request into a sequence of operations against the storage layer (arena, WAL, metadata, ANN), and assembles the response.

The two halves:

- **Query planner** — chooses how to satisfy a request. Picks ef_search values, decides between fast paths and slow paths, plans cross-shard fan-out.
- **Execution engine** — runs the plan. Concurrency, batching, error handling.

This document specifies how Brain plans and executes requests. It bridges between the wire protocol (which defines what comes in and goes out) and the storage layer (which holds the durable state).

## What this document covers

- The lifecycle of a request from receipt to response.
- The planner — how Brain chooses an execution strategy.
- The executor — how Brain runs that strategy.
- Cost estimation, fan-out, and merging across shards.
- Concurrency between operations on a shard.
- Failure handling at the planner/executor level.

## What this document does not cover

- **Connection management.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).
- **Operation semantics.** Defined in [05. Operations](../05_operations/00_purpose.md).
- **Sharding decisions.** Defined in [16. Sharding](../16_sharding/00_purpose.md).
- **Background work.** Defined in [15. Background Workers](../15_background_workers/00_purpose.md).

## 1. The role of planning

A planning function answers a narrow set of questions about the request it is handed:

- Is the request well-formed and within its declared bounds?
- Does the cost model's estimate fit the budget, or is the request refused as too expensive?
- How deep and how wide may a traversal run (PLAN / REASON)?
- Which sub-RECALLs does the plan embed, and with what limit?

Three decisions a reader might expect here are made elsewhere or not at all. A
RECALL's HNSW beam (`ef`) is resolved in the semantic retriever, not by the
planner. There is no exact / brute-force search to choose HNSW over. And
`include_text` is not a choice: RECALL forces it on for every request.

The inputs are the request's own parameters and the planner context — a
`PlannerConfig` and a `ShardStats`. The planner reads no storage.

## 2. The role of execution

Once the plan is chosen, the executor runs it:

- Issue read transactions on the metadata store.
- Call the embedder to compute the query vector.
- Call HNSW search.
- Fuse the per-retriever lanes.
- Apply filters.
- Marshal results into a response.

The executor handles concurrency: a namespace-scoped recall's per-shard
subqueries run in parallel, and the lanes of one recall are joined rather than
awaited in turn. Embedding and HNSW search do not overlap — the search needs the
vector the embed produced. The arena is not on this path: it is read once per
restart, to rebuild the HNSW.

## 3. The pipeline shape

```
[Connection layer]         (04. Wire Protocol)
      │
      ▼ (request frame)
[Validation + parsing]
      │
      ▼ (typed request)
[Planner]                  (this document)
      │
      ▼ (execution plan)
[Executor]                 (this document)
      │
      ├─→ [Embedder]       (07. Embedding Layer)
      ├─→ [Storage layer]  (08. Storage / 10. Metadata)
      └─→ [Result merger]
      │
      ▼ (response)
[Response framing]
      │
      ▼ (wire frame)
[Connection layer]
```

Only PLAN and REASON traverse the whole shape. ENCODE and FORGET call their
planning function as a validation and bounds gate and then do the work in their
own handler; RECALL plans and executes entirely inside its handler (§8).

## 4. Latency budget

Every figure in this table is a **design target**, not a measurement. No
percentile in this chapter has been measured. For a typical RECALL with K=10:

| Stage | Latency budget |
|---|---|
| Validate + parse | < 10 µs |
| Plan | < 100 µs |
| Embed cue | 5-10 ms |
| HNSW search | 1-2 ms |
| Metadata lookup (per result) | 1-5 µs × K |
| Filter and merge | < 100 µs |
| Frame and send | < 50 µs |
| **Total** | **~10-15 ms** |

The embedder dominates. Other stages are a small fraction of the total. The planner aims to not become a meaningful part of the latency.

## 5. Throughput target

Design targets, not measurements. Per shard, sustained throughput:

- ENCODE: ~1K-5K/sec (limited by group commit and embedder).
- RECALL: ~5K-20K/sec (limited by embedder and HNSW).
- LINK / FORGET: ~5K-10K/sec (limited by group commit).

Across all shards (multiple shards in parallel): roughly N × shard throughput, where N is the number of cores.

## 6. The simplicity preference

The planner is intentionally simple compared to a SQL query optimizer. Brain does not have:

- Cost-based optimization with statistics.
- Query rewriting.
- Multi-stage plans with intermediate materialization.

Instead, Brain uses:

- Decision rules: "if the request has X, do Y".
- A small cost estimator that bounds a request against a budget, and that offers
  `pick_ef` and `over_factor` helpers. Nothing on the RECALL path calls either;
  their live callers are PATH and REASON planning.
- Predictable execution.

The target is planning under 100 µs with no surprise latency from the planner.

## 7. The "no surprise" principle

A request's latency should be predictable. Two requests with the same shape should have similar latency. The planner doesn't introduce variance through complex decision-making.

When the planner has multiple options, it picks based on simple, stable rules. Adaptivity is in the executor (e.g., re-querying with higher ef if too few results), not in the planner's strategy choice.

## 8. The relationship to operations

Four of the five core operations — ENCODE, FORGET, PLAN and REASON — have a
planning function under `crates/brain-planner/src/planner/`. RECALL does not:
its planning lives in `crates/brain-ops/src/handlers/recall.rs`, and where that
handler and a standalone planning function would disagree, the handler's rule is
the one that holds. Subsequent files cover each.

Brain also has admin operations (snapshots, recover, stats). These are more straightforward — typically a single operation against the storage layer with light planning.

## 9. The error path

A request can fail at many stages: validation, embedding, search, storage. The executor handles errors uniformly:

- Catch the error.
- Map it to a wire-protocol error code.
- Build an error response.
- Log details (with trace session).

The error response is sent on the same stream as the request. The client sees a structured error.

## 10. The role in Brain

The planner+executor are Brain's request-handling muscle. Most code paths flow through them. They're where:

- Quality vs latency trade-offs are made.
- Cross-shard coordination happens.
- Concurrency is orchestrated.

They're also where most of Brain's runtime cost is — embedding and search, both initiated and orchestrated here.

## 11. VSA algebra

The planner crate also hosts the **VSA module** — Vector-Symbolic Architecture primitives that bind / bundle / unbind typed predicates over 512-dim Holographic Reduced Representation (HRR) vectors, plus a 384-dim semantic-centroid helper that shares the bundling algebra but works in the embedding space (see [`./06_vsa_algebra.md`](./06_vsa_algebra.md)).

The module is **wired into REASON's executor** as an automatic internal re-rank nudge (analogical inference, see [`01_architecture/03_primitives.md`](../01_architecture/03_primitives.md) §4.2 and [`06_vsa_algebra.md`](./06_vsa_algebra.md) §6). PLAN has no HRR-algebra tie-in and none is proposed; what it does use from the same module is the 384-dim semantic-centroid helper, a different thing ([`06_vsa_algebra.md`](./06_vsa_algebra.md) §7). The module also ships the `bind` / `bundle` / `unbind` operators, a codebook that reproduces byte-identically for a given seed, and the `analogy_query` entry point, callable directly from in-process consumers and tests.

---

*Continue to [`01_planner.md`](01_planner.md) for the planner architecture.*
