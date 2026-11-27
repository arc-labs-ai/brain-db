# 00.02 Document Map

For each section, this file gives a one-paragraph summary, key dependencies, and what depends on it. "Where is X documented?" lookup table.

---

## 01. System Architecture

**Summary.** The conceptual whole of Brain. The five cognitive primitives (`ENCODE`, `RECALL`, `PLAN`, `REASON`, `FORGET`), seven internal layers, hardware envelope, capacity targets. **Design wedges** — five competitive differentiators every architectural decision is checked against. Scope, non-goals, and comparison to adjacent systems.

**Depends on.** Nothing. **Depended on by.** Everything.

---

## 02. Data Model

**Summary.** The four record types Brain stores — Memory, Entity, Statement, Relation. Identifiers, edges, sessions, salience, memory kinds, lifecycle. The six built-in Statement kinds — Fact, Preference, Event, Attribute, Relation, Directive — plus the open `Custom` space beyond them, each with the behaviour triple that sets its mutation rules. Entity merge / unmerge. Statement supersession, contradiction, confidence (noisy-OR + decay), evidence. Relation cardinality, symmetry, traversal. Composition (how Statements / Relations cite Memories as evidence). Property-graph rationale.

**Depends on.** [01](../01_architecture/00_purpose.md). **Depended on by.** Every other section.

---

## 03. Schema DSL

**Summary.** The `.brain` schema format. Grammar, AST, validator, namespaces, versioning, system schema (default predicates + types).

**Depends on.** [02](../02_data_model/00_purpose.md). **Depended on by.** [11](../11_extractors/00_purpose.md), [13](../13_retrievers/00_purpose.md).

---

## 04. Wire Protocol

**Summary.** The binary protocol over TCP. 32-byte fixed header, self-describing CBOR structured payloads, little-endian `f32` raw-vector trailing section. One unified opcode space — substrate opcodes (`0x00xx`) plus typed-graph opcodes (`0x01xx`). Handshake, streaming, error handling, and typed-graph frames (entity / statement / relation / schema / query-introspection / admin). Portable: any language speaks it with a stock CBOR library; Brain ships no client.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md). **Depended on by.** [05](../05_operations/00_purpose.md), [06](../06_sdk/00_purpose.md), [07](../07_embedding/00_purpose.md).

---

## 05. Operations

**Summary.** Semantics of `ENCODE`, `RECALL`, `PLAN`, `REASON`, `FORGET`, `LINK/UNLINK`, `SUBSCRIBE`, `TXN_*`, `ADMIN_*`, `MATERIALIZE_PROCEDURAL`. Write pipeline and read pipeline. Each operation: parameters, return values, side effects, idempotency, latency targets, error conditions, edge cases.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md), [04](../04_wire_protocol/00_purpose.md). **Depended on by.** [06](../06_sdk/00_purpose.md), [19](../19_benchmarks/00_purpose.md).

---

## 06. Client Interface

**Summary.** This engine ships no SDK of its own. A client talks to Brain directly over the wire protocol (§04) — portable binary framing, self-describing CBOR payloads, documented per-opcode field schemas, plus the conformance corpus (§19). The client SDKs and the HTTP edge are separate repositories with their own contracts, and this spec does not define them.

**Depends on.** [04](../04_wire_protocol/00_purpose.md). **Depended on by.** Third-party client implementers.

---

## 07. Embedding Layer

**Summary.** Layer L2. BGE-small via candle (384-dim). Inference pipeline (tokenization, inference, normalization, batching), LRU caching, and the model fingerprint that tags every memory and makes a cross-model query detectable.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md). **Depended on by.** [08](../08_storage/00_purpose.md), [05](../05_operations/00_purpose.md), [11](../11_extractors/00_purpose.md).

---

## 08. Storage: Arena & WAL

**Summary.** The metadata arena (mmap'd, MAP_SHARED, 64-byte v1 slots behind a 4 KiB header), materialized by replay. Sealed vectors remain in redb; reclamation is logged before teardown. The per-shard WAL (append-only, 256 MiB segments, io_uring `write_at` + `fdatasync`, group commit). Durability barrier sequence, recovery, retention.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md). **Depended on by.** [09](../09_indexing/00_purpose.md), [14](../14_concurrency/00_purpose.md), [18](../18_failure_recovery/00_purpose.md).

---

## 09. Indexing (HNSW)

**Summary.** HNSW graph: layers, `M`, `ef_construction`, `ef_search`. Insertion, search, deletion, parameter tuning, maintenance worker. Five corpora per shard — memory, entity, statement, HyPE question, statement question — each with its own compiled-in parameters. Product quantization is specified in the chapter but wired to nothing.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md), [08](../08_storage/00_purpose.md). **Depended on by.** [12](../12_query_optimizer/00_purpose.md), [15](../15_background_workers/00_purpose.md).

---

## 10. Metadata + Graph Store

**Summary.** All per-shard durable state in redb — one main database plus separate files for `api_keys` and the LLM cache: substrate tables (memories, texts, memory vectors, edges, spaces, sessions, idempotency, model fingerprints, checkpoints, api_keys) plus the typed-graph tables (entities + secondary indexes, statements + secondary indexes, relations + secondary indexes, predicates, entity types, relation types, extractors, schema versions, audit tables). Per-shard tantivy indexes. LLM response cache (credential-scoped). Memory / entity / statement HNSW co-located on disk. Subscription state is in-memory only, not durable.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md), [08](../08_storage/00_purpose.md). **Depended on by.** [12](../12_query_optimizer/00_purpose.md), [05](../05_operations/00_purpose.md), [11](../11_extractors/00_purpose.md), [13](../13_retrievers/00_purpose.md), [15](../15_background_workers/00_purpose.md).

---

## 11. Extractors

**Summary.** Three-tier pipeline (pattern → GLiNER classifier → LLM). Triggers (on ENCODE; bounded context with top-m similar memories + rolling summary). Resolver gauntlet — nine lookup steps then a create step: exact, alias, cross-type exact, trigram fuzzy, token-containment coref, diminutive coref, retroactive nickname absorption, embedding over the entity HNSW, a second-opinion disambiguator consulted in both directions, then mint. The reported `ResolutionTier` is coarser than the step list, and `Fuzzy` is never produced. Per-extraction audit, idempotency cache (LLM responses keyed on `(input_hash, extractor_id, extractor_version, model_id, credential_scope)` with TTL — `credential_scope` is the component that keeps one tenant's paid completion from being served to another, and `input_hash` covers the fully materialized prompt, not the memory text alone, so a grown neighbourhood or a schema bump misses rather than serving a stale extraction). Anthropic prompt-cache scaffolding. A plugin surface that is **traits only** — `EnricherPlugin` and `ConnectorPlugin` are declared and registrable, but no connector is implemented and the enricher hook has no production call site.

**Depends on.** [02](../02_data_model/00_purpose.md), [03](../03_schema/00_purpose.md), [07](../07_embedding/00_purpose.md), [10](../10_metadata/00_purpose.md). **Depended on by.** [13](../13_retrievers/00_purpose.md).

---

## 12. Query Optimizer

**Summary.** The planner (pure function from query+stats to plan) and the four executors — vector, lexical, graph and VSA algebra. Strategy selection, cost estimation, runtime concerns. The VSA module is live on two paths: semantic-centroid bundling in the 384-dim embedding space, and HRR bind / bundle / unbind at D=512 behind the analogical-fit nudge that REASON applies as a bounded re-rank. Planning itself is **not** cached.

**Depends on.** [01](../01_architecture/00_purpose.md), [02](../02_data_model/00_purpose.md), [09](../09_indexing/00_purpose.md), [10](../10_metadata/00_purpose.md), [14](../14_concurrency/00_purpose.md). **Depended on by.** [05](../05_operations/00_purpose.md), [13](../13_retrievers/00_purpose.md).

---

## 13. Retrievers

**Summary.** Three retrievers (semantic, lexical, graph) — three, and no fourth. Weighted RRF rank fusion with an adaptive smoothing constant (15 / 30 / 60 by candidate-pool size) and adaptive top-K. Query router with five classes: entity-anchored, exact-term, list/aggregation, paraphrase, default. Filter chain (type / temporal / confidence / tombstone / supersession). Post-processing: per-hit graph enrichment side-channel, relation traversal (depth, branching, cycle detection), and a cross-encoder rerank stage for which **no model ships** — enabling it without one refuses the boot.

**Depends on.** [02](../02_data_model/00_purpose.md), [07](../07_embedding/00_purpose.md), [09](../09_indexing/00_purpose.md), [10](../10_metadata/00_purpose.md), [11](../11_extractors/00_purpose.md), [12](../12_query_optimizer/00_purpose.md). **Depended on by.** [05](../05_operations/00_purpose.md), [06](../06_sdk/00_purpose.md), [19](../19_benchmarks/00_purpose.md).

---

## 14. Concurrency

**Summary.** The lock-free read path and the publication model it rests on: whole index generations published behind `ArcSwap`, each displaced generation freed by its own `Arc` refcount rather than by a reclamation protocol. Write serialization per shard, ArcSwap config swaps, channels / queues, cooperative Glommio scheduling, yield discipline, failure modes.

**Depends on.** [01](../01_architecture/00_purpose.md). **Depended on by.** [08](../08_storage/00_purpose.md), [09](../09_indexing/00_purpose.md), [12](../12_query_optimizer/00_purpose.md), [15](../15_background_workers/00_purpose.md).

---

## 15. Background Workers

**Summary.** Memory maintenance (decay, consolidation, HNSW maintenance), substrate sweepers (idempotency, slot reclamation, WAL retention), typed-graph workers (pattern + GLiNER classifier + LLM extractor, tantivy text indexer, sweepers — supersession, audit, LLM cache, entity GC, stale-extraction-detector — and state-carrying workers — backfill, FORGET cascade, schema migration). Scheduling, resource budgeting, isolation.

**Depends on.** [01](../01_architecture/00_purpose.md), [08](../08_storage/00_purpose.md), [09](../09_indexing/00_purpose.md), [10](../10_metadata/00_purpose.md), [14](../14_concurrency/00_purpose.md). **Depended on by.** [16](../16_sharding/00_purpose.md).

---

## 16. Sharding

**Summary.** Shard model, routing, shard assignment, single-node deployment. The chapter also carries clustering, rebalancing and replication material, which is a design sketch: **a deployment is one process with no followers and no failover.**

**Depends on.** [01](../01_architecture/00_purpose.md), [08](../08_storage/00_purpose.md), [15](../15_background_workers/00_purpose.md). **Depended on by.** [06](../06_sdk/00_purpose.md), [17](../17_observability/00_purpose.md).

---

## 17. Observability

**Summary.** Signals (Prometheus metrics, structured JSON logs, OpenTelemetry tracing). Dashboards, alerts, admin ops, runbooks, capacity planning. Security model (TLS, mandatory authentication, per-tenant scope binding: `(namespace, agent, permissions)`).

**Depends on.** [01](../01_architecture/00_purpose.md), [16](../16_sharding/00_purpose.md). **Depended on by.** [18](../18_failure_recovery/00_purpose.md).

---

## 18. Failure Recovery

**Summary.** Process / host crash, disk corruption (CRC detect), network partition, embedding-model corruption (fingerprint detect), partial WAL writes, bad client data. Recovery procedures.

**Depends on.** [01](../01_architecture/00_purpose.md), [08](../08_storage/00_purpose.md), [17](../17_observability/00_purpose.md). **Depended on by.** [19](../19_benchmarks/00_purpose.md).

---

## 19. Benchmarks + Acceptance Criteria

**Summary.** Correctness and durability criteria, performance targets (latency p50 / p99 / p99.9, throughput, resource targets), recall quality, methodology, acceptance test suite, the combined acceptance gate for v1.0.

**Depends on.** Everything else. **Depended on by.** Nothing (it is the validation).

---

## 20. Tenancy + Isolation

**Summary.** The normative multi-tenant contract the other sections reference. The two isolation axes and the `namespace → space → session` scope model: `space_id` representation, the isolation guarantees (including credential isolation), the space and session registries and their CRUD surfaces, per-space index partitioning as a requirement, auth and delegated action, and the deployment modes one client surface has to cover.

**Depends on.** [02](../02_data_model/00_purpose.md). **Depended on by.** [04](../04_wire_protocol/00_purpose.md), [10](../10_metadata/00_purpose.md), [17](../17_observability/00_purpose.md).

---

## Cross-cutting topics

Some topics aren't section-shaped and are scattered across multiple sections.

- **Authentication and per-tenant scope.** The scope model and its isolation guarantees are normative in [20. Tenancy & Isolation](../20_tenancy/00_purpose.md); the operational security model lives in [17. Observability](../17_observability/00_purpose.md), and the handshake that binds a connection to a scope is in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) §handshake.
- **Configuration.** Primarily in [17. Observability](../17_observability/00_purpose.md), referenced everywhere there are tunable parameters.
- **Embedding model fingerprint.** Defined in [07. Embedding Layer](../07_embedding/00_purpose.md), used in [02. Data Model](../02_data_model/00_purpose.md) and [10. Metadata + Graph Store](../10_metadata/00_purpose.md), referenced from [18. Failure Recovery](../18_failure_recovery/00_purpose.md).
- **CRC32C checksum.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) for frames, [08. Storage](../08_storage/00_purpose.md) for WAL records.
- **Provenance and audit.** Audit tables in [10. Metadata + Graph Store](../10_metadata/00_purpose.md); per-derivation audit emitted by [11. Extractors](../11_extractors/00_purpose.md).

---

*Continue to [`03_versioning.md`](03_versioning.md) for how the spec, wire protocol, and on-disk formats are versioned.*
