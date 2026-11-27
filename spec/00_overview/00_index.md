# 00.00 Spec Series Index

> **TL;DR.** The entry point to the Brain specification. Twenty-one sections covering the data model, wire protocol, storage, indexing, retrieval, workers, observability, tenancy, and acceptance criteria. This document is the map: status, section index, reading paths by audience, and per-spec structure.

## What Brain is

> **Brain — a memory database for AI agents.**
>
> Stores four record types — Memory, Entity, Statement, Relation — with explicit provenance, confidence, and bi-temporal validity. Retrieval fuses three signals — semantic, lexical and entity-graph — with adaptive-k reciprocal rank fusion. One Rust core, one wire protocol, one schema. Apache 2.0.

Brain is a server, self-hosted. There is no embedded mode and no cluster mode: a deployment is one process serving its own shards, with no followers and no failover.

## Status

**Pre-release.** No external users. The wire protocol, redb tables, and schema model are in flux. The v1.0 release ships when the combined acceptance suite at [`../19_benchmarks/06_complete_acceptance.md`](../19_benchmarks/06_complete_acceptance.md) passes.

## The sections

| # | Section | What it defines |
|---|---|---|
| **00** | [Overview](./00_index.md) | This document. Series structure, glossary, doc map, versioning, external references. |
| **01** | [System Architecture](../01_architecture/00_purpose.md) | The conceptual whole: cognitive primitives, the seven internal layers, hardware envelope, capacity targets, design wedges, scope and comparison, glossary. |
| **02** | [Data Model](../02_data_model/00_purpose.md) | The four record types — Memory, Entity, Statement, Relation. Identifiers, edges, sessions, salience, kinds, lifecycle, composition, property-graph rationale, failure modes. |
| **03** | [Schema DSL](../03_schema/00_purpose.md) | The `.brain` schema format. Grammar, AST, validator, namespaces, versioning, system schema. |
| **04** | [Wire Protocol](../04_wire_protocol/00_purpose.md) | Binary protocol over TCP. Unified opcode space (substrate `0x00xx` + typed-graph `0x01xx`), 32-byte fixed header, CBOR payloads, handshake, streaming, error handling. |
| **05** | [Operations](../05_operations/00_purpose.md) | Write pipeline (`ENCODE`, `FORGET`, `LINK/UNLINK`, `MATERIALIZE_PROCEDURAL`) and read pipeline (`RECALL`, `PLAN`, `REASON`). `SUBSCRIBE`, `TXN_*`, `ADMIN_*` semantics. |
| **06** | [Client Interface](../06_sdk/00_purpose.md) | This engine ships no SDK of its own; a client speaks the §04 wire protocol directly (CBOR payloads, documented field schemas). The client SDKs and the HTTP edge are their own repositories and their own contracts. |
| **07** | [Embedding Layer](../07_embedding/00_purpose.md) | BGE-small via candle. Inference pipeline, caching, model fingerprinting. |
| **08** | [Storage: Arena & WAL](../08_storage/00_purpose.md) | Mmap'd metadata arena (64-byte v1 slots); sealed vectors remain in redb. WAL-first slot reclamation with replayable teardown. Per-shard WAL (io_uring `write_at` + `fdatasync`, group commit). Recovery, retention. |
| **09** | [Indexing (HNSW)](../09_indexing/00_purpose.md) | Five HNSW corpora per shard — memory, entity, statement, HyPE question, statement question. Parameters, operations, lifecycle. |
| **10** | [Metadata + Graph Store](../10_metadata/00_purpose.md) | All per-shard durable state: redb tables, tantivy indexes, audit tables. |
| **11** | [Extractors](../11_extractors/00_purpose.md) | Three-tier pipeline (pattern → GLiNER classifier → LLM). Triggers, resolver gauntlet, audit, materialize. |
| **12** | [Query Optimizer](../12_query_optimizer/00_purpose.md) | Planner (pure function: query+stats → plan). Cost estimation, executor, runtime concerns, VSA algebra. |
| **13** | [Retrievers](../13_retrievers/00_purpose.md) | Semantic + lexical + graph retrievers — three, and only three. Weighted RRF rank fusion with an adaptive smoothing constant (15 / 30 / 60 by candidate-pool size), query router, post-processing (traversal + per-hit enrichment). |
| **14** | [Concurrency + Publication Model](../14_concurrency/00_purpose.md) | Lock-free reads, generation publication via ArcSwap, write serialization per shard, Glommio scheduling. |
| **15** | [Background Workers](../15_background_workers/00_purpose.md) | Memory maintenance (decay, consolidation, HNSW maintenance), substrate sweepers (idempotency, slot reclamation, WAL retention), typed-graph workers (extractor, text indexer, sweepers, state-carrying). |
| **16** | [Sharding](../16_sharding/00_purpose.md) | Shard model, routing, single-node layout. The clustering and rebalancing material in that section is a design sketch, not shipped behaviour. |
| **17** | [Observability](../17_observability/00_purpose.md) | Signals (metrics + logs + tracing), dashboards, alerts, admin ops, runbooks, capacity planning. |
| **18** | [Failure Recovery](../18_failure_recovery/00_purpose.md) | Crash recovery, corruption detection, partial failures, disaster recovery. |
| **19** | [Benchmarks](../19_benchmarks/00_purpose.md) | Correctness + durability criteria, performance targets, recall quality, methodology, the combined acceptance gate for v1.0. |
| **20** | [Tenancy & Isolation](../20_tenancy/00_purpose.md) | The `namespace → space → session` scope model. Isolation and credential-isolation guarantees, space and session registries, per-space index partitioning, auth and delegated action. |

## Reading paths by audience

### Application developer using Brain

01 → 02 → 20 → 05 → 06. Optional: 03 → 11 if extending the schema.

### Implementer of a client

01 → 02 → 04 → 05 → 06.

### Implementer of the server

01 → 02 → 20 → 14 → 08 → 09 → 10 → 07 → 04 → 12 → 05 → 15 → 16 → 17 → 18 → 19. Add 03 → 11 → 13 for the typed-graph surfaces.

### Operator running Brain

01 → 17 → 18 → 16 → 15 → 20. Optional: 08, 19.

### Researcher evaluating Brain against alternatives

01 only — specifically [`06_scope_and_comparison.md`](../01_architecture/06_scope_and_comparison.md) and [`07_wedges_and_roadmap.md`](../01_architecture/07_wedges_and_roadmap.md).

## Per-spec structure

Each section is a directory containing:

- `00_purpose.md` — the section landing page (status, scope, reading order).
- Numbered topic files: `01_xxx.md`, `02_xxx.md`, … each ending with a cross-link onward, and citing [`05_external_references.md`](./05_external_references.md) where they lean on outside work.

Each file is meant to be readable on its own with cross-references to others.

## Version

Brain is pre-1.0. The shipped version is the workspace `version` in the root `Cargo.toml`, which the release tooling owns — read it there rather than from this page. The spec evolves freely toward the v1.0 release; see [`03_versioning.md`](./03_versioning.md) for how the spec, wire protocol, and on-disk formats are versioned.

---

*Continue to [`01_glossary.md`](01_glossary.md) for the shared glossary.*
