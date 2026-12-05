# 01. System Architecture

> **TL;DR.** Brain stores four record types (Memory, Entity, Statement, Relation) for AI agents, with explicit provenance, confidence, and bi-temporal validity. Retrieval fuses three signals — semantic, lexical and entity-graph — with weighted reciprocal rank fusion. One Rust core, one wire protocol, one schema, Apache 2.0. This section frames the system: the three problems it solves, the layered architecture, hardware envelope, non-goals, and the five competitive design wedges every decision protects.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Senior systems engineers, ML engineers building agent systems |
| Voice | Hybrid (rationale + normative MUST/SHOULD where applicable) |
| Depends on | (none — this is the foundational document) |
| Referenced by | All other specs |

## What this spec defines

The architecture of **Brain — a memory database for AI agents**. This is the foundational specification — every other document in this series builds on the abstractions, terminology, and component boundaries defined here.

Detail specs (02 through 20) define byte layouts, algorithms, protocols, and operational procedures. Where a detail spec contradicts this one, the **engine** settles it: both are corrected to what the code does, and neither document outranks the implementation.

### Audience expectations

The reader is assumed to know:

- Rust at production-engineering level.
- Async I/O concepts (futures, executors, backpressure).
- Basic distributed-systems vocabulary (replication, consistency models, sharding).
- Basic ML vocabulary (embeddings, similarity, transformers).
- Linux as a deployment target.

Brain does not assume the reader has built a vector index, a wire protocol, or an agent system before. Where these are needed for the architecture to make sense, [`02_background.md`](02_background.md) provides the missing context.

## What is Brain

Brain stores typed memories — facts, preferences, events, entities, and relations — for AI agents. Four record types in one database:

- **Memory** — raw experience text + 384-d embedding (`ENCODE` writes; `RECALL` reads)
- **Entity** — canonical nouns (Person, Organization, …) with stable identity
- **Statement** — typed claims about entities, with confidence, evidence, and bi-temporal validity (`valid_from`, `valid_to`, `extracted_at`, `record_invalidated_at`). Six built-in kinds — Fact, Preference, Event, Attribute, Relation, Directive — and the set is open: a workspace may declare its own, up to 250 of them
- **Relation** — typed binary edges between entities with cardinality and provenance

Retrieval fuses three signals — semantic, lexical and entity-graph — with weighted reciprocal rank fusion. One Rust core, one wire protocol, one schema model. Apache 2.0.

Brain is a server, self-hosted as a single binary. There is no embedded mode and no cluster mode.

## Three problems Brain solves

Every agent-memory system in production today fails at one of three things. Brain fixes each at the data layer, not in the prompt.

### 1. Extraction produces junk

The standard "save the conversation to a vector DB" pattern stores hash duplicates, hallucinated user profiles, transient small-talk, and feedback-loop contamination alongside durable signal.

Brain answers that with a three-tier extractor pipeline (pattern → GLiNER classifier → LLM with prompt cache) whose **design goal** is to reject the large majority of naive candidates before they touch storage — see [11. Extractors](../11_extractors/00_purpose.md) for the target and what has actually been measured. Conflicts are resolved at write time rather than query time: a statement kind that is single-valued and non-temporal supersedes the prior current row for its key, so a new address displaces the old one as part of the write.

### 2. Flat text loses temporal and relational signal

`"Alice prefers dark mode"` is a string to most vector DBs. Brain stores it as a typed `Statement(Preference, subject=alice, predicate=prefers, object="dark mode", valid_from=t0, confidence=0.92, evidence=[memory_id])`.

LongMemEval (ICLR 2025) shows existing systems achieve only 5-65% accuracy on temporal reasoning queries. Brain's bi-temporal model + entity graph answers `"who does the user work for?"` by entity traversal, `"what happened last week?"` by time range, and `"what did I believe about Alice on March 1?"` by `as_of` query — none of which similarity-only search can do.

### 3. Existing systems lock you in

- **Mem0** gates graph features behind a $249/mo cloud tier.
- **Zep** requires Neo4j as a dependency and has known latency / concurrency issues.
- **Pinecone serverless** meters per-segment access.
- **Letta** requires its hosted runtime to use the agent framework.

Brain ships **self-hosted** — one Apache 2.0 binary you run yourself, with no hosted runtime required and no feature gated behind a tier. Every feature in the spec is in the open codebase.

## What this document covers

- The conceptual frame: five cognitive primitives (`ENCODE`, `RECALL`, `PLAN`, `REASON`, `FORGET`). ([`03_primitives.md`](03_primitives.md))
- The layered architecture: seven components, their boundaries, design constraints. ([`04_layers.md`](04_layers.md))
- Hardware envelope and the capacity / latency / throughput targets that envelope delivers. ([`05_hardware_and_targets.md`](05_hardware_and_targets.md))
- Scope: explicit non-goals plus comparison with vector stores, graph DBs, and agent-memory frameworks. ([`06_scope_and_comparison.md`](06_scope_and_comparison.md))
- **Design wedges + roadmap**: five competitive differentiators every decision protects, plus future-looking patterns Brain may borrow from other databases. ([`07_wedges_and_roadmap.md`](07_wedges_and_roadmap.md))
- **Glossary**: vocabulary used throughout the spec series. ([`08_glossary.md`](08_glossary.md))

## What this document does not cover

- **Wire-format byte layouts.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).
- **On-disk storage formats.** Defined in [08. Storage: Arena & WAL](../08_storage/00_purpose.md) and [10. Metadata + Graph Store](../10_metadata/00_purpose.md).
- **Cognitive operation semantics in depth.** Defined in [05. Operations](../05_operations/00_purpose.md).
- **Concurrency and the publication model.** Defined in [14. Concurrency + Publication Model](../14_concurrency/00_purpose.md).
- **Failure-mode procedures.** Defined in [18. Failure Recovery](../18_failure_recovery/00_purpose.md).

## Audience

Senior systems engineers and ML engineers with systems background. Terms are defined on first use; further-reading links throughout.

A reader who has built distributed systems and used embedding models will find no individually-new ideas here — just an unusual combination, applied to a problem that has historically been solved with brittle ad-hoc scaffolding. The contribution is the synthesis.

## Voice and conventions

Two voices mixed throughout:

- **Third-person factual** ("Brain uses…", "Brain accepts…") for rationale, design discussion, trade-off analysis.
- **Third-person normative** ("the server MUST…", "implementations SHOULD…") for requirements that bind implementations.

Requirements follow [RFC 2119 conventions](https://www.rfc-editor.org/rfc/rfc2119). Code identifiers in `monospace`. Concept names in **bold** when first introduced. Cross-references to other docs use *NN. Document Title*; cross-references within this section are relative links to the file, written as ``[`01_problem.md`](01_problem.md)``.

## Release status

Brain is **pre-release**. No external users. The shipped version is the workspace `version` in the root `Cargo.toml`. The wire protocol, redb tables, and schema model are in flux until the v1.0 release; the release gate is the combined acceptance suite at [`../19_benchmarks/06_complete_acceptance.md`](../19_benchmarks/06_complete_acceptance.md).

---

*Continue to [`01_problem.md`](01_problem.md) for the motivating problem.*
