# 01.07 Design Wedges and Roadmap

> **TL;DR.** The five competitive differentiators every Brain decision is checked against (the wedges) and the five future-looking patterns Brain may borrow from established databases (the roadmap). Wedges are why pick Brain over alternatives; roadmap items are candidates for future adoption that must not weaken a wedge.

## Design Wedges

The five competitive differentiators that distinguish Brain from existing agent-memory systems. They sit a level above Brain's engineering invariants: the invariants are **how Brain stays correct**; the wedges are **why pick Brain over alternatives**.

Every architectural decision is checked against these five. A change that weakens a wedge needs explicit justification, not silent drift.


## Wedge 1 — Typed graph + bi-temporal

Brain stores four record types — Memory, Entity, Statement, Relation — with explicit types, explicit provenance, and four timestamps per Statement (`valid_from`, `valid_to`, `extracted_at`, `record_invalidated_at`). Not flat vectors.

**What it costs.** Schema authoring overhead. Storage overhead vs. pure-vector stores (~2× metadata for typed records).

**What it buys.** Time-travel queries (`what did I believe about Alice on date X?`), structured filters (`WHERE kind = 'preference' AND confidence ≥ 0.7`), entity-anchored retrieval (`tell me everything about Alice`), supersession that's distinguishable from contradiction, and provenance back to source memories on every claim.

**Competitive session.** Pure vector stores (Pinecone, Weaviate, Chroma) can't express any of this — they treat "Alice prefers dark mode" as a string and rely on similarity search. Mem0 stores text but no typed graph. Zep has a graph layer but needs Neo4j as a dependency. Brain stores the typed graph natively.

---

## Wedge 2 — Owned embedding model

Brain runs the embedding model itself (BGE-small via candle, 384-dim). Clients send text; the vector is computed in-process.

**Embedding is not the only model Brain needs.** HyPE and the extractor's LLM tier both call an outbound provider, and both run after the write ack rather than inside it. That keeps the synchronous path free of any network round trip, but it makes a provider credential a write-path **dependency**: `ENCODE` probes the local credential store and refuses with `LlmCredentialMissing` when the namespace is known to have no usable key, because a write admitted without one lands as text with no questions, no entities and no statements. The probe is one local point read, so the refusal is deterministic — every `ENCODE` for that namespace, not an unlucky fraction.

**What it costs.** The operator distributes the embedding weights. The image carries them at `/opt/brain/models/bge-small-en-v1.5` and names the path explicitly in `BRAIN_EMBED_MODEL_DIR`; outside the image the default is `$XDG_DATA_HOME/brain/models/bge-small-en-v1.5/`. Around 30 MB on disk.

**What it buys.** Embedding latency under operator control — no network hop to an embedding API. Determinism — the same text always produces the same vector (modulo dtype). No per-call cost for embedding. Privacy — text never leaves the deployment to be embedded. Switching the embedding model is a config change plus a re-embed pass, guarded by the model fingerprint stamped on every memory; the image ships one model, so switching means supplying the replacement weights too.

**Competitive session.** Most cloud vector DBs offload embedding to OpenAI by default. Mem0 calls OpenAI per-write. Brain owns the embedding step end-to-end.

---

## Wedge 3 — WAL-first durability

Every write goes to the per-shard write-ahead log, durable before the wire ack returns. Durability is `write_at` + `fdatasync`, both through io_uring on the shard's own executor, with group commit batching concurrent appends into one flush. Single-writer-per-shard discipline eliminates write-side locking. CRC32C on every WAL record and arena slot — reads verify, mismatches halt. A failed flush is sticky for the process lifetime: every in-flight and subsequent append fails until the shard restarts.

**What it costs.** No multi-master writes. Brain doesn't support multi-region active-active (deferred to a future major version if needed). Writes are bounded by fsync latency on the per-shard volume.

**What it buys.** No "eventually consistent" cliff edges. A successful ack means the write is durable. Recovery is replay from the WAL — deterministic and observable. No silent corruption: every CRC failure halts and alerts; the system never returns wrong data.

**Competitive session.** Most modern vector DBs are eventually-consistent under the hood (segment files commit at intervals; queries between commits miss recent writes). Brain treats durability as a first-class contract.

---

## Wedge 4 — One deployment, no editions

Brain is a server, self-hosted: one binary on operator hardware, serving every shard from its own process. There is no embedded mode and no cluster mode — no second node, no router in front of it, no followers, no failover. There is also no cloud edition, no enterprise build and no feature behind a flag: the binary an operator runs is the whole product.

Scale is vertical and in-process. A deployment grows by adding shards and cores to the one machine, not by adding machines.

**What it costs.** A ceiling set by the largest machine available, and a single failure domain. Horizontal scale-out and replication are **not shipped** — see [16. Sharding](../16_sharding/00_purpose.md), whose clustering material is a design sketch rather than behaviour a caller can rely on.

**What it buys.** One codebase, one set of behaviours, one thing to reason about when something goes wrong. No "the cloud product has graph features the open-source product doesn't" trap — every feature lives in the open Apache 2.0 crates.

**Competitive session.** Mem0 gates its graph features behind a $249/mo cloud tier. Pinecone serverless is cloud-only. Zep's enterprise tier has features the open-source server doesn't. Brain refuses this split.

---

## Wedge 5 — Apache 2.0, no SaaS lock-in

Brain — the typed graph, the extractor pipeline, the retrievers and fusion, the schema DSL — is Apache 2.0. Operators can self-host any feature documented in the spec.

**What it costs.** No premium commercial features to up-sell. Revenue model relies on hosting + support, not feature gating.

**What it buys.** Adoption velocity — agent developers can prototype in `cargo run` without provisioning anything. Long-term trust — no rug pulls, no "open core" license switch. Source available for audit at every layer.

**Competitive session.** Several established memory systems (Mem0, Zep) operate the source on cloud-only tiers + restricted self-host. Brain's stance: the data layer should be open, period.

---

## What's NOT a wedge

For clarity — these are features Brain has but doesn't differentiate on:

- **HNSW for vector indexing** — table stakes. Pinecone, Weaviate, Qdrant all use HNSW (or close kin). Brain's `M=16, ef_construction=200, ef_search=64` defaults are standard.
- **Rank fusion** — RRF is standard for retrieval. Brain's weighted variant, adaptive top-K, and adaptive smoothing constant (15 / 30 / 60 by candidate-pool size rather than the textbook fixed 60) are incremental, not category-defining.
- **Per-shard tantivy for lexical** — common pattern. Brain's choice but not novel.
- **Glommio for async I/O** — implementation detail. Could be Tokio + io_uring + careful structuring; same result.

---

## Already implemented: bucketed shard storage

Within a shard, Brain stores each concern in its own bucket on disk: memory HNSW, entity HNSW, statement HNSW, memory tantivy, statement tantivy, redb metadata, and the LLM extractor cache. Each bucket has its own tuning surface — different compaction schedules, different page sizes, different LSM levels — and can be operated, sized, and migrated independently. Weaviate documents this pattern explicitly for multi-tenancy isolation.

This is not a wedge — operators do not pick Brain over alternatives because of it, and several other systems (Weaviate, Pinecone) ship comparable layouts. It's a structural property worth surfacing because it constrains other architectural decisions: the offload, replication, and storage-compute-split patterns in the [Roadmap](#roadmap) below all assume per-bucket independence as a starting point.

## Drift watch

A wedge weakens when:

- **Wedge 1 weakens** if Brain ships a schemaless-only mode where the typed graph is opt-in afterthought.
- **Wedge 2 weakens** if Brain adds a "BYO embedding" path that becomes the recommended default.
- **Wedge 3 weakens** if write-path durability requirements relax for performance ("eventually consistent mode" flag).
- **Wedge 4 weakens** if a second build, edition or deployment mode appears with features the one binary doesn't have.
- **Wedge 5 weakens** if a feature lands behind a commercial license, or if the Apache 2.0 commitment quietly softens to AGPL or BSL.

Flag any change that weakens a wedge for explicit review.

### How Wedge 4 is held on the read path

Brain has **one** read pipeline, not a mode selected by deployment state. Whether a schema has been declared changes what the pipeline finds, never which pipeline runs:

- Every shard wires all three retrievers and the tantivy indexes at spawn. None of them is optional at the shard boundary, so no shard can be missing a lane.
- Extractors run on every `ENCODE`, with persistence gated per entity rather than by whether a schema exists.
- `SCHEMA_UPLOAD` is an associative merge against the seeded `brain:` namespace, so declaring a schema adds vocabulary rather than switching a mode on.
- `GET_CAPABILITIES` (`0x0032` / `0x00B2`) lets a client introspect which tiers a shard has enabled, so a client adapts to the deployment by asking rather than by inferring from behaviour.

The wedge this protects is "one codebase, one shape". A read path that branched on what a deployment happened to have uploaded would make client behaviour depend on deployment state, which is the failure Wedge 4 names.

---

## Roadmap {#roadmap}

Future-looking architectural patterns that Brain may borrow from established databases. None are commitments. Each entry frames a capability gap, the pattern that closes it, and a path forward. The roadmap is read-only — items move into the spec proper only when they're scheduled and scoped.

The patterns below are the ones with the clearest fit. The design wedges above constrain which patterns Brain can adopt: anything that weakens a wedge needs explicit justification, not silent drift.


## Tenant offloading and lazy loading

**Pattern.** Tenants live in three lifecycle states — ACTIVE, INACTIVE, OFFLOADED. Cold tenants are serialized to object storage, freeing local memory. The first query on an offloaded tenant lazy-loads it back. Shards and segment files load on demand. Weaviate uses this to fit millions of tenants on shared infrastructure.

**What it enables.** Memory-layer deployments hosting many cold agents without paying full per-shard memory cost. Today Brain holds every shard's HNSW, tantivy indexes, and redb in RAM for the lifetime of the process — a deployment with 10K cold agents pays full memory cost for all of them.

**Deferred because.** Touches every storage handle, the shard spawn path, and the connection-layer router. A new offload protocol must serialize HNSW + tantivy segments + redb to object storage, restore them on cold-start, and enforce an eviction policy (LRU by `last_used_at`) — substantial scope.

**Path.** A new `brain-coldstore` crate behind a feature flag, three-state lifecycle in the shard control plane, route-and-warm logic in the connection layer. Major version event; gated by demonstrated demand from operators hitting the per-shard memory ceiling.

---

## Storage-compute separation with a freshness layer

**Pattern.** Blob storage is the source of truth. An Index Builder writes immutable segments to object storage. A Freshness Layer keeps a compact in-memory index over recent unindexed writes for sub-second read-after-write. Query Executors load segments on demand and cache locally. Pinecone serverless ships this design.

**What it enables.** Pay-per-access economics: hot agents stay in cache; cold agents cost nothing beyond object-storage residency. Cleaner read-after-write semantics than WAL replay — the freshness layer makes recent writes visible without rebuild.

**Deferred because.** Brain's write path is in-process and local-disk: ENCODE acknowledges after the WAL durability barrier and the redb commit; derivation then embeds the memory; its memory-vector record commits the sealed vector to the space's local vector frames; and the vector indexes catch up from that commit, a RAM ANN admitting the stored vectors and a disk IVF filing them into its list tails ([08.03 §1, §7, §9](../08_storage/03_write_path.md)). Every index is already derived from local frames and rebuilt from them, but the frames, the WAL and the metadata store all live on the shard's disk. Moving the source of truth to object storage requires segments built and published there, a query path that pages them in on demand and dedupes against recent local writes by `(id, version)`, and a redesign of how the metadata store survives a process restart without the local WAL holding everything.

**Path.** New executor mode in indexing, scheduled compaction worker, segment-aware query planner. Major version event; the cloud-deployment story for Brain at multi-tenant scale.

---

## On-disk vector index: IVF + RaBitQ

**Status: specified, partly built.** The disk tier is specified in [`spec/09_indexing/06_persistence.md`](../09_indexing/06_persistence.md) and [`07_hnsw_pq.md`](../09_indexing/07_hnsw_pq.md). The RaBitQ codec, the IVF list values (centroid training, nearest-centroid filing, splits with local reassignment), the sealed chunk store with its atomically published manifest, and the batched page reads exist in `brain-index` and `brain-storage`. The per-row sealed vector frame, the build job, the probe, the planner's `ivf` path and its trace fields are not built, so no recall reads the disk tier yet. Product quantization is not part of Brain.

**Pattern.** A space whose RAM ANN can never fit the shard's vector budget keeps its index on disk: IVF posting lists of 1-bit RaBitQ codes (152 B per memory) in chunks sealed under each subject's key, resident centroids and list directory (about 2 B per memory), and an exact rerank from each candidate's sealed full vector. A probe costs two batched I/O rounds: the planned lists, then the rerank rows. RaBitQ needs no trained codebook, so codes do not drift as the space grows, and its error bound picks the rerank set. SPANN, SPFresh, LanceDB `IVF_RQ` and Milvus `IVF_RABITQ` use this shape.

**What it enables.** Recall over spaces of a million memories and more, where the RAM ANN would need about 4.6 GB per 1M rows. Subject erasure stays a key destruction, because no chunk mixes key domains.

**Path.** The remaining shards of the disk-tier program: per-row sealed frames, the generation's `DiskIvf` with its background build, compaction and splits, the planner's `ivf` path with its measured costs, and the trace and wire fields. A navigation graph over centroids, for spaces beyond about 10M rows, is not specified.

---

## Auto-split, auto-merge ranges with Raft replication

**Pattern.** Data is partitioned into ranges. Ranges auto-split above a size threshold and auto-merge below. Each range is replicated 3× via Raft. A cluster control plane rebalances on node add/remove. CockroachDB ships this design.

**What it enables.** Big tenants scale horizontally instead of being capped at single-shard throughput. Replication closes the data-loss window when a node fails (today: single-replica per shard, restore from snapshot).

**Deferred because.** Brain shards by fixed `hash(space_id) mod N`. A tenant accumulating 100× more memories than peers stays on one shard. Switching to range-based sharding requires a range descriptor table, per-range Raft groups, a rebalancer, and a cluster control plane — all out of scope.

**Path.** Range-based sharding behind range descriptors, Raft per range, a rebalancer that responds to size and load metrics. Major release; gated by a customer hitting the single-shard ceiling, not by an internal target.

---

## Decoupled roles (separate processes per concern)

**Pattern.** Coordinators, Proxies, Transaction Logs, Resolvers, and Storage Servers each run as separate processes with distinct roles. Independent scaling, rolling upgrades, fault isolation. FoundationDB demonstrates this at scale.

**What it enables.** Operators scale each concern independently — more planner workers for read-heavy deployments, more extractor workers for ingest-heavy ones. Fault domains tighten: a runaway query in the planner doesn't cripple ingest.

**Deferred because.** Brain has one role (the shard) plus the connection layer. Splitting wire-dispatch, query planning, and storage into separate processes adds substantial operational complexity (internal RPC, process supervision, multi-process deployment manifests) without a clear customer-visible benefit at current scale.

**Path.** Process boundary between connection layer and shards, internal RPC over an existing transport, promotion of extractor workers from tasks to separate processes. Major release; requires explicit operational justification before pursuing.

---

## Sources

- Weaviate multi-tenancy architecture — <https://weaviate.io/blog/weaviate-multi-tenancy-architecture-explained>
- Pinecone serverless architecture — <https://www.pinecone.io/blog/serverless-architecture/>
- RaBitQ (Gao & Long) — <https://arxiv.org/abs/2405.12497>
- SPANN — <https://arxiv.org/abs/2111.08566>
- CockroachDB design.md — <https://github.com/cockroachdb/cockroach/blob/master/docs/design.md>
- FoundationDB architecture — <https://apple.github.io/foundationdb/architecture.html>

---

*Continue to [`08_glossary.md`](08_glossary.md) for the shared glossary.*
