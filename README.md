<p align="center">
  <img src="assets/banner.svg" alt="brain — a memory database for AI agents" width="100%">
</p>

<p align="center">
  <a href="https://github.com/arc-labs-ai/brain-db/actions/workflows/ci.yml"><img src="https://github.com/arc-labs-ai/brain-db/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="#platform"><img src="https://img.shields.io/badge/platform-Linux%20only-lightgrey.svg" alt="Linux only"></a>
  <a href="#building-from-source"><img src="https://img.shields.io/badge/rust-1.95%2B-orange.svg" alt="Rust 1.95+"></a>
  <a href="#current-state"><img src="https://img.shields.io/badge/status-pre--release-orange.svg" alt="Pre-release"></a>
</p>

# Brain

**A memory engine for AI agents.** Your agent writes what it learns in natural
language and reads it back by meaning rather than by key. Brain owns its
storage, its wire protocol and its index, so there is one process to run
instead of a vector store, a graph store, a full-text index, an extraction
pipeline, and the glue that tries to keep the four consistent.

It is built for applications that hold memory **on behalf of many end users**.
Three properties follow from that and shape everything else:

- **Multi-tenant by construction.** Every row belongs to a `(namespace, space)`
  pair, and the scope comes from the API key the connection presented — never
  from the request. A caller cannot name the space it writes to.
- **Encrypted per end user.** A row names the *subject* it belongs to, and that
  subject's data key is what its text, its embedding and its write artifact are
  sealed under. Erasure is implemented by destroying the key, and it produces a
  signed receipt that states its limits as well as its guarantee.
- **Thread-per-core.** The shard runtime is [glommio](https://github.com/DataDog/glommio)
  over `io_uring`, one shard pinned per core, one writer per shard.

> ### Brain is Linux-only
>
> `io_uring`, `mmap`/`mremap`, `fallocate` and `FICLONE` have no sane
> cross-platform substitute, so `brain-storage` **fails to compile** on macOS,
> Windows and BSD rather than falling back silently. Kernel ≥ 5.15. On a Mac,
> run the container or use the supplied dev container — see
> [Platform](#platform).

---

## Writing and reading back

Brain ships the database, not a client. The clients live in
[`brain-sdk`](https://github.com/arc-labs-ai/brain-sdk) (Rust, Python,
TypeScript). In Python:

```python
from brain_db_sdk import Auth, BrainClient, EncodeBuilder, RecallBuilder

# Auth is mandatory. There is no anonymous mode and no config knob to disable it.
with BrainClient.connect("127.0.0.1", 8080, Auth.token(b"brain_...")) as client:
    client.encode(EncodeBuilder("Priya pushed the Helios launch to next Friday").build())
    client.encode(EncodeBuilder("Alex said the staging cluster keeps OOMing").build())

    # The cue shares no words with either memory. It is matched by meaning.
    answer = client.recall(RecallBuilder("what slipped on the schedule?").limit(5).build())

    for memory in answer.memories:
        print(memory.text)
```

A recall answer carries two channels. `answer.memories` is the evidence.
`answer.claims` is the answer itself, when the caller declared one — a
`(subject, predicate)` cell that Brain resolves out of its cell index rather
than out of a similarity ranking. `answer.shape` says which you got:
`PASSAGES` has no claim and its memories *are* the answer, `SINGULAR` / `SET` /
`CONTESTED` carry claims, and `EMPTY` is an explicit *nothing I hold answers
this* — never a nearest match returned out of politeness. Declaring a shape is
optional; asking for neither gives you `PASSAGES`, reported as not-declared
rather than as something Brain inferred.

The same surface is available over HTTP/JSON through
[`brain-edge`](https://github.com/arc-labs-ai/brain-edge), which defines the
JSON contract and is open source.

---

## Running it

From the `brain-db` checkout, use Docker Compose 2.24 or later:

```bash
cp .env.example .env     # then fill in the two required values below
docker compose up -d --build brain
```

Compose passes the full `.env` to Brain. For a published image and the
configuration load order, see [Deploying Brain](DEPLOY.md).

```bash
curl -fsS http://127.0.0.1:9091/healthz   # liveness
curl -fsS http://127.0.0.1:9091/readyz    # 200 once every shard serves
```

### Required settings at startup

The stock Compose launch requires `BRAIN__ADMIN__TOKEN` and
`BRAIN_EMBED_OPENAI_KEY` in `.env`. The server checks the following settings
before any startup side effects and reports every missing setting in one error.

| Setting | How to supply it |
|---|---|
| `[admin] token` | Set a nonblank token in TOML or through `BRAIN__ADMIN__TOKEN`. Every `/v1/*` admin route requires it as a bearer token. |
| Embedding API key | Set the nonblank variable named by `[embedder] key_env` (typically `BRAIN_EMBED_OPENAI_KEY`), or configure a readable, nonempty file with `[embedder] key_file`. |

On first boot, Brain embeds three frozen probe inputs and binds the data set
to the vector space they measure. Startup fails if the probe is throttled or
otherwise unsuccessful.

Compiled defaults have the lowest priority, followed by the selected TOML
and then nonblank `BRAIN__` overrides. The TOML path comes from `--config`,
then `BRAIN_CONFIG`, then `config/dev.toml`. Every `BRAIN__` value is
trimmed of surrounding whitespace before it applies, and empty or
whitespace-only values count as unset. Unknown `BRAIN__` keys, and values
that do not parse as their field's type, cause an error naming the variable.
The TOML `[admin] token`, `[llm.credentials] kek` and `[keystore] signing_seed`
are trimmed when the file loads, and a blank one counts as unset.
Launchers pass `.env` values into the process environment. The server
never reads `.env` directly.

The embedding endpoint itself is declared in `[embedder]` — the vendor, a proxy
or gateway, or a local vLLM or Ollama. Whatever answers there must answer the
OpenAI embeddings shape. `dimensions` must equal the width the build was
compiled for.

### Ports

| Port | Surface | Expose? |
|---|---|---|
| **8080** | Data plane — the binary wire protocol, CBOR over TCP. SDKs connect here. | yes |
| **9091** | Public HTTP — `/healthz`, `/readyz`, `/metrics`. Nothing else. | yes |
| **9092** | Admin HTTP — `/v1/*`: key mint and revoke, snapshots, backfill, audit, erasure, legal holds. | **no** — loopback inside the container; reach it with `docker compose exec` |

`curl` reaches only the metrics listener. The data port speaks a binary
protocol, not HTTP.

### Docker needs two concessions

`--security-opt seccomp=unconfined`, because the default profile blocks the
`io_uring` syscalls, and `--ulimit memlock=-1`, because each shard's reactor
pins its submission and completion rings. Without the raised memlock limit no
shard comes up at all. Both are set in the shipped `docker-compose.yml`.

### Before a namespace can write

A deployment holds **no LLM provider credential of its own** — there is no
`[llm] api_key` and no `OPENAI_API_KEY` gate. A namespace registers its own key
over the wire (`LLM_CREDENTIAL_PUT`), Brain seals it, and the model-backed
stages bill the tenant that owns the memory being processed. Extraction and
HyPE both need it, so until a namespace registers one its writes are refused
rather than stored ungrounded.

There is a second credential, not one: `EMBED_CREDENTIAL_PUT` registers a
tenant's own embedding key, because every write Brain accepts and every
semantic read it serves costs an embedding call. Registering one does not cover
the other. A tenant brings a key, never a model — the shard's indexes hold
vectors from exactly one model, so registration is refused unless the named
provider's vector space is the one the arena is already bound to.

The full operator guide — sizing, upgrade and rollback, backup, minting the
first API key — is [`DEPLOY.md`](DEPLOY.md).

---

## The concepts

**Namespace** — the tenant. It owns schemas, credentials and spaces, and it is
the routing unit: `BLAKE3(namespace) % shard_count` (with per-namespace
overrides) picks the shard, and every space of that namespace lives on it. Its
lexical indexes are its own, so no read walks another namespace's postings.

**Space** — one of a tenant's applications, and the isolation unit a key is
bound to. The id is derived, not assigned:

```text
space_id = UUIDv5( UUIDv5(BRAIN_ROOT_NAMESPACE_UUID, namespace), space_string )
```

Folding the namespace into the seed means the same space string under two
namespaces lands on two disjoint ids. The derivation is pinned by a golden
test, because changing it would re-key every space in every deployment.

**Subject** — the end user, agent or service account a row belongs to. The
application supplies the id; the engine never mints one. This is the identity a
data key is derived for and the identity an erasure destroys. A row that carries
no subject carries no erasable content. The all-zero id is the reserved
**knowledge base**: curated content with no contributing end user, readable by
every key in the namespace, which no erasure reaches.

**Session** — a soft grouping inside a space: a conversation, a run, a thread.
A filter and a grouping key. **Not a boundary.**

**Memory** — what you wrote, plus its embedding and the write-artifact bundle
the pipeline produced. All three are sealed; none has a plaintext form.

**Entity** — a canonical noun with a stable UUID identity, an alias list and
typed attributes. Each spelling of its name lives on a *mention* sealed under
the subject who named it, which is why an entity survives an erasure while its
readable name may not.

**Statement** — a typed claim: a subject, a predicate, an object, a confidence
and a validity window, with evidence back to the memories it came from. Claims
land in a **cell**, one `(subject, predicate)` pair, which is what lets a read
ask *what is the current value here* instead of *what looks similar*.

**Relation** — a typed binary edge between two entities, with cardinality and
evidence.

> **One word, two meanings.** A statement's *subject* is the S of its triple —
> the entity the claim is about. A row's *subject* is the end user it belongs
> to. The repo uses both; they are unrelated, and only context separates them.

Entities, statements and relations are derived from memories by a three-tier
extractor pipeline — pattern, then a classifier, then an LLM, in that
order, so the LLM tier sees the cheap tiers' output. A candidate persists only
if its type is declared in an active schema; the seeded `brain:` system schema
is always one of them, so extraction runs on every deployment with no mode to
switch on. Declaring your own types is additive: it widens what is admitted and
lets typed queries range over your vocabulary.

---

## Architecture

Two runtimes on one host. The connection layer is Tokio — accept TCP, optional
TLS, validate the 31-byte `BRNF` frame header, dispatch. The shard layer is
glommio: thread-per-core, `io_uring`, one writer per shard. They talk over
channels; per-shard data never crosses the boundary.

A shard serves requests concurrently on its one core. Writes serialize
structurally rather than by a lock — a redb write transaction contains no
`await`, so it is atomic on a single-threaded executor.

### What one shard holds

| Structure | Role |
|---|---|
| Arena | mmap'd file of 64-byte slots: occupancy, slot version, embedding-model fingerprint, timestamps. **No embedding** — the vector lives sealed in redb. Populated by WAL recovery and read once per restart to rebuild the index. |
| WAL | Per-shard, segmented, over `glommio::io::BufferedFile` (`io_uring`, buffered — *not* `O_DIRECT`). Group commit via `write_at` + `fdatasync`. Every record carries CRC32C and an LSN. |
| redb | Embedded ACID B-tree: memory metadata, edges, the typed-graph tables, the cell index, idempotency, the durable LSN checkpoint. |
| HNSW × 5 | Memory, entity, statement, HyPE question, and the statement↔question bridge. Full precision, exact cosine. |
| tantivy × 2 | BM25 over memory text and over statement text, per namespace. |
| LLM cache | A separate redb for extractor and HyPE responses, with TTL. Each response is sealed under its memory's subject key, so erasing the subject makes it unreadable and unaddressable. |

### The write path

The shard writer reserves pending-index capacity for the whole memory write
batch before appending to the WAL. `hnsw.pending_capacity` defaults to 1,024
slots per shard and has a minimum of 1,000 slots per shard.

- If the batch needs more slots than the shard's total pending-index capacity,
  the writer returns `InvalidRequest`. Split the batch into smaller batches.
- If the batch fits within total capacity but the pending tier has too few
  free slots, the writer returns `Overloaded` (`0x0091`). Retry later.

Both refusals occur before WAL append and leave no changes from the rejected
write batch. For an admitted batch, the lexical hand-off enqueues work and can
apply backpressure before the acknowledgement.

```mermaid
flowchart TB
    C["client — ENCODE text"] --> W["shard writer"]
    W --> R["reserve pending-index capacity"]
    R -->|needs more than total capacity| I["InvalidRequest — split the batch"]
    R -->|fits total capacity but too few free slots| O["Overloaded 0x0091 — retry later"]
    I --> C
    O --> C

    subgraph ACK["inside the ack"]
        direction TB
        S1["WAL append — group-commit fdatasync"]
        S2["redb apply — every phase + idempotency stamp"]
        S3["redb commit"]
        S4["install searchable pending overlay entries"]
        S5["lexical hand-off — enqueue, backpressures"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    R -->|capacity reserved| S1
    ACK -->|durable ack| C

    ACK -.->|queued| BG["per-shard background workers"]
    BG --> B1["auto-edge · space-link · causal-edge"]
    BG --> B2["extractors · HyPE questions · statement-embed"]
    BG --> B3["lexical index commit"]
    S4 -.-> P["background HNSW publication"]
    P --> G["published HNSW graph"]
    BG -.-> J["settlement journal"]
    J -.->|lifecycle events| C
```

The write is searchable by text at acknowledgement. Embedding runs in the
background, and publication folds pending vectors into the HNSW graph.
Edges, extraction, HyPE questions, and the lexical commit can lag an
acknowledged write. SUBSCRIBE streams background progress
from the durable settlement journal. Scope it to the memory ID in the
effective space, match lifecycle `write_lsn` to the write response's `lsn`,
and wait for `Settled` or `Halted`. Resume with `from_cursor`.

Every mutation in Brain — encode, forget, link, entity create, statement
supersede, extractor outcome, slot reclaim — is one `Write` composed of phases,
applied against one redb transaction, in one WAL envelope, with one event
burst. There is no separate "typed-graph write" path.

### The read path

A recall fans out across lanes — semantic over HNSW, lexical over BM25, and the
entity graph — and fuses them by reciprocal rank fusion:

```text
RRF_score(d) = Σ_i  w_i / (k + rank_i(d))
```

RRF ranks by agreement across lanes rather than by any one lane's score scale,
which is why a lexical hit and a semantic hit can be compared at all. A cross-
encoder reranker exists and would re-sort on
`normalize(fused_score) + 0.5 · normalize(logit)` — but it **ships disabled**
and the image carries no weights. See [Limitations](#limitations).

A declared cell is a different read entirely: it resolves out of the cell index
by key, which is why `EMPTY` can mean *nothing was ever written here* rather
than *retrieval came up short*.

### Encryption and erasure

Keys form a tree. Destroying a node makes every ciphertext beneath it
unrecoverable wherever that ciphertext exists — the live store, a snapshot, a
backup — and the read then refuses rather than returning less.

```text
deployment key ring (KEK)
└── space key                      one per (namespace, space); a space purge destroys it
    ├── name-tag MAC key           entity name tags, comparable across subjects in the space
    ├── space-level payload key    rows naming no subject: cover, but NOT erasure
    └── subject data key           one per subject — this is what an erasure destroys
        └── row payloads           memory text · write artifact · embedding · mentions · audit
```

A memory's text, its artifact bundle and its embedding are sealed together and
by the same key, because sealing any one alone would be cosmetic: the artifact
bundle holds the analyzed term list for the very text beside it, and a stored
embedding reconstructs an approximation of its source text. There is no
unsealed form for a reader to fall back to.

**Erasure has exactly one way to fail**: a keystore backup taken before a
destruction carries the wrapped key live again. So a destruction is a *record*
before it is an absence — signed, hash-chained, and replicated to write-once
storage under separate custody before the key is destroyed — and a keystore
opens only at or ahead of that log. `POST /v1/erasure` is an operator action on
the admin plane, deliberately not a wire request; a legal hold refuses the whole
request and nothing is applied.

The receipt a tenant receives contains **nothing erasable** — identifiers,
counts, timestamps and log positions, never content — which is why it never
itself needs erasing. It carries a not-reached register alongside the
guarantee, because a receipt naming only what was destroyed would be a narrower
truth presented as a complete one. Read the register digest narrowly: it is
tamper-evidence over this build's disclosure, not evidence that the disclosure
is whole.

### Security

- **Authentication is mandatory and fail-closed.** Every data-plane connection
  presents an API key at handshake. The server stores only `BLAKE3(secret)`;
  the plaintext never touches disk.
- **Scope comes from the key record**, not the request: `(namespace, space,
  permissions)` is read out of the key the connection authenticated with.
- **Permissions are a bitfield** of twelve capabilities: `ENCODE`, `RECALL`,
  `FORGET`, `LINK`, `SCHEMA_UPLOAD`, `ADMIN`, `ACT_AS`, `LLM_CREDENTIAL`,
  `RESOLVE`, `INTROSPECT`, `SCHEMA_ADMIN`, `MAINTENANCE`. `INTROSPECT` reads
  namespace configuration; `SCHEMA_ADMIN` replaces and drops declared types;
  `MAINTENANCE` controls backfill cancellation. These three are delegable;
  schema administration and maintenance are excluded from `READ_WRITE`.
  `LLM_CREDENTIAL` is separate from both `ADMIN` and the write
  bundle on purpose — a key that can store a memory must not also be able to
  replace the credential that pays to process it. `RESOLVE` is in no bundle,
  and needs a trust tier at least as high as the contest it is used on.
- **Delegation is bounded.** A trusted service principal — an edge or gateway
  fronting many tenants — may hold `ACT_AS` and set a per-request
  `act_as { namespace, space }`. Honored only when the target is in that key's
  allowlist and the delegated grant is bounded by what the delegator holds.
  `ADMIN`, `ACT_AS` and `LLM_CREDENTIAL` never survive a delegation hop, so a
  delegated operation can never itself delegate.
- **Wire TLS is opt-in, and TLS 1.3 only when on.** rustls with `aws-lc-rs`;
  TLS 1.2 is compiled out, so there is no downgrade to negotiate. `enabled =
  true` without both PEM paths is refused at boot rather than serving
  plaintext.
- **The admin plane stays on loopback.** Front it with your own proxy rather
  than publishing 9092.

Threat model and hardening: [`SECURITY.md`](SECURITY.md). **Report
vulnerabilities privately**, never as a public issue.

---

## Memory lifecycle

Memory commands operate in the caller’s exact namespace and space. Create the
space with `SPACE_CREATE` before issuing memory commands. Set `extraction` to
`enabled` (the default) or `disabled` at creation. The mode is fixed for the
life of the space, and a replay with a different mode fails with
`InvalidField(extraction)`.

| Command | Required grant | Result |
|---|---|---|
| `MEMORY_INSPECT` | `RECALL` | Read memory anatomy. Supply `as_of` in Unix nanoseconds to read statements, relations and links at a record time. The time must fall between memory creation and the request time and within retained history. |
| `MEMORY_HISTORY` | `RECALL` | Page through the durable memory history oldest first. Each entry has `at` and `change`, with optional `object_id`, `by_memory` and `actor`. The page size is 1–100 (default 50). Pass `next_cursor` as `cursor` for the next page. `truncated_before` is the record time of the retention boundary when older entries have been trimmed. |
| `MEMORY_RELATED` | `RECALL` | Read `shared_entity`, `shared_relation`, `contradicts`, `supersedes`, `superseded_by` and `same_exchange` groups. Each gives the exact count of (memory, via) pairs and a strongest-first page with a requested limit of 1–100 pairs (default 5). Supply the same `group` with its `next_cursor` to continue. |
| `MEMORY_SUPERSEDE` | `ENCODE` and `FORGET` | Store the replacement and mark its predecessor superseded in one transaction. Returns `memory_id`, `superseded_id`, `lsn` and `pending_stages`. |
| `RESTORE` | `FORGET` | Restore one soft-forgotten memory before its deadline. Returns `memory_id` and `outcome` of `restored` or `already_active`. |
| `REEXTRACT` | `ENCODE` | Re-run failed or skipped extraction for one memory. Returns `memory_id`, `outcome` of `queued` or `already_extracted`, and `write_lsn`. A forgotten memory returns the named conflict `forgotten`. |

History change names are `stored`, `fact_added`, `fact_superseded`,
`fact_retracted`, `relation_added`, `relation_superseded`, `linked`,
`unlinked`, `superseded`, `forgotten`, `restored` and `reextracted`.

Server settings under `[memory]` control listing work, the restore window and
history retention.

| Setting | Default | Effect |
|---|---:|---|
| `list_visit_budget` | 4096 candidates per page | Counts rejected candidates too. When the budget stops the scan, continue with `next_cursor` even if the page is empty. `scanned_through` gives the last visited creation time. |
| `forget_grace` | 604800 seconds (7 days) | Time from the committed soft forget until restore is refused. `FORGET` returns the deadline in `restore_until` as Unix nanoseconds, with null for a hard forget. |
| `max_entries_per_memory` | 5000 | Maximum history entries retained per memory. |
| `max_age` | 2592000 seconds (30 days) | Maximum age of a retained history entry. |

`ENCODE` and `MEMORY_SUPERSEDE` accept an optional `client_request_id` in the
request envelope. Supply a nonempty opaque string of at most 128 UTF-8 bytes.
For key-authenticated writes the memory row’s `source` carries the optional
request ID and the authenticated connection principal’s `key_id`. The row
carries `session_id` and `session_ordinal` alongside `source`.

For lifecycle notifications and resume behavior, see the
[native streaming specification](spec/04_wire_protocol/06_streaming.md#journal-events-and-resume).
For named failures, see the
[native error mapping](spec/04_wire_protocol/07_error_handling.md#named-memory-lifecycle-conflicts).

## Memory reads

These native operations read the effective namespace and space.

| Operation | Result |
|---|---|
| `MEMORY_LIST` | Page by creation time with literal lexical search and filters for kind, lifecycle state, pipeline, speaker, entity, session, IDs and creation range. Totals are tagged exact, estimated or unknown. |
| `RECALL` | Rank matches with kind, speaker, entity and lifecycle filters. Use `state=forgotten` to recall soft-forgotten memories before their restore deadline. Each hit includes its matched question when available. |
| `MEMORY_GET` | Read one memory’s text, metadata, lifecycle and durable pipeline stages by ID. A soft-forgotten memory is readable until its restore deadline. An extraction-disabled space reports extraction and stages that depend solely on it as `skipped`. |
| `MEMORY_INSPECT` | Read anatomy sections with totals and truncation indicators, plus pending sections for work in progress. The vector is opt-in. |
| `SPACE_STATE` | Read the space census, including statement counts, restorable forgotten counts and counts by kind. |
| `SESSION_GET` | Read one session’s title, timestamps and memory count. Filter `MEMORY_LIST` by session to read its memories. |
| `MEMORY_SIMILAR` | Rank peers by cosine similarity to a stored memory vector, with an optional same-speaker filter. Returns the ranked prefix that fits in the response frame. `incomplete` signals that the scan budget left rows unvisited or the frame budget omitted ranked peers. |

See the [native frame layouts](spec/04_wire_protocol/05_frame_layouts.md) for
request and response fields.

## Limitations

Listed so they are not mistaken for bugs. Each one is the current state of this
tree, not a roadmap summary.

- **Single-node. No replication.** Node loss means restore-from-snapshot.
  Clustering and replication are both unstarted.
- **Linux only.** `io_uring` and friends. The build fails loudly elsewhere.
- **Cross-encoder rerank ships off, with no weights.** The default build
  leaves out the opt-in `rerank` cargo feature and loads no reranker,
  `[rerank] enabled = false`, and no image or script downloads a
  cross-encoder model. Setting `enabled = true` is **not** a graceful
  degradation to RRF-only: the shard fails to spawn with
  `CrossEncoderInitFailed`. Left
  disabled, every recall orders by RRF alone, nothing is refused, and
  `GET_CAPABILITIES` reports `rerank: false` so a client knows what it holds.
- **Consolidation summarizes only for a namespace with an LLM credential.**
  Each summary is billed to the namespace whose memories it consolidates,
  through the credential that namespace registered; a namespace without one
  gets no consolidated memory.
- **One embedding model per data set, bound at first boot.** Changing models requires an empty data directory and a full re-ingest.
  Retrieval quality and language coverage are properties of the endpoint you
  pointed `[embedder]` at, not of Brain.
- **A delegated write names no subject.** `act_as` selects a namespace and a
  space, never a subject, and nothing on the wire carries an end user's subject
  id. So a delegated write's payloads are sealed under the space-level key —
  cover against a space purge, but **outside the reach of any subject
  erasure** — and an entity-mention write is refused outright rather than
  attributed to the delegating credential. This is the hosted path, so it is
  the gap that matters most.
- **The destruction log's head is not anchored by the engine.** The chain is
  tamper-evident against an outsider; making it evidence against the *operator*
  needs the head anchored to write-once storage under separate custody, and
  nothing here publishes that anchor today. Stated, not assumed.
- **The plugin surface is unwired.** `brain-plugins` compiles, and nothing in
  the workspace depends on it: no shard builds a registry, no plugin ships, and
  the enricher seam is invoked only from its own tests. `brain-extractors`'
  `enricher_hook` and `supersede_source` likewise have no production call site.
- **Several workers are off by default**, and the operator opts in:
  `EntityGc`, `StatementReclaim`, `PredicateGc`. `Residency` is disabled
  deliberately — the only residency source that exists is the inert one.
- **No index quantization.** `brain-index` implements and exports the PQ
  primitives, but no index path builds or reads a quantized store and
  `IndexParams` carries no PQ settings. Nothing in a running deployment is
  quantized; HNSW is RAM-heavy at scale.
- **Slot reuse is not on the live write path.** The free-list allocator is
  implemented and exercised by recovery, but the writer still mints from a
  `next_slot` atomic. Slot *versioning* is enforced regardless, via the
  `MemoryId` encoding, so a stale reference resolves to `NotFound` and never to
  someone else's data.
- **`SUBSCRIBE`'s similarity filter has no initial snapshot.** A `similar_to`
  subscription gates live events; `include_history` applies the other filters
  only.
- **Recall ranks; it does not adjudicate.** Memories are ranked by relevance,
  so a superseded claim's source memory can still outrank the one that replaced
  it. Supersession is modelled on statements, which is what the cell index is
  for.
- **No query language.** The wire protocol is typed RPC. A SQL-like text
  language would be a separate, much larger effort.
- **Fine-grained access control is out of scope.** Authentication and
  space-level authorization exist; per-memory ACLs, field-level security and
  time-bounded permissions do not.

### On performance numbers

This README publishes none, and that is deliberate. The engineering targets in
[`spec/19_benchmarks/`](spec/19_benchmarks/02_performance_targets.md) have not
been captured on reference hardware, and retrieval-quality figures from the
evaluation rig are not reproducible run to run at the precision a headline
number would imply. Measure on your own corpus. The `brain_*` metrics on
`:9091` and the per-stage write and retriever histograms are there to make that
straightforward.

---

## Current state

Pin an exact image tag or digest and deploy the server and clients together.
Follow the [reset procedure](spec/00_overview/03_versioning.md#reset-procedure)
when a stored format changes.

**The spec is the contract.** [`spec/`](spec/) is 148 normative documents
across 21 sections; where the code and the spec disagree, the code is wrong.
Drift tests in `crates/brain-protocol/tests/` fail CI if the opcode and error
tables in the spec stop matching the enums in the code.

Planned work is in [`ROADMAP.md`](ROADMAP.md). Nothing there is a commitment or
a date.

---

## Clients

Brain's public interface is the wire protocol. Clients ship separately.

| | |
|---|---|
| [`brain-sdk`](https://github.com/arc-labs-ai/brain-sdk) | Rust, Python and TypeScript. Native wire *and* an HTTP tier; the three share no code and are held to one conformance corpus. |
| [`brain-edge`](https://github.com/arc-labs-ai/brain-edge) | The open-source HTTP/JSON front door. Defines the `/v1/*` JSON contract that the hosted gateway also serves. |
| [`brain-mcp`](https://github.com/arc-labs-ai/brain-mcp) | A managed MCP server over remote Streamable HTTP, fronting the same `/v1/*` surface. |
| [`brain-shell`](https://github.com/arc-labs-ai/brain-shell) | Interactive REPL. |
| [`brain-eval`](https://github.com/arc-labs-ai/brain-eval) | Evaluation, perf and soak harness. |

---

## Platform

**Linux, kernel ≥ 5.15** — the LTS series with a stable `io_uring` surface.
Kernel 6.x is preferred. x86_64 with SSE 4.2, or ARM64 with the CRC32
extension.

Brain vectorises exactly one kernel — the L2-norm and cosine used by the
brute-force semantic lane — through the portable `wide` crate. There are no
hand-written AVX2 or NEON intrinsics and no runtime CPU-feature detection, so
no machine gets a faster code path than another.

---

## Building from source

For working *on* Brain. Rust **1.95+**, edition 2021. On macOS or Windows the
dev container is the only supported path.

**Requires:** Docker and [`@devcontainers/cli`](https://github.com/devcontainers/cli).

```bash
git clone https://github.com/arc-labs-ai/brain-db
cd brain-db
just docker-up            # builds the image, starts the container, runs post-create
just docker-shell         # bash inside it
```

Inside the container, export `BRAIN__ADMIN__TOKEN` and
`BRAIN_EMBED_OPENAI_KEY` before starting the server.

```bash
just verify                                               # fmt-check + build + clippy -D warnings + test + check-skills
cargo run --bin brain-server -- --config config/dev.toml

curl -s http://127.0.0.1:9091/readyz                      # 200 when all shards serve
curl -s http://127.0.0.1:9091/metrics | grep '^brain_'
curl -s -H "Authorization: Bearer ${BRAIN__ADMIN__TOKEN}" \
     http://127.0.0.1:9092/v1/shards                      # admin plane
```

`just test` runs [`cargo-nextest`](https://nexte.st) plus doctests. Some tests
are `#[ignore]`-gated — they need a real model, a live provider key, or are
long-running — and run with `cargo nextest run --run-ignored all`.

`just prod-verify` is the closest local match to CI: it adds the lockfile
check, `--all-features` clippy, a warning-free doc build and a release-binary
smoke. The release binary cannot build natively on macOS.

### What CI actually gates

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) is authoritative. Its
jobs run in parallel:

- **Lint** — `cargo fmt --check`, a `cargo metadata --locked` check that the
  lockfile agrees with the manifest, `clippy --all-features -D warnings`, and a
  compile check of benches and examples.
- **Cargo doc** (`RUSTDOCFLAGS=-D warnings`), **Doc tests** and a **Release
  build smoke** of `brain-server`.
- **Build tests** — builds every test binary once, without debug info, and
  writes one `cargo nextest archive` per shard group (`server`: brain-server;
  `rest`: every other crate).
- **Test (group k/n)** — each job downloads only its group's archive and runs
  one nextest hash partition of it with `--profile ci`: no retries, and
  brain-server's tests one at a time, since each boots a shard. `server` runs
  as 8 partitions and `rest` as 3, each job within its 30-minute timeout.
- **Build & test** — the required check; it passes only when every job above
  passed.

[`.github/scripts/test-shards.sh`](.github/scripts/test-shards.sh) holds the
group table and each group's partition count. `check` fails unless every lib,
bin and test target of every workspace member is in exactly one group and each
group's partitions 1..n are each a test job; `check-archives` fails unless every
built test binary is in exactly one archive. A new crate joins `rest`.
Separate jobs run Miri over `brain-storage`'s unsafe byte-logic units and
`cargo audit`. `fuzz/` holds cargo-fuzz targets.

Note that CI does **not** run the criterion benches. They stay compile-checked
and are operator-run tools, not gates.

---

## Repository layout

Sixteen crates. `brain-storage` is the only one permitted `unsafe`, and only
for memory mapping.

```
crates/
├── brain-core/         Shared value types: ids, kinds, bounds. No I/O, no async.
├── brain-crypto/       The key tree, sealing, and the signed destruction log
├── brain-protocol/     Wire protocol: frames, opcodes, codec, schema DSL
├── brain-storage/      Arena + WAL + recovery          (Linux-only; the unsafe crate)
├── brain-metadata/     redb tables: memory, entity, statement, relation, cell index
├── brain-index/        HNSW × 5 + tantivy × 2 + retrievers
├── brain-embed/        Embedding surface: dispatcher trait, cue cache, fingerprint
├── brain-rerank/       Cross-encoder reranker          (ships disabled, no weights)
├── brain-planner/      Plan tree + cost model + executor + RRF fusion
├── brain-extractors/   Pattern → classifier → LLM, and the resolver gauntlet
├── brain-plugins/      Plugin surface                  (nothing depends on it yet)
├── brain-llm/          Provider clients, credential resolver, router, pricing, egress
├── brain-ops/          Every data-plane verb's handler; the one write model
├── brain-workers/      Background workers, one scheduler per shard
├── brain-http/         HTTP/1.1, WebSocket and SSE transport
└── brain-server/       Server library + the `brain-server` binary
```

---

## Documentation

| | |
|---|---|
| Guides and SDK reference | [docs.arc-labs.ai](https://docs.arc-labs.ai) |
| Try it in the browser | [playground.arc-labs.ai](https://playground.arc-labs.ai) |
| Deploying and operating | [`DEPLOY.md`](DEPLOY.md) |
| Security policy and threat model | [`SECURITY.md`](SECURITY.md) |
| Release history | [`CHANGELOG.md`](CHANGELOG.md) |
| Planned work | [`ROADMAP.md`](ROADMAP.md) |
| Contributing | [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) |
| **Specification** (normative) | [`spec/`](spec/) — entry point and glossary at [`spec/00_overview/`](spec/00_overview/00_index.md) |

Keep design plans in the PR or issue that closes them.

---

## Contributing

Start with [`CONTRIBUTING.md`](CONTRIBUTING.md). A few rules are stricter than
usual because Brain is pre-release:

- **The spec leads the code.** Where they disagree, the code gets fixed.
- **The storage invariants are non-negotiable** — WAL-before-acknowledge,
  single writer per shard, CRC on every record and slot, slot generation in the
  `MemoryId`, idempotency by `RequestId`, tombstone grace before reclamation,
  and fail-stop rather than silent corruption.
- **Update format owners and consumers together.** Use a fresh data root at
  a storage cutover.
- **New dependencies require justification** in the commit message.

Run `just verify` as you work and `just prod-verify` before you push.
Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). By
submitting a pull request you agree your contribution is licensed under the
Apache-2.0 terms (per Apache-2.0 §5).

A good bug report names the version or image digest, the platform and kernel,
the config that reproduces it, and the relevant `brain_*` metrics or log lines.

---

## License

[Apache-2.0](LICENSE). Source, specification and documentation are under the
same license.

Repository: <https://github.com/arc-labs-ai/brain-db>
