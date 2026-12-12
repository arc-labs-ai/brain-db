# §20 — Tenancy & Isolation

*Normative home for Brain's multi-tenant memory model — the contract the other sections
reference.*

> **Vocabulary.** The scope tiers are `namespace → space → session`. The connection-lifetime
> concept is named **connection**, leaving `session` to mean a grouping inside the memory tier.

## 1. Purpose — the two isolation axes

An application built on Brain has **two independent axes of isolation**, and conflating them is
the dominant failure mode of memory systems:

| Axis | Cardinality | Lifetime | Mechanism |
|---|---|---|---|
| *Who is calling* (org / app) | small (10²–10³) | long-lived | a **credential** (API key) |
| *Whose memory this is* (end-user) | **large (up to 10⁶ per org)** | dynamic, churny | a **data-partition key resolved server-side** — from the credential, or from the `act_as` slot on a delegating principal |

**MUST:** Per-end-user isolation MUST be enforced in the index as a storage-key prefix, **not**
by minting a credential per end-user.

## 2. The scope model — `namespace → space → session`

Three nested tiers, plus the records:

| Tier | Meaning | Set by | Isolation |
|---|---|---|---|
| `namespace` | organization / product / environment | resolved from the API key at AUTH | **hard wall** |
| `space` | the isolation unit — one end-user, or one purpose | **resolved from the API key at AUTH**; a delegating principal may instead select it per request through the `act_as` slot (§3) | **hard wall** |
| `session` | a conversation / run within a space | optional per-request grouping | **soft grouping, not a wall** |

- **MUST:** Every stored row (memory, entity, statement, relation) carries an owner scope
  `RowScope = (namespace_id: u32, space_id: [u8;16])`, immutable for the row's life.
- **MUST:** `space` is the sole isolation-unit noun; it is the same name across wire, storage,
  and SDK, with no alias and no second name for the concept.
- **MUST:** `session` is an **optional** grouping. It MUST NOT be a security boundary and MUST
  NOT appear in any secondary-index scope *prefix*. Isolation is `space`; session is ergonomics.
- **MUST:** Each memory belongs to exactly one session. `session_id` is a **client-chosen `u64`**
  with no server-side allocator and no name-to-id resolution — a caller picks the number, and
  `SESSION_CREATE` registers a row for one it has already chosen rather than minting it. The
  default is `session_id = 0`, where every memory encoded without an explicit session lands.

### 2.0 The reserved system namespace

- **MUST:** `brain` is the reserved system namespace, seeded at `NamespaceId::SYSTEM` (`0`);
  user namespaces intern from `1` upwards (`crates/brain-metadata/src/tables/namespace.rs:14-16`).
- **MUST:** A user schema MUST NOT declare under it. `validate()` rejects the attempt; the seed
  path alone uses `validate_system_schema()`
  (`RESERVED_NAMESPACE` at `crates/brain-protocol/src/schema/validator.rs:76`, the system-mode
  entry point at `:126-135`, and its only caller at
  `crates/brain-metadata/src/system_schema/mod.rs:83`).
- This is a *type*-namespace reservation, not a tenancy hole: the seeded entity types, predicates,
  relation types and extractors under `brain:` are visible to every tenant as vocabulary, and no
  tenant's **data** lives in namespace `0`.

### 2.1 `space_id` representation

- **MUST:** The wire/SDK carries `space_id` as a **structured opaque string** (e.g.
  `support-bot:user123`). The server MUST NOT parse sub-scopes in v1 — it is opaque.
- **MUST:** The server derives the 16-byte storage key at request ingress, deterministically, by
  folding the namespace into the seed:

  ```text
  SpaceId = UUIDv5( UUIDv5(BRAIN_ROOT_NAMESPACE_UUID, namespace), space_string )
  ```

  (`crates/brain-core/src/ids.rs:62-79`.) Equal strings under different namespaces therefore
  diverge at the id level and not only at the row-scope prefix. The derivation is one-way and
  **frozen**, pinned by a golden test: changing `BRAIN_ROOT_NAMESPACE_UUID` or the folding order
  re-keys every space in every deployment.
- **MUST:** Brain's `space_id` is **UUIDv5, never UUIDv7.** The version is load-bearing twice
  over. It is what makes the id a *derivation* — a v7 id would be freshly minted per call and
  could not be recomputed from `(namespace, space_string)` at every ingress, so routing would need
  a lookup. And because v5 is non-invertible, the `spaces` registry row is **the only place the
  original space string survives**: lose it and the id still routes and still isolates, but
  nothing can recover the human name.
- A UUIDv7 space id belongs to the hosted control plane, which keys its own records on one. The
  two must never be conflated: the control plane's v7 id is not a value Brain accepts, derives or
  stores, and Brain's v5 id is derived state the control plane should not treat as a handle.
- **MUST:** `space_id` is also the routing key: `shard_id = BLAKE3(space_id) % shard_count`
  (`crates/brain-server/src/network/routing.rs:87-99`, which consults an explicit override map
  first). So a space's whole footprint is homed on one shard, and `shard_count` cannot change
  without re-routing every existing space.
- **Rationale:** a fixed-width 16-byte storage key keeps every secondary-index prefix
  `(u32, [u8;16], …)` compact and range-scannable, and lets sharding and scope-prefix range-delete
  operate on it directly.

## 3. Isolation guarantees (the normative core)

- **MUST:** The `namespace` filter is **unconditional**. No request flag MAY widen a read across
  namespaces.
- **MUST:** Every secondary index carries a leading `(namespace_id, space_id)` prefix, so a range
  scan for one scope can physically never traverse another's rows. (Existing exception: the shared
  directional edge table, isolated by a post-scan sidecar-scope re-check.)
- **MUST:** Every id-keyed primary read re-checks the row's own `(namespace_id, space_id)` before
  returning it (defense-in-depth against a corrupt index key).
- **MUST:** Two distinct spaces with an identical `space_id` string under different namespaces
  resolve to disjoint data: `(nsA, "u1") ≠ (nsB, "u1")`.
- **MUST:** A per-request `space` selector naming a namespace outside the principal's `may_act`
  allowlist is hard-rejected (`ActAsDenied`), never silently downgraded.
- **MUST:** The `act_as` slot is carried by **every** tenant-scoped request type, not by a subset —
  memory, entity, statement, relation, graph, query, procedural, subscribe, transaction, space,
  session and credential requests all declare it, as `Option<ActAs>` omitted from the wire when
  absent. A request type that lacked it would be a verb a delegating principal could not reach, so
  the gateway above Brain would silently cap at the subset that had it.

### 3.1 Credential isolation

Isolation covers what a tenant's data costs as well as where it lives. The two fail together: a
system that keeps one tenant's rows apart but pays for their LLM calls out of another tenant's key
has not isolated them.

- **MUST:** Every LLM call resolves its authority **per namespace**, from Brain's credential
  store, keyed by the namespace of the data it is about to act on. There is no shard-wide,
  deployment-wide or fallback credential, and no privileged consumer exempt from this — HyPE, the
  extractor's LLM tier and the entity disambiguator all resolve the same way. A consumer that
  cannot name a namespace cannot make an LLM call.
- **MUST NOT:** Brain accept or construct a client from a *deployment-wide* provider API key,
  from any source. There is no configuration that supplies one, so there is nothing to get wrong.
- **MUST NOT:** a provider key be persisted in plaintext, or rendered into a log line, an error
  string or a diagnostic. A registered key is sealed under a key-encryption key before it reaches
  storage, and the types that carry one render as `[redacted]` rather than deriving `Debug`
  (`crates/brain-server/src/config/mod.rs:217-224`). This is a weaker guarantee than absence and
  is stated as such: a key-encryption key generated into the data directory protects a copied
  volume or a backup archive, not someone holding the whole directory.
- The key-encryption key comes from one of two places, and which one it is decides whether the
  deployment is backup-safe. Set, it is `[llm.credentials] kek` — 64 hex characters, overridable
  as `BRAIN__LLM__CREDENTIALS__KEK`, and recoverable from the operator's own secret manager.
  Unset, Brain generates one into the data directory as `llm_credential_kek`
  (`crates/brain-crypto/src/kek_file.rs:36`), which is right for a fresh install and wrong for
  anything with a DR plan: a backup never carries it, so a restore holds ciphertext nothing can
  open. See [`../18_failure_recovery/06_disaster_recovery.md`](../18_failure_recovery/06_disaster_recovery.md) §3a.
- **MUST:** A shard boots with an **empty** credential store. There is no seeded credential and no
  inherited one, so a fresh deployment refuses every ENCODE until each namespace registers its own.
  A store holding credentials that **none** of the loaded keys can open fails the boot audit and
  the server refuses to start rather than admitting writes it can never ground.
- **MUST:** A sealed key be bound to the namespace and provider it was registered for, so a row
  moved into another tenant's slot fails to open rather than yielding a usable key. Without that
  binding, row-level write access to the store would be a way to spend another tenant's budget.
- **MUST:** A registration be refused over a connection whose transport does not protect its
  contents. Sealing covers the key at rest; refusing the request covers it in flight.
- **MUST:** The LLM response cache carry a credential scope in its key, so a completion one
  tenant paid for is never served to another. The scope is derived from the namespace,
  never from key material.
- **MUST NOT:** a namespace with no registered credential be served out of any other namespace's.
  A definitive miss refuses the write up front with `LlmCredentialMissing`; a credential that
  merely could not be resolved right now admits it, and the stages that need an LLM report
  `Failed` with a reason. Either way the caller is told why, and no other tenant's key pays.

Brain's own minted client keys are a separate object and are unaffected: they authenticate a
connection to Brain, they cannot spend anything upstream, and the database stores only
`BLAKE3(secret)`. See [`../11_extractors/00_purpose.md`](../11_extractors/00_purpose.md)
§"The LLM tier's credential".

## 4. Space registry & CRUD

- Registry table `spaces`: `(namespace_id, space_id) → { space_string, created_at, last_active,
  memory_count, session_count, metadata }`. The leading `namespace_id` makes each namespace's
  spaces a contiguous keyspace.
- **MUST:** A space is created only explicitly, via `SPACE_CREATE`, before any memory read or
  write in it. A read or write in a space never created is refused with `InvalidArgument`
  (code 64) and the message "space not found"; no write creates a space.
- **Opcodes** (cognitive namespace, non-admin, scoped to the caller's namespace):
  `SPACE_CREATE 0x0070` · `SPACE_LIST 0x0071` · `SPACE_DELETE 0x0072` (resp `0x00F0–F2`).
- **MUST:** `SPACE_LIST` returns only the caller's namespace's spaces.
- **MUST:** `SPACE_DELETE` is scope-prefix bounded — `O(that space's data)`, never a full scan.
  It range-scans the `(namespace, space)` memory timeline and tombstones each memory through the
  single `submit(Write)` path; each tombstone fans out post-commit to the FORGET cascade, which
  tears down the backing entity / statement / relation rows. Reusing FORGET's machinery rather
  than writing a second graph teardown is what keeps one code path correct instead of two.
- **MUST:** For GDPR erasure `SPACE_DELETE` zeroes **immediately** — it is always hard, a
  sanctioned deviation from the default 7-day tombstone grace. There is no soft mode: a deletion
  request that leaves the data recoverable for a week has not satisfied the request.
- **MUST:** `SPACE_DELETE` deletes the caller's **effective** space and takes no space name.
  `SpaceDeleteRequest` carries `request_id` and `act_as`, and nothing else
  (`crates/brain-protocol/src/ops/space.rs:85-90`); the handler targets
  `ctx.executor.caller_space`, which the dispatch layer has already resolved from the API key or
  from `act_as.space_id` (`crates/brain-ops/src/handlers/space.rs:1-7,112-137`).

  The consequence has to be stated rather than inferred, because the response actively misleads.
  A caller who believes they are naming some other space — passing a name a client wrapper drops,
  or naming a space that does not exist — **erases their own space**, and the response reports
  `existed: true`, because their own space does have a registry row. `existed` describes the
  effective space's registry row; it is not an acknowledgement that a named space was found. The
  echoed `space` field is the caller's own space string, which is the only signal distinguishing
  the two outcomes.

  Selecting another space is therefore `act_as.space_id` and nothing else, and it is subject to
  §7's checks. There is no way to ask for a space by name on this verb.
- The v1 cascade is **synchronous**, tombstoning every matching memory in one pass. A very large
  space delete should chunk behind a resumable cursor; until it does, the call's duration scales
  with the space's size.

## 5. Session registry & CRUD

- **MUST:** `session` reaches the typed graph — statement/relation rows extracted from a session's
  memories carry that `session_id`, so a listed session is coherent across memory **and** graph.
  Entities carry `session_id` as first-mention provenance only — entity identity is
  session-agnostic, and `EntityView` therefore exposes no session at all. An entity first mentioned
  in one conversation and again in another is one entity; recording otherwise would fragment
  identity along a boundary that is explicitly not a wall.
- Registry table `sessions`: `(namespace_id, space_id, session_id) → { created_at, last_active,
  title?, memory_count }`, id-addressed (`session_id` is the client's opaque `u64`), listed
  newest-first via a `last_active`-keyed scope index.
- **Opcodes:** `SESSION_CREATE 0x0073` · `SESSION_LIST 0x0074` · `SESSION_DELETE 0x0075`
  (resp `0x00F3–F5`).
- **MUST:** `SESSION_LIST` is scoped to a single `(namespace, space)` — a caller lists only one
  space's sessions.
- **MUST:** The default session (`session_id = 0`) is non-deletable; memories encoded without an
  explicit session land there.
- **MUST:** `SESSION_DELETE` defaults to soft (7-day grace) with a `hard` mode, mirroring FORGET.
  It is the same cascade as `SPACE_DELETE`, narrowed to one session.

## 6. Per-space index partitioning (requirement; mechanism in §08/§09)

- **Rationale:** the per-user world inverts the old assumption (millions of spaces, few memories
  each). A shared index with a post-hoc scope filter misses a sparse space's own results at high
  selectivity.
- **MUST:** When a query is scoped to a single space and that space is small enough to scan
  exactly, retrieval routes to a per-space path: an exact cosine scan of only that space's
  vectors, reached by range-scanning the space's `MEMORIES_BY_SPACE_TIMELINE_TABLE` prefix and
  resolving each candidate's vector **from the redb artifact store** — the live by-id home for the
  full-precision embedding. Not from the arena: the arena holds only WAL-recovered vectors and is
  empty for same-run encodes, so an arena-backed lane would miss every memory written since the
  last restart. Recall on that lane is 1.0 by construction, and the lane applies the same HyPE
  union the shared path applies, so single-space paraphrase recall is not traded away for
  exactness (`crates/brain-ops/src/index/semantic_retriever.rs:249-320`).
- **MUST:** The routing threshold is the space's live `memory_count` from the `spaces` registry
  against `SPACE_BRUTEFORCE_MAX = 20_000`
  (`crates/brain-ops/src/index/semantic_retriever.rs:46`). A space above that count, or one with
  no registry row, falls through to the shared per-shard HNSW with a post-hoc scope filter — the
  path this section exists to avoid. **Per-space isolation of the retrieval route is therefore
  bounded at 20 000 memories per space**; a space larger than that is still hard-walled for
  correctness (every index prefix and every primary read re-check in §3 still applies) but is
  served by the shared index, where a high-selectivity query can miss its own sparse results. A
  per-space HNSW for large spaces does not ship.
- **MUST:** When no space is named (namespace-wide admin/analytics), the shared/low-selectivity
  path MAY be used.
- **SHOULD:** A space's memory vectors have physical locality so recall touches only that space's
  vectors. The shipped lane achieves this through the per-space timeline prefix rather than a
  contiguous arena segment.
- **Gate:** the high-selectivity recall probe is the go/no-go for the per-space route, and it is
  an executable harness rather than a paper target
  (`crates/brain-ops/tests/recall_probe.rs:1-62`). It runs both arms over the same planted
  queries — the shared index with a scope filter at the shipped `ef_search = 64` /
  `ef_search_max = 500`, and the exact per-space scan — against an adversarial corpus where each
  sparse space's one true answer is outranked globally by competitors in other spaces. The
  shared arm's failure is predicted at `occupancy × competitor_density ≳ 500`, i.e. where the
  true hit's global rank exceeds the widest beam the shared search will ever explore. A light
  smoke arm runs in the normal test sweep; the 100K–1M-node sweeps are opt-in.

## 7. Auth & `may_act`

- **MUST:** Connection identity `(namespace, space, permissions)` is derived entirely from the
  authenticated key at AUTH; clients MUST NOT send `namespace`/`space_id` as a self-identity claim.
- **MUST:** `space_id` on a data op is the per-request effective-space selector inside the
  `act_as` slot (`ActAs { namespace, space_id }`), honored only when the principal holds
  `can_act_as` and `act_as.namespace ∈ may_act`.
- **MUST:** `may_act` remains a **namespace-level** allowlist. A namespace-scoped key may select
  any `space_id` within its own namespace, and no other.
- **MUST:** The managed platform mints customer keys **namespace-scoped** (`may_act` over their
  own namespace), **never** wildcard-`may_act`. Wildcard `["*"]` is reserved for the internal
  service principal. A wildcard customer key is a cross-tenant hole.
- **MUST:** The impersonated space runs with the fixed `STANDARD_SPACE` mask —
  `ENCODE | RECALL | FORGET | LINK` (`crates/brain-metadata/src/tables/api_keys.rs:53`). A space
  is data, not a principal: it inherits nothing from the delegator by default. This is the
  no-escalation invariant **R4** (§04 handshake), and Brain satisfies it with a fixed mask
  because it has no per-space permission store to resolve against.
- **MUST:** The one widening is explicit and bounded. `act_as.grant` lets a delegating principal
  add rights to a single delegated op, and the effective mask is
  `STANDARD_SPACE | (grant & delegator & DELEGABLE)` where `DELEGABLE = SCHEMA_UPLOAD | ADMIN`
  (`crates/brain-metadata/src/tables/api_keys.rs:61-67`). So `ADMIN` reaches a delegated op only
  when the delegator both holds it and names it; `ACT_AS` is excluded from `DELEGABLE`, so a
  delegated op can never itself delegate — the non-inheritability **R4** requires — and
  `LLM_CREDENTIAL` is excluded, so a delegated op can never replace the key that pays for
  extraction.
- **MUST:** A grant naming a non-delegable bit, or one the delegator does not itself hold, is
  hard-rejected with `ActAsDenied` rather than silently masked
  (`crates/brain-server/src/network/dispatch.rs:1199-1209`). The same handler enforces **R1**
  (the principal holds the `ACT_AS` grant) and **R2** (the target namespace lies within
  `may_act`, wildcard-aware) ahead of it, and all three denials share the one error code —
  `ActAsDenied` is defined in those terms in the protocol itself
  (`crates/brain-protocol/src/error.rs:106-115`).

## 8. Deployment modes — OSS-direct and managed-through-edge, one client surface

- **MUST:** The entire tenancy model (space/session, registries, `SPACE_*`/`SESSION_*`, RowScope,
  the namespace wall, per-space partitioning) ships in Brain core and is fully usable with **no
  edge** — open-source self-hosters get a first-class multi-tenant DB.
- **MUST:** Isolation lives entirely in Brain core; brain-edge MUST NOT be an isolation mechanism.
- **MUST:** A client speaks the same wire protocol in both modes; "through the edge" means
  pointing the same client at the edge's address with the **same Brain key**. brain-edge MUST be
  a transparent passthrough that **forwards** `space_id`/`session` verbatim and MUST NOT resolve
  identities or stamp `act_as`.
- **MUST:** The end-user → `space_id` mapping lives in the customer's own application; Brain
  validates the space against the key's namespace.
- **MUST:** Call signatures are identical in both modes — the only difference is configuration
  (endpoint + token). See [`../06_sdk/00_purpose.md`](../06_sdk/00_purpose.md): the protocol, not
  a shipped library, is what makes the two modes one surface.

## Cross-references (contracts centralized elsewhere — link, don't duplicate)

- `act_as` R1–R6 contract: §04 handshake. · `may_act` mint + wildcard rules: §17 admin ops.
- Namespace wall + owner-vs-type namespace: §03 namespaces. · RowScope + registry tables: §10.
- Per-space index mechanism: §09 filtering + §08 arena. · Recall-probe arms and corpus: §6 above.
