# 04.07 Error Handling

Error handling spans two layers: error codes / frame layout / propagation (covered first), and the validation rules the server applies on every incoming frame (covered second).

## Errors

### 1. The ERROR frame

Every error is delivered as an `ERROR` frame (opcode `0x00FF`). The error frame layout is in [`05_frame_layouts.md`](05_frame_layouts.md) §72.

An error frame has the same `stream_id` as the operation that errored — except for connection-level errors (during handshake, on stream_id 0), which use stream_id 0.

An error frame implicitly carries EOS for the stream it terminates. After receiving an error, the client SHOULD NOT expect any further frames on that stream.

### 2. Error categories

The `ErrorCategory` enum classifies errors into broad groups:

| Category | Meaning | Retryable? |
|---|---|---|
| `Protocol` | Bad frame, version mismatch, malformed message | No (client bug) |
| `Authentication` | Auth failed | Maybe (refresh credentials and retry) |
| `Authorization` | Permission denied | No |
| `Validation` | Invalid argument | No (fix the request) |
| `NotFound` | Referenced entity doesn't exist | No |
| `Conflict` | Idempotency conflict, transaction conflict | No (semantic conflict) |
| `ResourceExhausted` | Out of slots, disk, rate limit | Yes (after retry-after) |
| `Internal` | Server bug | Maybe (retry; report if persistent) |
| `Unavailable` | Shard unavailable, server overloaded | Yes (after retry-after) |
| `OperatorIntervention` | Server-side fault that no retry can clear; the deployment itself is broken | No (an operator must repair it) |

The category drives client retry behavior. The client uses category to decide whether to retry, propagate, or fail fast.

### 3. Error codes

A more specific error code accompanies each category. The complete table:

#### 3.1 Protocol errors (Category: `Protocol`)

| Code | Meaning |
|---|---|
| `BadMagic` | Frame's magic bytes aren't "BRNF" |
| `BadHeaderCrc` | Header CRC32C doesn't match |
| `BadPayloadCrc` | Payload CRC32C doesn't match |
| `BadOpcode` | Unknown or wrong-direction opcode |
| `BadFrame` | Generic malformed frame |
| `OversizePayload` | Payload exceeds server's max |
| `ReservedFieldNonZero` | A reserved field had a non-zero value |
| `MalformedPayload` | CBOR payload didn't decode or failed schema validation |

**Which of these a client actually receives is narrower than the table.** The codes above are the taxonomy the codec computes internally, and the frame reader collapses every header- and payload-validation failure onto one wire code: `BadFrame`, with the specific reason in the error `message` (§14). So a client branches on `BadFrame` for bad magic, a bad header CRC, a bad payload CRC, an unsupported header `version`, a non-zero reserved field, and an oversize `payload_len` alike. `BadOpcode` and `MalformedPayload` are raised past the frame reader and do arrive under their own names, and `OversizePayload` arrives on a **response** the server could not fit in a frame (§18).

Frame flags carry no cross-flag consistency rule: no combination of the three defined flags is illegal, and a reserved flag bit set to 1 is refused along with every other header-validation failure. A malformed payload is reported by the layer that found it. The codec answers `MalformedPayload` for a body that does not decode; a vector whose declared dimension, finiteness or L2 norm is wrong decodes cleanly and is caught by the handler, which answers `InvalidArgument` naming the field — the same code and the same shape of answer as every other bad field value.

#### 3.2 Connection / handshake (Category: `Protocol` or `Authentication`)

| Code | Meaning |
|---|---|
| `NoSuchAuthMethod` | AUTH method not in WELCOME's auth_methods |
| `Unauthenticated` | AUTH credentials rejected |
| `NotAuthenticated` | Operation attempted before AUTH_OK |
| `AuthBackendUnavailable` | Auth backend (e.g., token service) unreachable |
| `SessionExpired` | Session timed out (rare; sessions are connection-lifetime) |

Authentication is mandatory on every data-plane connection — there is no anonymous mode. The auth-required failure modes all map onto the codes above; no new numbers are needed:

- **Missing credential** (`AUTH` presented nothing) → `Unauthenticated`. There is no anonymous fallback to accept the connection.
- **Unknown key** (credential resolves to no minted key) → `Unauthenticated`.
- **Revoked key** (credential names a key that was revoked via the admin surface) → `Unauthenticated`.
- **Anonymous not allowed** (a client attempts to skip AUTH or asserts identity without a credential) → `Unauthenticated`; an operation sent before `AUTH_OK` is the separate `NotAuthenticated`.
- A credential that authenticates but resolves to no provisioned namespace → `PermissionDenied` (§3.3), not `Unauthenticated`. The credential was valid; the namespace it names is not one this caller may act in.

The error `message` MAY distinguish these for the operator but the code is the same — clients treat any `Unauthenticated` as "refresh the credential and reconnect".

#### 3.3 Authorization (Category: `Authorization`)

| Code | Meaning |
|---|---|
| `PermissionDenied` (0x0030) | The caller lacks permission for this operation. This is also the code for the namespace invariants the dispatcher enforces: a request that resolves to no owning namespace (fail-closed — there is no implicit or default namespace), a request naming a namespace that has not been provisioned, a write that resolves to the reserved read-only `brain` system namespace, and any attempt to read or write across the connection's namespace boundary. |
| `AdminPermissionRequired` (0x0031) | Operation requires the `ADMIN` permission bit |
| `WrongShard` (0x0032) | Operation tried to address a different shard than the connection's |
| `ActAsDenied` (0x0033) | A request carried an `act_as` field the connection principal is not entitled to honor — either the principal lacks the `can_act_as` grant (invariant R1), `act_as.namespace` is outside its `may_act` allowlist (invariant R2), or `act_as.grant` named a bit that is not delegable or that the principal does not itself hold |

The namespace failures above are deliberately **not** separately coded. Each one is a denial of access to a namespace, and a caller's recovery is the same in every case: it is not allowed to write there. A distinct code per cause would also be an information leak — "that namespace exists but is not yours" and "that namespace does not exist" are exactly the pair a prober wants told apart. `ErrorDetails.field` names which input was at fault for an operator reading a log.

`ActAsDenied` is the dedicated code for a per-request-identity denial (see [`04_handshake.md`](04_handshake.md) §10a). It is distinct from `PermissionDenied` so that "this principal may not impersonate / may not act for that namespace" is never confused with "the effective agent lacks permission for this op" — the latter is resolved against the effective identity and surfaces as ordinary `PermissionDenied` (invariant R4). Per R1, an `act_as` the principal cannot honor is **hard-rejected** with `ActAsDenied`; the server never silently downgrades the op to the connection's own identity. Like every `Authorization`-category error it is **not** retryable. The transport precondition (R6 — `act_as` honored only over a trusted network; mTLS is not available, see [`04_handshake.md`](04_handshake.md) §4.4) is a deployment guarantee the operator owns, not a per-request error code.

#### 3.4 Validation (Category: `Validation`)

| Code | Meaning |
|---|---|
| `InvalidArgument` | A request field was invalid (details in `ErrorDetails.field`) |
| `BadSessionId` | Session ID isn't valid for this space |
| `PredicateNotInSchema` (0x004B) | Predicate qname is not declared in the active schema for this namespace. Returned in strict mode only. |
| `RelationTypeNotInSchema` (0x004C) | Relation type qname is not declared in the active schema for this namespace. Returned in strict mode only. |
| `SpaceRequired` (0x004D) | A memory request is missing its space. Slug: `space_required`. |
| `InvalidInspectCursor` (0x004F) | The cursor belongs to another memory, scope or collection, or its position is outside the collection. `details.field` names the cursor input. |
| `InspectRowTooLarge` (0x0043) | A row exceeds the byte allowance for an empty inspection page. `details.field` names the collection. |
| `ExactSpaceUnsupported` (0x004E) | The command is unsupported on an exact space: `ENTITY_RESOLVE` with `allow_create`, `RELATION_CREATE` with a nonempty `properties_blob`, `RELATION_SUPERSEDE` with a nonempty `new_relation.properties_blob`, `ENCODE_VECTOR_DIRECT`, `QUERY_TRACE`, `ADMIN_LIST_MERGE_PROPOSALS`, `ADMIN_APPROVE_MERGE`, `ADMIN_REJECT_MERGE` and `ADMIN_LIST_PENDING_CONTRADICTIONS`. Entity, relation and statement edits, `PLAN` and `REASON` are served by the space owner. Slug: `exact_space_unsupported`. |

Field-level validation is **one** code. `InvalidArgument` names the offending input in `ErrorDetails.field`, so an empty or oversize `text`, an out-of-range plan or reason budget, a `model_fingerprint` that does not match the serving embedder, a client-supplied `kind` the server will not accept, and a vector of the wrong dimension or norm all report `InvalidArgument` with the field named rather than a code apiece — a client that branched on a code per field would still have to read the field to recover. Three conditions have no code at all. A field absent from the body never reaches validation: it fails CBOR decode as `MalformedPayload`. The RECALL result cap is **clamped**, not refused, because `0` is its documented "use the server default" sentinel and the cap is a safety bound rather than a meaning the caller chose. And a strategy hint is accepted in every wire-decodable form by design, as is an edge kind: both decode infallibly, so there is no invalid value to report.

#### 3.5 Not found (Category: `NotFound`)

| Code | Meaning |
|---|---|
| `MemoryNotFound` | MemoryId references a memory that doesn't exist or is forgotten/reclaimed |
| `ContextNotFound` (0x0051) | A referenced session has no registry row in the caller's space. The code name predates the session → session rename and is kept because the wire value is what clients branch on; the condition it reports is a missing **session**. |
| `SubscriptionNotFound` | Stream isn't an active subscription |
| `SnapshotNotFound` | Snapshot name doesn't exist |
| `TxnNotFound` | Transaction id unknown to the caller's scope and connection, or its finished state is no longer retained |

#### 3.6 Conflict (Category: `Conflict`)

| Code | Meaning |
|---|---|
| `IdempotencyConflict` | Idempotency key conflicts with an existing operation |
| `TransactionConflict` | Transaction commit failed due to a conflict (e.g., a referenced memory was forgotten between operations) |
| `TransactionTimeout` | The transaction exists but is no longer active: it expired, was aborted or has committed (a retried COMMIT of a committed transaction answers its receipt instead) |
| `StreamIdInUse` | Tried to open a stream with an already-active stream_id |
| `SubscriptionLsnTooOld` | Subscription resumption LSN is past WAL retention |
| `CardinalityViolation` (0x0065) | RELATION_CREATE would violate the declared cardinality (`one_to_one` / `many_to_one` / `one_to_many`). The existing edge must be explicitly `RELATION_SUPERSEDE`d first. |
| `StaleInspectCursor` (0x0067) | The memory's derivation changed after the cursor was issued. Restart the inspection without cursors. `details.field` names the cursor input. |
| `LlmCredentialMissing` (0x0066) | The namespace has no usable LLM provider credential for a write, or no saved chat credential for VERIFY. |
| `LlmCredentialBaseUrlKeyRequired` (0x0068) | A keyless credential PUT requires an installed row with the same dialect, provider label and API base URL. Supply a fresh key to register or change the provider identity or URL. |

##### Named memory lifecycle conflicts

An `ERROR` for a `MemoryLifecycleReason` carries the native code
`TransactionConflict` (`0x0061`) and the snake_case reason in
`details.lifecycle_reason`. Edge consumers use that string for the named
failure mapping. The numeric code belongs to the native wire.

| `MemoryLifecycleReason` | `details.lifecycle_reason` | Native code | When returned |
|---|---|---|---|
| `AlreadySuperseded` | `already_superseded` | `TransactionConflict` | `MEMORY_SUPERSEDE` targets a memory that already has a replacement, including a competing request after the replacement commits. |
| `Forgotten` | `forgotten` | `TransactionConflict` | `MEMORY_SUPERSEDE` or `REEXTRACT` targets a forgotten memory. |
| `HardForgotten` | `hard_forgotten` | `TransactionConflict` | `RESTORE` targets a permanently forgotten memory. |
| `RestoreWindowClosed` | `restore_window_closed` | `TransactionConflict` | `RESTORE` reaches or exceeds the soft-forget deadline, or the tombstone lacks a deadline. |

A missing or foreign memory returns `MemoryNotFound`. Lifecycle conflicts carry
no retry hint.

#### 3.7 Resource exhausted (Category: `ResourceExhausted`)

| Code | Meaning |
|---|---|
| `OutOfSlots` | Arena has no free slots |
| `OutOfDisk` | Disk full |
| `OutOfMemory` | Process memory exhausted |
| `RateLimited` | Per-connection or per-space rate limit exceeded |
| `StreamLimitExceeded` | Per-connection concurrent stream limit |
| `TransactionLimitExceeded` (0x0076) | Per-connection open-transaction limit (1024 routes) |
| `TransactionTooLarge` (0x0077) | A transaction exceeded the 1000-operation cap, or its commit's WAL record would exceed the 16 MiB WAL payload limit (`TransactionWalPayloadTooLarge`); a commit refused for size ends the transaction |

The connection caps in §10 are enforced at accept, before TLS and before the handshake, so an over-cap connection is dropped rather than answered. There is no negotiated session and no stream on which an error frame could be sent, which is the point: shedding a connection flood must cost less than serving it.

#### 3.8 Internal (Category: `Internal`)

| Code | Meaning |
|---|---|
| `Internal` (0x0080) | Generic internal error (server bug) that may not recur on a retry. A fault known to be permanent is coded `UnrecoverableInternal` in `OperatorIntervention` instead, because the category tells clients and HTTP proxies whether to retry. |
| `StorageError` (0x0081) | Storage layer failed |
| `IndexError` (0x0082) | Vector index failed |
| `EmbeddingError` (0x0083) | Embedding layer failed |
| `MetadataError` (0x0084) | Metadata store failed |
| `Cancelled` (0x0085) | The operation was cancelled (client `CANCEL_STREAM`, server shutdown, or a parent stream aborted). Carries no `retry_after_ms`; clients MAY retry. |

#### 3.9 Unavailable (Category: `Unavailable`)

| Code | Meaning |
|---|---|
| `ShardUnavailable` (0x0090) | Shard not currently servable (e.g., during rebalance) |
| `Overloaded` (0x0091) | Server temporarily overloaded |
| `Restarting` (0x0092) | Server is restarting (drain mode) |
| `Maintenance` (0x0093) | Server is in maintenance mode |
| `RetrieverDegraded` (0x0094) | Reserved for admin and diagnostic surfaces (`/readyz`, `/metrics`) when a shard reports a degraded retriever set — e.g. a tantivy segment corruption or a graph-store `pwritev2` failure observed after spawn. Never returned to a normal RECALL: shards refuse to spawn if a required retriever is unwired, so a wired retriever failing at query time propagates as an internal error rather than a downgrade signal. There is no client-visible recovery action; the remedy is operator intervention. |
| `LlmCredentialUnavailable` (0x0095) | The per-namespace credential could not be resolved right now — the credential store could not answer, or the key that sealed the row is no longer loaded. Retryable, unlike `LlmCredentialMissing`. |

##### 3.9a The two LLM-credential codes

Brain resolves the serving LLM credential **per namespace**, from its own credential store, at the moment a request names its namespace (see [`../11_extractors/01_extractor_tiers.md`](../11_extractors/01_extractor_tiers.md)). Two different things can go wrong, and they are coded apart because the caller's recovery differs:

- `LlmCredentialMissing` (`0x0066`, **Conflict**, terminal) — the store answered definitively that this namespace has **no** registered key. The tenant fixes this by registering one; retrying changes nothing. On the write path a definitive miss **rejects the write** rather than acking it: extraction needs the key, so an admitted write would land as text with no entities or statements, and recall would quietly degrade with nothing telling the caller why.
- `LlmCredentialUnavailable` (`0x0095`, **Unavailable**, retryable) — the credential could not be resolved *right now*. A storage fault, or a sealing key that is no longer loaded, is not evidence of a missing key, so an unresolved credential **admits** the write and lets the derivation stages resolve and retry.

The write-path gate that returns `LlmCredentialMissing` reads the credential store directly. The store is local, so a definitive answer costs one point read and the synchronous write path never blocks on a network round trip — which is what lets the gate refuse a keyless namespace at the door with a reason, instead of admitting the write and degrading several stages later. For a stage that cannot run, the encode trace reports
`EncodeTraceStageStatus::Failed` with its reason in `detail`. The lifecycle
journal records `Failed{stage, cause}` and ends the failed attempt with
`Halted` after outstanding work drains. See
[write progress](05_frame_layouts.md#432-write-progress).

#### 3.10 Typed-graph errors

Typed-graph opcodes (the `0x01xx` namespace) surface their own error codes. Codes share the same namespace discipline as opcodes — substrate codes occupy `0x00xx`, typed-graph codes occupy `0x01xx`, with the low-byte family mirroring the typed-graph opcode ranges (schema at `0x012x`, entity at `0x013x`, statement at `0x014x`, query at `0x016x`, extractor at `0x017x`). All codes ride the same ERROR frame and are mapped into substrate categories for retry behavior.

| Code | Name | Family | Category |
|---|---|---|---|
| `0x0130` | `EntityNotFound` | Entity | NotFound |
| `0x0131` | `EntityTypeMismatch` | Entity | Validation |
| `0x0132` | `EntityAmbiguous` | Entity | Conflict |
| `0x0133` | `EntityMergeConflict` | Entity | Conflict |
| `0x0140` | `StatementNotFound` | Statement | NotFound |
| `0x0141` | `StatementObjectTypeMismatch` | Statement | Validation |
| `0x0142` | `StatementContradictsExisting` | Statement | Conflict |
| `0x0160` | `QueryTimeout` | Query | Unavailable |
| `0x0161` | `QueryOverBudget` | Query | ResourceExhausted |
| `0x0170` | `ExtractorDisabled` | Extractor | Conflict |
| `0x0171` | `ExtractorBudgetExceeded` | Extractor | ResourceExhausted |
| `0x0172` | `ExtractionFailed` | Extractor | Internal |

The namespace byte (`0x01`) tells operators reading a code at a glance that the failure originated in a typed-graph operation; the low-byte family (`0x4x`, `0x6x`, etc.) identifies which record family raised it. `ErrorCodeWire` is a `u16` enum carrying both substrate (`0x00xx`) and typed-graph (`0x01xx`) variants under one type.

Cardinality violations on RELATION_CREATE surface as the substrate-wide `CardinalityViolation` (0x0065, §3.6) — there is no typed-graph–local code for it. Open-vocabulary qname rejections in strict mode surface as `PredicateNotInSchema` (0x004B) / `RelationTypeNotInSchema` (0x004C) under §3.4. Retriever degradation surfaces as `RetrieverDegraded` (0x0094) under §3.9.

Schema validation has no error code either. SCHEMA_UPLOAD and SCHEMA_VALIDATE answer a rejected document with a structured per-error list in the response body — a code, a message and a source span for each problem found — because a schema is rejected for several reasons at once and an author needs all of them with their positions. A single opaque code in an error frame could carry none of that.

##### 3.10.1 Retry consequences for typed-graph codes

- `QueryTimeout` (Unavailable) and `ExtractorBudgetExceeded` (ResourceExhausted) are retryable — clients should back off and retry, possibly with reduced top_k / depth.
- `EntityAmbiguous` and `EntityMergeConflict` (Conflict) are **not** retryable on their own. Resolution is an out-of-band action: an operator re-points the mention with `ENTITY_MERGE` / `ENTITY_UNMERGE`, or the ambiguity-resolver sweeper re-checks the banded resolution as the entity index grows.
- `ExtractionFailed` (Internal) is retryable; the extractor cache (§22) keeps the same body / model fingerprint so a retry usually hits cached results.

##### 3.10.2 Schema-not-declared mode

When no schema has been declared for a namespace, typed-graph writes (`STATEMENT_CREATE`, `RELATION_CREATE`) and reads (`RECALL`, `STATEMENT_LIST`, the `QUERY_TRACE` introspection op, etc.) accept any predicate / relation-type qname — the registry interns it on first use with `SchemaOrigin::ImplicitFromWrite` / `RelationTypeOrigin::ImplicitFromWrite`.

There is **no `SchemaNotDeclared` code.** The gate is per-type, not per-namespace: a request naming an undeclared predicate gets `PredicateNotInSchema` in strict mode and an interned qname otherwise, and `SCHEMA_GET` against a namespace that has never had a schema is a plain not-found, carried by the generic `MemoryNotFound` (0x0050) that every untagged not-found maps to. Every shard also ships with the seeded `brain:` system namespace, so "no schema at all" is not a state the server can be in.

The cognitive primitives (the `0x00xx` namespace) are unaffected and work the same regardless of which user namespaces are declared.

#### 3.11 Operator intervention (Category: `OperatorIntervention`)

| Code | Meaning |
|---|---|
| `ShardStorageFaulted` (0x00A0) | This shard's write-ahead log has entered its terminal broken state after a durability failure. The state is held for the life of the process and nothing clears it, so every subsequent write on this shard fails identically until an operator restarts it. **Not retryable:** an identical retry cannot succeed before that restart. |
| `UnrecoverableInternal` (0x00A1) | The engine's invariant or stored state is broken in a way an identical retry cannot clear: a non-terminating supersession chain, a row that will not decode, stored text that is not UTF-8, or a writer phase the handler could not have asked for. **Not retryable:** the same request produces the same failure, and no restart clears it; stop and investigate the fault. Unlike `ShardStorageFaulted`, which names a shard whose write-ahead log an operator restart recovers, this names a fault a restart does not touch. |
| `VectorSpaceMismatch` (0x00A2) | The background probe measured a vector space different from the one recorded for the data directory. Operations requiring an embedding from that endpoint are refused and the error names both spaces. Writes are still acknowledged and their embedding stays queued. The state is held for the life of the process. **Not retryable:** an operator restores an endpoint serving the recorded space and restarts Brain, or starts from a fresh data directory. |

RECALL reads locally and uses an eligible cached query vector when one is
available. A cue without an eligible cached vector uses term, entity and
structured retrieval and reports `degraded: SemanticUnavailable`.

`OperatorIntervention` is the one server-side category that is never retryable. `ShardStorageFaulted` covers a write-ahead log an operator restart recovers; `UnrecoverableInternal` covers an engine invariant or stored-state fault that a restart does not touch. `Internal` covers a bug that may not recur and `Unavailable` covers a condition expected to pass on its own; both are retryable, and a client that treats a permanent fault as either retries forever. A fault no amount of waiting clears is coded here so the client stops.

`0x00A0`–`0x00A2` opens the block this category owns. The substrate tables above assign one `0x00N0` block per category, running `0x0001`–`0x000B`, `0x0020`–`0x0025`, `0x0030`–`0x0033`, `0x0040`–`0x004E`, `0x0050`–`0x0054`, `0x0060`–`0x0068`, `0x0070`–`0x0077`, `0x0080`–`0x0085` and `0x0090`–`0x0095` before the typed-graph namespace begins at `0x0120`.

### 4. ErrorDetails

The optional `ErrorDetails` carries per-error detail:

```rust
struct ErrorDetails {
    field: Option<String>,                   // which field was invalid
    expected: Option<String>,                // what was expected
    actual: Option<String>,                  // what was received
    lifecycle_reason: Option<MemoryLifecycleReason>,
}
```

Used primarily for `Validation` category errors to indicate exactly which field of the request was the problem.

For `IdempotencyConflict`, `field` may be the parameter that differs; `expected` is the original value, `actual` is the new (conflicting) value.

For `Conflict` errors, `details` may indicate which entity caused the conflict.

`lifecycle_reason` is set only on a memory lifecycle conflict. See
[§3.6 Named memory lifecycle conflicts](#named-memory-lifecycle-conflicts).

#### 4.1 Conventions for typed-graph errors

Typed-graph handlers populate `ErrorDetails` per the following conventions:

| Code | `field` | `expected` | `actual` |
|---|---|---|---|
| `EntityTypeMismatch` | `"entity_type_id"` | list of valid ids | the supplied id |
| `EntityAmbiguous` | `"canonical_name"` | (empty) | newline-joined existing EntityIds |
| `EntityMergeConflict` | `"merge"` | reason (e.g. "grace period expired", "already merged") | (empty) |
| `StatementObjectTypeMismatch` | predicate name | expected object type | actual encountered |
| `CardinalityViolation` | `"cardinality"` | declared rule (e.g. "one_to_many") | (empty) |
| `QueryTimeout` | `"timeout_ms"` | wall budget | elapsed |
| `ExtractorBudgetExceeded` | extractor name | tier budget | usage |

Free-form `message` accompanies every error and is intended for log lines, not programmatic dispatch.

#### 4.2 Audit trail for typed-graph errors

Errors that originate from state-mutating typed-graph opcodes (CREATE / UPDATE / RENAME / MERGE / TOMBSTONE / SCHEMA_UPLOAD / extractor governance ops) are written to the `entity_resolution_audit` / `schema_audit` tables (see [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §"Audit") regardless of whether the operation succeeded. The audit row's outcome is the relevant error code.

Read-only errors (`ENTITY_GET` returning `EntityNotFound`, etc.) are not audited.

### 5. retry_after_ms

For retryable errors (`ResourceExhausted`, `Internal`, `Unavailable`), the server may include `retry_after_ms` — a suggested delay before the client retries. The field is optional on every code: a retryable error with no hint means "back off on your own schedule", not "retry now".

The client SHOULD honor the hint when it is present. Ignoring it (retrying immediately) likely produces another retry response, congesting the server.

Subscription load shedding can return `Overloaded` with a 1000 ms hint. An exact-space client write whose space stays above its processing-lag budget until the write's deadline returns `Overloaded` with cause `processing_lag` and a `retry_after_ms` estimated from the space's drain rate; below the budget lag is never an error ([flow control](../05_operations/02_write_pipeline.md#3b-flow-control-by-processing-lag)). An exact-space write whose bytes do not fit the shard's write budget by its deadline returns cause `QueueFull`, and derived work still waiting in the write lane at the service deadline (`[server] request_deadline_ms` from when it started waiting) before it starts returns cause `QueueDeadline`, each with a positive `retry_after_ms`. Once the write starts, the server awaits its outcome. Every other `Overloaded` answer also carries a positive hint, and every code other than `Overloaded` leaves `retry_after_ms` unset and leaves the schedule to the client's own backoff. See [Space write-lane deadlines](../14_concurrency/02_writer_model.md#41-space-write-lane-deadlines).

### 6. Client retry guidance

The recommended client retry policy:

| Error category | Action |
|---|---|
| `Protocol` | Don't retry; report as a bug |
| `Authentication` | Refresh credentials; retry once |
| `Authorization` | Don't retry |
| `Validation` | Don't retry; fix the request |
| `NotFound` | Don't retry |
| `Conflict` | Don't retry (semantic) |
| `ResourceExhausted` | Retry after `retry_after_ms` (or default backoff) |
| `Internal` | Retry once with exponential backoff; report if persistent |
| `Unavailable` | Retry after `retry_after_ms` with backoff |
| `OperatorIntervention` | Don't retry; the shard or stored engine state needs investigation before any request on it can succeed |

Retry a keyed write with the same envelope `idempotency_key`. For
operations with a cached answer, a replay returns that answer and the
original receipt with `replayed=true`. Other completed mutations return
`IdempotencyConflict` with the original receipt marked replayed. An in-flight
conflict also returns a response envelope, with its own refusal receipt and
no work facts. A repeated read may run again and produce a new result.

### 7. Error propagation

#### 7.1 Per-stream

Most errors are per-stream: the error frame goes on the stream that errored. Other streams on the same connection continue normally.

#### 7.2 Connection-level

Some errors are connection-level: wire-version mismatch, AUTH failure, malformed frames at any time. These come on `stream_id = 0` and are followed by connection close.

#### 7.3 During streaming responses

If an error occurs mid-stream (e.g., a `RECALL` partially completes, then hits a storage error):

- The server sends an `ERROR` frame on the stream.
- The error frame implicitly carries EOS.
- The client treats prior frames as valid; the error indicates incomplete completion.

### 8. Wire format example: validation error

A client sends `ENCODE_REQ` with empty text. The server responds:

```
S → C: ERROR(stream_id=<encode's stream>, EOS)
       payload:
         code: InvalidArgument
         category: Validation
         message: "Text field cannot be empty"
         details:
           field: Some("text")
           expected: Some("non-empty UTF-8 string")
           actual: Some("")
         retry_after_ms: None
```

A client maps this to a typed error (`InvalidArgumentError`) and surfaces it.

### 9. Wire format example: stream cancellation acknowledged

Strictly, this isn't an error — `CANCEL_STREAM_ACK` is a normal response. But the cancelled stream's terminal frame may carry an explicit cancellation indication:

```
S → C: ERROR(stream_id=<cancelled stream>, EOS)
       payload:
         code: Cancelled (0x0085)
         category: Internal
         message: "Stream cancelled by client"
```

`Cancelled` is the assigned `Internal`-category code (§3.8). It is reused for client `CANCEL_STREAM`, server shutdown mid-stream, and parent-stream aborts. The category is `Internal` rather than a new `Cancelled` category because the retry policy is identical to other `Internal` codes (clients MAY retry; no specific `retry_after_ms` is meaningful).

### 10. Limits on error verbosity

Error messages SHOULD be human-readable but limited:

- `message` field: max 1024 bytes.
- `ErrorDetails.field/expected/actual`: max 512 bytes each.

Error messages do not include sensitive information (e.g., token contents, raw query data). Operators may further configure the verbosity (production servers may emit shorter messages than dev servers).

### 11. Localization

Error messages are in English. The protocol does not currently support localization.

If a future major version adds localization, the message would carry a structured key (`ErrorCode` already provides this) and the human-readable string would be language-dependent. Currently Brain uses English only.

### 12. Error logging

The server logs errors at appropriate levels:

- `Validation`, `NotFound`, `Conflict` — INFO (these are normal client-side issues, not server problems).
- `Authentication`, `Authorization` — WARN (security-relevant).
- `Protocol` — WARN (likely client bug).
- `ResourceExhausted` — WARN.
- `Internal`, `Unavailable` — ERROR (server-side problem).
- `OperatorIntervention` — ERROR (server-side problem that will not clear on its own).

Each log entry includes the connection's session_id and the stream_id of the affected stream, for correlation.

## Validation

What the server validates when it receives a frame, and what it rejects. The protocol assumes adversarial input and validates aggressively.

The validation rules MUST be implemented by every conforming server. Clients SHOULD perform the same validation locally to fail fast on bugs without round-tripping to the server.

### 13. Layered validation

Validation happens in three layers, in order:

1. **Frame-level** — the 31-byte header is parsed and structurally validated. Bad framing closes the connection.
2. **Payload-level** — the payload is decoded (CBOR for structured fields, little-endian f32 for vectors) and structurally validated. Bad payloads return an error frame.
3. **Operation-level** — the parameters of a specific opcode are validated against the data model. Bad parameters return an opcode-specific error frame.

Earlier failures take precedence over later ones. If the frame's header is malformed, the payload is never decoded.

### 14. Frame-level validation

For every incoming frame, the server checks:

#### 14.1 Magic bytes

The first four bytes MUST be `BRNF` (0x42, 0x52, 0x4E, 0x46). Any deviation closes the connection, after one `BadFrame` error frame on `stream_id = 0` naming the mismatch, and the close is recorded as `brain_connections_closed_total{reason="protocol_error"}`.

**What a client sees.** A magic-byte mismatch usually means the connection got garbled — TLS misconfiguration, or a port serving something else. The one frame the server emits is what tells an operator which it was; a silent close would leave a misconfigured client with nothing but a reset.

#### 14.3 Header CRC32C

The header CRC32C covers bytes 0–6 followed by bytes 11–30. A mismatch produces `BadFrame` and closes the connection.

#### 14.4 Payload length bounds

The 24-bit `payload_len` MUST be ≤ 16 MiB − 1 (2^24 − 1), which is also the whole range the field can express.

The server's effective limit is that same hard cap and is **not** operator-configurable. `payload_len` is read before the payload is, so an over-cap claim never drives an allocation; the frame is refused with `BadFrame` and the **connection** closes. Closing the stream alone is not an option here: the declared length is how the reader finds the next frame boundary, so a reader that distrusts it has lost framing for the rest of the connection.

#### 14.5 Stream ID rules

Stream IDs MUST follow the parity convention from [`06_streaming.md`](06_streaming.md):

- Client-initiated op streams: odd, non-zero values.
- Reserved for server-initiated streams: even values. There are none.
- Stream ID 0: reserved for connection-level frames (HELLO, WELCOME, AUTH, AUTH_OK, PING, PONG, SERVER_PING, CLIENT_PONG, BYE).

Violations return `BadFrame` on the offending `stream_id` and the connection stays open. Both directions are checked: an op frame on `0` or an even id, and a connection-level opcode on a non-zero id. The `ERROR` opcode is exempt, since the server may emit it on stream 0 or on the stream that failed.

#### 14.6 Opcode validity

The opcode MUST be a known value. Unknown opcodes return `BadOpcode`, carrying the offending wire value in the message. The connection stays open; the client can send other valid opcodes.

The set of valid opcodes is defined in [`03_opcodes.md`](03_opcodes.md). Adding a new opcode is a wire-version bump.

### 15. Payload-level validation

After the frame header is accepted, the payload is decoded.

#### 15.1 Payload CRC32C

The payload's CRC32C in the header is recomputed against the actual payload bytes. A mismatch is reported as `BadFrame` with the reason in the message, and the connection closes (§14); `BadPayloadCrc` is the codec's internal name for the condition, not the code on the wire.

For zero-length payloads the payload CRC field is 0, which is also CRC32C of the empty input, so the check holds without a special case.

#### 15.2 CBOR structural validation

For structured payloads encoded with CBOR:

- The payload MUST decode without error using a standards-conformant CBOR decoder. This catches:
  - Truncated payloads.
  - Out-of-bounds offsets within the payload.
  - Type tag mismatches.
- Decoded values MUST satisfy any per-field constraints documented in the opcode's request shape (see [`05_frame_layouts.md`](05_frame_layouts.md)).

Failure returns `MalformedPayload`.

#### 15.3 The raw vector section

`ENCODE_VECTOR_DIRECT` is the one opcode whose payload has a raw section, and it sits after the CBOR item with no padding and no offset field (see [`02_wire_format.md`](02_wire_format.md) §12):

- The trailing length MUST be a whole number of 4-byte floats. A length that is not a multiple of 4 returns `MalformedPayload`.
- The resulting **dimension** is `trailing_len / 4`, and a dimension other than 384 decodes cleanly and is refused one layer up as `InvalidArgument` naming the `vector` field — the same code and shape of answer as any other bad field value.

The bytes are assembled into `f32`s 4 bytes at a time rather than cast in place: the section is not guaranteed to be 4-byte aligned within the payload buffer, so a cast would be unsound. Element-level validation (NaN, Inf, L2 norm) is a separate operation-level check (§16.2).

### 16. Operation-level validation

Per-opcode validation, after the payload has decoded successfully.

#### 16.1 ENCODE

- `text` MUST be valid UTF-8.
- `text` MUST NOT be empty after Unicode whitespace trim.
- `text.len()` MUST be ≤ `MAX_TEXT_BYTES` (1 MiB).
- `session_id` is the client's own opaque `u64`; `0` is the default session and any value is acceptable.

`ENCODE` carries no `kind`, no `salience_hint` and no edge list — the client contract is text plus provenance, and kind, salience and edges are the write pipeline's business. The rules for those three fields belong to `ENCODE_VECTOR_DIRECT` below, which is the admin / bulk-import path that still carries them.

Every violation above returns `InvalidArgument` with `ErrorDetails.field` naming the offender.

#### 16.2 ENCODE_VECTOR_DIRECT

All ENCODE rules plus:

- `vector.len()` MUST equal the shard's `VECTOR_DIM` (384).
- The vector MUST contain no NaN or Inf elements.
- The vector's L2 norm MUST be in `[1.0 - 1e-3, 1.0 + 1e-3]`.
- `model_fingerprint` MUST equal the fingerprint of the model the shard has loaded. A vector produced by any other model lands in an index keyed to a different fingerprint and could never be reached by a text-cued recall, so it is refused rather than stored.
- `kind`, if explicitly set, MUST be a valid `MemoryKind`. `Consolidated` is rejected — only the consolidation worker creates consolidated memories.
- `salience_hint` MUST be in `[0.0, 1.0]`. NaN/Inf rejected.
- Outgoing edges in the payload MUST reference existing memories in the caller's own `(namespace, space)`, there MUST be at most `max_edges_per_encode` (64) of them, and every edge weight MUST be finite.
- `txn_id` MUST be absent. This opcode does not participate in transactions; submit the encode outside the transaction.

These are checked in order — dimension first (cheapest), then finiteness, then norm — and each returns `InvalidArgument`.

#### 16.3 RECALL

- `cue_text` is UTF-8 and is validated like `ENCODE`'s `text`: non-empty after a Unicode-whitespace trim, at most 1 MiB.
- `max_results` is **clamped, not refused** (as §3.4 states): `0` means "use the server default" and resolves to 50, and anything above the ceiling of 1000 resolves to 1000. It is a safety bound on the answer buffer, not a ranking knob — the answer's shape comes from the data and the membership band, so there is no value of it a caller can get wrong.
- `confidence_threshold` MUST be in [0.0, 1.0]. NaN/Inf rejected.
- `salience_floor` MUST be in [0.0, 1.0]. NaN/Inf rejected.
- `age_bound_unix_nanos`, if present, is a floor on record time; any value decodes.
- `kinds` MUST contain only valid `MemoryKind` values. `state: forgotten` returns `InvalidField(state)`. A zero `entity` ID returns `InvalidField(entity)`.

`session_filter` is not checked against the session registry. A session id is a client-chosen opaque `u64` out of no bounded table, so "unknown" is not a state the server can distinguish from "no memories written under it yet"; an id matching nothing simply filters everything out.

#### 16.4 PLAN, REASON

- `start_state` and `goal_state` (for PLAN) MUST be either valid `MemoryId`s or non-empty text.
- `MemoryId` references MUST belong to the agent.
- `budget` MUST have at least one dimension specified (max steps, max wall time, or max branches). At least one bound is required to prevent unbounded search.

#### 16.5 FORGET

- `memory_id` MUST be a valid `MemoryId` belonging to the agent.
- `mode` MUST be either `Soft` or `Hard`.

#### 16.6 SUBSCRIBE

- `filter` parameters validated per their types.
- A `from_cursor` with another generation or a position ahead of the journal
  tail returns `InvalidArgument`.
- If the cursor's next position is older than retained history, the stream
  reports the missed positions with a `lagged` event and resumes delivery.

#### 16.7 TXN_*

- `timeout_seconds` is clamped into `[1, 300]`; `0` means the 30 s default.
- `TXN_BEGIN` for an already-active `txn_id` is a **replay**, not an error: the cached begin response is returned, so a client that retries a lost begin gets the original transaction rather than a second one.
- `TXN_BEGIN` on an id its space holds a durable commit receipt for returns `InvalidArgument` ("transaction ID has already committed in this space"); on the id of any other finished transaction still retained, `InvalidArgument` ("transaction already finished").
- A finished transaction keeps its final state for 30 s (or until evicted to admit a new one at capacity). In that window a retried `TXN_COMMIT` of a committed transaction replays its receipt, a repeated `TXN_ABORT` of an aborted or size-refused one replays its `operations_discarded`, and a read, write or `TXN_COMMIT` into an aborted or expired one returns `TransactionTimeout`, as does `TXN_ABORT` of a committed or expired one.
- `TXN_COMMIT` and `TXN_ABORT` for an unknown `txn_id`, or one whose retention has ended, return `TxnNotFound`; a `TXN_COMMIT` that resolves the space still answers the durable receipt of a committed transaction.
- A `txn_id` that exists but was begun on another connection also returns `TxnNotFound` — the same answer as a never-created id, so a connection that guesses another's `txn_id` learns nothing about whether it exists.
- A buffer that reaches `MAX_TXN_OPS` (1000) rejects the next append with `TransactionTooLarge` and stays active; the commit re-checks the same bound before touching the writer.
- A commit whose transaction WAL record would exceed the 16 MiB WAL payload limit is refused with `TransactionTooLarge` (`TransactionWalPayloadTooLarge`, message carrying `bytes` and `limit`) before anything is appended.
- A commit refused for size ends the transaction: its buffer is dropped, a retried `TXN_COMMIT` and any read or write into it return the same refusal (`TransactionTooLarge`, not `TransactionTimeout`), and `TXN_ABORT` returns its `operations_discarded`.

#### 16.8 ADMIN_*

- Live typed-graph admin operations require the `ADMIN` permission bit resolved during AUTH. Otherwise the operation returns `PermissionDenied`.
- Retired substrate admin opcodes return `BadOpcode` during frame decoding. The connection stays open.

#### 16.9 Typed-graph opcodes (`0x01xx`)

Typed-graph opcodes use the same two-layer discipline: CBOR structural validation at the wire layer, then handler-layer semantic validation. The rules below run before any storage call.

##### 16.9.1 Universal field caps

Three byte-length shapes cover the client-supplied strings and blobs of the `0x01xx` namespace. Each balances correctness (catch obvious bugs) against permissiveness (don't reject legitimate Unicode-heavy text). The caps are byte lengths, not character counts.

| Field shape | Max size | Applied to |
|---|---|---|
| Identifier-ish string — a name a caller types, looks up and indexes on | 256 bytes UTF-8 | `canonical_name`, `new_canonical_name`, each `alias`, `candidate_name`, a session `title` |
| Free-form text — prose a human writes for another human to read back | 4096 bytes UTF-8 | `reason_message` |
| Opaque blob — bytes the server stores and returns without interpreting | 64 KiB | `attributes_blob`, a statement's text or blob value |

These three are the shapes, not a cap on every field. A field whose own constraint binds tighter or looser than its shape carries its own cap, and each one is named with the constraint that sets it in §16.9.8: a relation's `properties_blob` is an opaque blob but is bounded by the WAL reader at 1 MiB, an uploaded `schema_document` by parse cost at 1 MiB, and the merged schema source by what one response frame can carry.

A qualified name (`predicate`, `relation_type`) is **not** an identifier-ish string: it is two interned halves, and its own cap is 96 bytes (§16.9.8). Applying the identifier-ish cap to a `namespace:name` pair would give 513.

Two things this table deliberately does not govern:

- **How many**, as opposed to how long. There is no universal collection cap; element counts are per-op policy, they are not uniform (`session_filter` admits 1024 where `predicate_filter` admits 256), and they live with the handler that applies them. §16.9.8 lists them.
- **Cursors.** The opaque entity continuation token is exactly 36 bytes and binds the minting tenant and space. An incorrect width or foreign scope is refused as a malformed cursor (`crates/brain-ops/src/handlers/cursor.rs`).

`name_prefix` (`ENTITY_LIST`) is the one identifier-ish field with no cap enforced on it today. It is normalized and used as a prefix bound on an index walk, never stored, so an over-long prefix costs one normalization and then matches nothing.

Violations return `InvalidArgument` (category `Validation`) with `details.field` naming the offender and `details.expected` carrying the limit.

##### 16.9.2 Entity opcodes (`0x0130–0x0138`)

**`ENTITY_CREATE` (0x0130).**

| Field | Rule | Error code |
|---|---|---|
| `entity_type_id` | must be > 0 and registered in `entity_types` table | `EntityTypeMismatch` |
| `canonical_name` | non-empty after `.trim()`; ≤ 256 bytes; valid UTF-8 (validated on decode) | `InvalidArgument` |
| `canonical_name` (after server-side `normalize_name`) | must not collide with an existing entity of the same `entity_type_id` | `EntityAmbiguous` (duplicate) |
| `aliases.len()` | ≤ 256 | `InvalidArgument` |
| each `alias` | non-empty after `.trim()`; ≤ 256 bytes | `InvalidArgument` |
| `attributes_blob` | ≤ 64 KiB | `InvalidArgument` |

Aliases are deduplicated server-side on the normalized form before insertion. A request supplying duplicates is **not** rejected — duplicates are silently collapsed.

**`ENTITY_GET` (0x0131).** `entity_id` must be a non-zero UUIDv7 (else `InvalidArgument`). No further validation — missing rows return `EntityNotFound`.

**`ENTITY_UPDATE` (0x0132).** Same caps as `ENTITY_CREATE`, plus:

- `entity_id` must be non-zero and exist (else `EntityNotFound`).
- If `canonical_name` differs from the current row's normalized form, treat as an implicit rename and apply rename rules.
- `entity_type_id` is ignored (`ENTITY_UPDATE` cannot retype). A future opcode handles retypes; the wire field is reserved for that use.

**`ENTITY_RENAME` (0x0133).**

| Field | Rule | Error code |
|---|---|---|
| `entity_id` | non-zero; entity must exist; must not be tombstoned | `EntityNotFound` |
| `new_canonical_name` | non-empty; ≤ 256 bytes | `InvalidArgument` |
| `new_canonical_name` (normalized) | must not collide with an existing entity of the same `entity_type_id` | `EntityAmbiguous` |
| Unexpected request field | Refused by typed decoding | `InvalidArgument` |

**`ENTITY_MERGE` (0x0134).**

| Field | Rule | Error code |
|---|---|---|
| `survivor`, `merged` | both non-zero; both exist; both same `entity_type_id` unless `merged` is an open entity, which merges into a survivor of any type | `EntityNotFound` / `EntityTypeMismatch` |
| `survivor == merged` | rejected | `EntityMergeConflict` |
| `merged.merged_into` | must be `None` (no double-merge) | `EntityMergeConflict` |
| `survivor.merged_into` | must be `None` | `EntityMergeConflict` |
| `confidence` | in `[0.0, 1.0]`; finite | `InvalidArgument` |
| `confidence` ≥ 0.7 | otherwise rejected (merge candidates require ≥ 0.7) | `InvalidArgument` |
| `reason` | ≤ 4096 bytes | `InvalidArgument` |

**`ENTITY_UNMERGE` (0x0135).**

| Field | Rule | Error code |
|---|---|---|
| `merged_entity` | non-zero; must exist | `EntityNotFound` |
| `merged_entity.merged_into` | must be `Some(_)` | `EntityNotFound` |
| merge audit `created_at + grace_period` | must be > now | `EntityMergeConflict` |

**`ENTITY_RESOLVE` (0x0136).**

| Field | Rule | Error code |
|---|---|---|
| `candidate_name` | non-empty after `.trim()`; ≤ 256 bytes | `InvalidArgument` |
| `session` | ≤ 4096 bytes; handler truncates to first 100 chars before passing to resolver | `InvalidArgument` |
| `entity_type_hint` | `0` allowed (no hint); otherwise must be registered | `EntityTypeMismatch` |
| schema declared? | per-type gate | `PredicateNotInSchema` / `RelationTypeNotInSchema` |

**`ENTITY_LIST` (0x0137).**

| Field | Rule | Error code |
|---|---|---|
| `entity_type_id` | `0` (no filter) or registered | `EntityTypeMismatch` |
| `name_prefix` | ≤ 256 bytes; server normalizes before prefix-matching | `InvalidArgument` |
| `limit` | 1 ≤ limit ≤ 1000 | `InvalidArgument` |
| `cursor` | ≤ 1 KiB; server-defined opaque shape; malformed → reject | `InvalidArgument` |

**`ENTITY_TOMBSTONE` (0x0138).**

| Field | Rule | Error code |
|---|---|---|
| `entity_id` | non-zero; must exist; already-tombstoned returns success (idempotent) | `EntityNotFound` |
| `reason` | ≤ 4096 bytes | `InvalidArgument` |

##### 16.9.3 Schema opcodes (`0x0120–0x0126`)

- `schema_document` (`SCHEMA_UPLOAD` / `SCHEMA_VALIDATE`): ≤ 1 MiB (raised from the universal 64 KiB cap; schema documents are intentionally larger).
- `version_id` (`SCHEMA_GET`): `0` means "latest"; otherwise must exist — a version the scope never declared is a not-found, carried by the generic `MemoryNotFound` (0x0050), not a schema-specific code.
- `extractor_id`: must be in the active extractor registry → `InvalidArgument` otherwise.

##### 16.9.4 Statement opcodes (`0x0140–0x0146`)

- `subject`, `object` (when `EntityRef`): must resolve to existing entity → `EntityNotFound`.
- `predicate`: a `"namespace:name"` qname. Open-vocabulary in schemaless mode (interned on first use with `SchemaOrigin::ImplicitFromWrite`); strict mode rejects unknown qnames with `PredicateNotInSchema` (0x004B). Declared object-type constraints → `StatementObjectTypeMismatch`.
- `evidence_blob`: ≤ 64 KiB.
- `confidence`: in `[0.0, 1.0]`.

##### 16.9.5 Relation opcodes (`0x0150–0x0156`)

- `relation_type`: a `"namespace:name"` qname. Open-vocabulary in schemaless mode (interned on first use with `RelationTypeOrigin::ImplicitFromWrite`, default `cardinality: many_to_many`); strict mode rejects unknown qnames with `RelationTypeNotInSchema` (0x004C).
- `from`, `to`: must be existing entities; for schema-declared types, endpoint entity types must match the relation's declared signature → `EntityTypeMismatch`. Implicit types skip this check.
- cardinality (`one_to_one` / `one_to_many` / etc.): enforced server-side on schema-declared types only → `CardinalityViolation` (0x0065).

##### 16.9.6 Query introspection opcodes (`0x0161–0x0162`)

Validation of the `QueryRequest` accepted by `QUERY_EXPLAIN` / `QUERY_TRACE`:

- `top_k`: 1 ≤ top_k ≤ 1000 (the trace-output head size; ignored by EXPLAIN).
- `depth` (for `RELATION_TRAVERSE`-shaped queries): 1 ≤ depth ≤ 8.
- `budget_wall_time_ms`: 1 ≤ budget ≤ 60000 (60 s ceiling).
- empty filter clauses are allowed (no-op).

##### 16.9.7 Admin opcodes (`0x0178`)

- `audit_id`, `job_id`: non-zero UUIDv7; existence checked at handler.
- `extractor_ids` (for `POST /v1/backfill`): non-empty; all must be registered.
- `memory_range`: `start ≤ end` (unix nanos) → `InvalidArgument`.

##### 16.9.8 Constants

Byte-length caps on client-supplied text and blob input are centralized so clients and the server agree on the same numbers. Defined at `brain-ops::handlers::limits`:

```rust
pub const ENTITY_NAME_MAX_BYTES: usize          = 256;         // identifier-ish (§16.9.1)
pub const SESSION_TITLE_MAX_BYTES: usize        = 256;         // identifier-ish (§16.9.1)
pub const REASON_MESSAGE_MAX_BYTES: usize       = 4096;        // free-form text (§16.9.1)
pub const STATEMENT_VALUE_MAX_BYTES: usize      = 64 * 1024;   // opaque blob (§16.9.1)
pub const RELATION_PROPERTIES_MAX_BYTES: usize  = 1024 * 1024; // = WAL RESPONSE_BLOB_MAX
pub const MERGED_SCHEMA_SOURCE_MAX_BYTES: usize = 16_776_191;  // = MAX_PAYLOAD_BYTES - 1 KiB
pub const QNAME_MAX_BYTES: usize                = 96;          // policy
pub const CATEGORY_MAX_BYTES: usize             = 64;          // policy
pub const QUERY_TEXT_MAX_BYTES: usize           = 16 * 1024;   // policy
pub const SCHEMA_DOCUMENT_MAX_BYTES: usize      = 1024 * 1024; // policy
```

Each cap is either derived from a constraint or labelled policy; there is no third kind.

The derived ones name the constraint they come from. `RELATION_PROPERTIES_MAX_BYTES` is the WAL `RelationLink` payload's blob cap: its replay reader refuses a longer blob, so a larger stored value would make the record undecodable on replay. `MERGED_SCHEMA_SOURCE_MAX_BYTES` is the frame payload ceiling (`MAX_PAYLOAD_BYTES`, 16 MiB − 1) less a one-KiB budget for the `SchemaGetResponse` envelope around it — `SCHEMA_GET` returns the whole merged source in one body and takes no limit argument, so a source that cannot be framed is a schema that can never be read back. `SCHEMA_DOCUMENT_MAX_BYTES` stays below it for the same reason: a document larger than the merged source cap would be an upload nothing could read back.

The policy ones are chosen, and say so. A qname's two halves intern to integer ids before any key is built, so nothing binds it; 96 bounds the registry key while covering any namespace and identifier a caller declares. A category has no storage or wire constraint at all; 64 bounds registry and renderer work. Query text's only real bound is the request frame, a thousand times wider, and a cap that large would stop bounding parser and planner work — which is the whole reason it exists.

These write-time bounds keep whole-resource reads frameable. The `MEMORY_INSPECT`
limit applies to assertion and receipt collections. The base memory bundle,
`SCHEMA_GET`, `STATEMENT_GET` and `RELATION_GET` still require frameable stored
values.

Count caps and range checks are per-op policy and stay with their handler rather than in that module: `MAX_ENTITY_ALIASES` (256) in `brain-ops::handlers::entity`, `MAX_PREDICATE_FILTER` / `MAX_KIND_FILTER` (256 each), `MAX_SESSION_FILTER` (1024) and `MAX_EXPLICIT_RETRIEVERS` (3) in `brain-ops::handlers::query`, `MAX_TXN_OPS` (1000) in `brain-ops::handlers::txn`, and `MIN_MERGE_CONFIDENCE` (0.7) in `brain-metadata::entity::merge`.

##### 16.9.9 Validation order for typed-graph requests

Per typed-graph request, the server runs validations in this order. The first failure short-circuits with the corresponding error:

1. **CBOR structural check** (decode + schema). `MalformedPayload` → close frame, keep connection.
2. **Universal field caps** (§16.9.1). `InvalidArgument`.
3. **Op-specific field-level rules** (§16.9.2 – §16.9.7). Various codes per table.
4. **Cross-field rules** (e.g. `survivor != merged`). Op-specific codes.
5. **Existence / registry checks** (entity exists, type registered, schema declared). Op-specific codes.
6. **Idempotency replay check**. Cached response returned if the envelope idempotency key is a duplicate match; mismatch raises `IdempotencyConflict`.
7. **Handler proceeds.** Errors from this point are storage / commit failures (`Internal`).

### 17. Cross-frame validation

Some validations span multiple frames.

#### 17.1 Stream lifecycle

Frames within a stream MUST follow the lifecycle rules from [`06_streaming.md`](06_streaming.md):

- A stream is opened by the first request frame.
- Subsequent frames on the stream MUST be either continuation or response frames belonging to that opcode's pattern.
- A stream is closed by the end-of-stream frame.
- A `SUBSCRIBE_REQ` reusing the `stream_id` of a still-active subscription returns `StreamIdInUse`, and the new frame is ignored. A subscription is the only thing that holds a `stream_id` across frames; a request/response op holds none, so a repeated id there is simply the next operation (see [`06_streaming.md`](06_streaming.md) §12.3).
- A `CANCEL_STREAM` naming a stream that is not active is **not** an error: cancel is best-effort and idempotent, and the server answers `CANCEL_STREAM_ACK` (see [`06_streaming.md`](06_streaming.md) §12.1).

There is no `BadStream` code. A stream id is either in use or it is not, and both of those states already have an answer.

#### 17.2 Handshake order

Every opcode other than the connection-management set (`HELLO`, `AUTH`, `PING`, `BYE`, `CLIENT_PONG`) requires an established connection — one that has completed both WELCOME and AUTH_OK. Until then it is rejected with `NotAuthenticated`.

There is one code, not two. "Before WELCOME" and "after WELCOME but before AUTH_OK" are the same state to a caller — the connection is not yet usable for operations — and splitting them would tell an unauthenticated prober how far it got.

#### 17.3 Idempotency consistency

If the same `RequestId` is reused with different parameters (different `text`, different `session_id`, etc.), the server returns `IdempotencyConflict`.

If the same `RequestId` is reused with identical parameters, the server replays the original response.

#### 17.4 Transactional ordering

Operations within a transaction are validated as if the transaction's prior operations have been applied. For example, an `ENCODE` followed by a `LINK` referencing the encoded memory's id is validated only at commit; until then, the link is buffered.

If the commit fails, the entire transaction is aborted — the buffered operations are discarded as a unit — and the failure surfaces under the code the underlying writer raised: `MemoryNotFound` / `EntityNotFound` / `StatementNotFound` for a referenced record that no longer exists, `IdempotencyConflict` for a conflicting write, `ShardStorageFaulted` for a durability failure, `Internal` otherwise. There is no dedicated commit-validation code; a client branches on the same taxonomy it already handles for a non-transactional write.

### 18. Rate and resource limits

Validation also enforces resource limits. Every number below is a **build constant**, not a config key — there is no `[limits]` section and no way for an operator to raise or lower one:

| Limit | Default | Error code |
|---|---|---|
| Max concurrent streams per connection | 1024 | `StreamLimitExceeded` (0x0074) |
| Max open transactions per connection | 1024 | `TransactionLimitExceeded` (0x0076) |
| Max operations per transaction | 1000 | `TransactionTooLarge` (0x0077) |
| Max WAL record bytes per transaction commit | 16 MiB | `TransactionTooLarge` (0x0077), `TransactionWalPayloadTooLarge` |
| Transaction timeout | 30 s, clamped into [1 s, 300 s] | `TransactionTimeout` (0x0062) |
| Max results per RECALL | 1000 (and 50 when the request says `0`) | none — clamped, not refused (§16.3) |
| Max predicate / kind filter entries per QUERY | 256 each | `InvalidArgument` (0x0040) |
| Max schema document size | 1 MiB | `InvalidArgument` (0x0040) |
| Max concurrent connections, process-wide / per peer IP | 4096 / 64 | connection dropped at accept |
| Max payload bytes per frame | 16 MiB − 1 | `BadFrame` (0x0006) inbound, and the connection closes; `OversizePayload` (0x0007) on a response body the server could not fit |

The stream budget is two independent counts against the same cap — in-flight op dispatches and active subscriptions — because each pins a request body up to `max_payload_bytes` in memory. The transaction budget is per **connection**, not per space: `TXN_BEGIN` releases its stream permit at ack while the transaction stays open, so a pooled connection can hold more open transactions than the stream cap. At the cap a fresh begin is rejected rather than evicting a live transaction's route, which would strand its later commit on the wrong shard.

Each limit that reports at all has exactly **one** code. There is no parallel `TooMany*` family: a stream-count overrun is `StreamLimitExceeded`, not `TooManyStreams`, and a transaction-count overrun is `TransactionLimitExceeded`. The two naming schemes described the same conditions, and a client that branched on the second one would never match a real error frame. Two limits report nothing at all, by design: the RECALL result cap clamps, and the connection caps shed at accept with no frame on the wire.

Limits a reader may expect are deliberately absent. There is no edge cap on `ENCODE`, because `ENCODE` does not carry edges — explicit edges are written one at a time with `LINK`, and derived edges are the write pipeline's business. There is no per-space session cap: `session_id` is an opaque client-chosen `u64`, not a server-allocated handle out of a bounded table. And there is no frames-per-second limit: what bounds a connection's load is the stream budget plus the accept-time connection caps above, both of which bound concurrent work rather than frame arrival rate.

These are not invariants of the protocol — a future build may change any of them, and a conforming server MAY choose different values — but **this** server exposes none of them as configuration, so a deployment cannot be tuned past them. The values a client can actually read at runtime are the three in `WELCOME.server_features`. Clients SHOULD treat the error codes as recoverable and back off.

### 19. Validation determinism

Validation MUST be deterministic for a given input. The same payload, against the same configuration, MUST always produce the same accept/reject decision.

This matters for testing and debugging: a frame that fails validation in production should fail validation in a developer's reproduction. Non-deterministic validation (e.g., based on memory pressure or time) is forbidden — resource-pressure responses are handled at a different layer.

### 20. The "fail closed" principle

When a validation rule is unclear or under-specified, the server MUST reject. New, unspecified fields, novel opcode parameters, ambiguous flag combinations: all reject by default.

This is the opposite of "best effort". The protocol's premise is that the client provides correct frames; anything unrecognized is treated as a bug or attack, not as a feature to be inferred.

### 21. Validation error reporting

Validation errors return error frames containing:

- The error code (one of the values in §3 above).
- A human-readable message describing what failed.
- The stream ID of the failing frame.
- For payload validation, the offset within the payload where validation failed (best-effort; not always available).

The server SHOULD include enough detail to diagnose the issue without leaking internal state. For example: "field `top_k` out of range; got 5000, max 1000" is fine; "validation failed at internal token 0xDEADBEEF" is not.

### 22. The validation budget

Validation is on the hot path. Each validation step adds latency. The figures below are **design targets, not measurements** — no validation percentile has been measured:

- Frame-level: < 100 ns per frame (CRC plus a few comparisons).
- Payload-level CBOR decode: single-digit µs typical, larger for bigger payloads.
- Raw-vector section: one pass over the trailing bytes, assembling an `f32` per 4 bytes. It is a copy, not a cast — the section has no alignment guarantee (§15.3) — so the cost is linear in the vector, not constant.
- Operation-level: < 5 µs typical.

Validators SHOULD stay within these budgets. Heavyweight checks (e.g., re-embedding to verify a vector) belong in operation handlers, not validation.

---

*Continue to [`08_typed_graph_frames.md`](08_typed_graph_frames.md) for typed-graph noun frames.*
