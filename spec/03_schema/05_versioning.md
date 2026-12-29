# 03.05 Schema Activation and Re-derivation

An exact space owns one user overlay. Its active vocabulary is the union of the
immutable system schema and the overlay by qualified declaration key
`(kind, namespace:name)`. A space with an empty overlay uses the system
vocabulary. Each space composes its own snapshot. Its sibling spaces, prior
namespace declarations and persistent registry rows supply no extraction
vocabulary.

## 1. Native operations and scope

The native opcode IDs and response envelopes are defined in
[typed graph administration](../04_wire_protocol/09_typed_graph_admin.md).
The following permissions apply after the existing effective-identity
resolution, including authorized `act_as`.

| Operation | Request / response opcode | Permission | Response fields |
|---|---|---|---|
| `SCHEMA_UPLOAD` | `0x0120` / `0x01A0` | `SCHEMA_UPLOAD` | `namespace`, `schema_version`, `validation_errors` |
| `SCHEMA_GET` | `0x0121` / `0x01A1` | `RECALL` | `namespace`, `schema_version`, `schema_document`, `uploaded_at_unix_nanos` |
| `SCHEMA_LIST` | `0x0122` / `0x01A2` | `RECALL` | `namespace`, `items`, `total`, `next_cursor`, `is_final` |
| `SCHEMA_VALIDATE` | `0x0123` / `0x01A3` | `RECALL` | `namespace`, `would_be_version`, `validation_errors` |
| `SCHEMA_DROP` | `0x0125` / `0x01A5` | `SCHEMA_ADMIN` | `namespace`, `schema_version`, `target_kind`, `target_name`, `dropped`, `live_rows`, `validation_errors` |
| `SCHEMA_REPLACE` | `0x0127` / `0x01A7` | `SCHEMA_ADMIN` | `namespace`, `schema_version`, `dropped_count`, `validation_errors` |

Exact-space mutations require `scope = space`. Omitted validation scope
resolves to the effective space on this route. A request from an exact-space
caller naming namespace scope is refused. The document namespace must match
the caller's effective namespace. `SCHEMA_GET` selects the active revision with
`version = 0` and renders the selected declarations as DSL. `SCHEMA_LIST` uses
the existing scoped pagination envelope. These administrative reads and the
`schema_version` and `would_be_version` fields describe administrative
revisions. Extraction uses the effective schema generation.

## 2. Proposals, refusals and receipts

- **Upload** adds declarations to the space's overlay. An equivalent
  declaration under the same key contributes no effective change. A
  conflicting declaration requires authorized replacement. A conflict refuses
  the whole proposal and follows the existing `SchemaConflict` operation error
  (`InvalidArgument`, `0x0040`). Collisions within a proposed effective schema,
  including reserved system names and ambiguous aliases, are validation issues
  with code `SchemaNameConflict`.
- **Validate and upload dry run** prepare the same additive proposal as upload,
  including merge conflicts, reference closure and composed resource checks.
  They report the administrative revision the upload would apply without
  writing a receipt, changing the active schema or scheduling a rebuild.
  Upload dry run uses `schema_version` and `SCHEMA_VALIDATE` uses
  `would_be_version`.
- **Replace** installs the supplied overlay in full and requires
  `force_drop_existing: true`. Omitted declarations leave the overlay.
  References must resolve with the replacement and system declarations.
  `dropped_count` reports removed declarations.
- **Drop** narrows the overlay by a predicate (`target_kind = 0`) or a relation
  type (`target_kind = 1`). A missing overlay target returns `dropped = false`
  and `schema_version = 0` without applying a change. Validate the narrowed
  overlay as a whole, so a drop that would leave a dangling declaration
  returns `dropped = false` and typed issues. Replace and drop protect explicit
  non-derived records that still reference the vocabulary being changed.
  Derived records retain their recorded IDs and generation until replacement.
  The drop request retains its `force` field, and its response retains
  `live_rows` and the target fields.

All document paths share the [parser](./01_grammar.md) and
[composed checks](./03_validator.md). An invalid proposal returns bounded
`validation_errors` and zero proposed or applied version. Scope and authorization
refusals, hard frame or input limits, conflicts on request identity and
retryable backpressure retain their operation error envelopes. The owner
rechecks exact-space identity and expected administrative revision in its
serialized lane before WAL append. A failed check leaves the schema and rebuild
target intact.

A committed mutation has a durable receipt scoped to the exact owner and
request ID, with the operation and request digest, administrative revision,
effective epoch and schema generation ID. An exact replay returns the
original response from the receipt even after a later activation. Reusing a
request ID with a different operation or digest produces an idempotency
conflict. An exact replay appends no duplicate activation and preserves any
newer rebuild target.

A fresh valid mutation follows the administrative revision and receipt rules,
including when its effective declaration set is already active. Equal
canonical snapshot bytes preserve the effective epoch, generation ID and
rebuild state. A semantic change advances the effective epoch once.

## 3. Effective schema identity

The embedded baseline is checked and shared immutably at boot. Canonical
effective schema rendering includes that baseline and the user overlay.
It sorts declarations by kind and qualified key and sorts unordered aliases,
value alternatives and applicable fact types. Rendering qualifies resolved
references and preserves role order, group label order, inverse mappings and
other ordinal-bearing sequences. Formatting, comments and diagnostic spans
are excluded. Upload and read documents use their own namespace with local
declaration names. The canonical effective snapshot uses the system
namespace header and qualified declaration keys throughout.

The checked `SchemaGenerationId` is the 32-byte BLAKE3 digest of the following
concatenated bytes in order.

1. ASCII domain tag `brain.active-schema.v1\0`, including the terminating NUL.
2. Namespace UUID bytes (16).
3. Space UUID bytes (16).
4. Placement generation UUID bytes (16).
5. Effective activation epoch as big-endian `u64` (8).
6. Canonical effective DSL length in UTF-8 bytes as big-endian `u32` (4).
7. The canonical effective DSL bytes.

The initial system-only snapshot has epoch zero. A later change back to the
system-only vocabulary takes the next epoch. Epoch or revision exhaustion
refuses the proposal before WAL append.

## 4. Durable activation and bounded replacement

A checked schema WAL action seals the exact owner, the typed overlay, target
generation and initial scan bounds. It is synced before the exact-space owner
makes the active snapshot, mutation receipt and durable rebuild target visible
in one transaction. The response acknowledges activation. A target with no
eligible earlier input is complete at activation. Other targets progress in
the background.

- **Scan.** Indexed reads capture the upper memory key and accepted write
  cutoff. One newest target is kept per exact space. A bounded keyset cursor
  visits eligible pre-cutoff memories and skips new, superseded, forgotten or
  already-current input. Page limits come from remaining background queue
  seats and bytes, worker admits and checked WAL bytes per page, with the
  existing foreground allowance reserved. Scheduling uses the existing work
  hint, single background lane seat, round-robin space scheduling and bounded
  worker queue. Clearing a hint requires a lane-serialized check for both
  fresh work and rebuild work.
- **Queue.** A typed schema-page WAL operation carries the selected memory IDs
  and cursor. Cursor advancement and ticket insertion commit together. Both
  pages and tickets are fenced by the target generation. A later activation
  replaces the scan target in constant work. Obsolete tickets drain in bounded
  batches. Replay restores the durable cursor and discovers cold work from
  the hint.
- **Publish.** Each attempt captures one immutable snapshot for detect and
  compose. Admission checks the exact owner, live source revision, derivation
  generation and active schema generation. A stale result is discarded and
  retried against the current schema if its source is still live. A successful
  replacement publishes the assertion set, stage receipts, statements,
  events, edges, postings, documents and ticket outcome in one owner
  transaction. A successful empty assertion set is a publication. Forget and
  supersession remove or skip the ticket in the same owner mutation. Terminal
  retry exhaustion records a failed ticket outcome.

Reads keep each memory's last complete assertion set during rebuild, so one
read snapshot can contain memories derived under different schema generations.
Every assertion row and its set header carry the generation used to derive it.
Traced inspection exposes that ID on the rows and the set or receipt header,
including a completed empty set. Stable registry IDs and the stored generation
preserve the meaning of settled rows during the transition. An absent derived
set remains distinguishable from a completed empty set. WAL and checkpoint
recovery retain the recorded ID and publish the stored rows atomically.

## 5. Progress

The existing authorized `SPACE_STATUS` read (`0x0060` / `0x00E0`) returns a
required `schema_rederivation` object for the current target in one snapshot.

| Field | Meaning |
|---|---|
| `schema_generation_id` | Current target, an exact 32-byte CBOR byte string |
| `state` | `idle` for the initial baseline, `running` while scanning or draining, `complete` after scan exhaustion and drainage with zero failures, or `failed` after exhaustion and drainage with one or more terminal failures |
| `scan_complete` | Whether the bounded scan is exhausted |
| `examined` | Pre-cutoff candidates visited |
| `replaced`, `skipped`, `failed` | Distinct outcomes for the current target |
| `pending` | Eligible queued or in-flight tickets |

Counters are checked `u64` values. Pending work counts tickets already queued;
unscanned input has yet to contribute. A target with failures stays
`running` while it is still scanning or has pending work. HTTP GET status maps
the ID to 64 lowercase hex characters and counters to decimal strings. HEAD
keeps its head-only behavior. Ordinary write settlement and `WAIT_SETTLED`
are independent of schema re-derivation progress.

The owner emits one structured activation summary and one terminal rebuild
summary per target. Per-page progress is logged at DEBUG with space and shard
context. The summaries and page events omit source and model text.

## 6. Contract coverage

The `schema_declarations` target covers DSL round-trips, reference closure and typed
diagnostics. The `schema_rederivation` target covers authorized exact-space
activation, dry run and replay, bounded progress, generation fencing and
crash-safe replacement.
