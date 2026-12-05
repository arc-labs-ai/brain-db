# 03.05 Schema Versioning and Merge Semantics

How `SCHEMA_UPLOAD` merges declarations into a namespace's active
state, increments the namespace's version when something changes,
persists the parsed document, and exposes the active version for
downstream validation. Also covers the destructive `SCHEMA_REPLACE`
opcode (§9 below). **Migration plan computation is explicitly out of
scope for v1.**

Cross-references:
- [`./04_namespaces.md`](./04_namespaces.md) §4 — per-namespace
  version counter storage.
- [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md)
  §2 — `SCHEMA_UPLOAD` wire shape.
- [`../02_data_model/00_purpose.md`](../02_data_model/00_purpose.md)
  — `schema_version: u32` on every write.

## 1. The lifecycle

```text
SCHEMA_UPLOAD(text or programmatic) →
    parse → AST
    validate → ValidatedSchema
    classify_schema_merge(rtxn, &validated):
        for each declared item:
            existing = lookup in current active namespace
            match (existing, declared) on byte-equal constraints:
                None             → Insert
                Some & match     → Idempotent
                Some & mismatch  → Conflict → abort upload
        if all Idempotent and a current version exists → return it
                                                          (no bump)
    schema_upload(wtxn, &validated_schema, now):
        lookup current active version for namespace
        new_version = current + 1
        write SCHEMA_VERSIONS_TABLE row (namespace, new_version)
        write SCHEMA_ACTIVE_VERSIONS_TABLE (namespace -> new_version)
        write / adopt entity_type / kind / predicate / relation_type /
          extractor rows for new definitions, through the same intern
          paths the system-schema seed uses
        commit
    emit SchemaUpdated event
    return new_version
```

`schema_upload` is the one transactional path. On failure (parser
error, validator error, storage error) **nothing changes**:

- Version counter doesn't bump.
- Definitions table doesn't gain a row.
- No event emitted.

This is the atomicity contract — partial state from a failed
upload is impossible.

## 1a. Merge semantics

`SCHEMA_UPLOAD` is **additive-merge**, not replace. Each upload
classifies its declarations against the current persisted state
for the same namespace and falls into one of three outcomes per
item:

| Outcome | Predicate | Effect |
|---|---|---|
| **Match** | byte-equal constraints with the active row | idempotent no-op; the row keeps its existing version stamp |
| **Insert** | no prior declaration in the namespace | adds the row at `new_version = current + 1` |
| **Conflict** | prior declaration exists with **incompatible constraints** | upload aborts with `SchemaConflict { kind, name, namespace, conflict }`; nothing commits |

The classification is **all-or-nothing per upload**. A single
conflict aborts the entire transaction — the prior active version
stays untouched and no items from the upload land. This keeps the
operator's view simple: an upload either fully applies or fully
rejects; never half-merges.

### What "byte-equal" means per declaration kind

| Kind | Compared fields |
|---|---|
| Predicate | `kind_constraint`, `object_type_constraint_byte`, `description`, `is_stateful` |
| Relation type | `cardinality`, `is_symmetric`, `description` (`from` / `to` entity-type ids re-resolve at apply time; divergent type names trip there) |
| Extractor | `kind` byte (pattern / classifier / llm); the encoded `ExtractorDef` blob is compared at apply time |
| Entity type | the stored `schema_blob` (empty in v1, so the check is "no prior non-empty blob"). Scoped like every other declaration — see §1c |

### Idempotent re-upload

An upload is a no-op only when **both** halves of the test pass: every item
classifies as **Match**, *and* the scope's stored source already carries the
document. Then `SCHEMA_UPLOAD` returns the current version without bumping, so
operators can safely re-apply the same DSL after a deployment without
producing a new version row.

The second half is load-bearing. `all_idempotent` is judged against the
interned definition rows alone, and `SCHEMA_DROP` (§9a) narrows the stored
source without touching every row the dropped item shared a registry with.
Without the source test, re-uploading the full schema over a narrowed source
classified as idempotent and was skipped, so the source stayed narrowed
forever.

### Adoption of implicit definitions

When an upload declares a predicate or relation_type qname that
already exists in the registry with `SchemaOrigin::ImplicitFromWrite`
(interned by a prior `STATEMENT_CREATE` / `RELATION_CREATE`), the
existing id is **preserved** and its origin flips to
`SchemaDeclared { version: new_version }`. This is the merge path
for the open-vocabulary writes that landed before the schema. See
§3.5 below for the post-commit flagging sweep that follows.

## 1b. `SchemaConflict` error shape

The conflict carries enough detail for an operator to fix the offending
declaration without inspecting storage. It is a server-side error variant, not
a wire code of its own: it reaches the client as `InvalidArgument` (0x0040)
with these parts in the message.

```rust
SchemaConflict {
    kind:       &'static str,   // "predicate" | "relation_type" |
                                // "extractor" | "entity_type"
    name:       String,         // local item name (unqualified)
    namespace:  String,         // namespace the upload targeted
    conflict:   String,         // comma-separated field diffs
                                // e.g. "kind: stored=Fact new=Event,
                                //       object_type: stored=1 new=2"
}
```

A conflict aborts the upload before any writer txn opens; nothing
commits. The first conflicting declaration wins — classification stops there
rather than accumulating every conflict in the document.

## 1c. Entity-type scope

Entity types are scoped exactly as every other declaration is: the
registry index `entity_types_by_scope` is keyed
`(namespace_id, space, name)`, and lookup walks
`(ns, space) → (ns, base) → (SYSTEM, base)`, narrowest first.

- A user upload to namespace `acme` declaring `Person` gets its own
  row, independent of a later `crm` upload declaring the same name.
  The merge predicate is "is there an existing row with this name
  **in this scope**?". The built-ins (`Person`, `Organization`, …)
  live under the system namespace at the base, so every scope still
  resolves them.
- `SCHEMA_REPLACE` (§9) and `SCHEMA_DROP` (§9a) do **not** remove
  entity types: entity types have no tombstone path, and their
  interned ids are referenced by live entity rows, so dropping one
  would orphan them.

## 2. The redb rows

### 2.1 `SCHEMA_VERSIONS_TABLE`

```rust
pub const SCHEMA_VERSIONS_TABLE:
    TableDefinition<'static, (&str, [u8; 16], u32), SchemaVersionRow>;

pub struct SchemaVersionRow {
    pub namespace: String,
    pub version: u32,
    pub uploaded_at_unix_nanos: u64,
    pub source: Vec<u8>,                  // serde_json::to_vec(&Schema)
    pub source_text: Option<String>,      // original DSL text if uploaded as such
    pub validator_version: u32,           // bump when validator changes shape
}
```

The `source` field carries the **parsed** AST as JSON
(`serde_json::to_vec(&Schema)`); only the row envelope is rkyv, and the field is
opaque bytes to redb. `source_text` is verbatim DSL source for round-trips back
through the validator (e.g., re-validate under a newer validator version).

The row carries no `space` field: the scope the document was uploaded at lives
in the key, which is what keeps two spaces from overwriting each other's
active pointer while their registries stay correctly separate.
`VALIDATOR_VERSION` is 1.

### 2.2 `SCHEMA_ACTIVE_VERSIONS_TABLE`

```rust
pub const SCHEMA_ACTIVE_VERSIONS_TABLE:
    TableDefinition<'static, (&str, [u8; 16]), u32>;
```

Single-row-per-scope lookup, keyed `(namespace, space_id)`. The all-zero
`space_id` is the namespace base; a non-zero space is an overlay with its own
version counter, so a space's first upload is version 1 even when the base is
at 7. `schema_active(rtxn, ns, space)` reads this directly; no scan.

### 2.3 Existing rows carry `schema_version`

`EntityMetadata`, `PredicateDefinition`, `RelationTypeDefinition`,
`StatementMetadata` and `RelationMetadata` each carry a
`schema_version: u32`. The
`schema_upload` path stamps newly-interned definitions with the
**new** version; pre-existing definitions retain their original
version (the field reflects "the version that first registered
this definition", not "the current namespace version").

## 3. Validator-level diff (no migration plan)

The v1 validator runs **structural checks only** — it doesn't
diff against the prior version of the same namespace.

Operations that would require migration semantics:

- Removing an entity type that has live entities.
- Changing an attribute's type.
- Removing or renaming a predicate.
- Tightening cardinality on an existing relation type.

These are all **silently allowed** (since Brain has no prior
deployments to break). Live rows pointing to removed types remain
queryable via their typed id; the type registry simply no longer
has an active definition row.

Diff-time enforcement is **explicitly deferred** under Brain's
no-migration directive, rather than partially implemented.

#### 3.0a Action vocabulary (deferred to v1.1+)

When migration-plan computation lands, each per-type difference between the old and new namespace versions is reconciled via one of three caller-selected actions:

| Action | Effect on existing rows |
|---|---|
| **re-extract** | A worker re-runs the matching extractor over the source memory; the new statement supersedes the old (`STATEMENT_SUPERSEDE`). |
| **keep** | The old row stays as-is. Reads still return it. The new active schema does not apply retroactively. |
| **tombstone** | The old row is marked tombstoned with reason `SchemaInvalidation`. |

Default is `re-extract`. This vocabulary is documented here as the target shape; the v1 implementation only ships the flagging sweep (§3.5) — picking and executing an action against flagged rows is a v1.1+ admin tool.

Embedding-model evolution (when the operator swaps in new BGE weights) is a separate concern — see [`../07_embedding/06_migration.md`](../07_embedding/06_migration.md) for the migration flow — which is specified and **not built**.

### 3.5 Adoption of implicit definitions + flagging sweep

When a `SCHEMA_UPLOAD` declares a predicate or relation-type
qname that already exists in the registry with
`SchemaOrigin::ImplicitFromWrite` /
`RelationTypeOrigin::ImplicitFromWrite` (interned by a prior
`STATEMENT_CREATE` / `RELATION_CREATE` in open-vocabulary mode),
`schema_upload` adopts the existing id:

- The `PredicateId` / `RelationTypeId` is **preserved** — no new
  id is allocated.
- The origin tag flips to `SchemaDeclared { version: new_version }`.
- Schema-declared constraints (`kind_constraint`,
  `object_type_constraint`, `from_type` / `to_type`,
  `cardinality`) take effect for **subsequent** writes against
  that id. Previously written rows are not retroactively
  validated.

After the upload commit, a one-pass **flagging sweep** runs over
the namespace's `statements` and `relations` tables:

- Rows whose `predicate` (statements) or `relation_type`
  (relations) is **not present** in the new active schema gain the
  `OUTSIDE_ACTIVE_SCHEMA` flag bit. Reads still return the rows
  normally; admin tools surface the flag for cleanup decisions.
- Rows whose definition is present clear the flag if previously
  set (e.g. a later upload re-introduced a previously-removed
  type).

The sweep is **single-pass per namespace** and runs inside the
post-commit worker, not the upload transaction itself — keeping
the upload commit latency bounded.

### 3.5a Post-commit flag sweep

The schema-flag transition is committed atomically with the
`SCHEMA_UPLOAD` write transaction — predicate / relation-type origin tags
flip from `ImplicitFromWrite` to `SchemaDeclared` inside the same wtxn
that bumps the namespace version. The **flag sweep** that re-evaluates
pending statements / relations against the new active schema runs as a
post-commit worker (see [`../15_background_workers/06_typed_graph_workers.md`](../15_background_workers/06_typed_graph_workers.md)).

The split matters for two reasons:

1. The upload commit completes the moment the schema is "real" — concurrent reads see the new active version immediately.
2. The flag re-evaluation can take time proportional to namespace row count; running it inside the upload txn would block the wire-level ack on a long scan.

The worker is idempotent on re-runs (the flag set is derived purely from the row's `predicate` / `relation_type` and the active schema), so a crash + restart between commit and sweep completion just re-sweeps next tick.

## 4. Built-in versions

The system schema (§06) ships at version `1` for the `brain:`
namespace on a fresh deployment. Subsequent user schemas in user
namespaces start at version `1` for that namespace. The system
schema cannot be re-uploaded; the validator rejects user uploads
of `namespace brain`.

## 5. `SCHEMA_VALIDATE` semantics

`SCHEMA_VALIDATE` (`0x0123`) runs **parse + validate** without
persisting. Useful for client-side checks before commit. Doesn't
bump the version counter; doesn't write any rows.

If validation succeeds, returns the would-be next version number
(`current + 1`) so the caller can reason about what `SCHEMA_UPLOAD`
would assign. If validation fails, returns the error list with
`would_be_version = 0`.

It predicts the real upload rather than validating in a vacuum. It binds to the
caller's own namespace before touching persisted state; it resolves the
declaration space the same way an upload would; it resolves type references
against that scope's already-declared types (so an incremental document is not
refused for a type the server has); and it applies the same merged-source cap,
under the same "a covered document grows nothing" guard. A dry run therefore
never reports a document the upload would reject.

`SCHEMA_UPLOAD` carries its own `dry_run` flag with the same effect, and that
path additionally runs the merge classification first — a dry run that returned
before classifying would report a conflicting document as an accepted next
version. The flag differs from this opcode in one respect: an all-idempotent
document reports the *current* version through `dry_run`, where
`SCHEMA_VALIDATE` reports `current + 1`.

## 6. Canonical form

Two schemas that produce the same parsed AST + same `namespace`
+ same item order may have different source text (whitespace,
comments). The persisted `SchemaVersionRow.source_text` carries
the original; `SchemaVersionRow.source` carries the canonical
parsed form.

A round-trip `validate(parse(source_text)) == validate(parse(source_text'))`
holds when the two texts only differ in whitespace / comments /
trailing-comma punctuation.

Two consecutive uploads of an identical document do **not** bump the version
twice: the second is classified a no-op and returns the current version
unchanged, under the two-part test in §1a. What is not deduped is two
*different* source texts that parse to the same AST — the source test compares
what the stored source declares, not its bytes, so a reformatted re-upload of
an already-covered document is still a no-op, while a document adding anything
bumps.

## 7. Wire surface

Per [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md):

- `SCHEMA_UPLOAD` (`0x0120`): additive-merge upload; returns the new version,
  or validation errors in the response body, or `InvalidArgument` carrying a
  merge conflict.
- `SCHEMA_GET` (`0x0121`): `(namespace, version)` → full
  `SchemaView` (parsed + canonical text).
- `SCHEMA_LIST` (`0x0122`): `namespace` → version history (newest
  first).
- `SCHEMA_VALIDATE` (`0x0123`): dry-run; returns errors or
  would-be-version.
- `SCHEMA_REPLACE` (`0x0127`): destructive namespace reset;
  admin-only; requires `force_drop_existing: true`. See §9.

## 8. Tests

This section verifies:

- First upload to a fresh scope (namespace base, or a space overlay) → version 1.
- Second upload → version 2.
- Upload that fails validation → no version bump.
- Active version persists across reopen.
- `schema_get(ns, v)` returns the exact uploaded AST.
- `schema_list(ns)` returns versions newest-first.
- `SCHEMA_VALIDATE` returns errors without persisting.
- Two namespaces; versions independent.
- `brain:` upload rejected.

## 9. `SCHEMA_REPLACE` — destructive counterpart

`SCHEMA_REPLACE` (`0x0127` request, `0x01A7` response) is the rare
destructive opcode for "wipe this namespace's declarations and
re-apply against a clean slate". The merge-only `SCHEMA_UPLOAD`
path cannot express this — by design — so removing a declaration,
narrowing a constraint, or changing an extractor kind requires the
explicit replace path.

### Semantics

Inside a single redb wtxn:

1. Drop every schema-declared predicate, relation_type, and
   extractor row whose namespace matches the request.
2. Run the supplied DSL through the same parse / validate / apply
   pipeline `SCHEMA_UPLOAD` uses. With the prior declared rows
   gone, the apply runs against a clean slate.
3. Bump the namespace version, write the new
   `SCHEMA_VERSIONS_TABLE` row, update
   `SCHEMA_ACTIVE_VERSIONS_TABLE`.
4. Commit. If the new schema's apply step fails (e.g. an
   `Any`-target relation_type pointing at a missing entity type),
   the whole wtxn drops and the previous schema state survives.

What is **not** dropped:

- **Implicit-from-write rows.** Predicates / relation_types
  interned by prior `STATEMENT_CREATE` / `RELATION_CREATE` with
  origin `ImplicitFromWrite` stay put — they are not part of the
  declared vocabulary.
- **Entity types.** They have no drop path (see §1c). Dropping one
  would orphan the live entity rows holding its interned id.
- **Existing statements / relations rows.** Rows that referenced a
  now-dropped predicate / relation_type remain in storage. Reads
  still return them; the post-upload flag sweep (§3.5) marks them
  `OUTSIDE_ACTIVE_SCHEMA`.

### Confirmation flag

The request body carries `force_drop_existing: bool`. The handler
rejects with `InvalidRequest` if the flag is not exactly `true`.
The flag is the wire contract's explicit-confirmation step for an
irreversible operation — a typo in a client cannot accidentally
wipe a deployment's schema.

### Permission

`SCHEMA_REPLACE` is admin-only at the dispatch layer.
`SCHEMA_UPLOAD` (additive-merge) is the operator-routine path;
`SCHEMA_REPLACE` is the explicit destructive escape hatch.

### Response shape

```rust
SchemaReplaceResponse {
    namespace:        String,
    schema_version:   u32,    // 0 on validation error
    dropped_count:    u32,    // # of declared rows removed
    validation_errors: Vec<SchemaValidationErrorWire>,
}
```

Parse / validate errors ride in `validation_errors` (mirroring the
`SCHEMA_UPLOAD` response shape), not as `OpError`.

## 9a. `SCHEMA_DROP` — targeted narrowing

Where `SCHEMA_REPLACE` wipes a namespace's whole declared vocabulary,
`SCHEMA_DROP` (`0x0125`) removes exactly **one** declared item — a predicate
or a relation_type — and re-versions the narrowed document. Entity types have
no drop path (§1c) and are never removed.

### Semantics

1. Resolve the target in the active version's document by `(target_kind,
   target_name)`. `target_kind`: `0 = predicate`, `1 = relation_type`.
2. **Not-declared → no-op success.** No active version, or the target isn't in
   the document, returns `dropped = false` with the version unchanged (mirrors
   FORGET's leniency on an already-absent target). This is also what a *re-drop*
   of an already-removed target returns.
3. **In-use safety gate.** Count live (non-tombstoned) rows keyed on the target
   (statements-by-predicate / relations-by-type). If any exist and `force` is
   unset, reject with `Conflict` and mutate nothing; with `force`, drop it and
   leave those rows as orphans.
4. Remove the declared row from the typed-graph tables, narrow the document
   (the removed item is dropped so the re-apply can't re-create it), re-validate,
   and upload it as a new version — then a post-commit `OUTSIDE_ACTIVE_SCHEMA`
   flag sweep re-marks statements on the dropped declaration stale.
5. **Re-validation failure is a refusal, not a fault.** Dropping a predicate
   that a relation type still references leaves the narrowed document invalid.
   That answers `dropped = false` with the validator's findings in
   `validation_errors` — the same shape the not-declared case uses — and
   mutates nothing. It is emphatically **not** an internal error: the caller's
   request caused it, and the response field exists to carry the reasons. A
   generic engine fault here sends whoever debugs it hunting a fault that is
   not there, with the real message reachable only in the server's log.

### Re-validating a narrowed document

Re-validation runs against the narrowed document plus the entity types the
scope resolves, not against the namespace's own declarations alone. Entity
types survive a drop (§1c), so a narrowed document that still references `Person` is valid
even though its own text never declares it. Validating the narrowed document in
isolation reports every shared type as an unresolved reference and refuses a
drop that was perfectly legal.

Span information is honestly absent for a narrowed document: there is no source
text the removed item was cut from, so the re-validated errors carry zeroed
line/column/length rather than positions pointing into a document that no longer
exists.

### Durability + idempotency

`SCHEMA_DROP` flows through the unified `submit(Write)` path (a
`Phase::UpsertSchema` carrying the narrowed document plus the drop delta), so
the mutation is WAL-durable and replayed on recovery like every other write
(see [`../08_storage/02_wal.md`](../08_storage/02_wal.md) §21) — the narrowed
document rides the record as serde_json (it has no DSL source to re-parse).
Idempotency is the spec-standard **safe retry**: a same-`request_id` replay of a
completed drop is a no-op success (the target is already gone), not a byte-cached
echo; a same-`request_id` different-params replay conflicts. Admin-only.

### Response shape

```rust
SchemaDropResponse {
    namespace:        String,
    schema_version:   u32,   // narrowed version; unchanged on a no-op drop
    target_kind:      u8,
    target_name:      String,
    dropped:          bool,  // false = nothing to drop (idempotent no-op)
    live_rows:        u32,   // orphaned rows the drop left, when forced
    validation_errors: Vec<SchemaValidationErrorWire>,  // populated when re-validation refused the drop
}
```

`validation_errors` is populated on exactly one path — a drop that would leave
the document invalid — and empty on every other outcome. Each error carries a
stable `code` alongside its human `message`, so a client branches on the code
rather than on prose.
