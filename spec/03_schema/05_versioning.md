# 03.05 Schema Versioning and Merge Semantics

How `SCHEMA_UPLOAD` merges declarations into a namespace's active
state, increments the namespace's version when something changes,
persists the parsed document, and exposes the active version for
downstream validation. Also covers the destructive `SCHEMA_REPLACE`
opcode (§9 below).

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
| **Match** | byte-equal constraints with the active row | idempotent no-op; the row retains its schema revision |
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
| Entity type | the stored `schema_blob` (empty, so the check is "no prior non-empty blob"). Scoped like every other declaration — see §1c |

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
for the open-vocabulary writes that landed before the schema.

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
}
```

The `source` field carries the **parsed** AST as JSON
(`serde_json::to_vec(&Schema)`); only the row envelope is rkyv, and the field is
opaque bytes to redb. `source_text` is verbatim DSL source for round-trips back
through the validator (e.g., re-validate under a newer validator version).

The row carries no `space` field: the scope the document was uploaded at lives
in the key, which is what keeps two spaces from overwriting each other's
active pointer while their registries stay correctly separate.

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

## 3. Declaration validation

Admission parses and validates the typed schema document. The committed
revision defines the vocabulary for subsequent writes.

### 3.5 Adoption of implicit definitions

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

When requested, statement classification checks the predicate against the
active schema at read time. Statements retain their query behavior and
their extraction schema revision.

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
  still return them. Statement classification checks the active predicate set.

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
   and commit the next schema revision. Statement classification uses that revision on read.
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
