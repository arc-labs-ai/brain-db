# 03.03 Schema Validator

Static validation rules + error model for the DSL. Runs over the
typed AST ([§02](./02_ast.md)) after the parser
([§01](./01_grammar.md)). Validation passes are pure functions —
no I/O, no async.

Migration-time compatibility checks (e.g., "removing a predicate
with live statements") are **out of scope**. The validator only
runs static structural checks.

Cross-references:
- [`./02_ast.md`](./02_ast.md) — AST shapes validation runs over.
- [`./05_versioning.md`](./05_versioning.md) §3 — when the
  validator runs at `SCHEMA_UPLOAD` time.
- [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md)
  §5 — `SCHEMA_VALIDATE` opcode (parses + validates without
  persisting).

## 1. Surface

```rust
pub fn validate(schema: &Schema) -> Result<ValidatedSchema, ValidationErrors>;
pub fn validate_with(schema: &Schema, ctx: &DeclaredContext)
    -> Result<ValidatedSchema, ValidationErrors>;
pub fn validate_system_schema(schema: &Schema)
    -> Result<ValidatedSchema, ValidationErrors>;
pub fn validate_namespace(schema: &Schema) -> Result<(), ValidationErrors>;

pub struct DeclaredContext {
    pub entity_types: Vec<String>,     // already declared for the target scope
    pub relation_types: Vec<String>,
}
```

`ValidatedSchema` is a thin newtype proving the validator passed —
storage code that accepts only validated schemas takes
`&ValidatedSchema`, not `&Schema`. These three entry points are its only
constructors.

- **`validate`** is `validate_with` against an empty context: the document must
  be self-contained. Callers validating a standalone document use it.
- **`validate_with`** resolves type references against the names the target
  scope already declares, in addition to the document's own. `SCHEMA_UPLOAD` is
  additive, so an incremental document legitimately names a type an earlier
  upload — or the seeded `brain` schema — declared. Validating such a document
  in isolation refuses it for a type the server demonstrably has, `Person`
  included. Every other check stays document-local, so errors still point at
  the uploaded text.
- **`validate_system_schema`** is the same rule set with one exception:
  `namespace brain` is permitted. It is restricted to the substrate's own seed
  path. User uploads of `namespace brain` go through `validate` and are
  refused.
- **`validate_namespace`** runs only the `namespace` declaration's own checks,
  for a caller that must bind a request to its tenant before consulting
  persisted state. A reserved or malformed namespace is a mistake in the
  document, so it has to surface as a validation error rather than as an
  authorization failure.

`ValidationErrors` is a `Vec<ValidationError>` — validation
returns **all** errors, not the first one. Useful for surfacing
multiple problems to the caller in a single round-trip.

```rust
pub struct ValidationError {
    pub code: ValidationErrorCode,
    pub message: String,
    pub source_span: Option<SourceSpan>,
}

pub struct SourceSpan {
    pub line: u32,        // 1-indexed
    pub column: u32,
    pub length: u32,
}

pub enum ValidationErrorCode {
    NamespaceMissing,
    NamespaceInvalidIdentifier,
    DuplicateDefinition,
    UnresolvedTypeRef,
    PredicateKindObjectMismatch,
    RelationCardinalitySymmetricInvalid,
    ExtractorMissingRequired,
    ExtractorDuplicateField,
    ExtractorInvalidConfig,
    AttributeUniqueOnRefType,
    DefaultIncompatibleWithType,
    NameInvalidIdentifier,
    NameTooLong,
}
```

## 2. The rules

### 2.1 Namespace

- A schema MUST declare a `namespace`. Missing namespace →
  `NamespaceMissing`.
- The namespace identifier MUST match `[a-z][a-z0-9_]*`, max 32
  chars. Same grammar as predicate / relation-type namespaces
  (see [`../02_data_model/00_purpose.md`](../02_data_model/00_purpose.md)).
- The `brain:` namespace is **reserved** for the system schema
  (§06). User schemas MUST NOT declare `namespace brain`. →
  `NamespaceInvalidIdentifier`.

### 2.2 Duplicate definitions

Each declaration kind is checked in its own name space within one document:

- No two `EntityTypeDef` with the same name.
- No two `PredicateDef` with the same name.
- No two `RelationTypeDef` with the same name.
- No two `ExtractorDef` with the same name.
- No two `KindDef` with the same name.

A predicate and a relation type may share a name; two predicates may not.
Duplicate → `DuplicateDefinition`, positioned at the second declaration.

### 2.3 Type-reference resolution

Every entity-type name referenced in a `RelationTypeDef.from_type /
to_type`, `PredicateDef.subject`, `ObjectTypeDecl::Entity { entity_type }`, or
`ExtractorTarget::Entity { ... }` MUST resolve to either:

- An `EntityTypeDef` in the same document.
- A name the target scope already declares, passed in `DeclaredContext` — an
  earlier upload's type, or one of the seeded `brain:` types.
- The special `Any` literal (case-sensitive).

An `ExtractorTarget::Relation { ... }` resolves the same way against relation
type names. An `ExtractorTarget::Statement` or `EntityOrStatement` names no
type and is never refused here.

Cross-namespace references are NOT supported. References
without explicit qualification resolve only within the current
schema's namespace. → `UnresolvedTypeRef`.

### 2.4 Predicate kind / object consistency

| `kind` | Allowed `object` |
|---|---|
| `Fact` | any of `Value<T>` / `Entity<T>` / `Memory` / `Statement` / `Any` |
| `Attribute` | any shape |
| `Any` | any shape |
| `Preference` | `Value<T>` / `Any` |
| `Directive` | `Value<T>` / `Any` |
| `Relation` | `Entity<T>` / `Any` |
| `Event` | `Value<T>` / `Entity<T>` / `Any` |

Mismatched combinations → `PredicateKindObjectMismatch`.

A Preference or Directive carries a value: the first is a stance, the second a
behavioral instruction, and neither has meaningful semantics pointing at a
Memory or a Statement. A Relation links two entities, so its object is an
entity — a Preference that wanted an `Entity<T>` object is modelling an edge
and belongs in a `relation_type`.

### 2.5 Cardinality + symmetric combinations

- `symmetric: true` is invalid for `OneToMany` and `ManyToOne`
  (asymmetric by definition). → `RelationCardinalitySymmetricInvalid`.
- `OneToOne + symmetric: true` is allowed (marriage / paired).
- `ManyToMany + symmetric: true` is the typical "discussed_with"
  case.

### 2.6 Attribute / property rules

- An attribute marked `unique` MUST NOT be `ref<...>` — uniqueness
  on entity references is the relation cardinality's job, not the
  attribute's. → `AttributeUniqueOnRefType`.
- A `default` literal MUST match the declared `AttrType`. →
  `DefaultIncompatibleWithType`.
- Attribute names MUST match `[a-z][a-z0-9_]*`, max 64 bytes. →
  `NameInvalidIdentifier` / `NameTooLong`.
- A declared type name — entity type, predicate, relation type or extractor —
  is at most 128 bytes. → `NameTooLong`. These names are interned as redb keys,
  so an unbounded name would let a caller write a multi-megabyte key. The
  bound sits above the attribute cap to leave room for descriptive compound
  names.
- A relation type's `properties` block is checked by the same attribute rules.

### 2.6a Kind rules

- A `define kind` name MUST match `[a-z][a-z0-9_]*`. →
  `NamespaceInvalidIdentifier`.
- A kind name MUST NOT collide, case-insensitively, with a built-in kind —
  `fact`, `preference`, `event`, `attribute`, `relation`, `directive`. Those
  shapes are fixed. → `DuplicateDefinition`.

### 2.7 Extractor rules

- `pattern` extractor MUST have at least one `patterns:` entry.
- `classifier` + `llm` extractor MUST have a `model:` field.
- `llm` extractor MUST have a `prompt:` field.
- Each `ExtractorField` may appear at most once. → `ExtractorDuplicateField`.
- `confidence_threshold` MUST be in `[0, 1]`. → `ExtractorInvalidConfig`.
- `confidence` (pattern) MUST be in `[0, 1]`.

The validator checks these fields structurally — present at most
once, within range, required-for-this-kind — and does not reason about
what they will do at runtime. Where that leaves each one:

- `trigger` is honoured: the extractor framework evaluates it per
  encode, and `on demand` / `on schema_change` / `periodic` skip the
  encode-time run.
- `cache` and `cache_ttl` are honoured: the materializer reads both
  into the extractor's cache configuration.
- `cost_budget` is **not** honoured, by design. The materializer logs
  that a declared budget is not a ceiling; spend is recorded rather
  than capped ([`./02_ast.md`](./02_ast.md) §5a).

### 2.8 The reserved namespace

The reservation is on the namespace, not on a list of names. `validate`
refuses any document declaring `namespace brain`, whatever it contains, and
that single check is the whole rule — there is no per-name reserved list, and
the validator never consults what the system schema declared.

The consequence is that a user namespace may freely declare `Person`,
`related_to` or `behavior_tone` of its own: the qname carries the namespace, so
`acme:Person` and `brain:Person` are different types. The seeded `brain:`
vocabulary is referenceable from every namespace and redeclarable by none
(§06).

## 3. Error reporting

The validator itself emits every error with no span: the AST carries none,
because it is persisted as JSON and adding them would change the stored bytes.
Spans are filled in afterwards. When the DSL text is at hand — which it is for
every `SCHEMA_UPLOAD`, `SCHEMA_VALIDATE` and `SCHEMA_REPLACE` —
`validate_located` resolves each span-less error against that text, locating
the offending declaration and, where the message names one, the offending
field. Programmatic `SchemaBuilder` uploads carry no source text, so their
errors keep zeroed positions.

That positioning reads the messages the validator produces. It is an internal,
tested contract rather than user text: every error code has a test, so a
reworded message fails loudly instead of silently losing its span.

```text
ValidationError {
    code: UnresolvedTypeRef,
    message: "relation_type \"reports_to\": from_type \"Persoon\" \
              is not declared",
    source_span: Some(SourceSpan { line: 47, column: 14, length: 7 }),
}
```

The wire-side `SCHEMA_UPLOAD` / `SCHEMA_VALIDATE` responses carry
a `Vec<ValidationErrorWire>` with a wire-friendly representation —
see [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md) §5.

## 4. Severity

All validation errors are **errors** — none are warnings in v1. A
schema that produces any `ValidationError` is rejected; no partial
acceptance. This trades flexibility for clarity (the user sees
"fix everything before re-upload" rather than "Brain accepted half
of it").

## 5. Tests

This section verifies:

- Empty schema (no `namespace`) → `NamespaceMissing`.
- Reserved `brain` namespace under `validate` → `NamespaceInvalidIdentifier`;
  the same document under `validate_system_schema` → passes.
- Two `Person` entity types in one document → `DuplicateDefinition`.
- A predicate and a relation type sharing a name → passes.
- `from_type: "Persoon"` (typo) → `UnresolvedTypeRef`.
- The same `from_type: "Person"` with `Person` absent from the document but
  present in `DeclaredContext` → passes.
- A `Preference` predicate with an `Entity<Person>` object →
  `PredicateKindObjectMismatch`; a `Relation` predicate with a `Value<text>`
  object → the same.
- `subject: Entity<Undeclared>` → `UnresolvedTypeRef`.
- `one-to-many` with `symmetric: true` →
  `RelationCardinalitySymmetricInvalid`; `one-to-one` and `many-to-many`
  with it → pass.
- `unique` on `ref<Person>` → `AttributeUniqueOnRefType`.
- `default 42` on a `text` attribute → `DefaultIncompatibleWithType`.
- A type name over 128 bytes, and an attribute name over 64 → `NameTooLong`.
- `define kind fact { ... }` → `DuplicateDefinition`.
- A `pattern` extractor with no `patterns:` → `ExtractorMissingRequired`; an
  `llm` extractor missing `model:` or `prompt:` → the same.
- Two `model:` fields in one extractor → `ExtractorDuplicateField`.
- `confidence_threshold: 1.5` → `ExtractorInvalidConfig`.
- Every error code resolves to a span when the DSL source is supplied.
