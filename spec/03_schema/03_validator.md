# 03.03 Schema Validator

Static validation rules + error model for the DSL. Runs over the
typed AST ([§02](./02_ast.md)) after the parser
([§01](./01_grammar.md)). Validation passes are pure functions —
no I/O, no async.

The validator checks the typed document structurally.

Cross-references:
- [`./02_ast.md`](./02_ast.md) — AST shapes validation runs over.
- [Schema proposals](./05_versioning.md#2-proposals-refusals-and-receipts) —
  when the owner validates an exact-space change.
- [`../04_wire_protocol/09_typed_graph_admin.md`](../04_wire_protocol/09_typed_graph_admin.md)
  §5 — `SCHEMA_VALIDATE` opcode (parses + validates without
  persisting).

## 1. Surface

```rust
pub fn validate(schema: &Schema) -> Result<ValidatedSchema, ValidationErrors>;
pub fn validate_with(schema: &Schema, ctx: &DeclaredContext)
    -> Result<ValidatedSchema, ValidationErrors>;
pub fn validate_composed(overlay: &Schema, system: &Schema)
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
`&ValidatedSchema`.

- **`validate`** is `validate_with` against an empty context: the document must
  be self-contained. Callers validating a standalone document use it.
- **`validate_with`** adds declared entity and relation names to document-local
  checks. The context carries names only. Relation projections and reciprocal
  inverses require complete declarations.
- **`validate_composed`** checks the complete proposed exact-space overlay and
  the applicable system extraction defaults together. Upload, validation and
  upload dry run check the proposed merged overlay. Replace and drop check the
  proposed replacement or narrowed overlay. The owner also checks merged
  resource use before accepting the proposal.
- **`validate_system_schema`** is the same rule set with one exception:
  `namespace brain` is permitted. It is restricted to the substrate's own seed
  path. User validation reserves `brain` for the embedded schema.
- **`validate_namespace`** runs only the `namespace` declaration's own checks,
  for a caller that must bind a request to its tenant before consulting
  persisted state. A reserved or malformed namespace is a mistake in the
  document, so it has to surface as a validation error rather than as an
  authorization failure.

`ValidationErrors` is a `Vec<ValidationError>`. Structural checks may collect
multiple issues within the parser and verifier budgets. The wire response has
its own diagnostic limits.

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
    RelationHierarchyTierTooLow,
    ExtractorMissingRequired,
    ExtractorDuplicateField,
    ExtractorInvalidConfig,
    AttributeUniqueOnRefType,
    DefaultIncompatibleWithType,
    NameInvalidIdentifier,
    NameTooLong,
    SchemaBudgetExceeded,
    InvalidLabelGroup,
    InvalidRoleShape,
    UnknownSchemaReference,
    SchemaNameConflict,
}
```

## 2. The rules

### 2.1 Namespace

- A schema MUST declare a `namespace`. Missing namespace →
  `NamespaceMissing`.
- The namespace identifier MUST match `[a-z0-9][a-z0-9_-]*` and fit 64 bytes.
- The `brain:` namespace is **reserved** for the system schema
  (§06). User schemas MUST NOT declare `namespace brain`. →
  `NamespaceInvalidIdentifier`.

### 2.2 Duplicate definitions

Each declaration kind is checked in its own name space within one document:

- No two `EntityTypeDef` with the same name.
- No two `DetectionLabelGroup` with the same name.
- No two `PredicateDef` with the same name.
- No two `RelationTypeDef` with the same name.
- No two `ExtractorDef` with the same name.
- No two `KindDef` with the same name.

A predicate and a relation type may share a name; two predicates may not.
Duplicate → `DuplicateDefinition`, positioned at the second declaration.

### 2.3 Effective namespace references

Within the proposed effective schema, an unqualified reference resolves in the
declaring document's namespace, then in `brain`. A qualified reference must
resolve to a visible declaration of the required kind in one of those
namespaces. Declarations in the same upload are visible in either source order.
Persistent registry rows, another space's overlay and prior namespace
declarations do not provide active-schema references. `Any` is a wildcard only
in the compact subject/object and relation endpoint positions that admit it.

Resolve label targets, role entity types, relation bindings and inverse
predicates in this scope. A missing, invisible or wrong-kind reference in these
fields yields `UnknownSchemaReference`. Existing type-reference checks on
compact subject/object constraints, relation endpoints and extractor targets
also expose `UnresolvedTypeRef`.

### 2.3a Detection groups and roles

- A detection group needs a valid name and at least one label. Keys are unique
  across the effective schema. Prompts must have nonempty trimmed text, contain
  no control characters and fit 1,024 UTF-8 bytes. Trimmed prompts are unique
  within a group. Entity-type `gliner_label` strings follow the same prompt
  checks and are unique among entity-type labels. An `Entity` label may
  supply a visible entity type or serve as a span hint without a type.
  Entity targets on other group kinds yield `InvalidLabelGroup`.
- Role names are distinct within the predicate. Each role has one supported
  value shape or a flat union of distinct alternatives. An enum shape needs
  distinct, valid variants. Entity references in role shapes use `Entity<T>`.
  The subject and object projections require distinct, required roles that
  agree with the compact subject and object constraints. Repeated applicable
  fact types also fail with `InvalidRoleShape`.
- A relation projection requires applicability to `Relationship` and two
  required entity roles in the relation's declared endpoint order. An inverse
  needs a reciprocal one-to-one role permutation with matching shapes,
  multiplicity and applicability and reversed projection endpoints. Invalid
  bindings or permutations yield `InvalidRoleShape`.
- A predicate surface has one canonical target. The collision key lowercases
  the surface, joins segments with underscores and treats whitespace, hyphens
  and underscores as separators. Canonical names and aliases must be unique
  under this key across the effective schema. Conflicts yield
  `SchemaNameConflict`.

### 2.3b Structural bindings

A predicate can specialize a slot by narrowing its value kinds and cardinality
or requiring its own filler. Every alternative in the declared shape must fit
the slot. Each required role takes exactly one value. Each optional role takes
zero or one. A single-valued slot can bind at most one role.

| Structural slots | Compatible DSL role shapes |
|---|---|
| `subject`, `recipient`, `participant`, `location` | Entity or scalar |
| `object`, `origin`, `destination`, `qualifiers` | Entity, scalar or structured quantity |
| `content`, `reason`, `manner`, `condition` | Scalar |
| `quantity` | Structured quantity |

`about` is reserved for unstructured assertions. The DSL has no structured
time role shape, so scalar `date` and `timestamp` are invalid bindings for
`time`. A quantity's `of` target must be a declared role in the same predicate.
The target can be optional, with a matching filler required when the bound
quantity is supplied. Self-references and cycles are invalid. An incompatible
shape, conflicting slot binding or cyclic target gives `InvalidRoleShape`.
A missing target gives `UnknownSchemaReference`.

The assertion envelope owns text and citation, kind, polarity, modality,
recurrence, attribution, time semantics, links, nesting, schema generation and
fallback. A user declaration cannot replace or disable those rules. An
unsupported envelope field in a predicate declaration is a syntax error.

Static validation rejects an invalid declaration. A valid declaration that
fails to fit a source-grounded candidate at admission takes the open fallback
if no compatible declaration matches. The admission receipt reports a
declared role or value mismatch. The assertion retains its supported content
and citations. Open senses and unmatched entity types mint no predicate,
relation-type or entity-type declarations.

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
- A declared type name is at most 64 Unicode code points. → `NameTooLong`.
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

The system namespace is reserved. References must resolve within the active
declarations for the operation. In extraction composition, a user detector
group replaces a default group of the same name, and a user label key replaces
the same key in any default group. Uniqueness checks apply to the resulting
groups and the user's declarations. See
[default precedence](./06_system_schema.md#3-user-extension-and-precedence).

### 2.9 Parser and composed resource limits

Authorization and effective scope resolution precede parsing. Bounded blocking
preparation checks the request and frame ceilings, then checks document bytes,
nesting and parser work before collecting declarations. The checks account for
syntax that can grow parser work, including condition operators. The parser
applies caller-supplied limits clamped to the protocol ceilings.

The resource check applies to the entire proposed `system ∘ user` snapshot,
including existing overlay declarations. It charges declaration counts,
identifier and label bytes, alias and inverse edges, role entries, canonical
stored bytes, index memory and verifier scratch. It also checks composed prompt
token estimates, the worker's group, window and activation envelope, and the
largest persisted payload. Structural format ceilings, including the `u16`
label and role ordinals, clamp these limits.

The resolved per-space cap uses the smallest applicable budget from the
resident-space schema reservation, admitted derivation workspace, installed
extractor capacity and WAL and frame ceilings. Boot reservations and configured
shard, resident and worker concurrency determine aggregate validation and
retained snapshot permits. Preparation, old and new snapshots, and in-flight
readers draw from the same ledger during activation. Budget arithmetic is
checked and preparation shares a single deadline. The shared embedded
baseline is checked at boot and startup fails if its minimum charge cannot fit.

## 3. Error reporting

Parser diagnostics supply their location when available. Structural diagnostics
use the submitted DSL to locate the offending declaration and field when these
can be identified. An issue without a source location, such as a dangling
reference in a narrowed overlay without submitted DSL, has zeroed location
fields. The typed issue determines the code independently of its message.

```text
ValidationError {
    code: UnresolvedTypeRef,
    message: "relation_type \"managed_by\": from_type \"Persoon\" \
              is not declared",
    source_span: Some(SourceSpan { line: 47, column: 14, length: 7 }),
}
```

`validation_errors` carries the first 64 issues in validator order, each with
`code`, `message`, `line`, `column`, `length` and `severity`. Messages are
limited to 1,024 UTF-8 bytes. Located issues use 1-based line and column, and
length is zero when only a point is available. Parser and composed resource
budget violations use `SchemaBudgetExceeded`. Syntax errors use `Syntax` and
named parser failures retain their codes, including `MissingField`,
`InvalidNumber`, `InvalidJson`, `InvalidDuration` and `InvalidCost`.
An unknown slot name or an `of` clause outside `slot quantity` is diagnosed
at the offending token or clause. The native mapper renders
`InvalidStructuralSlot` as `InvalidRoleShape` with the token's location and
length. In semantic validation, an invalid slot or quantity binding points
to the slot name or `of` target when the submitted text contains it.
Admission diagnostics belong to the derivation receipt.

An invalid proposal carries zero in the proposed or applied schema version
field. Authorization and scope errors, request-ID conflicts and configured hard
frame or input refusals use the operation error envelope. Temporary lack of a
validation permit uses the existing retryable backpressure envelope.

## 4. Severity

Every validation issue has severity `2` (error). An invalid proposal leaves
the active declarations, generation and rebuild progress intact.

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
- `schema_declarations` covers valid typed role shapes, unknown references, reserved
  names, composed resource limits and the bounded diagnostic envelope.
