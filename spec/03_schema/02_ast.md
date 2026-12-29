# 03.02 Schema AST

Typed AST shape consumed by the parser ([§01](./01_grammar.md)),
validator ([§03](./03_validator.md)), persistence
([§05](./05_versioning.md)), and any
[client-side schema builder](../06_sdk/00_purpose.md). One source of
truth for the schema's in-memory shape.

Cross-references:
- [`./01_grammar.md`](./01_grammar.md) — surface syntax.
- [`./03_validator.md`](./03_validator.md) — validation runs over
  this AST.
- [`./05_versioning.md`](./05_versioning.md) — effective schema composition,
  activation and persistence.

## 1. Top-level

```rust
pub struct Schema {
    pub namespace: String,             // single namespace per document.
    pub items: Vec<SchemaItem>,
    pub source: Option<String>,        // original text, if uploaded as DSL.
}

pub enum SchemaItem {
    EntityType(EntityTypeDef),
    DetectionLabelGroup(DetectionLabelGroup),
    Predicate(PredicateDef),
    RelationType(RelationTypeDef),
    Extractor(ExtractorDef),
    Kind(KindDef),                     // user-declared statement kind
}
```

The AST is **flat per document** — namespaces don't nest. A
deployment can host multiple schemas under different namespaces;
each is uploaded as its own document.

`source` is the verbatim text for a parsed DSL document. Validation can use
it to locate errors. The effective vocabulary and its identity omit source
text and diagnostic positions.

## 2. Entity types

```rust
pub struct EntityTypeDef {
    pub name: String,                  // "Person"
    pub gliner_label: Option<String>,
    pub attributes: Vec<AttributeDecl>,
}

pub struct AttributeDecl {
    pub name: String,
    pub attr_type: AttrType,
    pub required: bool,
    pub unique: bool,
    pub indexed: bool,
    pub default: Option<LiteralValue>,
}

pub enum AttrType {
    Text,
    Number,
    Bool,
    Date,                              // YYYY-MM-DD logical date.
    Timestamp,                         // unix nanos.
    Enum { variants: Vec<String> },
    Ref { target: String },            // entity-type name.
}

pub enum LiteralValue {
    Text(String),
    Number(f64),
    Bool(bool),
    Date(String),
    Timestamp(u64),
    Null,
}
```

### Detection label groups

```rust
pub struct DetectionLabelGroup {
    pub name: String,
    pub kind: LabelGroupKind,
    pub labels: Vec<DetectionLabelDef>,
}

pub struct DetectionLabelDef {
    pub key: String,
    pub prompt: String,
    pub entity_type: Option<String>,
}

pub enum LabelGroupKind {
    Entity,
    TimeExpression,
    Quantity,
    ActionState,
    Qualifier,
}
```

The group has a qualified declaration key. An entity label with a type
reference binds to one visible entity type. A label without a type reference
identifies a span only. The compiled view assigns `DetectionLabelId` as a
checked `u16` ordinal by qualified group order and declared label order within
each group.
Label IDs are scoped to that effective snapshot. The detector returns the ID
with the span, and composition treats the prompt string as quoted data.

## 3. Predicates

```rust
pub struct PredicateDef {
    pub name: String,                  // local name ("prefers")
    pub kind: StatementKindAst,
    pub subject: Option<SubjectTypeDecl>,   // None = any subject
    pub object: ObjectTypeDecl,
    pub roles: Vec<PredicateRoleDef>,
    pub aliases: Vec<String>,
    pub inverse: Option<PredicateInverseDef>,
    pub relation: Option<PredicateRelationDef>,
    pub fact_types: Vec<FactTypeAst>,
    pub stateful: Option<bool>,             // None = kind-derived default
    pub volatile: bool,
    pub description: Option<String>,
    pub retention: Option<DurationAst>,     // None = keep indefinitely
}

pub enum StatementKindAst {
    Fact,
    Preference,
    Event,
    Attribute,
    Relation,
    Directive,
    Any,
}

pub enum SubjectTypeDecl {
    Entity { entity_type: String },    // subject: Entity<Builder>
    Any,                               // the explicit default
}

pub enum ObjectTypeDecl {
    Value { value_type: AttrType },    // Value<text>
    Entity { entity_type: String },    // Entity<Person>
    Memory,
    Statement,
    Any,                               // Value<text> at storage level
}

pub struct PredicateRoleDef {
    pub name: String,
    pub multiplicity: RoleMultiplicity,
    pub shape: RoleValueShape,
    pub slot: Option<StructuralSlot>,
    pub quantity_of: Option<String>,
}

pub enum RoleMultiplicity { Required, Optional }
pub enum RoleValueShape {
    Entity(String),
    Scalar(AttrType),
    Quantity,
    Union(Vec<RoleValueShape>),
}

pub struct PredicateInverseDef {
    pub predicate: String,
    pub roles: Vec<String>,            // Target role names in source role order
}

pub struct PredicateRelationDef {
    pub relation_type: String,
    pub from_role: String,
    pub to_role: String,
}

pub enum FactTypeAst { Event, State, Preference, Attribute, Relationship, Rule }
```

`StatementKindAst` mirrors `brain_core::StatementKind` minus `Custom`, which is
named through a `kind {}` declaration rather than this enum, plus the `Any`
wildcard the DSL adds.

`PredicateDef::resolved_stateful()` folds `stateful` against its kind. Only the
single-valued kinds — `Attribute` and `Directive` — default to `true`. `Fact`,
`Preference`, `Event`, `Relation` and `Any` default to cumulative, so a
single-valued preference must declare `stateful: true` explicitly.

### Ordered shapes and canonical orientation

An empty AST `roles` list derives the compact `subject`, `object` shape in
that order. Both compact roles are required. In an explicit list each role has
one value if required and zero or one if optional. A union admits one of its
declared alternatives. Validation checks the first two roles against the
predicate's subject and object constraints unless a `relation` binding
selects the projection roles by name. The relation type's `from_type` and
`to_type` constrain those roles in that order.

`name` identifies the user role in the ordered declaration. `slot` is a
`brain_core::nodes::StructuralSlot` that identifies where its filler sits in
the assertion. An explicit role without a binding uses its name as a qualifier
label. `shape` and `multiplicity` constrain the allowed filler and its
presence. `Quantity` is the structured value shape. For `slot quantity`,
`quantity_of` names the role the quantity measures. The compiler resolves the
target to that role's ordinal. The canonical renderer writes the name after
`of`, following the `slot` clause.

An empty AST `fact_types` list derives applicability from the statement
`kind`. In the compiled assertion schema, `FactTypeAst::Event` maps to the
assertion kind `Event` and the other DSL fact types map to `State`.

Every predicate key identifies a canonical predicate and its declared role
order in the effective vocabulary. An alias resolves to that same ID and
orientation. An inverse names another declared predicate and maps each source
role to a destination ordinal. The target's inverse must map back with matching
role shapes and multiplicities and reversed projection endpoints. Resolving
either declared name uses its own canonical orientation. The reciprocal mapping
supports an explicit orientation change.

Detect, compose and admission share the same pinned schema generation.
Composition proposes a predicate sense and cites findings or source text.
Admission checks applicable kinds, role shapes and entity bindings against
that schema. A compatible declared predicate retains both the declared role
name and its structural slot. A sense that cannot bind to a declaration stays
open with its supported fillers and source citation. See
[fallback and projections](./06_system_schema.md#4-fallback-and-projections).

### 3a. User-declared kinds

```rust
pub struct KindDef {
    pub name: String,                  // local name; qname is {namespace}:{name}
    pub cardinality: KindCardinalityAst,
    pub temporal: TemporalModelAst,
    pub object: Vec<ObjectKindAst>,    // empty = any
    pub polarity: bool,
    pub hint: Option<String>,          // classifier hint
}

pub enum KindCardinalityAst { Single, Set }
pub enum TemporalModelAst { State, Event, None }
pub enum ObjectKindAst { Entity, Value, Time, Quantity, List }
```

These mirror `brain_core::KindCardinality`, `TemporalModel` and the object
shapes of `StatementObject`.

Declaration identity is `(kind, namespace:name)`. The AST retains local
declaration names and the reference spelling. Composition resolves references
from the declaring namespace first, then the system namespace for unqualified
references. Explicit qualifiers must name a visible declaration in one of
those namespaces. The effective snapshot uses qualified keys.

## 4. Relation types

```rust
pub struct RelationTypeDef {
    pub name: String,                  // "managed_by"
    pub from_type: String,             // entity-type name
    pub to_type: String,
    pub cardinality: CardinalityAst,
    pub symmetric: bool,
    pub hierarchy: Option<HierarchyTierAst>,
    pub properties: Vec<AttributeDecl>,
    pub description: Option<String>,
}

pub enum CardinalityAst {
    OneToOne,
    OneToMany,
    ManyToOne,
    ManyToMany,
}
```

`from_type` / `to_type` may be the special `Any` (case-sensitive)
to indicate no entity-type constraint — maps to the `0` sentinel
in `RelationTypeDefinition`. The grammar accepts either an
identifier or the literal `Any`.

## 5. Extractors

```rust
pub struct ExtractorDef {
    pub name: String,
    pub kind: ExtractorKindAst,
    pub target: ExtractorTarget,
    pub fields: Vec<ExtractorField>,   // kind-specific configuration
}

pub enum ExtractorKindAst {
    Pattern,
    Classifier,
    Llm,
}

pub enum ExtractorTarget {
    Entity { entity_type: String },
    Statement { kind: StatementKindAst },
    Relation { relation_type: String },
    EntityOrStatement,
}

pub enum ExtractorField {
    Patterns(Vec<String>),                          // pattern kind
    Model(String),                                  // classifier / llm
    FeatureExtraction(String),                      // classifier
    Prompt(String),                                 // llm
    Examples(serde_json::Value),                    // llm
    Schema(serde_json::Value),                      // llm output schema
    Cache(CacheConfig),                             // llm
    CacheTtl(DurationAst),                          // llm
    Confidence(f32),                                // pattern fixed
    ConfidenceThreshold(f32),                       // classifier / llm
    Trigger(TriggerExpr),
    CostBudget(CostExpr),                           // llm — declarative
    DependsOn(Vec<String>),                         // extractor names
    Resolver(ResolverConfig),                       // placeholder; see below
}

pub enum CacheConfig { Enabled, Disabled }

pub struct DurationAst { pub amount: u64, pub unit: DurationUnit }
pub enum DurationUnit { Seconds, Minutes, Hours, Days }

pub struct CostExpr {
    pub amount: f64,
    pub unit: CostUnit,
}
pub enum CostUnit { PerMemory, PerRequest, PerDay }

pub enum TriggerExpr {
    OnEncode,
    OnEncodeWhere(ConditionExpr),
    OnDemand,
    OnSchemaChange,
    Periodic { cron: String },
}

pub enum ConditionExpr {
    Atom { field: Vec<String>, op: ConditionOp, value: ConditionValue },
    Matches { field: Vec<String>, regex: String },
    And(Box<ConditionExpr>, Box<ConditionExpr>),
    Or(Box<ConditionExpr>, Box<ConditionExpr>),
}

pub enum ConditionOp { Eq, Neq, Lt, Lte, Gt, Gte, In }

pub enum ConditionValue {
    Text(String),
    Number(f64),
    Bool(bool),
    List(Vec<ConditionValue>),
}

pub struct ResolverConfig {}           // placeholder — carries no fields yet
```

The `resolver { ... }` block parses: the grammar captures its body as opaque
text up to the closing brace, and the parser produces an empty
`ResolverConfig`. Nothing downstream reads it. A schema may therefore declare a
resolver block without effect; the resolver's real knobs live in
`[extractors.resolver]` configuration, not in the DSL.

The `ExtractorField` flat-enum shape makes the AST easy to
serialise and validate. The order in which fields appear in the
source DSL is preserved in the `Vec<ExtractorField>`; the validator
normalises (e.g., rejects duplicate `model:` declarations).

### 5a. `CostBudget` is declarative

`CostBudget` is a full citizen of the AST — parsed, rendered back to
DSL text, and duplicate-checked like every other field — but nothing
downstream acts on the figure it carries. The materializer reads the
field and logs that an extractor declaring one does not get a ceiling:
*"extractor declares cost_budget; the field is not enforced — spend is
recorded, not capped."*

That is a decision about what Brain is, not an unfinished feature. A
per-call gate has to refuse a model call on an *estimate* of what it
will cost, and refusing a call is rationing a key that belongs to the
tenant, not to Brain. Under BYOK that is not Brain's to do. So the
spend is **recorded** instead: `cost_micro_usd` on the extraction's row
in the audit table for the extractor tiers, and the `llm_spend` ledger
keyed `(namespace, stage)` for the model-backed stages that write no
audit row. A declared budget is therefore documentation of intent that
an operator can reconcile against those records.

The `cost_budget_ms` in the query planner is an unrelated knob with the
same first word: a latency estimate for one query, which *is* enforced
— over it, the planner refuses the plan with `PlanError::QueryTooExpensive`
([12.03](../12_query_optimizer/03_cost_estimation.md)), which reaches the
client as `InvalidArgument` (0x0040). It budgets milliseconds of Brain's own
CPU, not a tenant's money.

## 6. Wire and storage

Native uploads carry DSL text in `schema_document`. A read of a declared
overlay renders its typed declarations as DSL. The exact-space declaration
store and schema WAL retain the typed overlay, including detector groups and
predicate metadata. Registry rows provide IDs and projections. Vocabulary
membership comes from the active declarations ([activation](./05_versioning.md)).

## 7. Field-order semantics

For `ExtractorField` and `AttributeDecl`, source order matters in
exactly one place: validation diagnostics quote the line a problem
appears on. Storage-side reads + writes don't depend on order.

Canonical rendering sorts unordered declaration sets and predicate alternatives.
Detector labels, predicate roles and inverse mappings retain their order across
a parse → render → parse round-trip. See
[canonical identity](./05_versioning.md#3-effective-schema-identity).

## 8. Tests

The AST module's own test is a serde round-trip over a full document — one
namespace carrying an entity type with a `required unique indexed` attribute,
two predicates, a relation type and a pattern extractor — asserting
`Schema -> JSON -> Schema` is an identity and that the item count survives.
The `schema_declarations` target covers shared parse/render/parse behavior and checks
that typed role mappings survive the DSL round-trip and that dangling references
fail validation.
