//! Schema-DSL AST — value-typed.
//!
//! Consumed by the parser, validator, persistence, and client-side
//! schema building. One source of truth for the in-memory shape of a
//! schema document.
//!
//! Flat per document — namespaces don't nest. `Schema::namespace`
//! qualifies every predicate / entity / relation declared inside.

use brain_core::nodes::StructuralSlot;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// 1. Top level.
// ---------------------------------------------------------------------------

/// A single schema document — one namespace, a flat list of items.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Schema {
    pub namespace: String,
    pub items: Vec<SchemaItem>,
    /// Original DSL source text, when uploaded via the text form of
    /// `SCHEMA_UPLOAD`. Programmatic `SchemaBuilder` uploads omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SchemaItem {
    EntityType(EntityTypeDef),
    DetectionLabelGroup(DetectionLabelGroup),
    Predicate(PredicateDef),
    RelationType(RelationTypeDef),
    Extractor(ExtractorDef),
    /// A user-declared statement kind defines cardinality, time and polarity.
    Kind(KindDef),
}

// ---------------------------------------------------------------------------
// 2. Entity types.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EntityTypeDef {
    pub name: String,
    pub gliner_label: Option<String>,
    #[serde(default)]
    pub attributes: Vec<AttributeDecl>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectionLabelGroup {
    pub name: String,
    pub kind: LabelGroupKind,
    pub labels: Vec<DetectionLabelDef>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectionLabelDef {
    pub key: String,
    pub prompt: String,
    pub entity_type: Option<String>,
    /// The label names an agent: a referent that acts and holds. An entity
    /// recorded under this label's key is an agent to every rule the schema
    /// declares over agents.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub agent: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LabelGroupKind {
    Entity,
    TimeExpression,
    Quantity,
    ActionState,
    Qualifier,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributeDecl {
    pub name: String,
    pub attr_type: AttrType,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub unique: bool,
    #[serde(default)]
    pub indexed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<LiteralValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttrType {
    Text,
    Number,
    Bool,
    /// YYYY-MM-DD logical date.
    Date,
    /// Unix nanoseconds.
    Timestamp,
    Enum {
        variants: Vec<String>,
    },
    Ref {
        target: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LiteralValue {
    Text(String),
    Number(f64),
    Bool(bool),
    Date(String),
    Timestamp(u64),
    Null,
}

// ---------------------------------------------------------------------------
// 3. Predicates.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredicateDef {
    /// Local name; the qname is `{schema.namespace}:{name}`.
    pub name: String,
    pub kind: StatementKindAst,
    /// An omitted subject admits any declared entity type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<SubjectTypeDecl>,
    pub object: ObjectTypeDecl,
    /// Empty means the compact two-role subject/object shape.
    pub roles: Vec<PredicateRoleDef>,
    pub aliases: Vec<String>,
    pub inverse: Option<PredicateInverseDef>,
    pub relation: Option<PredicateRelationDef>,
    /// Empty derives the applicable fact type from `kind`.
    pub fact_types: Vec<FactTypeAst>,
    /// Explicit per-predicate supersession flag. When set, a new
    /// statement with the same `(subject, predicate)` tombstones the
    /// prior active one; when unset, observations accumulate. `None`
    /// defers to the kind-derived default (Preference → true; Fact,
    /// Event, Any → false) — declared predicates inherit kind's
    /// natural semantics unless the schema author overrides them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stateful: Option<bool>,
    /// The predicate's value legitimately changes over time, so a later
    /// `valid_from` supersedes the earlier claim rather than contesting it.
    ///
    /// Defaults to `false`, and the default is not derived from any other
    /// field: an undeclared predicate yields a contested conflict, never a
    /// silent adoption of whichever claim arrived last. `stateful` is a
    /// different question — it decides whether a new claim retires the prior
    /// one on write — and a stateful predicate whose value cannot change
    /// ("was born in") must stay non-volatile.
    #[serde(default)]
    pub volatile: bool,
    /// An object whose recorded kind names an agent is held only by a
    /// subject whose recorded kind names an agent: a claim whose subject is
    /// recorded as a non-agent kind and whose object as an agent kind violates
    /// the predicate's range. A subject or object with no recorded kind never
    /// violates it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub agent_holder: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Explicit time-to-live for statements of this predicate. When set, a
    /// statement older than this (measured per kind from `event_at` for
    /// Events, `valid_from` for Facts/Preferences) is soft-tombstoned by the
    /// reclaim worker, then hard-reclaimed on the standard tombstone grace.
    /// `None` (the default) keeps statements indefinitely — subject only to
    /// confidence decay, supersession, and explicit FORGET/RETRACT. Distinct
    /// from decay, which dims confidence but never removes a row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<DurationAst>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateRoleDef {
    pub name: String,
    pub multiplicity: RoleMultiplicity,
    pub shape: RoleValueShape,
    /// An unbound role specializes no structural slot.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "optional_structural_slot"
    )]
    pub slot: Option<StructuralSlot>,
    /// The declared role quantified by a binding to the quantity slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantity_of: Option<String>,
}

const STRUCTURAL_SLOT_NAMES: &[(StructuralSlot, &str)] = &[
    (StructuralSlot::Subject, "subject"),
    (StructuralSlot::Object, "object"),
    (StructuralSlot::Recipient, "recipient"),
    (StructuralSlot::Participant, "participant"),
    (StructuralSlot::Content, "content"),
    (StructuralSlot::Origin, "origin"),
    (StructuralSlot::Destination, "destination"),
    (StructuralSlot::Qualifiers, "qualifiers"),
    (StructuralSlot::About, "about"),
    (StructuralSlot::Location, "location"),
    (StructuralSlot::Time, "time"),
    (StructuralSlot::Reason, "reason"),
    (StructuralSlot::Manner, "manner"),
    (StructuralSlot::Condition, "condition"),
    (StructuralSlot::Quantity, "quantity"),
];

pub fn structural_slot_name(slot: StructuralSlot) -> &'static str {
    STRUCTURAL_SLOT_NAMES
        .iter()
        .find_map(|&(value, name)| (value == slot).then_some(name))
        .expect("every structural slot has a DSL name")
}

pub fn structural_slot_from_name(name: &str) -> Option<StructuralSlot> {
    STRUCTURAL_SLOT_NAMES
        .iter()
        .find_map(|&(slot, token)| (token == name).then_some(slot))
}

mod optional_structural_slot {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

    use super::{structural_slot_from_name, structural_slot_name, StructuralSlot};

    pub fn serialize<S: Serializer>(
        slot: &Option<StructuralSlot>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        slot.map(structural_slot_name).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<StructuralSlot>, D::Error> {
        Option::<String>::deserialize(deserializer)?
            .map(|name| {
                structural_slot_from_name(&name)
                    .ok_or_else(|| D::Error::custom(format!("unknown structural slot {name:?}")))
            })
            .transpose()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoleMultiplicity {
    Required,
    Optional,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoleValueShape {
    Entity(String),
    Scalar(AttrType),
    Quantity,
    Union(Vec<RoleValueShape>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateInverseDef {
    pub predicate: String,
    /// Target role names in this predicate's canonical role order.
    pub roles: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateRelationDef {
    pub relation_type: String,
    pub from_role: String,
    pub to_role: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FactTypeAst {
    Event,
    State,
    Preference,
    Attribute,
    Relationship,
    Rule,
}

impl PredicateDef {
    #[must_use]
    pub fn resolved_fact_types(&self) -> &[FactTypeAst] {
        if self.fact_types.is_empty() {
            self.kind.default_fact_types()
        } else {
            &self.fact_types
        }
    }

    /// Resolve the `stateful` flag against its kind-derived default.
    /// Only the single-valued kinds (Attribute, Directive) default to
    /// stateful — a newer value supersedes the prior one. Fact, Event and
    /// Preference default to cumulative (one can like many things), so a
    /// single-valued preference such as "the framework to use" must declare
    /// `stateful: true` to supersede. `Any` is treated as Fact-like.
    #[must_use]
    pub fn resolved_stateful(&self) -> bool {
        self.stateful.unwrap_or(match self.kind {
            // Single-valued kinds supersede; set/append kinds accumulate.
            StatementKindAst::Attribute | StatementKindAst::Directive => true,
            StatementKindAst::Fact
            | StatementKindAst::Preference
            | StatementKindAst::Event
            | StatementKindAst::Relation
            | StatementKindAst::Any => false,
        })
    }
}

/// The built-in statement kinds, as named in the DSL. Mirrors
/// `brain_core::StatementKind` (minus `Custom`, which is named via a
/// `kind {}` declaration rather than this enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StatementKindAst {
    Fact,
    Preference,
    Event,
    Attribute,
    Relation,
    Directive,
    Any,
}

impl StatementKindAst {
    fn default_fact_types(self) -> &'static [FactTypeAst] {
        match self {
            Self::Fact => &[FactTypeAst::State],
            Self::Preference => &[FactTypeAst::Preference],
            Self::Event => &[FactTypeAst::Event],
            Self::Attribute => &[FactTypeAst::Attribute],
            Self::Relation => &[FactTypeAst::Relationship],
            Self::Directive => &[FactTypeAst::Rule],
            Self::Any => &[
                FactTypeAst::Event,
                FactTypeAst::State,
                FactTypeAst::Preference,
                FactTypeAst::Attribute,
                FactTypeAst::Relationship,
                FactTypeAst::Rule,
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. User-declared kinds (the expansion lever).
// ---------------------------------------------------------------------------

/// A user-declared statement kind. Carries the behavioral semantics the
/// storage + read layers need (cardinality / temporal / polarity) plus a
/// natural-language `hint` the extractor's kind classifier uses to decide
/// when a fact belongs to this kind.
///
/// ```text
/// kind investment {
///     cardinality: set
///     temporal:    event
///     object:      [entity, quantity]
///     polarity:    false
///     hint: "an entity funded/invested in another, with an amount"
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KindDef {
    /// Local name; the qname is `{schema.namespace}:{name}`.
    pub name: String,
    pub cardinality: KindCardinalityAst,
    pub temporal: TemporalModelAst,
    /// Object kinds this kind accepts (empty = any).
    #[serde(default)]
    pub object: Vec<ObjectKindAst>,
    #[serde(default)]
    pub polarity: bool,
    /// Classifier hint — what facts belong to this kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// How many current values a `(subject, predicate)` pair may hold under a
/// kind. Mirrors `brain_core::KindCardinality`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KindCardinalityAst {
    Single,
    Set,
}

/// How a kind relates to time. Mirrors `brain_core::TemporalModel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalModelAst {
    State,
    Event,
    None,
}

/// The object shape a kind accepts. Maps onto `StatementObject`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ObjectKindAst {
    Entity,
    Value,
    Time,
    Quantity,
    List,
}

/// The declared subject domain of a predicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SubjectTypeDecl {
    /// `subject: Entity<Builder>` — only entities of that type.
    Entity { entity_type: String },
    /// `subject: Any` — the explicit spelling of the default.
    Any,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ObjectTypeDecl {
    Value {
        value_type: AttrType,
    },
    Entity {
        entity_type: String,
    },
    Memory,
    Statement,
    /// Surface form `Any`. Stored as `Value<Text>` at the storage layer.
    Any,
}

// ---------------------------------------------------------------------------
// 4. Relation types.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationTypeDef {
    pub name: String,
    /// Source entity type name, or the literal `Any` sentinel.
    pub from_type: String,
    /// Target entity type name, or the literal `Any` sentinel.
    pub to_type: String,
    pub cardinality: CardinalityAst,
    #[serde(default)]
    pub symmetric: bool,
    /// Declares this relation type a refinement hierarchy, at the trust tier
    /// the declaration carries. An edge `A → B` of a hierarchy type means A is
    /// finer than B, and that is what the refinement walk reads.
    ///
    /// `None` means the type is an ordinary edge and refines nothing. A
    /// declared tier below `Asserted` is refused: a hierarchy edge changes how
    /// truth resolves for the whole namespace, so an end user's observation
    /// must not be able to alter contradiction semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hierarchy: Option<HierarchyTierAst>,
    #[serde(default)]
    pub properties: Vec<AttributeDecl>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The trust tier a hierarchy declaration is made at, as named in the DSL.
/// Mirrors `brain_core::TrustTier`; only `Asserted` and `Curated` are legal
/// on a hierarchy, and the lower two exist so the refusal can name the tier
/// the author wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HierarchyTierAst {
    Reported,
    Observed,
    Asserted,
    Curated,
}

impl HierarchyTierAst {
    /// Whether this tier may declare a hierarchy. Only `Asserted` and
    /// `Curated` may.
    #[must_use]
    pub fn admits_hierarchy(self) -> bool {
        matches!(self, Self::Asserted | Self::Curated)
    }

    /// The DSL spelling, for rendering and for error messages.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reported => "reported",
            Self::Observed => "observed",
            Self::Asserted => "asserted",
            Self::Curated => "curated",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CardinalityAst {
    OneToOne,
    OneToMany,
    ManyToOne,
    ManyToMany,
}

// ---------------------------------------------------------------------------
// 5. Extractors.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractorDef {
    pub name: String,
    pub kind: ExtractorKindAst,
    pub target: ExtractorTarget,
    /// Source-order-preserved configuration fields. The validator
    /// rejects duplicates (e.g., two `Model` entries) and reports
    /// the source line for diagnostics.
    #[serde(default)]
    pub fields: Vec<ExtractorField>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExtractorKindAst {
    Pattern,
    Classifier,
    Llm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExtractorTarget {
    Entity { entity_type: String },
    Statement { kind: StatementKindAst },
    Relation { relation_type: String },
    EntityOrStatement,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExtractorField {
    /// Pattern extractor: list of regex patterns.
    Patterns(Vec<String>),
    /// Classifier / LLM extractor: model identifier.
    Model(String),
    /// Classifier extractor: feature-extraction spec.
    FeatureExtraction(String),
    /// LLM extractor: prompt body.
    Prompt(String),
    /// LLM extractor: few-shot examples (free-form JSON).
    Examples(serde_json::Value),
    /// LLM extractor: structured-output JSON schema.
    Schema(serde_json::Value),
    /// LLM extractor: cache on/off.
    Cache(CacheConfig),
    /// LLM extractor: cache TTL.
    CacheTtl(DurationAst),
    /// Pattern extractor: fixed confidence per match.
    Confidence(f32),
    /// Classifier / LLM extractor: minimum confidence to emit.
    ConfidenceThreshold(f32),
    /// When the extractor runs.
    Trigger(TriggerExpr),
    /// LLM extractor: spend budget.
    CostBudget(CostExpr),
    /// Names of upstream extractors this one depends on.
    DependsOn(Vec<String>),
    /// Resolver configuration (placeholder; to be filled in).
    Resolver(ResolverConfig),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheConfig {
    Enabled,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DurationAst {
    pub amount: u64,
    pub unit: DurationUnit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DurationUnit {
    Seconds,
    Minutes,
    Hours,
    Days,
}

impl DurationAst {
    /// Total seconds this duration represents (saturating).
    #[must_use]
    pub fn to_seconds(self) -> u64 {
        let mult = match self.unit {
            DurationUnit::Seconds => 1,
            DurationUnit::Minutes => 60,
            DurationUnit::Hours => 3_600,
            DurationUnit::Days => 86_400,
        };
        self.amount.saturating_mul(mult)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostExpr {
    pub amount: f64,
    pub unit: CostUnit,
}

// The `Per` prefix is intrinsic — these are rates ("per memory", "per request",
// "per day") matching the DSL grammar verbatim; renaming to `Memory`/`Request`/
// `Day` would change the meaning (a `Day` is a span, not a rate).
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CostUnit {
    PerMemory,
    PerRequest,
    PerDay,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TriggerExpr {
    OnEncode,
    OnEncodeWhere(ConditionExpr),
    OnDemand,
    OnSchemaChange,
    Periodic { cron: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConditionExpr {
    Atom {
        /// Dotted field path, e.g. `["entity", "type"]`.
        field: Vec<String>,
        op: ConditionOp,
        value: ConditionValue,
    },
    Matches {
        field: Vec<String>,
        regex: String,
    },
    And(Box<ConditionExpr>, Box<ConditionExpr>),
    Or(Box<ConditionExpr>, Box<ConditionExpr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConditionOp {
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    In,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConditionValue {
    Text(String),
    Number(f64),
    Bool(bool),
    List(Vec<ConditionValue>),
}

/// Placeholder for resolver config — to be populated later.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ResolverConfig {}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_full_document_round_trip() {
        let schema = Schema {
            namespace: "acme".into(),
            source: None,
            items: vec![
                SchemaItem::EntityType(EntityTypeDef {
                    gliner_label: None,
                    name: "Person".into(),
                    attributes: vec![AttributeDecl {
                        name: "email".into(),
                        attr_type: AttrType::Text,
                        required: true,
                        unique: true,
                        indexed: true,
                        default: None,
                    }],
                }),
                SchemaItem::Predicate(PredicateDef {
                    roles: Vec::new(),
                    aliases: Vec::new(),
                    inverse: None,
                    relation: None,
                    fact_types: Vec::new(),
                    subject: None,
                    name: "role".into(),
                    kind: StatementKindAst::Fact,
                    object: ObjectTypeDecl::Value {
                        value_type: AttrType::Text,
                    },
                    stateful: None,
                    volatile: false,
                    agent_holder: false,
                    description: None,
                    retention: None,
                }),
                SchemaItem::Predicate(PredicateDef {
                    roles: Vec::new(),
                    aliases: Vec::new(),
                    inverse: None,
                    relation: None,
                    fact_types: Vec::new(),
                    subject: None,
                    name: "prefers".into(),
                    kind: StatementKindAst::Preference,
                    object: ObjectTypeDecl::Value {
                        value_type: AttrType::Text,
                    },
                    stateful: None,
                    volatile: false,
                    agent_holder: false,
                    description: None,
                    retention: None,
                }),
                SchemaItem::RelationType(RelationTypeDef {
                    name: "managed_by".into(),
                    from_type: "Person".into(),
                    to_type: "Person".into(),
                    cardinality: CardinalityAst::ManyToOne,
                    symmetric: false,
                    hierarchy: None,
                    properties: vec![],
                    description: None,
                }),
                SchemaItem::Extractor(ExtractorDef {
                    name: "person_mentions".into(),
                    kind: ExtractorKindAst::Pattern,
                    target: ExtractorTarget::Entity {
                        entity_type: "Person".into(),
                    },
                    fields: vec![
                        ExtractorField::Patterns(vec![r"\b[A-Z][a-z]+\b".into()]),
                        ExtractorField::Confidence(0.7),
                    ],
                }),
            ],
        };
        let json_text = serde_json::to_string(&schema).unwrap();
        let back: Schema = serde_json::from_str(&json_text).unwrap();
        assert_eq!(schema, back);
        assert_eq!(back.items.len(), 5);
    }
}
