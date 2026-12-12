//! Static schema validator.
//!
//! Pure function — no I/O, no async. Accumulates all errors before
//! returning. The `ValidatedSchema` newtype proves the schema
//! cleared the validator; the only constructor is [`validate`], so
//! downstream storage code that takes `&ValidatedSchema` cannot be
//! handed a raw `Schema`.
//!
//! Migration-time compatibility checks are out of scope for v1.

use std::collections::HashMap;

use brain_core::{validate_namespace_name, NAMESPACE_NAME_MAX_LEN};

use crate::schema::ast::{
    AttrType, AttributeDecl, CardinalityAst, ExtractorDef, ExtractorField, ExtractorKindAst,
    ExtractorTarget, KindDef, LiteralValue, ObjectTypeDecl, PredicateDef, RelationTypeDef, Schema,
    SchemaItem, StatementKindAst, SubjectTypeDecl,
};

// ---------------------------------------------------------------------------
// Surface types.
// ---------------------------------------------------------------------------

/// Schema that has cleared the validator. Storage / wire code that
/// accepts only validated schemas takes `&ValidatedSchema`. The only
/// constructor is [`validate`].
#[derive(Debug, Clone)]
pub struct ValidatedSchema(Schema);

impl ValidatedSchema {
    pub fn as_schema(&self) -> &Schema {
        &self.0
    }

    pub fn into_schema(self) -> Schema {
        self.0
    }
}

pub type ValidationErrors = Vec<ValidationError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub code: ValidationErrorCode,
    pub message: String,
    pub source_span: Option<SourceSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSpan {
    pub line: u32,
    pub column: u32,
    pub length: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
}

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

const RESERVED_NAMESPACE: &str = "brain";
const ATTRIBUTE_NAME_MAX_LEN: usize = 64;
/// Maximum number of Unicode code points in a declared schema name.
pub const SCHEMA_NAME_MAX_LEN: usize = 64;
const ANY_TYPE_LITERAL: &str = "Any";

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

/// Type names that are already declared *outside* the document being
/// validated, and which its references may therefore resolve against.
///
/// SCHEMA_UPLOAD is additive — it merges into the namespace's active schema
/// rather than standing alone — so a document may legitimately name a type an
/// earlier upload (or the system `brain` schema) declared. Validating the
/// document in isolation rejected exactly that, which is why an incremental
/// document failed with "is not a declared entity_type" for a type the server
/// demonstrably had, `Person` included. Callers that validate a standalone
/// document pass [`DeclaredContext::default`] and get the old behaviour.
#[derive(Debug, Default, Clone)]
pub struct DeclaredContext {
    /// Entity-type names already declared for the target namespace.
    pub entity_types: Vec<String>,
    /// Relation-type names already declared for the target namespace.
    pub relation_types: Vec<String>,
}

/// Validate a schema. Returns all errors at once; an `Err` always
/// carries at least one element. Successful validation produces a
/// `ValidatedSchema` carrying the input.
pub fn validate(schema: &Schema) -> Result<ValidatedSchema, ValidationErrors> {
    validate_with(schema, &DeclaredContext::default())
}

/// [`validate`], resolving type references against `ctx` in addition to the
/// document's own declarations. Every other check stays document-local, so
/// errors still point at the uploaded text.
pub fn validate_with(
    schema: &Schema,
    ctx: &DeclaredContext,
) -> Result<ValidatedSchema, ValidationErrors> {
    validate_inner(schema, ValidatorMode::User, ctx)
}

/// Validate the **system schema** — same rules as [`validate`]
/// except `namespace = "brain"` is allowed (it's the reserved
/// namespace for the substrate's own built-in types).
///
/// Restricted to the substrate's seed path (`brain-metadata`'s
/// `system_schema` module). User uploads of `namespace brain`
/// must continue to be rejected by [`validate`].
pub fn validate_system_schema(schema: &Schema) -> Result<ValidatedSchema, ValidationErrors> {
    validate_inner(schema, ValidatorMode::System, &DeclaredContext::default())
}

#[derive(Clone, Copy)]
enum ValidatorMode {
    User,
    System,
}

fn validate_inner(
    schema: &Schema,
    mode: ValidatorMode,
    ctx: &DeclaredContext,
) -> Result<ValidatedSchema, ValidationErrors> {
    let mut errors: ValidationErrors = Vec::new();

    check_namespace(schema, &mut errors, mode);
    check_duplicates(schema, &mut errors);

    // A reference resolves against this document's declarations plus anything
    // the namespace already has (see [`DeclaredContext`]).
    let entity_names: Vec<&str> = collect_entity_names(schema)
        .into_iter()
        .chain(ctx.entity_types.iter().map(String::as_str))
        .collect();
    let relation_names: Vec<&str> = collect_relation_names(schema)
        .into_iter()
        .chain(ctx.relation_types.iter().map(String::as_str))
        .collect();

    for item in &schema.items {
        match item {
            SchemaItem::EntityType(e) => check_entity_attributes(e, &mut errors),
            SchemaItem::Predicate(p) => {
                check_predicate(p, &entity_names, &mut errors);
            }
            SchemaItem::RelationType(r) => {
                check_relation(r, &entity_names, &mut errors);
            }
            SchemaItem::Extractor(x) => {
                check_extractor(x, &entity_names, &relation_names, &mut errors);
            }
            SchemaItem::Kind(k) => check_kind(k, &mut errors),
        }
    }

    if errors.is_empty() {
        Ok(ValidatedSchema(schema.clone()))
    } else {
        Err(errors)
    }
}

// ---------------------------------------------------------------------------
// Namespace.
// ---------------------------------------------------------------------------

/// Run only the `namespace` declaration's own checks.
///
/// A caller that must bind a request to its tenant *before* validating the
/// rest of the document (because the rest now consults persisted state for
/// that namespace) still needs a reserved or malformed namespace to surface as
/// a validation error rather than an authorization failure — `namespace brain`
/// is a mistake in the document, not an attempt to write someone else's
/// schema.
pub fn validate_namespace(schema: &Schema) -> Result<(), ValidationErrors> {
    let mut errors: ValidationErrors = Vec::new();
    check_namespace(schema, &mut errors, ValidatorMode::User);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn check_namespace(schema: &Schema, errors: &mut ValidationErrors, mode: ValidatorMode) {
    if schema.namespace.is_empty() {
        errors.push(ValidationError {
            code: ValidationErrorCode::NamespaceMissing,
            message: "schema must declare a `namespace`".into(),
            source_span: None,
        });
        return;
    }
    if schema.namespace == RESERVED_NAMESPACE && matches!(mode, ValidatorMode::User) {
        errors.push(ValidationError {
            code: ValidationErrorCode::NamespaceInvalidIdentifier,
            message: format!(
                "namespace {:?} is reserved for the system schema",
                schema.namespace
            ),
            source_span: None,
        });
        return;
    }
    if validate_namespace_name(&schema.namespace).is_err() {
        errors.push(ValidationError {
            code: ValidationErrorCode::NamespaceInvalidIdentifier,
            message: format!(
                "namespace must match `[a-z0-9][a-z0-9_-]*` and be at most {NAMESPACE_NAME_MAX_LEN} bytes"
            ),
            source_span: None,
        });
    }
}

fn is_lower_snake_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

// ---------------------------------------------------------------------------
// Duplicate definitions.
// ---------------------------------------------------------------------------

fn check_duplicates(schema: &Schema, errors: &mut ValidationErrors) {
    let mut entities: HashMap<&str, usize> = HashMap::new();
    let mut predicates: HashMap<&str, usize> = HashMap::new();
    let mut relations: HashMap<&str, usize> = HashMap::new();
    let mut extractors: HashMap<&str, usize> = HashMap::new();
    let mut kinds: HashMap<&str, usize> = HashMap::new();

    for item in &schema.items {
        match item {
            SchemaItem::EntityType(e) => {
                if let Some(_prev) = entities.insert(e.name.as_str(), 0) {
                    errors.push(ValidationError {
                        code: ValidationErrorCode::DuplicateDefinition,
                        message: format!("duplicate entity_type {:?}", e.name),
                        source_span: None,
                    });
                }
            }
            SchemaItem::Predicate(p) => {
                if predicates.insert(p.name.as_str(), 0).is_some() {
                    errors.push(ValidationError {
                        code: ValidationErrorCode::DuplicateDefinition,
                        message: format!("duplicate predicate {:?}", p.name),
                        source_span: None,
                    });
                }
            }
            SchemaItem::RelationType(r) => {
                if relations.insert(r.name.as_str(), 0).is_some() {
                    errors.push(ValidationError {
                        code: ValidationErrorCode::DuplicateDefinition,
                        message: format!("duplicate relation_type {:?}", r.name),
                        source_span: None,
                    });
                }
            }
            SchemaItem::Extractor(x) => {
                if extractors.insert(x.name.as_str(), 0).is_some() {
                    errors.push(ValidationError {
                        code: ValidationErrorCode::DuplicateDefinition,
                        message: format!("duplicate extractor {:?}", x.name),
                        source_span: None,
                    });
                }
            }
            SchemaItem::Kind(k) => {
                if kinds.insert(k.name.as_str(), 0).is_some() {
                    errors.push(ValidationError {
                        code: ValidationErrorCode::DuplicateDefinition,
                        message: format!("duplicate kind {:?}", k.name),
                        source_span: None,
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn collect_entity_names(schema: &Schema) -> Vec<&str> {
    schema
        .items
        .iter()
        .filter_map(|i| match i {
            SchemaItem::EntityType(e) => Some(e.name.as_str()),
            _ => None,
        })
        .collect()
}

fn collect_relation_names(schema: &Schema) -> Vec<&str> {
    schema
        .items
        .iter()
        .filter_map(|i| match i {
            SchemaItem::RelationType(r) => Some(r.name.as_str()),
            _ => None,
        })
        .collect()
}

fn resolves_to_entity(name: &str, entity_names: &[&str]) -> bool {
    name == ANY_TYPE_LITERAL || entity_names.contains(&name)
}

#[derive(Debug, thiserror::Error)]
pub enum InvalidSchemaName {
    #[error("must not be empty")]
    Empty,
    #[error("must contain at most {SCHEMA_NAME_MAX_LEN} characters")]
    TooLong,
    #[error("must not contain ':', whitespace, or control characters")]
    PredicateSeparator,
    #[error("must start with a letter or digit")]
    PredicateStart,
    #[error("may contain only letters, digits, '_', or '-'")]
    PredicateCharacter,
    #[error("must start with [a-z]")]
    RelationTypeStart,
    #[error("must match [a-z][a-z0-9_]*")]
    RelationTypeCharacter,
}

/// Require a non-empty schema name of at most [`SCHEMA_NAME_MAX_LEN`] Unicode code points.
pub fn validate_schema_name(name: &str) -> Result<(), InvalidSchemaName> {
    if name.is_empty() {
        return Err(InvalidSchemaName::Empty);
    }
    if name.chars().count() > SCHEMA_NAME_MAX_LEN {
        return Err(InvalidSchemaName::TooLong);
    }
    Ok(())
}

/// Require a predicate name to start with a Unicode alphanumeric character
/// and continue with Unicode alphanumerics, underscores, or hyphens.
pub fn validate_predicate_name(name: &str) -> Result<(), InvalidSchemaName> {
    validate_schema_name(name)?;
    for (index, c) in name.chars().enumerate() {
        if c == ':' || c.is_whitespace() || c.is_control() {
            return Err(InvalidSchemaName::PredicateSeparator);
        }
        if !c.is_alphanumeric() {
            if index == 0 {
                return Err(InvalidSchemaName::PredicateStart);
            }
            if c != '_' && c != '-' {
                return Err(InvalidSchemaName::PredicateCharacter);
            }
        }
    }
    Ok(())
}

/// Require a relation type name to match `[a-z][a-z0-9_]*`.
pub fn validate_relation_type_name(name: &str) -> Result<(), InvalidSchemaName> {
    validate_schema_name(name)?;
    if !name.as_bytes()[0].is_ascii_lowercase() {
        return Err(InvalidSchemaName::RelationTypeStart);
    }
    if !is_lower_snake_ident(name) {
        return Err(InvalidSchemaName::RelationTypeCharacter);
    }
    Ok(())
}

fn check_type_name(
    name: &str,
    item_label: &str,
    validation: Result<(), InvalidSchemaName>,
    errors: &mut ValidationErrors,
) {
    if let Err(err) = validation {
        let code = if matches!(err, InvalidSchemaName::TooLong) {
            ValidationErrorCode::NameTooLong
        } else {
            ValidationErrorCode::NameInvalidIdentifier
        };
        errors.push(ValidationError {
            code,
            message: format!("{item_label} name {name:?} {err}"),
            source_span: None,
        });
    }
}

// ---------------------------------------------------------------------------
// Entity attributes.
// ---------------------------------------------------------------------------

fn check_entity_attributes(
    entity: &crate::schema::ast::EntityTypeDef,
    errors: &mut ValidationErrors,
) {
    check_type_name(
        &entity.name,
        "entity_type",
        validate_schema_name(&entity.name),
        errors,
    );
    for attr in &entity.attributes {
        check_attribute_decl(attr, &entity.name, errors);
    }
}

fn check_attribute_decl(attr: &AttributeDecl, owner_label: &str, errors: &mut ValidationErrors) {
    // Name.
    if !is_lower_snake_ident(&attr.name) {
        errors.push(ValidationError {
            code: ValidationErrorCode::NameInvalidIdentifier,
            message: format!(
                "{owner_label}.{}: attribute name must match `[a-z][a-z0-9_]*`",
                attr.name
            ),
            source_span: None,
        });
    } else if attr.name.len() > ATTRIBUTE_NAME_MAX_LEN {
        errors.push(ValidationError {
            code: ValidationErrorCode::NameTooLong,
            message: format!(
                "{owner_label}.{}: attribute name exceeds {ATTRIBUTE_NAME_MAX_LEN} bytes",
                attr.name
            ),
            source_span: None,
        });
    }

    // `unique` not allowed on Ref<...>.
    if attr.unique && matches!(attr.attr_type, AttrType::Ref { .. }) {
        errors.push(ValidationError {
            code: ValidationErrorCode::AttributeUniqueOnRefType,
            message: format!(
                "{owner_label}.{}: `unique` is not allowed on `ref<>` attributes — use a relation type instead",
                attr.name
            ),
            source_span: None,
        });
    }

    // `default` literal must match `attr_type`.
    if let Some(default) = &attr.default {
        if !default_matches_attr_type(default, &attr.attr_type) {
            errors.push(ValidationError {
                code: ValidationErrorCode::DefaultIncompatibleWithType,
                message: format!(
                    "{owner_label}.{}: default value {:?} is incompatible with attribute type",
                    attr.name, default
                ),
                source_span: None,
            });
        }
    }
}

fn default_matches_attr_type(default: &LiteralValue, attr: &AttrType) -> bool {
    match (default, attr) {
        (LiteralValue::Null, _) => true,
        (LiteralValue::Text(_), AttrType::Text) => true,
        (LiteralValue::Text(_), AttrType::Date) => true, // ISO date as text.
        (LiteralValue::Text(s), AttrType::Enum { variants }) => variants.iter().any(|v| v == s),
        (LiteralValue::Text(_), AttrType::Ref { .. }) => true,
        (LiteralValue::Number(_), AttrType::Number) => true,
        (LiteralValue::Number(_), AttrType::Timestamp) => true,
        (LiteralValue::Bool(_), AttrType::Bool) => true,
        (LiteralValue::Date(_), AttrType::Date) => true,
        (LiteralValue::Date(_), AttrType::Text) => true,
        (LiteralValue::Timestamp(_), AttrType::Timestamp) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Predicate.
// ---------------------------------------------------------------------------

fn check_predicate(pred: &PredicateDef, entity_names: &[&str], errors: &mut ValidationErrors) {
    check_type_name(
        &pred.name,
        "predicate",
        validate_predicate_name(&pred.name),
        errors,
    );

    // Type ref resolution for Entity<...>.
    if let ObjectTypeDecl::Entity { entity_type } = &pred.object {
        if !resolves_to_entity(entity_type, entity_names) {
            errors.push(ValidationError {
                code: ValidationErrorCode::UnresolvedTypeRef,
                message: format!(
                    "predicate {:?}: object Entity<{:?}> is not a declared entity_type",
                    pred.name, entity_type
                ),
                source_span: None,
            });
        }
    }

    // Same resolution for the subject domain. A subject naming an
    // undeclared type is the mistake this field exists to prevent, so it
    // must fail at upload rather than silently admit every subject.
    if let Some(SubjectTypeDecl::Entity { entity_type }) = &pred.subject {
        if !resolves_to_entity(entity_type, entity_names) {
            errors.push(ValidationError {
                code: ValidationErrorCode::UnresolvedTypeRef,
                message: format!(
                    "predicate {:?}: subject Entity<{:?}> is not a declared entity_type",
                    pred.name, entity_type
                ),
                source_span: None,
            });
        }
    }

    // Kind/object compatibility.
    if !predicate_kind_object_compatible(pred.kind, &pred.object) {
        errors.push(ValidationError {
            code: ValidationErrorCode::PredicateKindObjectMismatch,
            message: format!(
                "predicate {:?}: kind {:?} is incompatible with object {:?}",
                pred.name, pred.kind, pred.object
            ),
            source_span: None,
        });
    }
}

fn predicate_kind_object_compatible(kind: StatementKindAst, object: &ObjectTypeDecl) -> bool {
    match kind {
        // Fact/Attribute/Any accept any object shape.
        StatementKindAst::Fact | StatementKindAst::Attribute | StatementKindAst::Any => true,
        StatementKindAst::Preference => {
            matches!(object, ObjectTypeDecl::Value { .. } | ObjectTypeDecl::Any)
        }
        // Relations link two entities.
        StatementKindAst::Relation => {
            matches!(object, ObjectTypeDecl::Entity { .. } | ObjectTypeDecl::Any)
        }
        StatementKindAst::Event => matches!(
            object,
            ObjectTypeDecl::Value { .. } | ObjectTypeDecl::Entity { .. } | ObjectTypeDecl::Any
        ),
        // Directives carry a value (the behavioral instruction).
        StatementKindAst::Directive => {
            matches!(object, ObjectTypeDecl::Value { .. } | ObjectTypeDecl::Any)
        }
    }
}

// ---------------------------------------------------------------------------
// Kind (user-declared statement kind).
// ---------------------------------------------------------------------------

/// Names of the built-in statement kinds. A user-declared kind may not
/// reuse one (case-insensitively) — those shapes are fixed.
const BUILTIN_KIND_NAMES: [&str; 6] = [
    "fact",
    "preference",
    "event",
    "attribute",
    "relation",
    "directive",
];

fn check_kind(k: &KindDef, errors: &mut ValidationErrors) {
    if !is_lower_snake_ident(&k.name) {
        errors.push(ValidationError {
            code: ValidationErrorCode::NamespaceInvalidIdentifier,
            message: format!("kind name {:?} must match `[a-z][a-z0-9_]*`", k.name),
            source_span: None,
        });
    }
    if BUILTIN_KIND_NAMES.contains(&k.name.to_ascii_lowercase().as_str()) {
        errors.push(ValidationError {
            code: ValidationErrorCode::DuplicateDefinition,
            message: format!(
                "kind name {:?} collides with a built-in kind; pick a distinct name",
                k.name
            ),
            source_span: None,
        });
    }
}

// ---------------------------------------------------------------------------
// Relation.
// ---------------------------------------------------------------------------

fn check_relation(rel: &RelationTypeDef, entity_names: &[&str], errors: &mut ValidationErrors) {
    check_type_name(
        &rel.name,
        "relation_type",
        validate_relation_type_name(&rel.name),
        errors,
    );

    if !resolves_to_entity(&rel.from_type, entity_names) {
        errors.push(ValidationError {
            code: ValidationErrorCode::UnresolvedTypeRef,
            message: format!(
                "relation_type {:?}: from_type {:?} is not a declared entity_type",
                rel.name, rel.from_type
            ),
            source_span: None,
        });
    }
    if !resolves_to_entity(&rel.to_type, entity_names) {
        errors.push(ValidationError {
            code: ValidationErrorCode::UnresolvedTypeRef,
            message: format!(
                "relation_type {:?}: to_type {:?} is not a declared entity_type",
                rel.name, rel.to_type
            ),
            source_span: None,
        });
    }
    if rel.symmetric
        && !matches!(
            rel.cardinality,
            CardinalityAst::OneToOne | CardinalityAst::ManyToMany
        )
    {
        errors.push(ValidationError {
            code: ValidationErrorCode::RelationCardinalitySymmetricInvalid,
            message: format!(
                "relation_type {:?}: `symmetric: true` is only valid with one-to-one or many-to-many",
                rel.name
            ),
            source_span: None,
        });
    }
    // A hierarchy edge changes how truth resolves for the whole namespace, so
    // the declaration must come from a tier that is allowed to: `asserted` or
    // `curated`. An end user's observation that "Berlin is in France" must not
    // be able to alter contradiction semantics for every space in the tenant.
    if let Some(tier) = rel.hierarchy {
        if !tier.admits_hierarchy() {
            errors.push(ValidationError {
                code: ValidationErrorCode::RelationHierarchyTierTooLow,
                message: format!(
                    "relation_type {:?}: `hierarchy` requires tier asserted or curated, not {}",
                    rel.name,
                    tier.as_str()
                ),
                source_span: None,
            });
        }
    }
    for prop in &rel.properties {
        check_attribute_decl(prop, &rel.name, errors);
    }
}

// ---------------------------------------------------------------------------
// Extractor.
// ---------------------------------------------------------------------------

fn check_extractor(
    ext: &ExtractorDef,
    entity_names: &[&str],
    relation_names: &[&str],
    errors: &mut ValidationErrors,
) {
    check_type_name(
        &ext.name,
        "extractor",
        validate_schema_name(&ext.name),
        errors,
    );

    // Target ref resolution.
    match &ext.target {
        ExtractorTarget::Entity { entity_type } => {
            if !resolves_to_entity(entity_type, entity_names) {
                errors.push(ValidationError {
                    code: ValidationErrorCode::UnresolvedTypeRef,
                    message: format!(
                        "extractor {:?}: target entity {:?} is not a declared entity_type",
                        ext.name, entity_type
                    ),
                    source_span: None,
                });
            }
        }
        ExtractorTarget::Relation { relation_type } => {
            if !relation_names.iter().any(|n| *n == relation_type) {
                errors.push(ValidationError {
                    code: ValidationErrorCode::UnresolvedTypeRef,
                    message: format!(
                        "extractor {:?}: target relation {:?} is not a declared relation_type",
                        ext.name, relation_type
                    ),
                    source_span: None,
                });
            }
        }
        ExtractorTarget::Statement { .. } | ExtractorTarget::EntityOrStatement => {}
    }

    // Duplicate field detection.
    let mut counts: HashMap<u8, usize> = HashMap::new();
    for f in &ext.fields {
        *counts.entry(field_discriminant(f)).or_insert(0) += 1;
    }
    for (&disc, &n) in &counts {
        if n > 1 {
            errors.push(ValidationError {
                code: ValidationErrorCode::ExtractorDuplicateField,
                message: format!(
                    "extractor {:?}: field {} appears {} times (max once)",
                    ext.name,
                    discriminant_name(disc),
                    n
                ),
                source_span: None,
            });
        }
    }

    // Required fields per kind.
    let has_patterns = ext
        .fields
        .iter()
        .any(|f| matches!(f, ExtractorField::Patterns(p) if !p.is_empty()));
    let has_model = ext
        .fields
        .iter()
        .any(|f| matches!(f, ExtractorField::Model(_)));
    let has_prompt = ext
        .fields
        .iter()
        .any(|f| matches!(f, ExtractorField::Prompt(_)));

    match ext.kind {
        ExtractorKindAst::Pattern => {
            if !has_patterns {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorMissingRequired,
                    message: format!(
                        "extractor {:?}: `pattern` extractor requires a non-empty `patterns:` field",
                        ext.name
                    ),
                    source_span: None,
                });
            }
        }
        ExtractorKindAst::Classifier => {
            if !has_model {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorMissingRequired,
                    message: format!(
                        "extractor {:?}: `classifier` extractor requires a `model:` field",
                        ext.name
                    ),
                    source_span: None,
                });
            }
        }
        ExtractorKindAst::Llm => {
            if !has_model {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorMissingRequired,
                    message: format!(
                        "extractor {:?}: `llm` extractor requires a `model:` field",
                        ext.name
                    ),
                    source_span: None,
                });
            }
            if !has_prompt {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorMissingRequired,
                    message: format!(
                        "extractor {:?}: `llm` extractor requires a `prompt:` field",
                        ext.name
                    ),
                    source_span: None,
                });
            }
        }
    }

    // Confidence ranges.
    for f in &ext.fields {
        match f {
            ExtractorField::Confidence(c) if !(0.0..=1.0).contains(c) => {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorInvalidConfig,
                    message: format!("extractor {:?}: confidence {} not in [0, 1]", ext.name, c),
                    source_span: None,
                });
            }
            ExtractorField::ConfidenceThreshold(c) if !(0.0..=1.0).contains(c) => {
                errors.push(ValidationError {
                    code: ValidationErrorCode::ExtractorInvalidConfig,
                    message: format!(
                        "extractor {:?}: confidence_threshold {} not in [0, 1]",
                        ext.name, c
                    ),
                    source_span: None,
                });
            }
            _ => {}
        }
    }
}

fn field_discriminant(f: &ExtractorField) -> u8 {
    match f {
        ExtractorField::Patterns(_) => 0,
        ExtractorField::Model(_) => 1,
        ExtractorField::FeatureExtraction(_) => 2,
        ExtractorField::Prompt(_) => 3,
        ExtractorField::Examples(_) => 4,
        ExtractorField::Schema(_) => 5,
        ExtractorField::Cache(_) => 6,
        ExtractorField::CacheTtl(_) => 7,
        ExtractorField::Confidence(_) => 8,
        ExtractorField::ConfidenceThreshold(_) => 9,
        ExtractorField::Trigger(_) => 10,
        ExtractorField::CostBudget(_) => 11,
        ExtractorField::DependsOn(_) => 12,
        ExtractorField::Resolver(_) => 13,
    }
}

fn discriminant_name(d: u8) -> &'static str {
    match d {
        0 => "patterns",
        1 => "model",
        2 => "feature_extraction",
        3 => "prompt",
        4 => "examples",
        5 => "schema",
        6 => "cache",
        7 => "cache_ttl",
        8 => "confidence",
        9 => "confidence_threshold",
        10 => "trigger",
        11 => "cost_budget",
        12 => "depends_on",
        13 => "resolver",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------
// Unit tests (lower-level — full happy-path lives in tests/).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ast::*;

    fn base_schema() -> Schema {
        Schema {
            namespace: "acme".into(),
            source: None,
            items: vec![SchemaItem::EntityType(EntityTypeDef {
                name: "Person".into(),
                attributes: vec![],
            })],
        }
    }

    #[test]
    fn empty_namespace_fails() {
        let mut s = base_schema();
        s.namespace.clear();
        let errs = validate(&s).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| e.code == ValidationErrorCode::NamespaceMissing));
    }

    #[test]
    fn reserved_brain_namespace_rejected() {
        let mut s = base_schema();
        s.namespace = "brain".into();
        let errs = validate(&s).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| e.code == ValidationErrorCode::NamespaceInvalidIdentifier));
    }

    #[test]
    fn uppercase_namespace_rejected() {
        let mut s = base_schema();
        s.namespace = "ACME".into();
        let errs = validate(&s).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| e.code == ValidationErrorCode::NamespaceInvalidIdentifier));
    }

    #[test]
    fn predicate_kind_object_compatible_matrix() {
        for (kind, obj, ok) in &[
            (StatementKindAst::Fact, ObjectTypeDecl::Memory, true),
            (StatementKindAst::Preference, ObjectTypeDecl::Memory, false),
            (
                StatementKindAst::Preference,
                ObjectTypeDecl::Value {
                    value_type: AttrType::Text,
                },
                true,
            ),
            (StatementKindAst::Event, ObjectTypeDecl::Statement, false),
            (
                StatementKindAst::Event,
                ObjectTypeDecl::Entity {
                    entity_type: "Person".into(),
                },
                true,
            ),
        ] {
            assert_eq!(
                predicate_kind_object_compatible(*kind, obj),
                *ok,
                "matrix entry kind={kind:?} obj={obj:?}"
            );
        }
    }

    #[test]
    fn overlong_predicate_name_rejected() {
        let mut s = base_schema();
        s.items.push(SchemaItem::Predicate(PredicateDef {
            subject: None,
            name: "p".repeat(SCHEMA_NAME_MAX_LEN + 1),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            description: None,
            retention: None,
        }));
        let errs = validate(&s).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| e.code == ValidationErrorCode::NameTooLong));
    }

    #[test]
    fn empty_type_name_rejected() {
        let mut s = base_schema();
        s.items.push(SchemaItem::Predicate(PredicateDef {
            subject: None,
            name: String::new(),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            description: None,
            retention: None,
        }));
        let errs = validate(&s).unwrap_err();
        assert!(errs
            .iter()
            .any(|e| e.code == ValidationErrorCode::NameInvalidIdentifier));
    }

    #[test]
    fn normal_type_name_accepted() {
        let mut s = base_schema();
        s.items.push(SchemaItem::Predicate(PredicateDef {
            subject: None,
            name: "works_at".into(),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            description: None,
            retention: None,
        }));
        assert!(validate(&s).is_ok());
    }

    #[test]
    fn default_matches_attr_type_table() {
        assert!(default_matches_attr_type(
            &LiteralValue::Text("x".into()),
            &AttrType::Text
        ));
        assert!(!default_matches_attr_type(
            &LiteralValue::Number(1.0),
            &AttrType::Text
        ));
        assert!(default_matches_attr_type(
            &LiteralValue::Bool(true),
            &AttrType::Bool
        ));
        assert!(default_matches_attr_type(
            &LiteralValue::Text("red".into()),
            &AttrType::Enum {
                variants: vec!["red".into(), "blue".into()]
            }
        ));
        assert!(!default_matches_attr_type(
            &LiteralValue::Text("yellow".into()),
            &AttrType::Enum {
                variants: vec!["red".into(), "blue".into()]
            }
        ));
    }

    #[test]
    fn subject_naming_an_undeclared_entity_type_is_rejected() {
        // A typo'd subject that validated cleanly would be worse than no
        // subject at all: the upload would report success and the
        // predicate would silently accept every subject, which is exactly
        // the behaviour the author was trying to stop.
        let mut s = base_schema();
        s.items.push(SchemaItem::Predicate(PredicateDef {
            subject: Some(SubjectTypeDecl::Entity {
                entity_type: "NoSuchType".into(),
            }),
            name: "prefers_fidelity".into(),
            kind: StatementKindAst::Preference,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            description: None,
            retention: None,
        }));
        let errs = validate(&s).unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.code == ValidationErrorCode::UnresolvedTypeRef
                    && e.message.contains("subject")),
            "{errs:?}"
        );
    }

    #[test]
    fn subject_any_and_an_omitted_subject_both_validate() {
        for subject in [None, Some(SubjectTypeDecl::Any)] {
            let mut s = base_schema();
            s.items.push(SchemaItem::Predicate(PredicateDef {
                subject,
                name: "clone_status".into(),
                kind: StatementKindAst::Fact,
                object: ObjectTypeDecl::Any,
                stateful: None,
                volatile: false,
                description: None,
                retention: None,
            }));
            assert!(validate(&s).is_ok());
        }
    }
}
