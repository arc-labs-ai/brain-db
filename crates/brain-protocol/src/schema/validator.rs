//! Static schema validator.
//!
//! Pure function — no I/O, no async. Accumulates all errors before
//! returning. The `ValidatedSchema` newtype proves the schema
//! cleared the validator; the only constructor is [`validate`], so
//! downstream storage code that takes `&ValidatedSchema` cannot be
//! handed a raw `Schema`.
//!

use std::collections::{HashMap, HashSet};

use brain_core::nodes::StructuralSlot;
use brain_core::{validate_namespace_name, NAMESPACE_NAME_MAX_LEN};

use crate::schema::ast::{
    structural_slot_name, AttrType, AttributeDecl, CardinalityAst, DetectionLabelGroup,
    EntityTypeDef, ExtractorDef, ExtractorField, ExtractorKindAst, ExtractorTarget, FactTypeAst,
    KindDef, LabelGroupKind, LiteralValue, ObjectTypeDecl, PredicateDef, PredicateRelationDef,
    RelationTypeDef, RoleMultiplicity, RoleValueShape, Schema, SchemaItem, StatementKindAst,
    SubjectTypeDecl,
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
    SchemaBudgetExceeded,
    InvalidLabelGroup,
    InvalidRoleShape,
    UnknownSchemaReference,
    SchemaNameConflict,
}

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

const RESERVED_NAMESPACE: &str = "brain"; // protocol-token: Brain's reserved system namespace
const ATTRIBUTE_NAME_MAX_LEN: usize = 64;
/// Maximum number of Unicode code points in a declared schema name.
pub const SCHEMA_NAME_MAX_LEN: usize = 64;
const ANY_TYPE_LITERAL: &str = "Any"; // protocol-token: the schema language's Any type
const ORDINAL_CAPACITY: usize = u16::MAX as usize + 1;
const MAX_DETECTION_PROMPT_BYTES: usize = 1024;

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
    validate_inner(schema, ValidatorMode::User, ctx, None)
}

/// Check the complete user overlay against its system baseline.
pub fn validate_composed(
    overlay: &Schema,
    system: &Schema,
) -> Result<ValidatedSchema, ValidationErrors> {
    validate_inner(
        overlay,
        ValidatorMode::User,
        &DeclaredContext::default(),
        Some(system),
    )
}

/// Validate the **system schema** — same rules as [`validate`]
/// except `namespace = "brain"` is allowed (it's the reserved
/// namespace for the substrate's own built-in types).
///
/// Restricted to the substrate's seed path (`brain-metadata`'s
/// `system_schema` module). User uploads of `namespace brain`
/// must continue to be rejected by [`validate`].
pub fn validate_system_schema(schema: &Schema) -> Result<ValidatedSchema, ValidationErrors> {
    validate_inner(
        schema,
        ValidatorMode::System,
        &DeclaredContext::default(),
        None,
    )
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
    system: Option<&Schema>,
) -> Result<ValidatedSchema, ValidationErrors> {
    let mut errors: ValidationErrors = Vec::new();

    check_namespace(schema, &mut errors, mode);
    if !check_ordinal_capacity(schema, system, &mut errors) {
        return Err(errors);
    }
    check_duplicates(schema, &mut errors);
    let names = SchemaNames::new(schema, system, ctx);
    let mut label_keys = HashSet::new();
    let mut entity_prompts = HashSet::new();
    let mut predicate_names = HashMap::new();
    for document in system.into_iter().chain(std::iter::once(schema)) {
        for item in &document.items {
            if let SchemaItem::Predicate(pred) = item {
                let key = (document.namespace.as_str(), pred.name.as_str());
                let surface = predicate_surface_key(&pred.name);
                if predicate_names
                    .insert(surface, key)
                    .is_some_and(|prior| prior != key)
                {
                    issue(
                        &mut errors,
                        ValidationErrorCode::SchemaNameConflict,
                        format!(
                            "predicate {:?}: name collides with another predicate",
                            pred.name
                        ),
                    );
                }
            }
        }
    }
    let mut predicate_surfaces = predicate_names.into_keys().collect();

    for document in system.into_iter().chain(std::iter::once(schema)) {
        let namespace = document.namespace.as_str();
        for item in &document.items {
            match item {
                SchemaItem::EntityType(entity) => {
                    check_entity_attributes(entity, &mut errors);
                    check_entity_label(entity, &mut entity_prompts, &mut errors);
                    if namespace != RESERVED_NAMESPACE
                        && names.entities.contains(&(RESERVED_NAMESPACE, &entity.name))
                    {
                        reserved_name("entity_type", &entity.name, &mut errors);
                    }
                }
                SchemaItem::DetectionLabelGroup(group) => {
                    check_label_group(group, namespace, &names, &mut label_keys, &mut errors);
                }
                SchemaItem::Predicate(predicate) => {
                    check_predicate(predicate, namespace, &names, &mut errors);
                    check_aliases(predicate, &mut predicate_surfaces, &mut errors);
                    check_roles(predicate, namespace, &names, &mut errors);
                }
                SchemaItem::RelationType(relation) => {
                    check_relation(relation, namespace, &names, &mut errors);
                    if namespace != RESERVED_NAMESPACE
                        && names
                            .relations
                            .contains_key(&(RESERVED_NAMESPACE, &relation.name))
                    {
                        reserved_name("relation_type", &relation.name, &mut errors);
                    }
                }
                SchemaItem::Extractor(extractor) => {
                    check_extractor(extractor, namespace, &names, &mut errors);
                }
                SchemaItem::Kind(kind) => check_kind(kind, &mut errors),
            }
        }
    }

    if errors.is_empty() {
        Ok(ValidatedSchema(schema.clone()))
    } else {
        Err(errors)
    }
}

fn check_ordinal_capacity(
    schema: &Schema,
    system: Option<&Schema>,
    errors: &mut ValidationErrors,
) -> bool {
    let mut labels_left = ORDINAL_CAPACITY;
    for item in system
        .into_iter()
        .chain(std::iter::once(schema))
        .flat_map(|doc| &doc.items)
    {
        let message = match item {
            SchemaItem::DetectionLabelGroup(group) => {
                match labels_left.checked_sub(group.labels.len()) {
                    Some(remaining) => {
                        labels_left = remaining;
                        continue;
                    }
                    None => format!(
                        "label_group {:?}: effective label ordinals exceed {ORDINAL_CAPACITY}",
                        group.name
                    ),
                }
            }
            SchemaItem::Predicate(predicate) if predicate.roles.len() > ORDINAL_CAPACITY => {
                format!(
                    "predicate {:?}: role ordinals exceed {ORDINAL_CAPACITY}",
                    predicate.name
                )
            }
            _ => continue,
        };
        issue(errors, ValidationErrorCode::SchemaBudgetExceeded, message);
        return false;
    }
    true
}

fn reserved_name(kind: &str, name: &str, errors: &mut ValidationErrors) {
    issue(
        errors,
        ValidationErrorCode::SchemaNameConflict,
        format!("{kind} {name:?}: name is reserved by the system schema"),
    );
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
    let mut groups = HashSet::new();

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
            SchemaItem::DetectionLabelGroup(group) => {
                if !groups.insert(group.name.as_str()) {
                    issue(
                        errors,
                        ValidationErrorCode::SchemaNameConflict,
                        format!("duplicate label_group {:?}", group.name),
                    );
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

type SchemaKey<'a> = (&'a str, &'a str);

struct SchemaNames<'a> {
    entities: HashSet<SchemaKey<'a>>,
    relations: HashMap<SchemaKey<'a>, Option<&'a RelationTypeDef>>,
    predicates: HashMap<SchemaKey<'a>, &'a PredicateDef>,
}

impl<'a> SchemaNames<'a> {
    fn new(schema: &'a Schema, system: Option<&'a Schema>, ctx: &'a DeclaredContext) -> Self {
        let namespace = schema.namespace.as_str();
        let mut names = Self {
            entities: ctx
                .entity_types
                .iter()
                .map(|name| key(namespace, name))
                .collect(),
            relations: ctx
                .relation_types
                .iter()
                .map(|name| (key(namespace, name), None))
                .collect(),
            predicates: HashMap::new(),
        };
        for document in system.into_iter().chain(std::iter::once(schema)) {
            let namespace = document.namespace.as_str();
            for item in &document.items {
                match item {
                    SchemaItem::EntityType(entity) => {
                        names.entities.insert((namespace, &entity.name));
                    }
                    SchemaItem::RelationType(relation) => {
                        names
                            .relations
                            .insert((namespace, &relation.name), Some(relation));
                    }
                    SchemaItem::Predicate(predicate) => {
                        names
                            .predicates
                            .insert((namespace, &predicate.name), predicate);
                    }
                    _ => {}
                }
            }
        }
        names
    }

    fn entity<'b>(&self, namespace: &'b str, reference: &'b str) -> Option<SchemaKey<'b>> {
        visible_key(namespace, reference, |name| self.entities.contains(&name))
    }

    fn relation<'b>(
        &self,
        namespace: &'b str,
        reference: &'b str,
    ) -> Option<(&'b str, Option<&'a RelationTypeDef>)> {
        let name = visible_key(namespace, reference, |name| {
            self.relations.contains_key(&name)
        })?;
        Some((name.0, self.relations[&name]))
    }

    fn predicate<'b>(
        &self,
        namespace: &'b str,
        reference: &'b str,
    ) -> Option<(&'b str, &'a PredicateDef)> {
        let name = visible_key(namespace, reference, |name| {
            self.predicates.contains_key(&name)
        })?;
        Some((name.0, self.predicates[&name]))
    }

    fn same_entity(&self, left_ns: &str, left: &str, right_ns: &str, right: &str) -> bool {
        if left == ANY_TYPE_LITERAL || right == ANY_TYPE_LITERAL {
            return left == right;
        }
        self.entity(left_ns, left)
            .is_some_and(|target| Some(target) == self.entity(right_ns, right))
    }
}

fn key<'a>(namespace: &'a str, reference: &'a str) -> SchemaKey<'a> {
    reference.split_once(':').unwrap_or((namespace, reference))
}

fn visible_key<'a>(
    namespace: &'a str,
    reference: &'a str,
    contains: impl Fn(SchemaKey<'a>) -> bool,
) -> Option<SchemaKey<'a>> {
    let name = key(namespace, reference);
    if (name.0 == namespace || name.0 == RESERVED_NAMESPACE) && contains(name) {
        Some(name)
    } else if !reference.contains(':') && contains((RESERVED_NAMESPACE, reference)) {
        Some((RESERVED_NAMESPACE, reference))
    } else {
        None
    }
}

fn issue(errors: &mut ValidationErrors, code: ValidationErrorCode, message: String) {
    errors.push(ValidationError {
        code,
        message,
        source_span: None,
    });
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

fn check_entity_attributes(entity: &EntityTypeDef, errors: &mut ValidationErrors) {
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

fn check_entity_label<'a>(
    entity: &'a EntityTypeDef,
    prompts: &mut HashSet<&'a str>,
    errors: &mut ValidationErrors,
) {
    if let Some(prompt) = &entity.gliner_label {
        if !valid_prompt(prompt) || !prompts.insert(prompt.trim()) {
            issue(
                errors,
                ValidationErrorCode::InvalidLabelGroup,
                format!(
                    "entity_type {:?}: gliner_label must be nonempty, bounded and unique",
                    entity.name
                ),
            );
        }
    }
}

fn valid_prompt(prompt: &str) -> bool {
    !prompt.trim().is_empty()
        && prompt.len() <= MAX_DETECTION_PROMPT_BYTES
        && !prompt.contains(char::is_control)
}

fn valid_identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= SCHEMA_NAME_MAX_LEN
        && bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn check_label_group<'a>(
    group: &'a DetectionLabelGroup,
    namespace: &str,
    names: &SchemaNames<'_>,
    keys: &mut HashSet<&'a str>,
    errors: &mut ValidationErrors,
) {
    if !valid_identifier(&group.name) || group.labels.is_empty() {
        issue(
            errors,
            ValidationErrorCode::InvalidLabelGroup,
            format!(
                "label_group {:?}: requires a valid group name and at least one label",
                group.name
            ),
        );
    }
    let mut prompts = HashSet::new();
    for label in &group.labels {
        let problem = if !valid_identifier(&label.key) {
            "must have a valid label key"
        } else if !keys.insert(&label.key) {
            "duplicates another label key"
        } else if !valid_prompt(&label.prompt) || !prompts.insert(label.prompt.trim()) {
            "must have a nonempty, bounded prompt unique within its group"
        } else if label.entity_type.is_some() && group.kind != LabelGroupKind::Entity {
            "can declare an entity target only when the group kind is Entity"
        } else {
            if let Some(target) = &label.entity_type {
                if names.entity(namespace, target).is_none() {
                    issue(
                        errors,
                        ValidationErrorCode::UnknownSchemaReference,
                        format!("label_group {:?}: label {:?} references undeclared entity_type {target:?}", group.name, label.key),
                    );
                }
            }
            continue;
        };
        issue(
            errors,
            ValidationErrorCode::InvalidLabelGroup,
            format!(
                "label_group {:?}: label {:?} {problem}",
                group.name, label.key
            ),
        );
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

fn check_predicate(
    pred: &PredicateDef,
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    check_type_name(
        &pred.name,
        "predicate",
        validate_predicate_name(&pred.name),
        errors,
    );

    // Type ref resolution for Entity<...>.
    if let ObjectTypeDecl::Entity { entity_type } = &pred.object {
        if entity_type != ANY_TYPE_LITERAL && names.entity(namespace, entity_type).is_none() {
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
        if entity_type != ANY_TYPE_LITERAL && names.entity(namespace, entity_type).is_none() {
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

/// Canonical spelling for declared predicate names and aliases.
#[must_use]
pub fn predicate_surface_key(surface: &str) -> String {
    surface
        .split(|ch: char| ch == '_' || ch == '-' || ch.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join("_")
}

fn check_aliases(
    predicate: &PredicateDef,
    surfaces: &mut HashSet<String>,
    errors: &mut ValidationErrors,
) {
    for alias in &predicate.aliases {
        let key = predicate_surface_key(alias);
        if validate_schema_name(alias).is_err() || validate_predicate_name(&key).is_err() {
            issue(
                errors,
                ValidationErrorCode::SchemaNameConflict,
                format!(
                    "predicate {:?}: alias {alias:?} must be a bounded predicate surface",
                    predicate.name
                ),
            );
        } else if !surfaces.insert(key) {
            issue(
                errors,
                ValidationErrorCode::SchemaNameConflict,
                format!(
                    "predicate {:?}: alias {alias:?} collides with a declared predicate or alias",
                    predicate.name
                ),
            );
        }
    }
}

#[derive(Clone, Copy)]
struct Role<'a> {
    name: &'a str,
    multiplicity: RoleMultiplicity,
    shape: RoleShape<'a>,
}

#[derive(Clone, Copy)]
enum RoleShape<'a> {
    Compact(ShapeAtom<'a>),
    Explicit(&'a RoleValueShape),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ShapeAtom<'a> {
    Entity(&'a str),
    Scalar(&'a AttrType),
    Quantity,
    AnyEntity,
    AnyObject,
    Memory,
    Statement,
    NestedUnion,
}

impl<'a> RoleShape<'a> {
    fn atoms(self) -> impl Iterator<Item = ShapeAtom<'a>> {
        let (compact, members) = match self {
            Self::Compact(atom) => (Some(atom), &[][..]),
            Self::Explicit(RoleValueShape::Union(members)) => (None, members.as_slice()),
            Self::Explicit(shape) => (None, std::slice::from_ref(shape)),
        };
        compact
            .into_iter()
            .chain(members.iter().map(|shape| match shape {
                RoleValueShape::Entity(name) => ShapeAtom::Entity(name),
                RoleValueShape::Scalar(attr) => ShapeAtom::Scalar(attr),
                RoleValueShape::Quantity => ShapeAtom::Quantity,
                RoleValueShape::Union(_) => ShapeAtom::NestedUnion,
            }))
    }
}

fn projection_subject(predicate: &PredicateDef) -> ShapeAtom<'_> {
    match &predicate.subject {
        Some(SubjectTypeDecl::Entity { entity_type }) if entity_type != ANY_TYPE_LITERAL => {
            ShapeAtom::Entity(entity_type)
        }
        _ => ShapeAtom::AnyEntity,
    }
}

fn projection_object(predicate: &PredicateDef) -> ShapeAtom<'_> {
    match &predicate.object {
        ObjectTypeDecl::Value { value_type } => ShapeAtom::Scalar(value_type),
        ObjectTypeDecl::Entity { entity_type } if entity_type == ANY_TYPE_LITERAL => {
            ShapeAtom::AnyEntity
        }
        ObjectTypeDecl::Entity { entity_type } => ShapeAtom::Entity(entity_type),
        ObjectTypeDecl::Any if predicate.kind == StatementKindAst::Relation => ShapeAtom::AnyEntity,
        ObjectTypeDecl::Any => ShapeAtom::AnyObject,
        ObjectTypeDecl::Memory => ShapeAtom::Memory,
        ObjectTypeDecl::Statement => ShapeAtom::Statement,
    }
}

fn effective_roles(predicate: &PredicateDef) -> Vec<Role<'_>> {
    if predicate.roles.is_empty() {
        return [
            ("subject", projection_subject(predicate)),
            ("object", projection_object(predicate)),
        ]
        .into_iter()
        .map(|(name, atom)| Role {
            name,
            multiplicity: RoleMultiplicity::Required,
            shape: RoleShape::Compact(atom),
        })
        .collect();
    }
    predicate
        .roles
        .iter()
        .map(|role| Role {
            name: &role.name,
            multiplicity: role.multiplicity,
            shape: RoleShape::Explicit(&role.shape),
        })
        .collect()
}

fn projection_indices(predicate: &PredicateDef, roles: &[Role<'_>]) -> Option<(usize, usize)> {
    let (from, to) = if let Some(relation) = &predicate.relation {
        (
            roles
                .iter()
                .position(|role| role.name == relation.from_role)?,
            roles
                .iter()
                .position(|role| role.name == relation.to_role)?,
        )
    } else {
        (0, 1)
    };
    (from != to && roles.len() > from.max(to)).then_some((from, to))
}

fn role_issue(predicate: &PredicateDef, field: &str, detail: &str, errors: &mut ValidationErrors) {
    issue(
        errors,
        ValidationErrorCode::InvalidRoleShape,
        format!("predicate {:?}: {field} {detail}", predicate.name),
    );
}

fn check_roles(
    predicate: &PredicateDef,
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    let mut fact_types = HashSet::new();
    if predicate
        .fact_types
        .iter()
        .any(|kind| !fact_types.insert(kind))
    {
        role_issue(predicate, "fact_types", "must be distinct", errors);
    }

    if predicate.roles.is_empty() && predicate.relation.is_none() && predicate.inverse.is_none() {
        return;
    }
    let roles = effective_roles(predicate);
    let mut role_names = HashMap::new();
    for (index, role) in roles.iter().enumerate() {
        if !valid_identifier(role.name) || role_names.insert(role.name, index).is_some() {
            role_issue(
                predicate,
                "roles",
                &format!("name {:?} must be valid and distinct", role.name),
                errors,
            );
        }
        if let RoleShape::Explicit(shape) = role.shape {
            check_role_shape(predicate, role.name, shape, namespace, names, errors);
        }
    }
    check_structural_bindings(predicate, &role_names, errors);

    let Some((from, to)) = projection_indices(predicate, &roles) else {
        role_issue(
            predicate,
            "roles",
            "must provide distinct subject and object projection roles",
            errors,
        );
        return;
    };
    if !role_fits(
        roles[from],
        namespace,
        projection_subject(predicate),
        namespace,
        names,
    ) || !role_fits(
        roles[to],
        namespace,
        projection_object(predicate),
        namespace,
        names,
    ) {
        role_issue(
            predicate,
            "roles",
            "projection roles must be required and agree with subject and object",
            errors,
        );
    }
    if let Some(relation) = &predicate.relation {
        check_relation_binding(
            predicate,
            relation,
            (roles[from], roles[to]),
            namespace,
            names,
            errors,
        );
    }
    check_inverse(predicate, &roles, (from, to), namespace, names, errors);
}

fn check_structural_bindings(
    predicate: &PredicateDef,
    role_indices: &HashMap<&str, usize>,
    errors: &mut ValidationErrors,
) {
    let mut single_slots = [false; StructuralSlot::Quantity as usize + 1];
    let mut quantity_targets = Vec::new();
    for (index, role) in predicate.roles.iter().enumerate() {
        let name = &role.name;
        if let Some(slot) = role.slot {
            let slot_name = structural_slot_name(slot);
            let detail = if slot == StructuralSlot::About {
                Some("is reserved for unstructured assertions")
            } else if !RoleShape::Explicit(&role.shape)
                .atoms()
                .all(|atom| slot_accepts_shape(slot, atom))
            {
                Some("does not accept every declared value kind")
            } else {
                None
            };
            if let Some(detail) = detail {
                role_issue(
                    predicate,
                    "roles",
                    &format!("name {name:?} slot {slot_name:?} {detail}"),
                    errors,
                );
            }
            if slot.is_single() && std::mem::replace(&mut single_slots[slot as usize], true) {
                role_issue(
                    predicate,
                    "roles",
                    &format!("name {name:?} slot {slot_name:?} permits at most one role"),
                    errors,
                );
            }
        }
        let Some(target) = role.quantity_of.as_deref() else {
            continue;
        };
        if role.slot != Some(StructuralSlot::Quantity) {
            role_issue(
                predicate,
                "roles",
                &format!("name {name:?} of {target:?} requires slot quantity"),
                errors,
            );
        } else if let Some(&target_index) = role_indices.get(target) {
            if quantity_targets.is_empty() {
                quantity_targets.resize(predicate.roles.len(), None);
            }
            quantity_targets[index] = Some(target_index);
        } else {
            issue(
                errors,
                ValidationErrorCode::UnknownSchemaReference,
                format!(
                    "predicate {:?}: roles name {name:?} of {target:?} must reference a declared role",
                    predicate.name
                ),
            );
        }
    }
    check_quantity_cycles(predicate, &quantity_targets, errors);
}

fn slot_accepts_shape(slot: StructuralSlot, atom: ShapeAtom<'_>) -> bool {
    use StructuralSlot::*;

    match slot {
        Subject | Recipient | Participant | Location => {
            matches!(atom, ShapeAtom::Entity(_) | ShapeAtom::Scalar(_))
        }
        Object | Origin | Destination | Qualifiers => {
            matches!(
                atom,
                ShapeAtom::Entity(_) | ShapeAtom::Scalar(_) | ShapeAtom::Quantity
            )
        }
        Content | Reason | Manner | Condition => matches!(atom, ShapeAtom::Scalar(_)),
        Quantity => matches!(atom, ShapeAtom::Quantity),
        About | Time => false,
    }
}

fn check_quantity_cycles(
    predicate: &PredicateDef,
    targets: &[Option<usize>],
    errors: &mut ValidationErrors,
) {
    let mut visited = vec![None; targets.len()];
    for start in 0..targets.len() {
        let mut current = start;
        while let Some(target) = targets[current] {
            if visited[current].is_some() {
                break;
            }
            visited[current] = Some(start);
            if visited[target] == Some(start) {
                let name = &predicate.roles[current].name;
                let target = &predicate.roles[target].name;
                role_issue(
                    predicate,
                    "roles",
                    &format!("name {name:?} of {target:?} forms a cyclic quantity binding"),
                    errors,
                );
                break;
            }
            current = target;
        }
    }
}

fn check_role_shape(
    predicate: &PredicateDef,
    role: &str,
    shape: &RoleValueShape,
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    let mut members = HashSet::new();
    if matches!(shape, RoleValueShape::Union(arms) if arms.is_empty()) {
        role_issue(
            predicate,
            "roles",
            &format!("name {role:?} must have a nonempty union"),
            errors,
        );
    }
    for atom in RoleShape::Explicit(shape).atoms() {
        let valid = match atom {
            ShapeAtom::Entity(target) => {
                if names.entity(namespace, target).is_some() {
                    true
                } else {
                    issue(
                        errors,
                        ValidationErrorCode::UnknownSchemaReference,
                        format!("predicate {:?}: roles name {role:?} references undeclared entity_type {target:?}", predicate.name),
                    );
                    continue;
                }
            }
            ShapeAtom::Scalar(AttrType::Enum { variants }) => {
                let mut seen = HashSet::new();
                !variants.is_empty()
                    && variants
                        .iter()
                        .all(|value| valid_identifier(value) && seen.insert(value))
            }
            ShapeAtom::Scalar(AttrType::Ref { .. }) | ShapeAtom::NestedUnion => false,
            ShapeAtom::Scalar(_) | ShapeAtom::Quantity => true,
            _ => unreachable!("explicit roles only have entity, scalar or quantity atoms"),
        };
        if !valid || !members.insert(shape_key(atom, namespace, names)) {
            role_issue(
                predicate,
                "roles",
                &format!("name {role:?} must contain distinct shapes in a flat union"),
                errors,
            );
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
enum ShapeKey<'a> {
    Entity(SchemaKey<'a>),
    Other(ShapeAtom<'a>),
}

fn shape_key<'a>(atom: ShapeAtom<'a>, namespace: &'a str, names: &SchemaNames<'_>) -> ShapeKey<'a> {
    match atom {
        ShapeAtom::Entity(target) => ShapeKey::Entity(
            names
                .entity(namespace, target)
                .unwrap_or_else(|| key(namespace, target)),
        ),
        _ => ShapeKey::Other(atom),
    }
}

fn role_fits(
    role: Role<'_>,
    namespace: &str,
    expected: ShapeAtom<'_>,
    expected_ns: &str,
    names: &SchemaNames<'_>,
) -> bool {
    role.multiplicity == RoleMultiplicity::Required
        && role.shape.atoms().all(|atom| match expected {
            ShapeAtom::AnyObject => true,
            ShapeAtom::AnyEntity => matches!(atom, ShapeAtom::Entity(_) | ShapeAtom::AnyEntity),
            ShapeAtom::Entity(expected) => match atom {
                ShapeAtom::Entity(actual) => {
                    names.same_entity(namespace, actual, expected_ns, expected)
                }
                _ => false,
            },
            _ => atom == expected,
        })
}

fn check_relation_binding(
    predicate: &PredicateDef,
    binding: &PredicateRelationDef,
    (from, to): (Role<'_>, Role<'_>),
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    let relation = names
        .relation(namespace, &binding.relation_type)
        .and_then(|(scope, definition)| definition.map(|rel| (scope, rel)));
    let Some((scope, relation)) = relation else {
        issue(
            errors,
            ValidationErrorCode::UnknownSchemaReference,
            format!(
                "predicate {:?}: relation references undeclared relation_type {:?}",
                predicate.name, binding.relation_type
            ),
        );
        return;
    };
    let endpoint = |target| {
        if target == ANY_TYPE_LITERAL {
            ShapeAtom::AnyEntity
        } else {
            ShapeAtom::Entity(target)
        }
    };
    if !predicate
        .resolved_fact_types()
        .contains(&FactTypeAst::Relationship)
        || !role_fits(from, namespace, ShapeAtom::AnyEntity, namespace, names)
        || !role_fits(to, namespace, ShapeAtom::AnyEntity, namespace, names)
        || !role_fits(from, namespace, endpoint(&relation.from_type), scope, names)
        || !role_fits(to, namespace, endpoint(&relation.to_type), scope, names)
    {
        role_issue(predicate, "relation", "requires relationship fact type and required entity roles in the declared endpoint order", errors);
    }
}

fn check_inverse(
    predicate: &PredicateDef,
    roles: &[Role<'_>],
    (from, to): (usize, usize),
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    let Some(inverse) = &predicate.inverse else {
        return;
    };
    let Some((target_ns, target)) = names.predicate(namespace, &inverse.predicate) else {
        issue(
            errors,
            ValidationErrorCode::UnknownSchemaReference,
            format!(
                "predicate {:?}: inverse references undeclared predicate {:?}",
                predicate.name, inverse.predicate
            ),
        );
        return;
    };
    let compatible = target.inverse.as_ref().is_some_and(|back| {
        if inverse.roles.len() != roles.len()
            || back.roles.len() != roles.len()
            || !names
                .predicate(target_ns, &back.predicate)
                .is_some_and(|(scope, reverse)| {
                    scope == namespace && std::ptr::eq(reverse, predicate)
                })
            || predicate.resolved_fact_types().len() != target.resolved_fact_types().len()
            || !predicate
                .resolved_fact_types()
                .iter()
                .all(|fact| target.resolved_fact_types().contains(fact))
        {
            return false;
        }
        let target_roles = effective_roles(target);
        let Some((target_from, target_to)) = projection_indices(target, &target_roles) else {
            return false;
        };
        if target_roles.len() != roles.len()
            || inverse.roles[from] != target_roles[target_to].name
            || inverse.roles[to] != target_roles[target_from].name
        {
            return false;
        }
        let indices: HashMap<_, _> = target_roles
            .iter()
            .enumerate()
            .map(|(idx, role)| (role.name, idx))
            .collect();
        roles.iter().zip(&inverse.roles).all(|(role, destination)| {
            indices.get(destination.as_str()).is_some_and(|&idx| {
                let target_role = target_roles[idx];
                back.roles[idx] == role.name
                    && role.multiplicity == target_role.multiplicity
                    && role
                        .shape
                        .atoms()
                        .map(|atom| shape_key(atom, namespace, names))
                        .collect::<HashSet<_>>()
                        == target_role
                            .shape
                            .atoms()
                            .map(|atom| shape_key(atom, target_ns, names))
                            .collect()
            })
        })
    });
    if !compatible {
        role_issue(predicate, "inverse", "requires a reciprocal role permutation with matching role shapes and reversed endpoints", errors);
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

fn check_relation(
    rel: &RelationTypeDef,
    namespace: &str,
    names: &SchemaNames<'_>,
    errors: &mut ValidationErrors,
) {
    check_type_name(
        &rel.name,
        "relation_type",
        validate_relation_type_name(&rel.name),
        errors,
    );

    if rel.from_type != ANY_TYPE_LITERAL && names.entity(namespace, &rel.from_type).is_none() {
        errors.push(ValidationError {
            code: ValidationErrorCode::UnresolvedTypeRef,
            message: format!(
                "relation_type {:?}: from_type {:?} is not a declared entity_type",
                rel.name, rel.from_type
            ),
            source_span: None,
        });
    }
    if rel.to_type != ANY_TYPE_LITERAL && names.entity(namespace, &rel.to_type).is_none() {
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
    namespace: &str,
    names: &SchemaNames<'_>,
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
            if entity_type != ANY_TYPE_LITERAL && names.entity(namespace, entity_type).is_none() {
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
            if names.relation(namespace, relation_type).is_none() {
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
                gliner_label: None,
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
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
            subject: None,
            name: "p".repeat(SCHEMA_NAME_MAX_LEN + 1),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            agent_holder: false,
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
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
            subject: None,
            name: String::new(),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            agent_holder: false,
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
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
            subject: None,
            name: "works_at".into(),
            kind: StatementKindAst::Fact,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            agent_holder: false,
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
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
            subject: Some(SubjectTypeDecl::Entity {
                entity_type: "NoSuchType".into(),
            }),
            name: "prefers_fidelity".into(),
            kind: StatementKindAst::Preference,
            object: ObjectTypeDecl::Any,
            stateful: None,
            volatile: false,
            agent_holder: false,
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
                roles: Vec::new(),
                aliases: Vec::new(),
                inverse: None,
                relation: None,
                fact_types: Vec::new(),
                subject,
                name: "clone_status".into(),
                kind: StatementKindAst::Fact,
                object: ObjectTypeDecl::Any,
                stateful: None,
                volatile: false,
                agent_holder: false,
                description: None,
                retention: None,
            }));
            assert!(validate(&s).is_ok());
        }
    }
}
