//! Typed declarations of an exact-space user overlay.

use std::borrow::{Borrow, Cow};
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::fmt;

use brain_core::nodes::assertion::SlotRole;
use brain_core::nodes::assertion_derivation::{AssertionRoleBinding, DerivationError};
use brain_core::StatementKind;
use brain_protocol::schema::ast::{
    AttributeDecl, CardinalityAst, DetectionLabelGroup, EntityTypeDef, LiteralValue,
    ObjectTypeDecl, PredicateDef, PredicateRoleDef, RelationTypeDef, Schema, SchemaItem,
    StatementKindAst,
};
use brain_protocol::schema::validator::{
    validate_predicate_name, validate_relation_type_name, ValidatedSchema,
};

use super::SpaceSchemaInvalid;
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;

pub const MAX_SPACE_ENTITY_TYPES: usize = 256;
pub const MAX_SPACE_PREDICATES: usize = 1024;
pub const MAX_SPACE_RELATION_TYPES: usize = 256;
pub const MAX_SPACE_LABEL_GROUPS: usize = u16::MAX as usize + 1;
pub const MAX_SPACE_DROP_NAMES: usize = MAX_SPACE_ENTITY_TYPES
    + MAX_SPACE_PREDICATES
    + MAX_SPACE_RELATION_TYPES
    + MAX_SPACE_LABEL_GROUPS;

/// A user declaration's qualified name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QualifiedName(String);

impl QualifiedName {
    pub fn new(qualified: &str) -> Result<Self, SpaceSchemaInvalid> {
        validate_qualified(qualified)?;
        if qualified
            .split_once(':')
            .is_some_and(|(namespace, _)| namespace == SYSTEM_SCHEMA_NAMESPACE)
        {
            return Err(SpaceSchemaInvalid::ReservedNamespace(qualified.to_owned()));
        }
        Ok(Self(qualified.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn namespace(&self) -> &str {
        self.0.split_once(':').expect("qualified name").0
    }

    #[must_use]
    pub fn local_name(&self) -> &str {
        self.0.split_once(':').expect("qualified name").1
    }
}

fn validate_qualified(qualified: &str) -> Result<(), SpaceSchemaInvalid> {
    let invalid = |reason: String| SpaceSchemaInvalid::Name {
        name: qualified.to_owned(),
        reason,
    };
    let Some((namespace, name)) = qualified.split_once(':') else {
        return Err(invalid("must be <namespace>:<name>".to_owned()));
    };
    brain_core::validate_namespace_name(namespace)
        .map_err(|error| invalid(format!("namespace {error}")))?;
    validate_predicate_name(name).map_err(|error| invalid(format!("name {error}")))
}

impl Borrow<str> for QualifiedName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for QualifiedName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The number of current values a predicate admits per subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredicateCardinality {
    Single,
    Multi,
}

impl PredicateCardinality {
    pub fn of(definition: &PredicateDef) -> Self {
        if definition.resolved_stateful() {
            Self::Single
        } else {
            Self::Multi
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PredicateDecl {
    name: QualifiedName,
    definition: PredicateDef,
}

impl Eq for PredicateDecl {}

impl PredicateDecl {
    pub fn new(
        name: QualifiedName,
        cardinality: PredicateCardinality,
        volatile: bool,
        kind: Option<StatementKind>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        let kind = match kind {
            None => StatementKindAst::Any,
            Some(StatementKind::Fact) => StatementKindAst::Fact,
            Some(StatementKind::Preference) => StatementKindAst::Preference,
            Some(StatementKind::Event) => StatementKindAst::Event,
            Some(StatementKind::Attribute) => StatementKindAst::Attribute,
            Some(StatementKind::Relation) => StatementKindAst::Relation,
            Some(StatementKind::Directive) => StatementKindAst::Directive,
            Some(StatementKind::Custom(byte)) => return Err(SpaceSchemaInvalid::CustomKind(byte)),
        };
        let definition = PredicateDef {
            name: name.local_name().to_owned(),
            kind,
            subject: None,
            object: ObjectTypeDecl::Any,
            roles: Vec::new(),
            aliases: Vec::new(),
            inverse: None,
            relation: None,
            fact_types: Vec::new(),
            stateful: Some(cardinality == PredicateCardinality::Single),
            volatile,
            agent_holder: false,
            description: None,
            retention: None,
        };
        Ok(Self { name, definition })
    }

    #[must_use]
    pub fn definition(&self) -> &PredicateDef {
        &self.definition
    }

    /// Relation endpoints, inverses and quantity subjects use declared role order.
    pub fn role_ordinal(
        definition: &PredicateDef,
        name: &str,
    ) -> Result<SlotRole, DerivationError> {
        let position = if definition.roles.is_empty() {
            ["subject", "object"].iter().position(|role| *role == name)
        } else {
            definition.roles.iter().position(|role| role.name == name)
        }
        .ok_or(DerivationError::SchemaShape)?;
        Ok(SlotRole::new(
            u16::try_from(position).map_err(|_| DerivationError::SchemaLimit)?,
        ))
    }

    /// An unbound role belongs to qualifiers, and a quantity can name the role it measures.
    pub fn role_binding(
        definition: &PredicateDef,
        role: &PredicateRoleDef,
    ) -> Result<Option<AssertionRoleBinding>, DerivationError> {
        match (role.slot, role.quantity_of.as_deref()) {
            (Some(slot), of) => Ok(Some(AssertionRoleBinding {
                slot,
                quantity_of: of
                    .map(|name| Self::role_ordinal(definition, name))
                    .transpose()?,
            })),
            (None, None) => Ok(None),
            (None, Some(_)) => Err(DerivationError::SchemaShape),
        }
    }

    #[must_use]
    pub fn name(&self) -> &QualifiedName {
        &self.name
    }

    #[must_use]
    pub fn cardinality(&self) -> PredicateCardinality {
        PredicateCardinality::of(&self.definition)
    }

    #[must_use]
    pub fn is_stateful(&self) -> bool {
        self.definition.resolved_stateful()
    }

    #[must_use]
    pub fn volatile(&self) -> bool {
        self.definition.volatile
    }

    #[must_use]
    pub fn kind(&self) -> Option<StatementKind> {
        match self.definition.kind {
            StatementKindAst::Any => None,
            StatementKindAst::Fact => Some(StatementKind::Fact),
            StatementKindAst::Preference => Some(StatementKind::Preference),
            StatementKindAst::Event => Some(StatementKind::Event),
            StatementKindAst::Attribute => Some(StatementKind::Attribute),
            StatementKindAst::Relation => Some(StatementKind::Relation),
            StatementKindAst::Directive => Some(StatementKind::Directive),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelationTypeDecl {
    name: QualifiedName,
    definition: RelationTypeDef,
}

impl Eq for RelationTypeDecl {}

impl RelationTypeDecl {
    pub fn new(
        name: QualifiedName,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        let endpoint = |reference: Option<&str>| {
            reference
                .map(|reference| {
                    validate_qualified(reference)?;
                    Ok::<_, SpaceSchemaInvalid>(reference.to_owned())
                })
                .transpose()
                .map(|reference| reference.unwrap_or_else(|| "Any".into()))
        };
        let definition = RelationTypeDef {
            name: name.local_name().to_owned(),
            from_type: endpoint(from)?,
            to_type: endpoint(to)?,
            cardinality: CardinalityAst::ManyToMany,
            symmetric: false,
            hierarchy: None,
            properties: Vec::new(),
            description: None,
        };
        Self::from_definition(name, definition)
    }

    fn from_definition(
        name: QualifiedName,
        definition: RelationTypeDef,
    ) -> Result<Self, SpaceSchemaInvalid> {
        validate_relation_type_name(name.local_name()).map_err(|error| {
            SpaceSchemaInvalid::Name {
                name: name.to_string(),
                reason: format!("relation type {error}"),
            }
        })?;
        check_finite_defaults(&name, &definition.properties)?;
        Ok(Self { name, definition })
    }

    #[must_use]
    pub fn definition(&self) -> &RelationTypeDef {
        &self.definition
    }

    #[must_use]
    pub fn name(&self) -> &QualifiedName {
        &self.name
    }

    #[must_use]
    pub fn from(&self) -> Option<&str> {
        // protocol-token: the schema language's Any type
        (self.definition.from_type != "Any").then_some(self.definition.from_type.as_str())
    }

    #[must_use]
    pub fn to(&self) -> Option<&str> {
        // protocol-token: the schema language's Any type
        (self.definition.to_type != "Any").then_some(self.definition.to_type.as_str())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpaceSchemaDecls {
    entity_types: BTreeMap<QualifiedName, EntityTypeDef>,
    label_groups: BTreeMap<QualifiedName, DetectionLabelGroup>,
    predicates: BTreeMap<QualifiedName, PredicateDecl>,
    relation_types: BTreeMap<QualifiedName, RelationTypeDecl>,
}

impl Eq for SpaceSchemaDecls {}

impl SpaceSchemaDecls {
    pub fn new(
        entity_types: Vec<QualifiedName>,
        predicates: Vec<PredicateDecl>,
        relation_types: Vec<RelationTypeDecl>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        let mut decls = Self::default();
        for name in entity_types {
            let definition = EntityTypeDef {
                name: name.local_name().to_owned(),
                ..Default::default()
            };
            insert_unique(&mut decls.entity_types, name, definition)?;
        }
        for decl in predicates {
            insert_unique(&mut decls.predicates, decl.name.clone(), decl)?;
        }
        for decl in relation_types {
            insert_unique(&mut decls.relation_types, decl.name.clone(), decl)?;
        }
        decls.validate_bounds()?;
        Ok(decls)
    }

    /// Retains the typed vocabulary of one validated user document.
    pub fn from_schema(schema: ValidatedSchema) -> Result<Self, SpaceSchemaInvalid> {
        let Schema {
            namespace, items, ..
        } = schema.into_schema();
        let mut decls = Self::default();
        for item in items {
            let local_name = match &item {
                SchemaItem::EntityType(definition) => &definition.name,
                SchemaItem::DetectionLabelGroup(definition) => &definition.name,
                SchemaItem::Predicate(definition) => &definition.name,
                SchemaItem::RelationType(definition) => &definition.name,
                SchemaItem::Extractor(definition) => {
                    return Err(unsupported_item(&namespace, &definition.name))
                }
                SchemaItem::Kind(definition) => {
                    return Err(unsupported_item(&namespace, &definition.name))
                }
            };
            decls.insert(
                QualifiedName::new(&format!("{namespace}:{local_name}"))?,
                item,
            )?;
        }
        decls.validate_bounds()?;
        Ok(decls)
    }

    /// Reconstructs the typed overlay of the owning namespace.
    pub fn to_schema(&self, namespace: &str) -> Result<Schema, SpaceSchemaInvalid> {
        for name in self
            .entity_types
            .keys()
            .chain(self.label_groups.keys())
            .chain(self.predicates.keys())
            .chain(self.relation_types.keys())
        {
            if name.namespace() != namespace {
                return Err(SpaceSchemaInvalid::Name {
                    name: name.to_string(),
                    reason: "is outside the overlay namespace".into(),
                });
            }
        }
        let items = self
            .entity_types
            .values()
            .cloned()
            .map(SchemaItem::EntityType)
            .chain(
                self.label_groups
                    .values()
                    .cloned()
                    .map(SchemaItem::DetectionLabelGroup),
            )
            .chain(
                self.predicates()
                    .map(|decl| SchemaItem::Predicate(decl.definition.clone())),
            )
            .chain(
                self.relation_types()
                    .map(|decl| SchemaItem::RelationType(decl.definition.clone())),
            )
            .collect();
        Ok(Schema {
            namespace: namespace.to_owned(),
            items,
            source: None,
        })
    }

    pub fn insert(
        &mut self,
        name: QualifiedName,
        item: SchemaItem,
    ) -> Result<(), SpaceSchemaInvalid> {
        match item {
            SchemaItem::EntityType(definition) if definition.name == name.local_name() => {
                check_finite_defaults(&name, &definition.attributes)?;
                insert_unique(&mut self.entity_types, name, definition)
            }
            SchemaItem::DetectionLabelGroup(definition) if definition.name == name.local_name() => {
                insert_unique(&mut self.label_groups, name, definition)
            }
            SchemaItem::Predicate(definition) if definition.name == name.local_name() => {
                insert_unique(
                    &mut self.predicates,
                    name.clone(),
                    PredicateDecl { name, definition },
                )
            }
            SchemaItem::RelationType(definition) if definition.name == name.local_name() => {
                let decl = RelationTypeDecl::from_definition(name.clone(), definition)?;
                insert_unique(&mut self.relation_types, name, decl)
            }
            SchemaItem::Extractor(_) | SchemaItem::Kind(_) => {
                Err(unsupported_item(name.namespace(), name.local_name()))
            }
            _ => Err(SpaceSchemaInvalid::Name {
                name: name.to_string(),
                reason: "does not name its declaration".into(),
            }),
        }
    }

    pub fn entity_types(&self) -> impl Iterator<Item = &QualifiedName> {
        self.entity_types.keys()
    }

    pub fn entity_definitions(
        &self,
    ) -> impl ExactSizeIterator<Item = (&QualifiedName, &EntityTypeDef)> {
        self.entity_types.iter()
    }

    pub fn label_groups(
        &self,
    ) -> impl ExactSizeIterator<Item = (&QualifiedName, &DetectionLabelGroup)> {
        self.label_groups.iter()
    }

    pub fn label_group(&self, name: &QualifiedName) -> Option<&DetectionLabelGroup> {
        self.label_groups.get(name)
    }

    pub fn predicates(&self) -> impl ExactSizeIterator<Item = &PredicateDecl> {
        self.predicates.values()
    }

    pub fn relation_types(&self) -> impl ExactSizeIterator<Item = &RelationTypeDecl> {
        self.relation_types.values()
    }

    #[must_use]
    pub fn predicate(&self, name: &str) -> Option<&PredicateDecl> {
        self.predicates.get(name)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entity_types.is_empty()
            && self.label_groups.is_empty()
            && self.predicates.is_empty()
            && self.relation_types.is_empty()
    }

    #[must_use]
    pub fn merged(&self, other: &Self) -> Self {
        let mut merged = self.clone();
        merged.entity_types.extend(
            other
                .entity_types
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        merged.label_groups.extend(
            other
                .label_groups
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        merged.predicates.extend(
            other
                .predicates
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        merged.relation_types.extend(
            other
                .relation_types
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        merged
    }

    pub fn without(&self, names: &[QualifiedName]) -> Result<Self, QualifiedName> {
        let mut kept = self.clone();
        for name in names {
            let removed = kept.entity_types.remove(name).is_some()
                | kept.label_groups.remove(name).is_some()
                | kept.predicates.remove(name).is_some()
                | kept.relation_types.remove(name).is_some();
            if !removed {
                return Err(name.clone());
            }
        }
        Ok(kept)
    }

    pub fn check_bounds(&self) -> Result<(), (&'static str, usize)> {
        for (kind, count, limit) in [
            (
                "entity types",
                self.entity_types.len(),
                MAX_SPACE_ENTITY_TYPES,
            ),
            (
                "label groups",
                self.label_groups.len(),
                MAX_SPACE_LABEL_GROUPS,
            ),
            ("predicates", self.predicates.len(), MAX_SPACE_PREDICATES),
            (
                "relation types",
                self.relation_types.len(),
                MAX_SPACE_RELATION_TYPES,
            ),
        ] {
            if count > limit {
                return Err((kind, limit));
            }
        }
        Ok(())
    }

    pub fn validate_bounds(&self) -> Result<(), SpaceSchemaInvalid> {
        self.check_bounds()
            .map_err(|(kind, limit)| SpaceSchemaInvalid::TooMany { kind, limit })
    }

    pub fn undeclared_endpoint(&self) -> Option<(String, String)> {
        self.relation_types().find_map(|relation| {
            relation
                .from()
                .into_iter()
                .chain(relation.to())
                .find_map(|endpoint| {
                    let qualified = if endpoint.contains(':') {
                        Cow::Borrowed(endpoint)
                    } else {
                        Cow::Owned(format!("{}:{endpoint}", relation.name.namespace()))
                    };
                    (!qualified
                        .split_once(':')
                        .is_some_and(|(namespace, _)| namespace == SYSTEM_SCHEMA_NAMESPACE)
                        && !self.entity_types.contains_key(qualified.as_ref()))
                    .then(|| (relation.name.to_string(), qualified.into_owned()))
                })
        })
    }
}

fn insert_unique<T>(
    declarations: &mut BTreeMap<QualifiedName, T>,
    name: QualifiedName,
    declaration: T,
) -> Result<(), SpaceSchemaInvalid> {
    match declarations.entry(name) {
        Entry::Vacant(entry) => {
            entry.insert(declaration);
            Ok(())
        }
        Entry::Occupied(entry) => Err(SpaceSchemaInvalid::Duplicate(entry.key().to_string())),
    }
}

fn check_finite_defaults(
    name: &QualifiedName,
    attrs: &[AttributeDecl],
) -> Result<(), SpaceSchemaInvalid> {
    if attrs
        .iter()
        .any(|attr| matches!(attr.default, Some(LiteralValue::Number(value)) if !value.is_finite()))
    {
        return Err(SpaceSchemaInvalid::Name {
            name: name.to_string(),
            reason: "has a non-finite numeric default".into(),
        });
    }
    Ok(())
}

fn unsupported_item(namespace: &str, name: &str) -> SpaceSchemaInvalid {
    SpaceSchemaInvalid::Name {
        name: format!("{namespace}:{name}"),
        reason: "is outside the exact-space vocabulary".into(),
    }
}
