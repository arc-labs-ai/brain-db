//! Typed extraction vocabulary for a pinned space and declared vocabulary for namespace reads.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use brain_core::nodes::assertion::SlotRole;
use brain_core::nodes::assertion_derivation::{
    AssertionPredicateDef, AssertionRole, AssertionRoleBinding, AssertionSchema, DerivationError,
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, DetectionLabels, LabelGroupKind,
    RelationProjection, RoleMultiplicity, RoleValueKind, ScalarKind, SchemaViewLimits,
};
use brain_core::nodes::{AssertionKind, StructuralSlot};
use brain_core::{EntityTypeId, PredicateId, RelationTypeId};
use brain_protocol::schema::ast::{
    structural_slot_name, FactTypeAst, LabelGroupKind as GroupKindAst,
    RoleMultiplicity as MultiplicityAst, RoleValueShape, SubjectTypeDecl,
};
use brain_protocol::schema::validator::{predicate_surface_key, SCHEMA_NAME_MAX_LEN};

use crate::space_schema::{ActiveSchemaSnapshot, PredicateCardinality, PredicateDecl};

use brain_protocol::schema::{
    AttrType, CardinalityAst, EntityTypeDef, ObjectTypeDecl, PredicateDef, RelationTypeDef, Schema,
    SchemaItem, StatementKindAst,
};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use super::store::SchemaStoreError;
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::schema_version::{
    SchemaVersionRow, SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE,
};
use crate::tables::scope::DeclScope;

/// Registry IDs assigned to the qualified keys of a checked activation.
#[derive(Debug, Default)]
pub struct DeclaredSchemaIds {
    entities: BTreeMap<String, EntityTypeId>,
    predicates: BTreeMap<String, PredicateId>,
    relations: BTreeMap<String, RelationTypeId>,
}

impl DeclaredSchemaIds {
    pub fn new(
        entities: BTreeMap<String, EntityTypeId>,
        predicates: BTreeMap<String, PredicateId>,
        relations: BTreeMap<String, RelationTypeId>,
    ) -> Self {
        Self {
            entities,
            predicates,
            relations,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VocabularyError {
    #[error("active declaration {0:?} has no canonical ID")]
    MissingId(String),
    #[error("active declaration {0:?} has a zero canonical ID")]
    ZeroId(String),
    #[error("active declarations share a canonical ID at {0:?}")]
    DuplicateId(String),
    #[error("predicate surface {0:?} is declared more than once")]
    SurfaceConflict(String),
    #[error("predicate {0:?} has a role shape the assertion model cannot represent")]
    UnsupportedRole(String),
    #[error(transparent)]
    View(#[from] DerivationError),
}

/// A reciprocal declaration and the destination ordinal for each source role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InversePredicate {
    predicate: PredicateId,
    destinations: Box<[SlotRole]>,
}

impl InversePredicate {
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    pub fn destinations(&self) -> &[SlotRole] {
        &self.destinations
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredicateMatch<'a> {
    Declared {
        definition: &'a AssertionPredicateDef,
        cardinality: PredicateCardinality,
        inverse: Option<&'a InversePredicate>,
    },
    Unresolved,
}

/// The worker and owner vocabulary for one published schema generation.
#[derive(Debug)]
pub struct ActiveVocabulary {
    schema: Arc<AssertionSchema>,
    entities: BTreeMap<String, EntityTypeId>,
    entity_ids: BTreeSet<EntityTypeId>,
    surfaces: BTreeMap<String, PredicateId>,
    options: BTreeMap<PredicateId, PredicateOptions>,
}

#[derive(Debug)]
struct PredicateOptions {
    cardinality: PredicateCardinality,
    inverse: Option<InversePredicate>,
}

impl ActiveVocabulary {
    pub fn schema(&self) -> &Arc<AssertionSchema> {
        &self.schema
    }

    pub fn detection_labels(&self) -> &DetectionLabels {
        self.schema.detection_labels()
    }

    pub fn resolve_entity_type(&self, name: &str) -> Option<EntityTypeId> {
        self.entities.get(name).copied()
    }

    pub fn declares_entity_type(&self, id: EntityTypeId) -> bool {
        self.entity_ids.contains(&id)
    }

    /// Every entity type the active schema declares, in id order.
    pub fn declared_entity_types(&self) -> impl Iterator<Item = EntityTypeId> + '_ {
        self.entity_ids.iter().copied()
    }

    pub fn resolve_predicate(&self, surface: &str) -> PredicateMatch<'_> {
        let surface = surface.trim();
        let (namespace, local) = match surface.split_once(':') {
            Some((namespace, local)) => (Some(namespace), local.trim()),
            None => (None, surface),
        };
        if local.len() > SCHEMA_NAME_MAX_LEN * char::len_utf8(char::MAX)
            || namespace.is_some_and(|ns| ns.len() > brain_core::NAMESPACE_NAME_MAX_LEN)
        {
            return PredicateMatch::Unresolved;
        }
        let id = self
            .surfaces
            .get(local)
            .or_else(|| self.surfaces.get(&predicate_surface_key(local)));
        let Some(definition) = id.and_then(|id| self.schema.predicate(*id)) else {
            return PredicateMatch::Unresolved;
        };
        if let Some(namespace) = namespace {
            if !definition
                .key
                .split_once(':')
                .is_some_and(|(owner, _)| owner == namespace)
            {
                return PredicateMatch::Unresolved;
            }
        }
        let options = &self.options[&definition.id];
        PredicateMatch::Declared {
            definition,
            cardinality: options.cardinality,
            inverse: options.inverse.as_ref(),
        }
    }

    pub fn inverse(&self, id: PredicateId) -> Option<&InversePredicate> {
        self.options.get(&id)?.inverse.as_ref()
    }

    /// Binds only IDs whose qualified names are present in the validated snapshot.
    pub fn from_snapshot(
        snapshot: &ActiveSchemaSnapshot,
        ids: &DeclaredSchemaIds,
        limits: SchemaViewLimits,
    ) -> Result<Self, VocabularyError> {
        let mut budget = ViewBudget(limits);
        let mut entities = BTreeMap::new();
        let mut relation_ids = BTreeMap::new();
        let mut predicates = BTreeMap::new();
        let mut groups = Vec::new();
        for item in snapshot.declarations() {
            match item {
                SchemaItem::EntityType(decl) => {
                    budget.entry(&decl.name)?;
                    entities.insert(decl.name.as_str(), canonical_id(&ids.entities, &decl.name)?);
                }
                SchemaItem::RelationType(decl) => {
                    budget.entry(&decl.name)?;
                    relation_ids.insert(
                        decl.name.as_str(),
                        canonical_id(&ids.relations, &decl.name)?,
                    );
                }
                SchemaItem::Predicate(decl) => {
                    budget.entry(&decl.name)?;
                    predicates.insert(
                        decl.name.as_str(),
                        (canonical_id(&ids.predicates, &decl.name)?, decl),
                    );
                }
                SchemaItem::DetectionLabelGroup(group) => groups.push(group),
                SchemaItem::Extractor(_) | SchemaItem::Kind(_) => {}
            }
        }
        check_canonical_ids(entities.iter().map(|(&key, &id)| (key, id.raw())))?;
        check_canonical_ids(relation_ids.iter().map(|(&key, &id)| (key, id.raw())))?;
        check_canonical_ids(predicates.iter().map(|(&key, &(id, _))| (key, id.raw())))?;

        groups.sort_unstable_by_key(|group| group.name.as_str());
        let mut ordinal = 0;
        let mut detection = Vec::new();
        for group in groups {
            budget.entry(&group.name)?;
            let mut labels = Vec::new();
            for label in &group.labels {
                budget.entry(&label.key)?;
                budget.text(&label.prompt)?;
                let id = DetectionLabelId(
                    u16::try_from(ordinal).map_err(|_| DerivationError::SchemaLimit)?,
                );
                ordinal += 1;
                let entity_type = label
                    .entity_type
                    .as_deref()
                    .map(|name| active_id(&entities, name))
                    .transpose()?;
                labels.push(DetectionLabel {
                    id,
                    key: label.key.as_str().into(),
                    prompt: label.prompt.as_str().into(),
                    entity_type,
                });
            }
            detection.push(DetectionLabelGroup {
                key: group.name.as_str().into(),
                kind: group_kind(group.kind),
                labels: labels.into_boxed_slice(),
            });
        }

        let mut definitions = Vec::new();
        let mut surfaces = BTreeMap::new();
        let mut options = BTreeMap::new();
        for (&key, &(id, predicate)) in &predicates {
            let (_, local) = key.split_once(':').ok_or(DerivationError::SchemaShape)?;
            for surface in
                std::iter::once(local).chain(predicate.aliases.iter().map(String::as_str))
            {
                let normalized = predicate_surface_key(surface);
                budget.entry(&normalized)?;
                if surfaces.insert(normalized.clone(), id).is_some() {
                    return Err(VocabularyError::SurfaceConflict(normalized));
                }
            }
            let roles = compile_roles(predicate, &entities, &mut budget)?;
            let relation = predicate
                .relation
                .as_ref()
                .map(|relation| {
                    Ok::<_, VocabularyError>(RelationProjection {
                        relation_type: active_id(&relation_ids, &relation.relation_type)?,
                        from_role: PredicateDecl::role_ordinal(predicate, &relation.from_role)?,
                        to_role: PredicateDecl::role_ordinal(predicate, &relation.to_role)?,
                    })
                })
                .transpose()?;
            let mut kinds = Vec::new();
            for kind in predicate
                .resolved_fact_types()
                .iter()
                .copied()
                .map(assertion_kind)
            {
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
            let description = predicate
                .description
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty());
            if let Some(description) = description {
                budget.text(description)?;
            }
            budget.entries(kinds.len())?;
            budget.entries(1)?;
            let inverse = if let Some(inverse) = &predicate.inverse {
                budget.entries(1)?;
                budget.entries(inverse.roles.len())?;
                let &(target, target_decl) = predicates
                    .get(inverse.predicate.as_str())
                    .ok_or(DerivationError::SchemaShape)?;
                let destinations = inverse
                    .roles
                    .iter()
                    .map(|role| PredicateDecl::role_ordinal(target_decl, role))
                    .collect::<Result<Box<[_]>, _>>()?;
                Some(InversePredicate {
                    predicate: target,
                    destinations,
                })
            } else {
                None
            };
            options.insert(
                id,
                PredicateOptions {
                    cardinality: PredicateCardinality::of(predicate),
                    inverse,
                },
            );
            definitions.push(AssertionPredicateDef {
                id,
                key: key.into(),
                description: description.map(Into::into),
                aliases: predicate
                    .aliases
                    .iter()
                    .map(|alias| alias.as_str().into())
                    .collect(),
                roles,
                kinds: kinds.into_boxed_slice(),
                relation,
            });
        }
        let schema = AssertionSchema::new(
            snapshot.generation_id(),
            detection.into_boxed_slice(),
            definitions.into_boxed_slice(),
            limits,
        )?;
        Ok(Self {
            schema: Arc::new(schema),
            entity_ids: entities.values().copied().collect(),
            entities: entities
                .into_iter()
                .flat_map(|(key, id)| {
                    let local = key.rsplit_once(':').map_or(key, |(_, name)| name);
                    [(key.to_owned(), id), (local.to_owned(), id)]
                })
                .collect(),
            surfaces,
            options,
        })
    }
}

fn canonical_id<T: Copy>(ids: &BTreeMap<String, T>, name: &str) -> Result<T, VocabularyError> {
    ids.get(name)
        .copied()
        .ok_or_else(|| VocabularyError::MissingId(name.to_owned()))
}

fn active_id<T: Copy>(ids: &BTreeMap<&str, T>, name: &str) -> Result<T, VocabularyError> {
    ids.get(name)
        .copied()
        .ok_or_else(|| VocabularyError::MissingId(name.to_owned()))
}

fn check_canonical_ids<'a>(
    ids: impl Iterator<Item = (&'a str, u32)>,
) -> Result<(), VocabularyError> {
    let mut seen = BTreeSet::new();
    for (key, id) in ids {
        if id == 0 {
            return Err(VocabularyError::ZeroId(key.to_owned()));
        }
        if !seen.insert(id) {
            return Err(VocabularyError::DuplicateId(key.to_owned()));
        }
    }
    Ok(())
}

struct ViewBudget(SchemaViewLimits);

impl ViewBudget {
    fn entries(&mut self, count: usize) -> Result<(), DerivationError> {
        self.0.max_entries = self
            .0
            .max_entries
            .checked_sub(count)
            .ok_or(DerivationError::SchemaLimit)?;
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), DerivationError> {
        self.0.max_text_bytes = self
            .0
            .max_text_bytes
            .checked_sub(text.len())
            .ok_or(DerivationError::SchemaLimit)?;
        Ok(())
    }

    fn entry(&mut self, text: &str) -> Result<(), DerivationError> {
        self.entries(1)?;
        self.text(text)
    }
}

fn compile_roles(
    predicate: &PredicateDef,
    entities: &BTreeMap<&str, EntityTypeId>,
    budget: &mut ViewBudget,
) -> Result<Box<[AssertionRole]>, VocabularyError> {
    if !predicate.roles.is_empty() {
        return predicate
            .roles
            .iter()
            .map(|role| {
                budget.entry(&role.name)?;
                let members = match &role.shape {
                    RoleValueShape::Union(members) => members.as_slice(),
                    shape => std::slice::from_ref(shape),
                };
                let value_kinds = members
                    .iter()
                    .map(|member| match member {
                        RoleValueShape::Entity(target) => {
                            budget.entries(1)?;
                            Ok(RoleValueKind::Entity(active_id(entities, target)?))
                        }
                        RoleValueShape::Scalar(kind) => scalar_kind(kind, predicate, budget),
                        RoleValueShape::Quantity => {
                            budget.entries(1)?;
                            Ok(RoleValueKind::Quantity)
                        }
                        RoleValueShape::Union(_) => Err(DerivationError::SchemaShape.into()),
                    })
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(AssertionRole {
                    name: role.name.as_str().into(),
                    multiplicity: match role.multiplicity {
                        MultiplicityAst::Required => RoleMultiplicity::Required,
                        MultiplicityAst::Optional => RoleMultiplicity::Optional,
                    },
                    value_kinds,
                    binding: PredicateDecl::role_binding(predicate, role)?,
                })
            })
            .collect();
    }
    budget.entry("subject")?;
    budget.entry("object")?;
    let subject = match &predicate.subject {
        Some(SubjectTypeDecl::Entity { entity_type }) => {
            entity_kinds(entity_type, entities, budget)?
        }
        _ => entity_kinds("Any", entities, budget)?,
    };
    let object = match &predicate.object {
        ObjectTypeDecl::Entity { entity_type } => entity_kinds(entity_type, entities, budget)?,
        ObjectTypeDecl::Any if predicate.kind == StatementKindAst::Relation => {
            entity_kinds("Any", entities, budget)?
        }
        ObjectTypeDecl::Any => Box::new([scalar_kind(&AttrType::Text, predicate, budget)?]),
        ObjectTypeDecl::Value { value_type } => {
            Box::new([scalar_kind(value_type, predicate, budget)?])
        }
        ObjectTypeDecl::Memory | ObjectTypeDecl::Statement => {
            return Err(VocabularyError::UnsupportedRole(predicate.name.clone()))
        }
    };
    Ok(Box::new([
        AssertionRole {
            name: "subject".into(),
            multiplicity: RoleMultiplicity::Required,
            value_kinds: subject,
            binding: Some(AssertionRoleBinding {
                slot: StructuralSlot::Subject,
                quantity_of: None,
            }),
        },
        AssertionRole {
            name: "object".into(),
            multiplicity: RoleMultiplicity::Required,
            value_kinds: object,
            binding: Some(AssertionRoleBinding {
                slot: StructuralSlot::Object,
                quantity_of: None,
            }),
        },
    ]))
}

fn entity_kinds(
    target: &str,
    entities: &BTreeMap<&str, EntityTypeId>,
    budget: &mut ViewBudget,
) -> Result<Box<[RoleValueKind]>, VocabularyError> {
    // protocol-token: the schema language's Any type
    if target == "Any" {
        budget.entries(entities.len())?;
        return Ok(entities
            .values()
            .copied()
            .map(RoleValueKind::Entity)
            .collect());
    }
    budget.entries(1)?;
    Ok(Box::new([RoleValueKind::Entity(active_id(
        entities, target,
    )?)]))
}

fn scalar_kind(
    kind: &AttrType,
    predicate: &PredicateDef,
    budget: &mut ViewBudget,
) -> Result<RoleValueKind, VocabularyError> {
    budget.entries(1)?;
    let scalar = match kind {
        AttrType::Text => ScalarKind::Text,
        AttrType::Number => ScalarKind::Number,
        AttrType::Bool => ScalarKind::Bool,
        AttrType::Date => ScalarKind::Date,
        AttrType::Timestamp => ScalarKind::Timestamp,
        AttrType::Enum { variants } => {
            budget.entries(variants.len())?;
            for variant in variants {
                budget.text(variant)?;
            }
            return Ok(RoleValueKind::Enum(
                variants
                    .iter()
                    .map(|variant| variant.as_str().into())
                    .collect(),
            ));
        }
        AttrType::Ref { .. } => {
            return Err(VocabularyError::UnsupportedRole(predicate.name.clone()))
        }
    };
    Ok(RoleValueKind::Scalar(scalar))
}

const fn assertion_kind(kind: FactTypeAst) -> AssertionKind {
    match kind {
        FactTypeAst::Event => AssertionKind::Event,
        FactTypeAst::State
        | FactTypeAst::Preference
        | FactTypeAst::Attribute
        | FactTypeAst::Relationship
        | FactTypeAst::Rule => AssertionKind::State,
    }
}

const fn group_kind(kind: GroupKindAst) -> LabelGroupKind {
    match kind {
        GroupKindAst::Entity => LabelGroupKind::Entity,
        GroupKindAst::TimeExpression => LabelGroupKind::TimeExpression,
        GroupKindAst::Quantity => LabelGroupKind::Quantity,
        GroupKindAst::ActionState => LabelGroupKind::ActionState,
        GroupKindAst::Qualifier => LabelGroupKind::Qualifier,
    }
}

/// The predicates and relation types a namespace's ACTIVE user schema
/// declares, each list sorted by local name (so lookups can binary-search
/// and the rendered prompt block is byte-stable across cycles).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeclaredVocabulary {
    pub namespace: String,
    pub version: u32,
    pub predicates: Vec<PredicateDef>,
    pub relation_types: Vec<RelationTypeDef>,
    /// The namespace's own entity types, shown with their attributes so the
    /// model knows what each is (the DSL has no entity-type description).
    pub entity_types: Vec<EntityTypeDef>,
}

impl DeclaredVocabulary {
    /// Build the view from a decoded schema AST. Entries are sorted by
    /// local name; a duplicate name (the validator rejects these, but be
    /// defensive) keeps the first declaration.
    #[must_use]
    pub fn from_schema(schema: &Schema, version: u32) -> Self {
        let mut predicates: Vec<PredicateDef> = Vec::new();
        let mut relation_types: Vec<RelationTypeDef> = Vec::new();
        let mut entity_types: Vec<EntityTypeDef> = Vec::new();
        for item in &schema.items {
            match item {
                SchemaItem::Predicate(p) => predicates.push(p.clone()),
                SchemaItem::RelationType(r) => relation_types.push(r.clone()),
                SchemaItem::EntityType(e) => entity_types.push(e.clone()),
                SchemaItem::Extractor(_)
                | SchemaItem::Kind(_)
                | SchemaItem::DetectionLabelGroup(_) => {}
            }
        }
        entity_types.sort_by(|a, b| a.name.cmp(&b.name));
        entity_types.dedup_by(|a, b| a.name == b.name);
        predicates.sort_by(|a, b| a.name.cmp(&b.name));
        predicates.dedup_by(|a, b| a.name == b.name);
        relation_types.sort_by(|a, b| a.name.cmp(&b.name));
        relation_types.dedup_by(|a, b| a.name == b.name);
        Self {
            namespace: schema.namespace.clone(),
            version,
            predicates,
            relation_types,
            entity_types,
        }
    }

    /// True when the schema declares neither predicates nor relation types
    /// (e.g. an entity-types-only schema) — nothing for the extractor to
    /// resolve onto or advertise.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.predicates.is_empty() && self.relation_types.is_empty() && self.entity_types.is_empty()
    }

    /// The declared predicate with local name `name`, if any.
    #[must_use]
    pub fn predicate(&self, name: &str) -> Option<&PredicateDef> {
        self.predicates
            .binary_search_by(|p| p.name.as_str().cmp(name))
            .ok()
            .map(|i| &self.predicates[i])
    }

    /// The declared relation type with local name `name`, if any.
    #[must_use]
    pub fn relation_type(&self, name: &str) -> Option<&RelationTypeDef> {
        self.relation_types
            .binary_search_by(|r| r.name.as_str().cmp(name))
            .ok()
            .map(|i| &self.relation_types[i])
    }

    /// Whether a claim of the declared predicate `name` holds for at most one
    /// subject per object: the predicate files a relation type of this
    /// vocabulary whose cardinality gives each target one source
    /// (`one-to-one`, `one-to-many`). A claim's subject is the relation's
    /// source and its object the target. An undeclared predicate, one filing
    /// no relation, or one filing another namespace's relation type holds
    /// for any number of subjects.
    ///
    /// - `primary_physician_of` filing `one-to-many` `attends` → one physician
    ///   per patient: true.
    /// - `prescribed` filing `many-to-many` `prescribes`, or filing no
    ///   relation → false.
    #[must_use]
    pub fn one_subject_per_object(&self, name: &str) -> bool {
        let Some(relation) = self
            .predicate(name)
            .and_then(|predicate| predicate.relation.as_ref())
        else {
            return false;
        };
        let local = match relation.relation_type.split_once(':') {
            Some((namespace, local)) if namespace == self.namespace => local,
            Some(_) => return false,
            None => relation.relation_type.as_str(),
        };
        self.relation_type(local).is_some_and(|relation| {
            matches!(
                relation.cardinality,
                CardinalityAst::OneToOne | CardinalityAst::OneToMany
            )
        })
    }

    /// Render the vocabulary as an LLM-prompt block. Deterministic: entries
    /// are emitted in local-name order, predicates before relation types.
    /// Empty string when there is nothing declared.
    ///
    /// ```text
    /// Schema-declared vocabulary for namespace `acme` — ...
    /// Predicates (`qname (kind, object): description`):
    /// - acme:blocked_by (Fact, Value<text>): What blocks a build.
    /// Relation types — entity-to-entity links; ... (`qname (from -> to, cardinality): description`):
    /// - acme:clones (CloneEnv -> TargetApp, many-to-one)
    /// ```
    #[must_use]
    pub fn render_prompt_block(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let ns = self.namespace.as_str();
        let mut out = String::new();
        out.push_str("Schema-declared vocabulary for namespace `");
        out.push_str(ns);
        out.push_str("`\nPrefer a compatible declared predicate to an open sense. Match aliases before definitions and apply the declared role constraints. Keep the cited fact open when no declaration fits.\n");
        if !self.entity_types.is_empty() {
            out.push_str(
                "Apply these entity types to matching mentions. Other mentions keep an open or absent type.\n",
            );
            for e in &self.entity_types {
                out.push_str("- ");
                out.push_str(ns);
                out.push(':');
                out.push_str(&e.name);
                if !e.attributes.is_empty() {
                    out.push_str(" (attributes: ");
                    let names: Vec<&str> = e.attributes.iter().map(|a| a.name.as_str()).collect();
                    out.push_str(&names.join(", "));
                    out.push(')');
                }
                out.push('\n');
            }
        }
        if !self.predicates.is_empty() {
            out.push_str("Predicates (`qname (kind, object): description`):\n");
            for p in &self.predicates {
                out.push_str("- ");
                out.push_str(ns);
                out.push(':');
                out.push_str(&p.name);
                out.push_str(" (");
                out.push_str(kind_label(p.kind));
                out.push_str(", ");
                out.push_str(&object_label(&p.object));
                if p.resolved_stateful() {
                    out.push_str(", single-valued: a newer value replaces the old");
                }
                if p.volatile {
                    out.push_str(", volatile");
                }
                out.push(')');
                push_description(&mut out, p.description.as_deref());
                out.push('\n');
                if !p.aliases.is_empty() {
                    out.push_str("  Aliases: ");
                    out.push_str(&p.aliases.join(", "));
                    out.push('\n');
                }
                for role in &p.roles {
                    out.push_str("  - ");
                    out.push_str(&role.name);
                    out.push_str(match role.multiplicity {
                        MultiplicityAst::Required => ": required ",
                        MultiplicityAst::Optional => ": optional ",
                    });
                    out.push_str(&role_shape_label(&role.shape));
                    if let Some(slot) = role.slot {
                        out.push_str(" slot ");
                        out.push_str(structural_slot_name(slot));
                    }
                    if let Some(of) = &role.quantity_of {
                        out.push_str(" of ");
                        out.push_str(of);
                    }
                    out.push('\n');
                }
                if let Some(projection) = &p.relation {
                    out.push_str("  Projection: ");
                    out.push_str(&projection.relation_type);
                    out.push_str(" (");
                    out.push_str(&projection.from_role);
                    out.push_str(" -> ");
                    out.push_str(&projection.to_role);
                    out.push_str(")\n");
                }
                if let Some(inverse) = &p.inverse {
                    out.push_str("  Inverse: ");
                    out.push_str(&inverse.predicate);
                    out.push_str(" (");
                    out.push_str(&inverse.roles.join(", "));
                    out.push_str(")\n");
                }
            }
        }
        if !self.relation_types.is_empty() {
            out.push_str("Relation projections use the declared endpoint types and direction.\n");
            for r in &self.relation_types {
                out.push_str("- ");
                out.push_str(ns);
                out.push(':');
                out.push_str(&r.name);
                out.push_str(" (");
                out.push_str(&r.from_type);
                out.push_str(" -> ");
                out.push_str(&r.to_type);
                out.push_str(", ");
                out.push_str(cardinality_label(r.cardinality));
                if r.symmetric {
                    out.push_str(", symmetric");
                }
                out.push(')');
                push_description(&mut out, r.description.as_deref());
                out.push('\n');
            }
        }
        out
    }
}

fn push_description(out: &mut String, description: Option<&str>) {
    if let Some(d) = description.map(str::trim).filter(|d| !d.is_empty()) {
        out.push_str(": ");
        // Keep one bullet per line even if a description spans lines.
        out.push_str(&d.replace(['\n', '\r'], " "));
    }
}

fn kind_label(k: StatementKindAst) -> &'static str {
    match k {
        StatementKindAst::Fact => "Fact",
        StatementKindAst::Preference => "Preference",
        StatementKindAst::Event => "Event",
        StatementKindAst::Attribute => "Attribute",
        StatementKindAst::Relation => "Relation",
        StatementKindAst::Directive => "Directive",
        StatementKindAst::Any => "any-kind",
    }
}

fn cardinality_label(c: CardinalityAst) -> &'static str {
    match c {
        CardinalityAst::OneToOne => "one-to-one",
        CardinalityAst::OneToMany => "one-to-many",
        CardinalityAst::ManyToOne => "many-to-one",
        CardinalityAst::ManyToMany => "many-to-many",
    }
}

fn attr_label(a: &AttrType) -> String {
    match a {
        AttrType::Text => "text".to_string(),
        AttrType::Number => "number".to_string(),
        AttrType::Bool => "bool".to_string(),
        AttrType::Date => "date".to_string(),
        AttrType::Timestamp => "timestamp".to_string(),
        AttrType::Enum { variants } => format!("enum[{}]", variants.join("|")),
        AttrType::Ref { target } => format!("ref {target}"),
    }
}

fn role_shape_label(shape: &RoleValueShape) -> String {
    match shape {
        RoleValueShape::Entity(entity_type) => format!("Entity<{entity_type}>"),
        RoleValueShape::Scalar(attr) => attr_label(attr),
        RoleValueShape::Quantity => "quantity".into(),
        RoleValueShape::Union(arms) => arms
            .iter()
            .map(role_shape_label)
            .collect::<Vec<_>>()
            .join(" | "),
    }
}

fn object_label(o: &ObjectTypeDecl) -> String {
    match o {
        ObjectTypeDecl::Value { value_type } => format!("Value<{}>", attr_label(value_type)),
        ObjectTypeDecl::Entity { entity_type } => format!("Entity<{entity_type}>"),
        ObjectTypeDecl::Memory => "Memory".to_string(),
        ObjectTypeDecl::Statement => "Statement".to_string(),
        ObjectTypeDecl::Any => "Any".to_string(),
    }
}

fn decode_row(namespace: &str, row: &SchemaVersionRow) -> Option<DeclaredVocabulary> {
    match serde_json::from_slice::<Schema>(&row.source) {
        // Defensive: the row is keyed by namespace, but never hand back a
        // vocabulary whose AST claims a different one.
        Ok(schema) if schema.namespace == namespace => {
            Some(DeclaredVocabulary::from_schema(&schema, row.version))
        }
        Ok(_) => None,
        Err(e) => {
            tracing::warn!(
                target: "brain_metadata::schema",
                namespace,
                version = row.version,
                error = %e,
                "active schema AST failed to decode; treating namespace as undeclared",
            );
            None
        }
    }
}

/// The vocabulary one scope declares, resolved narrowest-first: the space's
/// own document, then the namespace-wide one.
///
/// A space that uploaded no document of its own sees the tenant's, which is
/// what keeps an overlay additive rather than isolating.
///
/// # Errors
/// Propagates a schema-store read failure.
pub fn declared_vocabulary(
    rtxn: &ReadTransaction,
    scope: DeclScope<'_>,
) -> Result<Option<DeclaredVocabulary>, SchemaStoreError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(None);
    }
    let active = rtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
    let versions = rtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
    let mut found: Option<SchemaVersionRow> = None;
    for sp in crate::tables::scope::space_chain(space) {
        let Some(version) = active.get(&(namespace, sp))?.map(|g| g.value()) else {
            continue;
        };
        if let Some(row) = versions.get(&(namespace, sp, version))?.map(|g| g.value()) {
            found = Some(row);
            break;
        }
    }
    let Some(row) = found else {
        return Ok(None);
    };
    Ok(decode_row(namespace, &row).filter(|v| !v.is_empty()))
}

/// Write-transaction counterpart to [`declared_vocabulary`].
///
/// # Errors
/// Propagates a schema-store read failure.
pub fn declared_vocabulary_wtxn(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
) -> Result<Option<DeclaredVocabulary>, SchemaStoreError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(None);
    }
    let row = {
        let active = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
        let versions = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
        let mut found: Option<SchemaVersionRow> = None;
        for sp in crate::tables::scope::space_chain(space) {
            let Some(version) = active.get(&(namespace, sp))?.map(|g| g.value()) else {
                continue;
            };
            if let Some(r) = versions.get(&(namespace, sp, version))?.map(|g| g.value()) {
                found = Some(r);
                break;
            }
        }
        found
    };
    let Some(row) = row else {
        return Ok(None);
    };
    Ok(decode_row(namespace, &row).filter(|v| !v.is_empty()))
}

// ---------------------------------------------------------------------------
// Per-namespace entity-type label sets.
//
// Entity types live in ONE flat, namespaceless registry (see
// `crate::entity::types`), so the registry alone cannot say which tenant a
// type belongs to. The declaring namespace is recovered from the ACTIVE
// schema documents instead: a type some OTHER user namespace declares — and
// that neither the system schema nor the memory's own namespace declares —
// is that tenant's private vocabulary and must not reach this namespace's
// extraction prompt or classifier labels.
// ---------------------------------------------------------------------------

/// Entity-type names declared by every namespace with an active schema
/// (including the system `brain` namespace), keyed by namespace. A schema
/// row that fails to decode contributes nothing (its types are then treated
/// as unowned — visible — rather than failing extraction).
fn declared_entity_types_by_namespace(
    rtxn: &ReadTransaction,
) -> Result<std::collections::HashMap<String, std::collections::HashSet<String>>, SchemaStoreError>
{
    let mut out = std::collections::HashMap::new();
    let active = rtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
    let versions = rtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
    for entry in active.iter()? {
        let (k, v) = entry?;
        // The key carries the scope. A namespace's declared set is the UNION
        // across its scopes: a type one of its spaces declared is still that
        // tenant's, and treating it as foreign would hide a space's own
        // vocabulary from its extractor.
        let (ns, space) = k.value();
        let ns = ns.to_string();
        let version = v.value();
        let Some(row) = versions
            .get(&(ns.as_str(), space, version))?
            .map(|g| g.value())
        else {
            continue;
        };
        let Ok(schema) = serde_json::from_slice::<Schema>(&row.source) else {
            continue;
        };
        let names: std::collections::HashSet<String> = schema
            .items
            .iter()
            .filter_map(|i| match i {
                SchemaItem::EntityType(e) => Some(e.name.clone()),
                _ => None,
            })
            .collect();
        out.insert(ns, names);
    }
    Ok(out)
}

/// Write-transaction counterpart to [`declared_entity_type_names`], for the
/// extractor's apply pass, which resolves entity types inside its wtxn.
///
/// # Errors
/// Propagates a schema-store read failure.
pub fn declared_entity_type_names_wtxn(
    wtxn: &WriteTransaction,
    namespace: &str,
) -> Result<std::collections::HashSet<String>, SchemaStoreError> {
    let mut out = std::collections::HashSet::new();
    let rows: Vec<(String, [u8; 16], u32)> = {
        let active = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
        let mut v = Vec::new();
        for entry in active.iter()? {
            let (k, val) = entry?;
            let (ns, space) = k.value();
            let ns = ns.to_string();
            // Every scope of the system namespace and of this one. A type a
            // space declared counts as declared for its tenant.
            if ns == SYSTEM_SCHEMA_NAMESPACE || ns == namespace {
                v.push((ns, space, val.value()));
            }
        }
        v
    };
    let versions = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
    for (ns, space, version) in rows {
        let Some(row) = versions
            .get(&(ns.as_str(), space, version))?
            .map(|g| g.value())
        else {
            continue;
        };
        let Ok(schema) = serde_json::from_slice::<Schema>(&row.source) else {
            continue;
        };
        out.extend(schema.items.iter().filter_map(|i| match i {
            SchemaItem::EntityType(e) => Some(e.name.clone()),
            _ => None,
        }));
    }
    Ok(out)
}

/// Entity-type names a namespace's extraction may legitimately produce: the
/// system schema's built-ins plus the namespace's own declarations.
///
/// An extracted entity whose type is in neither set was asked for by nobody.
/// The extractor coins such a type from a single sentence and
/// `resolver::resolve_entity_type` interns it into the tenant's namespace
/// instead of discarding the candidate, so it never appears in a drop count
/// and the registry carries a row for it from then on. Counting entities
/// against this set is what makes that noise measurable.
///
/// Distinct from the "visible" set [`entity_type_labels_for_namespaces`]
/// computes: that one deliberately includes types no schema claims, because
/// it tells the classifier what it may emit.
///
/// A namespace with no active schema gets the built-ins alone — everything
/// else its extraction produces is unprompted. The system namespace gets the
/// built-ins and nothing more.
///
/// # Errors
/// Propagates a schema-store read failure.
pub fn declared_entity_type_names(
    rtxn: &ReadTransaction,
    namespace: &str,
) -> Result<std::collections::HashSet<String>, SchemaStoreError> {
    let by_ns = declared_entity_types_by_namespace(rtxn)?;
    let mut out = by_ns
        .get(SYSTEM_SCHEMA_NAMESPACE)
        .cloned()
        .unwrap_or_default();
    if namespace != SYSTEM_SCHEMA_NAMESPACE {
        if let Some(own) = by_ns.get(namespace) {
            out.extend(own.iter().cloned());
        }
    }
    Ok(out)
}

/// Entity-type classifier labels (`brain:<Name>`, stable id-order — the
/// same surface as [`crate::entity_type_label_qnames`]) visible to memories
/// of each requested namespace: Brain's built-in (system schema) types, the
/// namespace's own declared types, and any type no user schema claims
/// (e.g. implicitly interned ones) — but never a type declared only by
/// ANOTHER user namespace. The system `brain` namespace sees built-ins and
/// unclaimed types only.
///
/// Computed for a whole batch from one snapshot: the schema documents are
/// decoded once, not once per namespace.
pub fn entity_type_labels_for_namespaces(
    rtxn: &ReadTransaction,
    namespaces: &[&str],
) -> Result<std::collections::HashMap<String, Vec<String>>, SchemaStoreError> {
    let all = crate::entity::types::entity_type_label_qnames(rtxn)
        .map_err(|e| SchemaStoreError::Encode(format!("entity types: {e}")))?;
    let declared = declared_entity_types_by_namespace(rtxn)?;
    let empty = std::collections::HashSet::new();
    let system = declared.get(SYSTEM_SCHEMA_NAMESPACE).unwrap_or(&empty);
    let mut out = std::collections::HashMap::new();
    for &ns in namespaces {
        if out.contains_key(ns) {
            continue;
        }
        let own = declared.get(ns).unwrap_or(&empty);
        let foreign: std::collections::HashSet<&str> = declared
            .iter()
            .filter(|(other, _)| other.as_str() != ns && other.as_str() != SYSTEM_SCHEMA_NAMESPACE)
            .flat_map(|(_, names)| names.iter().map(String::as_str))
            .filter(|n| !own.contains(*n) && !system.contains(*n))
            .collect();
        let labels: Vec<String> = all
            .iter()
            .filter(|label| {
                let bare = label.strip_prefix("brain:").unwrap_or(label);
                !foreign.contains(bare)
            })
            .cloned()
            .collect();
        out.insert(ns.to_string(), labels);
    }
    Ok(out)
}

/// Render an entity-type label set as the `{DECLARED_ENTITY_TYPES}` prompt
/// block — one `- <label>` bullet per type, lexicographically sorted so the
/// block (and any prompt-cache key over it) is deterministic. Same format as
/// [`crate::render_declared_entity_types_block`].
#[must_use]
pub fn render_entity_type_labels_block(labels: &[String]) -> String {
    let mut sorted: Vec<&str> = labels.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let mut out = String::new();
    for label in sorted {
        out.push_str("- ");
        out.push_str(label);
        out.push('\n');
    }
    out
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::schema::store::schema_upload;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn upload(db: &redb::Database, src: &str) {
        let parsed = brain_protocol::schema::parse_schema(src).expect("parse");
        let validated = brain_protocol::schema::validate(&parsed).expect("validate");
        let wtxn = db.begin_write().unwrap();
        schema_upload(&wtxn, &validated, crate::tables::scope::SPACE_BASE, NOW).unwrap();
        wtxn.commit().unwrap();
    }

    const ACME: &str = r#"
namespace acme

define entity_type Widget { attributes {} }

define predicate success_rate {
    kind: Fact
    object: Value<number>
    description: "Fraction of runs that succeeded."
}

define predicate blocked_by {
    kind: Fact
    object: Value<text>
}

define relation_type clones {
    from: Widget
    to: Widget
    cardinality: many-to-one
}
"#;

    #[test]
    fn declared_vocabulary_excludes_the_system_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        crate::system_schema::seed_system_schema(&db).unwrap();
        let txn = db.begin_read().unwrap();
        assert!(
            declared_vocabulary(&txn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn declared_vocabulary_reads_active_schema_sorted() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        upload(&db, ACME);
        let rtxn = db.begin_read().unwrap();
        let v = declared_vocabulary(&rtxn, DeclScope::base("acme"))
            .unwrap()
            .expect("declared");
        assert_eq!(v.namespace, "acme");
        let names: Vec<&str> = v.predicates.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["blocked_by", "success_rate"]);
        assert!(v.predicate("success_rate").is_some());
        assert!(v.predicate("works_at").is_none());
        assert!(v.relation_type("clones").is_some());
        assert!(v.relation_type("blocked_by").is_none());
    }

    #[test]
    fn declared_vocabulary_is_namespace_isolated() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        upload(&db, ACME);
        let rtxn = db.begin_read().unwrap();
        // Another namespace, the system namespace, and an unknown one all
        // see nothing of acme's vocabulary.
        assert!(declared_vocabulary(&rtxn, DeclScope::base("globex"))
            .unwrap()
            .is_none());
        assert!(
            declared_vocabulary(&rtxn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))
                .unwrap()
                .is_none()
        );
        drop(rtxn);
        let wtxn = db.begin_write().unwrap();
        assert!(declared_vocabulary_wtxn(&wtxn, DeclScope::base("globex"))
            .unwrap()
            .is_none());
        assert!(declared_vocabulary_wtxn(&wtxn, DeclScope::base("acme"))
            .unwrap()
            .is_some());
    }

    #[test]
    fn render_prompt_block_is_deterministic_and_typed() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        upload(&db, ACME);
        let rtxn = db.begin_read().unwrap();
        let v = declared_vocabulary(&rtxn, DeclScope::base("acme"))
            .unwrap()
            .unwrap();
        let block = v.render_prompt_block();
        assert_eq!(block, v.render_prompt_block(), "stable across calls");
        assert!(
            block.contains(
                "- acme:success_rate (Fact, Value<number>): Fraction of runs that succeeded.\n"
            ),
            "{block}"
        );
        assert!(
            block.contains("- acme:blocked_by (Fact, Value<text>)\n"),
            "{block}"
        );
        assert!(
            block.contains("- acme:clones (Widget -> Widget, many-to-one)\n"),
            "{block}"
        );
        // Predicates are sorted by name; relation types follow predicates.
        let blocked = block.find("acme:blocked_by").unwrap();
        let rate = block.find("acme:success_rate").unwrap();
        let clones = block.find("acme:clones").unwrap();
        assert!(blocked < rate && rate < clones, "{block}");
    }

    const GLOBEX: &str = r#"
namespace globex
define entity_type Invoice { attributes {} }
"#;

    #[test]
    fn entity_type_labels_are_scoped_per_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        crate::seed_system_schema(&db).unwrap();
        upload(&db, ACME);
        upload(&db, GLOBEX);
        let rtxn = db.begin_read().unwrap();
        let by_ns =
            entity_type_labels_for_namespaces(&rtxn, &["acme", "globex", "brain", "unknown"])
                .unwrap();
        let has = |ns: &str, label: &str| by_ns[ns].iter().any(|l| l == label);
        // Each tenant sees its own types and never the other's.
        assert!(has("acme", "brain:Widget"));
        assert!(
            !has("acme", "brain:Invoice"),
            "acme must not see globex's Invoice"
        );
        assert!(has("globex", "brain:Invoice"));
        assert!(
            !has("globex", "brain:Widget"),
            "globex must not see acme's Widget"
        );
        // The system namespace and an unschema'd one see neither.
        for ns in ["brain", "unknown"] {
            assert!(by_ns[ns].is_empty(), "{ns}");
        }
        let block = render_entity_type_labels_block(&by_ns["acme"]);
        assert!(block.contains("- brain:Widget\n"), "{block}");
        assert!(!block.contains("Invoice"), "{block}");
    }

    #[test]
    fn render_prompt_block_explains_types_and_single_valued_predicates() {
        let schema = brain_protocol::schema::parse_schema(
            "namespace acme\n\
             define entity_type CloneEnv { attributes { status: text optional framework: text optional } }\n\
             define predicate env_status { kind: Fact object: Value<text> stateful: true }\n\
             define predicate note { kind: Fact object: Value<text> }\n",
        )
        .unwrap();
        let block = DeclaredVocabulary::from_schema(&schema, 1).render_prompt_block();
        assert!(
            block.contains("- acme:CloneEnv (attributes: status, framework)\n"),
            "{block}"
        );
        assert!(
            block.contains("- acme:env_status (Fact, Value<text>, single-valued: a newer value replaces the old"),
            "{block}"
        );
        assert!(
            block.contains("- acme:note (Fact, Value<text>)\n"),
            "{block}"
        );
        assert!(block.contains("Keep the cited fact open"), "{block}");
        // Entity types are listed before predicates.
        assert!(block.find("acme:CloneEnv").unwrap() < block.find("acme:env_status").unwrap());
    }

    #[test]
    fn render_prompt_block_empty_for_empty_vocabulary() {
        assert!(DeclaredVocabulary::default()
            .render_prompt_block()
            .is_empty());
    }

    const CLINIC: &str = r#"
namespace clinic

define entity_type Physician {}
define entity_type Patient {}
define entity_type Drug {}

define relation_type attends {
    from: clinic:Physician
    to: clinic:Patient
    cardinality: one-to-many
}
define relation_type prescribes {
    from: clinic:Physician
    to: clinic:Drug
    cardinality: many-to-many
}
define relation_type sees_first {
    from: clinic:Patient
    to: clinic:Physician
    cardinality: many-to-one
}
define predicate primary_physician_of {
    kind: Relation
    subject: Entity<clinic:Physician>
    object: Entity<clinic:Patient>
    relation: { relation_type: attends from_role: subject to_role: object }
    fact_types: [Relationship]
}
define predicate prescribed {
    kind: Relation
    subject: Entity<clinic:Physician>
    object: Entity<clinic:Drug>
    relation: { relation_type: clinic:prescribes from_role: subject to_role: object }
    fact_types: [Relationship]
}
define predicate first_contact {
    kind: Relation
    subject: Entity<clinic:Patient>
    object: Entity<clinic:Physician>
    relation: { relation_type: sees_first from_role: subject to_role: object }
    fact_types: [Relationship]
}
define predicate noted {
    kind: Fact
    subject: Entity<clinic:Physician>
    object: Value<text>
}
"#;

    #[test]
    fn a_predicate_filing_a_relation_with_one_source_per_target_holds_for_one_subject_per_object() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        upload(&db, CLINIC);
        let rtxn = db.begin_read().unwrap();
        let clinic = declared_vocabulary(&rtxn, DeclScope::base("clinic"))
            .unwrap()
            .expect("declared");
        // One physician per patient.
        assert!(clinic.one_subject_per_object("primary_physician_of"));
        // Many physicians prescribe one drug; one patient's first contact is
        // one physician, who is many patients' first contact.
        assert!(!clinic.one_subject_per_object("prescribed"));
        assert!(!clinic.one_subject_per_object("first_contact"));
        // A predicate filing no relation, or none declared.
        assert!(!clinic.one_subject_per_object("noted"));
        assert!(!clinic.one_subject_per_object("attends"));
    }
}
