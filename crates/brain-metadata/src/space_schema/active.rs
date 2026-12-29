use std::collections::BTreeSet;
use std::io::{self, Write};
use std::mem::size_of;
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{SchemaGenerationId, SchemaViewLimits};
use brain_protocol::schema::validator::validate_composed;
use brain_protocol::schema::{
    locate_spans, render_schema, validate_namespace, validate_system_schema, AttrType,
    DetectionLabelDef, DetectionLabelGroup, ExtractorField, ExtractorTarget, LabelGroupKind,
    ObjectTypeDecl, RoleValueShape, Schema, SchemaItem, SubjectTypeDecl, ValidatedSchema,
    ValidationError, ValidationErrorCode, ValidationErrors,
};
use brain_storage::wal::payload::SchemaScanStart;
use brain_storage::SpaceIdentity;

use super::{SchemaRebuildError, SchemaRebuildState, SchemaScan};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchemaSnapshotLimits {
    pub view: SchemaViewLimits,
    pub max_label_groups: usize,
    pub max_labels: usize,
    pub max_labels_per_group: usize,
    pub max_prompt_tokens: usize,
    pub max_canonical_bytes: usize,
    pub max_snapshot_bytes: usize,
    pub max_preparation_bytes: usize,
}

impl SchemaSnapshotLimits {
    /// Format ceiling used when compiling the fixed embedded schema.
    pub const EMBEDDED: Self = {
        let bytes = brain_protocol::MAX_PAYLOAD_BYTES;
        let labels = u16::MAX as usize + 1;
        Self {
            view: SchemaViewLimits {
                max_entries: bytes / size_of::<SchemaItem>(),
                max_text_bytes: bytes,
            },
            max_label_groups: labels,
            max_labels: labels,
            max_labels_per_group: labels,
            max_prompt_tokens: bytes,
            max_canonical_bytes: bytes,
            max_snapshot_bytes: bytes,
            max_preparation_bytes: bytes,
        }
    };

    fn canonical_cap(self) -> usize {
        self.max_canonical_bytes.min(u32::MAX as usize)
    }

    fn check_documents(self, documents: &[&Schema]) -> Result<usize, ActiveSchemaError> {
        let usage = self.measure(documents.iter().flat_map(|doc| &doc.items))?;
        let mut preparation = Budget::new("preparation bytes", self.max_preparation_bytes);
        for source in documents.iter().filter_map(|doc| doc.source.as_ref()) {
            preparation.add(source.len())?;
        }
        let source_bytes = preparation.used();
        preparation.add(usage.preparation_bytes()?)?;
        Ok(source_bytes)
    }

    fn measure<'a>(
        self,
        items: impl IntoIterator<Item = &'a SchemaItem>,
    ) -> Result<ResourceUse, ActiveSchemaError> {
        let mut entries = Budget::new("entries", self.view.max_entries);
        let mut groups = Budget::new("label groups", self.max_label_groups);
        let mut labels = Budget::new("labels", self.max_labels.min(usize::from(u16::MAX) + 1));
        let mut prompt_tokens = Budget::new("schema prompt tokens", self.max_prompt_tokens);
        let mut declaration_bytes = Budget::new("declaration bytes", self.view.max_text_bytes);
        let mut largest_group = 0;
        for item in items {
            entries.add(1)?;
            let children = match item {
                SchemaItem::EntityType(entity) => entity.attributes.len(),
                SchemaItem::DetectionLabelGroup(group) => {
                    let count = group.labels.len();
                    check_limit("labels per group", count, self.max_labels_per_group)?;
                    largest_group = largest_group.max(count);
                    groups.add(1)?;
                    labels.add(count)?;
                    count
                }
                SchemaItem::Predicate(predicate) => {
                    entries.add(predicate.aliases.len())?;
                    if let Some(inverse) = &predicate.inverse {
                        entries.add(1)?;
                        entries.add(inverse.roles.len())?;
                    }
                    predicate.roles.len().max(2)
                }
                SchemaItem::RelationType(relation) => relation.properties.len(),
                SchemaItem::Extractor(extractor) => extractor.fields.len(),
                SchemaItem::Kind(_) => 0,
            };
            entries.add(children)?;
            let before = declaration_bytes.used();
            serde_json::to_writer(&mut declaration_bytes, item)
                .map_err(|_| declaration_bytes.exceeded())?;
            if !matches!(item, SchemaItem::Extractor(_) | SchemaItem::Kind(_)) {
                prompt_tokens.add(declaration_bytes.used() - before)?;
            }
        }
        Ok(ResourceUse {
            entries: entries.used(),
            declaration_bytes: declaration_bytes.used(),
            groups: groups.used(),
            labels: labels.used(),
            largest_group,
            prompt_tokens: prompt_tokens.used(),
        })
    }
}

#[derive(Debug)]
struct ResourceUse {
    entries: usize,
    declaration_bytes: usize,
    groups: usize,
    labels: usize,
    largest_group: usize,
    prompt_tokens: usize,
}

impl ResourceUse {
    fn entry_bytes(&self) -> Result<usize, ActiveSchemaError> {
        let entry_bytes = size_of::<SchemaItem>() + size_of::<(&str, &str)>();
        self.entries
            .checked_mul(entry_bytes)
            .and_then(|bytes| bytes.checked_add(self.declaration_bytes))
            .ok_or(ActiveSchemaError::ChargeOverflow)
    }

    fn preparation_bytes(&self) -> Result<usize, ActiveSchemaError> {
        self.entry_bytes()?
            .checked_mul(2)
            .ok_or(ActiveSchemaError::ChargeOverflow)
    }

    fn check_snapshot(
        &self,
        canonical_bytes: usize,
        source_bytes: usize,
        limits: SchemaSnapshotLimits,
    ) -> Result<(), ActiveSchemaError> {
        let snapshot_bytes = self
            .entry_bytes()?
            .checked_add(canonical_bytes)
            .ok_or(ActiveSchemaError::ChargeOverflow)?;
        let preparation_bytes = self
            .preparation_bytes()?
            .checked_add(canonical_bytes)
            .and_then(|bytes| bytes.checked_add(source_bytes))
            .ok_or(ActiveSchemaError::ChargeOverflow)?;
        for (resource, used, limit) in [
            ("entries", self.entries, limits.view.max_entries),
            (
                "declaration bytes",
                self.declaration_bytes,
                limits.view.max_text_bytes,
            ),
            ("label groups", self.groups, limits.max_label_groups),
            ("labels", self.labels, limits.max_labels),
            (
                "labels per group",
                self.largest_group,
                limits.max_labels_per_group,
            ),
            (
                "schema prompt tokens",
                self.prompt_tokens,
                limits.max_prompt_tokens,
            ),
            (
                "canonical DSL bytes",
                canonical_bytes,
                limits.canonical_cap(),
            ),
            ("snapshot bytes", snapshot_bytes, limits.max_snapshot_bytes),
            (
                "preparation bytes",
                preparation_bytes,
                limits.max_preparation_bytes,
            ),
        ] {
            check_limit(resource, used, limit)?;
        }
        Ok(())
    }
}

struct Budget {
    resource: &'static str,
    limit: usize,
    remaining: usize,
}

impl Budget {
    fn new(resource: &'static str, limit: usize) -> Self {
        Self {
            resource,
            limit,
            remaining: limit,
        }
    }

    fn add(&mut self, amount: usize) -> Result<(), ActiveSchemaError> {
        self.remaining = self
            .remaining
            .checked_sub(amount)
            .ok_or_else(|| self.exceeded())?;
        Ok(())
    }

    fn used(&self) -> usize {
        self.limit - self.remaining
    }

    fn exceeded(&self) -> ActiveSchemaError {
        ActiveSchemaError::BudgetExceeded {
            resource: self.resource,
            limit: self.limit,
        }
    }
}

impl Write for Budget {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.add(bytes.len()).map_err(io::Error::other)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn check_limit(resource: &'static str, used: usize, limit: usize) -> Result<(), ActiveSchemaError> {
    Budget::new(resource, limit).add(used)
}

#[derive(Debug, thiserror::Error)]
pub enum ActiveSchemaError {
    #[error("effective schema has invalid declarations")]
    Validation(ValidationErrors),
    #[error("effective schema exceeds the {resource} budget of {limit}")]
    BudgetExceeded {
        resource: &'static str,
        limit: usize,
    },
    #[error("effective schema resource charge overflowed")]
    ChargeOverflow,
    #[error("the system baseline must declare the reserved namespace")]
    BaselineNamespace,
    #[error("epoch zero is reserved for the initial system-only schema")]
    BaselineEpoch,
    #[error("effective schema epoch is exhausted")]
    EpochExhausted,
    #[error("schema revision is exhausted")]
    RevisionExhausted,
    #[error("schema activation expects revision {expected}; the next revision is {next}")]
    RevisionMismatch { expected: u32, next: u32 },
    #[error("initial schema rebuild: {0}")]
    Rebuild(#[from] SchemaRebuildError),
}

#[derive(Debug)]
pub struct SystemSchemaBaseline {
    extraction: Schema,
    effective: Arc<EffectiveSchema>,
}

impl SystemSchemaBaseline {
    pub fn new(schema: &Schema, limits: SchemaSnapshotLimits) -> Result<Self, ActiveSchemaError> {
        if schema.namespace != SYSTEM_SCHEMA_NAMESPACE {
            return Err(ActiveSchemaError::BaselineNamespace);
        }
        let source_bytes = limits.check_documents(&[schema])?;
        let mut extraction = validate_system_schema(schema)
            .map_err(|errors| validation_error(schema, errors))?
            .into_schema();
        extraction.source = None;
        extraction.items.retain(|item| {
            matches!(
                item,
                SchemaItem::DetectionLabelGroup(_) | SchemaItem::Extractor(_)
            )
        });
        let names = DeclarationNames::new(&extraction);
        let declarations = qualify_declarations(&extraction, &names)?;
        let effective = Arc::new(EffectiveSchema::new(declarations, source_bytes, limits)?);
        Ok(Self {
            extraction,
            effective,
        })
    }

    /// The initial extraction vocabulary contains the default detector hints.
    pub fn initial(
        self: &Arc<Self>,
        identity: SpaceIdentity,
    ) -> Result<ActiveSchemaSnapshot, ActiveSchemaError> {
        ActiveSchemaSnapshot::bind(identity, 0, Arc::clone(self), Arc::clone(&self.effective))
    }
}

#[derive(Debug)]
struct EffectiveSchema {
    declarations: Box<[SchemaItem]>,
    canonical_dsl: Box<str>,
    usage: ResourceUse,
}

impl EffectiveSchema {
    fn new(
        mut items: Vec<SchemaItem>,
        source_bytes: usize,
        limits: SchemaSnapshotLimits,
    ) -> Result<Self, ActiveSchemaError> {
        items.sort_unstable_by(|left, right| declaration_key(left).cmp(&declaration_key(right)));
        let schema = Schema {
            namespace: SYSTEM_SCHEMA_NAMESPACE.to_owned(),
            items,
            source: None,
        };
        let usage = limits.measure(&schema.items)?;
        usage.check_snapshot(0, source_bytes, limits)?;
        let canonical_dsl = render_schema(&schema);
        usage.check_snapshot(canonical_dsl.len(), source_bytes, limits)?;
        Ok(Self {
            declarations: schema.items.into_boxed_slice(),
            canonical_dsl: canonical_dsl.into_boxed_str(),
            usage,
        })
    }
}

/// One immutable effective vocabulary bound to an exact space and activation epoch.
#[derive(Debug, Clone)]
pub struct ActiveSchemaSnapshot {
    identity: SpaceIdentity,
    effective_epoch: u64,
    generation_id: SchemaGenerationId,
    baseline: Arc<SystemSchemaBaseline>,
    effective: Arc<EffectiveSchema>,
}

impl ActiveSchemaSnapshot {
    pub fn compose(
        identity: SpaceIdentity,
        effective_epoch: u64,
        baseline: Arc<SystemSchemaBaseline>,
        overlay: Option<&Schema>,
        limits: SchemaSnapshotLimits,
    ) -> Result<Self, ActiveSchemaError> {
        if effective_epoch == 0 && overlay.is_some_and(|schema| !schema.items.is_empty()) {
            return Err(ActiveSchemaError::BaselineEpoch);
        }
        let effective = compose_effective(&baseline, overlay, limits)?;
        Self::bind(identity, effective_epoch, baseline, effective)
    }

    fn bind(
        identity: SpaceIdentity,
        effective_epoch: u64,
        baseline: Arc<SystemSchemaBaseline>,
        effective: Arc<EffectiveSchema>,
    ) -> Result<Self, ActiveSchemaError> {
        let generation_id = generation_id(
            identity,
            effective_epoch,
            effective.canonical_dsl.as_bytes(),
        )?;
        Ok(Self {
            identity,
            effective_epoch,
            generation_id,
            baseline,
            effective,
        })
    }

    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub const fn effective_epoch(&self) -> u64 {
        self.effective_epoch
    }

    pub const fn generation_id(&self) -> SchemaGenerationId {
        self.generation_id
    }

    /// Declarations and their visible references use qualified keys.
    pub fn declarations(&self) -> &[SchemaItem] {
        &self.effective.declarations
    }

    pub fn canonical_dsl(&self) -> &str {
        &self.effective.canonical_dsl
    }
}

fn generation_id(
    identity: SpaceIdentity,
    effective_epoch: u64,
    canonical_dsl: &[u8],
) -> Result<SchemaGenerationId, ActiveSchemaError> {
    let len =
        u32::try_from(canonical_dsl.len()).map_err(|_| ActiveSchemaError::BudgetExceeded {
            resource: "canonical DSL bytes",
            limit: u32::MAX as usize,
        })?;
    let mut hash = blake3::Hasher::new();
    hash.update(b"brain.active-schema.v1\0");
    hash.update(identity.namespace().as_bytes());
    hash.update(identity.space().0.as_bytes());
    hash.update(identity.generation().as_bytes());
    hash.update(&effective_epoch.to_be_bytes());
    hash.update(&len.to_be_bytes());
    hash.update(canonical_dsl);
    Ok(SchemaGenerationId::from_bytes(*hash.finalize().as_bytes()))
}

/// A checked owner revision and the effective schema it may publish.
#[derive(Debug)]
pub struct PreparedSchemaActivation {
    revision: u32,
    snapshot: ActiveSchemaSnapshot,
    rebuild: Option<SchemaRebuildState>,
}

impl PreparedSchemaActivation {
    pub fn prepare(
        current: &ActiveSchemaSnapshot,
        current_revision: u32,
        expected_revision: u32,
        overlay: Option<&Schema>,
        limits: SchemaSnapshotLimits,
        scan_start: Option<SchemaScanStart>,
    ) -> Result<Self, ActiveSchemaError> {
        let next = current_revision
            .checked_add(1)
            .ok_or(ActiveSchemaError::RevisionExhausted)?;
        if expected_revision != next {
            return Err(ActiveSchemaError::RevisionMismatch {
                expected: expected_revision,
                next,
            });
        }
        let effective = compose_effective(&current.baseline, overlay, limits)?;
        if Arc::ptr_eq(&effective, &current.effective)
            || effective.canonical_dsl == current.effective.canonical_dsl
        {
            return Ok(Self {
                revision: next,
                snapshot: current.clone(),
                rebuild: None,
            });
        }
        let effective_epoch = current
            .effective_epoch
            .checked_add(1)
            .ok_or(ActiveSchemaError::EpochExhausted)?;
        let snapshot = ActiveSchemaSnapshot::bind(
            current.identity,
            effective_epoch,
            Arc::clone(&current.baseline),
            effective,
        )?;
        let scan = scan_start.map_or(SchemaScan::Exhausted, |start| SchemaScan::Scanning {
            upper: start.upper(),
            cutoff_lsn: start.cutoff_lsn(),
            after: None,
        });
        let rebuild = Some(SchemaRebuildState::new(snapshot.generation_id, scan)?);
        Ok(Self {
            revision: next,
            snapshot,
            rebuild,
        })
    }

    pub const fn revision(&self) -> u32 {
        self.revision
    }

    pub const fn snapshot(&self) -> &ActiveSchemaSnapshot {
        &self.snapshot
    }

    /// A missing rebuild state leaves the owner's existing target in place.
    pub const fn rebuild(&self) -> Option<&SchemaRebuildState> {
        self.rebuild.as_ref()
    }
}

fn compose_effective(
    baseline: &SystemSchemaBaseline,
    overlay: Option<&Schema>,
    limits: SchemaSnapshotLimits,
) -> Result<Arc<EffectiveSchema>, ActiveSchemaError> {
    let mut source_bytes = 0;
    if let Some(overlay) = overlay {
        source_bytes = limits.check_documents(&[overlay])?;
        if !overlay.items.is_empty() {
            let defaults = defaults_for_overlay(&baseline.extraction, overlay);
            let source_bytes = limits.check_documents(&[&defaults, overlay])?;
            let validated = validate_composed(overlay, &defaults)
                .map_err(|errors| validation_error(overlay, errors))?;
            let overlay = validated.as_schema();
            let system = DeclarationNames::new(&defaults);
            let mut items = qualify_declarations(&defaults, &system)?;
            items.extend(qualify_declarations(overlay, &system)?);
            items.extend(
                entity_type_labels(overlay, &defaults).map(SchemaItem::DetectionLabelGroup),
            );
            return Ok(Arc::new(EffectiveSchema::new(items, source_bytes, limits)?));
        }
        validate_namespace(overlay).map_err(|errors| validation_error(overlay, errors))?;
    }
    baseline.effective.usage.check_snapshot(
        baseline.effective.canonical_dsl.len(),
        source_bytes,
        limits,
    )?;
    Ok(Arc::clone(&baseline.effective))
}

fn defaults_for_overlay(extraction: &Schema, overlay: &Schema) -> Schema {
    let mut groups = BTreeSet::new();
    let mut labels = BTreeSet::new();
    let mut entity_prompts = BTreeSet::new();
    for item in &overlay.items {
        match item {
            SchemaItem::DetectionLabelGroup(group) => {
                groups.insert(group.name.as_str());
                labels.extend(group.labels.iter().map(|label| label.key.as_str()));
                if group.kind == LabelGroupKind::Entity {
                    entity_prompts.extend(group.labels.iter().map(|label| label.prompt.trim()));
                }
            }
            SchemaItem::EntityType(entity) => {
                entity_prompts.extend(entity.gliner_label.as_deref().map(str::trim));
            }
            _ => {}
        }
    }
    let mut defaults = Schema {
        namespace: extraction.namespace.clone(),
        items: extraction.items.clone(),
        source: None,
    };
    defaults.items.retain_mut(|item| {
        let SchemaItem::DetectionLabelGroup(group) = item else {
            return true;
        };
        if groups.contains(group.name.as_str()) {
            return false;
        }
        group.labels.retain(|label| {
            !labels.contains(label.key.as_str())
                && !(group.kind == LabelGroupKind::Entity
                    && entity_prompts.contains(label.prompt.trim()))
        });
        !group.labels.is_empty()
    });
    defaults
}

pub fn validate_registry_overlay(
    overlay: &Schema,
    system: &Schema,
) -> Result<ValidatedSchema, ValidationErrors> {
    validate_composed(overlay, &defaults_for_overlay(system, overlay))
}

fn entity_type_labels(overlay: &Schema, defaults: &Schema) -> Option<DetectionLabelGroup> {
    let mut explicit_prompts = BTreeSet::new();
    let mut keys = BTreeSet::new();
    let mut groups = BTreeSet::new();
    let mut entities = Vec::new();
    for item in &defaults.items {
        if let SchemaItem::DetectionLabelGroup(group) = item {
            keys.extend(group.labels.iter().map(|label| label.key.as_str()));
        }
    }
    for item in &overlay.items {
        match item {
            SchemaItem::EntityType(entity) => {
                if let Some(prompt) = &entity.gliner_label {
                    entities.push((entity.name.as_str(), prompt.trim()));
                }
            }
            SchemaItem::DetectionLabelGroup(group) => {
                groups.insert(group.name.as_str());
                keys.extend(group.labels.iter().map(|label| label.key.as_str()));
                if group.kind == LabelGroupKind::Entity {
                    explicit_prompts.extend(group.labels.iter().map(|label| label.prompt.trim()));
                }
            }
            _ => {}
        }
    }
    entities.retain(|(_, prompt)| !explicit_prompts.contains(prompt));
    if entities.is_empty() {
        return None;
    }
    entities.sort_unstable();
    let name = (0..)
        .map(|ordinal| format!("entity_types_{ordinal}"))
        .find(|name| !groups.contains(name.as_str()))?;
    let mut keys = (0..)
        .map(|ordinal| format!("entity_type_{ordinal}"))
        .filter(|key| !keys.contains(key.as_str()));
    let labels = entities
        .into_iter()
        .zip(&mut keys)
        .map(|((name, prompt), key)| DetectionLabelDef {
            key,
            prompt: prompt.into(),
            entity_type: Some(format!("{}:{name}", overlay.namespace)),
            agent: false,
        })
        .collect();
    Some(DetectionLabelGroup {
        name: format!("{}:{name}", overlay.namespace),
        kind: LabelGroupKind::Entity,
        labels,
    })
}

fn declaration_key(item: &SchemaItem) -> (&'static str, &str) {
    let (kind, name) = match item {
        SchemaItem::EntityType(item) => ("entity_type", &item.name),
        SchemaItem::DetectionLabelGroup(item) => ("label_group", &item.name),
        SchemaItem::Predicate(item) => ("predicate", &item.name),
        SchemaItem::RelationType(item) => ("relation_type", &item.name),
        SchemaItem::Extractor(item) => ("extractor", &item.name),
        SchemaItem::Kind(item) => ("kind", &item.name),
    };
    (kind, name)
}

struct DeclarationNames<'a> {
    namespace: &'a str,
    keys: BTreeSet<(&'static str, &'a str)>,
}

impl<'a> DeclarationNames<'a> {
    fn new(schema: &'a Schema) -> Self {
        Self {
            namespace: &schema.namespace,
            keys: schema.items.iter().map(declaration_key).collect(),
        }
    }
}

struct VisibleDeclarations<'a> {
    local: DeclarationNames<'a>,
    system: &'a DeclarationNames<'a>,
}

impl VisibleDeclarations<'_> {
    fn qualify(&self, kind: &'static str, reference: &mut String) -> Result<(), ValidationError> {
        let target = match reference.split_once(':') {
            Some((namespace, name)) => [&self.local, self.system]
                .into_iter()
                .any(|doc| doc.namespace == namespace && doc.keys.contains(&(kind, name)))
                .then_some(None),
            None => [&self.local, self.system]
                .into_iter()
                .find(|doc| doc.keys.contains(&(kind, reference.as_str())))
                .map(|doc| Some(doc.namespace)),
        };
        match target {
            Some(Some(namespace)) => *reference = format!("{namespace}:{reference}"),
            Some(None) => {}
            None => {
                return Err(ValidationError {
                    code: ValidationErrorCode::UnknownSchemaReference,
                    message: format!("undeclared {kind} reference {reference:?}"),
                    source_span: None,
                })
            }
        }
        Ok(())
    }

    fn endpoint(&self, target: &mut String) -> Result<(), ValidationError> {
        // protocol-token: the schema language's Any type
        if target != "Any" {
            self.qualify("entity_type", target)?;
        }
        Ok(())
    }

    fn attr_type(&self, attr: &mut AttrType) -> Result<(), ValidationError> {
        if let AttrType::Ref { target } = attr {
            self.qualify("entity_type", target)?;
        }
        Ok(())
    }

    fn role(&self, shape: &mut RoleValueShape) -> Result<(), ValidationError> {
        match shape {
            RoleValueShape::Entity(target) => self.qualify("entity_type", target),
            RoleValueShape::Scalar(attr) => self.attr_type(attr),
            RoleValueShape::Quantity => Ok(()),
            RoleValueShape::Union(arms) => arms.iter_mut().try_for_each(|arm| self.role(arm)),
        }
    }

    fn qualify_item(&self, item: &mut SchemaItem) -> Result<(), ValidationError> {
        let name = match item {
            SchemaItem::EntityType(entity) => {
                for attribute in &mut entity.attributes {
                    self.attr_type(&mut attribute.attr_type)?;
                }
                &mut entity.name
            }
            SchemaItem::DetectionLabelGroup(group) => {
                for target in group
                    .labels
                    .iter_mut()
                    .filter_map(|label| label.entity_type.as_mut())
                {
                    self.qualify("entity_type", target)?;
                }
                &mut group.name
            }
            SchemaItem::Predicate(predicate) => {
                if let Some(SubjectTypeDecl::Entity { entity_type }) = &mut predicate.subject {
                    self.endpoint(entity_type)?;
                }
                match &mut predicate.object {
                    ObjectTypeDecl::Entity { entity_type } => self.endpoint(entity_type)?,
                    ObjectTypeDecl::Value { value_type } => self.attr_type(value_type)?,
                    _ => {}
                }
                for role in &mut predicate.roles {
                    self.role(&mut role.shape)?;
                }
                if let Some(inverse) = &mut predicate.inverse {
                    self.qualify("predicate", &mut inverse.predicate)?;
                }
                if let Some(relation) = &mut predicate.relation {
                    self.qualify("relation_type", &mut relation.relation_type)?;
                }
                &mut predicate.name
            }
            SchemaItem::RelationType(relation) => {
                self.endpoint(&mut relation.from_type)?;
                self.endpoint(&mut relation.to_type)?;
                for property in &mut relation.properties {
                    self.attr_type(&mut property.attr_type)?;
                }
                &mut relation.name
            }
            SchemaItem::Extractor(extractor) => {
                match &mut extractor.target {
                    ExtractorTarget::Entity { entity_type } => self.endpoint(entity_type)?,
                    ExtractorTarget::Relation { relation_type } => {
                        self.qualify("relation_type", relation_type)?
                    }
                    _ => {}
                }
                for field in &mut extractor.fields {
                    if let ExtractorField::DependsOn(dependencies) = field {
                        for dependency in dependencies {
                            self.qualify("extractor", dependency)?;
                        }
                    }
                }
                &mut extractor.name
            }
            SchemaItem::Kind(kind) => &mut kind.name,
        };
        *name = format!("{}:{name}", self.local.namespace);
        Ok(())
    }
}

fn qualify_declarations(
    document: &Schema,
    system: &DeclarationNames<'_>,
) -> Result<Vec<SchemaItem>, ActiveSchemaError> {
    let visible = VisibleDeclarations {
        local: DeclarationNames::new(document),
        system,
    };
    document
        .items
        .iter()
        .map(|item| {
            let mut qualified = item.clone();
            visible.qualify_item(&mut qualified).map_err(|mut error| {
                let (kind, name) = declaration_key(item);
                error.message = format!("{kind} {name:?}: {}", error.message);
                validation_error(document, vec![error])
            })?;
            Ok(qualified)
        })
        .collect()
}

fn validation_error(schema: &Schema, mut errors: ValidationErrors) -> ActiveSchemaError {
    if let Some(source) = &schema.source {
        locate_spans(source, &mut errors);
    }
    ActiveSchemaError::Validation(errors)
}
