//! Default extraction configuration and generic graph vocabulary.

use std::fmt;
use std::sync::{Arc, OnceLock};

use brain_protocol::schema::{
    parse_schema, render_schema_verified, validate_system_schema, ExtractorField, ParseError,
    SchemaItem, ValidatedSchema, ValidationErrors,
};
use redb::{Database, ReadableTable, WriteTransaction};

use crate::schema::apply::{apply_schema_definitions, resolve_redeclarations, SchemaApplyError};
use crate::schema::store::{schema_active_wtxn, schema_upload, SchemaStoreError};
use crate::space_schema::{ActiveSchemaError, SchemaSnapshotLimits, SystemSchemaBaseline};
use crate::tables::predicate::{
    decode_kind_constraint, encode_kind_constraint, PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE,
};
use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
use crate::tables::scope::{DeclScope, SPACE_BASE};

/// Embedded detector, extractor and generic graph declarations.
pub const SYSTEM_SCHEMA_SOURCE: &str = include_str!("schema.brain");

/// The namespace name the system schema declares. Reserved.
// protocol-token: Brain's reserved system namespace
pub const SYSTEM_SCHEMA_NAMESPACE: &str = "brain";

const ASSERTION_COMPOSER: &str = "llm_predicate";

#[derive(Clone, Debug, thiserror::Error)]
pub enum SystemDeclarationError {
    #[error("embedded system schema: {0}")]
    Parse(#[from] ParseError),
    #[error("embedded system schema failed validation: {0:?}")]
    Validation(ValidationErrors),
    #[error("embedded system schema cannot be rendered as equivalent DSL")]
    Render,
    #[error("embedded system schema has no assertion composition prompt")]
    MissingComposePrompt,
    #[error("embedded effective schema: {0}")]
    Baseline(Arc<ActiveSchemaError>),
}

#[derive(Debug)]
pub struct SystemDeclarations {
    registry: ValidatedSchema,
    baseline: Arc<SystemSchemaBaseline>,
    compose_prompt: Box<str>,
}

impl SystemDeclarations {
    /// Declarations registered for explicit system operations.
    pub fn schema(&self) -> &ValidatedSchema {
        &self.registry
    }

    /// Default span detection and extraction configuration for an exact space.
    pub fn baseline(&self) -> &Arc<SystemSchemaBaseline> {
        &self.baseline
    }

    pub fn compose_prompt(&self) -> &str {
        &self.compose_prompt
    }

    fn load() -> Result<Arc<Self>, SystemDeclarationError> {
        let schema = parse_schema(SYSTEM_SCHEMA_SOURCE)?;
        let schema = validate_system_schema(&schema).map_err(SystemDeclarationError::Validation)?;
        render_schema_verified(schema.as_schema()).ok_or(SystemDeclarationError::Render)?;
        let compose_prompt = schema
            .as_schema()
            .items
            .iter()
            .find_map(|item| match item {
                SchemaItem::Extractor(extractor) if extractor.name == ASSERTION_COMPOSER => {
                    extractor.fields.iter().find_map(|field| match field {
                        ExtractorField::Prompt(prompt) => Some(prompt.as_str()),
                        _ => None,
                    })
                }
                _ => None,
            })
            .ok_or(SystemDeclarationError::MissingComposePrompt)?
            .into();
        let baseline =
            SystemSchemaBaseline::new(schema.as_schema(), SchemaSnapshotLimits::EMBEDDED)
                .map_err(|error| SystemDeclarationError::Baseline(Arc::new(error)))?;
        Ok(Arc::new(Self {
            registry: schema,
            baseline: Arc::new(baseline),
            compose_prompt,
        }))
    }
}

pub fn system_declarations() -> Result<Arc<SystemDeclarations>, SystemDeclarationError> {
    static SYSTEM: OnceLock<Result<Arc<SystemDeclarations>, SystemDeclarationError>> =
        OnceLock::new();
    SYSTEM.get_or_init(SystemDeclarations::load).clone()
}

/// A system vocabulary row identified by its qualified name and registry ID.
#[derive(Debug)]
pub struct SystemItem {
    qname: String,
    id: u32,
}

impl SystemItem {
    pub fn qname(&self) -> &str {
        &self.qname
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    fn check_field<T: fmt::Display + PartialEq>(
        &self,
        field: &'static str,
        stored: T,
        embedded: T,
    ) -> Result<(), SystemSchemaError> {
        if stored == embedded {
            return Ok(());
        }
        Err(self.incompatible(field, stored, embedded))
    }

    fn incompatible(
        &self,
        field: &'static str,
        stored: impl fmt::Display,
        embedded: impl fmt::Display,
    ) -> SystemSchemaError {
        SystemSchemaError::Incompatible {
            item: Box::new(SystemItem {
                qname: self.qname.clone(),
                id: self.id,
            }),
            field,
            stored: stored.to_string().into_boxed_str(),
            embedded: embedded.to_string().into_boxed_str(),
        }
    }
}

impl fmt::Display for SystemItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (id {})", self.qname, self.id)
    }
}

#[derive(thiserror::Error, Debug)]
pub enum SystemSchemaError {
    #[error(transparent)]
    Declaration(#[from] SystemDeclarationError),

    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("schema_store: {0}")]
    Schema(#[from] SchemaStoreError),

    #[error("namespace registry: {0}")]
    Namespace(#[from] crate::namespace::NamespaceOpError),

    #[error("system extractor reconciliation: {0}")]
    ExtractorReconcile(#[from] crate::extractor::ops::ExtractorOpError),

    #[error(
        "{item}: field {field} is {stored} in storage and {embedded} in the embedded seed; the data dir was written by an incompatible build"
    )]
    Incompatible {
        item: Box<SystemItem>,
        field: &'static str,
        stored: Box<str>,
        embedded: Box<str>,
    },

    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("reconciliation of embedded system schema failed: {0}")]
    Reconcile(#[from] SchemaApplyError),
}

/// Seed the system schema on first open; reconcile on subsequent
/// opens. Both branches are idempotent for inputs that match the
/// stored state.
pub fn seed_system_schema(db: &Database) -> Result<(), SystemSchemaError> {
    // Ensure every metadata table is materialized before any read.
    // In production this is a no-op (MetadataDb::open already runs
    // materialize_all_tables), but
    // direct callers (tests, internal tooling) get the same shape
    // without each site having to remember the dance. The op is
    // idempotent — see `materialize_all_tables_is_idempotent`.
    {
        let wtxn = db.begin_write()?;
        crate::tables::materialize_all_tables(&wtxn)?;
        wtxn.commit()?;
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let wtxn = db.begin_write()?;
    seed_system_schema_in(&wtxn, now)?;
    wtxn.commit()?;
    Ok(())
}

/// Seed the system schema inside the caller's write transaction, or reconcile
/// it when the store already has an active `brain:` version. Every table must
/// already be materialized.
///
/// The rows written depend only on the embedded source, the store's prior
/// contents and `now_unix_nanos`: a fixed time over the same prior contents
/// writes the same ids and bytes. A store that already holds this schema
/// written at `now_unix_nanos` is left unchanged.
pub fn seed_system_schema_in(
    wtxn: &WriteTransaction,
    now_unix_nanos: u64,
) -> Result<(), SystemSchemaError> {
    let system = system_declarations()?;
    let validated = system.schema();

    match schema_active_wtxn(wtxn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))? {
        None => {
            // SPACE_BASE: the built-ins are the whole deployment's, not any
            // one space's. See the note on the other apply call below.
            schema_upload(
                wtxn,
                validated,
                crate::tables::scope::SPACE_BASE,
                now_unix_nanos,
            )?;
        }
        Some(version) => {
            reconcile_system_schema(wtxn, validated, version, now_unix_nanos)?;
        }
    }
    Ok(())
}

/// Reconcile the stored `brain:` vocabulary with the embedded definitions
/// at the active schema revision.
fn reconcile_system_schema(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    schema_version: u32,
    now_unix_nanos: u64,
) -> Result<(), SystemSchemaError> {
    check_system_vocabulary(wtxn, validated, now_unix_nanos)?;
    reconcile_system_extractors(wtxn, validated, schema_version)?;
    // SPACE_BASE, always: the built-ins belong to the system namespace as a
    // whole and must be visible from every space in every tenant. An
    // overlay row for them would be unreachable by anyone else.
    apply_schema_definitions(
        wtxn,
        validated,
        crate::tables::scope::SPACE_BASE,
        schema_version,
        now_unix_nanos,
    )?;
    Ok(())
}

/// Declared identity constraints must match before registry projections are
/// reconciled. Undeclared rows can be adopted, and mutable fields restamped.
fn check_system_vocabulary(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    now_unix_nanos: u64,
) -> Result<(), SystemSchemaError> {
    let declarations = resolve_redeclarations(wtxn, validated, SPACE_BASE, now_unix_nanos)?;
    let mut predicates = declarations.predicates.into_iter();
    let mut relations = declarations.relation_types.into_iter();
    let predicate_index = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    let predicate_rows = wtxn.open_table(PREDICATES_TABLE)?;
    let relation_index = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    let relation_rows = wtxn.open_table(RELATION_TYPES_TABLE)?;

    for declaration in &validated.as_schema().items {
        match declaration {
            SchemaItem::Predicate(_) => {
                let embedded = predicates.next().expect("resolved predicate declaration");
                let qname = format!("{SYSTEM_SCHEMA_NAMESPACE}:{}", embedded.name);
                let Some(id) = predicate_index.get(&(SPACE_BASE, qname.as_str()))? else {
                    continue;
                };
                let id = id.value();
                let row = predicate_rows
                    .get(&id)?
                    .expect("predicate index points to a row")
                    .value();
                if !row.origin().is_schema_declared() {
                    continue;
                }

                let item = SystemItem { qname, id };
                let kind = encode_kind_constraint(embedded.kind_constraint);
                if row.kind_constraint != kind {
                    return Err(item.incompatible(
                        "kind",
                        kind_constraint_name(row.kind_constraint),
                        kind_constraint_name(kind),
                    ));
                }
                item.check_field(
                    "object",
                    row.object_type_constraint_byte,
                    embedded.object_constraint.object_type_byte,
                )?;
                item.check_field(
                    "object entity type",
                    row.object_entity_type_id,
                    embedded.object_constraint.entity_type_id,
                )?;
                item.check_field(
                    "subject entity type",
                    row.subject_entity_type_id,
                    embedded.subject_entity_type_id,
                )?;
                item.check_field("stateful", row.is_stateful, embedded.is_stateful)?;
            }
            SchemaItem::RelationType(_) => {
                let embedded = relations
                    .next()
                    .expect("resolved relation type declaration");
                let qname = format!("{SYSTEM_SCHEMA_NAMESPACE}:{}", embedded.name);
                let Some(id) = relation_index.get(&(SPACE_BASE, qname.as_str()))? else {
                    continue;
                };
                let id = id.value();
                let row = relation_rows
                    .get(&id)?
                    .expect("relation type index points to a row")
                    .value();
                if !row.origin().is_schema_declared() {
                    continue;
                }

                let item = SystemItem { qname, id };
                item.check_field("cardinality", row.cardinality, embedded.cardinality.as_u8())?;
                item.check_field("symmetric", row.is_symmetric != 0, embedded.is_symmetric)?;
                item.check_field(
                    "from",
                    row.from_entity_type_id,
                    embedded.from_type.map_or(0, brain_core::EntityTypeId::raw),
                )?;
                item.check_field(
                    "to",
                    row.to_entity_type_id,
                    embedded.to_type.map_or(0, brain_core::EntityTypeId::raw),
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn kind_constraint_name(byte: u8) -> String {
    match decode_kind_constraint(byte) {
        Some(kind) => format!("{kind:?}"),
        None if byte == 0 => "Any".into(),
        None => format!("unknown kind ({byte})"),
    }
}

/// Restore the compiled definitions while preserving the extractor IDs
/// referenced by audit rows and mention provenance.
fn reconcile_system_extractors(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    schema_version: u32,
) -> Result<(), SystemSchemaError> {
    let schema = validated.as_schema();
    for item in &schema.items {
        let SchemaItem::Extractor(e) = item else {
            continue;
        };
        let blob = serde_json::to_vec(e)
            .map_err(|err| SchemaApplyError::ExtractorEncode(err.to_string()))?;
        let kind = crate::schema_extractor_kind::extractor_kind(e.kind);
        crate::extractor::ops::extractor_replace_system_definition(
            wtxn,
            &schema.namespace,
            &e.name,
            kind,
            schema_version,
            blob,
        )?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::extractor::ops::ExtractorOpError;
    use crate::schema::store::{schema_active, schema_get, schema_list};
    use redb::ReadableDatabase;
    use redb::{ReadableTable, ReadableTableMetadata};
    use std::collections::BTreeMap;

    #[test]
    fn system_schema_parses_and_validates() {
        system_declarations().expect("system schema parses, validates and renders");
    }

    #[test]
    fn user_validate_rejects_brain_namespace() {
        let schema = parse_schema(SYSTEM_SCHEMA_SOURCE).unwrap();
        let errs = brain_protocol::schema::validate(&schema)
            .expect_err("user validate must reject `namespace brain`");
        assert!(errs
            .iter()
            .any(|e| e.code
                == brain_protocol::schema::ValidationErrorCode::NamespaceInvalidIdentifier));
    }

    #[test]
    fn seed_first_open_creates_system_schema() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            schema_active(&rtxn, DeclScope::base("brain")).unwrap(),
            Some(1)
        );
        let row = schema_get(&rtxn, DeclScope::base("brain"), 1)
            .unwrap()
            .unwrap();
        assert_eq!(row.namespace, "brain");
        assert_eq!(row.version, 1);
    }

    #[test]
    fn seed_reopen_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();
        }
        {
            let db = Database::open(&path).unwrap();
            seed_system_schema(&db).unwrap();

            let rtxn = db.begin_read().unwrap();
            let list = schema_list(&rtxn, DeclScope::base("brain")).unwrap();
            assert_eq!(list.len(), 1, "reopen must not create v2");
            assert_eq!(list[0].version, 1);
        }
    }

    #[test]
    fn detector_hints_do_not_seed_entity_types() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        use crate::tables::entity_type::ENTITY_TYPES_TABLE;
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        assert!(t.is_empty().unwrap());
    }

    #[test]
    fn system_schema_composes_detection_only_defaults_and_user_labels() {
        use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds};
        use crate::space_schema::ActiveSchemaSnapshot;
        use brain_core::nodes::assertion_derivation::SchemaViewLimits;
        use brain_core::{EntityTypeId, SpaceId};
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let system = system_declarations().unwrap();
        let limits = SchemaSnapshotLimits::EMBEDDED;
        let compile = |snapshot: &ActiveSchemaSnapshot, entities| {
            ActiveVocabulary::from_snapshot(
                snapshot,
                &DeclaredSchemaIds::new(entities, BTreeMap::new(), BTreeMap::new()),
                SchemaViewLimits {
                    max_entries: 80,
                    max_text_bytes: 4096,
                },
            )
            .unwrap()
        };
        let default = compile(
            &system.baseline().initial(identity).unwrap(),
            BTreeMap::new(),
        );
        let prompts = |vocabulary: &ActiveVocabulary| {
            vocabulary
                .detection_labels()
                .groups()
                .iter()
                .flat_map(|group| {
                    group
                        .labels
                        .iter()
                        .map(|label| (label.prompt.to_string(), label.entity_type))
                })
                .collect::<BTreeMap<_, _>>()
        };
        let expected = BTreeMap::from([
            ("named person".into(), None),
            ("named organisation or group".into(), None),
            ("named place".into(), None),
            ("named thing or product".into(), None),
            ("date or time expression".into(), None),
            ("quantity".into(), None),
        ]);
        assert_eq!(prompts(&default), expected);

        let overlay = parse_schema(
            r#"
namespace clinic
define entity_type Clinician { gliner_label: "named person" }
define entity_type Medication { gliner_label: "medication" }
define label_group devices { kind: Entity labels: [thing: "medical device"] }
"#,
        )
        .unwrap();
        let composed = ActiveSchemaSnapshot::compose(
            identity,
            1,
            Arc::clone(system.baseline()),
            Some(&overlay),
            limits,
        )
        .unwrap();
        let clinician = EntityTypeId::from(1);
        let medication = EntityTypeId::from(2);
        let vocabulary = compile(
            &composed,
            BTreeMap::from([
                ("clinic:Clinician".into(), clinician),
                ("clinic:Medication".into(), medication),
            ]),
        );
        let mut expected = expected;
        expected.insert("named person".into(), Some(clinician));
        expected.remove("named thing or product");
        expected.insert("medical device".into(), None);
        expected.insert("medication".into(), Some(medication));
        assert_eq!(prompts(&vocabulary), expected);
    }

    #[test]
    fn system_schema_seeds_builtin_extractors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let all = crate::extractor::ops::extractor_list(&rtxn).unwrap();
        assert_eq!(all.len(), 2);
        let names: Vec<&str> = all.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"classifier"));
        assert!(names.contains(&"llm_predicate"));
        for ext in &all {
            assert_eq!(ext.namespace, "brain");
        }
    }

    #[test]
    fn system_schema_extractor_ids_are_stable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let classifier = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "classifier",
        )
        .unwrap()
        .expect("classifier registered");
        let llm_predicate = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "llm_predicate",
        )
        .unwrap()
        .expect("llm_predicate registered");
        assert_eq!(classifier.id().raw(), 1);
        assert_eq!(llm_predicate.id().raw(), 2);
    }

    #[test]
    fn system_schema_declares_only_detection_extraction_generic_relation_and_holding() {
        let system = system_declarations().unwrap();
        let items = &system.schema().as_schema().items;
        assert_eq!(items.len(), 7);
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(item, SchemaItem::DetectionLabelGroup(_)))
                .count(),
            3
        );
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(item, SchemaItem::Extractor(_)))
                .count(),
            2
        );
        assert!(items.iter().any(|item| matches!(item, SchemaItem::RelationType(relation) if relation.name == "related_to")));
        assert!(items.iter().any(|item| matches!(
            item,
            SchemaItem::Predicate(predicate)
                if predicate.name == "holds"
                    && predicate.kind == brain_protocol::schema::StatementKindAst::Fact
                    && predicate.stateful == Some(false)
                    && !predicate.volatile
        )));
    }

    #[test]
    fn system_schema_extractor_definitions_decode_via_serde() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let row = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "llm_predicate",
        )
        .unwrap()
        .expect("brain:llm_predicate registered");
        let ast: brain_protocol::schema::ExtractorDef =
            serde_json::from_slice(&row.definition_blob).expect("decode brain:llm_predicate AST");
        let model = ast.fields.iter().find_map(|field| match field {
            brain_protocol::schema::ExtractorField::Model(model) => Some(model.as_str()),
            _ => None,
        });
        assert_eq!(
            model,
            Some("gpt-6-luna"),
            "brain:llm_predicate stored model"
        );
    }

    #[test]
    fn reopen_does_not_duplicate_builtin_extractors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();
        }
        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let all = crate::extractor::ops::extractor_list(&rtxn).unwrap();
        assert_eq!(all.len(), 2, "reopen must not duplicate built-ins");
    }

    /// Reopening restores a missing built-in extractor and its name index.
    #[test]
    fn reconciliation_backfills_missing_extractor() {
        use crate::tables::extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE};
        use crate::tables::scope::SPACE_BASE;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();

            // Remove the classifier and its name index from a seeded store.
            let wtxn = db.begin_write().unwrap();
            let removed_id = {
                let mut idx = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE).unwrap();
                let guard = idx
                    .remove(&(SPACE_BASE, "brain:classifier"))
                    .unwrap()
                    .unwrap();
                guard.value()
            };
            {
                let mut t = wtxn.open_table(EXTRACTORS_TABLE).unwrap();
                t.remove(&removed_id).unwrap().unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Reopen — reconcile should re-intern `classifier`.
        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let restored = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "classifier",
        )
        .unwrap()
        .expect("classifier restored by reconciliation");
        assert_eq!(restored.namespace, "brain");
        assert_eq!(restored.name, "classifier");
    }

    /// Reconciliation is a no-op when the table already matches
    /// the embedded schema. The post-reopen extractor list is
    /// byte-identical to the pre-reopen list (rkyv equality on
    /// `ExtractorDefinition` covers id, kind, schema_version,
    /// definition_blob, and timestamp).
    #[test]
    fn reconciliation_no_op_when_table_is_current() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let before: Vec<_> = {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();
            let rtxn = db.begin_read().unwrap();
            crate::extractor::ops::extractor_list(&rtxn).unwrap()
        };

        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let after = crate::extractor::ops::extractor_list(&rtxn).unwrap();
        assert_eq!(
            after, before,
            "reconciliation must not rewrite rows when content matches",
        );
    }

    /// Reopening restores the compiled definition while preserving the
    /// built-in extractor's ID.
    #[test]
    fn reconciliation_restores_a_diverged_system_extractor_in_place() {
        use crate::tables::extractor::{ExtractorDefinition, EXTRACTORS_TABLE};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let compiled = {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();
            let compiled = {
                let rtxn = db.begin_read().unwrap();
                let t = rtxn.open_table(EXTRACTORS_TABLE).unwrap();
                let guard = t.get(&1u32).unwrap().unwrap();
                guard.value()
            };
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(EXTRACTORS_TABLE).unwrap();
                let tampered = ExtractorDefinition::new(
                    brain_core::ExtractorId::from(1),
                    "brain".into(),
                    "classifier".into(),
                    brain_core::ExtractorKind::Classifier,
                    1,
                    b"tampered-definition".to_vec(),
                    0,
                );
                t.insert(&1u32, &tampered).unwrap();
            }
            wtxn.commit().unwrap();
            compiled
        };

        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).expect("reconcile the built-in definition");
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(EXTRACTORS_TABLE).unwrap();
        let row = t.get(&1u32).unwrap().unwrap().value();
        assert_eq!(row.definition_blob, compiled.definition_blob);
        assert_eq!(row.extractor_id, 1, "replaced in place");
    }

    #[test]
    fn user_extractors_are_never_replaced_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("t.redb")).unwrap();
        seed_system_schema(&db).unwrap();
        let wtxn = db.begin_write().unwrap();
        let err = crate::extractor::ops::extractor_replace_system_definition(
            &wtxn,
            "acme",
            "x",
            brain_core::ExtractorKind::Pattern,
            1,
            Vec::new(),
        )
        .expect_err("user namespace");
        assert!(matches!(err, ExtractorOpError::NotSystemNamespace(_)));
    }
}
