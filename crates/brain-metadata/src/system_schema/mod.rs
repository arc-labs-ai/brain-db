//! Shared declaration source and registry bootstrap for the system vocabulary.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use brain_protocol::schema::validator::{predicate_surface_key, SCHEMA_NAME_MAX_LEN};
use brain_protocol::schema::{
    parse_schema, render_schema_verified, validate_system_schema, ExtractorField, ParseError,
    PredicateDef, SchemaItem, ValidatedSchema, ValidationErrors,
};
use redb::{Database, WriteTransaction};

use crate::schema::apply::{apply_schema_definitions, SchemaApplyError};
use crate::schema::store::{schema_active_wtxn, schema_upload, SchemaStoreError};
use crate::space_schema::{ActiveSchemaError, SchemaSnapshotLimits, SystemSchemaBaseline};
use crate::tables::scope::DeclScope;

/// The embedded system-schema DSL source. Single source of truth
/// for the built-in `brain:*` types.
pub const SYSTEM_SCHEMA_SOURCE: &str = include_str!("schema.brain");

/// The namespace name the system schema declares. Reserved.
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
    schema: ValidatedSchema,
    baseline: Arc<SystemSchemaBaseline>,
    compose_prompt: Box<str>,
    predicate_surfaces: BTreeMap<String, usize>,
}

impl SystemDeclarations {
    pub fn schema(&self) -> &ValidatedSchema {
        &self.schema
    }

    pub fn baseline(&self) -> &Arc<SystemSchemaBaseline> {
        &self.baseline
    }

    pub fn compose_prompt(&self) -> &str {
        &self.compose_prompt
    }

    pub fn predicate(&self, surface: &str) -> Option<&PredicateDef> {
        if surface.len() > SCHEMA_NAME_MAX_LEN * char::len_utf8(char::MAX) {
            return None;
        }
        let ordinal = self
            .predicate_surfaces
            .get(surface)
            .or_else(|| self.predicate_surfaces.get(&predicate_surface_key(surface)))?;
        match &self.schema.as_schema().items[*ordinal] {
            SchemaItem::Predicate(predicate) => Some(predicate),
            _ => None,
        }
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
        let mut predicate_surfaces = BTreeMap::new();
        for (ordinal, item) in schema.as_schema().items.iter().enumerate() {
            if let SchemaItem::Predicate(predicate) = item {
                for surface in std::iter::once(&predicate.name).chain(&predicate.aliases) {
                    predicate_surfaces.insert(predicate_surface_key(surface), ordinal);
                }
            }
        }
        let baseline =
            SystemSchemaBaseline::new(schema.as_schema(), SchemaSnapshotLimits::EMBEDDED)
                .map_err(|error| SystemDeclarationError::Baseline(Arc::new(error)))?;
        Ok(Arc::new(Self {
            schema,
            baseline: Arc::new(baseline),
            compose_prompt,
            predicate_surfaces,
        }))
    }
}

pub fn system_declarations() -> Result<Arc<SystemDeclarations>, SystemDeclarationError> {
    static SYSTEM: OnceLock<Result<Arc<SystemDeclarations>, SystemDeclarationError>> =
        OnceLock::new();
    SYSTEM.get_or_init(SystemDeclarations::load).clone()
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

    /// A stored `brain:` vocabulary definition conflicts with the embedded schema.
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
    use brain_core::EntityType;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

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
    fn person_resolves_to_id_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        // Verify the Person entity-type row exists at PERSON_ID.
        use crate::tables::entity_type::ENTITY_TYPES_TABLE;
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let row = t
            .get(&EntityType::PERSON_ID.raw())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.name, "Person");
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
    fn system_schema_entity_type_ids_are_stable() {
        use crate::tables::entity_type::ENTITY_TYPES_TABLE;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        for (expected_id, name) in [
            (1u32, "Person"),
            (2, "Organization"),
            (3, "Project"),
            (4, "Event"),
            (5, "Place"),
            (6, "Concept"),
        ] {
            let row = t
                .get(&expected_id)
                .unwrap()
                .unwrap_or_else(|| panic!("EntityTypeId({expected_id}) ({name}) missing"))
                .value();
            assert_eq!(row.name, name, "id {expected_id}");
        }
    }

    #[test]
    fn system_schema_predicate_ids_are_stable() {
        use crate::schema::predicate::predicate_lookup_by_qname;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        for (expected_id, name) in [
            (1u32, "behavior_tone"),
            (2, "behavior_style"),
            (3, "behavior_avoids"),
            (4, "behavior_prefers"),
            (5, "behavior_constraint"),
        ] {
            let row = predicate_lookup_by_qname(&rtxn, DeclScope::base("brain"), name)
                .unwrap()
                .unwrap_or_else(|| panic!("brain:{name} predicate missing"));
            assert_eq!(row.id.raw(), expected_id, "brain:{name}");
        }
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

    /// Regression for the `entities=0` extraction bug: a DB seeded
    /// before the full entity-type vocabulary landed (simulated here
    /// by deleting the entity-type rows) must have those types
    /// back-filled on reopen. The classifier reads them as its model
    /// label set — a stale, empty snapshot yielded zero spans and the
    /// pipeline persisted zero entities.
    #[test]
    fn reopen_backfills_missing_entity_types() {
        use crate::tables::entity_type::ENTITY_TYPES_TABLE;
        use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
        use redb::ReadableTable;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();

            // Simulate a stale seed: wipe every entity-type row and the
            // relation types alongside them, leaving the active
            // schema-version row intact, so the next open takes the
            // reconcile (Some(version)) branch with an empty entity-type
            // table. A relation type records the entity types its endpoints
            // are constrained to, so the two registries are one set — a seed
            // missing the nouns is missing the edges declared over them too.
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
                let keys: Vec<u32> = t.iter().unwrap().map(|e| e.unwrap().0.value()).collect();
                for k in keys {
                    t.remove(&k).unwrap();
                }
            }
            {
                let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
                let keys: Vec<u32> = t.iter().unwrap().map(|e| e.unwrap().0.value()).collect();
                for k in keys {
                    t.remove(&k).unwrap();
                }
            }
            {
                let mut t = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
                let keys: Vec<(String, [u8; 16])> = t
                    .iter()
                    .unwrap()
                    .map(|e| {
                        let (k, _) = e.unwrap();
                        let (space, qname) = k.value();
                        (qname.to_string(), space)
                    })
                    .collect();
                for (qname, space) in keys {
                    t.remove(&(space, qname.as_str())).unwrap();
                }
            }
            wtxn.commit().unwrap();

            // Confirm both registries really are empty before reopen.
            let rtxn = db.begin_read().unwrap();
            let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
            assert_eq!(t.iter().unwrap().count(), 0, "precondition: types wiped");
            let rt = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            assert_eq!(
                rt.iter().unwrap().count(),
                0,
                "precondition: relation types wiped"
            );
            let rt_idx = rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
            assert_eq!(
                rt_idx.iter().unwrap().count(),
                0,
                "precondition: relation-type qname index wiped"
            );
        }

        // Reopen takes the reconcile branch and must back-fill.
        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let names: Vec<String> = t
            .iter()
            .unwrap()
            .map(|e| e.unwrap().1.value().name)
            .collect();
        for expected in [
            "Person",
            "Organization",
            "Project",
            "Event",
            "Place",
            "Concept",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "entity type {expected} must be back-filled on reopen; got {names:?}",
            );
        }
    }
}
