//! System schema bootstrap.
//!
//! At `MetadataDb::open`, this module:
//!
//! 1. Parses + validates the embedded [`SYSTEM_SCHEMA_SOURCE`].
//! 2. Reads the current active version for the `brain:` namespace.
//! 3. If unset (fresh DB), runs `schema_upload` to persist + fan
//!    out into the entity_type / predicate / relation_type /
//!    extractor intern paths.
//! 4. If already active (existing DB), reconciles the embedded
//!    extractor definitions against `EXTRACTORS_TABLE` so a
//!    codebase upgrade that adds a built-in extractor back-fills
//!    on next open. Same-content rows no-op; missing rows land;
//!    diverged rows surface as a hard error so an operator-visible
//!    upgrade conflict isn't silently overwritten.
//!
//! Parse / validate failures **panic** — the source is
//! `include_str!()` content; a failure is a build bug, not a
//! runtime condition.

use brain_protocol::schema::{parse_schema, validate_system_schema, ValidatedSchema};
use redb::{Database, ReadableDatabase, WriteTransaction};

use crate::schema::apply::{apply_schema_definitions, SchemaApplyError};
use crate::schema::store::{schema_active, schema_upload, SchemaStoreError};
use crate::tables::scope::DeclScope;

/// The embedded system-schema DSL source. Single source of truth
/// for the built-in `brain:*` types.
pub const SYSTEM_SCHEMA_SOURCE: &str = include_str!("schema.brain");

/// The namespace name the system schema declares. Reserved.
pub const SYSTEM_SCHEMA_NAMESPACE: &str = "brain";

#[derive(thiserror::Error, Debug)]
pub enum SystemSchemaError {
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

    #[error("system extractor upgrade: {0}")]
    ExtractorUpgrade(#[from] crate::extractor::ops::ExtractorOpError),

    /// A stored `brain:` definition diverges from the embedded
    /// schema during reconciliation. Surfaced so an operator-edited
    /// `schema.brain` that breaks a prior definition (entity type,
    /// predicate, relation type, or extractor) isn't silently
    /// overwritten. Bumping the schema version (via a real
    /// SCHEMA_UPLOAD) is the recovery path.
    #[error("reconciliation of embedded system schema failed: {0}")]
    Reconcile(#[from] SchemaApplyError),
}

/// Seed the system schema on first open; reconcile on subsequent
/// opens. Both branches are idempotent for inputs that match the
/// stored state.
pub fn seed_system_schema(db: &Database) -> Result<(), SystemSchemaError> {
    seed_system_schema_at(db, None)
}

/// [`seed_system_schema`] for a store at one level of the space layout. The
/// system namespace's registry row is seeded where the registry lives (the
/// shard store) and the system schema where schema lives (a namespace's
/// `ns.meta`); a store holding every table gets both. A space store holds
/// neither and is not seeded.
///
/// # Errors
/// As [`seed_system_schema`].
pub fn seed_system_schema_at(
    db: &Database,
    level: Option<crate::tables::StoreLevel>,
) -> Result<(), SystemSchemaError> {
    use crate::tables::StoreLevel;
    if level == Some(StoreLevel::Space) {
        return Ok(());
    }
    // A namespace's `ns.meta` mirrors the system namespace's row too.
    let seeds_registry = level != Some(StoreLevel::Space);
    let seeds_schema = matches!(level, None | Some(StoreLevel::Namespace));
    if level.is_some() {
        // `MetadataDb::open_at` materialized this level's tables; running the
        // full set here would put every other level's tables in this file.
        let wtxn = db.begin_write()?;
        if seeds_registry {
            crate::namespace::seed_system_namespace(&wtxn, now_unix_nanos())?;
        }
        wtxn.commit()?;
        if !seeds_schema {
            return Ok(());
        }
        return seed_schema_rows(db);
    }
    // Ensure every metadata table is materialized before any read.
    // In production this is a no-op (MetadataDb::open already runs
    // open_or_init_schema which calls materialize_all_tables), but
    // direct callers (tests, internal tooling) get the same shape
    // without each site having to remember the dance. The op is
    // idempotent — see `materialize_all_tables_is_idempotent`.
    {
        let wtxn = db.begin_write()?;
        crate::tables::materialize_all_tables(&wtxn)?;
        wtxn.commit()?;
    }

    {
        let wtxn = db.begin_write()?;
        // Seed the reserved `brain` system namespace at id 0 so every shard
        // has the tenant boundary's system slot present from byte zero.
        // Idempotent on reopen.
        crate::namespace::seed_system_namespace(&wtxn, now_unix_nanos())?;
        wtxn.commit()?;
    }
    seed_schema_rows(db)
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Seed the system schema on first open, reconcile it on later ones.
fn seed_schema_rows(db: &Database) -> Result<(), SystemSchemaError> {
    let schema = parse_schema(SYSTEM_SCHEMA_SOURCE)
        .expect("system schema must parse — include_str!() content is compile-time");
    let validated = validate_system_schema(&schema).unwrap_or_else(|errs| {
        panic!(
            "system schema must validate — include_str!() content is compile-time. Errors: {errs:?}"
        )
    });

    let active = {
        let rtxn = db.begin_read()?;
        schema_active(&rtxn, DeclScope::base(SYSTEM_SCHEMA_NAMESPACE))?
    };

    let now = now_unix_nanos();

    let wtxn = db.begin_write()?;
    match active {
        None => {
            // SPACE_BASE: the built-ins are the whole deployment's, not any
            // one space's. See the note on the other apply call below.
            schema_upload(&wtxn, &validated, crate::tables::scope::SPACE_BASE, now)?;
        }
        Some(version) => {
            reconcile_system_schema(&wtxn, &validated, version, now)?;
        }
    }
    wtxn.commit()?;
    Ok(())
}

/// Re-apply the embedded schema's full vocabulary against the stored
/// `brain:` namespace on every reopen so a codebase upgrade that adds
/// entity types, predicates, relation types, or extractors back-fills
/// the missing rows. Same-content rows no-op (the intern paths are
/// idempotent at the active version); genuinely diverged rows surface
/// as an error so an operator-edited definition isn't silently
/// overwritten.
///
/// The earlier reconcile path covered extractors only, which meant a
/// DB seeded before the rich entity-type vocabulary landed never grew
/// the new `brain:` entity types. The classifier reads those types as
/// its GLiNER label set, so a stale snapshot produced zero labels and
/// the extraction pipeline yielded zero entities. Re-applying the whole
/// definition set closes that gap.
fn reconcile_system_schema(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    schema_version: u32,
    now_unix_nanos: u64,
) -> Result<(), SystemSchemaError> {
    upgrade_system_extractors(wtxn, validated, schema_version)?;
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

/// Bring the built-in `brain:` extractor rows up to the compiled definitions.
///
/// The system extractors (e.g. the LLM tier's prompt and output schema) are
/// code, not operator data: nobody can edit the reserved `brain` namespace —
/// user uploads to it are rejected. But the runtime extractors are
/// materialised from these stored rows, so without this a changed built-in
/// definition could never reach an existing database, and the strict
/// divergence check below would even refuse to open it. Rows are replaced in
/// place (same id), so audit rows and mention provenance keep resolving.
fn upgrade_system_extractors(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    schema_version: u32,
) -> Result<(), SystemSchemaError> {
    use brain_protocol::schema::SchemaItem;
    let schema = validated.as_schema();
    for item in &schema.items {
        let SchemaItem::Extractor(e) = item else {
            continue;
        };
        let blob = serde_json::to_vec(e)
            .map_err(|err| SchemaApplyError::ExtractorEncode(err.to_string()))?;
        let kind = crate::schema::apply::map_extractor_kind(e.kind);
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
    use crate::schema::store::{schema_get, schema_list};
    use brain_core::EntityType;

    #[test]
    fn system_schema_parses_and_validates() {
        let schema = parse_schema(SYSTEM_SCHEMA_SOURCE).expect("system schema parses");
        let _ = validate_system_schema(&schema).expect("system schema validates under system mode");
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
    fn seed_first_open_creates_brain_v1() {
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
        assert_eq!(row.validator_version, 1);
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
        assert_eq!(all.len(), 3);
        let names: Vec<&str> = all.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"entity_mentions"));
        assert!(names.contains(&"gliner"));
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
        let entity_mentions = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "entity_mentions",
        )
        .unwrap()
        .expect("entity_mentions registered");
        let gliner = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "gliner",
        )
        .unwrap()
        .expect("gliner registered");
        let llm_predicate = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "llm_predicate",
        )
        .unwrap()
        .expect("llm_predicate registered");
        assert_eq!(entity_mentions.id().raw(), 1);
        assert_eq!(gliner.id().raw(), 2);
        assert_eq!(llm_predicate.id().raw(), 3);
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
        // Predicates are an OPEN vocabulary: the seed declares ONLY the five
        // `behavior_*` predicates (resolved by qname by MATERIALIZE_PROCEDURAL).
        // Every domain predicate is coined on the fly at write time and is
        // deliberately absent from the seed.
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

        // A removed domain predicate must NOT be pre-seeded.
        assert!(
            predicate_lookup_by_qname(&rtxn, DeclScope::base("brain"), "works_at")
                .unwrap()
                .is_none(),
            "brain:works_at must not be seeded — predicates are open-vocab"
        );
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
            "entity_mentions",
        )
        .unwrap()
        .unwrap();
        let ast: brain_protocol::schema::ExtractorDef =
            serde_json::from_slice(&row.definition_blob).expect("decode AST");
        assert_eq!(ast.name, "entity_mentions");
        assert!(
            matches!(
                ast.target,
                brain_protocol::schema::ExtractorTarget::EntityOrStatement
            ),
            "entity_mentions targets the union of entity + statement kinds",
        );
        // One pattern: the initials form. The run-of-capitalised-words
        // pattern was removed — it read a sentence-initial determiner as
        // part of the following name and cut identifiers at punctuation.
        let has_patterns = ast.fields.iter().any(
            |f| matches!(f, brain_protocol::schema::ExtractorField::Patterns(p) if p.len() == 1),
        );
        assert!(has_patterns);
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
        assert_eq!(all.len(), 3, "reopen must not duplicate built-ins");
    }

    /// Reconciliation back-fills a built-in extractor row that's
    /// missing on reopen. Simulates the upgrade-time silent drift
    /// case: a deployment booted under a prior codebase version
    /// that pre-dated the row's introduction; the new boot picks
    /// it up.
    #[test]
    fn reconciliation_backfills_missing_extractor() {
        use crate::tables::extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE};
        use crate::tables::scope::SPACE_BASE;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            seed_system_schema(&db).unwrap();

            // Manually drop the `gliner` row + its qname index
            // entry to simulate a DB that pre-dates that extractor's
            // addition. The schema-active row stays as-is so the
            // reconcile branch (not the seed branch) fires on
            // reopen.
            let wtxn = db.begin_write().unwrap();
            let removed_id = {
                let mut idx = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE).unwrap();
                let guard = idx.remove(&(SPACE_BASE, "brain:gliner")).unwrap().unwrap();
                guard.value()
            };
            {
                let mut t = wtxn.open_table(EXTRACTORS_TABLE).unwrap();
                t.remove(&removed_id).unwrap().unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Reopen — reconcile should re-intern `gliner`.
        let db = Database::open(&path).unwrap();
        seed_system_schema(&db).unwrap();

        let rtxn = db.begin_read().unwrap();
        let restored = crate::extractor::ops::extractor_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "gliner",
        )
        .unwrap()
        .expect("gliner restored by reconciliation");
        assert_eq!(restored.namespace, "brain");
        assert_eq!(restored.name, "gliner");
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

    /// A diverged BUILT-IN extractor row (same qname, different
    /// definition_blob) is restored to the compiled definition on reopen, in
    /// place (same id). System extractors are code: the runtime is built from
    /// these rows, and the reserved `brain` namespace cannot be uploaded to,
    /// so refusing (the old contract) left a changed built-in prompt unable
    /// to ever reach an existing database.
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
                t.get(&1u32).unwrap().unwrap().value()
            };
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(EXTRACTORS_TABLE).unwrap();
                let tampered = ExtractorDefinition::new(
                    brain_core::ExtractorId::from(1),
                    "brain".into(),
                    "entity_mentions".into(),
                    brain_core::ExtractorKind::Pattern,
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
        seed_system_schema(&db).expect("a diverged built-in is upgraded, not refused");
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
    /// back-filled on reopen. The classifier reads them as its GLiNER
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
