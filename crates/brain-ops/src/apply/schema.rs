//! Apply schema-shaped phases: `UpsertSchema` — the single phase behind
//! every schema mutation (UPLOAD / REPLACE / DROP).
//!
//! It reconstructs the schema document from `Phase::UpsertSchema.blob`
//! (DSL source for UPLOAD / REPLACE, re-parsed here; serde_json for a
//! targeted DROP, whose narrowed form has no DSL source), applies the
//! destructive delta first (REPLACE's `replace_all` drops the declared
//! vocabulary the new document does not re-state unchanged; DROP's `drops`
//! removes specific targets), then delegates to
//! [`brain_metadata::schema::store::schema_upload`] which atomically writes
//! the schema-version row, updates the active-version pointer, fans out
//! predicate/relation-type/entity-type/extractor interns, and re-flags
//! pre-existing statements outside the new vocabulary — all inside the same
//! wtxn. Recovery runs the identical sequence, so replay converges on the
//! same state the live write produced.

use brain_metadata::entity::types::EntityTypeOpError;
use brain_metadata::extractor::ops::{extractor_drop_declared, ExtractorOpError};
use brain_metadata::relation::types::{
    relation_type_drop_one, relation_type_drop_schema_declared, RelationTypeOpError,
};
use brain_metadata::schema::apply::{resolve_redeclarations, SchemaApplyError};
use brain_metadata::schema::hierarchy::HierarchyError;
use brain_metadata::schema::kind::KindOpError;
use brain_metadata::schema::predicate::{
    predicate_drop_one, predicate_drop_schema_declared, PredicateOpError,
};
use brain_metadata::schema::store::{
    declared_context_wtxn, schema_upload_with_mode, SchemaStoreError, SourceMode,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::DeclScope;
use brain_planner::executor::writer::WriteRefusal;
use brain_protocol::schema::{parse_schema, validate_with, ValidatedSchema};
use brain_protocol::schema_drop_target;
use redb::WriteTransaction;

use super::ApplyError;
use crate::write::{Phase, PhaseAck, Write};

/// Apply [`Phase::UpsertSchema`].
///
/// `Phase.blob` carries the raw DSL source text as UTF-8 bytes. The
/// handler already parsed + validated before calling submit; we
/// re-parse + re-validate as a safety check (deterministic + cheap;
/// a divergence here indicates a build-time bug in the protocol
/// crate). The actual persistence + fan-out lives in
/// `brain_metadata::schema::store::schema_upload` so the write path
/// shares one canonical implementation with the system-schema
/// bootstrap.
pub fn apply_upsert_schema(
    wtxn: &WriteTransaction,
    phase: &Phase,
    _write: &Write,
) -> Result<PhaseAck, ApplyError> {
    let Phase::UpsertSchema {
        space,
        blob,
        created_at_unix_nanos,
        replace_all,
        drops,
        ..
    } = phase
    else {
        return Err(ApplyError::PhaseMisShape("expected UpsertSchema"));
    };

    // Blob format is chosen by the op: UPLOAD / REPLACE carry the DSL source
    // text (re-parsed here, so replay stays authoritative against the running
    // binary's parser); targeted DROP carries the already-narrowed schema as
    // serde_json (its narrowed form has no DSL source to re-parse), keyed off
    // a non-empty `drops` delta. Both paths yield a `Schema` that is validated
    // uniformly below.
    let parsed = if drops.is_empty() {
        let source = std::str::from_utf8(blob).map_err(|e| {
            ApplyError::Invariant(format!("UpsertSchema blob is not UTF-8 source text: {e}"))
        })?;
        parse_schema(source)
            .map_err(|e| ApplyError::Invariant(format!("UpsertSchema re-parse failed: {e:?}")))?
    } else {
        serde_json::from_slice(blob).map_err(|e| {
            ApplyError::Invariant(format!(
                "UpsertSchema drop blob is not valid schema json: {e}"
            ))
        })?
    };
    // Uploads can refer to declarations in the active schema. Replacements
    // and drops validate against the system schema and their own declarations.
    let destructive = *replace_all || !drops.is_empty();
    let mode = if destructive {
        SourceMode::Replace
    } else {
        SourceMode::Merge
    };
    let context_scope = if destructive {
        DeclScope::base(SYSTEM_SCHEMA_NAMESPACE)
    } else {
        DeclScope::space(parsed.namespace.as_str(), *space)
    };
    let ctx = declared_context_wtxn(wtxn, context_scope)
        .map_err(|e| schema_store_err("declared context", e))?;
    let validated = validate_with(&parsed, &ctx).map_err(|errs| {
        ApplyError::SchemaAdmission(
            errs.into_iter()
                .next()
                .map_or_else(|| "schema validation failed".into(), |e| e.message),
        )
    })?;

    let namespace = validated.as_schema().namespace.clone();

    // Destructive delta first, then the (additive) upload — the same order the
    // REPLACE / DROP handlers use, so live apply and WAL replay converge on
    // identical state. UPLOAD carries an empty delta and skips both branches.
    let dropped = apply_schema_delta(
        wtxn,
        DeclScope::space(&namespace, *space),
        *replace_all,
        drops,
        &validated,
        *created_at_unix_nanos,
    )?;

    // The scope comes off the phase, not off the `Write` and not off any
    // state read in here. The entity-type registry is keyed
    // `(namespace, space, name)` and resolves `(ns, space) → (ns, base) →
    // (system, base)`, so where a definition lands decides who can ever see
    // it — and that decision belongs to the handler that accepted the
    // request, which is the only place the caller's explicit opt-in exists.
    //
    // This function is also the WAL-replay path's twin: recovery re-applies
    // from `SchemaUpdateBody.space`, which `wal_map` copies from this same
    // field. Reading the scope from anything but the phase would let replay
    // reach a different answer than the apply it has to reproduce.
    let version = schema_upload_with_mode(wtxn, &validated, *space, *created_at_unix_nanos, mode)
        .map_err(|e| schema_store_err("schema_upload", e))?;

    Ok(PhaseAck::UpsertedSchema {
        namespace,
        version,
        dropped: u32::try_from(dropped).unwrap_or(u32::MAX),
    })
}

/// Apply the destructive schema delta carried on an `UpsertSchema` phase.
///
/// REPLACE drops declared predicates and relation types that the new document
/// does not restate unchanged, plus every declared extractor in the scope.
/// DROP removes each named target and returns `NotFound` with the target kind
/// (`predicate` or `relation_type`) if the scope does not declare it.
/// Both run before the additive upload. The `SCHEMA_REPLACE` and `SCHEMA_DROP`
/// handlers enforce the in-use gate.
fn apply_schema_delta(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    replace_all: bool,
    drops: &[(u8, String)],
    validated: &ValidatedSchema,
    now_unix_nanos: u64,
) -> Result<usize, ApplyError> {
    let mut dropped = 0usize;
    if replace_all {
        let redeclared = resolve_redeclarations(wtxn, validated, scope.space_id(), now_unix_nanos)
            .map_err(|e| schema_apply_err("resolve redeclarations", e))?;
        dropped += predicate_drop_schema_declared(wtxn, scope, &redeclared.predicates)
            .map_err(|e| predicate_err("predicate drop-all", e))?;
        dropped += relation_type_drop_schema_declared(wtxn, scope, &redeclared.relation_types)
            .map_err(|e| relation_type_err("relation_type drop-all", e))?;
        dropped += extractor_drop_declared(wtxn, scope)
            .map_err(|e| extractor_err("extractor drop-all", e))?;
    }
    for (kind, name) in drops {
        match *kind {
            schema_drop_target::PREDICATE => {
                predicate_drop_one(wtxn, scope, name)
                    .map_err(|e| predicate_err("predicate drop", e))?
                    .ok_or_else(|| ApplyError::NotFound {
                        what: "predicate",
                        detail: name.clone(),
                    })?;
                dropped += 1;
            }
            schema_drop_target::RELATION_TYPE => {
                relation_type_drop_one(wtxn, scope, name)
                    .map_err(|e| relation_type_err("relation_type drop", e))?
                    .ok_or_else(|| ApplyError::NotFound {
                        what: "relation_type",
                        detail: name.clone(),
                    })?;
                dropped += 1;
            }
            other => {
                return Err(ApplyError::Invariant(format!(
                    "UpsertSchema carried unknown drop kind {other}"
                )));
            }
        }
    }
    Ok(dropped)
}

fn schema_store_err(ctx: &str, error: SchemaStoreError) -> ApplyError {
    match error {
        SchemaStoreError::Apply(error) => schema_apply_err(ctx, error),
        SchemaStoreError::Predicate(error) => predicate_err(ctx, error),
        SchemaStoreError::Storage(_)
        | SchemaStoreError::Table(_)
        | SchemaStoreError::Transaction(_)
        | SchemaStoreError::VersionOverflow { .. }
        | SchemaStoreError::Encode(_) => ApplyError::Metadata(format!("{ctx}: {error}")),
    }
}

fn schema_apply_err(ctx: &str, error: SchemaApplyError) -> ApplyError {
    match error {
        SchemaApplyError::Predicate(error) => predicate_err(ctx, error),
        SchemaApplyError::RelationType(error) => relation_type_err(ctx, error),
        SchemaApplyError::Extractor(error) => extractor_err(ctx, error),
        SchemaApplyError::EntityType(EntityTypeOpError::AlreadyExists { .. })
        | SchemaApplyError::Kind(KindOpError::Conflict(_) | KindOpError::Capacity) => {
            ApplyError::Refused(WriteRefusal::StateConflict(error.to_string()))
        }
        SchemaApplyError::Hierarchy(
            HierarchyError::NotFound(_)
            | HierarchyError::TierTooLow { .. }
            | HierarchyError::AlreadyCyclic { .. }
            | HierarchyError::WouldCloseCycle { .. }
            | HierarchyError::SearchTooLarge(_),
        ) => ApplyError::InvalidRequest(error.to_string()),
        SchemaApplyError::Storage(_)
        | SchemaApplyError::Table(_)
        | SchemaApplyError::ExtractorEncode(_)
        | SchemaApplyError::EntityType(
            EntityTypeOpError::Storage(_)
            | EntityTypeOpError::Table(_)
            | EntityTypeOpError::IdMarkLost,
        )
        | SchemaApplyError::Kind(
            KindOpError::Storage(_)
            | KindOpError::Table(_)
            | KindOpError::Commit(_)
            | KindOpError::IdMarkLost,
        )
        | SchemaApplyError::Hierarchy(
            HierarchyError::Storage(_) | HierarchyError::Table(_) | HierarchyError::KeyDecode(_),
        ) => ApplyError::Metadata(format!("{ctx}: {error}")),
    }
}

fn predicate_err(ctx: &str, error: PredicateOpError) -> ApplyError {
    match error {
        PredicateOpError::InvalidIdentifier { .. } => ApplyError::InvalidRequest(error.to_string()),
        PredicateOpError::AlreadyExists { .. } => {
            ApplyError::Refused(WriteRefusal::StateConflict(error.to_string()))
        }
        PredicateOpError::Storage(_)
        | PredicateOpError::Table(_)
        | PredicateOpError::Dependency(_)
        | PredicateOpError::NotFound(_)
        | PredicateOpError::IdMarkLost => ApplyError::Metadata(format!("{ctx}: {error}")),
    }
}

fn relation_type_err(ctx: &str, error: RelationTypeOpError) -> ApplyError {
    match error {
        RelationTypeOpError::InvalidIdentifier { .. } => {
            ApplyError::InvalidRequest(error.to_string())
        }
        RelationTypeOpError::AlreadyExists { .. } => {
            ApplyError::Refused(WriteRefusal::StateConflict(error.to_string()))
        }
        RelationTypeOpError::Storage(_)
        | RelationTypeOpError::Table(_)
        | RelationTypeOpError::IdMarkLost => ApplyError::Metadata(format!("{ctx}: {error}")),
    }
}

fn extractor_err(ctx: &str, error: ExtractorOpError) -> ApplyError {
    match error {
        ExtractorOpError::InvalidIdentifier { .. } | ExtractorOpError::NotSystemNamespace(_) => {
            ApplyError::InvalidRequest(error.to_string())
        }
        ExtractorOpError::AlreadyExists { .. } => {
            ApplyError::Refused(WriteRefusal::StateConflict(error.to_string()))
        }
        ExtractorOpError::Storage(_)
        | ExtractorOpError::Table(_)
        | ExtractorOpError::NotFound { .. }
        | ExtractorOpError::IdMarkLost => ApplyError::Metadata(format!("{ctx}: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::entity::types::entity_type_lookup_rtxn;
    use brain_metadata::tables::scope::SPACE_BASE;
    use brain_metadata::MetadataDb;
    use tempfile::TempDir;

    use crate::write::WriteId;

    /// The declared type is `Widget` and deliberately NOT one of the system
    /// schema's built-ins (`Person`, `Organization`, `Project`, `Event`,
    /// `Place`, `Concept`). Those resolve from every scope through the
    /// chain's last rung, `(SYSTEM, SPACE_BASE)`, so naming one here would
    /// make "does the base resolve this?" answer yes whatever the upload did
    /// — a scope assertion that can never fail.
    const SOURCE: &str = r#"
namespace acme

define entity_type Widget {
}
"#;

    /// A space that is NOT the base, and a sibling of it, for the
    /// overlay-visibility assertions.
    fn space_a() -> [u8; 16] {
        brain_core::SpaceId::derive_from_string("acme", "tenant:user-a").into()
    }
    fn space_b() -> [u8; 16] {
        brain_core::SpaceId::derive_from_string("acme", "tenant:user-b").into()
    }

    fn upload_phase(space: [u8; 16], source: &str, replace_all: bool) -> Phase {
        Phase::UpsertSchema {
            namespace: "acme".into(),
            version: 1,
            space,
            blob: source.as_bytes().to_vec(),
            declared_predicates: Vec::new(),
            declared_relation_types: Vec::new(),
            declared_entity_types: Vec::new(),
            created_at_unix_nanos: 1_700_000_000_000,
            replace_all,
            drops: Vec::new(),
        }
    }

    /// Does `name` resolve for a reader at `space`? Walks the real
    /// `(ns, space) → (ns, base) → (system, base)` chain, so this is the
    /// question a reader actually asks — not a scope-exact probe.
    fn resolves_at(db: &MetadataDb, space: [u8; 16], name: &str) -> bool {
        let rtxn = db.read_txn().unwrap();
        let ns = brain_metadata::namespace::namespace_lookup_by_name(&rtxn, "acme")
            .unwrap()
            .expect("the upload interns its namespace");
        entity_type_lookup_rtxn(
            &rtxn,
            brain_metadata::TypeScope::space(ns.raw(), space),
            name,
        )
        .unwrap()
        .is_some()
    }

    fn apply_phase(db: &MetadataDb, phase: &Phase) {
        let write = Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            phase.clone(),
        );
        let wtxn = db.write_txn().unwrap();
        apply_upsert_schema(&wtxn, phase, &write).unwrap();
        wtxn.commit().unwrap();
    }

    fn dispatch_phase(
        db: &MetadataDb,
        wtxn: &brain_metadata::StatementWriteTransaction,
        phase: &Phase,
    ) -> Result<PhaseAck, ApplyError> {
        let write = Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            phase.clone(),
        );
        crate::apply::dispatch(wtxn, db, phase, &write)
    }

    #[test]
    fn conflicting_extractor_upload_refuses_and_rolls_back() {
        use brain_metadata::schema::store::schema_active;

        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let source = r#"
namespace acme
define entity_type Widget {
}
define extractor widget_mentions {
    kind: pattern
    target: entity Widget
    patterns [/widget/]
}
"#;
        apply_phase(&db, &upload_phase(SPACE_BASE, source, false));

        let changed = source.replace("/widget/", "/gadget/");
        let phase = upload_phase(SPACE_BASE, &changed, false);
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            dispatch_phase(&db, &wtxn, &phase),
            Err(ApplyError::Refused(WriteRefusal::StateConflict(detail)))
                if detail.contains("widget_mentions")
        ));
        wtxn.abort().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
            Some(1)
        );
    }

    #[test]
    fn conflicting_kind_upload_refuses_and_rolls_back() {
        use brain_metadata::schema::store::schema_active;

        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let source = r#"
namespace acme
define kind investment {
    cardinality: set
    temporal: event
    object: [entity, quantity]
    polarity: false
}
"#;
        let wtxn = db.statement_write_txn().unwrap();
        dispatch_phase(&db, &wtxn, &upload_phase(SPACE_BASE, source, false)).unwrap();
        wtxn.commit().unwrap();

        let changed = source.replace("polarity: false", "polarity: true");
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            dispatch_phase(&db, &wtxn, &upload_phase(SPACE_BASE, &changed, false)),
            Err(ApplyError::Refused(WriteRefusal::StateConflict(detail)))
                if detail.contains("investment")
        ));
        wtxn.abort().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
            Some(1)
        );
    }

    #[test]
    fn drop_refuses_missing_and_invalid_targets() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let blob = serde_json::to_vec(&parse_schema(SOURCE).unwrap()).unwrap();
        for (kind, expected) in [
            (schema_drop_target::PREDICATE, "predicate"),
            (schema_drop_target::RELATION_TYPE, "relation_type"),
        ] {
            let mut phase = upload_phase(SPACE_BASE, SOURCE, false);
            let Phase::UpsertSchema {
                blob: phase_blob,
                drops,
                ..
            } = &mut phase
            else {
                unreachable!("upload_phase constructs UpsertSchema");
            };
            phase_blob.clone_from(&blob);
            drops.push((kind, "missing".into()));
            let wtxn = db.statement_write_txn().unwrap();
            assert!(matches!(
                dispatch_phase(&db, &wtxn, &phase),
                Err(ApplyError::NotFound { what, detail })
                    if what == expected && detail == "missing"
            ));
            let Phase::UpsertSchema { drops, .. } = &mut phase else {
                unreachable!("upload_phase constructs UpsertSchema");
            };
            drops[0].1.clear();
            assert!(matches!(
                dispatch_phase(&db, &wtxn, &phase),
                Err(ApplyError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn revalidation_reports_the_first_admission_error() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let source = "namespace brain";
        let schema = parse_schema(source).unwrap();
        let expected = validate_with(&schema, &Default::default()).err().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            dispatch_phase(&db, &wtxn, &upload_phase(SPACE_BASE, source, false)),
            Err(ApplyError::SchemaAdmission(detail)) if detail == expected[0].message
        ));
    }

    #[test]
    fn declared_context_table_fault_remains_metadata_error() {
        use brain_metadata::tables::schema_version::SCHEMA_ACTIVE_VERSIONS_TABLE;

        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        let _active_table = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE).unwrap();
        assert!(matches!(
            dispatch_phase(&db, &wtxn, &upload_phase(SPACE_BASE, SOURCE, false)),
            Err(ApplyError::Metadata(detail)) if detail.starts_with("declared context: ")
        ));
    }

    /// The id `acme:<name>` resolves to for a reader at the namespace base,
    /// or `None` when nothing declares the name any more.
    fn predicate_id(db: &MetadataDb, name: &str) -> Option<brain_core::PredicateId> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::schema::predicate::predicate_lookup_by_qname(
            &rtxn,
            brain_metadata::DeclScope::base("acme"),
            name,
        )
        .unwrap()
        .map(|p| p.id)
    }

    /// Does a registry row still exist for `id`? A statement carrying a
    /// number no row answers to is a statement that asserts an empty qname,
    /// which is the degradation a removed declaration must produce.
    fn predicate_row_exists(db: &MetadataDb, id: brain_core::PredicateId) -> bool {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::schema::predicate::predicate_get(&rtxn, id)
            .unwrap()
            .is_some()
    }

    fn relation_type_id(db: &MetadataDb, name: &str) -> Option<brain_core::RelationTypeId> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::relation::types::relation_type_lookup_by_qname(
            &rtxn,
            brain_metadata::DeclScope::base("acme"),
            name,
        )
        .unwrap()
        .map(|r| r.id)
    }

    /// One predicate, declared on its own, for the replace assertions.
    const ALPHA: &str = "namespace acme\n\
                         define predicate alpha { kind: Fact object: Value<text> }\n";

    /// A replace that re-states a declaration unchanged must leave its id
    /// alone: every statement already written carries that number, and a
    /// re-minted id would leave all of them asserting an empty qname.
    #[test]
    fn a_replace_that_restates_its_vocabulary_keeps_the_predicate_identifier() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();

        apply_phase(&db, &upload_phase(SPACE_BASE, ALPHA, false));
        let old = predicate_id(&db, "alpha").expect("the upload declares alpha");

        apply_phase(&db, &upload_phase(SPACE_BASE, ALPHA, true));

        assert_eq!(
            predicate_id(&db, "alpha"),
            Some(old),
            "an unchanged declaration keeps the id its statements name"
        );
        assert!(predicate_row_exists(&db, old));
    }

    /// The other half of the contract: a declaration the new document drops
    /// really is gone, so its statements degrade to an empty qname rather
    /// than silently reading as some other predicate. Apply is unconditional
    /// by design; the handler tests assert the refusal that stops a caller
    /// reaching this state.
    #[test]
    fn a_replace_that_omits_a_predicate_leaves_its_identifier_naming_nothing() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let both = "namespace acme\n\
                    define predicate alpha { kind: Fact object: Value<text> }\n\
                    define predicate beta { kind: Fact object: Value<text> }\n";

        apply_phase(&db, &upload_phase(SPACE_BASE, both, false));
        let alpha = predicate_id(&db, "alpha").expect("the upload declares alpha");
        let beta = predicate_id(&db, "beta").expect("the upload declares beta");

        apply_phase(&db, &upload_phase(SPACE_BASE, ALPHA, true));

        assert_eq!(
            predicate_id(&db, "alpha"),
            Some(alpha),
            "re-stating one declaration must not disturb its id"
        );
        assert_eq!(
            predicate_id(&db, "beta"),
            None,
            "the omitted name resolves to nothing"
        );
        assert!(
            !predicate_row_exists(&db, beta),
            "and no registry row answers to the number its statements carry"
        );
    }

    /// Re-declaring a name under a DIFFERENT object constraint is not a
    /// re-statement: the rows already on disk were written under the old
    /// constraint, so the name has to start over on a fresh id rather than
    /// re-reading those rows as the new declaration.
    #[test]
    fn a_replace_that_changes_an_object_constraint_mints_a_new_identifier() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let changed = "namespace acme\ndefine predicate alpha { kind: Fact object: Memory }\n";

        apply_phase(&db, &upload_phase(SPACE_BASE, ALPHA, false));
        let old = predicate_id(&db, "alpha").expect("the upload declares alpha");

        apply_phase(&db, &upload_phase(SPACE_BASE, changed, true));

        let new_id = predicate_id(&db, "alpha").expect("the replace re-declares alpha");
        assert_ne!(
            new_id, old,
            "a changed constraint must not adopt the old id"
        );
        assert!(
            !predicate_row_exists(&db, old),
            "and the old number must answer to nothing"
        );
    }

    /// Relation types carry the same hazard through typed edges and relation
    /// metadata, which both stamp the relation-type id.
    ///
    /// The entity types are deliberately NOT the system schema's built-ins,
    /// for the reason given on [`SOURCE`].
    #[test]
    fn a_replace_that_restates_a_relation_type_keeps_its_identifier() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let source = "namespace acme\n\
                      define entity_type Widget {\n}\n\
                      define entity_type Gadget {\n}\n\
                      define relation_type owns {\n\
                          from: Widget\n\
                          to: Gadget\n\
                          cardinality: many-to-many\n\
                      }\n";

        apply_phase(&db, &upload_phase(SPACE_BASE, source, false));
        let old = relation_type_id(&db, "owns").expect("the upload declares owns");

        apply_phase(&db, &upload_phase(SPACE_BASE, source, true));

        assert_eq!(
            relation_type_id(&db, "owns"),
            Some(old),
            "an unchanged relation type keeps the id its edges name"
        );
    }

    #[test]
    fn upsert_schema_round_trips_and_increments_version() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();

        let phase = upload_phase(SPACE_BASE, SOURCE, false);
        let write = Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            phase.clone(),
        );

        {
            let wtxn = db.write_txn().unwrap();
            let ack = apply_upsert_schema(&wtxn, &phase, &write).unwrap();
            assert_eq!(
                ack,
                PhaseAck::UpsertedSchema {
                    namespace: "acme".into(),
                    version: 1,
                    dropped: 0,
                }
            );
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let active =
            brain_metadata::schema::store::schema_active(&rtxn, DeclScope::base("acme")).unwrap();
        assert_eq!(active, Some(1));
    }

    /// Apply a space-scoped phase and the WAL record built from that same
    /// phase into two separate databases, and require the two to agree about
    /// WHERE the declaration landed.
    ///
    /// This is the invariant that matters most about the scope living on the
    /// phase: replay has to reproduce the original apply, never decide a
    /// scope of its own. If `wal_map` dropped the space (as it did while the
    /// phase had no field to carry it) the replayed database would resolve
    /// `Widget` from the namespace base — visible to every sibling space —
    /// and the two sides of this assertion would diverge on the first
    /// restart, silently, long after the write was acked.
    #[test]
    fn wal_replay_of_a_space_scoped_upload_lands_in_the_same_space_as_the_live_apply() {
        use brain_metadata::recovery::phase_bodies::decode_schema_update;
        use brain_storage::recovery::MetadataSink;
        use brain_storage::wal::payload::WalPayload;

        let dir = TempDir::new().unwrap();
        let space = space_a();
        let phase = upload_phase(space, SOURCE, false);
        let write = Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            phase.clone(),
        );

        // Live apply.
        let live = MetadataDb::open(dir.path().join("live.redb")).unwrap();
        {
            let wtxn = live.write_txn().unwrap();
            apply_upsert_schema(&wtxn, &phase, &write).unwrap();
            wtxn.commit().unwrap();
        }

        // The WAL record the same phase journals, and the scope it carries.
        let payload = crate::writer::wal_map::phase_to_wal_payload(&phase, &write, None)
            .expect("schema payload mapping succeeds")
            .expect("UpsertSchema is WAL-mapped");
        let WalPayload::PhaseBody(record) = &payload else {
            panic!("expected a PhaseBody payload");
        };
        let body = decode_schema_update(&record.body).unwrap();
        assert_eq!(
            body.space, space,
            "the WAL body must record the scope the phase chose, verbatim"
        );

        // Replay into a fresh database, through the real recovery sink.
        let replayed = MetadataDb::open(dir.path().join("replayed.redb")).unwrap();
        replayed.apply(1, 1_700_000_000_000, &payload).unwrap();

        for (label, db) in [("live apply", &live), ("wal replay", &replayed)] {
            assert!(
                resolves_at(db, space, "Widget"),
                "{label}: the declaring space must resolve its own overlay"
            );
            assert!(
                !resolves_at(db, SPACE_BASE, "Widget"),
                "{label}: an overlay must not become the namespace base"
            );
            assert!(
                !resolves_at(db, space_b(), "Widget"),
                "{label}: a sibling space must not see another space's overlay"
            );
        }
    }

    /// The base-scoped counterpart, so the test above is pinning the scope
    /// and not just the fact that two code paths run the same function: the
    /// same document at `SPACE_BASE` is visible from every space, which is
    /// the opposite outcome from the same assertions.
    #[test]
    fn wal_replay_of_a_base_scoped_upload_stays_visible_from_every_space() {
        use brain_storage::recovery::MetadataSink;

        let dir = TempDir::new().unwrap();
        let phase = upload_phase(SPACE_BASE, SOURCE, false);
        let write = Write::single(
            WriteId::new(),
            brain_core::SpaceId::default(),
            phase.clone(),
        );
        let payload = crate::writer::wal_map::phase_to_wal_payload(&phase, &write, None)
            .expect("schema payload mapping succeeds")
            .expect("UpsertSchema is WAL-mapped");

        let replayed = MetadataDb::open(dir.path().join("replayed.redb")).unwrap();
        replayed.apply(1, 1_700_000_000_000, &payload).unwrap();

        assert!(resolves_at(&replayed, SPACE_BASE, "Widget"));
        assert!(
            resolves_at(&replayed, space_a(), "Widget"),
            "a namespace-base declaration resolves from any space in the namespace"
        );
        assert!(resolves_at(&replayed, space_b(), "Widget"));
    }
}
