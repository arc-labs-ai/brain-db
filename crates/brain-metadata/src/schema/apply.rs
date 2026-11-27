//! Fan-out from a `ValidatedSchema` into the existing
//! entity_type / predicate / relation_type intern paths.
//!
//! Called by [`crate::schema::store::schema_upload`] after the
//! schema-version row is written. The single code path used both
//! by the system-schema bootstrap and by every user `SCHEMA_UPLOAD`.

use std::collections::HashSet;

use brain_core::StatementKind;
use brain_core::{
    Cardinality, EntityTypeId, ExtractorKind, KindCardinality, PredicateId, TemporalModel,
};
use brain_protocol::schema::{
    CardinalityAst, ExtractorKindAst, ObjectTypeDecl, SchemaItem, StatementKindAst,
    SubjectTypeDecl, ValidatedSchema,
};
use redb::{ReadableTable, WriteTransaction};

use super::hierarchy::{relation_type_set_hierarchy, HierarchyError};
use super::kind::{kind_intern, KindOpError};
use super::predicate::{
    predicate_intern_with_subject, predicate_set_retention, predicate_set_volatile,
    ObjectConstraint, PredicateOpError, PredicateRedeclaration,
};
use crate::entity::types::{entity_type_intern, entity_type_lookup, EntityTypeOpError};
use crate::extractor::ops::{extractor_intern, ExtractorOpError};
use crate::relation::types::{
    relation_type_intern, RelationTypeOpError, RelationTypeRedeclaration,
};
use crate::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
use crate::tables::scope::{DeclScope, TypeScope};
use crate::tables::statement::{statement_flags, StatementMetadata, STATEMENTS_TABLE};

#[derive(thiserror::Error, Debug)]
pub enum SchemaApplyError {
    #[error("entity_type: {0}")]
    EntityType(#[from] EntityTypeOpError),
    #[error("predicate: {0}")]
    Predicate(#[from] PredicateOpError),
    #[error("relation_type: {0}")]
    RelationType(#[from] RelationTypeOpError),
    #[error("extractor: {0}")]
    Extractor(#[from] ExtractorOpError),
    #[error("kind: {0}")]
    Kind(#[from] KindOpError),
    #[error("hierarchy: {0}")]
    Hierarchy(#[from] HierarchyError),
    #[error("extractor encode: {0}")]
    ExtractorEncode(String),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
}

/// The declarations a validated schema re-states, resolved to the exact
/// storage form [`apply_schema_definitions`] will intern them as.
pub struct Redeclarations {
    pub predicates: Vec<PredicateRedeclaration>,
    pub relation_types: Vec<RelationTypeRedeclaration>,
}

fn resolve_predicate_declaration(
    wtxn: &WriteTransaction,
    type_scope: TypeScope,
    p: &brain_protocol::schema::PredicateDef,
) -> Result<PredicateRedeclaration, SchemaApplyError> {
    // A declared `Entity<Type>` range is carried through to storage so
    // `statement_create` can reject an object entity of the wrong type. An
    // unresolvable name degrades to "any entity type" rather than failing the
    // upload, matching `resolve_entity_type`'s leniency on the relation path.
    let object_entity_type = match declared_object_entity_type(&p.object) {
        Some(name) => resolve_entity_type(wtxn, type_scope, name)?,
        None => None,
    };
    let object_constraint = ObjectConstraint {
        object_type_byte: object_type_constraint_byte(&p.object),
        entity_type_id: object_entity_type.map_or(0, EntityTypeId::raw),
    };
    let subject_entity_type_id = match &p.subject {
        // The validator normally guarantees this name exists. If the row is
        // absent at apply time, the declaration degrades to "any subject"
        // rather than failing the upload, matching the object side.
        Some(SubjectTypeDecl::Entity { entity_type }) => {
            resolve_entity_type(wtxn, type_scope, entity_type)?.map_or(0, EntityTypeId::raw)
        }
        Some(SubjectTypeDecl::Any) | None => 0,
    };
    Ok(PredicateRedeclaration {
        name: p.name.clone(),
        kind_constraint: map_statement_kind(p.kind),
        object_constraint,
        subject_entity_type_id,
        description: p.description.as_deref().unwrap_or("").to_string(),
        is_stateful: p.resolved_stateful(),
    })
}

fn resolve_relation_type_declaration(
    wtxn: &WriteTransaction,
    type_scope: TypeScope,
    r: &brain_protocol::schema::RelationTypeDef,
) -> Result<RelationTypeRedeclaration, SchemaApplyError> {
    Ok(RelationTypeRedeclaration {
        name: r.name.clone(),
        from_type: resolve_entity_type(wtxn, type_scope, &r.from_type)?,
        to_type: resolve_entity_type(wtxn, type_scope, &r.to_type)?,
        cardinality: map_cardinality(r.cardinality),
        is_symmetric: r.symmetric,
        description: r.description.as_deref().unwrap_or("").to_string(),
    })
}

/// Resolve the declarations `validated` re-states to the exact storage form
/// [`apply_schema_definitions`] will intern them as.
pub fn resolve_redeclarations(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    space: [u8; 16],
    now_unix_nanos: u64,
) -> Result<Redeclarations, SchemaApplyError> {
    let schema = validated.as_schema();
    let namespace_id =
        crate::namespace::namespace_intern_or_get(wtxn, schema.namespace.as_str(), now_unix_nanos)
            .map_err(|e| SchemaApplyError::ExtractorEncode(format!("namespace resolve: {e}")))?
            .raw();
    let type_scope = TypeScope::space(namespace_id, space);
    // Entity types must be interned before resolution: a declared range must
    // resolve to the id the later fan-out stores, including when a replace
    // introduces or shadows that entity type.
    for item in &schema.items {
        if let SchemaItem::EntityType(e) = item {
            entity_type_intern(wtxn, type_scope, &e.name, Vec::new(), now_unix_nanos)?;
        }
    }
    let mut out = Redeclarations {
        predicates: Vec::new(),
        relation_types: Vec::new(),
    };
    for item in &schema.items {
        match item {
            SchemaItem::Predicate(p) => {
                out.predicates
                    .push(resolve_predicate_declaration(wtxn, type_scope, p)?);
            }
            SchemaItem::RelationType(r) => out
                .relation_types
                .push(resolve_relation_type_declaration(wtxn, type_scope, r)?),
            _ => {}
        }
    }
    Ok(out)
}

/// Walk `validated.items` in source order and intern each
/// definition. Extractors are skipped.
/// `space` is the scope the document is being applied AT:
/// [`SPACE_BASE`] for the tenant's namespace-wide schema, or a real space
/// for an overlay that only that space sees. Every definition in one
/// document lands at one scope — a document is the unit of declaration,
/// so it cannot be half base and half overlay.
///
/// [`SPACE_BASE`]: crate::tables::scope::SPACE_BASE
pub fn apply_schema_definitions(
    wtxn: &WriteTransaction,
    validated: &ValidatedSchema,
    space: [u8; 16],
    schema_version: u32,
    now_unix_nanos: u64,
) -> Result<(), SchemaApplyError> {
    let schema = validated.as_schema();
    let namespace = schema.namespace.as_str();
    // Entity types are scoped by the owning tenant, so resolve the
    // schema's namespace to its id once. `namespace_intern_or_get` is the
    // same call the write path uses, so a first-ever upload for a
    // namespace registers it here rather than failing to resolve.
    let namespace_id = crate::namespace::namespace_intern_or_get(wtxn, namespace, now_unix_nanos)
        .map_err(|e| SchemaApplyError::ExtractorEncode(format!("namespace resolve: {e}")))?
        .raw();
    // Entity types are keyed on the interned namespace id, so the scope is
    // built once here rather than reassembled at each declaration.
    let type_scope = TypeScope::space(namespace_id, space);

    for item in &schema.items {
        match item {
            SchemaItem::EntityType(e) => {
                // `schema_blob` left empty — typed accessors will own
                // the encoding.
                entity_type_intern(
                    wtxn,
                    TypeScope::space(namespace_id, space),
                    &e.name,
                    Vec::new(),
                    now_unix_nanos,
                )?;
            }
            SchemaItem::Predicate(p) => {
                let declaration = resolve_predicate_declaration(wtxn, type_scope, p)?;
                let pred_id = predicate_intern_with_subject(
                    wtxn,
                    DeclScope::space(namespace, space),
                    &declaration.name,
                    declaration.kind_constraint,
                    declaration.object_constraint,
                    declaration.subject_entity_type_id,
                    schema_version,
                    &declaration.description,
                    declaration.is_stateful,
                    now_unix_nanos,
                )?;
                // Stamp the declared retention TTL (or clear it, with 0, when the
                // re-declaration drops `retention:`) onto the interned row.
                predicate_set_retention(wtxn, pred_id, p.retention.map_or(0, |d| d.to_seconds()))?;
                // Stamp declared volatility (or clear it, when the
                // re-declaration drops `volatile:`). Read by the resolution
                // ladder's world-time rung; false means a disagreement on this
                // predicate is a conflict, not an update.
                predicate_set_volatile(wtxn, pred_id, p.volatile)?;
            }
            SchemaItem::RelationType(r) => {
                let declaration = resolve_relation_type_declaration(wtxn, type_scope, r)?;
                let rt_id = relation_type_intern(
                    wtxn,
                    DeclScope::space(namespace, space),
                    &declaration.name,
                    declaration.from_type,
                    declaration.to_type,
                    declaration.cardinality,
                    declaration.is_symmetric,
                    schema_version,
                    &declaration.description,
                    now_unix_nanos,
                )?;
                // Stamp (or clear) the hierarchy flag. This is the point §6a's
                // tier rule and acyclicity rule bind: flagging a type admits
                // every edge it already has into the hierarchy at once, so a
                // cycle built before the flag is refused here rather than
                // slipping past the per-edge check that never ran.
                relation_type_set_hierarchy(wtxn, rt_id, map_hierarchy_tier(r.hierarchy))?;
            }
            SchemaItem::Extractor(e) => {
                let kind = map_extractor_kind(e.kind);
                let blob = serde_json::to_vec(e)
                    .map_err(|err| SchemaApplyError::ExtractorEncode(err.to_string()))?;
                extractor_intern(
                    wtxn,
                    DeclScope::space(namespace, space),
                    &e.name,
                    kind,
                    schema_version,
                    blob,
                    now_unix_nanos,
                )?;
            }
            SchemaItem::Kind(k) => {
                kind_intern(
                    wtxn,
                    namespace,
                    &k.name,
                    map_kind_cardinality(k.cardinality),
                    map_temporal_model(k.temporal),
                    k.polarity,
                    k.hint.as_deref().unwrap_or(""),
                    schema_version,
                    now_unix_nanos,
                )?;
            }
        }
    }
    Ok(())
}

/// A declared hierarchy tier, mapped to the engine's `TrustTier`. `None` means
/// the type is not a hierarchy. The validator already refuses the tiers below
/// `Asserted`; the storage gate refuses them again, because
/// `relation_type_set_hierarchy` is reachable without a validated document.
fn map_hierarchy_tier(
    h: Option<brain_protocol::schema::HierarchyTierAst>,
) -> Option<brain_core::TrustTier> {
    use brain_core::TrustTier as T;
    use brain_protocol::schema::HierarchyTierAst as A;
    h.map(|t| match t {
        A::Reported => T::Reported,
        A::Observed => T::Observed,
        A::Asserted => T::Asserted,
        A::Curated => T::Curated,
    })
}

fn map_kind_cardinality(c: brain_protocol::schema::KindCardinalityAst) -> KindCardinality {
    use brain_protocol::schema::KindCardinalityAst as A;
    match c {
        A::Single => KindCardinality::Single,
        A::Set => KindCardinality::Set,
    }
}

fn map_temporal_model(t: brain_protocol::schema::TemporalModelAst) -> TemporalModel {
    use brain_protocol::schema::TemporalModelAst as A;
    match t {
        A::State => TemporalModel::State,
        A::Event => TemporalModel::Event,
        A::None => TemporalModel::Atemporal,
    }
}

/// Mark every statement in `namespace` whose predicate isn't in the
/// just-uploaded schema with [`statement_flags::OUTSIDE_ACTIVE_SCHEMA`]
/// (and clear the flag from statements that *are* now in-vocabulary).
///
/// Cost: O(N) over the predicates table (small) plus O(N) over the
/// statements table for the namespace's predicate ids.
///
/// Returns the count of rows whose flag bit changed.
///
/// No production call site: `schema_upload` does not run this sweep, so
/// `OUTSIDE_ACTIVE_SCHEMA` is never set on a live shard.
pub fn flag_statements_outside_schema(
    wtxn: &WriteTransaction,
    namespace: &str,
    active_predicate_ids: &HashSet<PredicateId>,
) -> Result<usize, SchemaApplyError> {
    // First pass: build the namespace ↔ predicate-id map so we don't
    // touch every row in every other namespace.
    let predicate_namespace_map: Vec<(PredicateId, String)> = {
        let t = wtxn.open_table(PREDICATES_TABLE)?;
        let mut out = Vec::new();
        for entry in t.iter()? {
            let (k, v) = entry?;
            let pid = PredicateId::from(k.value());
            let row: PredicateDefinition = v.value();
            out.push((pid, row.namespace));
        }
        out
    };
    let in_namespace: HashSet<PredicateId> = predicate_namespace_map
        .iter()
        .filter(|(_, ns)| ns == namespace)
        .map(|(p, _)| *p)
        .collect();

    let mut changed = 0usize;
    let updates: Vec<([u8; 16], StatementMetadata)> = {
        let t = wtxn.open_table(STATEMENTS_TABLE)?;
        let mut out = Vec::new();
        for entry in t.iter()? {
            let (k, v) = entry?;
            let row: StatementMetadata = v.value();
            let pid = PredicateId::from(row.predicate_id);
            // Only inspect rows whose predicate lives in this
            // namespace — cross-namespace rows are off-topic for
            // this upload.
            if !in_namespace.contains(&pid) {
                continue;
            }
            let should_flag = !active_predicate_ids.contains(&pid);
            let has_flag = row.has_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA);
            if should_flag != has_flag {
                let mut new_row = row;
                if should_flag {
                    new_row.set_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA);
                } else {
                    new_row.clear_flag(statement_flags::OUTSIDE_ACTIVE_SCHEMA);
                }
                out.push((k.value(), new_row));
            }
        }
        out
    };
    {
        let mut t = wtxn.open_table(STATEMENTS_TABLE)?;
        for (k, row) in updates {
            t.insert(&k, &row)?;
            changed += 1;
        }
    }
    Ok(changed)
}

fn map_statement_kind(k: StatementKindAst) -> Option<StatementKind> {
    match k {
        StatementKindAst::Fact => Some(StatementKind::Fact),
        StatementKindAst::Preference => Some(StatementKind::Preference),
        StatementKindAst::Event => Some(StatementKind::Event),
        StatementKindAst::Attribute => Some(StatementKind::Attribute),
        StatementKindAst::Relation => Some(StatementKind::Relation),
        StatementKindAst::Directive => Some(StatementKind::Directive),
        StatementKindAst::Any => None,
    }
}

/// Byte encoding for the object-type constraint: `0` any / `1` Entity
/// / `2` Value / `3` Memory / `4` Statement.
///
/// Shared with the `SCHEMA_UPLOAD` pre-flight in brain-ops so both
/// sides encode a declaration identically — a divergence here would
/// make an idempotent re-upload look like a conflict (or vice versa).
#[must_use]
pub fn object_type_constraint_byte(o: &ObjectTypeDecl) -> u8 {
    match o {
        ObjectTypeDecl::Any => 0,
        ObjectTypeDecl::Entity { .. } => 1,
        ObjectTypeDecl::Value { .. } => 2,
        ObjectTypeDecl::Memory => 3,
        ObjectTypeDecl::Statement => 4,
    }
}

/// The entity type name an `object: Entity<Name>` range declares.
/// `None` for every other object declaration (and for the `Any`
/// sentinel, which constrains nothing).
///
/// Companion to [`object_type_constraint_byte`] — the byte says *which
/// variant*, this says *which entity type* — kept next to it so the two
/// halves of one declaration can't drift apart.
#[must_use]
pub fn declared_object_entity_type(o: &ObjectTypeDecl) -> Option<&str> {
    match o {
        ObjectTypeDecl::Entity { entity_type } if entity_type != "Any" => Some(entity_type),
        _ => None,
    }
}

fn map_cardinality(c: CardinalityAst) -> Cardinality {
    match c {
        CardinalityAst::OneToOne => Cardinality::OneToOne,
        CardinalityAst::OneToMany => Cardinality::OneToMany,
        CardinalityAst::ManyToOne => Cardinality::ManyToOne,
        CardinalityAst::ManyToMany => Cardinality::ManyToMany,
    }
}

pub(crate) fn map_extractor_kind(k: ExtractorKindAst) -> ExtractorKind {
    match k {
        ExtractorKindAst::Pattern => ExtractorKind::Pattern,
        ExtractorKindAst::Classifier => ExtractorKind::Classifier,
        ExtractorKindAst::Llm => ExtractorKind::Llm,
    }
}

/// `"Any"` → `None`; otherwise looks up the entity type by name.
/// Missing lookups fall through as `None`, preserving the "no
/// constraint" semantics for unknown / Any targets.
/// Resolve a declared type NAME to an id, through the full overlay chain.
///
/// A document applied at a space may legitimately reference a type its
/// NAMESPACE declares — that is the point of a base schema — so this
/// resolves at `(namespace, space)` and lets the chain fall back. It is
/// not restricted to the scope being written.
fn resolve_entity_type(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
) -> Result<Option<EntityTypeId>, EntityTypeOpError> {
    if name == "Any" {
        return Ok(None);
    }
    Ok(entity_type_lookup(wtxn, scope, name)?.map(|d| d.id()))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::extractor::ops::extractor_lookup_by_qname;
    use brain_protocol::schema::{parse_schema, validate, ExtractorDef, ExtractorTarget};
    use redb::{Database, ReadableDatabase};

    fn open_db(dir: &tempfile::TempDir) -> Database {
        Database::create(dir.path().join("test.redb")).unwrap()
    }

    #[test]
    fn extractor_item_is_persisted_with_json_blob() {
        let src = r#"
            namespace acme
            define entity_type Person { attributes {} }
            define extractor person_mentions {
                kind: pattern
                target: entity Person
                patterns [ /\b([A-Z][a-z]+)\b/ ]
                confidence: 0.7
            }
        "#;
        let schema = parse_schema(src).expect("parse");
        let validated = validate(&schema).expect("validate");

        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            apply_schema_definitions(
                &wtxn,
                &validated,
                crate::tables::scope::SPACE_BASE,
                1,
                1_700_000_000_000_000_000,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        let row = extractor_lookup_by_qname(&rtxn, DeclScope::base("acme"), "person_mentions")
            .unwrap()
            .expect("row exists");
        assert_eq!(row.namespace, "acme");
        assert_eq!(row.name, "person_mentions");
        assert_eq!(row.kind, brain_core::ExtractorKind::Pattern.as_u8());

        // `definition_blob` decodes back to the same ExtractorDef AST.
        let decoded: ExtractorDef = serde_json::from_slice(&row.definition_blob).unwrap();
        assert_eq!(decoded.name, "person_mentions");
        assert!(matches!(
            decoded.target,
            ExtractorTarget::Entity { entity_type } if entity_type == "Person"
        ));
    }

    #[test]
    fn declared_entity_range_survives_apply() {
        let src = r#"
            namespace acme
            define entity_type Person { attributes {} }
            define entity_type Organization { attributes {} }
            define predicate works_at {
                kind: Fact
                object: Entity<Organization>
            }
            define predicate knows {
                kind: Fact
                object: Entity<Any>
            }
        "#;
        let schema = parse_schema(src).expect("parse");
        let validated = validate(&schema).expect("validate");

        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            apply_schema_definitions(
                &wtxn,
                &validated,
                crate::tables::scope::SPACE_BASE,
                1,
                1_700_000_000_000_000_000,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        // The schema declares `namespace acme`, so its entity types belong
        // to acme — not to the shared system namespace. Looking in SYSTEM
        // used to work only because the registry was one global space.
        let acme = crate::namespace::namespace_lookup_by_name(&rtxn, "acme")
            .unwrap()
            .expect("acme registered by apply")
            .raw();
        let org_id = crate::entity::types::entity_type_lookup_rtxn(
            &rtxn,
            TypeScope::base(acme),
            "Organization",
        )
        .unwrap()
        .expect("Organization interned")
        .id();
        let works_at = crate::schema::predicate::predicate_lookup_by_qname(
            &rtxn,
            DeclScope::base("acme"),
            "works_at",
        )
        .unwrap()
        .expect("works_at interned");
        assert_eq!(works_at.object_type_constraint_byte, 1, "Entity variant");
        assert_eq!(
            works_at.object_entity_type_id,
            org_id.raw(),
            "declared Entity<Organization> range must reach storage"
        );

        // `Entity<Any>` pins the variant but narrows no type.
        let knows = crate::schema::predicate::predicate_lookup_by_qname(
            &rtxn,
            DeclScope::base("acme"),
            "knows",
        )
        .unwrap()
        .expect("knows interned");
        assert_eq!(knows.object_type_constraint_byte, 1);
        assert_eq!(knows.object_entity_type_id, 0);
    }

    #[test]
    fn seeded_system_schema_declares_no_entity_ranges() {
        // Regression guard for a fresh boot: the seeded `brain:`
        // predicates are all `Value<text>` and its relation types are
        // `Any` except `family_of`. If that ever changes, the new
        // write-time enforcement starts biting normal writes.
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        let rtxn = db.read_txn().unwrap();

        for p in crate::schema::predicate::predicate_list(&rtxn, Some("brain")).unwrap() {
            assert_eq!(
                p.object_entity_type_id,
                0,
                "seeded predicate {} must not constrain an entity type",
                p.canonical()
            );
        }
        for rt in crate::relation::types::relation_type_list(&rtxn, Some("brain")).unwrap() {
            if rt.name == "family_of" {
                assert_eq!(rt.from_type, Some(brain_core::EntityType::PERSON_ID));
                assert_eq!(rt.to_type, Some(brain_core::EntityType::PERSON_ID));
            } else {
                assert_eq!(rt.from_type, None, "{} declares from: Any", rt.canonical());
                assert_eq!(rt.to_type, None, "{} declares to: Any", rt.canonical());
            }
        }
    }

    #[test]
    fn apply_is_idempotent_for_extractors() {
        let src = r#"
            namespace acme
            define entity_type Person { attributes {} }
            define extractor person_mentions {
                kind: pattern
                target: entity Person
                patterns [ /\b([A-Z][a-z]+)\b/ ]
                confidence: 0.7
            }
        "#;
        let schema = parse_schema(src).expect("parse");
        let validated = validate(&schema).expect("validate");

        let dir = tempfile::tempdir().unwrap();
        let db = open_db(&dir);

        let wtxn = db.begin_write().unwrap();
        apply_schema_definitions(&wtxn, &validated, crate::tables::scope::SPACE_BASE, 1, 0)
            .unwrap();
        // Second apply must succeed (idempotent).
        apply_schema_definitions(&wtxn, &validated, crate::tables::scope::SPACE_BASE, 1, 0)
            .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let row = extractor_lookup_by_qname(&rtxn, DeclScope::base("acme"), "person_mentions")
            .unwrap()
            .unwrap();
        assert_eq!(row.id().raw(), 1, "id stable across idempotent applies");
    }
}
