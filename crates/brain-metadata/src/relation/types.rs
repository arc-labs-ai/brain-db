//! Typed CRUD + interning over the relation-type registry.
//! Mirrors [`crate::schema::predicate`].

use std::collections::{HashMap, HashSet};

use brain_core::RelationType;
use brain_core::{Cardinality, EdgeKindRef, EntityTypeId, NodeRef, RelationTypeId};
use brain_protocol::schema::validator::validate_relation_type_name;
use redb::{ReadTransaction, ReadableTable, TableHandle, WriteTransaction};

use crate::tables::edge::EDGES_TABLE;
use crate::tables::relation::{RELATION_METADATA_TABLE, RELATION_TYPE_EMBEDDINGS_TABLE};
use crate::tables::relation_type::{
    encode_entity_type_id, RelationTypeDefinition, RelationTypeOrigin,
    RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE, RELATION_TYPE_ID_HIGH_WATER_TABLE,
};
use crate::tables::scope::{space_chain, DeclScope, SPACE_BASE};

/// One relation-type declaration an incoming schema document re-states,
/// resolved to the exact storage form an intern would write. A replace keeps
/// its id so typed edges and relation metadata continue naming the type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationTypeRedeclaration {
    pub name: String,
    pub from_type: Option<EntityTypeId>,
    pub to_type: Option<EntityTypeId>,
    pub cardinality: Cardinality,
    pub is_symmetric: bool,
    pub description: String,
}

impl RelationTypeRedeclaration {
    fn matches(&self, row: &RelationTypeDefinition) -> bool {
        row_matches_constraints(
            row,
            self.from_type,
            self.to_type,
            self.cardinality,
            self.is_symmetric,
        )
    }
}

fn row_matches_constraints(
    row: &RelationTypeDefinition,
    from_type: Option<EntityTypeId>,
    to_type: Option<EntityTypeId>,
    cardinality: Cardinality,
    is_symmetric: bool,
) -> bool {
    first_constraint_mismatch(
        row,
        from_type,
        to_type,
        cardinality,
        is_symmetric,
        |_, _, _| (),
    )
    .is_none()
}

/// Report the first semantic constraint that differs from the declaration.
pub fn first_constraint_mismatch<T>(
    row: &RelationTypeDefinition,
    from_type: Option<EntityTypeId>,
    to_type: Option<EntityTypeId>,
    cardinality: Cardinality,
    is_symmetric: bool,
    report: impl FnOnce(&'static str, &dyn std::fmt::Display, &dyn std::fmt::Display) -> T,
) -> Option<T> {
    let expected_cardinality = cardinality.as_u8();
    if row.cardinality != expected_cardinality {
        return Some(report(
            "cardinality",
            &row.cardinality,
            &expected_cardinality,
        ));
    }
    if (row.is_symmetric != 0) != is_symmetric {
        return Some(report("symmetric", &(row.is_symmetric != 0), &is_symmetric));
    }
    let expected_from = encode_entity_type_id(from_type);
    if row.from_entity_type_id != expected_from {
        return Some(report("from", &row.from_entity_type_id, &expected_from));
    }
    let expected_to = encode_entity_type_id(to_type);
    if row.to_entity_type_id != expected_to {
        return Some(report("to", &row.to_entity_type_id, &expected_to));
    }
    None
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum RelationTypeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("invalid relation-type identifier: {reason}")]
    InvalidIdentifier {
        reason: std::borrow::Cow<'static, str>,
    },

    #[error(
        "relation type {qname:?} already exists with id {existing_id:?} but constraints differ"
    )]
    AlreadyExists {
        qname: String,
        existing_id: RelationTypeId,
    },
}

// ---------------------------------------------------------------------------
// Identifier validation.
// ---------------------------------------------------------------------------

fn validate_namespace(s: &str) -> Result<(), RelationTypeOpError> {
    brain_core::validate_namespace_name(s).map_err(|err| RelationTypeOpError::InvalidIdentifier {
        reason: err.to_string().into(),
    })
}

fn validate_name(s: &str) -> Result<(), RelationTypeOpError> {
    validate_relation_type_name(s).map_err(|err| RelationTypeOpError::InvalidIdentifier {
        reason: format!("name {err}").into(),
    })
}

#[must_use]
fn qname(namespace: &str, name: &str) -> String {
    format!("{namespace}:{name}")
}

// ---------------------------------------------------------------------------
// Read paths.
// ---------------------------------------------------------------------------

/// Fetch a relation type by id. `None` if absent.
pub fn relation_type_get(
    rtxn: &ReadTransaction,
    id: RelationTypeId,
) -> Result<Option<RelationType>, RelationTypeOpError> {
    let t = rtxn.open_table(RELATION_TYPES_TABLE)?;
    let row: Option<RelationTypeDefinition> = t.get(&id.raw())?.map(|g| g.value());
    Ok(row.as_ref().map(RelationTypeDefinition::to_relation_type))
}

/// Resolve `qname` through the scope chain, read txn.
fn scope_get_rtxn(
    rtxn: &ReadTransaction,
    qname: &str,
    space: [u8; 16],
) -> Result<Option<u32>, RelationTypeOpError> {
    let idx = rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    for sp in space_chain(space) {
        if let Some(id) = idx.get(&(sp, qname))?.map(|g| g.value()) {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

/// Resolve `qname` through the scope chain, write txn.
fn scope_get_wtxn(
    wtxn: &WriteTransaction,
    qname: &str,
    space: [u8; 16],
) -> Result<Option<u32>, RelationTypeOpError> {
    let idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    for sp in space_chain(space) {
        if let Some(id) = idx.get(&(sp, qname))?.map(|g| g.value()) {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

/// Resolve `qname` in exactly one scope, write txn.
///
/// Writes probe exactly; only reads chain. A write that chained would find
/// the namespace base and hand it back, so declaring an overlay would
/// silently return the base row and no space could ever have its own.
fn scope_get_exact_wtxn(
    wtxn: &WriteTransaction,
    qname: &str,
    space: [u8; 16],
) -> Result<Option<u32>, RelationTypeOpError> {
    let idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    let got = idx.get(&(space, qname))?.map(|g| g.value());
    Ok(got)
}

/// Remove one scope's entry for `qname` — a targeted drop takes away
/// exactly the declaration it names.
fn scope_remove(
    wtxn: &WriteTransaction,
    qname: &str,
    space: [u8; 16],
) -> Result<(), RelationTypeOpError> {
    let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    idx.remove(&(space, qname))?;
    Ok(())
}

/// Remove every scope's entry for `qname` — the row itself is gone, so an
/// Remove the index entry that points at `id`.
///
/// The row is gone, so the entry naming it must go — and ONLY that entry.
/// One qname can have SEVERAL rows, one per scope that declared it, so
/// clearing every entry for the qname would orphan a sibling scope's row: the
/// row would survive with nothing resolving to it, and that scope's
/// declaration would silently disappear.
fn scope_remove_entry(
    wtxn: &WriteTransaction,
    qname: &str,
    id: u32,
) -> Result<(), RelationTypeOpError> {
    let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    for entry in idx.extract_if(.., |key, value| key.1 == qname && value == id)? {
        entry?;
    }
    Ok(())
}

/// Resolve a relation type as `space` sees it: the space's own declaration
/// when it has one, otherwise the namespace-wide one.
///
/// # Errors
/// `InvalidIdentifier` for a malformed namespace/name, and redb storage
/// failures.
pub fn relation_type_lookup_by_qname(
    rtxn: &ReadTransaction,
    scope: DeclScope<'_>,
    name: &str,
) -> Result<Option<RelationType>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;

    let q = qname(namespace, name);
    let Some(id_raw) = scope_get_rtxn(rtxn, q.as_str(), space)? else {
        return Ok(None);
    };

    let t = rtxn.open_table(RELATION_TYPES_TABLE)?;
    let row: Option<RelationTypeDefinition> = t.get(&id_raw)?.map(|g| g.value());
    Ok(row.as_ref().map(RelationTypeDefinition::to_relation_type))
}

/// The relation type `predicate`'s relationships are filed under as `space`
/// sees it: the type declared under the predicate's own qualified name.
/// A predicate whose name is no relation-type name declares none — an open
/// predicate a write coins (`brain:live--<digest>`) files its relationships
/// as labelled `related_to` edges — so it answers `None`, never an identifier
/// error.
///
/// # Errors
/// redb storage failures.
pub fn relation_type_of_predicate(
    rtxn: &ReadTransaction,
    predicate: &brain_core::Predicate,
    space: [u8; 16],
) -> Result<Option<RelationType>, RelationTypeOpError> {
    if validate_namespace(&predicate.namespace).is_err() || validate_name(&predicate.name).is_err()
    {
        return Ok(None);
    }
    relation_type_lookup_by_qname(
        rtxn,
        DeclScope::space(&predicate.namespace, space),
        &predicate.name,
    )
}

/// Write-transaction counterpart to [`relation_type_lookup_by_qname`].
///
/// A write path resolves vocabulary inside its own txn so the resolution
/// and the row it gates cannot straddle two snapshots.
///
/// # Errors
/// `InvalidIdentifier` for a malformed namespace/name, and redb storage
/// failures.
pub fn relation_type_lookup_by_qname_wtxn(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
) -> Result<Option<RelationType>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;

    let q = qname(namespace, name);
    let Some(id_raw) = scope_get_wtxn(wtxn, q.as_str(), space)? else {
        return Ok(None);
    };

    let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
    let row: Option<RelationTypeDefinition> = t.get(&id_raw)?.map(|g| g.value());
    Ok(row.as_ref().map(RelationTypeDefinition::to_relation_type))
}

/// Write-transaction counterpart to
/// [`relation_types_active_for_schema`].
///
/// # Errors
/// `InvalidIdentifier` for a malformed namespace, and redb storage failures.
pub fn relation_types_active_for_schema_wtxn(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    version: u32,
) -> Result<HashSet<RelationTypeId>, RelationTypeOpError> {
    validate_namespace(scope.namespace())?;
    active_relation_type_ids(
        &wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?,
        &wtxn.open_table(RELATION_TYPES_TABLE)?,
        scope,
        version,
    )
}

/// The schema-declared relation types resolved by the scope.
/// Local declarations are active through the requested version. A space
/// inherits its base declarations independently of the space's version.
///
/// # Errors
/// `InvalidIdentifier` for a malformed namespace, and redb storage failures.
pub fn relation_types_active_for_schema(
    rtxn: &ReadTransaction,
    scope: DeclScope<'_>,
    version: u32,
) -> Result<HashSet<RelationTypeId>, RelationTypeOpError> {
    validate_namespace(scope.namespace())?;
    active_relation_type_ids(
        &rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?,
        &rtxn.open_table(RELATION_TYPES_TABLE)?,
        scope,
        version,
    )
}

fn active_relation_type_ids(
    index: &impl ReadableTable<([u8; 16], &'static str), u32>,
    rows: &impl ReadableTable<u32, RelationTypeDefinition>,
    scope: DeclScope<'_>,
    version: u32,
) -> Result<HashSet<RelationTypeId>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    let mut resolved = HashMap::new();
    for sp in [SPACE_BASE, space] {
        for entry in index.range((sp, "")..)? {
            let (k, v) = entry?;
            let (ksp, qname) = k.value();
            if ksp != sp {
                break;
            }
            resolved.insert(qname.to_string(), (v.value(), sp));
        }
    }

    let mut active = HashSet::new();
    for (id, declaring_space) in resolved.into_values() {
        let Some(row) = rows.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        if row.namespace != namespace {
            continue;
        }
        if let RelationTypeOrigin::SchemaDeclared { version: v_decl } = row.origin() {
            if declaring_space != space || v_decl <= version {
                active.insert(RelationTypeId::from(row.relation_type_id));
            }
        }
    }
    Ok(active)
}

/// List relation types. `None` → all; `Some(ns)` → filtered.
pub fn relation_type_list(
    rtxn: &ReadTransaction,
    namespace_filter: Option<&str>,
) -> Result<Vec<RelationType>, RelationTypeOpError> {
    if let Some(ns) = namespace_filter {
        validate_namespace(ns)?;
    }
    let t = rtxn.open_table(RELATION_TYPES_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (_, v) = entry?;
        let row = v.value();
        if let Some(ns) = namespace_filter {
            if row.namespace != ns {
                continue;
            }
        }
        out.push(row.to_relation_type());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Write path.
// ---------------------------------------------------------------------------

/// Intern (or look up) a relation type by its qname, in `scope`.
///
/// [`DeclScope::base`] is the namespace-wide declaration; any other space is
/// an overlay a lookup from that space prefers over the base.
///
/// Semantics mirror `predicate_intern`:
///
/// - No prior row: allocate fresh id, write row + scope index entry.
/// - Prior row with identical constraints: return existing id.
/// - Prior row with diverging constraints: error.
///
/// # Errors
/// Propagates validation and storage failures, and `AlreadyExists` when the
/// scope holds a diverging definition of the same name.
#[allow(clippy::too_many_arguments)]
pub fn relation_type_intern(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
    from_type: Option<EntityTypeId>,
    to_type: Option<EntityTypeId>,
    cardinality: Cardinality,
    is_symmetric: bool,
    schema_version: u32,
    description: &str,
    now_unix_nanos: u64,
) -> Result<RelationTypeId, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;

    let q = qname(namespace, name);

    // Idempotency / adoption probe — same three-case dispatch as
    // `crate::schema::predicate::predicate_intern`: exact match returns
    // existing id, implicit-from-write row gets adopted at the new
    // schema_version, schema-declared row with diverging constraints
    // errors.
    let probed: Option<(u32, RelationTypeDefinition)> = {
        let id_raw: Option<u32> = scope_get_exact_wtxn(wtxn, q.as_str(), space)?;
        match id_raw {
            None => None,
            Some(id_raw) => {
                let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
                let row = t
                    .get(&id_raw)?
                    .ok_or_else(|| {
                        redb::StorageError::Corrupted(format!(
                            "{} key ({space:?}, {q:?}) points to missing {} key {id_raw}",
                            RELATION_TYPES_BY_SCOPE_TABLE.name(),
                            RELATION_TYPES_TABLE.name(),
                        ))
                    })?
                    .value();
                Some((id_raw, row))
            }
        }
    };
    if let Some((id_raw, row)) = probed {
        // Semantic constraint equality (excluding schema_version and
        // documentation) lets an unchanged relation type carried forward
        // into a new schema version be a no-op rather than a conflict.
        let constraints_match =
            row_matches_constraints(&row, from_type, to_type, cardinality, is_symmetric);

        if constraints_match
            && row.schema_version == schema_version
            && row.description == description
        {
            return Ok(RelationTypeId::from(id_raw));
        }

        // When constraints match but the schema version advances or the
        // documentation is corrected, re-stamp the row in place. Reusing
        // the existing id keeps relations already pointing at it valid.
        if constraints_match && row.origin().is_schema_declared() {
            let rt = RelationType {
                id: RelationTypeId::from(id_raw),
                namespace: namespace.to_string(),
                name: name.to_string(),
                from_type,
                to_type,
                cardinality,
                is_symmetric,
                schema_version,
                description: description.to_string(),
                hierarchy_tier: row.hierarchy_tier(),
            };
            let new_row = RelationTypeDefinition::from_relation_type_with_origin(
                &rt,
                now_unix_nanos,
                RelationTypeOrigin::SchemaDeclared {
                    version: schema_version,
                },
            );
            let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
            t.insert(&id_raw, &new_row)?;
            return Ok(RelationTypeId::from(id_raw));
        }

        if !row.origin().is_schema_declared() {
            let rt = RelationType {
                id: RelationTypeId::from(id_raw),
                namespace: namespace.to_string(),
                name: name.to_string(),
                from_type,
                to_type,
                cardinality,
                is_symmetric,
                schema_version,
                description: description.to_string(),
                hierarchy_tier: row.hierarchy_tier(),
            };
            let new_row = RelationTypeDefinition::from_relation_type_with_origin(
                &rt,
                now_unix_nanos,
                RelationTypeOrigin::SchemaDeclared {
                    version: schema_version,
                },
            );
            let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
            t.insert(&id_raw, &new_row)?;
            return Ok(RelationTypeId::from(id_raw));
        }
        return Err(RelationTypeOpError::AlreadyExists {
            qname: q,
            existing_id: RelationTypeId::from(id_raw),
        });
    }

    // Fresh registration.
    let next_id_raw: u32 = relation_type_next_id(wtxn)?;

    let rt = RelationType {
        id: RelationTypeId::from(next_id_raw),
        namespace: namespace.to_string(),
        name: name.to_string(),
        from_type,
        to_type,
        cardinality,
        is_symmetric,
        schema_version,
        description: description.to_string(),
        hierarchy_tier: None,
    };
    let row = RelationTypeDefinition::from_relation_type(&rt, now_unix_nanos);

    {
        let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
        t.insert(&row.relation_type_id, &row)?;
    }
    {
        let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
        idx.insert(&(space, q.as_str()), &row.relation_type_id)?;
    }

    Ok(RelationTypeId::from(next_id_raw))
}

/// Allocate the next `RelationTypeId`, advancing the persisted high-water
/// mark.
///
/// An id is never reused. Dropping a relation type removes its row but not
/// the edges written against it: those still carry the number, so handing
/// the same number to the next name interned would silently change what
/// every one of them means. The mark only rises, so a dropped id is retired
/// for the life of the store. Mirrors
/// [`crate::schema::predicate`]'s allocator.
///
/// The mark is a single row because `RELATION_TYPES_TABLE` is keyed on the
/// bare id — one id space serves every namespace and space in the store,
/// which is the same space the superseded `max(existing) + 1` scan covered.
///
/// With no mark stored the store predates the table, so the mark is seeded
/// from the highest id anything in the store still witnesses, not merely the
/// highest live registry key. A store may already have dropped its
/// highest-numbered relation type while edges or relation metadata still
/// carry that number.
fn relation_type_next_id(wtxn: &WriteTransaction) -> Result<u32, RelationTypeOpError> {
    let stored: Option<u32> = wtxn
        .open_table(RELATION_TYPE_ID_HIGH_WATER_TABLE)?
        .get(&())?
        .map(|v| v.value());
    let high_water: u32 = match stored {
        Some(mark) => mark,
        None => relation_type_id_seed(wtxn)?,
    };
    let next = high_water
        .checked_add(1)
        .expect("RelationTypeId space exhausted");
    {
        let mut t = wtxn.open_table(RELATION_TYPE_ID_HIGH_WATER_TABLE)?;
        t.insert(&(), &next)?;
    }
    Ok(next)
}

/// Find the highest relation-type id that any durable table still witnesses.
/// Stores without a high-water mark may have retired ids whose registry rows
/// are gone, so the registry alone cannot identify the next safe number.
/// The registry and embeddings count when they still have the highest
/// witness, while typed edges and relation sidecars pin ids that may outlive
/// the registry row.
fn relation_type_id_seed(wtxn: &WriteTransaction) -> Result<u32, RelationTypeOpError> {
    let mut seed: u32 = 0;
    let highest_registry: Option<u32> = wtxn
        .open_table(RELATION_TYPES_TABLE)?
        .last()?
        .map(|(k, _)| k.value());
    if let Some(v) = highest_registry {
        seed = seed.max(v);
    }
    let highest_embedding: Option<u32> = wtxn
        .open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?
        .last()?
        .map(|(k, _)| k.value());
    if let Some(v) = highest_embedding {
        seed = seed.max(v);
    }
    {
        let t = wtxn.open_table(EDGES_TABLE)?;
        for entry in t.iter()? {
            let (k, _) = entry?;
            let bytes = k.value();
            if bytes.len() > NodeRef::BYTES {
                if let Ok((EdgeKindRef::Typed(id), _)) =
                    EdgeKindRef::decode_from(&bytes[NodeRef::BYTES..])
                {
                    seed = seed.max(id.raw());
                }
            }
        }
    }
    {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        for entry in t.iter()? {
            let (_, value) = entry?;
            seed = seed.max(value.value().relation_type_id);
        }
    }
    Ok(seed)
}

/// Resolve a relation type in `scope`, coining it if nothing resolves.
///
/// The open-vocabulary path. COINING ADOPTS, IT DOES NOT OVERRIDE — the
/// chain is walked for the reason given on
/// [`crate::schema::predicate::predicate_intern_or_get`].
///
/// # Errors
/// Propagates validation and storage failures.
pub fn relation_type_intern_or_get(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
    first_seen_lsn: u64,
    now_unix_nanos: u64,
) -> Result<RelationTypeId, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;
    let q = qname(namespace, name);

    let existing_id: Option<u32> = scope_get_wtxn(wtxn, q.as_str(), space)?;
    if let Some(id_raw) = existing_id {
        return Ok(RelationTypeId::from(id_raw));
    }

    // Shares the high-water mark with `relation_type_intern` so id ordering
    // stays globally monotone across both write paths.
    let next_id_raw: u32 = relation_type_next_id(wtxn)?;

    let rt = RelationType {
        id: RelationTypeId::from(next_id_raw),
        namespace: namespace.to_string(),
        name: name.to_string(),
        from_type: None,
        to_type: None,
        // Schemaless writers don't pick a cardinality. ManyToMany is
        // the only choice that doesn't risk an automatic supersession
        // on a future create — the writer must call
        // RELATION_SUPERSEDE explicitly to retire old edges.
        cardinality: Cardinality::ManyToMany,
        is_symmetric: false,
        schema_version: 0,
        description: String::new(),
        // A schemaless writer declares no hierarchy. Undeclared means
        // contradiction, never refinement (§6a).
        hierarchy_tier: None,
    };
    let row = RelationTypeDefinition::from_relation_type_with_origin(
        &rt,
        now_unix_nanos,
        RelationTypeOrigin::ImplicitFromWrite { first_seen_lsn },
    );

    {
        let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
        t.insert(&row.relation_type_id, &row)?;
    }
    {
        let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
        idx.insert(&(space, q.as_str()), &row.relation_type_id)?;
    }
    Ok(RelationTypeId::from(next_id_raw))
}

/// One schema-declared relation type a replace would remove.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DroppedRelationType {
    /// Identifier of the registry row that would be removed.
    pub id: RelationTypeId,
    /// Declaration name used in the schema document.
    pub name: String,
    /// Qualified name used by the scope index.
    pub qname: String,
}

/// Select schema-declared relation types a replace would remove from `scope`.
pub fn relation_type_schema_declared_victims(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    redeclared: &[RelationTypeRedeclaration],
) -> Result<Vec<DroppedRelationType>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    let idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
    let mut out = Vec::new();
    for entry in idx.range((space, "")..)? {
        let (k, v) = entry?;
        let (ksp, q) = k.value();
        if ksp != space {
            break;
        }
        let id = v.value();
        let Some(row) = t.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        if row.namespace == namespace
            && row.origin().is_schema_declared()
            && !redeclared
                .iter()
                .any(|entry| entry.name == row.name && entry.matches(&row))
        {
            out.push(DroppedRelationType {
                id: RelationTypeId::from(id),
                name: row.name,
                qname: q.to_string(),
            });
        }
    }
    Ok(out)
}

/// Drop the scope's schema-declared relation types except declarations the
/// incoming document re-states unchanged. Preserving those rows keeps typed
/// edges and relation metadata naming the type after the replace.
pub fn relation_type_drop_schema_declared(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    redeclared: &[RelationTypeRedeclaration],
) -> Result<usize, RelationTypeOpError> {
    let victims = relation_type_schema_declared_victims(wtxn, scope, redeclared)?;
    let count = victims.len();
    {
        let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
        for victim in &victims {
            t.remove(&victim.id.raw())?;
        }
    }
    {
        for victim in &victims {
            scope_remove_entry(wtxn, victim.qname.as_str(), victim.id.raw())?;
        }
    }
    Ok(count)
}

/// Resolve a relation_type id by `(namespace, name)` inside a write
/// txn. The write-txn counterpart to [`relation_type_lookup_by_qname`],
/// mirroring [`crate::schema::predicate::predicate_id_by_qname`]; lets a
/// composing handler resolve the id and mutate in one transaction.
pub fn relation_type_id_by_qname(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
) -> Result<Option<RelationTypeId>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;
    let q = qname(namespace, name);
    let found = scope_get_wtxn(wtxn, q.as_str(), space)?.map(RelationTypeId::from);
    Ok(found)
}

/// Resolves a declared relation type in the exact user scope.
pub fn relation_type_space_declared(
    txn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
) -> Result<Option<RelationTypeId>, RelationTypeOpError> {
    let qname = qname(scope.namespace(), name);
    let Some(id) = scope_get_exact_wtxn(txn, &qname, scope.space_id())? else {
        return Ok(None);
    };
    let table = txn.open_table(RELATION_TYPES_TABLE)?;
    let declared = table
        .get(id)?
        .is_some_and(|row| row.value().origin().is_schema_declared());
    Ok(declared.then(|| RelationTypeId::from(id)))
}

/// The reserved relation type `brain:name` when the system schema declares
/// it. A reserved name the system schema does not declare is `None`, even
/// when an open-vocabulary write coined a row under it.
///
/// # Errors
/// `InvalidIdentifier` for an invalid name, and storage failures.
pub fn relation_type_system_declared(
    wtxn: &WriteTransaction,
    name: &str,
) -> Result<Option<RelationTypeId>, RelationTypeOpError> {
    let scope = DeclScope::base(crate::system_schema::SYSTEM_SCHEMA_NAMESPACE);
    let Some(id) = relation_type_id_by_qname(wtxn, scope, name)? else {
        return Ok(None);
    };
    let row = wtxn
        .open_table(RELATION_TYPES_TABLE)?
        .get(&id.raw())?
        .map(|g| g.value());
    Ok(row.filter(|r| r.origin().is_schema_declared()).map(|_| id))
}

/// Drop a single schema-declared relation_type row identified by
/// `(namespace, name)`. The scoped counterpart to
/// [`relation_type_drop_schema_declared`], used by `SCHEMA_DROP` to
/// narrow one declaration instead of wiping the namespace.
///
/// Returns `Some(id)` when a schema-declared relation_type with that
/// qname existed and was removed, `None` otherwise. An
/// implicit-from-write row sharing the qname is left untouched.
pub fn relation_type_drop_one(
    wtxn: &WriteTransaction,
    scope: DeclScope<'_>,
    name: &str,
) -> Result<Option<RelationTypeId>, RelationTypeOpError> {
    let (namespace, space) = (scope.namespace(), scope.space_id());
    validate_namespace(namespace)?;
    validate_name(name)?;

    let q = qname(namespace, name);
    let victim: Option<u32> = {
        // Exact, for the reason given on
        // [`crate::schema::predicate::predicate_drop_one`].
        let id = scope_get_exact_wtxn(wtxn, q.as_str(), space)?;
        match id {
            Some(id) => {
                let t = wtxn.open_table(RELATION_TYPES_TABLE)?;
                let row: Option<RelationTypeDefinition> = t.get(&id)?.map(|g| g.value());
                match row {
                    Some(r) if r.origin().is_schema_declared() => Some(id),
                    _ => None,
                }
            }
            None => None,
        }
    };
    if let Some(id) = victim {
        {
            let mut t = wtxn.open_table(RELATION_TYPES_TABLE)?;
            t.remove(&id)?;
        }
        scope_remove(wtxn, q.as_str(), space)?;
    }
    Ok(victim.map(RelationTypeId::from))
}

// ---------------------------------------------------------------------------
// Embeddings.
// ---------------------------------------------------------------------------

/// Store the semantic embedding for a relation type. Called when a
/// relation type is first interned at extraction time. `vec` is the
/// Engine-stored output (`VECTOR_DIM` lanes); stored as little-endian `f32` bytes.
/// Idempotent overwrite. Mirrors
/// [`crate::schema::predicate::predicate_embedding_put`].
pub fn relation_type_embedding_put(
    wtxn: &WriteTransaction,
    id: RelationTypeId,
    vec: &[f32],
) -> Result<(), RelationTypeOpError> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for f in vec {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    let mut t = wtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?;
    t.insert(id.raw(), bytes.as_slice())?;
    Ok(())
}

/// Load a relation type's embedding, decoding the little-endian `f32`
/// bytes. Returns `None` when no vector was stored (e.g. relation types
/// interned before the embedding pass, or user-authored relations with no
/// extractor embedding). Mirrors
/// [`crate::schema::predicate::predicate_embedding_get`].
pub fn relation_type_embedding_get(
    rtxn: &ReadTransaction,
    id: RelationTypeId,
) -> Result<Option<Vec<f32>>, RelationTypeOpError> {
    let t = rtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?;
    let Some(g) = t.get(id.raw())? else {
        return Ok(None);
    };
    let bytes = g.value();
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0.iter() {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;

    fn open_db() -> (tempfile::TempDir, redb::Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        (dir, db)
    }

    // ── The space overlay ─────────────────────────────────────────────────
    //
    // Same shape as predicates: the qname carries the namespace, so `space`
    // is the one dimension the index lacked. Two applications inside a
    // tenant can mean different things by the same relation.

    const RT_NOW: u64 = 1_700_000_000_000_000_000;
    const SP_A: [u8; 16] = [0xA1; 16];
    const SP_B: [u8; 16] = [0xB2; 16];

    fn rt_at(db: &redb::Database, space: [u8; 16], ns: &str, name: &str) -> RelationTypeId {
        let wtxn = db.begin_write().unwrap();
        let id = relation_type_intern(
            &wtxn,
            DeclScope::space(ns, space),
            name,
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            RT_NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn rt_resolve(db: &redb::Database, space: [u8; 16], ns: &str, name: &str) -> Option<u32> {
        let wtxn = db.begin_write().unwrap();
        let got = scope_get_wtxn(&wtxn, qname(ns, name).as_str(), space).unwrap();
        wtxn.commit().unwrap();
        got
    }

    /// Resolution CHAINS, so `rt_resolve` cannot prove a row is gone — it
    /// would report the declaration the scope inherits. This asks the exact
    /// question: does THIS scope declare the name itself?
    fn rt_declares_exactly(
        db: &redb::Database,
        space: [u8; 16],
        ns: &str,
        name: &str,
    ) -> Option<u32> {
        let wtxn = db.begin_write().unwrap();
        let got = scope_get_exact_wtxn(&wtxn, qname(ns, name).as_str(), space).unwrap();
        wtxn.commit().unwrap();
        got
    }

    #[test]
    fn intern_obeys_namespace_name_rule() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let err = relation_type_intern(
            &wtxn,
            DeclScope::base("Acme"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap_err();
        assert!(matches!(err, RelationTypeOpError::InvalidIdentifier { .. }));
        let id = relation_type_intern(
            &wtxn,
            DeclScope::base("acme-co"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id.raw(), 1);

        let rtxn = db.begin_read().unwrap();
        let invalid_scope = DeclScope::base("Acme");
        assert!(scope_get_rtxn(
            &rtxn,
            &qname("Acme", "related_to"),
            invalid_scope.space_id()
        )
        .unwrap()
        .is_none());
        assert!(
            relation_type_lookup_by_qname(&rtxn, DeclScope::base("acme-co"), "related_to")
                .unwrap()
                .is_some()
        );
    }

    /// Without this preservation probe, replacing an unchanged relation type
    /// would orphan typed edges and relation metadata carrying its id.
    #[test]
    fn a_replace_that_restates_a_relation_type_keeps_its_identifier() {
        let (_dir, db) = open_db();
        let id = rt_at(&db, SPACE_BASE, "acme", "owns");
        let wtxn = db.begin_write().unwrap();
        let dropped = relation_type_drop_schema_declared(
            &wtxn,
            DeclScope::base("acme"),
            &[RelationTypeRedeclaration {
                name: "owns".into(),
                from_type: None,
                to_type: None,
                cardinality: Cardinality::ManyToMany,
                is_symmetric: false,
                description: String::new(),
            }],
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(dropped, 0);
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"),
            Some(id.raw())
        );
    }

    /// A description is documentation, so correcting it preserves the relation type's row and id.
    #[test]
    fn a_description_only_relation_type_replace_preserves_row_and_updates_prose() {
        let (_dir, db) = open_db();
        let id = rt_at(&db, SPACE_BASE, "acme", "owns");
        let wtxn = db.begin_write().unwrap();
        let dropped = relation_type_drop_schema_declared(
            &wtxn,
            DeclScope::base("acme"),
            &[RelationTypeRedeclaration {
                name: "owns".into(),
                from_type: None,
                to_type: None,
                cardinality: Cardinality::ManyToMany,
                is_symmetric: false,
                description: "corrected documentation".into(),
            }],
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(dropped, 0);
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"),
            Some(id.raw())
        );

        let wtxn = db.begin_write().unwrap();
        let restamped = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "owns",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "corrected documentation",
            RT_NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(restamped, id);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        assert_eq!(
            t.get(&id.raw()).unwrap().unwrap().value().description,
            "corrected documentation"
        );
    }

    /// A same-version re-intern must write corrected documentation instead of
    /// retaining stale prose.
    #[test]
    fn a_same_version_relation_type_reintern_restamps_description() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let first = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "owns",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "original documentation",
            RT_NOW,
        )
        .unwrap();
        let second = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "owns",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "new documentation",
            RT_NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(second, first);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        assert_eq!(
            t.get(&first.raw()).unwrap().unwrap().value().description,
            "new documentation"
        );
    }

    /// A replace narrows to the scope it names. Dropping one space's declared
    /// relation types leaves the namespace base's and every sibling space's
    /// standing, whichever side of the named space their ids fall on.
    #[test]
    fn dropping_one_spaces_relation_types_leaves_every_other_scope_standing() {
        let (_dir, db) = open_db();
        let base = rt_at(&db, SPACE_BASE, "acme", "owns");
        let below = rt_at(&db, [1u8; 16], "acme", "owns");
        let named = rt_at(&db, SP_A, "acme", "owns");
        let above = rt_at(&db, SP_B, "acme", "owns");

        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_type_drop_schema_declared(&wtxn, DeclScope::space("acme", SP_A), &[]).unwrap(),
            1,
            "a space replace removed more than the space's own declaration"
        );
        wtxn.commit().unwrap();

        assert_eq!(
            rt_declares_exactly(&db, SP_A, "acme", "owns"),
            None,
            "the named space's relation type survived its replace"
        );
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"),
            Some(base.raw()),
            "the namespace base's relation type was removed by a space's replace"
        );
        assert_eq!(
            rt_declares_exactly(&db, [1u8; 16], "acme", "owns"),
            Some(below.raw()),
            "a space below the named one lost its relation type"
        );
        assert_eq!(
            rt_declares_exactly(&db, SP_B, "acme", "owns"),
            Some(above.raw()),
            "a space above the named one lost its relation type"
        );
        assert_ne!(named.raw(), base.raw(), "the overlay reused the base row");
    }

    /// Without selective preservation, an omitted relation type would be
    /// removed while the re-stated type remained available.
    #[test]
    fn a_replace_that_omits_a_relation_type_retires_its_identifier() {
        let (_dir, db) = open_db();
        let owns = rt_at(&db, SPACE_BASE, "acme", "owns");
        let reports = rt_at(&db, SPACE_BASE, "acme", "managed_by");
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_type_drop_schema_declared(
                &wtxn,
                DeclScope::base("acme"),
                &[RelationTypeRedeclaration {
                    name: "owns".into(),
                    from_type: None,
                    to_type: None,
                    cardinality: Cardinality::ManyToMany,
                    is_symmetric: false,
                    description: String::new(),
                }]
            )
            .unwrap(),
            1
        );
        wtxn.commit().unwrap();
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"),
            Some(owns.raw())
        );
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "managed_by"),
            None
        );
        let next = rt_at(&db, SPACE_BASE, "acme", "escalates_to");
        assert!(next.raw() > reports.raw());
    }

    /// Without constraint matching, a changed relation type would preserve
    /// an id whose endpoint or cardinality semantics no longer agree.
    #[test]
    fn a_replace_that_changes_a_relation_type_does_not_reuse_the_identifier() {
        let (_dir, db) = open_db();
        let old = rt_at(&db, SPACE_BASE, "acme", "owns");
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_type_drop_schema_declared(
                &wtxn,
                DeclScope::base("acme"),
                &[RelationTypeRedeclaration {
                    name: "owns".into(),
                    from_type: None,
                    to_type: None,
                    cardinality: Cardinality::OneToMany,
                    is_symmetric: false,
                    description: String::new(),
                }]
            )
            .unwrap(),
            1
        );
        wtxn.commit().unwrap();
        assert_eq!(rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"), None);
        let new_id = {
            let wtxn = db.begin_write().unwrap();
            let id = relation_type_intern(
                &wtxn,
                DeclScope::base("acme"),
                "owns",
                None,
                None,
                Cardinality::OneToMany,
                false,
                1,
                "",
                RT_NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };
        assert_ne!(new_id, old);
        assert!(new_id.raw() > old.raw());
    }

    #[test]
    fn a_spaces_relation_type_wins_over_the_namespace_base() {
        let (_dir, db) = open_db();
        let base = rt_at(&db, SPACE_BASE, "acme", "owns");
        let overlay = rt_at(&db, SP_A, "acme", "owns");

        assert_ne!(base, overlay, "an overlay is its own row");
        assert_eq!(rt_resolve(&db, SP_A, "acme", "owns"), Some(overlay.raw()));
        assert_eq!(
            rt_resolve(&db, SPACE_BASE, "acme", "owns"),
            Some(base.raw())
        );
    }

    #[test]
    fn a_space_without_its_own_relation_type_falls_back_to_the_base() {
        let (_dir, db) = open_db();
        let base = rt_at(&db, SPACE_BASE, "acme", "owns");
        assert_eq!(rt_resolve(&db, SP_B, "acme", "owns"), Some(base.raw()));
    }

    /// Sibling spaces stay isolated — the reason the dimension exists.
    #[test]
    fn one_space_cannot_see_anothers_relation_type() {
        let (_dir, db) = open_db();
        let only_a = rt_at(&db, SP_A, "acme", "escalates_to");
        assert_eq!(
            rt_resolve(&db, SP_A, "acme", "escalates_to"),
            Some(only_a.raw())
        );
        assert_eq!(rt_resolve(&db, SP_B, "acme", "escalates_to"), None);
        assert_eq!(rt_resolve(&db, SPACE_BASE, "acme", "escalates_to"), None);
    }

    /// A targeted drop takes away the declaration it names and no other.
    #[test]
    fn dropping_the_base_leaves_a_spaces_relation_type_standing() {
        let (_dir, db) = open_db();
        rt_at(&db, SPACE_BASE, "acme", "owns");
        let overlay = rt_at(&db, SP_A, "acme", "owns");

        let wtxn = db.begin_write().unwrap();
        scope_remove(&wtxn, qname("acme", "owns").as_str(), SPACE_BASE).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(rt_resolve(&db, SPACE_BASE, "acme", "owns"), None);
        assert_eq!(rt_resolve(&db, SP_A, "acme", "owns"), Some(overlay.raw()));
    }

    /// When a ROW goes, the entry naming it goes — and no other.
    ///
    /// This replaced an assertion that every space's entry went with it.
    /// That premise held only while a qname meant one row; a relation type now has
    /// one row PER SCOPE that declared it, so clearing them all orphaned the
    /// sibling scopes' rows — each survived with nothing resolving to it, and
    /// the declaration silently vanished.
    #[test]
    fn removing_a_row_clears_only_its_own_entry() {
        let (_dir, db) = open_db();
        let base = rt_at(&db, SPACE_BASE, "acme", "owns");
        let in_a = rt_at(&db, SP_A, "acme", "owns");
        let in_b = rt_at(&db, SP_B, "acme", "owns");
        assert_ne!(base, in_a, "each scope declared its own row");
        assert_ne!(in_a, in_b);

        let wtxn = db.begin_write().unwrap();
        scope_remove_entry(&wtxn, qname("acme", "owns").as_str(), in_a.raw()).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(
            rt_declares_exactly(&db, SP_A, "acme", "owns"),
            None,
            "the removed row's entry is gone"
        );
        assert_eq!(
            rt_declares_exactly(&db, SPACE_BASE, "acme", "owns"),
            Some(base.raw()),
            "the base's entry is untouched"
        );
        assert_eq!(
            rt_declares_exactly(&db, SP_B, "acme", "owns"),
            Some(in_b.raw()),
            "and the sibling space's entry is untouched"
        );
    }

    /// The base entry point means `SPACE_BASE`, so existing callers resolve
    /// exactly as they did before the dimension existed.
    #[test]
    fn the_base_relation_type_entry_point_declares_at_the_base() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let id = relation_type_intern_or_get(&wtxn, DeclScope::base("acme"), "coined", 5, RT_NOW)
            .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(
            rt_resolve(&db, SPACE_BASE, "acme", "coined"),
            Some(id.raw())
        );
        assert_eq!(rt_resolve(&db, SP_A, "acme", "coined"), Some(id.raw()));
    }

    #[test]
    fn intern_fresh_allocates_id_one() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let id = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "Generic relation",
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id, RelationTypeId::from(1));

        let rtxn = db.begin_read().unwrap();
        let got = relation_type_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(got.canonical(), "brain:related_to");
        assert_eq!(got.cardinality, Cardinality::ManyToMany);
        assert!(!got.is_symmetric);

        let by_qname = relation_type_lookup_by_qname(&rtxn, DeclScope::base("brain"), "related_to")
            .unwrap()
            .unwrap();
        assert_eq!(by_qname.id, id);
    }

    #[test]
    fn intern_idempotent_returns_same_id() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let id1 = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "x",
            0,
        )
        .unwrap();
        let id2 = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "x",
            999,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id1, id2);

        let rtxn = db.begin_read().unwrap();
        let all = relation_type_list(&rtxn, None).unwrap();
        assert_eq!(all.len(), 1);
    }

    #[test]
    fn intern_conflict_on_cardinality_mismatch() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let _ = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        let err = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::OneToOne, // ← changed
            false,
            1,
            "",
            0,
        )
        .unwrap_err();
        matches!(err, RelationTypeOpError::AlreadyExists { .. })
            .then_some(())
            .expect("expected AlreadyExists");
    }

    #[test]
    fn intern_conflict_on_symmetric_mismatch() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let _ = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "discussed_with",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        let err = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "discussed_with",
            None,
            None,
            Cardinality::ManyToMany,
            true, // ← changed
            1,
            "",
            0,
        )
        .unwrap_err();
        matches!(err, RelationTypeOpError::AlreadyExists { .. })
            .then_some(())
            .expect("expected AlreadyExists");
    }

    #[test]
    fn list_by_namespace_filters() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let _ = relation_type_intern(
            &wtxn,
            DeclScope::base("brain"),
            "related_to",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        let _ = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::ManyToOne,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let brain_only = relation_type_list(&rtxn, Some("brain")).unwrap();
        assert_eq!(brain_only.len(), 1);
        let acme_only = relation_type_list(&rtxn, Some("acme")).unwrap();
        assert_eq!(acme_only.len(), 1);
        let all = relation_type_list(&rtxn, None).unwrap();
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn lookup_missing_returns_none() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let _ = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        let _ = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = relation_type_lookup_by_qname(&rtxn, DeclScope::base("brain"), "nope").unwrap();
        assert!(got.is_none());
    }

    #[test]
    fn entity_type_constraints_round_trip() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let id = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::ManyToOne,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let rt = relation_type_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(rt.from_type, Some(EntityTypeId(1)));
        assert_eq!(rt.to_type, Some(EntityTypeId(1)));
    }

    // ----- Open-vocabulary intern path. -----

    #[test]
    fn relation_type_intern_or_get_allocates_then_returns_same_id() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let a = relation_type_intern_or_get(&wtxn, DeclScope::base("acme"), "knows", 0, 0).unwrap();
        let b = relation_type_intern_or_get(&wtxn, DeclScope::base("acme"), "knows", 0, 0).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(a, b);

        let rtxn = db.begin_read().unwrap();
        let rt = relation_type_get(&rtxn, a).unwrap().unwrap();
        // Implicit relation types default to ManyToMany.
        assert_eq!(rt.cardinality, Cardinality::ManyToMany);
        assert!(!rt.is_symmetric);
        assert_eq!(rt.from_type, None);
        assert_eq!(rt.to_type, None);
    }

    #[test]
    fn relation_type_intern_or_get_marks_origin_implicit() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let id = relation_type_intern_or_get(&wtxn, DeclScope::base("acme"), "y", 42, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        let row = t.get(&id.raw()).unwrap().unwrap().value();
        assert_eq!(row.origin_tag, 1);
        assert_eq!(row.origin_payload, 42);
    }

    #[test]
    fn relation_type_intern_at_higher_version_with_same_constraints_bumps_version() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let v1_id = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::ManyToOne,
            false,
            1,
            "org chart edge",
            0,
        )
        .unwrap();
        let v2_id = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::ManyToOne,
            false,
            2,
            "org chart edge",
            99,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(v1_id, v2_id, "id must be preserved across version bump");

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        let row = t.get(&v1_id.raw()).unwrap().unwrap().value();
        assert_eq!(row.schema_version, 2);
        assert_eq!(
            row.origin(),
            RelationTypeOrigin::SchemaDeclared { version: 2 }
        );

        let all = relation_type_list(&rtxn, Some("acme")).unwrap();
        assert_eq!(all.len(), 1);
    }

    #[test]
    fn relation_type_intern_at_higher_version_with_different_constraints_errors() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let _ = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::ManyToOne,
            false,
            1,
            "",
            0,
        )
        .unwrap();
        let err = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "managed_by",
            Some(EntityTypeId(1)),
            Some(EntityTypeId(1)),
            Cardinality::OneToOne, // changed
            false,
            2,
            "",
            0,
        )
        .unwrap_err();
        matches!(err, RelationTypeOpError::AlreadyExists { .. })
            .then_some(())
            .expect("expected AlreadyExists");
    }

    #[test]
    fn relation_types_remain_active_after_later_declarations() {
        let (_dir, db) = open_db();
        let scope = DeclScope::base("acme");
        let first = rt_at(&db, SPACE_BASE, "acme", "first");
        let wtxn = db.begin_write().unwrap();
        let declare = |name, version| {
            relation_type_intern(
                &wtxn,
                scope,
                name,
                None,
                None,
                Cardinality::ManyToMany,
                false,
                version,
                "",
                RT_NOW,
            )
            .unwrap()
        };
        let second = declare("second", 2);
        let third = declare("third", 3);
        assert_eq!(
            relation_types_active_for_schema_wtxn(&wtxn, scope, 2).unwrap(),
            HashSet::from([first, second]),
        );
        wtxn.commit().unwrap();
        let overlay = rt_at(&db, SP_A, "acme", "overlay");

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            relation_types_active_for_schema(&rtxn, scope, 2).unwrap(),
            HashSet::from([first, second]),
        );
        let overlay_scope = DeclScope::space("acme", SP_A);
        let inherited = HashSet::from([first, second, third, overlay]);
        assert_eq!(
            relation_types_active_for_schema(&rtxn, overlay_scope, 1).unwrap(),
            inherited,
        );
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_types_active_for_schema_wtxn(&wtxn, overlay_scope, 1).unwrap(),
            inherited,
        );
    }

    #[test]
    fn single_drop_removes_relation_type_from_active_schema() {
        let (_dir, db) = open_db();
        let scope = DeclScope::base("acme");
        let id = rt_at(&db, SPACE_BASE, "acme", "retired");
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_type_drop_one(&wtxn, scope, "retired").unwrap(),
            Some(id)
        );

        assert!(relation_types_active_for_schema_wtxn(&wtxn, scope, 2)
            .unwrap()
            .is_empty());
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert!(relation_types_active_for_schema(&rtxn, scope, 2)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn replace_removes_relation_type_from_active_schema() {
        let (_dir, db) = open_db();
        let scope = DeclScope::base("acme");
        rt_at(&db, SPACE_BASE, "acme", "retired");
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            relation_type_drop_schema_declared(&wtxn, scope, &[]).unwrap(),
            1
        );

        assert!(relation_types_active_for_schema_wtxn(&wtxn, scope, 2)
            .unwrap()
            .is_empty());
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert!(relation_types_active_for_schema(&rtxn, scope, 2)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn relation_types_active_for_schema_excludes_implicit_rows() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let declared = relation_type_intern(
            &wtxn,
            DeclScope::base("acme"),
            "in_schema",
            None,
            None,
            Cardinality::ManyToOne,
            false,
            5,
            "",
            0,
        )
        .unwrap();
        let implicit =
            relation_type_intern_or_get(&wtxn, DeclScope::base("acme"), "implicit", 0, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let active = relation_types_active_for_schema(&rtxn, DeclScope::base("acme"), 5).unwrap();
        assert!(active.contains(&declared));
        assert!(!active.contains(&implicit));
    }

    /// A space that declares its own meaning for a relation name the tenant
    /// also declares resolves ITS declaration. Both rows are schema-declared at
    /// the same version, so only the resolution order tells them apart, and
    /// both the read-txn and write-txn readers answer the same way.
    #[test]
    fn a_spaces_own_relation_declaration_shadows_the_namespace_base() {
        let (_dir, db) = open_db();
        let base = rt_at(&db, SPACE_BASE, "acme", "owns");
        let overlay = rt_at(&db, SP_A, "acme", "owns");
        assert_ne!(base, overlay, "the overlay reused the base row");

        let rtxn = db.begin_read().unwrap();
        let active =
            relation_types_active_for_schema(&rtxn, DeclScope::space("acme", SP_A), 1).unwrap();
        assert!(
            active.contains(&overlay),
            "the space resolved the tenant's declaration instead of its own"
        );
        assert!(
            !active.contains(&base),
            "the namespace base shadowed the space's own declaration"
        );
        drop(rtxn);

        let wtxn = db.begin_write().unwrap();
        let active_wtxn =
            relation_types_active_for_schema_wtxn(&wtxn, DeclScope::space("acme", SP_A), 1)
                .unwrap();
        assert!(
            active_wtxn.contains(&overlay) && !active_wtxn.contains(&base),
            "a composing write resolved a different declaration than a read"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn relation_type_embedding_round_trips_and_missing_is_none() {
        let (_dir, db) = open_db();
        let id = RelationTypeId::from(7);
        let vec = vec![0.5_f32, -1.25, 3.0, 0.0];

        let wtxn = db.begin_write().unwrap();
        relation_type_embedding_put(&wtxn, id, &vec).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = relation_type_embedding_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(got, vec);

        // An id with no stored embedding returns None.
        let missing = relation_type_embedding_get(&rtxn, RelationTypeId::from(99)).unwrap();
        assert!(missing.is_none());
    }

    /// Relation-type identifiers remain retired after a declaration is
    /// removed, so edges carrying the retired number can never change meaning.
    #[test]
    fn dropping_a_relation_type_retires_its_identifier() {
        let (_dir, db) = open_db();
        let dropped = rt_at(&db, SPACE_BASE, "acme", "works_at");

        {
            let wtxn = db.begin_write().unwrap();
            assert_eq!(
                relation_type_drop_one(&wtxn, DeclScope::base("acme"), "works_at").unwrap(),
                Some(dropped),
                "dropping a declared relation type returns its identifier"
            );
            wtxn.commit().unwrap();
        }

        let next = rt_at(&db, SPACE_BASE, "acme", "employs");
        assert_ne!(
            next.raw(),
            dropped.raw(),
            "a new declaration must not reuse a retired identifier"
        );
        assert!(
            next.raw() > dropped.raw(),
            "new relation-type identifiers must advance past retired identifiers"
        );
    }

    /// Relation-type identifiers increase monotonically across independent
    /// declaration and removal transactions, preserving stable references.
    #[test]
    fn repeated_relation_type_churn_keeps_identifiers_strictly_increasing() {
        let (_dir, db) = open_db();
        let mut ids = Vec::new();

        for i in 0..4 {
            let name = format!("churn_{i}");
            let id = rt_at(&db, SPACE_BASE, "acme", &name);
            ids.push(id.raw());

            let wtxn = db.begin_write().unwrap();
            assert_eq!(
                relation_type_drop_one(&wtxn, DeclScope::base("acme"), &name).unwrap(),
                Some(id),
                "each churned declaration must be removed by its identifier"
            );
            wtxn.commit().unwrap();
        }

        assert!(
            ids.windows(2).all(|pair| pair[1] > pair[0]),
            "relation-type identifiers must increase across committed churn"
        );
        assert_eq!(
            ids.len(),
            ids.iter().copied().collect::<HashSet<_>>().len(),
            "relation-type identifiers must not repeat"
        );
    }

    /// A store without a recorded high-water mark continues numbering above
    /// every relation type already persisted on disk, avoiding identifier clashes.
    #[test]
    fn seeding_relation_types_without_a_high_water_mark_continues_above_live_ids() {
        let (_dir, db) = open_db();
        {
            let wtxn = db.begin_write().unwrap();
            for (id_raw, name) in [(7, "alpha"), (12, "beta")] {
                let relation_type = RelationType {
                    id: RelationTypeId::from(id_raw),
                    namespace: "acme".to_string(),
                    name: name.to_string(),
                    from_type: None,
                    to_type: None,
                    cardinality: Cardinality::ManyToMany,
                    is_symmetric: false,
                    schema_version: 0,
                    description: String::new(),
                    hierarchy_tier: None,
                };
                let row = RelationTypeDefinition::from_relation_type(&relation_type, RT_NOW);
                {
                    let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
                    t.insert(&id_raw, &row).unwrap();
                }
                {
                    let q = qname("acme", name);
                    let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
                    idx.insert(&(SPACE_BASE, q.as_str()), &id_raw).unwrap();
                }
            }
            wtxn.commit().unwrap();
        }

        let next = rt_at(&db, SPACE_BASE, "acme", "gamma");
        assert_eq!(
            next.raw(),
            13,
            "a store without a mark must continue above its highest live identifier"
        );
        assert_ne!(
            next.raw(),
            7,
            "the new identifier must not clash with seeded rows"
        );
        assert_ne!(
            next.raw(),
            12,
            "the new identifier must not clash with seeded rows"
        );
    }

    /// A retired relation-type identifier still carried by an edge remains
    /// unavailable when a store has no recorded high-water mark.
    #[test]
    fn seeding_relation_types_without_a_high_water_mark_clears_a_dropped_but_referenced_id() {
        let (_dir, db) = open_db();
        {
            let wtxn = db.begin_write().unwrap();
            for (id_raw, name) in [(1, "alpha"), (2, "beta"), (3, "gamma"), (4, "delta")] {
                let relation_type = RelationType {
                    id: RelationTypeId::from(id_raw),
                    namespace: "acme".to_string(),
                    name: name.to_string(),
                    from_type: None,
                    to_type: None,
                    cardinality: Cardinality::ManyToMany,
                    is_symmetric: false,
                    schema_version: 0,
                    description: String::new(),
                    hierarchy_tier: None,
                };
                let row = RelationTypeDefinition::from_relation_type(&relation_type, RT_NOW);
                {
                    let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
                    t.insert(&id_raw, &row).unwrap();
                }
                {
                    let q = qname("acme", name);
                    let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
                    idx.insert(&(SPACE_BASE, q.as_str()), &id_raw).unwrap();
                }
            }
            {
                let key = crate::tables::edge::EdgeKey {
                    from: NodeRef::Entity(brain_core::EntityId::from_bytes([1u8; 16])),
                    kind: EdgeKindRef::Typed(RelationTypeId::from(5)),
                    to: NodeRef::Entity(brain_core::EntityId::from_bytes([2u8; 16])),
                    disambiguator: [3u8; 16],
                }
                .encode();
                let mut t = wtxn.open_table(EDGES_TABLE).unwrap();
                t.insert(
                    key.as_slice(),
                    &crate::tables::edge::EdgeData::new(1.0, 0, 0, 0),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let next = rt_at(&db, SPACE_BASE, "acme", "epsilon");
        assert_eq!(
            next.raw(),
            6,
            "a retired identifier that edges still carry must not be handed to a new name"
        );
        assert_ne!(
            next.raw(),
            5,
            "a retired identifier that edges still carry must not be handed to a new name"
        );
    }

    /// Every durable relation-type witness contributes to the seed used
    /// without a recorded high-water mark.
    #[test]
    fn seeding_relation_types_without_a_high_water_mark_counts_every_table_that_witnesses_an_id() {
        let (_dir, db) = open_db();
        {
            let wtxn = db.begin_write().unwrap();
            for (id_raw, name) in [(1, "alpha"), (2, "beta"), (3, "gamma"), (4, "delta")] {
                let relation_type = RelationType {
                    id: RelationTypeId::from(id_raw),
                    namespace: "acme".to_string(),
                    name: name.to_string(),
                    from_type: None,
                    to_type: None,
                    cardinality: Cardinality::ManyToMany,
                    is_symmetric: false,
                    schema_version: 0,
                    description: String::new(),
                    hierarchy_tier: None,
                };
                let row = RelationTypeDefinition::from_relation_type(&relation_type, RT_NOW);
                {
                    let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
                    t.insert(&id_raw, &row).unwrap();
                }
                {
                    let q = qname("acme", name);
                    let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
                    idx.insert(&(SPACE_BASE, q.as_str()), &id_raw).unwrap();
                }
            }
            {
                let mut t = wtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE).unwrap();
                t.insert(&7u32, &[1u8, 2u8][..]).unwrap();
            }
            {
                let relation = brain_core::Relation::new_root(
                    brain_core::RelationId::from_bytes([4; 16]),
                    RelationTypeId::from(9),
                    brain_core::EntityId::from_bytes([1; 16]),
                    brain_core::EntityId::from_bytes([2; 16]),
                    0.0,
                    Vec::new(),
                    brain_core::ExtractorId::from(0),
                    0,
                    false,
                );
                let metadata = crate::tables::relation::metadata_from_relation(
                    &relation,
                    crate::tables::scope::RowScope::new(
                        brain_core::NamespaceId::SYSTEM,
                        brain_core::SpaceId::from([0; 16]),
                    ),
                    &crate::tables::relation::RelationAttribution::Unattributed,
                )
                .unwrap();
                let mut t = wtxn.open_table(RELATION_METADATA_TABLE).unwrap();
                t.insert(&[4u8; 16], &metadata).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let next = rt_at(&db, SPACE_BASE, "acme", "zeta");
        assert_eq!(
            next.raw(),
            10,
            "a witness outside the registry still retires its identifier"
        );
    }
}
