//! Typed CRUD + interning over the entity-type registry.
//!
//! Mirrors [`crate::schema::predicate`] and
//! [`crate::relation::types`]; every entity-type registration flows
//! through the shared apply path.
//!
//! Entity types are scoped by [`TypeScope`] — `(namespace_id, space)` —
//! and addressed by a bare name within it.
//!
//! Declarations sharing a local name resolve in their own scope. The exact
//! space is searched before its tenant's namespace.

use std::collections::HashMap;
use std::ops::Bound;

use brain_core::{EntityTypeId, NamespaceId};
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata, WriteTransaction};

use crate::scope_merge::merge_page;
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::entity_type::{
    EntityTypeDefinition, EntityTypeOrigin, ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE,
};
use crate::tables::id_cursor::{next_u32, ENTITY_TYPE_ID_CURSOR_TABLE};
use crate::tables::namespace::NAMESPACES_TABLE;
use crate::tables::scope::TypeScope;

#[derive(thiserror::Error, Debug)]
pub enum EntityTypeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error(
        "entity_type name {name:?} already exists with id {existing_id:?} but constraints differ"
    )]
    AlreadyExists {
        name: String,
        existing_id: EntityTypeId,
    },

    /// Refuses allocating an entity-type id in a store whose registry holds
    /// entity types but no id mark: the mark is written with the first id, so
    /// its absence there means it was lost, and allocating could reissue an id
    /// that an entity, a predicate constraint or a relation-type endpoint still
    /// names.
    #[error("the entity-type id mark is missing from a store that has issued entity-type ids")]
    IdMarkLost,
}

/// Look up an entity type in scope order, with the exact space first.
/// Use `SPACE_BASE` when the caller is resolving a namespace declaration.
pub fn entity_type_lookup(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
) -> Result<Option<EntityTypeDefinition>, EntityTypeOpError> {
    for (ns, sp) in scope.chain() {
        if let Some(id) = scope_index_get(wtxn, ns, sp, name)? {
            let t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
            // Bind before testing so the get-guard's borrow of `t` drops at
            // the semicolon, ahead of `t` itself.
            let row = t.get(&id)?.map(|g| g.value());
            if let Some(row) = row {
                return Ok(Some(row));
            }
        }
    }
    Ok(None)
}

/// The declared or built-in entity type `name` names, in scope order with the
/// exact space first. An open class is not a type an entity can have: a scope
/// that binds `name` to an open class names nothing there, and the lookup
/// continues to the next scope.
pub fn declared_entity_type_lookup(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
) -> Result<Option<EntityTypeDefinition>, EntityTypeOpError> {
    for (ns, sp) in scope.chain() {
        if let Some(id) = scope_index_get(wtxn, ns, sp, name)? {
            let t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
            let row = t.get(&id)?.map(|g| g.value());
            if let Some(row) = row.filter(EntityTypeDefinition::is_declared) {
                return Ok(Some(row));
            }
        }
    }
    Ok(None)
}

/// Read-only counterpart to [`entity_type_lookup`]. Used by the
/// schema-upload pre-flight to classify each declared entity_type as
/// new/idempotent/conflict without opening a write transaction.
///
/// A store with no entity type registered resolves no name, which is the same
/// answer as a store where the name is not declared.
pub fn entity_type_lookup_rtxn(
    rtxn: &ReadTransaction,
    scope: TypeScope,
    name: &str,
) -> Result<Option<EntityTypeDefinition>, EntityTypeOpError> {
    let idx = match rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE) {
        Ok(idx) => idx,
        // The scope index is created by the first registration, so no index
        // means no entity type is declared in this store and no name resolves.
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let types = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    for (ns, sp) in scope.chain() {
        let id = idx.get(&(ns, sp, name))?.map(|g| g.value());
        if let Some(id) = id {
            let row = types.get(&id)?.map(|g| g.value());
            if let Some(row) = row {
                return Ok(Some(row));
            }
        }
    }
    Ok(None)
}

/// The display name of an entity type, by id.
///
/// Exists for error and log messages. A type violation that prints
/// `EntityTypeId(9) but ... is EntityTypeId(8)` is technically complete and
/// practically unreadable: the operator has to query the registry to learn
/// which schema rule they broke. The ids are the durable key; the name is
/// what makes the message actionable.
pub fn entity_type_name_by_id(
    wtxn: &WriteTransaction,
    id: EntityTypeId,
) -> Result<Option<String>, EntityTypeOpError> {
    let t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
    let name = t.get(&id.raw())?.map(|g| g.value().name);
    Ok(name)
}

/// One row of [`entity_type_list_scoped`].
pub struct ScopedEntityType {
    pub entity_type_id: u32,
    pub name: String,
    pub namespace_id: u32,
    pub created_at_unix_nanos: u64,
}

/// One page of [`entity_type_list_scoped`], in name order.
#[derive(Default)]
pub struct EntityTypePage {
    types: Vec<ScopedEntityType>,
    next: Option<String>,
    visited: usize,
}

impl EntityTypePage {
    /// The listed types, and the name to resume after when more may follow.
    #[must_use]
    pub fn into_parts(self) -> (Vec<ScopedEntityType>, Option<String>) {
        (self.types, self.next)
    }

    /// Scope-index entries the page read, look-ahead included.
    #[must_use]
    pub fn entries_visited(&self) -> usize {
        self.visited
    }
}

/// One page of the declared entity types the given scope resolves, by name
/// ascending, starting strictly after `after`.
///
/// Merges the same `(ns, space) -> (ns, base) -> (SYSTEM, base)` ladder a
/// single lookup walks, so a caller is told exactly the types their own
/// writes would resolve against — their space's overlay, their tenant's
/// base, and the shared built-ins. A name shadowed by a narrower scope is
/// returned once, as the row that would win. An open class is data, not
/// vocabulary: it is never listed, and a name whose winning row is an open
/// class lists nothing.
///
/// The page lists at most `limit` types and reads at most `max_scan` index
/// entries past its first name, plus one look-ahead per scope. It carries
/// the last name it visited whenever an index entry follows, so a page can
/// be short, or empty, and still not be the last. A store with no entity
/// type registered lists none.
pub fn entity_type_list_scoped(
    rtxn: &ReadTransaction,
    scope: TypeScope,
    after: Option<&str>,
    limit: usize,
    max_scan: usize,
) -> Result<EntityTypePage, EntityTypeOpError> {
    let idx = match rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE) {
        Ok(idx) => idx,
        // No scope index means no entity type is registered, so no scope
        // resolves any.
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(EntityTypePage::default()),
        Err(e) => return Err(e.into()),
    };
    let types = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    let mut sources = Vec::with_capacity(3);
    for (ns, sp) in scope.chain() {
        let lower = after.map_or(Bound::Included((ns, sp, "")), |name| {
            Bound::Excluded((ns, sp, name))
        });
        let range = idx.range((lower, Bound::Included((ns, sp, "\u{10FFFF}"))))?;
        sources
            .push(range.map(|entry| entry.map(|(key, id)| (key.value().2.to_owned(), id.value()))));
    }
    let mut page = EntityTypePage::default();
    let stop = merge_page(sources, limit, max_scan, |_, id| {
        let row = types.get(&id)?.map(|g| g.value());
        let Some(row) = row.filter(EntityTypeDefinition::is_declared) else {
            return Ok::<_, EntityTypeOpError>(false);
        };
        page.types.push(ScopedEntityType {
            entity_type_id: row.entity_type_id,
            name: row.name,
            namespace_id: row.namespace_id,
            created_at_unix_nanos: row.created_at_unix_nanos,
        });
        Ok(true)
    })?;
    page.next = stop.next;
    page.visited = stop.visited;
    Ok(page)
}

/// The declared entity type `id` names, as the given scope resolves it: the
/// row [`entity_type_list_scoped`] lists for `id`, or none when it lists none.
///
/// `id` resolves only when its name's narrowest binding in the scope chain is
/// `id` itself and the row is declared. A row from another tenant or another
/// space's overlay, a row shadowed by a narrower scope's row of the same name,
/// a dropped type and an open class all resolve to none.
///
/// Reads one registry row and at most one scope-index entry per scope level,
/// whatever the registry holds. A store with no entity type registered
/// resolves no id.
pub fn entity_type_by_id_scoped(
    rtxn: &ReadTransaction,
    scope: TypeScope,
    id: u32,
) -> Result<Option<ScopedEntityType>, EntityTypeOpError> {
    let idx = match rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE) {
        Ok(idx) => idx,
        // No scope index means no entity type is registered, so no scope
        // resolves any.
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let types = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    scoped_row_by_id(
        scope,
        id,
        |id| Ok(types.get(&id)?.map(|g| g.value())),
        |key| Ok(idx.get(&key)?.map(|g| g.value())),
    )
}

/// [`entity_type_by_id_scoped`] over the two point reads it needs: `row` reads
/// a registry row by id, `binding` reads the id a scope binds to a name.
fn scoped_row_by_id(
    scope: TypeScope,
    id: u32,
    mut row: impl FnMut(u32) -> Result<Option<EntityTypeDefinition>, EntityTypeOpError>,
    mut binding: impl FnMut((u32, [u8; 16], &str)) -> Result<Option<u32>, EntityTypeOpError>,
) -> Result<Option<ScopedEntityType>, EntityTypeOpError> {
    let Some(row) = row(id)?.filter(EntityTypeDefinition::is_declared) else {
        return Ok(None);
    };
    for (ns, sp) in scope.chain() {
        if let Some(winner) = binding((ns, sp, row.name.as_str()))? {
            return Ok((winner == id).then_some(ScopedEntityType {
                entity_type_id: row.entity_type_id,
                name: row.name,
                namespace_id: row.namespace_id,
                created_at_unix_nanos: row.created_at_unix_nanos,
            }));
        }
    }
    Ok(None)
}

/// Whether `id` names a registered entity type, on a read transaction.
///
/// The write path already refuses an unknown type, but it does so inside
/// the writer, where the rejection is reported as an internal failure and
/// reaches the caller as a 502. A handler that must answer "is this id
/// real?" before submitting needs the same question answered on a read.
pub fn entity_type_exists_rtxn(
    rtxn: &ReadTransaction,
    id: EntityTypeId,
) -> Result<bool, EntityTypeOpError> {
    let t = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    let found = t.get(&id.raw())?.is_some();
    Ok(found)
}

fn scope_index_get(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space: [u8; 16],
    name: &str,
) -> Result<Option<u32>, EntityTypeOpError> {
    let idx = wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
    let got = idx.get(&(namespace_id, space, name))?.map(|g| g.value());
    Ok(got)
}

// ---------------------------------------------------------------------------
// The client-facing qname.
// ---------------------------------------------------------------------------

/// Resolves entity-type ids to the canonical qname a client receives:
/// `"<namespace>:<Name>"`, the wire form [`brain_core::Predicate::canonical`]
/// and [`brain_core::RelationType::canonical`] produce.
///
/// The namespace is load-bearing, not decoration. [`entity_type_intern`]
/// lets a tenant declare a name the system schema already owns, giving the
/// override its own id, so two rows can share a local name and only
/// `namespace_id` separates them. Any consumer reasoning about which schema
/// produced an extraction needs the prefix.
///
/// # Caching
///
/// One instance per read, reused across nodes. The caches bound the work to
/// one registry lookup per distinct entity type and one namespace lookup per
/// distinct namespace — in practice two, `brain` and the tenant's.
///
/// Not a [`ReadTransaction`] field: the txn outlives individual calls, and
/// borrowing it for this type's lifetime would force every caller to order
/// its locals around it.
#[derive(Debug, Default)]
pub struct EntityTypeQnames {
    by_type: HashMap<u32, String>,
    by_namespace: HashMap<u32, Option<String>>,
}

impl EntityTypeQnames {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The canonical qname for `entity_type_id`.
    ///
    /// Infallible: a descriptive label must not be able to fail a RECALL, so
    /// an unreadable registry degrades to "untyped" rather than erroring.
    ///
    /// Returns the empty string when the type cannot be named — an
    /// unreadable registry, an id with no row, or a row whose namespace has
    /// none. Empty is this field's existing "no type known" sentinel, which
    /// literal and minted nodes already carry, so a consumer renders it as
    /// untyped.
    ///
    /// Never the bare name in those cases: an unprefixed name cannot be
    /// attributed to a schema, and returning one would be a worse answer
    /// than returning nothing.
    pub fn resolve(&mut self, rtxn: &ReadTransaction, entity_type_id: u32) -> String {
        if let Some(hit) = self.by_type.get(&entity_type_id) {
            return hit.clone();
        }
        let row: Option<EntityTypeDefinition> = rtxn
            .open_table(ENTITY_TYPES_TABLE)
            .ok()
            .and_then(|t| t.get(&entity_type_id).ok().flatten().map(|g| g.value()));
        let qname = match row {
            None => String::new(),
            Some(row) => match self.namespace_name(rtxn, row.namespace_id) {
                Some(ns) => format!("{ns}:{}", row.name),
                None => {
                    // A live entity type whose owning namespace has no row is
                    // an inconsistency inside one read txn, not a client
                    // error. Say so and degrade to untyped.
                    tracing::warn!(
                        entity_type_id,
                        namespace_id = row.namespace_id,
                        name = %row.name,
                        "entity type names an unknown namespace; projecting as untyped"
                    );
                    String::new()
                }
            },
        };
        self.by_type.insert(entity_type_id, qname.clone());
        qname
    }

    /// `namespace_id` → name, answering [`NamespaceId::SYSTEM`] from the
    /// constant rather than the registry.
    ///
    /// Every client compares a type against the built-in prefix, and the
    /// reserved namespace has no registry row to read it from.
    fn namespace_name(&mut self, rtxn: &ReadTransaction, namespace_id: u32) -> Option<String> {
        if namespace_id == NamespaceId::SYSTEM.raw() {
            return Some(SYSTEM_SCHEMA_NAMESPACE.to_string());
        }
        if let Some(hit) = self.by_namespace.get(&namespace_id) {
            return hit.clone();
        }
        let name = rtxn
            .open_table(NAMESPACES_TABLE)
            .ok()
            .and_then(|t| t.get(&namespace_id).ok().flatten().map(|g| g.value().name));
        self.by_namespace.insert(namespace_id, name.clone());
        name
    }
}

/// Snapshot the SHARD-WIDE active entity-type names as zero-shot classifier
/// labels — `brain:<Name>` in stable id-order. Open class types are not
/// labels. The classifier tier reads this each
/// drain cycle so a user's `SCHEMA_UPLOAD` adding entity types reaches the
/// classifier on the next batch without a shard restart.
///
/// On this surface the `brain:` prefix is a fixed string, identical for every
/// type regardless of owner, and the resolver strips it before lookup
/// (`resolve_entity_type`) — a user-uploaded type ("Drug") is labelled
/// `brain:Drug` and resolves to its own scoped row.
///
/// The uniformity is required: this is the format the classifier was
/// tuned against, so changing it means re-measuring zero-shot recall. It is
/// prompt vocabulary, not provenance — use [`EntityTypeQnames`] for anything
/// a client reads. This snapshot spans every tenant on the shard and exists
/// to seed the classifier registry; its emptiness is the signal to materialize
/// that classifier as degraded. It must never be handed to a dispatch running
/// on behalf of one tenant. Use [`crate::entity_type_labels_for_namespaces`]
/// for the per-tenant visible subset.
pub fn entity_type_label_qnames(rtxn: &ReadTransaction) -> Result<Vec<String>, EntityTypeOpError> {
    let t = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    let mut rows: Vec<(u32, String)> = Vec::new();
    for entry in t.iter()? {
        let (k, v) = entry?;
        let row = v.value();
        if row.is_declared() {
            rows.push((k.value(), row.name));
        }
    }
    rows.sort_by_key(|(id, _)| *id);
    Ok(rows
        .into_iter()
        .map(|(_, name)| format!("brain:{name}"))
        .collect())
}

/// Render the active entity-type labels as an LLM-prompt block — one
/// `- brain:<Name>` bullet per declared type, stable-sorted so the block
/// (and any prompt cache keyed on it) is deterministic across cycles.
///
/// Reuses [`entity_type_label_qnames`] for the label surface
/// (`brain:<Name>`), then re-sorts lexicographically so the block order
/// is independent of id allocation order. It therefore spans every
/// tenant on the shard.
///
/// No production call site: the extractor worker fills the prompt's
/// `{DECLARED_ENTITY_TYPES}` placeholder from
/// [`crate::render_entity_type_labels_block`] over the per-tenant
/// visible label set.
pub fn render_declared_entity_types_block(
    rtxn: &ReadTransaction,
) -> Result<String, EntityTypeOpError> {
    let mut labels = entity_type_label_qnames(rtxn)?;
    labels.sort();
    let mut out = String::new();
    for label in labels {
        out.push_str("- ");
        out.push_str(&label);
        out.push('\n');
    }
    Ok(out)
}

/// Intern a declared entity_type by name. Idempotent on identical
/// `schema_blob`; refuses to clobber a pre-existing declaration with a
/// diverging blob.
///
/// A name the exact scope holds as an open class is adopted: the class
/// becomes a declared type with `schema_blob`, keeping its id, so every
/// entity already tagged with the class stays tagged with the declared type.
///
/// A first registration takes the next identifier from the persisted
/// monotonic cursor, so an identifier is never issued twice. On a fresh
/// store the system schema interns in source order, which is what puts
/// `Person` at id `1`.
pub fn entity_type_intern(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
    schema_blob: Vec<u8>,
    now_unix_nanos: u64,
) -> Result<EntityTypeId, EntityTypeOpError> {
    // Only THIS EXACT SCOPE's own row can conflict. A built-in of the same
    // name is not a conflict — declaring `Person` in your namespace is a
    // legitimate override with its own id, and a space declaring a name its
    // namespace already declares is an overlay, not a collision.
    if let Some(existing) = exact_scope_row(wtxn, scope, name)? {
        if !existing.is_declared() {
            let adopted = existing.adopted(schema_blob);
            wtxn.open_table(ENTITY_TYPES_TABLE)?
                .insert(&adopted.entity_type_id, &adopted)?;
            return Ok(adopted.id());
        }
        if existing.schema_blob == schema_blob {
            return Ok(existing.id());
        }
        return Err(EntityTypeOpError::AlreadyExists {
            name: name.to_string(),
            existing_id: existing.id(),
        });
    }
    register(wtxn, scope, name, |id| {
        EntityTypeDefinition::new(
            id,
            scope.namespace_id(),
            name.to_string(),
            schema_blob,
            now_unix_nanos,
        )
    })
}

/// Register `name` as an open class type in `scope` for the write at
/// `first_seen_lsn`, or return the type the exact scope already binds to that
/// name. An open class an earlier write registered is left as it is; one a
/// later write, or a write with no origin, registered is given to this write,
/// with its origin and time. The caller resolves declarations first; see
/// [`crate::tables::entity_type::intern_open_class_type`].
pub fn open_class_type_register(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
    first_seen_lsn: Option<u64>,
    now_unix_nanos: u64,
) -> Result<EntityTypeId, EntityTypeOpError> {
    if let Some(mut existing) = exact_scope_row(wtxn, scope, name)? {
        if let (
            EntityTypeOrigin::OpenClass {
                first_seen_lsn: recorded,
            },
            Some(incoming),
        ) = (existing.origin, first_seen_lsn)
        {
            if recorded.is_none_or(|recorded| incoming < recorded) {
                existing.origin = EntityTypeOrigin::OpenClass {
                    first_seen_lsn: Some(incoming),
                };
                existing.created_at_unix_nanos = now_unix_nanos;
                wtxn.open_table(ENTITY_TYPES_TABLE)?
                    .insert(&existing.entity_type_id, &existing)?;
            }
        }
        return Ok(existing.id());
    }
    register(wtxn, scope, name, |id| {
        EntityTypeDefinition::open_class(
            id,
            scope.namespace_id(),
            name.to_string(),
            first_seen_lsn,
            now_unix_nanos,
        )
    })
}

/// The row `scope` itself binds to `name`, without walking the chain.
fn exact_scope_row(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
) -> Result<Option<EntityTypeDefinition>, EntityTypeOpError> {
    let Some(id) = scope_index_get(wtxn, scope.namespace_id(), scope.space_id(), name)? else {
        return Ok(None);
    };
    let t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
    let row = t.get(&id)?.map(|g| g.value());
    Ok(row)
}

/// Store a fresh row under the next id and bind `name` to it in `scope`.
fn register(
    wtxn: &WriteTransaction,
    scope: TypeScope,
    name: &str,
    row: impl FnOnce(EntityTypeId) -> EntityTypeDefinition,
) -> Result<EntityTypeId, EntityTypeOpError> {
    let id = EntityTypeId::from(entity_type_next_id(wtxn)?);
    let row = row(id);
    wtxn.open_table(ENTITY_TYPES_TABLE)?
        .insert(&row.entity_type_id, &row)?;
    wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?.insert(
        &(scope.namespace_id(), scope.space_id(), name),
        &row.entity_type_id,
    )?;
    Ok(id)
}

/// Allocate the next `EntityTypeId`, advancing the persisted high-water mark.
///
/// An id is never reused. An entity, a predicate constraint or a relation-type
/// endpoint that names an entity-type id keeps naming that number, so issuing
/// it a second time would silently change what every one of them means. The
/// mark only rises, so an id is retired for the life of the store.
///
/// The mark is a single row because `ENTITY_TYPES_TABLE` is keyed on the bare
/// id: one id space serves every namespace and space in the store.
///
/// A store with no mark has issued no entity-type id; one with no mark whose
/// registry holds an entity type lost its mark and is refused.
fn entity_type_next_id(wtxn: &WriteTransaction) -> Result<u32, EntityTypeOpError> {
    let next = next_u32(
        wtxn,
        ENTITY_TYPE_ID_CURSOR_TABLE,
        |wtxn| -> Result<u32, EntityTypeOpError> {
            if wtxn.open_table(ENTITY_TYPES_TABLE)?.is_empty()? {
                Ok(0)
            } else {
                Err(EntityTypeOpError::IdMarkLost)
            }
        },
    )?;
    Ok(next.expect("EntityTypeId space exhausted"))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::scope::SPACE_BASE;

    /// The system namespace that owns the built-in entity types.
    const SYSTEM_NS: u32 = brain_core::NamespaceId::SYSTEM.raw();
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn open_db() -> (tempfile::TempDir, redb::Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        (dir, db)
    }

    // ── The client-facing qname ────────────────────────────────────────────
    //
    // The registry lets a tenant declare a name the system schema owns, so a
    // local name alone cannot say whose type an extraction used. Each case
    // below asks exactly that question of one shape of input.

    const NS_ACME: u32 = 90;

    fn seed_ns(db: &redb::Database, id: u32, name: &str) {
        let wtxn = db.begin_write().unwrap();
        crate::namespace::namespace_intern_or_get(&wtxn, name, NOW).unwrap();
        wtxn.commit().unwrap();
        // These tests need a chosen id, which `namespace_intern_or_get` does
        // not offer, so write the row directly at the id the entity type
        // points at.
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn
                .open_table(crate::tables::namespace::NAMESPACES_TABLE)
                .unwrap();
            let row = crate::tables::namespace::NamespaceDefinition::new(
                NamespaceId::from(id),
                name.to_string(),
                NOW,
            );
            t.insert(&id, &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn qname(db: &redb::Database, id: EntityTypeId) -> String {
        let rtxn = db.begin_read().unwrap();
        EntityTypeQnames::new().resolve(&rtxn, id.raw())
    }

    #[test]
    fn a_system_scoped_row_is_prefixed_with_the_system_namespace() {
        let (_d, db) = open_db();
        let volunteer = intern(&db, NamespaceId::SYSTEM.raw(), SPACE_BASE, "Volunteer");
        assert_eq!(qname(&db, volunteer), "brain:Volunteer");
    }

    #[test]
    fn a_tenants_type_is_prefixed_with_its_own_namespace() {
        let (_d, db) = open_db();
        seed_ns(&db, NS_ACME, "acme");
        let cart = intern(&db, NS_ACME, SPACE_BASE, "Cart");
        assert_eq!(qname(&db, cart), "acme:Cart");
    }

    /// A tenant's `Volunteer` and the built-in it shadows are different types
    /// with different ids, and the qname is what tells them apart.
    #[test]
    fn an_override_is_distinguishable_from_the_built_in_it_shadows() {
        let (_d, db) = open_db();
        seed_ns(&db, NS_ACME, "acme");
        let built_in = intern(&db, NamespaceId::SYSTEM.raw(), SPACE_BASE, "Volunteer");
        let own = intern(&db, NS_ACME, SPACE_BASE, "Volunteer");

        assert_ne!(built_in, own, "an override gets its own id");
        assert_eq!(qname(&db, built_in), "brain:Volunteer");
        assert_eq!(qname(&db, own), "acme:Volunteer");
    }

    #[test]
    fn an_unknown_type_id_is_untyped_rather_than_a_guess() {
        let (_d, db) = open_db();
        assert_eq!(qname(&db, EntityTypeId::from(4242)), "");
    }

    /// A row whose namespace has none is a corrupt database. The answer is
    /// the empty "untyped" sentinel rather than the bare name, which no
    /// consumer could attribute to a schema.
    #[test]
    fn a_type_whose_namespace_is_missing_is_untyped_not_bare() {
        let (_d, db) = open_db();
        let orphan = intern(&db, 777, SPACE_BASE, "Cart");
        assert_eq!(qname(&db, orphan), "");
    }

    /// Clients compare every type against the built-in prefix, and the
    /// reserved system namespace has no registry row to read it from.
    #[test]
    fn the_system_prefix_needs_no_registry_row() {
        let (_d, db) = open_db();
        let rtxn = db.begin_read().unwrap();
        let row = crate::namespace::namespace_row(&rtxn, NamespaceId::SYSTEM).unwrap();
        drop(rtxn);
        assert_eq!(row, None, "the system namespace has no registry row");

        let volunteer = intern(&db, NamespaceId::SYSTEM.raw(), SPACE_BASE, "Volunteer");
        assert_eq!(qname(&db, volunteer), "brain:Volunteer");
    }

    /// The cache is an optimisation, so a hit answers identically to a miss.
    #[test]
    fn the_cache_returns_the_same_answer_on_a_hit() {
        let (_d, db) = open_db();
        seed_ns(&db, NS_ACME, "acme");
        let cart = intern(&db, NS_ACME, SPACE_BASE, "Cart");
        let rtxn = db.begin_read().unwrap();
        let mut r = EntityTypeQnames::new();
        let first = r.resolve(&rtxn, cart.raw());
        let second = r.resolve(&rtxn, cart.raw());
        assert_eq!(first, "acme:Cart");
        assert_eq!(first, second);
    }

    // ── Space overlay ──────────────────────────────────────────────────────
    //
    // The chain is `(ns, space) → (ns, SPACE_BASE) → (SYSTEM, SPACE_BASE)`.
    // Every test below pins one rung of it or one way it could be got wrong.

    const TENANT_ONE: u32 = 71;
    const TENANT_TWO: u32 = 72;
    const SPACE_A: [u8; 16] = [0xA1; 16];
    const SPACE_B: [u8; 16] = [0xB2; 16];

    fn intern(db: &redb::Database, ns: u32, space: [u8; 16], name: &str) -> EntityTypeId {
        let wtxn = db.begin_write().unwrap();
        let id =
            entity_type_intern(&wtxn, TypeScope::space(ns, space), name, Vec::new(), NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn lookup(db: &redb::Database, ns: u32, space: [u8; 16], name: &str) -> Option<EntityTypeId> {
        let wtxn = db.begin_write().unwrap();
        let got = entity_type_lookup(&wtxn, TypeScope::space(ns, space), name)
            .unwrap()
            .map(|d| d.id());
        wtxn.commit().unwrap();
        got
    }

    #[test]
    fn a_space_sees_its_namespaces_base_schema() {
        // The ordinary case, and the one that must not regress: a tenant
        // uploads one schema and every space in it works against that schema
        // without uploading anything of its own.
        let (_d, db) = open_db();
        let base = intern(&db, TENANT_ONE, SPACE_BASE, "Vendor");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Vendor"), Some(base));
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_B, "Vendor"), Some(base));
    }

    #[test]
    fn a_space_overlay_shadows_the_namespace_base() {
        // The narrower declaration wins. Resolving the base first would make
        // an overlay unreachable, which is the whole feature inverted.
        let (_d, db) = open_db();
        let base = intern(&db, TENANT_ONE, SPACE_BASE, "Vendor");
        let overlay = intern(&db, TENANT_ONE, SPACE_A, "Vendor");
        assert_ne!(overlay, base, "an overlay is its own row, not the base's");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Vendor"), Some(overlay));
        // …and the base is untouched for everyone else.
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_B, "Vendor"), Some(base));
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_BASE, "Vendor"), Some(base));
    }

    #[test]
    fn one_spaces_overlay_is_invisible_to_another() {
        // The isolation claim, stated directly. Nothing but SPACE_A may see
        // a type only SPACE_A declared.
        let (_d, db) = open_db();
        let only_a = intern(&db, TENANT_ONE, SPACE_A, "Stage");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Stage"), Some(only_a));
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_B, "Stage"), None);
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_BASE, "Stage"), None);
    }

    #[test]
    fn the_system_builtins_remain_visible_from_inside_a_space() {
        // The pre-existing bottom rung still answers through the new top one.
        let (_d, db) = open_db();
        let builtin = intern(&db, SYSTEM_NS, SPACE_BASE, "Person");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Person"), Some(builtin));
    }

    #[test]
    fn a_space_may_shadow_a_system_builtin() {
        // Same rule one rung further: the most specific declaration wins,
        // even against a built-in.
        let (_d, db) = open_db();
        let builtin = intern(&db, SYSTEM_NS, SPACE_BASE, "Person");
        let mine = intern(&db, TENANT_ONE, SPACE_A, "Person");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Person"), Some(mine));
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_B, "Person"), Some(builtin));
    }

    #[test]
    fn tenant_isolation_survives_the_new_key() {
        // The guarantee the previous widening bought. Adding a third key
        // component must not have reopened it.
        let (_d, db) = open_db();
        let acme = intern(&db, TENANT_ONE, SPACE_BASE, "Vendor");
        let other = intern(&db, TENANT_TWO, SPACE_BASE, "Vendor");
        assert_ne!(acme, other);
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_A, "Vendor"), Some(acme));
        assert_eq!(lookup(&db, TENANT_TWO, SPACE_A, "Vendor"), Some(other));
    }

    #[test]
    fn the_same_name_in_two_spaces_gets_two_ids() {
        // Overlays are independent declarations, not a shared row. If these
        // collapsed to one id, a statement typed against one space's `Deal`
        // would validate against the other's.
        let (_d, db) = open_db();
        let a = intern(&db, TENANT_ONE, SPACE_A, "Deal");
        let b = intern(&db, TENANT_ONE, SPACE_B, "Deal");
        assert_ne!(a, b);
    }

    #[test]
    fn interning_twice_in_one_scope_is_idempotent() {
        // Re-uploading an unchanged schema must not mint a second row.
        let (_d, db) = open_db();
        let first = intern(&db, TENANT_ONE, SPACE_A, "Vendor");
        let again = intern(&db, TENANT_ONE, SPACE_A, "Vendor");
        assert_eq!(first, again);
    }

    #[test]
    fn an_overlay_does_not_satisfy_a_base_lookup() {
        // The asymmetry is deliberate: a space may borrow from its tenant,
        // never the other way round. A caller holding no space — the write
        // path's auto-discovery, every namespace-wide query — must not be
        // answered from some arbitrary space's private declaration.
        let (_d, db) = open_db();
        intern(&db, TENANT_ONE, SPACE_A, "Vendor");
        assert_eq!(lookup(&db, TENANT_ONE, SPACE_BASE, "Vendor"), None);
    }

    #[test]
    fn a_system_caller_does_not_consult_the_chain_twice() {
        // `TypeScope::chain` drops the system rung for a system caller. Exercised
        // because the dedupe is a `then_some` that is easy to lose.
        let (_d, db) = open_db();
        let builtin = intern(&db, SYSTEM_NS, SPACE_BASE, "Person");
        assert_eq!(lookup(&db, SYSTEM_NS, SPACE_BASE, "Person"), Some(builtin));
        assert_eq!(TypeScope::base(SYSTEM_NS).chain().count(), 1);
        // A non-system caller with no space: own base + system.
        assert_eq!(TypeScope::base(TENANT_ONE).chain().count(), 2);
        // With a space: overlay + own base + system.
        assert_eq!(TypeScope::space(TENANT_ONE, SPACE_A).chain().count(), 3);
    }

    #[test]
    fn scope_chain_is_ordered_narrowest_first() {
        // Order IS the shadowing rule, so it is asserted rather than implied
        // by the lookup tests above.
        let chain: Vec<_> = TypeScope::space(TENANT_ONE, SPACE_A).chain().collect();
        assert_eq!(
            chain,
            vec![
                (TENANT_ONE, SPACE_A),
                (TENANT_ONE, SPACE_BASE),
                (SYSTEM_NS, SPACE_BASE)
            ]
        );
    }

    #[test]
    fn render_block_lists_labels_sorted_with_brain_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            // Intern out of lexical order so the sort is exercised.
            entity_type_intern(
                &wtxn,
                TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Volunteer",
                Vec::new(),
                NOW,
            )
            .unwrap();
            entity_type_intern(
                &wtxn,
                TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Drug",
                Vec::new(),
                NOW,
            )
            .unwrap();
            entity_type_intern(
                &wtxn,
                TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Lab",
                Vec::new(),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let block = render_declared_entity_types_block(&rtxn).unwrap();

        // Every declared type appears as a `- brain:<Name>` bullet.
        assert!(block.contains("- brain:Volunteer\n"), "{block}");
        assert!(block.contains("- brain:Drug\n"), "{block}");
        assert!(block.contains("- brain:Lab\n"), "{block}");

        // Lexicographic order regardless of id allocation order.
        let drug = block.find("brain:Drug").unwrap();
        let org = block.find("brain:Lab").unwrap();
        let person = block.find("brain:Volunteer").unwrap();
        assert!(drug < org && org < person, "not sorted: {block}");
    }

    #[test]
    fn render_block_empty_when_no_types() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        // Touch the table so it exists, but intern nothing.
        {
            let wtxn = db.begin_write().unwrap();
            let _ = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        assert!(render_declared_entity_types_block(&rtxn)
            .unwrap()
            .is_empty());
    }

    // ── tenant isolation ────────────────────────────────────────────────

    const ACME: u32 = 7;
    const GLOBEX: u32 = 8;

    #[test]
    fn two_tenants_may_declare_the_same_type_name() {
        // The reported bug: entity types lived in one global name space.
        // Globex declaring `Builder` after Acme did either silently reused
        // Acme's definition or failed with `AlreadyExists` naming a type
        // Globex had never written.
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let acme_id =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![1], NOW).unwrap();
        let globex_id =
            entity_type_intern(&wtxn, TypeScope::base(GLOBEX), "Builder", vec![2, 2], NOW).unwrap();
        wtxn.commit().unwrap();

        assert_ne!(
            acme_id, globex_id,
            "same name in two tenants must be two rows"
        );

        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            entity_type_lookup(&wtxn, TypeScope::base(ACME), "Builder")
                .unwrap()
                .unwrap()
                .schema_blob,
            vec![1]
        );
        assert_eq!(
            entity_type_lookup(&wtxn, TypeScope::base(GLOBEX), "Builder")
                .unwrap()
                .unwrap()
                .schema_blob,
            vec![2, 2]
        );
    }

    #[test]
    fn re_declaring_your_own_type_identically_is_idempotent() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let first =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![1], NOW).unwrap();
        let again =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![1], NOW).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(
            first, again,
            "re-uploading an unchanged schema must not mint"
        );
    }

    #[test]
    fn redeclaring_your_own_type_differently_still_conflicts() {
        // Scoping must not weaken the guard WITHIN a tenant: changing a
        // type's definition under the same name is still a conflict the
        // operator has to resolve, just no longer one another tenant can
        // cause.
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![1], NOW).unwrap();
        let err =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![9], NOW).unwrap_err();
        assert!(
            matches!(err, EntityTypeOpError::AlreadyExists { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn builtins_are_visible_to_every_tenant() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let person =
            entity_type_intern(&wtxn, TypeScope::base(SYSTEM_NS), "Person", Vec::new(), NOW)
                .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        for ns in [ACME, GLOBEX] {
            assert_eq!(
                entity_type_lookup(&wtxn, TypeScope::base(ns), "Person")
                    .unwrap()
                    .unwrap()
                    .id(),
                person,
                "a tenant that declared nothing still sees the built-ins",
            );
        }
    }

    #[test]
    fn a_tenants_own_type_shadows_the_builtin_of_the_same_name() {
        // Own-namespace-first ordering. If the system namespace were
        // consulted first, declaring `Person` would appear to succeed and
        // then silently resolve to the built-in forever.
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let builtin =
            entity_type_intern(&wtxn, TypeScope::base(SYSTEM_NS), "Person", Vec::new(), NOW)
                .unwrap();
        let own =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Person", vec![42], NOW).unwrap();
        wtxn.commit().unwrap();
        assert_ne!(builtin, own);

        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            entity_type_lookup(&wtxn, TypeScope::base(ACME), "Person")
                .unwrap()
                .unwrap()
                .id(),
            own
        );
        assert_eq!(
            entity_type_lookup(&wtxn, TypeScope::base(GLOBEX), "Person")
                .unwrap()
                .unwrap()
                .id(),
            builtin
        );
    }

    /// Every page of `scope`'s listing from the first, `limit` at a time:
    /// the `(name, id)` rows and each page's length.
    fn type_pages(
        db: &redb::Database,
        scope: TypeScope,
        limit: usize,
    ) -> (Vec<(String, u32)>, Vec<usize>) {
        let rtxn = db.begin_read().unwrap();
        let (mut rows, mut lengths, mut after) = (Vec::new(), Vec::new(), None::<String>);
        loop {
            let (page, next) = entity_type_list_scoped(&rtxn, scope, after.as_deref(), limit, 4096)
                .unwrap()
                .into_parts();
            lengths.push(page.len());
            rows.extend(page.into_iter().map(|row| (row.name, row.entity_type_id)));
            match next {
                Some(name) => after = Some(name),
                None => return (rows, lengths),
            }
        }
    }

    #[test]
    fn type_pages_merge_the_chain_across_boundaries_narrowest_first() {
        let (_dir, db) = open_db();
        let builtin = |name| intern(&db, SYSTEM_NS, SPACE_BASE, name).raw();
        let (alpha_builtin, beta_builtin, gamma) =
            (builtin("Alpha"), builtin("Beta"), builtin("Gamma"));
        let beta = intern(&db, TENANT_ONE, SPACE_BASE, "Beta").raw();
        let delta = intern(&db, TENANT_ONE, SPACE_BASE, "Delta").raw();
        intern(&db, TENANT_ONE, SPACE_BASE, "Zeta");
        let alpha = intern(&db, TENANT_ONE, SPACE_A, "Alpha").raw();
        let epsilon = intern(&db, TENANT_ONE, SPACE_A, "Epsilon").raw();
        intern(&db, TENANT_ONE, SPACE_B, "Sibling");
        intern(&db, TENANT_TWO, SPACE_BASE, "Foreign");
        let wtxn = db.begin_write().unwrap();
        open_class_type_register(
            &wtxn,
            TypeScope::space(TENANT_ONE, SPACE_A),
            "Zeta",
            None,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let expected: Vec<(String, u32)> = [
            ("Alpha", alpha),
            ("Beta", beta),
            ("Delta", delta),
            ("Epsilon", epsilon),
            ("Gamma", gamma),
        ]
        .into_iter()
        .map(|(name, id)| (name.to_owned(), id))
        .collect();
        let (rows, lengths) = type_pages(&db, TypeScope::space(TENANT_ONE, SPACE_A), 2);
        assert_eq!(
            rows, expected,
            "each name once, as its narrowest row; an open class lists nothing"
        );
        assert_eq!(lengths, [2, 2, 1]);
        assert!(!rows
            .iter()
            .any(|(_, id)| [alpha_builtin, beta_builtin].contains(id)));
        let (whole, lengths) = type_pages(&db, TypeScope::space(TENANT_ONE, SPACE_A), 5);
        assert_eq!(
            (whole, lengths),
            (expected, vec![5, 0]),
            "Zeta follows the fifth name, so the full page still carries a cursor"
        );
    }

    #[test]
    fn a_type_page_reads_the_same_entries_at_any_registry_size() {
        for count in [10, 1000] {
            let (_dir, db) = open_db();
            let wtxn = db.begin_write().unwrap();
            for n in 0..count {
                let scope = TypeScope::base(if n % 2 == 0 { TENANT_ONE } else { SYSTEM_NS });
                entity_type_intern(&wtxn, scope, &format!("T{n:05}"), Vec::new(), NOW).unwrap();
            }
            wtxn.commit().unwrap();
            let rtxn = db.begin_read().unwrap();
            let scope = TypeScope::space(TENANT_ONE, SPACE_A);
            let first = entity_type_list_scoped(&rtxn, scope, None, 3, 4096).unwrap();
            assert_eq!(first.entries_visited(), 5, "{count} types held");
            let (_, next) = first.into_parts();
            let middle = entity_type_list_scoped(&rtxn, scope, next.as_deref(), 3, 4096).unwrap();
            assert_eq!(middle.entries_visited(), 5, "{count} types held");
        }
    }

    /// `scope`'s full listing as `(id, name, namespace)` rows.
    fn listed_rows(rtxn: &ReadTransaction, scope: TypeScope) -> Vec<(u32, String, u32)> {
        entity_type_list_scoped(rtxn, scope, None, usize::MAX, usize::MAX)
            .unwrap()
            .into_parts()
            .0
            .into_iter()
            .map(|row| (row.entity_type_id, row.name, row.namespace_id))
            .collect()
    }

    #[test]
    fn a_type_by_id_is_the_row_its_scope_lists_for_that_id() {
        let (_dir, db) = open_db();
        let builtin = |name| intern(&db, SYSTEM_NS, SPACE_BASE, name).raw();
        let (alpha_builtin, beta_builtin, gamma) =
            (builtin("Alpha"), builtin("Beta"), builtin("Gamma"));
        let beta = intern(&db, TENANT_ONE, SPACE_BASE, "Beta").raw();
        let delta_base = intern(&db, TENANT_ONE, SPACE_BASE, "Delta").raw();
        let zeta_base = intern(&db, TENANT_ONE, SPACE_BASE, "Zeta").raw();
        let alpha = intern(&db, TENANT_ONE, SPACE_A, "Alpha").raw();
        let delta_overlay = intern(&db, TENANT_ONE, SPACE_A, "Delta").raw();
        let sibling = intern(&db, TENANT_ONE, SPACE_B, "Sibling").raw();
        let foreign = intern(&db, TENANT_TWO, SPACE_BASE, "Foreign").raw();
        let dropped = intern(&db, TENANT_ONE, SPACE_BASE, "Dropped").raw();
        let wtxn = db.begin_write().unwrap();
        let zeta_class = open_class_type_register(
            &wtxn,
            TypeScope::space(TENANT_ONE, SPACE_A),
            "Zeta",
            None,
            NOW,
        )
        .unwrap()
        .raw();
        let loose =
            open_class_type_register(&wtxn, TypeScope::base(TENANT_ONE), "Loose", None, NOW)
                .unwrap()
                .raw();
        {
            let mut idx = wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE).unwrap();
            assert!(idx
                .remove(&(TENANT_ONE, SPACE_BASE, "Dropped"))
                .unwrap()
                .is_some());
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let scopes = [
            TypeScope::space(TENANT_ONE, SPACE_A),
            TypeScope::space(TENANT_ONE, SPACE_B),
            TypeScope::base(TENANT_ONE),
            TypeScope::base(TENANT_TWO),
            TypeScope::base(SYSTEM_NS),
        ];
        let ids = [
            alpha_builtin,
            beta_builtin,
            gamma,
            beta,
            delta_base,
            zeta_base,
            alpha,
            delta_overlay,
            sibling,
            foreign,
            dropped,
            zeta_class,
            loose,
            u32::MAX,
        ];
        for scope in scopes {
            let listed = listed_rows(&rtxn, scope);
            for id in ids {
                let by_id = entity_type_by_id_scoped(&rtxn, scope, id)
                    .unwrap()
                    .map(|row| (row.entity_type_id, row.name, row.namespace_id));
                let found = listed.iter().find(|row| row.0 == id).cloned();
                assert_eq!(
                    by_id,
                    found,
                    "id {id} in {:?}",
                    scope.chain().collect::<Vec<_>>()
                );
            }
        }

        let overlay = TypeScope::space(TENANT_ONE, SPACE_A);
        let resolves = |id| {
            entity_type_by_id_scoped(&rtxn, overlay, id)
                .unwrap()
                .is_some()
        };
        assert!(
            resolves(delta_overlay) && !resolves(delta_base),
            "the overlay shadows the base"
        );
        assert!(
            resolves(alpha) && !resolves(alpha_builtin),
            "the overlay shadows a built-in"
        );
        assert!(
            resolves(beta) && !resolves(beta_builtin),
            "the base shadows a built-in"
        );
        assert!(resolves(gamma), "an unshadowed built-in resolves");
        assert!(
            !resolves(zeta_base) && !resolves(zeta_class),
            "an overlay open class shadows the declared base row and names nothing"
        );
        assert!(!resolves(sibling) && !resolves(foreign) && !resolves(dropped) && !resolves(loose));
    }

    #[test]
    fn a_type_by_id_reads_the_same_entries_at_any_registry_size() {
        for count in [10, 1000] {
            let (_dir, db) = open_db();
            let wtxn = db.begin_write().unwrap();
            for n in 0..count {
                let scope = TypeScope::base(if n % 2 == 0 { TENANT_ONE } else { SYSTEM_NS });
                entity_type_intern(&wtxn, scope, &format!("T{n:05}"), Vec::new(), NOW).unwrap();
            }
            wtxn.commit().unwrap();
            let builtin = intern(&db, SYSTEM_NS, SPACE_BASE, "Last").raw();

            let rtxn = db.begin_read().unwrap();
            let types = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
            let idx = rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE).unwrap();
            let reads = std::cell::Cell::new(0);
            let found = scoped_row_by_id(
                TypeScope::space(TENANT_ONE, SPACE_A),
                builtin,
                |id| {
                    reads.set(reads.get() + 1);
                    Ok(types.get(&id)?.map(|g| g.value()))
                },
                |key| {
                    reads.set(reads.get() + 1);
                    Ok(idx.get(&key)?.map(|g| g.value()))
                },
            )
            .unwrap();
            assert_eq!(found.map(|row| row.entity_type_id), Some(builtin));
            assert_eq!(
                reads.get(),
                4,
                "one row and one binding per scope level, {count} types held"
            );
        }
    }

    /// A store that has registered no entity type resolves no name and lists
    /// no type. The scope index is created by the first registration, so a
    /// reader must treat its absence as an empty registry rather than refuse
    /// the read.
    #[test]
    fn an_unregistered_store_reads_empty_rather_than_failing() {
        let dir = tempfile::tempdir().unwrap();
        // The reader must not depend on tables being materialized.
        let db = redb::Database::create(dir.path().join("unseeded.redb")).unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(ACME), "Person").unwrap(),
            None,
        );
        let (types, next) = entity_type_list_scoped(&rtxn, TypeScope::base(ACME), None, 10, 10)
            .unwrap()
            .into_parts();
        assert!(types.is_empty() && next.is_none());
        assert!(entity_type_by_id_scoped(&rtxn, TypeScope::base(ACME), 1)
            .unwrap()
            .is_none());
    }

    #[test]
    fn read_txn_lookup_agrees_with_write_txn_lookup() {
        // The pre-flight classifier uses the rtxn variant; if the two
        // disagreed, an upload could pass pre-flight and then conflict.
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        entity_type_intern(&wtxn, TypeScope::base(SYSTEM_NS), "Person", Vec::new(), NOW).unwrap();
        let own =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Builder", vec![1], NOW).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(ACME), "Builder")
                .unwrap()
                .unwrap()
                .id(),
            own
        );
        assert!(
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(GLOBEX), "Builder")
                .unwrap()
                .is_none()
        );
        assert!(
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(GLOBEX), "Person")
                .unwrap()
                .is_some()
        );
    }

    /// A dropped entity type's identifier stays retired, so a row that still
    /// names it can never be reinterpreted as a different type.
    #[test]
    fn dropping_an_entity_type_retires_its_identifier() {
        let (_dir, db) = open_db();
        let wtxn = db.begin_write().unwrap();
        let alpha =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Alpha", Vec::new(), NOW).unwrap();
        let beta =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Beta", Vec::new(), NOW).unwrap();
        let gamma =
            entity_type_intern(&wtxn, TypeScope::base(ACME), "Gamma", Vec::new(), NOW).unwrap();
        assert!(alpha < beta && beta < gamma);
        wtxn.commit().unwrap();

        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
                assert!(t.remove(&gamma.raw()).unwrap().is_some());
            }
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE).unwrap();
                assert!(t.remove(&(ACME, SPACE_BASE, "Gamma")).unwrap().is_some());
            }
            wtxn.commit().unwrap();
        }

        let delta = {
            let wtxn = db.begin_write().unwrap();
            let id =
                entity_type_intern(&wtxn, TypeScope::base(ACME), "Delta", Vec::new(), NOW).unwrap();
            wtxn.commit().unwrap();
            id
        };
        assert!(delta > gamma);

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let live: Vec<(u32, String)> = t
            .iter()
            .unwrap()
            .map(|entry| {
                let (key, value) = entry.unwrap();
                (key.value(), value.value().name)
            })
            .collect();
        assert_eq!(
            live,
            vec![
                (alpha.raw(), "Alpha".to_string()),
                (beta.raw(), "Beta".to_string()),
                (delta.raw(), "Delta".to_string()),
            ]
        );
        assert_eq!(t.get(&delta.raw()).unwrap().unwrap().value().name, "Delta");
    }
}
