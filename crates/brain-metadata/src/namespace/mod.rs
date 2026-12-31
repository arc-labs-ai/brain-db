//! Typed CRUD + interning over the namespace (tenant) registry.
//!
//! A namespace is the company-level data boundary. Interning maps the
//! human namespace name (`acme`) to a compact [`NamespaceId`] that gets
//! stamped onto every owned row and folded into secondary-index keys.
//! The reserved `brain` system namespace is [`NamespaceId::SYSTEM`] (`0`) by
//! definition and has no registry row, so no shard holds a store or a catalog
//! entry for it; user namespaces start at `1`.
//!
//! Mirrors the predicate registry: a forward record table keyed by id
//! and a `name → id` reverse index for the once-per-connection AUTH-time
//! lookup.

use brain_core::NamespaceId;
pub use brain_core::{
    validate_namespace_name, InvalidNamespaceName, NamespaceName, NAMESPACE_NAME_MAX_LEN,
};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::id_cursor::{next_u32, NAMESPACE_ID_CURSOR_TABLE};
use crate::tables::namespace::{
    NamespaceDefinition, VectorSpaceRef, NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE,
};

#[derive(thiserror::Error, Debug)]
pub enum NamespaceOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    /// Refuses an operation that names a namespace id with no persisted row.
    #[error("unknown namespace id: {id:?}")]
    UnknownNamespace { id: NamespaceId },

    /// Refuses binding a namespace to a different vector space after vectors
    /// are already associated with its existing space.
    #[error(
        "namespace vector space already bound to {existing_identity:?}, cannot bind {requested_identity:?}"
    )]
    VectorSpaceAlreadyBound {
        existing_identity: String,
        requested_identity: String,
    },

    /// Refuses recording a namespace whose id or name this store already
    /// binds to a different name or id.
    #[error("namespace {name:?} cannot take id {id:?}: the store binds it otherwise")]
    BindingConflict { id: NamespaceId, name: String },

    /// Refuses interning a new name once the allocation mark holds the
    /// largest namespace id, so no id is ever reissued or wrapped.
    #[error("namespace id space exhausted")]
    IdSpaceExhausted,

    /// Refuses allocating or recording a namespace id in a store that binds
    /// a user namespace but holds no id mark: the mark is written with the
    /// first binding, so its absence there means it was lost, and allocating
    /// could reissue a bound id.
    #[error("the namespace id mark is missing from a store that binds namespaces")]
    IdMarkLost,
}

/// Reads the complete persisted namespace definition for `id`.
///
/// Returns `None` when the id is unknown and refuses no valid namespace read.
pub fn namespace_row(
    rtxn: &ReadTransaction,
    id: NamespaceId,
) -> Result<Option<NamespaceDefinition>, NamespaceOpError> {
    let t = rtxn.open_table(NAMESPACES_TABLE)?;
    let hit = t.get(&id.raw())?;
    Ok(hit.map(|v| v.value()))
}

/// Binds a namespace to one vector space and persists the binding.
///
/// An equal rebind succeeds unchanged. A different space is refused because
/// vectors already written under the existing space cannot move. An unknown
/// namespace id is also refused.
pub fn namespace_bind_vector_space(
    wtxn: &WriteTransaction,
    id: NamespaceId,
    space: VectorSpaceRef,
) -> Result<(), NamespaceOpError> {
    let mut row = wtxn
        .open_table(NAMESPACES_TABLE)?
        .get(&id.raw())?
        .map(|v| v.value())
        .ok_or(NamespaceOpError::UnknownNamespace { id })?;
    match &row.vector_space {
        None => row.vector_space = Some(space),
        Some(existing) if existing == &space => return Ok(()),
        Some(existing) => {
            return Err(NamespaceOpError::VectorSpaceAlreadyBound {
                existing_identity: existing.identity.clone(),
                requested_identity: space.identity,
            });
        }
    }
    let mut t = wtxn.open_table(NAMESPACES_TABLE)?;
    t.insert(&row.namespace_id, &row)?;
    Ok(())
}

/// Resolve a namespace name to its id within a read transaction.
/// `Ok(None)` if the namespace has never been interned. The reserved `brain`
/// name always resolves to [`NamespaceId::SYSTEM`].
pub fn namespace_lookup_by_name(
    rtxn: &ReadTransaction,
    name: &str,
) -> Result<Option<NamespaceId>, NamespaceOpError> {
    if name == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(Some(NamespaceId::SYSTEM));
    }
    let t = rtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let hit = t.get(name)?;
    Ok(hit.map(|v| NamespaceId::from(v.value())))
}

/// Write-transaction counterpart to [`namespace_lookup_by_name`].
pub fn namespace_lookup_by_name_wtxn(
    wtxn: &WriteTransaction,
    name: &str,
) -> Result<Option<NamespaceId>, NamespaceOpError> {
    if name == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(Some(NamespaceId::SYSTEM));
    }
    let t = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let hit = t.get(name)?;
    Ok(hit.map(|v| NamespaceId::from(v.value())))
}

/// Resolve a namespace id back to its name (e.g. for capability
/// listing or diagnostics). `Ok(None)` if the id is unknown.
/// [`NamespaceId::SYSTEM`] is always the reserved `brain`.
pub fn namespace_name(
    rtxn: &ReadTransaction,
    id: NamespaceId,
) -> Result<Option<String>, NamespaceOpError> {
    if id.is_system() {
        return Ok(Some(SYSTEM_SCHEMA_NAMESPACE.to_string()));
    }
    let t = rtxn.open_table(NAMESPACES_TABLE)?;
    let hit = t.get(&id.raw())?;
    Ok(hit.map(|v| v.value().name))
}

/// Write-transaction counterpart to [`namespace_name`].
pub fn namespace_name_wtxn(
    wtxn: &WriteTransaction,
    id: NamespaceId,
) -> Result<Option<String>, NamespaceOpError> {
    if id.is_system() {
        return Ok(Some(SYSTEM_SCHEMA_NAMESPACE.to_string()));
    }
    let t = wtxn.open_table(NAMESPACES_TABLE)?;
    let hit = t.get(&id.raw())?;
    Ok(hit.map(|v| v.value().name))
}

/// Intern a namespace by name, returning its stable id. Idempotent: a
/// name already present returns its existing id. The reserved `brain`
/// system namespace always resolves to [`NamespaceId::SYSTEM`] and is never
/// written. User namespaces receive a persisted, monotonically increasing id,
/// so the first user namespace gets id `1` (system `brain` is `0`).
pub fn namespace_intern_or_get(
    wtxn: &WriteTransaction,
    name: &str,
    now_unix_nanos: u64,
) -> Result<NamespaceId, NamespaceOpError> {
    if name == SYSTEM_SCHEMA_NAMESPACE {
        return Ok(NamespaceId::SYSTEM);
    }
    if let Some(existing) = namespace_lookup_by_name_wtxn(wtxn, name)? {
        return Ok(existing);
    }

    let next_id_raw = namespace_next_id(wtxn)?;

    write_namespace_row(wtxn, NamespaceId::from(next_id_raw), name, now_unix_nanos)?;
    Ok(NamespaceId::from(next_id_raw))
}

/// Record that `id` names `name` in this store, under the id the deployment
/// allocated. Idempotent for the same binding. Refuses an id or a name the
/// store already binds otherwise and refuses new bindings under the reserved
/// system namespace id. A recorded user id raises the allocation cursor in
/// the same transaction if it exceeds the current mark.
pub fn namespace_record(
    wtxn: &WriteTransaction,
    id: NamespaceId,
    name: &str,
    now_unix_nanos: u64,
) -> Result<(), NamespaceOpError> {
    let by_name = namespace_lookup_by_name_wtxn(wtxn, name)?;
    let by_id = namespace_name_wtxn(wtxn, id)?;
    match (by_name, by_id) {
        (Some(bound), Some(bound_name)) if bound == id && bound_name == name => {
            if id.is_system() {
                return Ok(());
            }
        }
        (None, None) if !id.is_system() => write_namespace_row(wtxn, id, name, now_unix_nanos)?,
        _ => {
            return Err(NamespaceOpError::BindingConflict {
                id,
                name: name.to_owned(),
            });
        }
    }
    let mut cursor = wtxn.open_table(NAMESPACE_ID_CURSOR_TABLE)?;
    let stored = cursor.get(&())?.map(|value| value.value());
    let mark = match stored {
        Some(mark) => mark,
        None => unmarked_namespace_floor(wtxn, Some(id))?,
    };
    let high_water = mark.max(id.raw());
    if stored != Some(high_water) {
        cursor.insert(&(), &high_water)?;
    }
    Ok(())
}

fn namespace_next_id(wtxn: &WriteTransaction) -> Result<u32, NamespaceOpError> {
    next_u32(wtxn, NAMESPACE_ID_CURSOR_TABLE, |wtxn| {
        unmarked_namespace_floor(wtxn, None)
    })?
    .ok_or(NamespaceOpError::IdSpaceExhausted)
}

/// The mark of a store with no namespace id mark: such a store binds no user
/// namespace, so numbering starts at the bottom. `recording` is a binding
/// this transaction just wrote, which is the store's first. Any other user
/// binding means the mark was lost, which is refused.
fn unmarked_namespace_floor(
    wtxn: &WriteTransaction,
    recording: Option<NamespaceId>,
) -> Result<u32, NamespaceOpError> {
    let bindings = wtxn.open_table(NAMESPACES_TABLE)?;
    for entry in bindings.iter()? {
        let id = NamespaceId::from(entry?.0.value());
        if !id.is_system() && Some(id) != recording {
            return Err(NamespaceOpError::IdMarkLost);
        }
    }
    Ok(0)
}

fn write_namespace_row(
    wtxn: &WriteTransaction,
    id: NamespaceId,
    name: &str,
    now_unix_nanos: u64,
) -> Result<(), NamespaceOpError> {
    let row = NamespaceDefinition::new(id, name.to_string(), now_unix_nanos);
    {
        let mut t = wtxn.open_table(NAMESPACES_TABLE)?;
        t.insert(&row.namespace_id, &row)?;
    }
    {
        let mut by_name = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
        by_name.insert(name, &row.namespace_id)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;

    #[test]
    fn system_namespace_resolves_at_zero_without_a_registry_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert_eq!(
            namespace_intern_or_get(&wtxn, "brain", 1).unwrap(),
            NamespaceId::SYSTEM
        );
        assert_eq!(
            namespace_lookup_by_name_wtxn(&wtxn, "brain").unwrap(),
            Some(NamespaceId::SYSTEM)
        );
        assert_eq!(
            namespace_name_wtxn(&wtxn, NamespaceId::SYSTEM)
                .unwrap()
                .as_deref(),
            Some("brain")
        );
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(namespace_row(&rtxn, NamespaceId::SYSTEM).unwrap(), None);
        assert_eq!(
            redb::ReadableTableMetadata::len(&rtxn.open_table(NAMESPACE_BY_NAME_TABLE).unwrap())
                .unwrap(),
            0,
            "the reserved namespace writes no registry row"
        );
        assert_eq!(
            namespace_lookup_by_name(&rtxn, "brain").unwrap(),
            Some(NamespaceId::SYSTEM)
        );
        assert_eq!(
            namespace_name(&rtxn, NamespaceId::SYSTEM)
                .unwrap()
                .as_deref(),
            Some("brain")
        );
    }

    #[test]
    fn intern_allocates_from_one_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        let acme = namespace_intern_or_get(&wtxn, "acme", 1).unwrap();
        let globex = namespace_intern_or_get(&wtxn, "globex", 1).unwrap();
        let acme_again = namespace_intern_or_get(&wtxn, "acme", 1).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(acme, NamespaceId::from(1));
        assert_eq!(globex, NamespaceId::from(2));
        assert_eq!(acme_again, acme, "intern is idempotent on name");
        assert!(!acme.is_system());
    }

    #[test]
    fn brain_name_always_resolves_to_system_even_via_intern() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        let id = namespace_intern_or_get(&wtxn, "brain", 1).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id, NamespaceId::SYSTEM);
    }

    #[test]
    fn vector_space_binding_is_idempotent_and_immutable_after_binding() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let space = VectorSpaceRef {
            identity: "openai:model:384".into(),
            lanes: 384,
        };
        let different = VectorSpaceRef {
            identity: "openai:other:768".into(),
            lanes: 768,
        };

        let id = {
            let wtxn = db.begin_write().unwrap();
            let id = namespace_intern_or_get(&wtxn, "acme", 1).unwrap();
            namespace_bind_vector_space(&wtxn, id, space.clone()).unwrap();
            namespace_bind_vector_space(&wtxn, id, space.clone()).unwrap();
            let error = namespace_bind_vector_space(&wtxn, id, different).unwrap_err();
            assert!(matches!(
                error,
                NamespaceOpError::VectorSpaceAlreadyBound {
                    existing_identity,
                    requested_identity,
                } if existing_identity == "openai:model:384"
                    && requested_identity == "openai:other:768"
            ));
            wtxn.commit().unwrap();
            id
        };

        let rtxn = db.begin_read().unwrap();
        let row = namespace_row(&rtxn, id).unwrap().unwrap();
        assert_eq!(row.vector_space, Some(space));
    }

    #[test]
    fn namespace_row_returns_none_for_unknown_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();

        assert_eq!(namespace_row(&rtxn, NamespaceId::from(999)).unwrap(), None);
    }
}
