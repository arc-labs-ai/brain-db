//! Typed CRUD + interning over the namespace (tenant) registry.
//!
//! A namespace is the company-level data boundary. Interning maps the
//! human namespace name (`acme`) to a compact [`NamespaceId`] that gets
//! stamped onto every owned row and folded into secondary-index keys.
//! The reserved `brain` system namespace is seeded at
//! [`NamespaceId::SYSTEM`] (`0`); user namespaces start at `1`.
//!
//! Mirrors the predicate registry: a forward record table keyed by id
//! and a `name → id` reverse index for the once-per-connection AUTH-time
//! lookup.

use brain_core::NamespaceId;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;

/// Longest namespace name this engine accepts, in bytes.
pub const NAMESPACE_NAME_MAX_LEN: usize = 64;

/// Why a namespace name was refused.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidNamespaceName {
    #[error("a namespace name must not be empty")]
    Empty,
    #[error("a namespace name may be at most {NAMESPACE_NAME_MAX_LEN} bytes")]
    TooLong,
    #[error("a namespace name must match [a-z0-9][a-z0-9_-]*")]
    Shape,
}

/// Admit `name` as a namespace.
///
/// A namespace name addresses nothing on disk — a namespace's directory is
/// named by its storage uuid, so two names a filesystem would fold together
/// still occupy two directories. What the set protects is every other surface
/// the name crosses: it rides in request headers and in an `act_as` selector,
/// where a non-ASCII or empty name cannot be expressed, and a tenant reads it
/// back in identifiers it must be able to type. Nothing here rewrites a name
/// to fit, because a rewrite that mapped two tenants onto one name would
/// merge their scopes.
///
/// # Errors
/// [`InvalidNamespaceName`] naming which rule the candidate broke.
pub fn validate_namespace_name(name: &str) -> Result<(), InvalidNamespaceName> {
    if name.is_empty() {
        return Err(InvalidNamespaceName::Empty);
    }
    if name.len() > NAMESPACE_NAME_MAX_LEN {
        return Err(InvalidNamespaceName::TooLong);
    }
    let mut chars = name.chars();
    let first = chars.next().expect("non-empty");
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return Err(InvalidNamespaceName::Shape);
    }
    if chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') {
        Ok(())
    } else {
        Err(InvalidNamespaceName::Shape)
    }
}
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
/// `Ok(None)` if the namespace has never been interned.
pub fn namespace_lookup_by_name(
    rtxn: &ReadTransaction,
    name: &str,
) -> Result<Option<NamespaceId>, NamespaceOpError> {
    let t = rtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let hit = t.get(name)?;
    Ok(hit.map(|v| NamespaceId::from(v.value())))
}

/// Write-transaction counterpart to [`namespace_lookup_by_name`].
pub fn namespace_lookup_by_name_wtxn(
    wtxn: &WriteTransaction,
    name: &str,
) -> Result<Option<NamespaceId>, NamespaceOpError> {
    let t = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let hit = t.get(name)?;
    Ok(hit.map(|v| NamespaceId::from(v.value())))
}

/// Resolve a namespace id back to its name (e.g. for capability
/// listing or diagnostics). `Ok(None)` if the id is unknown.
pub fn namespace_name(
    rtxn: &ReadTransaction,
    id: NamespaceId,
) -> Result<Option<String>, NamespaceOpError> {
    let t = rtxn.open_table(NAMESPACES_TABLE)?;
    let hit = t.get(&id.raw())?;
    Ok(hit.map(|v| v.value().name))
}

/// Write-transaction counterpart to [`namespace_name`].
pub fn namespace_name_wtxn(
    wtxn: &WriteTransaction,
    id: NamespaceId,
) -> Result<Option<String>, NamespaceOpError> {
    let t = wtxn.open_table(NAMESPACES_TABLE)?;
    let hit = t.get(&id.raw())?;
    Ok(hit.map(|v| v.value().name))
}

/// Intern a namespace by name, returning its stable id. Idempotent: a
/// name already present returns its existing id. The reserved `brain`
/// system namespace always resolves to [`NamespaceId::SYSTEM`]. User
/// namespaces receive a persisted, monotonically increasing id, so the first
/// user namespace gets id `1` (system `brain` holds `0`).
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

fn namespace_next_id(wtxn: &WriteTransaction) -> Result<u32, NamespaceOpError> {
    let next = next_u32(
        wtxn,
        NAMESPACE_ID_CURSOR_TABLE,
        |wtxn| -> Result<u32, NamespaceOpError> {
            Ok(wtxn
                .open_table(NAMESPACES_TABLE)?
                .last()?
                .map(|(key, _)| key.value())
                .unwrap_or(0))
        },
    )?;
    Ok(next.expect("NamespaceId space exhausted"))
}

/// Seed the reserved `brain` system namespace at id `0`. Idempotent —
/// a no-op once the row exists. Called during system-schema bootstrap so
/// every shard has the system namespace present from byte zero.
pub fn seed_system_namespace(
    wtxn: &WriteTransaction,
    now_unix_nanos: u64,
) -> Result<(), NamespaceOpError> {
    if namespace_lookup_by_name_wtxn(wtxn, SYSTEM_SCHEMA_NAMESPACE)?.is_some() {
        return Ok(());
    }
    write_namespace_row(
        wtxn,
        NamespaceId::SYSTEM,
        SYSTEM_SCHEMA_NAMESPACE,
        now_unix_nanos,
    )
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
    fn system_namespace_seeds_at_zero_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        let wtxn = db.begin_write().unwrap();
        seed_system_namespace(&wtxn, 1).unwrap();
        seed_system_namespace(&wtxn, 2).unwrap(); // second call no-ops
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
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
        seed_system_namespace(&wtxn, 1).unwrap();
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
