//! `namespaces` table — the interned tenant (company) registry.
//!
//! A namespace is the company-level data boundary. Every memory,
//! entity, statement, and relation is owned by exactly one namespace;
//! the interned [`brain_core::NamespaceId`] is what gets stamped onto
//! rows and folded into secondary-index keys so one tenant's data is a
//! contiguous, never-cross-scanned keyspace.
//!
//! Two tables, mirroring the predicate registry's qname pattern:
//! - [`NAMESPACES_TABLE`]: `id → NamespaceDefinition` (the record).
//! - [`NAMESPACE_BY_NAME_TABLE`]: `name → id` (the reverse lookup hit
//!   once per connection at AUTH).
//!
//! The reserved system namespace `brain` is seeded at id
//! [`brain_core::NamespaceId::SYSTEM`] (`0`); user namespaces are
//! interned starting at `1`.

use crate::impl_redb_rkyv_value;
use brain_core::NamespaceId;
use redb::TableDefinition;

pub const NAMESPACES_TABLE: TableDefinition<'static, u32, NamespaceDefinition> =
    TableDefinition::new("namespaces");

pub const NAMESPACE_BY_NAME_TABLE: TableDefinition<'static, &'static str, u32> =
    TableDefinition::new("namespace_by_name");

/// Identifies the embedder and vector width a namespace's vectors belong to.
/// Vectors written under one space cannot be compared against vectors written
/// under another space.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct VectorSpaceRef {
    /// The recorded name of the vector space, read back verbatim.
    pub identity: String,
    /// The width of vectors in the vector space.
    pub lanes: u32,
}

/// The complete persisted definition of an interned namespace, including its
/// vector space.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct NamespaceDefinition {
    pub namespace_id: u32,
    pub name: String,
    pub created_at_unix_nanos: u64,
    /// The vector space to which this namespace's vectors belong. `None`
    /// guarantees the namespace holds no vectors yet: a namespace is interned
    /// at AUTH, ahead of any embedder binding.
    pub vector_space: Option<VectorSpaceRef>,
}

impl NamespaceDefinition {
    /// Creates a freshly interned namespace without a bound vector space.
    #[must_use]
    pub fn new(id: NamespaceId, name: String, created_at_unix_nanos: u64) -> Self {
        Self {
            namespace_id: id.raw(),
            name,
            created_at_unix_nanos,
            vector_space: None,
        }
    }

    #[must_use]
    pub fn id(&self) -> NamespaceId {
        NamespaceId::from(self.namespace_id)
    }
}

impl_redb_rkyv_value!(NamespaceDefinition, "brain_metadata::NamespaceDefinition");

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let mut ns = NamespaceDefinition::new(NamespaceId::from(1), "acme".into(), 1_700_000_000);
        ns.vector_space = Some(VectorSpaceRef {
            identity: "openai:model:384".into(),
            lanes: 384,
        });

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(NAMESPACES_TABLE).unwrap();
            t.insert(&ns.namespace_id, &ns).unwrap();
            let mut by_name = wtxn.open_table(NAMESPACE_BY_NAME_TABLE).unwrap();
            by_name.insert(ns.name.as_str(), &ns.namespace_id).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(NAMESPACES_TABLE).unwrap();
        let got = t.get(&ns.namespace_id).unwrap().unwrap().value();
        assert_eq!(got, ns);
        assert_eq!(got.id(), NamespaceId::from(1));
        let by_name = rtxn.open_table(NAMESPACE_BY_NAME_TABLE).unwrap();
        assert_eq!(by_name.get("acme").unwrap().unwrap().value(), 1);
    }

    /// A namespace row records identity, provenance and the vector-space
    /// binding, and nothing else: serving and residency state belongs to the
    /// space. The exhaustive pattern is the guard — a further field stops this
    /// compiling.
    #[test]
    fn namespace_row_carries_identity_provenance_and_vector_space_only() {
        let NamespaceDefinition {
            namespace_id,
            name,
            created_at_unix_nanos,
            vector_space,
        } = NamespaceDefinition::new(NamespaceId::from(4), "acme".into(), 77);

        assert_eq!(namespace_id, 4);
        assert_eq!(name, "acme");
        assert_eq!(created_at_unix_nanos, 77);
        assert_eq!(vector_space, None);
    }
}
