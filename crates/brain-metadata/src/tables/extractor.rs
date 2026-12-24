//! `extractors` table — interned extractor registry.
//!
//! Row follows the canonical pattern (namespace + name + qname index)
//! matching [`crate::tables::predicate::PredicateDefinition`] /
//! [`crate::tables::relation_type::RelationTypeDefinition`].

use crate::impl_redb_rkyv_value;
use brain_core::{ExtractorId, ExtractorKind};
use redb::TableDefinition;

/// `extractors` table. Key is `ExtractorId.raw()` (u32); value is
/// [`ExtractorDefinition`].
pub const EXTRACTORS_TABLE: TableDefinition<'static, u32, ExtractorDefinition> =
    TableDefinition::new("extractors");

/// `extractor_id_high_water` — singleton `() -> u32` holding the highest
/// `ExtractorId` ever issued in this store.
///
/// Singleton convention: `()` key with `t.get(&())` / `t.insert(&(), &value)`,
/// matching [`crate::tables::next_lsn::NEXT_LSN_TABLE`].
///
/// Extractor ids are allocated from this mark rather than from the highest
/// key present in [`EXTRACTORS_TABLE`]. A schema replace drops every
/// extractor the scope declared, so a scan of live rows would hand a freed
/// id to the next extractor registered, and every audit row still carrying
/// that number would start crediting its extractions to a different
/// extractor. The mark only ever rises, so a freed id stays retired.
///
/// The mark is a singleton because [`EXTRACTORS_TABLE`] is keyed on the bare
/// id: one id space is shared by every namespace and space in the store.
///
/// If the store has no mark, the allocator seeds it from the higher of
/// the highest live extractor id and the highest id still credited by
/// [`EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE`](crate::tables::audit::EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE). Numbering continues above every
/// id to which an extraction is attributed.
pub const EXTRACTOR_ID_HIGH_WATER_TABLE: TableDefinition<'static, (), u32> =
    TableDefinition::new("extractor_id_high_water");

/// `extractors_by_scope` — secondary index for `(space, "namespace:name")
/// → ExtractorId`.
///
/// An extractor is a rule about how text becomes structure, and two
/// applications inside one tenant can want different rules under the same
/// name: a support product's `person_mentions` is not a billing product's.
/// `space` is the dimension that lets each declare its own; the all-zero
/// [`crate::tables::scope::SPACE_BASE`] is the tenant-wide declaration every
/// space falls back to.
///
/// Keyed by space first so one space's declarations are a contiguous range
/// a space erase removes without traversing another space's.
pub const EXTRACTORS_BY_SCOPE_TABLE: TableDefinition<'static, ([u8; 16], &str), u32> =
    TableDefinition::new("extractors_by_scope");

/// A registered extractor. `(namespace, name)` is unique within a
/// deployment; uniqueness is enforced by
/// [`EXTRACTORS_BY_SCOPE_TABLE`] writes inside `extractor_intern`.
///
/// `kind`: `0` pattern, `1` classifier, `2` llm — matches
/// [`brain_core::ExtractorKind::as_u8`].
///
/// `definition_blob`: `serde_json::to_vec(&ExtractorDef)` where
/// `ExtractorDef` is the schema-DSL AST. Opaque to brain-metadata;
/// brain-extractors decodes it when materialising the runtime
/// extractor at MetadataDb::open / `SCHEMA_UPLOAD` time.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ExtractorDefinition {
    pub extractor_id: u32,
    pub namespace: String,
    pub name: String,
    pub kind: u8,
    pub schema_version: u32,
    pub definition_blob: Vec<u8>,
    pub created_at_unix_nanos: u64,
}

impl ExtractorDefinition {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: ExtractorId,
        namespace: String,
        name: String,
        kind: ExtractorKind,
        schema_version: u32,
        definition_blob: Vec<u8>,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            extractor_id: id.raw(),
            namespace,
            name,
            kind: kind.as_u8(),
            schema_version,
            definition_blob,
            created_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn id(&self) -> ExtractorId {
        ExtractorId::from(self.extractor_id)
    }

    #[must_use]
    pub fn kind(&self) -> Option<ExtractorKind> {
        ExtractorKind::from_u8(self.kind)
    }

    /// Canonical `"namespace:name"` qname.
    #[must_use]
    pub fn qname(&self) -> String {
        format!("{}:{}", self.namespace, self.name)
    }
}

impl_redb_rkyv_value!(ExtractorDefinition, "brain_metadata::ExtractorDefinition");

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    #[test]
    fn extractor_definition_round_trips_through_redb_preserving_fields() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let ex = ExtractorDefinition::new(
            ExtractorId::from(11),
            "acme".into(),
            "person_mentions".into(),
            ExtractorKind::Pattern,
            1,
            vec![1, 2, 3, 4],
            1_700_000_000_000_000_000,
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(EXTRACTORS_TABLE).unwrap();
            t.insert(&ex.extractor_id, &ex).unwrap();
        }
        {
            let mut t = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE).unwrap();
            t.insert(
                &(crate::tables::scope::SPACE_BASE, ex.qname().as_str()),
                &ex.extractor_id,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(EXTRACTORS_TABLE).unwrap();
        let got = t.get(&ex.extractor_id).unwrap().unwrap().value();
        assert_eq!(got, ex);
        assert_eq!(got.kind(), Some(ExtractorKind::Pattern));
        assert_eq!(got.qname(), "acme:person_mentions");

        let idx = rtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE).unwrap();
        let id_from_idx = idx
            .get(&(crate::tables::scope::SPACE_BASE, "acme:person_mentions"))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(id_from_idx, ex.extractor_id);
    }
}
