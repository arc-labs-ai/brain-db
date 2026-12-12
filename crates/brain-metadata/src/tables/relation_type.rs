//! `relation_types` table — user-declared relation types.
//!
//! `Cardinality` is encoded as `u8` per the discriminant in
//! `brain_core::Cardinality`. The row matches `brain_core::RelationType`:
//! namespace, name, cardinality, symmetric, from/to, schema_version,
//! description, created_at — plus `hierarchy_tier`, the declared policy this
//! row owns outright. A `relation_types_by_scope` index resolves
//! `(space, qname)` to a `RelationTypeId`.

use crate::impl_redb_rkyv_value;
use brain_core::RelationType;
use brain_core::{Cardinality, EntityTypeId, RelationTypeId, TrustTier};
use redb::TableDefinition;

/// `relation_types` table. Key is `RelationTypeId.raw()` (u32);
/// value is [`RelationTypeDefinition`].
pub const RELATION_TYPES_TABLE: TableDefinition<'static, u32, RelationTypeDefinition> =
    TableDefinition::new("relation_types");

/// `relation_type_id_high_water` — singleton `() -> u32` holding the highest
/// `RelationTypeId` ever issued in this store. The counterpart to
/// [`crate::tables::predicate::PREDICATE_ID_HIGH_WATER_TABLE`], and it exists
/// for the same reason: dropping a relation type removes its row, while an
/// edge or sidecar can still carry the number and silently change meaning if
/// that number is reissued to the next name interned.
/// A store written before the mark existed has no row. The allocator seeds
/// the mark from the highest id still witnessed anywhere in the store,
/// including typed edges and relation metadata that may carry a retired
/// relation-type id after its registry row is gone.
pub const RELATION_TYPE_ID_HIGH_WATER_TABLE: TableDefinition<'static, (), u32> =
    TableDefinition::new("relation_type_id_high_water");

/// `relation_types_by_scope` — secondary index for `(space, qname) →
/// RelationTypeId`. Key is the space the declaration belongs to paired with
/// the canonical `"namespace:name"`; value is the type id.
///
/// The qname already carries the namespace, so a relation type needs no
/// system-namespace rung — `brain:reports_to` is addressed as itself.
/// `space` separates applications: two applications inside a tenant can
/// mean different things by the same relation, and each keeps its own
/// row.
///
/// `SPACE_BASE` is the namespace-wide declaration, and a lookup consults the
/// caller's space before falling back to it, so a space that declares
/// nothing of its own inherits the namespace-wide row.
///
/// `space` leads the key so one space's declarations are a contiguous range
/// a space erase removes without traversing another space's.
pub const RELATION_TYPES_BY_SCOPE_TABLE: TableDefinition<'static, ([u8; 16], &str), u32> =
    TableDefinition::new("relation_types_by_scope");

/// A registered relation type. The `(namespace, name)` pair is
/// logically unique within a deployment; uniqueness is enforced by
/// [`RELATION_TYPES_BY_SCOPE_TABLE`] writes inside
/// `relation_type_intern`.
///
/// `from_entity_type_id` / `to_entity_type_id`: `0` means "any
/// entity type allowed", else the `EntityTypeId.raw()` of the
/// constrained type. Person seeds at `EntityTypeId(1)`, so `0` is safe
/// as a "no constraint" sentinel.
/// Origin of a registered relation type. Mirrors
/// [`crate::tables::predicate::SchemaOrigin`]: tracks
/// whether the row was authored by `SCHEMA_UPLOAD` (strict mode) or
/// interned on demand from an open-vocabulary RELATION_CREATE.
///
/// Implicit-from-write rows carry `cardinality = ManyToMany` because
/// the writer has no contract on duplicate cardinality — only a
/// schema declaration commits the deployment to OneToOne /
/// OneToMany / ManyToOne semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationTypeOrigin {
    SchemaDeclared { version: u32 },
    ImplicitFromWrite { first_seen_lsn: u64 },
}

impl RelationTypeOrigin {
    #[must_use]
    pub fn tag(self) -> u8 {
        match self {
            Self::SchemaDeclared { .. } => 0,
            Self::ImplicitFromWrite { .. } => 1,
        }
    }
    #[must_use]
    pub fn payload(self) -> u64 {
        match self {
            Self::SchemaDeclared { version } => u64::from(version),
            Self::ImplicitFromWrite { first_seen_lsn } => first_seen_lsn,
        }
    }
    #[must_use]
    pub fn decode(tag: u8, payload: u64) -> Self {
        match tag {
            1 => Self::ImplicitFromWrite {
                first_seen_lsn: payload,
            },
            _ => Self::SchemaDeclared {
                #[allow(clippy::cast_possible_truncation)]
                version: payload as u32,
            },
        }
    }
    #[must_use]
    pub fn is_schema_declared(self) -> bool {
        matches!(self, Self::SchemaDeclared { .. })
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct RelationTypeDefinition {
    pub relation_type_id: u32,
    pub namespace: String,
    pub name: String,
    pub cardinality: u8,
    pub is_symmetric: u8,
    pub from_entity_type_id: u32,
    pub to_entity_type_id: u32,
    pub schema_version: u32,
    pub description: String,
    pub created_at_unix_nanos: u64,
    pub origin_tag: u8,
    pub origin_payload: u64,
    /// The trust tier this type was declared a refinement hierarchy at, as
    /// [`encode_hierarchy_tier`] encodes it; `0` means the type is an ordinary
    /// edge and refines nothing.
    ///
    /// A hierarchy edge `A → B` means A is finer than B, and the refinement
    /// walk reads it. Only `Asserted` and `Curated` are ever stored: a
    /// hierarchy changes how truth resolves for every space in the namespace,
    /// so a lower-tier declaration is refused.
    ///
    /// Set by the schema-apply path via
    /// [`crate::schema::hierarchy::relation_type_set_hierarchy`], which also
    /// enforces that the flagged edge set is acyclic. It lives only on the
    /// persisted row, not on the projected `RelationType` value type.
    pub hierarchy_tier: u8,
}

impl RelationTypeDefinition {
    #[must_use]
    pub fn id(&self) -> RelationTypeId {
        RelationTypeId::from(self.relation_type_id)
    }

    /// The tier this type was declared a hierarchy at, or `None` when it is
    /// not a hierarchy.
    #[must_use]
    pub fn hierarchy_tier(&self) -> Option<TrustTier> {
        decode_hierarchy_tier(self.hierarchy_tier)
    }

    /// Whether the refinement walk reads this type's edges.
    #[must_use]
    pub fn is_hierarchy(&self) -> bool {
        self.hierarchy_tier().is_some()
    }

    #[must_use]
    pub fn cardinality(&self) -> Option<Cardinality> {
        Cardinality::from_u8(self.cardinality)
    }

    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric != 0
    }

    /// Build a redb row from the brain-core value type. Origin defaults
    /// to `SchemaDeclared` at the relation type's `schema_version` —
    /// `relation_type_intern_or_get` overrides with `ImplicitFromWrite`
    /// for open-vocabulary writes.
    #[must_use]
    pub fn from_relation_type(r: &RelationType, created_at_unix_nanos: u64) -> Self {
        let origin = RelationTypeOrigin::SchemaDeclared {
            version: r.schema_version,
        };
        Self::from_relation_type_with_origin(r, created_at_unix_nanos, origin)
    }

    #[must_use]
    pub fn from_relation_type_with_origin(
        r: &RelationType,
        created_at_unix_nanos: u64,
        origin: RelationTypeOrigin,
    ) -> Self {
        Self {
            relation_type_id: r.id.raw(),
            namespace: r.namespace.clone(),
            name: r.name.clone(),
            cardinality: r.cardinality.as_u8(),
            is_symmetric: u8::from(r.is_symmetric),
            from_entity_type_id: encode_entity_type_id(r.from_type),
            to_entity_type_id: encode_entity_type_id(r.to_type),
            schema_version: r.schema_version,
            description: r.description.clone(),
            created_at_unix_nanos,
            origin_tag: origin.tag(),
            origin_payload: origin.payload(),
            // A hierarchy is declared, never inherited: a freshly-built row is
            // not a hierarchy and the apply path stamps the declared tier,
            // which is also where the acyclicity check runs.
            hierarchy_tier: 0,
        }
    }

    #[must_use]
    pub fn origin(&self) -> RelationTypeOrigin {
        RelationTypeOrigin::decode(self.origin_tag, self.origin_payload)
    }

    /// Project to the brain-core value type. `created_at_unix_nanos`
    /// is intentionally dropped — it lives only in the persisted row.
    #[must_use]
    pub fn to_relation_type(&self) -> RelationType {
        RelationType {
            id: self.id(),
            namespace: self.namespace.clone(),
            name: self.name.clone(),
            cardinality: Cardinality::from_u8(self.cardinality).unwrap_or(Cardinality::ManyToMany),
            is_symmetric: self.is_symmetric != 0,
            from_type: decode_entity_type_id(self.from_entity_type_id),
            to_type: decode_entity_type_id(self.to_entity_type_id),
            schema_version: self.schema_version,
            description: self.description.clone(),
            hierarchy_tier: self.hierarchy_tier(),
        }
    }
}

/// `0 → None` (not a hierarchy) / else → the declared [`TrustTier`], encoded
/// as its discriminant plus one so `0` stays available as the sentinel.
/// Only `Asserted` and `Curated` are ever written; a stored byte naming a
/// lower tier decodes to `None`, so a row that somehow carries one refines
/// nothing rather than resolving truth at a tier the architecture forbids.
#[must_use]
pub fn decode_hierarchy_tier(b: u8) -> Option<TrustTier> {
    match b {
        3 => Some(TrustTier::Asserted),
        4 => Some(TrustTier::Curated),
        _ => None,
    }
}

/// Inverse of [`decode_hierarchy_tier`]. `None`, and any tier below
/// `Asserted`, encode as the `0` sentinel.
#[must_use]
pub fn encode_hierarchy_tier(t: Option<TrustTier>) -> u8 {
    match t {
        Some(TrustTier::Asserted) => 3,
        Some(TrustTier::Curated) => 4,
        Some(TrustTier::Reported | TrustTier::Observed) | None => 0,
    }
}

/// `0 → None / else → Some(EntityTypeId)`.
#[must_use]
pub fn decode_entity_type_id(raw: u32) -> Option<EntityTypeId> {
    if raw == 0 {
        None
    } else {
        Some(EntityTypeId::from(raw))
    }
}

/// Inverse of [`decode_entity_type_id`]. `EntityTypeId(0)` is a
/// reserved sentinel — Person is `EntityTypeId(1)`.
#[must_use]
pub fn encode_entity_type_id(t: Option<EntityTypeId>) -> u32 {
    t.map(|e| e.raw()).unwrap_or(0)
}

impl_redb_rkyv_value!(
    RelationTypeDefinition,
    "brain_metadata::RelationTypeDefinition"
);

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use crate::tables::scope::SPACE_BASE;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rt = RelationType {
            id: RelationTypeId::from(3),
            namespace: "acme".into(),
            name: "reports_to".into(),
            cardinality: Cardinality::ManyToOne,
            is_symmetric: false,
            from_type: Some(EntityTypeId(1)),
            to_type: Some(EntityTypeId(1)),
            schema_version: 1,
            description: "Reports-to chain".into(),
            hierarchy_tier: None,
        };
        let row = RelationTypeDefinition::from_relation_type(&rt, 1_700_000_000_000_000_000);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            t.insert(&row.relation_type_id, &row).unwrap();
            let mut q = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
            q.insert(&(SPACE_BASE, "acme:reports_to"), &row.relation_type_id)
                .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        let got = t.get(&row.relation_type_id).unwrap().unwrap().value();
        assert_eq!(got, row);
        assert_eq!(got.to_relation_type(), rt);
        assert_eq!(got.cardinality(), Some(Cardinality::ManyToOne));
        assert!(!got.is_symmetric());
        // A row built from the value type is never a hierarchy: the flag is
        // declared, and schema-apply stamps it afterwards.
        assert!(!got.is_hierarchy());

        let q = rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
        let at_base = q
            .get(&(SPACE_BASE, "acme:reports_to"))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(at_base, row.relation_type_id);
    }

    /// Only the two tiers §6a admits encode to a hierarchy. A lower tier, and
    /// a stored byte naming one, decode to "not a hierarchy" — so a row that
    /// somehow carries one refines nothing rather than resolving truth at a
    /// tier the architecture forbids.
    #[test]
    fn only_asserted_and_curated_encode_a_hierarchy() {
        assert_eq!(encode_hierarchy_tier(None), 0);
        assert_eq!(encode_hierarchy_tier(Some(TrustTier::Reported)), 0);
        assert_eq!(encode_hierarchy_tier(Some(TrustTier::Observed)), 0);
        assert_eq!(encode_hierarchy_tier(Some(TrustTier::Asserted)), 3);
        assert_eq!(encode_hierarchy_tier(Some(TrustTier::Curated)), 4);

        assert_eq!(decode_hierarchy_tier(0), None);
        assert_eq!(decode_hierarchy_tier(1), None);
        assert_eq!(decode_hierarchy_tier(2), None);
        assert_eq!(decode_hierarchy_tier(3), Some(TrustTier::Asserted));
        assert_eq!(decode_hierarchy_tier(4), Some(TrustTier::Curated));
        assert_eq!(decode_hierarchy_tier(99), None);
    }

    /// The declared tier survives the rkyv round trip, and the accessor reads
    /// it back as a tier rather than as a bare bit.
    #[test]
    fn hierarchy_tier_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rt = RelationType {
            id: RelationTypeId::from(5),
            namespace: "acme".into(),
            name: "within".into(),
            cardinality: Cardinality::ManyToOne,
            is_symmetric: false,
            from_type: None,
            to_type: None,
            schema_version: 1,
            description: String::new(),
            hierarchy_tier: None,
        };
        let mut row = RelationTypeDefinition::from_relation_type(&rt, 1);
        row.hierarchy_tier = encode_hierarchy_tier(Some(TrustTier::Curated));

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            t.insert(&row.relation_type_id, &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
        let got = t.get(&5u32).unwrap().unwrap().value();
        assert!(got.is_hierarchy());
        assert_eq!(got.hierarchy_tier(), Some(TrustTier::Curated));
        // The projection CARRIES the declaration. It must: the intern path
        // rebuilds a row from the value type on a re-stamp, so a projection
        // that dropped the flag would silently clear a declared hierarchy and
        // turn every refinement in that space back into a contradiction.
        assert_eq!(
            got.to_relation_type().hierarchy_tier,
            Some(TrustTier::Curated)
        );
        assert_eq!(
            got.to_relation_type(),
            RelationType {
                hierarchy_tier: Some(TrustTier::Curated),
                ..rt
            }
        );
    }

    #[test]
    fn entity_type_id_sentinel_round_trip() {
        assert_eq!(decode_entity_type_id(0), None);
        assert_eq!(decode_entity_type_id(1), Some(EntityTypeId(1)));
        assert_eq!(decode_entity_type_id(42), Some(EntityTypeId(42)));

        assert_eq!(encode_entity_type_id(None), 0);
        assert_eq!(encode_entity_type_id(Some(EntityTypeId(1))), 1);
        assert_eq!(encode_entity_type_id(Some(EntityTypeId(42))), 42);
    }
}
