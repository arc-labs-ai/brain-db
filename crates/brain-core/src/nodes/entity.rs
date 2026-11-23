//! `Entity` value type — the brain-core public API for a typed-graph
//! entity.
//!
//! Mirrors the substrate's [`crate::Memory`] / `brain_metadata::tables::memory`
//! split: `Entity` is the high-level value type (no I/O, no rkyv); the
//! redb row lives in `brain-metadata::tables::nodes::entity::EntityMetadata`.
//! Conversion at the boundary is via `From` impls defined on the
//! brain-metadata side.

use serde::{Deserialize, Serialize};

use crate::ids::{EntityId, EntityTypeId};

// ---------------------------------------------------------------------------
// EntityAttributes — opaque-blob newtype.
// ---------------------------------------------------------------------------

/// Free-form per-entity key/value attribute bag.
///
/// An opaque `Vec<u8>`: the substrate stores the caller's bytes verbatim
/// and interprets none of them. A schema's declared attributes are
/// advisory — nothing here validates the blob against them. Capped at
/// [`Self::MAX_BYTES`].
#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct EntityAttributes(pub Vec<u8>);

impl EntityAttributes {
    /// Maximum bytes in the opaque per-entity attribute bag. Sixty-four KiB
    /// bounds a free-form entity payload while leaving the larger opaque WAL
    /// record and response-frame ceilings for the surrounding entity.
    pub const MAX_BYTES: usize = 64 * 1024;

    /// An empty attribute bag.
    #[must_use]
    pub const fn empty() -> Self {
        Self(Vec::new())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Consume the wrapper and return the inner blob.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }

    /// Borrow the inner blob.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for EntityAttributes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl From<EntityAttributes> for Vec<u8> {
    fn from(a: EntityAttributes) -> Self {
        a.0
    }
}

// ---------------------------------------------------------------------------
// EntityType — registry entry for a user-declared (or built-in) entity type.
// ---------------------------------------------------------------------------

/// A registered entity type. Six are seeded from the embedded system
/// schema at `MetadataDb::open`, taking ids 1..=6 in source order:
/// Person, Organization, Project, Event, Place, Concept. User-declared
/// types arrive via `SCHEMA_UPLOAD` and are interned at `max(existing)
/// + 1`, so they start at id 7.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityType {
    pub id: EntityTypeId,
    pub name: String,
    /// rkyv-encoded attribute schema. The schema DSL defines the shape.
    pub attribute_schema_blob: Vec<u8>,
    pub created_at_unix_nanos: u64,
}

impl EntityType {
    /// ID of the seeded `Person` type — the first entry in the system
    /// schema, so this slot is stable across reopens.
    pub const PERSON_ID: EntityTypeId = EntityTypeId(1);

    /// Canonical name of the seeded `Person` type.
    pub const PERSON_NAME: &'static str = "Person";

    /// Build the canonical `Person` type record for a given creation
    /// timestamp.
    ///
    /// No production call site: `MetadataDb::open` seeds entity types by
    /// applying the embedded system schema, not through this constructor.
    #[must_use]
    pub fn person(created_at_unix_nanos: u64) -> Self {
        Self {
            id: Self::PERSON_ID,
            name: Self::PERSON_NAME.to_owned(),
            attribute_schema_blob: Vec::new(),
            created_at_unix_nanos,
        }
    }
}

// ---------------------------------------------------------------------------
// Entity — the public value type.
// ---------------------------------------------------------------------------

/// A canonical reference to a noun in the typed graph.
///
/// Field semantics:
///
/// - `id` — immutable; survives renames.
/// - `entity_type` — the registry entry this entity instantiates. Fixed
///   at create: no wire op changes it.
/// - `canonical_name` — primary display name. Mutable; old values
///   move into `aliases` on rename.
/// - `normalized_name` — lowercased + whitespace-collapsed form for
///   exact-match lookup (`entity_by_canonical_name` index).
/// - `aliases` — alternative names that resolve to this entity. Deduped
///   on normalized form; the count is not capped.
/// - `attributes` — opaque blob; typed accessors come with the schema DSL.
/// - `mention_count` — denormalized count of memories referencing
///   this entity; maintained by the `entity_put` paths.
/// - `merged_into` — `Some` if this entity has been merged into
///   another. Queries follow the redirect via the merge path.
/// - `embedding_version` — bumped on canonical_name change so the
///   embedding worker can detect stale vectors.
/// - `flags` — bitfield.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: EntityId,
    pub entity_type: EntityTypeId,
    pub canonical_name: String,
    pub normalized_name: String,
    pub aliases: Vec<String>,
    pub attributes: EntityAttributes,
    pub mention_count: u32,
    pub created_at_unix_nanos: u64,
    pub updated_at_unix_nanos: u64,
    pub merged_into: Option<EntityId>,
    pub embedding_version: u32,
    pub flags: u32,
}

impl Entity {
    /// Construct a fresh active entity. Sets `mention_count = 0`,
    /// `merged_into = None`, `embedding_version = 0`, empty aliases
    /// and attributes; `updated_at_unix_nanos == created_at_unix_nanos`.
    #[must_use]
    pub fn new_active(
        id: EntityId,
        entity_type: EntityTypeId,
        canonical_name: String,
        normalized_name: String,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            id,
            entity_type,
            canonical_name,
            normalized_name,
            aliases: Vec::new(),
            attributes: EntityAttributes::empty(),
            mention_count: 0,
            created_at_unix_nanos,
            updated_at_unix_nanos: created_at_unix_nanos,
            merged_into: None,
            embedding_version: 0,
            flags: 0,
        }
    }

    /// True iff this entity has been merged into another (queries
    /// follow the redirect via `merged_into`).
    #[must_use]
    pub fn is_merged(&self) -> bool {
        self.merged_into.is_some()
    }

    /// True iff `alias` matches any entry in [`Self::aliases`]
    /// exactly (no normalization; callers should pre-normalize).
    /// O(n) caps aliases at 32 per entity so a linear
    /// scan is faster than a HashSet for typical sizes.
    #[must_use]
    pub fn has_alias(&self, alias: &str) -> bool {
        self.aliases.iter().any(|a| a == alias)
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_attributes_cap_is_sixty_four_kib() {
        assert_eq!(EntityAttributes::MAX_BYTES, 64 * 1024);
    }

    #[test]
    fn entity_has_alias_scans_aliases() {
        let mut e = Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Priya Patel".into(),
            "priya patel".into(),
            0,
        );
        assert!(!e.has_alias("priya"));
        e.aliases.push("priya".to_owned());
        e.aliases.push("p. patel".to_owned());
        assert!(e.has_alias("priya"));
        assert!(e.has_alias("p. patel"));
        assert!(!e.has_alias("PRIYA")); // exact match; callers normalize
    }
}
