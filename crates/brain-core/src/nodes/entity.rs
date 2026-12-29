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
    /// ID used by tests that register Person as their first fixture type.
    pub const PERSON_ID: EntityTypeId = EntityTypeId(1);
}

// ---------------------------------------------------------------------------
// Entity — the public value type.
// ---------------------------------------------------------------------------

/// The open, coarse kind of an entity: the key of the detection label whose
/// evidence named it, such as `person` or `place`.
///
/// A kind is not a declared entity type, and a user schema's declared types
/// are unaffected by it. It never splits an identity: a name the model labels
/// a person in one memory and a thing in another is one entity, which takes
/// the kind most of its evidence gives and records each kind's evidence.
///
/// - Chat "Tessa arrived." detected as `person` → kind `person`.
/// - Ticket "The payments-api leaked connections." named as `thing` → kind `thing`.
/// - Legal filing "Venue is Porto." detected as `place` → kind `place`.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct EntityKind(Box<str>);

impl EntityKind {
    /// Longest kind, in bytes; label keys are short identifiers.
    pub const MAX_BYTES: usize = 64;
    /// The system schema's referent label for a named individual.
    // protocol-token: built-in entity kind of Brain's system schema
    pub const PERSON: &'static str = "person";
    /// The system schema's referent label for a named organization.
    // protocol-token: built-in entity kind of Brain's system schema
    pub const ORGANIZATION: &'static str = "organization";
    /// The system schema's referent label for a named place.
    // protocol-token: built-in entity kind of Brain's system schema
    pub const PLACE: &'static str = "place";

    /// The kind for a detection label key; `None` for an empty or over-long key.
    #[must_use]
    pub fn new(key: &str) -> Option<Self> {
        let key = key.trim();
        (!key.is_empty() && key.len() <= Self::MAX_BYTES).then(|| Self(key.into()))
    }

    /// The kind a detection label names: the label key without its schema
    /// namespace, so `brain:person` and `person` are the same kind.
    #[must_use]
    pub fn of_label(key: &str) -> Option<Self> {
        Self::new(key.rsplit(':').next().unwrap_or(key))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the kind names an individual person.
    #[must_use]
    pub fn is_person(&self) -> bool {
        &*self.0 == Self::PERSON
    }

    /// Whether the kind names an organization.
    #[must_use]
    pub fn is_organization(&self) -> bool {
        &*self.0 == Self::ORGANIZATION
    }

    /// Whether the kind names a place.
    #[must_use]
    pub fn is_place(&self) -> bool {
        &*self.0 == Self::PLACE
    }
}

impl TryFrom<String> for EntityKind {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(&value).ok_or("entity kind must be a non-empty label key of at most 64 bytes")
    }
}

impl From<EntityKind> for String {
    fn from(value: EntityKind) -> Self {
        value.0.into()
    }
}

/// A canonical reference to a noun in the typed graph.
///
/// An `Entity` is a **projection**, not a stored row: the identity row
/// holds no spelling and no time (§6b), so everything that describes a
/// name comes from the entity's readable mentions. When none is readable —
/// every subject who named it was erased, or its mentions are archived —
/// the entity is *unnamed*, and the fields that only a mention can supply
/// are `None`. `None` is the absence; `Some("")` is a name that is empty.
/// A caller that displays an entity chooses its own placeholder for
/// `None`; the projection never invents one.
///
/// Field semantics:
///
/// - `id` — immutable; survives renames.
/// - `entity_type` — the registry entry this entity instantiates. Fixed
///   at create: no wire op changes it.
/// - `canonical_name` — the spelling of the earliest readable mention;
///   `None` when the entity is unnamed.
/// - `normalized_name` — `canonical_name` lowercased and
///   whitespace-collapsed, for exact-match lookup. `None` exactly when
///   `canonical_name` is.
/// - `aliases` — every other distinct readable spelling. Empty for an
///   unnamed entity, truthfully: it has no readable spelling.
/// - `attributes` — opaque blob; typed accessors come with the schema DSL.
/// - `mention_count` — how many distinct memories cite this entity,
///   whatever the spelling or subject: three memories naming it give `3`,
///   one memory naming it twice gives `1`. A forgotten memory no longer
///   counts, and a direct entity write cites no memory, so a named entity
///   may have `0`. `0` for an unnamed entity, truthfully.
/// - `created_at_unix_nanos` / `updated_at_unix_nanos` — the `recorded_at`
///   of the earliest and latest readable mention. They are `Option`
///   rather than removed because callers sort and display by them, and
///   they are `None` for an unnamed entity because the identity row
///   records no time: a `0` would claim the entity was made at the epoch.
/// - `merged_into` — `Some` if this entity has been merged into
///   another. Queries follow the redirect via the merge path.
/// - `embedding_version` — bumped on canonical_name change so the
///   embedding worker can detect stale vectors.
/// - `kind` — the open, coarse kind of the thing: the detection label key
///   of the first labelled evidence that named it (`person`, `organization`,
///   `place`, `thing`, or a user label). Independent of `entity_type`; `None`
///   when no labelled evidence ever named it.
/// - `flags` — bitfield.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: EntityId,
    pub entity_type: EntityTypeId,
    pub kind: Option<EntityKind>,
    pub canonical_name: Option<String>,
    pub normalized_name: Option<String>,
    pub aliases: Vec<String>,
    pub attributes: EntityAttributes,
    pub mention_count: u32,
    pub created_at_unix_nanos: Option<u64>,
    pub updated_at_unix_nanos: Option<u64>,
    pub merged_into: Option<EntityId>,
    pub embedding_version: u32,
    pub flags: u32,
}

impl Entity {
    /// Construct a fresh, named, active entity. Sets `mention_count = 0`,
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
            kind: None,
            canonical_name: Some(canonical_name),
            normalized_name: Some(normalized_name),
            aliases: Vec::new(),
            attributes: EntityAttributes::empty(),
            mention_count: 0,
            created_at_unix_nanos: Some(created_at_unix_nanos),
            updated_at_unix_nanos: Some(created_at_unix_nanos),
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
// AliasEvidence — how a memory's words gave an entity another spelling.
// ---------------------------------------------------------------------------

/// The evidence class of a spelling a memory gives an entity besides the
/// name it resolved by.
///
/// - Clinical note "Dr. Ade Okafor (Ade on the ward)", with a detector
///   finding at "Ade" → `Confirmed`.
/// - Retail chat "our supplier Lindgren Textiles, LT for short", with no
///   finding at "LT" → `Stated`.
/// - Ops ticket "the router rtr-07, which everyone calls Seven", with no
///   finding at "Seven" → `Stated`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum AliasEvidence {
    /// A second source agrees the words are a name of the entity: a detector
    /// finding at the words, an alias an operator declared, or a canonical
    /// name a rename displaced. The spelling binds as a name of the entity.
    Confirmed,
    /// Only the composer labels the name-sized words a proper name of an
    /// entity the memory names or the space knows. The spelling binds only
    /// while that entity is the one live holder of it, and becomes confirmed
    /// when a different memory uses it for the same entity.
    Stated,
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
