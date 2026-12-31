//! Entity family — the identity row and its indexes.
//!
//! - [`ENTITIES_TABLE`]            — primary `EntityId → EntityMetadata`.
//! - [`ENTITY_BY_NAME_TAG_TABLE`]  — the uniqueness constraint, over the
//!   name tag.
//! - [`ENTITY_ALIAS_TAGS_TABLE`]   — alias resolution, also over tags.
//! - [`ENTITY_STATED_ALIASES_TABLE`] — spellings only the composer stated,
//!   with their source memory and standing.
//! - [`ENTITY_DESCRIPTION_KEYS_TABLE`] — descriptions entities are held
//!   under, for single-holder resolution of described referents.
//! - [`ENTITY_DESCRIPTION_WORDS_TABLE`] — the same holders by their words
//!   alone, whatever anchor each description is scoped to, for recall.
//! - [`ENTITY_KEY_WORDS_TABLE`] — the sealed words behind the keyed tags no
//!   mention re-derives, for re-keying on a space-key rotation.
//! - [`ENTITY_TRIGRAMS_TABLE`]     — fuzzy resolution via trigram index.
//! - [`ENTITY_VECTORS_TABLE`]      — durable entity vectors for the HNSW.
//! - [`ENTITY_MERGED_FROM_TABLE`]  — the entities merged into a survivor.
//!
//! ## An entity row is an identity row
//!
//! It carries its id, its type, its name tag and an optional `kb_ref` —
//! no name, no subject, no session, no writer identity, no timestamps
//! and no counters, because each of those would be a new plaintext
//! identifier at space scope. Every spelling of the name lives on a
//! per-subject entity mention
//! ([`crate::tables::entity_mention`]), payload under that
//! subject's data key.
//!
//! A canonical name is unique within `(space, entity type)`, enforced by
//! the row store over the **name tag**: two concurrent writes creating
//! "Acme Corp" produce one entity and one id. The single writer per
//! space serialises them; without the constraint the serialisation only
//! decides which duplicate is written first.
//!
//! ## What the trigram and vector indexes are
//!
//! Both are derived name structure at space scope, rebuilt from the
//! mentions that survive. They are torn down the moment an entity has no
//! readable mention, and rebuilt by the structural pass — the same
//! treatment the lexical index and the graph adjacency get, and for the
//! same reason: an index cannot be both encrypted and searchable.

use crate::impl_redb_rkyv_value;
use crate::tables::entity_mention::{MentionSeal, NameTag, NAME_TAG_LEN, NO_NAME_TAG};
use crate::tables::scope::RowScope;
use brain_core::{
    Entity, EntityAttributes, EntityId, EntityKind, EntityType, EntityTypeId, MemoryId,
    NamespaceId, SpaceId, SubjectId,
};
use redb::TableDefinition;

// ---------------------------------------------------------------------------
// Tables.
// ---------------------------------------------------------------------------
//
// Every secondary index below carries a LEADING `(namespace_id,
// space_id_bytes)` scope prefix so a range scan for one `(namespace,
// space)` can physically never traverse another tenant's rows. The
// primary `ENTITIES_TABLE` stays keyed by the (globally-unique)
// `EntityId`; the scope lives on the row and is the discriminator that
// makes the same NAME TAG resolve to DISTINCT entity ids per scope.

// Scope-prefixed secondary-index key shapes. Factored into aliases so the
// `(namespace, space)` prefix doesn't push the `TableDefinition` generics
// past clippy's type-complexity threshold — and so each key reads as a
// named shape rather than an anonymous tuple.

/// `(namespace_id, space_id_bytes, entity_type_id, name_tag, EntityId)`.
pub type AliasTagKey = (u32, [u8; 16], u32, [u8; NAME_TAG_LEN], [u8; 16]);
/// `(namespace_id, space_id_bytes, entity_type_id, EntityId)`.
pub type ByTypeKey = (u32, [u8; 16], u32, [u8; 16]);
/// `(namespace_id, space_id_bytes, entity_type_id, name_tag)`.
pub type ByNameTagKey = (u32, [u8; 16], u32, [u8; NAME_TAG_LEN]);
/// `(namespace_id, space_id_bytes, entity_type_id, trigram, EntityId)`.
type TrigramKey = (u32, [u8; 16], u32, [u8; 3], [u8; 16]);

pub const ENTITIES_TABLE: TableDefinition<'static, [u8; 16], EntityMetadata> =
    TableDefinition::new("entities");

/// `(namespace_id, space_id_bytes, EntityId, kind digest, origin LSN,
/// MemoryId)`.
pub type KindVoteKey = (u32, [u8; 16], [u8; 16], [u8; 16], u64, [u8; 16]);

/// One row per derived memory that gave an entity a kind: the entity, the
/// kind's digest, the origin of the write the memory came from and the
/// memory. A memory votes once per entity and kind; the earliest remaining
/// vote of a kind is the kind's first origin, so withdrawing a memory's vote
/// leaves the kind as the remaining votes decide it.
pub const ENTITY_KIND_VOTES_TABLE: TableDefinition<'static, KindVoteKey, ()> =
    TableDefinition::new("entity_kind_votes");

/// The vote `memory`, written at origin LSN `origin`, cast for `kind` on
/// `entity`.
#[must_use]
pub fn kind_vote_key(
    scope: RowScope,
    entity: EntityId,
    kind: &str,
    origin: u64,
    memory: MemoryId,
) -> KindVoteKey {
    let mut digest = [0; 16];
    digest.copy_from_slice(&blake3::hash(kind.as_bytes()).as_bytes()[..16]);
    (
        scope.namespace_id,
        scope.space_id_bytes,
        entity.to_bytes(),
        digest,
        origin,
        memory.to_be_bytes(),
    )
}

/// Every vote of one scope, for a space purge.
#[must_use]
pub fn kind_votes_scope_bounds(scope: RowScope) -> (KindVoteKey, KindVoteKey) {
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, sp, [0; 16], [0; 16], 0, [0; 16]),
        (ns, sp, [0xFF; 16], [0xFF; 16], u64::MAX, [0xFF; 16]),
    )
}

/// `(namespace_id, space_id_bytes, entity_type_id, name_tag)` →
/// `EntityId.to_bytes()`.
///
/// This single-valued index **is** the guarantee that a canonical name is
/// unique within `(space, entity type)`. The key is a keyed digest under
/// the space key, so it is comparable across every subject in the space
/// and nothing derived from a subject's key is — any index key that lets
/// one write find another's row must be computable by both, so it sits at
/// space scope by necessity.
///
/// The leading scope makes each tenant's tag space private: a tag under
/// another space's key is a different tag, and the same name under two
/// scopes maps to two distinct entity ids.
pub const ENTITY_BY_NAME_TAG_TABLE: TableDefinition<'static, ByNameTagKey, [u8; 16]> =
    TableDefinition::new("entity_by_name_tag");

/// `(namespace_id, space_id_bytes, entity_type_id, name_tag,
/// EntityId.to_bytes())` → `()`.
///
/// Alternate spellings that normalise differently from the entity's
/// identity key. Keyed on the tag for the same reason the identity index
/// is, and multi-valued: one alias may name several entities, and the
/// ambiguity surfaces to the resolver.
pub const ENTITY_ALIAS_TAGS_TABLE: TableDefinition<'static, AliasTagKey, ()> =
    TableDefinition::new("entity_alias_tags");

/// `(namespace_id, space_id_bytes, spelling tag, EntityId.to_bytes())` →
/// [`StatedAlias`].
///
/// The spellings a memory gave an entity on the composer's word alone
/// ([`brain_core::nodes::entity::AliasEvidence::Stated`]). The tag is the
/// type-free subject-name tag, so a stated spelling compares with every
/// name and confirmed alias of the space whatever their entity types. A
/// confirmed spelling is held by [`ENTITY_ALIAS_TAGS_TABLE`] and the subject
/// names instead, and has no row here. The row is keyed by the entity the
/// memory resolved; a merge redirects it to the survivor and an unmerge
/// returns it, exactly as the entity's mentions are.
///
/// Created by its first write: a read transaction reads an absent table as
/// an empty one.
pub const ENTITY_STATED_ALIASES_TABLE: TableDefinition<'static, StatedAliasKey, StatedAlias> =
    TableDefinition::new("entity_stated_aliases");

/// `(namespace_id, space_id_bytes, subject-name tag, entity id)`.
pub type StatedAliasKey = (u32, [u8; 16], NameTag, [u8; 16]);

/// Whether a stated spelling still binds mentions to its entity.
///
/// A stated spelling starts `Binding`. A confirmed binding of the same
/// spelling on another entity demotes it for good; a different memory using
/// it again for the same entity promotes it to a confirmed alias, which
/// removes the row.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatedAliasStanding {
    /// Binds a mention while its entity is the one live holder of the
    /// spelling in the space.
    Binding,
    /// Kept for audit and never binds: the entity `by` holds the spelling as
    /// a name or a confirmed alias.
    Demoted { by: [u8; 16] },
}

/// One stated spelling of an entity: the memory that stated it, when it was
/// recorded, its standing, and the spelling itself sealed exactly as a
/// mention's spelling is, under the stating memory's subject data key, or
/// the space payload key for a memory with no subject. The sealed spelling is
/// what re-keys the row when the space key rotates; erasing the subject
/// leaves it unreadable, and the row is dropped at the next rotation.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatedAlias {
    memory: [u8; 16],
    recorded_at_unix_nanos: u64,
    standing: StatedAliasStanding,
    subject: Option<[u8; 16]>,
    spelling: MentionSeal,
}

impl StatedAlias {
    /// A spelling `memory` stated at `recorded_at_unix_nanos`, binding, with
    /// the spelling sealed under `subject`'s key as `spelling`.
    #[must_use]
    pub fn stated(
        memory: MemoryId,
        recorded_at_unix_nanos: u64,
        subject: Option<SubjectId>,
        spelling: MentionSeal,
    ) -> Self {
        Self {
            memory: memory.to_be_bytes(),
            recorded_at_unix_nanos,
            standing: StatedAliasStanding::Binding,
            subject: subject.map(|subject| subject.to_bytes()),
            spelling,
        }
    }

    /// The same spelling, demoted because `by` holds it as a name or a
    /// confirmed alias.
    #[must_use]
    pub fn demoted(self, by: EntityId) -> Self {
        Self {
            standing: StatedAliasStanding::Demoted { by: by.to_bytes() },
            ..self
        }
    }

    /// The memory whose words stated the spelling.
    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory)
    }

    #[must_use]
    pub const fn recorded_at_unix_nanos(&self) -> u64 {
        self.recorded_at_unix_nanos
    }

    #[must_use]
    pub const fn standing(&self) -> StatedAliasStanding {
        self.standing
    }

    /// Whether the spelling may bind a mention at all.
    #[must_use]
    pub const fn binds(&self) -> bool {
        matches!(self.standing, StatedAliasStanding::Binding)
    }

    /// The entity whose confirmed binding demoted the spelling.
    #[must_use]
    pub fn demoted_by(&self) -> Option<EntityId> {
        match self.standing {
            StatedAliasStanding::Binding => None,
            StatedAliasStanding::Demoted { by } => Some(EntityId::from_bytes(by)),
        }
    }

    /// The subject whose data key seals the spelling; `None` for the space
    /// payload key.
    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        self.subject.map(SubjectId::from_bytes)
    }

    /// The sealed spelling.
    #[must_use]
    pub const fn sealed_spelling(&self) -> &MentionSeal {
        &self.spelling
    }
}

impl_redb_rkyv_value!(StatedAlias, "brain_metadata::StatedAlias");

/// `(namespace_id, space_id_bytes, description tag, EntityId.to_bytes())`
/// → `()`.
///
/// The descriptions entities are held under: what kind of thing an entity
/// is or which role it holds ("the defendant", "the standby generator"),
/// keyed by the type-free description tag under the space key, never the
/// text. A description identifies an entity only while exactly one live
/// confirmed entity holds it, counted by merge survivor; two holders make it
/// ambiguous and it binds neither. A row is keyed by the entity that was
/// described; a merge carries it to the survivor through the redirect and an
/// unmerge returns it, as an entity's mentions are.
///
/// Created by its first write: a read transaction reads an absent table as
/// an empty one.
pub const ENTITY_DESCRIPTION_KEYS_TABLE: TableDefinition<'static, DescriptionKey, ()> =
    TableDefinition::new("entity_description_keys");

/// `(namespace_id, space_id_bytes, description tag, entity id)`.
pub type DescriptionKey = (u32, [u8; 16], NameTag, [u8; 16]);

/// The reverse of [`ENTITY_DESCRIPTION_KEYS_TABLE`], row for row, so the
/// descriptions one entity holds are read without a scan. The value is the
/// tag of the description's words scoped to no anchor, the row's key in
/// [`ENTITY_DESCRIPTION_WORDS_TABLE`].
pub const ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE: TableDefinition<
    'static,
    DescriptionByEntityKey,
    NameTag,
> = TableDefinition::new("entity_description_keys_by_entity");

/// `(namespace_id, space_id_bytes, entity id, description tag)`.
pub type DescriptionByEntityKey = (u32, [u8; 16], [u8; 16], NameTag);

/// `(namespace_id, space_id_bytes, words tag, entity id, description tag)`
/// → `()`.
///
/// Every row of [`ENTITY_DESCRIPTION_KEYS_TABLE`] again, keyed by the tag
/// of the description's words scoped to no anchor: the holders of "build
/// server" whichever speaker's build server each is. Written, re-keyed,
/// released and purged with the description row it mirrors. Read only by
/// recall, never by a binding.
///
/// Created by its first write: a read transaction reads an absent table as
/// an empty one.
pub const ENTITY_DESCRIPTION_WORDS_TABLE: TableDefinition<'static, DescriptionWordsKey, ()> =
    TableDefinition::new("entity_description_words");

/// `(namespace_id, space_id_bytes, words tag, entity id, description tag)`.
pub type DescriptionWordsKey = (u32, [u8; 16], NameTag, [u8; 16], NameTag);

/// `(namespace_id, space_id_bytes, anchor entity id, holder entity id)`: the
/// holder keeps a description scoped to the anchor ("my boss" → the
/// speaker). A merge of the anchor re-anchors each such description to the
/// survivor; a row whose holder keeps no description of that anchor any
/// more is dropped when read.
///
/// Created by its first write: a read transaction reads an absent table as
/// an empty one.
pub const ENTITY_DESCRIPTION_ANCHORS_TABLE: TableDefinition<'static, DescriptionAnchorKey, ()> =
    TableDefinition::new("entity_description_anchors");

/// `(namespace_id, space_id_bytes, anchor entity id, holder entity id)`.
pub type DescriptionAnchorKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// `(namespace_id, space_id_bytes, entity id, use, tag)` → [`KeyWords`].
///
/// The words behind every keyed tag an entity holds that no mention
/// re-derives: an open entity's reference keys, a description key, and the
/// identity tag of an entity identified by words that are not its name (an
/// open entity, a speaker's group). The words are sealed exactly as a
/// mention's spelling is, so a space-key rotation opens them and re-keys the
/// tag; a row whose subject was erased cannot be opened, and the rotation
/// removes it together with the tag it kept.
///
/// Created by its first write: a read transaction reads an absent table as
/// an empty one.
pub const ENTITY_KEY_WORDS_TABLE: TableDefinition<'static, KeyWordsKey, KeyWords> =
    TableDefinition::new("entity_key_words");

/// `(namespace_id, space_id_bytes, entity id, [`KeyWordsUse`] byte, tag)`.
pub type KeyWordsKey = (u32, [u8; 16], [u8; 16], u8, NameTag);

/// What a [`KeyWords`] row keeps the words of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyWordsUse {
    /// A name key an open entity waits under.
    NameKey,
    /// A description key: one an entity is held under, and the one an open
    /// described entity waits under.
    DescriptionKey,
    /// The words the entity's identity tag is derived from.
    Identity,
}

impl KeyWordsUse {
    /// Every use, in stored order.
    pub const ALL: [Self; 3] = [Self::NameKey, Self::DescriptionKey, Self::Identity];

    /// The byte a row's key stores.
    #[must_use]
    pub const fn stored(self) -> u8 {
        match self {
            Self::NameKey => 1,
            Self::DescriptionKey => 2,
            Self::Identity => 3,
        }
    }

    /// The use a stored byte names; `None` for a byte no use stores.
    #[must_use]
    pub const fn from_stored(byte: u8) -> Option<Self> {
        match byte {
            1 => Some(Self::NameKey),
            2 => Some(Self::DescriptionKey),
            3 => Some(Self::Identity),
            _ => None,
        }
    }
}

/// How an identity tag is derived from its words.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityShape {
    /// The words are a name: the tag is the name's own.
    Named,
    /// The words are a description, apart from every name, scoped to the
    /// row's anchor when it has one.
    Described,
    /// The group the row's anchor speaks for, described by the words when
    /// they are not empty.
    SpeakerGroup,
}

/// The sealed words of one keyed tag.
///
/// - Ops log "the standby generator tripped", kept open → description key
///   and identity words `standby generator`, no anchor.
/// - Chat by Velk "my boss signed it" → description key `boss`, anchored to
///   Velk's entity.
/// - Chat by Velk "we won" → identity words empty, speaker group, anchored to
///   Velk's entity.
///
/// The words are sealed under the stating memory's subject data key (the
/// space payload key for a memory with no subject), bound to the entity they
/// were sealed for and the stating memory. A row copied to a merge survivor
/// keeps the entity it was sealed for, which tells the survivor's own rows
/// from the ones it received.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct KeyWords {
    sealed_for: [u8; 16],
    memory: [u8; 16],
    subject: Option<[u8; 16]>,
    anchor: Option<[u8; 16]>,
    /// The anchors the words were scoped to before each merge of an anchor
    /// re-anchored them, the latest last.
    reanchored_from: Vec<[u8; 16]>,
    shape: Option<IdentityShape>,
    words: MentionSeal,
}

impl KeyWords {
    /// Words `memory` stated for `entity`, sealed under `subject`'s key as
    /// `words`, scoped to `anchor`; `shape` says how an identity tag is
    /// derived from them and is `None` for a reference or description key.
    #[must_use]
    pub fn sealed(
        entity: EntityId,
        memory: MemoryId,
        subject: Option<SubjectId>,
        anchor: Option<EntityId>,
        shape: Option<IdentityShape>,
        words: MentionSeal,
    ) -> Self {
        Self {
            sealed_for: entity.to_bytes(),
            memory: memory.to_be_bytes(),
            subject: subject.map(|subject| subject.to_bytes()),
            anchor: anchor.map(|anchor| anchor.to_bytes()),
            reanchored_from: Vec::new(),
            shape,
            words,
        }
    }

    /// The same words scoped to `anchor` by a merge of the anchor they are
    /// scoped to now.
    #[must_use]
    pub fn reanchored(&self, anchor: EntityId) -> Self {
        let mut moved = self.clone();
        if let Some(from) = self.anchor {
            moved.reanchored_from.push(from);
        }
        moved.anchor = Some(anchor.to_bytes());
        moved
    }

    /// The same words scoped again to the anchor the latest merge moved
    /// them from; `None` when no merge moved them.
    #[must_use]
    pub fn returned(&self) -> Option<Self> {
        let mut moved = self.clone();
        moved.anchor = Some(moved.reanchored_from.pop()?);
        Some(moved)
    }

    /// The anchor the latest merge moved the words from.
    #[must_use]
    pub fn reanchored_from(&self) -> Option<EntityId> {
        self.reanchored_from
            .last()
            .copied()
            .map(EntityId::from_bytes)
    }

    /// The entity the words were sealed for.
    #[must_use]
    pub fn sealed_for(&self) -> EntityId {
        EntityId::from_bytes(self.sealed_for)
    }

    /// The memory whose words these are.
    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory)
    }

    /// The subject whose data key seals the words; `None` for the space
    /// payload key.
    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        self.subject.map(SubjectId::from_bytes)
    }

    /// The entity the key is scoped to ("my boss" → the speaker).
    #[must_use]
    pub fn anchor(&self) -> Option<EntityId> {
        self.anchor.map(EntityId::from_bytes)
    }

    /// How an identity tag is derived from the words.
    #[must_use]
    pub const fn shape(&self) -> Option<IdentityShape> {
        self.shape
    }

    /// The sealed words.
    #[must_use]
    pub const fn sealed_words(&self) -> &MentionSeal {
        &self.words
    }
}

impl_redb_rkyv_value!(KeyWords, "brain_metadata::KeyWords");

/// `(namespace_id, space_id_bytes, entity_type_id, trigram,
/// EntityId.to_bytes())` → `()`.
///
/// Trigrams are fixed 3-byte windows (pg_trgm-style, byte-level),
/// keyed as `[u8; 3]`. Derived from the mentions that survive, and torn
/// down with the last readable one.
pub const ENTITY_TRIGRAMS_TABLE: TableDefinition<'static, TrigramKey, ()> =
    TableDefinition::new("entity_trigrams");

/// `(namespace_id, space_id_bytes, entity_type_id, EntityId.to_bytes())` →
/// `()`. The by-`(scope, type)` listing index: `ENTITY_LIST` range-scans
/// the contiguous `(namespace, space, type)` prefix in ascending EntityId
/// order (the same order the wire cursor resumes on) instead of scanning
/// the whole cross-tenant primary table. The trailing EntityId makes each
/// row unique.
///
/// Maintained on create ([`entity_put`]) and on a type change
/// ([`entity_retype`]); scope is immutable so a row never moves tenant.
/// Deliberately NOT torn down on tombstone or merge — unlike the resolver
/// indexes — because the primary row is kept for audit/unmerge and the
/// listing supports `include_tombstoned` / `include_merged`, which need
/// those rows to remain discoverable. It IS torn down when the row is
/// collected, because then the id stops resolving.
///
/// [`entity_put`]: crate::entity::ops::entity_put
/// [`entity_retype`]: crate::entity::ops::entity_retype
pub const ENTITY_BY_TYPE_TABLE: TableDefinition<'static, ByTypeKey, ()> =
    TableDefinition::new("entity_by_type");

/// `(namespace_id, space_id_bytes, survivor EntityId, merged EntityId)`.
pub type MergedFromKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// `(namespace_id, space_id_bytes, survivor, merged)` → the merge instant in
/// unix nanos.
///
/// The reverse of a merged row's `merged_into`: one row per entity merged
/// directly into `survivor`, written by the merge and removed by its unmerge.
/// A read of the survivor walks it to union the mentions of every entity
/// merged into it, directly or through a chain, without scanning the entity
/// table.
pub const ENTITY_MERGED_FROM_TABLE: TableDefinition<'static, MergedFromKey, u64> =
    TableDefinition::new("entity_merged_from");

/// The inclusive range of [`ENTITY_MERGED_FROM_TABLE`] rows naming the
/// entities merged directly into `survivor` in `scope`.
#[must_use]
pub fn merged_from_bounds(scope: RowScope, survivor: EntityId) -> (MergedFromKey, MergedFromKey) {
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            survivor.to_bytes(),
            [0u8; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            survivor.to_bytes(),
            [0xffu8; 16],
        ),
    )
}

/// Bytes per persisted entity vector. Each row holds exactly `VECTOR_DIM`
/// little-endian `f32` lanes; the recovery path re-embeds any row whose
/// length does not match that width.
pub const ENTITY_VECTOR_BYTES: usize = brain_core::VECTOR_DIM * core::mem::size_of::<f32>();

/// `EntityId.to_bytes()` → bytemuck-cast `[f32; VECTOR_DIM]` as a fixed-size
/// byte array. Written when a mention gives the entity a name, so restart
/// can rebuild the entity HNSW from durable vectors without re-embedding;
/// removed when the entity loses its last readable mention, because a
/// vector reconstructs its source text. A missing row falls back to
/// re-embed at startup.
pub const ENTITY_VECTORS_TABLE: TableDefinition<'static, [u8; 16], [u8; ENTITY_VECTOR_BYTES]> =
    TableDefinition::new("entity_vectors");

// ---------------------------------------------------------------------------
// Status flags.
// ---------------------------------------------------------------------------

/// Bits in [`EntityMetadata::flags`].
///
/// Reserved high bits are *zero* on new rows; setters mask only the
/// documented bits via `flags |= MASK` / `flags &= !MASK` patterns.
pub mod flags {
    /// Bit 0: entity has been tombstoned. Secondary indexes
    /// (`entity_by_name_tag`, `entity_alias_tags`) are torn down on
    /// tombstone so the resolver never sees the row again. The primary
    /// row stays for audit + unmerge.
    pub const TOMBSTONED: u32 = 1 << 0;

    /// Bit 1: entity has been merged into another. Redundant with
    /// `merged_into_bytes.is_some()`; kept as a flag bit so flag-scan
    /// filters don't have to deref the option. Set by the merge path.
    pub const MERGED: u32 = 1 << 1;

    /// Bit 2: every subject that contributed a mention has been erased,
    /// so no mention is recoverable and the row can never be named
    /// again. There is no grace window: the key destruction already
    /// happened. Set by erasure phase 1 and collected by the structural
    /// pass, subject to nothing readable citing the row.
    pub const ORPHANED: u32 = 1 << 2;

    /// Bits 3..=31 reserved.
    pub const RESERVED_MASK: u32 = !(TOMBSTONED | MERGED | ORPHANED);
}

// ---------------------------------------------------------------------------
// Value structs.
// ---------------------------------------------------------------------------

/// Whether an entity's identity is established.
///
/// - Lab note "Dr. Imre Hal signed the order", Imre Hal detected as a person
///   → `Confirmed`.
/// - Ops log "the standby generator tripped", nothing in the space described
///   that way → `Open`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntityStanding {
    /// A name or declared identity backs the entity: typed evidence created
    /// it, or confirmed an open one.
    Confirmed,
    /// The entity holds facts whose referring role no identity has resolved
    /// yet. It lives in the open entity type and waits under the keys its
    /// role carried; identity arriving under one of them merges it into the
    /// confirmed entity holding that identity.
    Open,
}

impl EntityStanding {
    /// The standing a reader gives an entity from its row: the row's own,
    /// and `Open` when no row is readable, since an entity the reader cannot
    /// read is not known.
    #[must_use]
    pub fn of_row(row: Option<&EntityMetadata>) -> Self {
        row.map_or(Self::Open, EntityMetadata::standing)
    }
}

/// Which key an open entity was created under.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenIdentity {
    /// A name the referring role called its referent by; the name is a
    /// spelling of the entity.
    Named,
    /// Only a description of the referent; the description is never a
    /// spelling of the entity.
    Described,
}

/// The stored standing of an entity row: confirmed, or open under the key it
/// was created by.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
enum StoredStanding {
    Confirmed,
    Open(OpenIdentity),
}

/// The part an entity plays in the memories that name it, beside what it is.
///
/// - Chat turn by Velk → Velk's entity is a `SourceAgent`.
/// - Chat by Velk "we won the final" → the group Velk speaks for is a
///   `SpeakerGroup` of Velk's entity.
/// - Ops log "the standby generator tripped" → `Plain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityRole {
    /// Named by the memories' words alone.
    Plain,
    /// An agent of a memory's source: its creator, audience or another
    /// declared participant.
    SourceAgent,
    /// The group a speaker speaks for ("we", "our team"), identified by its
    /// speaker and its description, never by a name: no spelling of it is
    /// indexed as a name.
    SpeakerGroup(EntityId),
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
enum StoredRole {
    Plain,
    SourceAgent,
    SpeakerGroup([u8; 16]),
}

/// The entity identity row.
///
/// There is no name here and no subject here. The name tag is the only
/// name-derived field, and it is a keyed digest under the space key — not
/// invertible, comparable across subjects, and emitted on no surface.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityMetadata {
    pub entity_id_bytes: [u8; 16],
    /// Owning namespace (tenant) — the outer half of the
    /// `(namespace, space)` scope key. `0` is the reserved `brain`
    /// system namespace. Required; stamped from the authenticated
    /// caller's scope at create time (fail-closed by construction).
    pub namespace_id: u32,
    /// Owning space (app) — the inner half of the scope key.
    pub space_id_bytes: [u8; 16],
    pub entity_type_id: u32,
    /// Keyed digest of `(entity type, normalised name)` under the space
    /// key. The uniqueness constraint runs over this. `NO_NAME_TAG` for
    /// a knowledge-base entity, which carries its name in the clear
    /// because every key in the namespace reads it.
    pub name_tag: NameTag,
    /// Reference to an entity in the namespace knowledge base — the
    /// canonical name for this thing in this namespace. Asserted, never
    /// inferred. A plaintext pointer into the KB, which is why the KB
    /// must name nothing subject-identifying.
    pub kb_ref_bytes: Option<[u8; 16]>,
    /// `Some(_)` if this entity has been merged into another.
    pub merged_into_bytes: Option<[u8; 16]>,
    pub embedding_version: u32,
    pub flags: u32,
    /// The open, coarse kind of the thing: the detection label key most of
    /// its labelled evidence gave it; on a tie, the kind first given by the
    /// earliest write, whatever order the evidence was recorded in. Schema
    /// vocabulary, never a spelling. `None` until labelled evidence names the
    /// entity.
    pub kind: Option<String>,
    /// Every kind labelled evidence gave the entity, with how many memories
    /// gave it, at most [`MAX_KIND_EVIDENCE`]. A name the model labels a
    /// person in one memory and a thing in another stays one entity; this is
    /// the record of the disagreement.
    pub kind_evidence: Vec<KindEvidence>,
    /// Whether the entity's identity is established ([`EntityStanding`]).
    standing: StoredStanding,
    /// The part the entity plays in the memories that name it
    /// ([`EntityRole`]).
    role: StoredRole,
}

/// Most distinct kinds recorded for one entity; a further kind is not
/// recorded and never becomes the entity's kind.
pub const MAX_KIND_EVIDENCE: usize = 8;

/// One kind labelled evidence gave an entity, how many memories gave it, and
/// the earliest write that gave it.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct KindEvidence {
    pub kind: String,
    pub memories: u32,
    /// The lowest origin LSN of a write that gave the kind;
    /// [`KindEvidence::NO_ORIGIN`] while only writes with no origin gave it.
    pub first_origin: u64,
}

impl KindEvidence {
    /// The first origin of a kind no derived write gave: it ranks after every
    /// kind a derived write gave.
    pub const NO_ORIGIN: u64 = u64::MAX;

    /// The rank that decides the entity's kind: more memories first, then the
    /// earlier first origin.
    fn rank(&self) -> (u32, std::cmp::Reverse<u64>) {
        (self.memories, std::cmp::Reverse(self.first_origin))
    }
}

impl EntityMetadata {
    /// A live identity row for `name_tag`.
    #[must_use]
    pub fn new_identity(
        entity_id: EntityId,
        scope: RowScope,
        entity_type_id: EntityTypeId,
        name_tag: NameTag,
    ) -> Self {
        Self {
            entity_id_bytes: entity_id.to_bytes(),
            namespace_id: scope.namespace_id,
            space_id_bytes: scope.space_id_bytes,
            entity_type_id: entity_type_id.raw(),
            name_tag,
            kb_ref_bytes: None,
            merged_into_bytes: None,
            embedding_version: 0,
            flags: 0,
            kind: None,
            kind_evidence: Vec::new(),
            standing: StoredStanding::Confirmed,
            role: StoredRole::Plain,
        }
    }

    /// This row as the group `speaker` speaks for
    /// ([`EntityRole::SpeakerGroup`]).
    #[must_use]
    pub fn speaking_for(self, speaker: EntityId) -> Self {
        Self {
            role: StoredRole::SpeakerGroup(speaker.to_bytes()),
            ..self
        }
    }

    /// The part the entity plays in the memories that name it.
    #[must_use]
    pub fn role(&self) -> EntityRole {
        match self.role {
            StoredRole::Plain => EntityRole::Plain,
            StoredRole::SourceAgent => EntityRole::SourceAgent,
            StoredRole::SpeakerGroup(speaker) => {
                EntityRole::SpeakerGroup(EntityId::from_bytes(speaker))
            }
        }
    }

    /// Records that the entity is an agent of a memory's source. Returns
    /// whether the row changed: a source agent stays one, and a speaker's
    /// group is never one.
    pub fn mark_source_agent(&mut self) -> bool {
        if self.role != StoredRole::Plain {
            return false;
        }
        self.role = StoredRole::SourceAgent;
        true
    }

    /// Whether the entity's spellings are indexed as names: an open
    /// entity's and a speaker's group's never are, since words that are not
    /// a name identify them.
    #[must_use]
    pub const fn names_by_spelling(&self) -> bool {
        matches!(self.standing, StoredStanding::Confirmed)
            && !matches!(self.role, StoredRole::SpeakerGroup(_))
    }

    /// This row as an open entity created under `identity`
    /// ([`EntityStanding::Open`]).
    #[must_use]
    pub fn opened(self, identity: OpenIdentity) -> Self {
        Self {
            standing: StoredStanding::Open(identity),
            ..self
        }
    }

    /// Whether the entity's identity is established.
    #[must_use]
    pub const fn standing(&self) -> EntityStanding {
        match self.standing {
            StoredStanding::Confirmed => EntityStanding::Confirmed,
            StoredStanding::Open(_) => EntityStanding::Open,
        }
    }

    /// The key an open entity was created under; `None` once confirmed.
    #[must_use]
    pub const fn open_identity(&self) -> Option<OpenIdentity> {
        match self.standing {
            StoredStanding::Confirmed => None,
            StoredStanding::Open(identity) => Some(identity),
        }
    }

    /// Confirms an open entity's identity. Returns whether the row changed:
    /// a confirmed entity stays as it is.
    pub fn confirm(&mut self) -> bool {
        let changed = self.standing != StoredStanding::Confirmed;
        self.standing = StoredStanding::Confirmed;
        changed
    }

    /// Records that one more memory gave the entity `kind`, from the write at
    /// `origin` (`None` for a write with no origin), and makes the entity's
    /// kind the one most memories gave it. On a tie the kind first given by
    /// the earliest write wins, so derived evidence decides the same kind in
    /// any order it is recorded; between kinds no derived write gave, the kind
    /// the entity holds stays. Returns whether the row changed.
    pub fn record_kind_evidence(
        &mut self,
        kind: &EntityKind,
        origin: Option<brain_core::derivation_order::OriginKey>,
    ) -> bool {
        let first_origin = origin.map_or(KindEvidence::NO_ORIGIN, |origin| origin.lsn());
        let at = match self
            .kind_evidence
            .iter()
            .position(|held| held.kind == kind.as_str())
        {
            Some(at) => at,
            None if self.kind_evidence.len() >= MAX_KIND_EVIDENCE => return false,
            None => {
                self.kind_evidence.push(KindEvidence {
                    kind: kind.as_str().to_owned(),
                    memories: 0,
                    first_origin,
                });
                self.kind_evidence.len() - 1
            }
        };
        let evidence = &mut self.kind_evidence[at];
        evidence.memories = evidence.memories.saturating_add(1);
        evidence.first_origin = evidence.first_origin.min(first_origin);
        let held = self.kind.as_deref().and_then(|held| {
            self.kind_evidence
                .iter()
                .find(|evidence| evidence.kind == held)
        });
        let best = self
            .kind_evidence
            .iter()
            .max_by_key(|evidence| evidence.rank())
            .expect("the kind just recorded");
        if held.is_none_or(|held| held.rank() < best.rank()) {
            self.kind = Some(best.kind.clone());
        }
        true
    }

    /// Withdraws one memory's evidence for `kind`, leaving `first_origin` as
    /// the kind's earliest remaining derived write ([`KindEvidence::NO_ORIGIN`]
    /// when none remains). A kind no memory gives any more leaves the
    /// evidence. The entity takes the kind the remaining evidence ranks first;
    /// its held kind stays on a tie, and an entity no evidence names has no
    /// kind from it. Returns whether the row changed.
    pub fn withdraw_kind_evidence(&mut self, kind: &str, first_origin: u64) -> bool {
        let Some(at) = self.kind_evidence.iter().position(|held| held.kind == kind) else {
            return false;
        };
        let evidence = &mut self.kind_evidence[at];
        evidence.memories = evidence.memories.saturating_sub(1);
        evidence.first_origin = first_origin;
        if evidence.memories == 0 {
            self.kind_evidence.remove(at);
        }
        let held = self.kind.as_deref().and_then(|held| {
            self.kind_evidence
                .iter()
                .find(|evidence| evidence.kind == held)
        });
        let best = self
            .kind_evidence
            .iter()
            .max_by_key(|evidence| evidence.rank());
        match (held, best) {
            (_, None) => {
                if self.kind.as_deref() == Some(kind) {
                    self.kind = None;
                }
            }
            (Some(held), Some(best)) if held.rank() >= best.rank() => {}
            (_, Some(best)) => self.kind = Some(best.kind.clone()),
        }
        true
    }

    /// The kinds labelled evidence gave the entity, each with how many
    /// memories gave it.
    #[must_use]
    pub fn kind_evidence(&self) -> &[KindEvidence] {
        &self.kind_evidence
    }

    /// The entity's open kind, when labelled evidence gave it one.
    #[must_use]
    pub fn kind(&self) -> Option<EntityKind> {
        self.kind.as_deref().and_then(EntityKind::new)
    }

    /// Whether the entity is a person: the person entity type, or the
    /// `person` kind.
    #[must_use]
    pub fn is_person(&self) -> bool {
        self.entity_type() == EntityType::PERSON_ID
            || self.kind().is_some_and(|kind| kind.is_person())
    }

    #[must_use]
    pub fn entity_id(&self) -> EntityId {
        EntityId::from(self.entity_id_bytes)
    }

    /// The owning namespace (tenant) of this entity.
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        NamespaceId::from(self.namespace_id)
    }

    /// The owning space of this entity.
    #[must_use]
    pub fn space_id(&self) -> SpaceId {
        SpaceId::from(self.space_id_bytes)
    }

    /// The `(namespace, space)` scope this entity belongs to.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.namespace_id, self.space_id_bytes)
    }

    #[must_use]
    pub fn entity_type(&self) -> EntityTypeId {
        EntityTypeId::from(self.entity_type_id)
    }

    #[must_use]
    pub fn merged_into(&self) -> Option<EntityId> {
        self.merged_into_bytes.map(EntityId::from)
    }

    #[must_use]
    pub fn kb_ref(&self) -> Option<EntityId> {
        self.kb_ref_bytes.map(EntityId::from)
    }

    /// Whether this row's name tag is live. A knowledge-base entity has
    /// none, and neither does a row whose tag has been destroyed.
    #[must_use]
    pub fn has_name_tag(&self) -> bool {
        self.name_tag != NO_NAME_TAG
    }

    /// Whether every contributing subject has been erased.
    #[must_use]
    pub const fn is_orphaned(&self) -> bool {
        self.flags & flags::ORPHANED != 0
    }

    #[must_use]
    pub const fn is_tombstoned(&self) -> bool {
        self.flags & flags::TOMBSTONED != 0
    }

    /// Project this row to a [`brain_core::Entity`] for a read.
    ///
    /// `name` is what the entity's **earliest surviving mention** says.
    /// `None` renders the entity **unnamed**: `canonical_name`,
    /// `normalized_name` and both timestamps are `None`, `aliases` is empty
    /// and `mention_count` is `0`. That is what a read returns for an entity
    /// whose mentions are all archived or unrecoverable, and it is why the
    /// displayed name of an entity changes when the subject who first named
    /// it is erased. The row itself supplies neither a spelling nor a time,
    /// so nothing here stands in for them.
    #[must_use]
    pub fn render(&self, name: Option<&RenderedName>) -> Entity {
        let (canonical_name, aliases, attributes, mention_count, created, updated) = match name {
            Some(n) => (
                Some(n.canonical_name.clone()),
                n.aliases.clone(),
                n.attributes.clone(),
                n.mention_count,
                Some(n.first_recorded_at_unix_nanos),
                Some(n.last_recorded_at_unix_nanos),
            ),
            None => (None, Vec::new(), Vec::new(), 0, None, None),
        };
        Entity {
            id: self.entity_id(),
            entity_type: self.entity_type(),
            kind: self.kind(),
            normalized_name: canonical_name
                .as_deref()
                .map(crate::entity::ops::normalize_name),
            canonical_name,
            aliases,
            attributes: EntityAttributes(attributes),
            mention_count,
            created_at_unix_nanos: created,
            updated_at_unix_nanos: updated,
            merged_into: self.merged_into(),
            embedding_version: self.embedding_version,
            flags: self.flags,
        }
    }
}

/// What an entity's surviving mentions say about its name.
///
/// Assembled by a read from the mentions it can open: the earliest by
/// `recorded_at` supplies the canonical name, every other distinct
/// spelling becomes an alias.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RenderedName {
    /// The earliest surviving mention's spelling.
    pub canonical_name: String,
    /// The subject of the earliest surviving mention, `None` when that
    /// mention is the tenant's own, sealed under the space payload key.
    /// Anything derived from the canonical spelling is sealed under the same
    /// key, so erasing the subject makes both unreadable together.
    pub subject: Option<SubjectId>,
    /// Every other distinct spelling, earliest first.
    pub aliases: Vec<String>,
    /// The earliest surviving mention's attribute blob.
    pub attributes: Vec<u8>,
    /// How many distinct active memories cite the entity through a live
    /// citation of a readable spelling, whatever the spelling or subject.
    pub mention_count: u32,
    pub first_recorded_at_unix_nanos: u64,
    pub last_recorded_at_unix_nanos: u64,
}

pub fn put_name_binding(
    txn: &redb::WriteTransaction,
    table: &mut redb::Table<'_, ByNameTagKey, [u8; 16]>,
    key: ByNameTagKey,
    entity: [u8; 16],
) -> Result<(), redb::StorageError> {
    let previous = table.insert(key, entity)?.map(|value| value.value());
    if previous.is_none() {
        update_binding_count(txn, key, false, true)?;
    }
    if previous != Some(entity) {
        if let Some(previous) = previous {
            track_name_binding(txn, key, previous)?;
        }
        track_name_binding(txn, key, entity)?;
    }
    Ok(())
}

pub fn remove_name_binding(
    txn: &redb::WriteTransaction,
    table: &mut redb::Table<'_, ByNameTagKey, [u8; 16]>,
    key: ByNameTagKey,
) -> Result<(), redb::StorageError> {
    if let Some(previous) = table.remove(key)? {
        track_name_binding(txn, key, previous.value())?;
        update_binding_count(txn, key, false, false)?;
    }
    Ok(())
}

fn update_binding_count(
    txn: &redb::WriteTransaction,
    (namespace, space, kind, tag): ByNameTagKey,
    alias: bool,
    insert: bool,
) -> Result<(), redb::StorageError> {
    use crate::space_stats::{IndexPrefix, PrefixWriter};
    let binding = Some((EntityTypeId::from(kind), Some(tag)));
    let prefix = if alias {
        IndexPrefix::EntityAlias(binding)
    } else {
        IndexPrefix::EntityName(binding)
    };
    PrefixWriter::open(txn)?.change(RowScope::from_bytes(namespace, space), prefix, insert)
}

fn track_name_binding(
    txn: &redb::WriteTransaction,
    (namespace, space, entity_type, name_tag): ByNameTagKey,
    entity: [u8; 16],
) -> Result<(), redb::StorageError> {
    crate::snapshot::GraphVersionEdits::track(
        txn,
        RowScope::from_bytes(namespace, space),
        crate::VersionRow::EntityName {
            entity_type: EntityTypeId::from(entity_type),
            name_tag,
            entity: EntityId::from_bytes(entity),
        },
    )
    .map_err(crate::snapshot::version_storage_error)
}

pub fn put_alias_binding(
    txn: &redb::WriteTransaction,
    key: AliasTagKey,
) -> Result<(), redb::StorageError> {
    let mut table = txn
        .open_table(ENTITY_ALIAS_TAGS_TABLE)
        .map_err(crate::snapshot::version_storage_error)?;
    if table.insert(key, ())?.is_none() {
        track_alias_binding(txn, key, true)?;
    }
    Ok(())
}

pub fn track_alias_binding(
    txn: &redb::WriteTransaction,
    (namespace, space, entity_type, name_tag, entity): AliasTagKey,
    insert: bool,
) -> Result<(), redb::StorageError> {
    update_binding_count(txn, (namespace, space, entity_type, name_tag), true, insert)?;
    crate::snapshot::GraphVersionEdits::track(
        txn,
        RowScope::from_bytes(namespace, space),
        crate::VersionRow::Alias {
            entity_type: EntityTypeId::from(entity_type),
            name_tag,
            entity: EntityId::from_bytes(entity),
        },
    )
    .map_err(crate::snapshot::version_storage_error)
}

/// Codec for retained entity identity rows. Spellings and attributes stay
/// in their custody-bound mention rows.
pub struct EntityVersion;

impl EntityVersion {
    pub fn open(
        image: &crate::VersionImage<'_>,
    ) -> Result<EntityMetadata, crate::VersionStoreError> {
        let header = image.header();
        let id = header.id();
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(image.payload().len());
        aligned.extend_from_slice(image.payload());
        let row = rkyv::from_bytes::<EntityMetadata, rkyv::rancor::Error>(&aligned)
            .map_err(crate::snapshot::version_storage_error)?;
        if id.row() != crate::VersionRow::Entity(row.entity_id())
            || id.scope() != row.scope()
            || header.disposition() != row.version_disposition()
        {
            return Err(crate::VersionStoreError::Corrupt("entity image identity"));
        }
        Ok(row)
    }

    pub fn publish(
        writer: &mut crate::VersionWriter<'_>,
        record: crate::RecordStamp,
        row: &EntityMetadata,
    ) -> Result<(), crate::VersionStoreError> {
        let archive = rkyv::to_bytes::<rkyv::rancor::Error>(row)
            .map_err(crate::snapshot::version_storage_error)?;
        writer.put_changed(
            record,
            crate::VersionRow::Entity(row.entity_id()),
            brain_core::nodes::relation::ValidityInterval::open_from(None),
            row.version_disposition(),
            &archive,
        )
    }
}

impl EntityMetadata {
    fn version_disposition(&self) -> crate::VersionDisposition {
        if self.is_tombstoned() || self.is_orphaned() {
            crate::VersionDisposition::Tombstone { reason: 0 }
        } else {
            crate::VersionDisposition::Value
        }
    }
}

impl_redb_rkyv_value!(EntityMetadata, "brain_metadata::EntityMetadata");

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity_mention::{InMemoryEntityKeys, NameTagKey, KEY_LEN};
    use crate::tables::fresh_db;
    use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};

    /// Fixed test scope: system namespace + a stable test space.
    fn test_scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn tag(name: &str) -> NameTag {
        InMemoryEntityKeys::new([5u8; KEY_LEN])
            .name_tag(crate::TagGeneration::FIRST, EntityTypeId::from(1), name)
            .unwrap()
    }

    #[test]
    fn an_entity_is_known_only_when_its_row_says_confirmed() {
        let row = EntityMetadata::new_identity(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            tag("standby generator"),
        );
        assert_eq!(
            EntityStanding::of_row(Some(&row)),
            EntityStanding::Confirmed
        );
        let opened = row.opened(OpenIdentity::Described);
        assert_eq!(EntityStanding::of_row(Some(&opened)), EntityStanding::Open);
        assert_eq!(
            EntityStanding::of_row(None),
            EntityStanding::Open,
            "a row the reader cannot read is not known"
        );
    }

    #[test]
    fn an_entity_row_carries_no_name_and_no_subject() {
        // The whole point of the identity row: nothing on it is a
        // spelling and nothing on it names a subject, so an erasure has
        // no plaintext here to leave behind. Asserted over the rkyv
        // image, because a field that round-trips is a field that is
        // stored.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let id = EntityId::new();
        let row = EntityMetadata::new_identity(
            id,
            test_scope(),
            EntityTypeId::from(1),
            tag("priya patel"),
        );
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITIES_TABLE).unwrap();
            t.insert(&row.entity_id_bytes, &row).unwrap();
        }
        wtxn.commit().unwrap();

        // Serialize the stored row and prove no spelling is in its
        // bytes. The tag is a digest, so the name cannot be read back
        // out of it.
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&row).unwrap();
        assert!(
            !bytes.windows(5).any(|w| w == b"priya"),
            "the stored identity row must contain no spelling of the name"
        );

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITIES_TABLE).unwrap();
        let got = t.get(&id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(got, row);
        assert_eq!(got.entity_id(), id);
        assert!(got.has_name_tag());
    }

    #[test]
    fn an_unnamed_row_renders_without_a_name() {
        // An entity with no surviving mention is returned unnamed, not
        // with a stale name and not as an error.
        let row = EntityMetadata::new_identity(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            tag("acme corp"),
        );
        let e = row.render(None);
        assert_eq!(e.canonical_name, None);
        assert_eq!(e.normalized_name, None);
        // Truthful zeros: an unnamed entity has no readable spelling.
        assert!(e.aliases.is_empty());
        assert_eq!(e.mention_count, 0);
        // The identity row records no time, so neither timestamp is claimed.
        assert_eq!(e.created_at_unix_nanos, None);
        assert_eq!(e.updated_at_unix_nanos, None);
    }

    #[test]
    fn an_empty_name_renders_apart_from_no_name() {
        // A mention that spells `""` is a name, and must not read as the
        // absence of one.
        let row = EntityMetadata::new_identity(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            tag(""),
        );
        let empty = RenderedName {
            canonical_name: String::new(),
            subject: None,
            aliases: Vec::new(),
            attributes: Vec::new(),
            mention_count: 1,
            first_recorded_at_unix_nanos: 100,
            last_recorded_at_unix_nanos: 100,
        };
        let named_empty = row.render(Some(&empty));
        let unnamed = row.render(None);
        assert_eq!(named_empty.canonical_name.as_deref(), Some(""));
        assert_eq!(named_empty.created_at_unix_nanos, Some(100));
        assert_ne!(named_empty.canonical_name, unnamed.canonical_name);
        assert_ne!(
            named_empty.created_at_unix_nanos,
            unnamed.created_at_unix_nanos
        );
    }

    #[test]
    fn a_named_row_renders_the_earliest_surviving_mention() {
        let row = EntityMetadata::new_identity(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            tag("acme corp"),
        );
        let name = RenderedName {
            canonical_name: "Acme Corp".into(),
            subject: None,
            aliases: vec!["ACME".into()],
            attributes: vec![1, 2],
            mention_count: 2,
            first_recorded_at_unix_nanos: 100,
            last_recorded_at_unix_nanos: 200,
        };
        let e = row.render(Some(&name));
        assert_eq!(e.canonical_name.as_deref(), Some("Acme Corp"));
        assert_eq!(e.normalized_name.as_deref(), Some("acme corp"));
        assert_eq!(e.aliases, vec!["ACME".to_string()]);
        assert_eq!(e.attributes.as_bytes(), &[1, 2]);
        assert_eq!(e.mention_count, 2);
        assert_eq!(e.created_at_unix_nanos, Some(100));
        assert_eq!(e.updated_at_unix_nanos, Some(200));
    }

    #[test]
    fn name_tag_index_is_single_valued_per_scope_and_type() {
        // One tag, one id: this index row IS the §6b constraint, so a
        // second insert at the same key must displace rather than
        // coexist. The CRUD layer refuses before it gets here; this is
        // the store-level property it relies on.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let first = EntityId::new();
        let second = EntityId::new();
        let s = test_scope();
        let key = (s.namespace_id, s.space_id_bytes, 1u32, tag("priya patel"));

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE).unwrap();
            t.insert(&key, &first.to_bytes()).unwrap();
            t.insert(&key, &second.to_bytes()).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_BY_NAME_TAG_TABLE).unwrap();
        assert_eq!(t.len().unwrap(), 1);
        assert_eq!(
            EntityId::from(t.get(&key).unwrap().unwrap().value()),
            second
        );
    }

    #[test]
    fn alias_tag_index_is_multi_valued() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let id_a = EntityId::new();
        let id_b = EntityId::new();
        let s = test_scope();
        let t_alias = tag("p patel");
        let k_a = (
            s.namespace_id,
            s.space_id_bytes,
            1u32,
            t_alias,
            id_a.to_bytes(),
        );
        let k_b = (
            s.namespace_id,
            s.space_id_bytes,
            1u32,
            t_alias,
            id_b.to_bytes(),
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE).unwrap();
            t.insert(&k_a, &()).unwrap();
            t.insert(&k_b, &()).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_ALIAS_TAGS_TABLE).unwrap();
        assert!(t.get(&k_a).unwrap().is_some());
        assert!(t.get(&k_b).unwrap().is_some());
    }

    #[test]
    fn trigrams_index_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let id = EntityId::new();
        let s = test_scope();
        // Trigram component is `[u8; 3]`, not `&str`.
        let key = (
            s.namespace_id,
            s.space_id_bytes,
            1u32,
            *b"pri",
            id.to_bytes(),
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_TRIGRAMS_TABLE).unwrap();
            t.insert(&key, &()).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TRIGRAMS_TABLE).unwrap();
        assert!(t.get(&key).unwrap().is_some());
    }
}
