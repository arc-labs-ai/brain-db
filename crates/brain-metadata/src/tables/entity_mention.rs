//! Entity mentions — the only place an entity's name is stored.
//!
//! An entity row is an identity row: id, type, name tag, optional
//! `kb_ref`. Every spelling of the name lives here instead, on a
//! **mention**, whose payload is sealed under whichever key the mention's
//! own subject column names. A read renders an entity by its earliest
//! surviving mention by first-seen time and creation sequence. An entity with
//! no surviving mention is unnamed.
//!
//! ## Which key seals a mention
//!
//! The mention row's **subject column** decides, and nothing else does —
//! the same rule [`crate::tables::memory_payload`] states for a memory's
//! three payloads.
//!
//! - A mention that names a subject is sealed under that subject's data
//!   key, and that subject's erasure both destroys the key and removes
//!   the row.
//! - A tenant mention names **no** subject. The name it carries is the
//!   tenant's, not one end user's, so it is sealed under the **space-level
//!   payload key** and no subject erasure reaches it. Every mention in a
//!   namespace's reserved KNOWLEDGE SPACE
//!   ([`crate::tables::scope::knowledge_space`]) is one, and so is a
//!   mention written with no end user in any other space.
//!
//! A tenant mention's subject column holds
//! [`SubjectId::KNOWLEDGE_BASE`], and [`EntityMentionRow::subject`]
//! reports that as `None`. No subject an application can name derives to
//! those bytes, so the all-zero band of
//! [`ENTITY_MENTIONS_BY_SUBJECT_TABLE`] is a band **no erasure sweep can
//! range over**: [`mentions_of_subject_bounds`] takes a real subject, and
//! an erasure never carries one that is not. The mention therefore stays
//! enumerable by entity and by memory — a read still names the entity, a
//! `FORGET` still archives it — while being unreachable from the one
//! enumeration that destroys rows.
//!
//! ## Why the name cannot live on the row
//!
//! A canonical name is unique within `(space, entity type)`, and a
//! uniqueness constraint over many subjects needs a key both writes can
//! compute. Per-subject data keys cannot give one — the same name sealed
//! under two subjects' keys is two different ciphertexts — so the
//! constraint runs over a **name tag**: a keyed digest of the entity
//! type and the normalised name under a key held per space. The tag is
//! comparable across every subject in the space, which is exactly why no
//! subject-key destruction reaches it; it dies with the entity row that
//! holds it.
//!
//! That key is the name-tag MAC key derived from the space key
//! ([`NameTagKey`]); it is read from the keystore by
//! [`crate::entity::keys::KeystoreEntityKeys`], and it dies with the
//! space key a purge destroys first.
//!
//! A tag is engine-internal and is emitted on no surface.
//!
//! ## What a mention guarantees
//!
//! - The spelling of an attributed mention is readable only to a holder
//!   of the writing subject's data key. Destroying that key makes every
//!   mention of that subject, live and archived, unreadable at once.
//! - The spelling of a knowledge-space mention is readable to every key
//!   in the space and dies only with the space. That is **cover, not
//!   erasure**, and it is the point: a tenant-level name must not be
//!   destroyable by one end user's erasure request.
//! - The seal binds the entity, subject, citing memory, first-seen time
//!   and scope, so a ciphertext cannot move to another entity, subject, memory
//!   or space and still open.
//! - An archived mention is ciphertext under a live key and is
//!   restorable, so residency is not recoverability: an entity whose
//!   mentions are all archived still has a name to restore and is not
//!   collected.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::Bound::{Excluded, Included};

use brain_core::derivation_order::ClaimOrigin;
use brain_core::{EntityId, EntityTypeId, MemoryId};
use brain_crypto::{generate_kek, Binding, CryptoError, KeyRing, SealedSecret};
use brain_storage::SpaceIdentity;
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, ReadableTableMetadata, StorageError, Table,
    TableDefinition, TableError, TableHandle, WriteTransaction,
};
use zeroize::Zeroizing;

use crate::impl_redb_rkyv_value;
use crate::row_aad::{push_hex, RowBinding, SPACE_KEYED};
use crate::space_stats::{record_entity_facet_change, SpaceStatsError};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::memory_counts::{apply_memory_count_delta, MemoryCountDelta, MemoryCountError};
use crate::tables::scope::RowScope;

#[path = "../space_derivation/inventory.rs"]
mod inventory;
pub use inventory::{
    AnswerTypeCandidate, CueStatement, InventoryBudget, InventoryLookupError, InventoryMatch,
    LabelFold, LinkEnd, RelationLink, ScopedRecallInventory, StatedText, StoredEntityClass,
    StoredValue,
};

// ---------------------------------------------------------------------------
// Subject identity.
// ---------------------------------------------------------------------------

/// A subject — the end user, agent or service account a row belongs to.
///
/// The one definition lives in `brain_core`, because the domain types
/// (`Relation`) carry it and `brain-core` cannot depend on this crate. It is
/// re-exported here so this module's path stays the one the entity graph
/// imports it from.
///
/// A mention, and the relation rows a subject's memory asserted, are the
/// two row classes the entity graph keys on a subject.
pub use brain_core::SubjectId;

// ---------------------------------------------------------------------------
// Name tags.
// ---------------------------------------------------------------------------

/// Bytes in a name tag.
pub const NAME_TAG_LEN: usize = 32;

/// A keyed digest of `(entity type, normalised name)` under a key held
/// per space. The uniqueness constraint that makes a canonical name
/// unique within `(space, entity type)` runs over this, never over the
/// name.
pub type NameTag = [u8; NAME_TAG_LEN];

/// The tag of an entity that carries none — a knowledge-base entity,
/// whose name is in the clear, and a row mid-collection.
pub const NO_NAME_TAG: NameTag = [0u8; NAME_TAG_LEN];

/// Domain separator for the name-tag MAC. The entity type is
/// length-prefixed into the preimage so `(type 1, "ab")` and
/// `(type 11, "b")` cannot collide.
const NAME_TAG_DOMAIN: &[u8] = b"brain:entity-name-tag";

/// Bytes in a space key or a subject data key.
pub const KEY_LEN: usize = 32;

/// The name-tag MAC key the keystore derives is exactly the key this
/// layer's MAC takes, so the real key drops into the existing
/// construction and no stored tag is re-derived. A change to either
/// length is a change to every stored tag and must fail to compile here
/// rather than silently void the uniqueness index.
const _: () = assert!(KEY_LEN == brain_crypto::NAME_TAG_MAC_KEY_LEN);

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// What can go wrong sealing or opening a mention.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum MentionKeyError {
    /// The subject's data key is not loaded — either never minted, or
    /// destroyed by an erasure. Indistinguishable on purpose: a caller
    /// learns that the mention is unreadable, not why.
    #[error("no data key for subject")]
    NoSubjectKey,

    /// The ciphertext did not open under the key the row names.
    #[error("mention did not open")]
    Unreadable,

    /// The space key is not loaded, so no tag is computable and no
    /// mention is readable. A space or namespace purge destroys the
    /// space key first, and this is what every later call sees.
    #[error("no space key")]
    NoSpaceKey,

    /// The row's subject column and the key its payload is sealed under
    /// disagree: a space-sealed payload on a row naming a subject, or a
    /// subject-sealed payload on a row naming none.
    ///
    /// Never repaired by reading the other way. A seal that could fall
    /// back to another key is not a seal, and the fallback that matters
    /// is the dangerous direction: opening a subject-sealed payload under
    /// the space key would put an erased end user's content back under a
    /// key no erasure reaches.
    #[error("payload keying does not match the row's subject column")]
    VariantMismatch,

    /// An erasure sweep was asked to run while the subject's data key
    /// is still loaded. Refused: a row must not be marked orphaned
    /// before the key destruction that orphaned it.
    #[error("subject data key is still live")]
    SubjectKeyStillLive,

    /// An erasure was asked to run against
    /// [`SubjectId::KNOWLEDGE_BASE`].
    ///
    /// Refused, and the refusal is the guarantee this whole split
    /// exists for. Those bytes are the subject column of every
    /// knowledge-space row — a name and an assertion that belong to the
    /// tenant and to no end user — so a sweep that accepted them would
    /// enumerate exactly the rows no erasure may reach, and destroy one
    /// tenant's shared knowledge on one end user's request. No
    /// application string derives this id, so no erasure request can
    /// carry it honestly.
    #[error("the knowledge-base subject is outside every erasure")]
    KnowledgeBaseSubject,

    /// The row belongs to a namespace's reserved knowledge space and the
    /// write named a contributing end user.
    ///
    /// Refused rather than re-keyed: a subject on a knowledge-space row
    /// would seal a tenant-level name under one end user's key, so that
    /// user's erasure would destroy the whole tenant's data. A row in any
    /// other space takes either kind of write: one naming an end user seals
    /// under that user's data key, and one naming none is the tenant's own
    /// and seals under the space-level payload key.
    #[error("the row's space and the write's subject disagree")]
    SubjectScopeMismatch,

    /// An erasure sweep was asked to run against a subject whose key
    /// does not open and whose destruction this key source cannot cite.
    /// Refused, and distinct from [`MentionKeyError::SubjectKeyStillLive`]
    /// because it sends the reader somewhere else entirely: a purged
    /// space, a keystore opened behind its destruction log, or a subject
    /// that never had a key.
    #[error("no destruction record for this subject's data key")]
    SubjectDestructionUnrecorded,

    /// The key source holds no name-tag key for the generation the
    /// snapshot's index is keyed under: a snapshot older than the
    /// generation the key source still serves, or a key source that never
    /// rotates asked for a generation past its first. A refusal, never a
    /// tag under another generation's key.
    #[error("no name-tag key for tag generation {generation}")]
    TagGenerationUnavailable { generation: u32 },
}

impl From<CryptoError> for MentionKeyError {
    fn from(_: CryptoError) -> Self {
        Self::Unreadable
    }
}

// ---------------------------------------------------------------------------
// The key sources, injected.
// ---------------------------------------------------------------------------

/// The MAC key for name tags.
///
/// The key tree puts this at the **space** level: a tag must be
/// comparable across every subject in one space, and nothing derived
/// from a subject's key is — any index key that lets one write find
/// another's row must be computable by both, so it sits at or above
/// space scope by necessity.
///
/// In production the key is the space key's name-tag subkey, read from
/// the keystore by [`crate::entity::keys::KeystoreEntityKeys`]. A space
/// with no key computes no tag: a missing space key is a refusal, never
/// a default.
///
/// Rotating the space key re-keys every stored tag under the next
/// generation in one logged operation ([`crate::entity::rotation`]). A tag
/// is computed under the [`TagGeneration`] the snapshot it reads or writes
/// records, so a lookup and the index it probes always agree on the key.
pub trait NameTagKey {
    /// The tag of `(entity_type, normalized_name)` under `generation` of
    /// the space's name-tag key. The caller normalises first: two spellings
    /// that normalise alike produce one tag and are therefore one entity.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] once the key is gone — after a
    /// space or namespace purge no tag is computable at all;
    /// [`MentionKeyError::TagGenerationUnavailable`] for a generation this
    /// source does not serve.
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError>;
}

/// The generation of a space's name-tag key its stored tags are keyed
/// under, as one snapshot of the store records it.
///
/// A space starts on [`TagGeneration::FIRST`]; each applied key rotation
/// moves it to the generation the rotation activates. Read it from the
/// snapshot a tag is computed for ([`crate::entity::rotation::TagSnapshot`]),
/// never from the key source: the key source's active generation and a
/// snapshot's index can differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TagGeneration(u32);

impl TagGeneration {
    /// The generation a space's key is minted on.
    pub const FIRST: Self = Self(1);

    /// The generation the keystore numbers `generation`.
    #[must_use]
    pub const fn from_keystore(generation: u32) -> Self {
        Self(generation)
    }

    /// The keystore's number for this generation.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Refuses every generation but the first: what a key source that never
    /// rotates answers.
    ///
    /// # Errors
    /// [`MentionKeyError::TagGenerationUnavailable`] past the first.
    pub fn require_first(self) -> Result<(), MentionKeyError> {
        if self == Self::FIRST {
            Ok(())
        } else {
            Err(MentionKeyError::TagGenerationUnavailable { generation: self.0 })
        }
    }
}

/// What a key source can say about one subject's data key.
///
/// Three answers rather than two, because erasure phase 1's live-store
/// half may run only against a **recorded destruction**. "The key does
/// not open" is not that record: a purged space, a keystore opened
/// behind its destruction log and a namespace with no key material all
/// answer the same way, and a sweep that read them as erasures would
/// strip the live store of every subject in the namespace with no
/// destruction record to justify one row of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectKeyState {
    /// The key is wrapped and unwrappable. Phase 1 is refused: a row
    /// must not be marked orphaned before the guarantee that orphaned it
    /// exists.
    Live,
    /// A destruction record names this key, and the key source can cite
    /// it. The only answer phase 1 proceeds on.
    Erased,
    /// The key does not open and this source cannot cite a destruction
    /// for it — never minted, a purged parent, or a source with no
    /// tombstone to read. Phase 1 is refused.
    Unknown,
}

/// The per-subject data keys mentions are sealed under.
///
/// Backed in production by the keystore's wrapped data keys, which are
/// 256-bit stored random and never derived from anything a destruction
/// cannot reach: a derived key cannot be destroyed without destroying
/// every other subject with it, which would make crypto-shredding a
/// no-op.
pub trait SubjectDataKeys {
    /// Whether this subject's mentions can still be opened. Erasure
    /// phase 1 destroys the key first, and the entity sweep refuses to
    /// run while this still answers `true` — a row must not be marked
    /// orphaned before the guarantee that orphaned it exists.
    fn holds_subject(&self, subject: SubjectId) -> bool;

    /// Whether a destruction record justifies erasing this subject's
    /// live-store residue.
    ///
    /// The default answers [`SubjectKeyState::Unknown`] for every key
    /// this source cannot open, because a source with no destruction log
    /// to read has no evidence to offer. It is deliberately the
    /// conservative half: a key source that cannot cite a destruction
    /// never reports one, so no sweep ever acts without evidence, and a
    /// source that *can* cite one overrides this.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        if self.holds_subject(subject) {
            SubjectKeyState::Live
        } else {
            SubjectKeyState::Unknown
        }
    }

    /// Seal any row payload under `subject`'s data key, bound to the
    /// scope-qualified row id and row class `aad` renders.
    ///
    /// This is the one sealing primitive. Every payload class beneath a
    /// subject data key — a mention's spelling, a memory's text, a
    /// memory's write-artifact bundle — goes through it, and the class is
    /// in the associated data, so two payloads on one row do not open as
    /// each other.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] if the key is absent or
    /// destroyed; [`MentionKeyError::Unreadable`] if the AEAD fails.
    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError>;

    /// Open a row payload sealed under `subject`'s data key.
    ///
    /// Coarse by design, exactly as the mention path is: a wrong key, a
    /// tampered row and a payload sealed for another row are one value,
    /// because distinguishing them answers questions about data the
    /// caller is not entitled to (**I5**).
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] if the key is absent or
    /// destroyed; [`MentionKeyError::Unreadable`] for a wrong key, a
    /// tampered row, or a seal made for another row or class.
    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError>;

    /// A keyed digest under `subject`'s data key — the index key for a
    /// lookup derived from that subject's own payload.
    ///
    /// A bare content hash is a membership oracle: anyone who can compute
    /// the digest of a guess can test whether that text was ever processed,
    /// and the digest outlives the key that was supposed to reach it
    /// (§4c rule 1, **I4**). A probe against a keyed digest needs the key,
    /// so destroying the key closes the oracle together with the content.
    ///
    /// `aad` is the binding carried by the sealed payload this digest
    /// indexes, so a key source serving several namespaces through one
    /// handle resolves the key tree exactly as it does for a seal.
    /// `domain` separates one keyed-digest user from another under one key.
    ///
    /// The default **refuses**, and never falls back to an unkeyed hash. A
    /// source holding no material for this subject computes no digest, and
    /// a caller left without an index key has to treat the lookup as
    /// unavailable — substituting a bare hash is the defect this method
    /// exists to remove.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] when the key is absent, destroyed,
    /// or this source holds no material for it.
    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        let _ = (subject, aad, domain, preimage);
        Err(MentionKeyError::NoSubjectKey)
    }

    /// Whether this scope's **space-level payload key** can still be
    /// opened.
    ///
    /// The predicate a space purge turns off. No crypto, so it is a
    /// question and not an attempt, and it never mints: a probe that
    /// created the key it was asked about would make the purge's cover
    /// unobservable.
    fn holds_space_payload_key(&self) -> bool;

    /// Seal a row payload under the **space-level payload key** — §3c's
    /// sibling of the subject data key, for the payload classes of a row
    /// that names no contributing end user.
    ///
    /// It supplies **cover, never erasure**. The key is wrapped under the
    /// space key, so a space purge destroys it and the payload dies with
    /// the space — the same cover §6b's name tags have. No subject
    /// erasure reaches it, which is why **I4** keeps this class in the
    /// not-reached column and only its stated cover improves.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] when the scope has no key, the
    /// space was purged, or this source holds no key material. A payload
    /// that cannot be sealed is refused; there is no fallback to
    /// plaintext.
    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError>;

    /// Open a row payload sealed under the space-level payload key.
    ///
    /// Coarse exactly as the subject path is: a wrong key, a tampered row
    /// and a payload sealed for another row are one value (**I5**).
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] after a purge or with no key
    /// material; [`MentionKeyError::Unreadable`] for a wrong key, a
    /// tampered row, or a seal made for another row or class.
    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError>;

    /// Seal a mention payload under whichever key the row's subject
    /// column names, bound to the mention's own scope-qualified key.
    ///
    /// `subject` is the row's column, not the caller's identity: a
    /// mention that names one seals under that subject's data key, and a
    /// mention that names none — a knowledge-space mention — seals under
    /// the space-level payload key.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] if the named subject's key is
    /// absent or destroyed; [`MentionKeyError::NoSpaceKey`] if the row
    /// names no subject and the space-level payload key is absent or
    /// purged; [`MentionKeyError::Unreadable`] if the AEAD fails. A
    /// payload that cannot be sealed is refused, never downgraded to
    /// plaintext.
    fn seal_mention(
        &self,
        subject: Option<SubjectId>,
        aad: &MentionAad,
        plaintext: &[u8],
    ) -> Result<MentionSeal, MentionKeyError> {
        match subject {
            Some(subject) => Ok(MentionSeal::Subject(self.seal_subject_payload(
                subject,
                aad.as_row_aad(),
                plaintext,
            )?)),
            None => Ok(MentionSeal::Space(
                self.seal_space_payload(aad.as_row_aad(), plaintext)?,
            )),
        }
    }

    /// Open a mention payload under the key its row's subject column
    /// names.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSubjectKey`] if the named subject's key is
    /// absent or destroyed — which, after an erasure, is the guarantee
    /// holding; [`MentionKeyError::NoSpaceKey`] after a purge destroyed
    /// the space-level payload key; [`MentionKeyError::Unreadable`] for a
    /// wrong key, a tampered row, or a seal made for another mention;
    /// [`MentionKeyError::VariantMismatch`] when the stored payload's
    /// keying and the row's subject column disagree.
    fn open_mention(
        &self,
        subject: Option<SubjectId>,
        aad: &MentionAad,
        sealed: &MentionSeal,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        match (subject, sealed) {
            (Some(subject), MentionSeal::Subject(sealed)) => {
                self.open_subject_payload(subject, aad.as_row_aad(), sealed)
            }
            (None, MentionSeal::Space(sealed)) => self.open_space_payload(aad.as_row_aad(), sealed),
            (Some(_), MentionSeal::Space(_)) | (None, MentionSeal::Subject(_)) => {
                Err(MentionKeyError::VariantMismatch)
            }
        }
    }
}

/// One mention's payload as it is stored.
///
/// Two variants for two **keys**, not two formats of one class. Which one
/// a row may hold is a function of that row's subject column, so a reader
/// never chooses between them and a tampered row cannot be read as the
/// other. Neither is plaintext.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub enum MentionSeal {
    /// Sealed under the row's subject data key. Reached by that subject's
    /// erasure, which destroys the key and removes the row.
    Subject(SealedSecret),
    /// Sealed under the **space-level payload key**, because the row names
    /// no contributing end user: the write was the tenant's own, which is
    /// every write in the namespace's reserved knowledge space and a write
    /// with no end user in any other space.
    ///
    /// Cover, not erasure: a space purge destroys the space key this one
    /// is wrapped under, and no subject erasure reaches it.
    Space(SealedSecret),
}

impl MentionSeal {
    /// The ciphertext, whichever key it is under. For a caller that moves
    /// or copies a sealed payload without opening it.
    #[must_use]
    pub const fn sealed(&self) -> &SealedSecret {
        match self {
            Self::Subject(s) | Self::Space(s) => s,
        }
    }

    /// Whether this payload is under the space-level payload key, and so
    /// outside the reach of every subject erasure.
    #[must_use]
    pub const fn is_space_keyed(&self) -> bool {
        matches!(self, Self::Space(_))
    }
}

/// Everything the entity layer reads from the key tree. One handle, so a
/// call site takes one parameter rather than two.
pub trait EntityKeys: NameTagKey + SubjectDataKeys {}

impl<T: NameTagKey + SubjectDataKeys> EntityKeys for T {}

/// One space's entity keys, shared by every caller of that space.
pub type SpaceEntityKeys = std::sync::Arc<dyn EntityKeys + Send + Sync>;

/// Where a store's entity keys come from: one key tree per
/// `(namespace, space)`.
///
/// A name tag, a subject data key and a space payload key all hang under
/// their space's key, so every entity operation asks for the keys of the
/// one space it touches, and no two spaces share a tag key or a data key.
pub trait EntityKeySource: Send + Sync {
    /// The entity keys of the space `scope` names.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] when the space has no live key: it
    /// was never provisioned or its key was destroyed by a purge.
    fn space_keys(&self, scope: RowScope) -> Result<SpaceEntityKeys, MentionKeyError>;
}

/// One key tree answering for every space of a store.
///
/// **A test fixture, not a key source.** Every space it serves shares one
/// tag key and one set of subject data keys, so nothing on it proves that
/// two spaces are keyed apart. Production stores are keyed by a source
/// that hands each space its own tree.
pub struct EveryScopeEntityKeys(SpaceEntityKeys);

impl EveryScopeEntityKeys {
    /// Serve `keys` for every space.
    #[must_use]
    pub fn new(keys: SpaceEntityKeys) -> Self {
        Self(keys)
    }
}

impl std::fmt::Debug for EveryScopeEntityKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EveryScopeEntityKeys")
            .finish_non_exhaustive()
    }
}

impl EntityKeySource for EveryScopeEntityKeys {
    fn space_keys(&self, _scope: RowScope) -> Result<SpaceEntityKeys, MentionKeyError> {
        Ok(std::sync::Arc::clone(&self.0))
    }
}

/// An in-process [`EntityKeys`] holding its key material in memory.
///
/// **A test fixture, not a key source.** The production key source is
/// [`crate::entity::keys::KeystoreEntityKeys`], which takes the name-tag
/// MAC key from the space key and every subject data key from the
/// keystore's wrapped slots. This one is minted and held in process, so
/// a destruction here is not a destruction record and proves nothing;
/// what it buys a test is a fixed tag key, which a random one would not
/// give.
///
/// What it is faithful to is the shape every test depends on: a tag is
/// comparable across subjects within one space and across no two spaces,
/// a mention opens only under its own subject's key and only against its
/// own associated data, and destroying a key makes every mention of that
/// subject — live and archived — unreadable at once.
pub struct InMemoryEntityKeys {
    tag_key: Option<Zeroizing<[u8; KEY_LEN]>>,
    /// The space-level payload key (§3c): the sibling of the subject data
    /// keys below, for a row that names no contributing end user.
    ///
    /// Held from construction and dropped by
    /// [`InMemoryEntityKeys::destroy_space`] and by nothing else, which is
    /// the whole of the shape it stands in for: a space purge reaches it
    /// and no subject erasure does.
    space_payload: Option<Zeroizing<[u8; KEY_LEN]>>,
    dks: BTreeMap<[u8; 16], Zeroizing<[u8; KEY_LEN]>>,
    /// The subjects this fixture destroyed a key for, standing in for
    /// the keystore's durable tombstones. Separate from the absence of a
    /// key, because the absence is what a purge and a never-minted
    /// subject also look like and erasure phase 1 refuses to run against
    /// either.
    destroyed: std::collections::BTreeSet<[u8; 16]>,
}

impl std::fmt::Debug for InMemoryEntityKeys {
    /// Prints shape only. A `Debug` that rendered key material would put
    /// it in any log line that formats a keyring.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryEntityKeys")
            .field("tag_key", &self.tag_key.is_some())
            .field("space_payload", &self.space_payload.is_some())
            .field("subjects", &self.dks.len())
            .finish()
    }
}

impl InMemoryEntityKeys {
    /// A key source whose name tags are keyed by `tag_key`, holding no
    /// subject keys yet.
    #[must_use]
    pub fn new(tag_key: [u8; KEY_LEN]) -> Self {
        // The space payload key is a fixed transform of the tag key rather
        // than fresh randomness, for the same reason the tag key itself is
        // fixed: two handles built from one fixture key must agree, which a
        // random one would not. Production's is 256-bit stored random
        // wrapped under the space key, and the two are DISTINCT keys here
        // as well, so a payload cannot open under the tag key.
        let mut payload = tag_key;
        for b in &mut payload {
            *b = !*b;
        }
        Self {
            tag_key: Some(Zeroizing::new(tag_key)),
            space_payload: Some(Zeroizing::new(payload)),
            dks: BTreeMap::new(),
            destroyed: std::collections::BTreeSet::new(),
        }
    }

    /// A key source with a freshly generated tag key.
    ///
    /// # Errors
    /// [`CryptoError`] if the system random source fails.
    pub fn generate() -> Result<Self, CryptoError> {
        Ok(Self::new(*generate_kek()?))
    }

    /// Load a subject's data key.
    ///
    /// Refuses an erased subject, as the keystore refuses to wrap into a
    /// tombstoned slot: an erased subject is never re-created in its own
    /// slot, so a later write that reaches for its key gets a refusal
    /// rather than a second life for the same subject id.
    pub fn admit_subject(&mut self, subject: SubjectId, dk: [u8; KEY_LEN]) {
        if self.destroyed.contains(&subject.to_bytes()) {
            return;
        }
        self.dks.insert(subject.to_bytes(), Zeroizing::new(dk));
    }

    /// Mint a subject's data key: 256-bit stored random, never derived.
    ///
    /// # Errors
    /// [`CryptoError`] if the system random source fails.
    pub fn mint_subject(&mut self, subject: SubjectId) -> Result<(), CryptoError> {
        let dk = generate_kek()?;
        self.admit_subject(subject, *dk);
        Ok(())
    }

    /// Destroy a subject's data key — erasure phase 1, as the entity
    /// layer observes it. Every mention of that subject, live and
    /// archived, becomes unreadable at once, which is why there is no
    /// grace window on an erasure.
    ///
    /// Returns whether a key was present. The destruction is recorded
    /// either way, so [`SubjectDataKeys::subject_key_state`] answers
    /// `Erased` from here on and a re-admission is refused.
    pub fn destroy_subject(&mut self, subject: SubjectId) -> bool {
        self.destroyed.insert(subject.to_bytes());
        self.dks.remove(&subject.to_bytes()).is_some()
    }

    /// Destroy the tag key and every subject key — a space or namespace
    /// purge. Afterwards no tag is computable and no mention is
    /// readable.
    pub fn destroy_space(&mut self) {
        self.tag_key = None;
        self.space_payload = None;
        self.dks.clear();
    }

    /// Whether the tag key is loaded.
    #[must_use]
    pub const fn holds_tag_key(&self) -> bool {
        self.tag_key.is_some()
    }

    /// The subjects whose keys are loaded.
    pub fn subjects(&self) -> impl Iterator<Item = SubjectId> + '_ {
        self.dks.keys().copied().map(SubjectId::from_bytes)
    }

    fn ring_for(&self, subject: SubjectId) -> Result<KeyRing, MentionKeyError> {
        let dk = self
            .dks
            .get(&subject.to_bytes())
            .ok_or(MentionKeyError::NoSubjectKey)?;
        Ok(KeyRing::new(0, dk.as_ref())?)
    }

    fn space_payload_ring(&self) -> Result<KeyRing, MentionKeyError> {
        let key = self
            .space_payload
            .as_ref()
            .ok_or(MentionKeyError::NoSpaceKey)?;
        Ok(KeyRing::new(0, key.as_ref())?)
    }
}

/// One generation only: an in-memory key never rotates.
impl NameTagKey for InMemoryEntityKeys {
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        generation.require_first()?;
        let key = self.tag_key.as_ref().ok_or(MentionKeyError::NoSpaceKey)?;
        Ok(name_tag_with(key, entity_type, normalized_name))
    }
}

impl SubjectDataKeys for InMemoryEntityKeys {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.dks.contains_key(&subject.to_bytes())
    }

    /// `Erased` only for a subject this fixture destroyed a key for. A
    /// purge ([`InMemoryEntityKeys::destroy_space`]) records no
    /// per-subject destruction, so every subject it emptied reads
    /// `Unknown` — which is what stops a purged space from looking like
    /// a namespace of erasures.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        if self.destroyed.contains(&subject.to_bytes()) {
            SubjectKeyState::Erased
        } else if self.holds_subject(subject) {
            SubjectKeyState::Live
        } else {
            SubjectKeyState::Unknown
        }
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        Ok(self.ring_for(subject)?.seal(plaintext, aad.binding())?)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        Ok(self.ring_for(subject)?.open(sealed, aad.binding())?)
    }

    /// Under the subject's own data key, as a keystore-backed source computes
    /// it, and none at all for a subject this fixture holds no key for — so a
    /// destroyed key closes the address together with the content.
    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        _aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        let material = self
            .dks
            .get(&subject.to_bytes())
            .ok_or(MentionKeyError::NoSubjectKey)?;
        Ok(subject_keyed_digest_with(material, domain, preimage))
    }

    fn holds_space_payload_key(&self) -> bool {
        self.space_payload.is_some()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        Ok(self.space_payload_ring()?.seal(plaintext, aad.binding())?)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        Ok(self.space_payload_ring()?.open(sealed, aad.binding())?)
    }
}

/// The subject a fixture entity is named by.
///
/// An entity cannot exist without a contributing subject, so a test or a
/// benchmark that only wants an entity to exist still has to name one.
/// This is that subject, and [`fixture_entity_keys`] is the key source
/// that can read what it wrote.
pub const FIXTURE_SUBJECT: SubjectId = SubjectId::from_bytes([0x11; 16]);

/// A key source for fixtures: a fixed name-tag key plus
/// [`FIXTURE_SUBJECT`]'s data key.
///
/// Fixed, not random, so a tag computed in one transaction matches one
/// computed in the next — which a random key would not, and which every
/// test of the uniqueness constraint depends on.
#[must_use]
pub fn fixture_entity_keys() -> InMemoryEntityKeys {
    let mut k = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
    k.admit_subject(FIXTURE_SUBJECT, [0x11; KEY_LEN]);
    k
}

/// A fixture key source that **mints a data key at a subject's first seal**,
/// the way production's own key source does.
///
/// [`fixture_entity_keys`] admits [`FIXTURE_SUBJECT`] and no other subject,
/// which is right for a test that asserts a refusal. It is wrong as the
/// default a whole fixture deployment seals under: production mints at the
/// first seal — the first moment the subject is known to the key tree — so a
/// fixture that refuses every other subject is **weaker than production**, and
/// a second credential's first write would refuse here while succeeding in a
/// real deployment.
///
/// Three rules it keeps, exactly as production's does:
///
/// - **`holds_subject` never mints.** It is the predicate erasure phase 1
///   turns on, so a probe that created the key it was asked about would make
///   the refusal meaningless.
/// - **Opening never mints.** A payload that will not open has no key, and
///   minting a fresh one would answer `Unreadable` where the truth is
///   `NoSubjectKey`.
/// - **A destroyed subject is not re-created.** `destroy_subject` records the
///   id, and a seal after it stays a refusal rather than silently starting a
///   second life for the same subject.
///
/// **A test fixture, not a key source.** The material is held in process, so a
/// destruction here is not a destruction record and proves nothing.
pub struct MintingFixtureKeys {
    inner: std::sync::RwLock<InMemoryEntityKeys>,
}

impl std::fmt::Debug for MintingFixtureKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MintingFixtureKeys").finish_non_exhaustive()
    }
}

impl Default for MintingFixtureKeys {
    fn default() -> Self {
        Self::new()
    }
}

impl MintingFixtureKeys {
    /// A source holding [`fixture_entity_keys`]' fixed tag key and
    /// [`FIXTURE_SUBJECT`]'s data key, minting any other subject on demand.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: std::sync::RwLock::new(fixture_entity_keys()),
        }
    }

    /// Destroy one subject's data key, as an erasure would. A later seal under
    /// it stays refused.
    pub fn destroy_subject(&self, subject: SubjectId) -> bool {
        self.inner
            .write()
            .expect("fixture key lock")
            .destroy_subject(subject)
    }
}

impl NameTagKey for MintingFixtureKeys {
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        self.inner.read().expect("fixture key lock").name_tag(
            generation,
            entity_type,
            normalized_name,
        )
    }
}

impl SubjectDataKeys for MintingFixtureKeys {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.inner
            .read()
            .expect("fixture key lock")
            .holds_subject(subject)
    }

    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        self.inner
            .read()
            .expect("fixture key lock")
            .subject_key_state(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        {
            let mut inner = self.inner.write().expect("fixture key lock");
            if !inner.holds_subject(subject)
                && inner.subject_key_state(subject) != SubjectKeyState::Erased
            {
                inner.mint_subject(subject)?;
            }
        }
        self.inner
            .read()
            .expect("fixture key lock")
            .seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner
            .read()
            .expect("fixture key lock")
            .open_subject_payload(subject, aad, sealed)
    }

    /// Forwarded, never minted: a digest is an address, and an address for a
    /// subject with no key is exactly what an erasure leaves.
    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        self.inner
            .read()
            .expect("fixture key lock")
            .subject_keyed_digest(subject, aad, domain, preimage)
    }

    /// Forwarded, not minted on demand: the inner fixture holds one from
    /// construction, exactly as a deployment holds one from the first
    /// unattributed write onward.
    fn holds_space_payload_key(&self) -> bool {
        self.inner
            .read()
            .expect("fixture key lock")
            .holds_space_payload_key()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.inner
            .read()
            .expect("fixture key lock")
            .seal_space_payload(aad, plaintext)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.inner
            .read()
            .expect("fixture key lock")
            .open_space_payload(aad, sealed)
    }
}

/// The name-tag MAC itself, factored out so any key source computes the
/// same tag from the same key.
///
/// The entity type is length-prefixed into the preimage so
/// `(type 1, "ab")` and `(type 11, "b")` cannot collide.
#[must_use]
pub fn name_tag_with(
    key: &[u8; KEY_LEN],
    entity_type: EntityTypeId,
    normalized_name: &str,
) -> NameTag {
    let mut preimage = Vec::with_capacity(NAME_TAG_DOMAIN.len() + 9 + normalized_name.len());
    preimage.extend_from_slice(NAME_TAG_DOMAIN);
    preimage.push(0);
    preimage.extend_from_slice(&entity_type.raw().to_be_bytes());
    preimage.extend_from_slice(
        &u32::try_from(normalized_name.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    preimage.extend_from_slice(normalized_name.as_bytes());
    *blake3::keyed_hash(key, &preimage).as_bytes()
}

/// Domain separator for every subject-keyed digest, whatever its caller's
/// own domain string is.
const SUBJECT_DIGEST_DOMAIN: &[u8] = b"brain:subject-keyed-digest";

/// Bytes in a subject-keyed digest.
pub const SUBJECT_DIGEST_LEN: usize = 32;

/// A keyed digest under one subject's data key, factored out so any key
/// source computes the same digest from the same key.
///
/// The caller's `domain` is length-prefixed and the content follows it
/// length-prefixed too, so no pair of `(domain, preimage)` can produce one
/// preimage with another pair's bytes.
#[must_use]
pub fn subject_keyed_digest_with(
    key: &[u8; KEY_LEN],
    domain: &str,
    preimage: &[u8],
) -> [u8; SUBJECT_DIGEST_LEN] {
    let mut buf =
        Vec::with_capacity(SUBJECT_DIGEST_DOMAIN.len() + domain.len() + preimage.len() + 9);
    buf.extend_from_slice(SUBJECT_DIGEST_DOMAIN);
    buf.push(0);
    buf.extend_from_slice(
        &u32::try_from(domain.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    buf.extend_from_slice(domain.as_bytes());
    buf.extend_from_slice(
        &u32::try_from(preimage.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    buf.extend_from_slice(preimage);
    *blake3::keyed_hash(key, &buf).as_bytes()
}

/// The associated data one sealed row payload authenticates: its
/// namespace, its scope-qualified row id, and the row class.
///
/// A ciphertext is bound to the exact row, subject, instant and scope it
/// was written for, so it cannot be relocated to another row and still
/// decrypt. The `purpose` separates two payload classes that share a row
/// id — a memory's text and the same memory's write-artifact bundle open
/// only as themselves.
pub struct RowAad {
    namespace: String,
    row: String,
    purpose: &'static str,
}

impl RowAad {
    /// A sealed payload on a row, bound to the scope-qualified row id the
    /// caller renders and to the row class `purpose` names.
    #[must_use]
    pub fn new(namespace: String, row: String, purpose: &'static str) -> Self {
        Self {
            namespace,
            row,
            purpose,
        }
    }

    /// The namespace this binding names.
    ///
    /// A key source that serves several namespaces through one handle reads
    /// it to pick the key tree the payload belongs to. Every payload class
    /// carries its namespace here, which is why a routing source is sound
    /// for a payload and not for a name tag: a tag's inputs name no
    /// namespace at all.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }
}

impl RowBinding for RowAad {
    fn binding(&self) -> Binding<'_> {
        Binding::row(&self.namespace, &self.row, self.purpose)
    }
}

/// Associated data for stable mention spelling or per-memory citation payloads.
pub struct MentionAad(RowAad);

/// The citation AAD uses the same key-routing rules as stable mention data,
/// but has its own constructor and row-class domain.
pub type MentionCitationAad = MentionAad;

impl MentionAad {
    /// Bind stable spelling data to the exact scope and spelling-row identity.
    #[must_use]
    pub fn stable(
        scope: RowScope,
        entity_id: EntityId,
        subject: Option<SubjectId>,
        recorded_at_unix_nanos: u64,
        sequence: MentionSequence,
    ) -> Self {
        let mut row = String::with_capacity(112);
        push_hex(&mut row, &scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &entity_id.to_bytes());
        row.push(':');
        match subject {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push(':');
        row.push_str(&recorded_at_unix_nanos.to_string());
        row.push(':');
        push_hex(&mut row, &sequence.to_key_bytes());
        Self(RowAad::new(
            scope.namespace_id.to_string(),
            row,
            "brain:entity-mention-spelling",
        ))
    }

    /// Bind a citation payload to its stable spelling and exact memory/session.
    #[must_use]
    pub fn citation(identity: MentionIdentity, citation: MentionCitation) -> Self {
        let mut row = String::with_capacity(160);
        push_hex(&mut row, &identity.scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &identity.entity_id.to_bytes());
        row.push(':');
        match identity.subject {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push(':');
        row.push_str(&identity.first_seen_at.to_string());
        row.push(':');
        push_hex(&mut row, &identity.sequence.to_key_bytes());
        row.push(':');
        push_hex(&mut row, &citation.memory_id.to_be_bytes());
        row.push(':');
        row.push_str(&citation.session.raw().to_string());
        row.push(':');
        row.push_str(&citation.recorded_at_unix_nanos.to_string());
        Self(RowAad::new(
            identity.scope.namespace_id.to_string(),
            row,
            "brain:entity-mention-citation",
        ))
    }

    /// The associated data for the row's identity and current citation.
    #[must_use]
    pub fn of_row(scope: RowScope, m: &EntityMentionRow) -> Self {
        Self::stable(
            scope,
            m.entity_id(),
            m.subject(),
            m.first_seen_at(),
            m.sequence(),
        )
    }

    /// The generic row binding this mention's class renders.
    #[must_use]
    pub fn as_row_aad(&self) -> &RowAad {
        &self.0
    }
}

// ---------------------------------------------------------------------------
// Tables.
// ---------------------------------------------------------------------------

/// `(namespace, space, entity_id, first_seen_at_unix_nanos, sequence)` → stable spelling.
///
/// A range scan over one entity yields mentions in first-seen order, with
/// equal times ordered by creation sequence.
pub type MentionKey = (u32, [u8; 16], [u8; 16], u64, [u8; 16]);

pub const ENTITY_MENTIONS_TABLE: TableDefinition<'static, MentionKey, EntityMentionRow> =
    TableDefinition::new("entity_mentions");

/// `(namespace, space, entity, first_seen, sequence, citing_memory)` → independent citation.
pub type MentionCitationKey = (u32, [u8; 16], [u8; 16], u64, [u8; 16], [u8; 16]);

pub const ENTITY_MENTION_CITATIONS_TABLE: TableDefinition<
    'static,
    MentionCitationKey,
    MentionCitationRow,
> = TableDefinition::new("entity_mention_citations");

/// `(namespace_id, space_id_bytes, subject, entity_id, first_seen_at,
/// sequence)` → `()`.
///
/// The enumeration an erasure walks: every mention a subject
/// contributed, in every entity, so phase 1 is an index walk rather than
/// a scan of the graph.
pub type MentionBySubjectKey = (u32, [u8; 16], [u8; 16], [u8; 16], u64, [u8; 16]);

pub const ENTITY_MENTIONS_BY_SUBJECT_TABLE: TableDefinition<'static, MentionBySubjectKey, ()> =
    TableDefinition::new("entity_mentions_by_subject");

/// `(namespace_id, space_id_bytes, citing_memory, entity_id, first_seen_at,
/// sequence)` → `()`.
///
/// The enumeration a `FORGET` walks: the mentions a memory cites,
/// which move to the archive with its text.
pub type MentionByMemoryKey = (u32, [u8; 16], [u8; 16], [u8; 16], u64, [u8; 16]);

pub const ENTITY_MENTIONS_BY_MEMORY_TABLE: TableDefinition<'static, MentionByMemoryKey, ()> =
    TableDefinition::new("entity_mentions_by_memory");

type EntityFacetKey = (u32, [u8; 16], [u8; 16]);
type EntityFacetMemberKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

const ENTITY_FACET_TOTALS: TableDefinition<EntityFacetKey, u64> =
    TableDefinition::new("entity_facet_totals");
const ENTITY_FACET_MEMBERS: TableDefinition<EntityFacetMemberKey, ()> =
    TableDefinition::new("entity_facet_members");

/// `(namespace, space, u64::MAX - distinct citing memories, entity)` → `()`.
///
/// The live entities of one space ordered by how many distinct memories cite
/// them, the most cited first and equal totals by entity id, so the most
/// mentioned entities of a space are a prefix range. A row holds exactly the
/// entity's facet total; an entity no memory cites, one merged into another
/// and a tombstoned one have no row.
pub type EntityMentionRankKey = (u32, [u8; 16], u64, [u8; 16]);

const ENTITY_MENTION_RANK: TableDefinition<EntityMentionRankKey, ()> =
    TableDefinition::new("entity_mention_rank");

pub fn materialize_entity_facets(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(ENTITY_FACET_TOTALS)?;
    txn.open_table(ENTITY_FACET_MEMBERS)?;
    txn.open_table(ENTITY_MENTION_RANK)?;
    Ok(())
}

pub fn validate_entity_facet_tables(txn: &ReadTransaction) -> Result<(), TableError> {
    txn.open_table(ENTITY_FACET_TOTALS)?;
    txn.open_table(ENTITY_FACET_MEMBERS)?;
    txn.open_table(ENTITY_MENTION_RANK)?;
    Ok(())
}

fn rank_key(scope: RowScope, total: u64, entity: EntityId) -> EntityMentionRankKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        u64::MAX - total,
        entity.to_bytes(),
    )
}

/// Whether `entity` takes a rank: it is neither merged into another nor
/// tombstoned. An entity with no row yet is ranked by its citations.
fn takes_rank(wtxn: &WriteTransaction, entity: EntityId) -> Result<bool, MentionStorageError> {
    Ok(!wtxn
        .open_table(ENTITIES_TABLE)?
        .get(entity.to_bytes())?
        .is_some_and(|row| {
            let row = row.value();
            row.is_tombstoned() || row.merged_into().is_some()
        }))
}

/// Moves `entity`'s rank from the facet total `from` to `to`, both counts of
/// distinct citing memories; a total of zero holds no row.
fn move_rank(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    from: u64,
    to: u64,
) -> Result<(), MentionStorageError> {
    let ranked = to > 0 && takes_rank(wtxn, entity)?;
    let mut rank = wtxn.open_table(ENTITY_MENTION_RANK)?;
    if from > 0 {
        rank.remove(rank_key(scope, from, entity))?;
    }
    if ranked {
        rank.insert(rank_key(scope, to, entity), ())?;
    }
    Ok(())
}

fn facet_total(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<u64, MentionStorageError> {
    Ok(wtxn
        .open_table(ENTITY_FACET_TOTALS)?
        .get((scope.namespace_id, scope.space_id_bytes, entity.to_bytes()))?
        .map_or(0, |row| row.value()))
}

/// Removes `entity` from its space's mention ranking: it was merged into
/// another entity or tombstoned. Its facet total is kept.
///
/// # Errors
/// Storage errors from the transaction.
pub fn unrank_entity(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<(), MentionStorageError> {
    let total = facet_total(wtxn, scope, entity)?;
    if total > 0 {
        wtxn.open_table(ENTITY_MENTION_RANK)?
            .remove(rank_key(scope, total, entity))?;
    }
    Ok(())
}

/// Ranks `entity` again by its facet total, once it is live again: an unmerge
/// restored it. A merged or tombstoned entity stays unranked.
///
/// # Errors
/// Storage errors from the transaction.
pub fn rerank_entity(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<(), MentionStorageError> {
    let total = facet_total(wtxn, scope, entity)?;
    move_rank(wtxn, scope, entity, total, total)
}

/// The entities of one space ranked by how many distinct memories cite them,
/// in one records snapshot.
pub struct EntityMentionRanking<'txn> {
    scope: RowScope,
    table: ReadOnlyTable<EntityMentionRankKey, ()>,
    snapshot: PhantomData<&'txn ReadTransaction>,
}

impl<'txn> EntityMentionRanking<'txn> {
    pub fn open(txn: &'txn ReadTransaction, scope: RowScope) -> Result<Self, TableError> {
        Ok(Self {
            scope,
            table: txn.open_table(ENTITY_MENTION_RANK)?,
            snapshot: PhantomData,
        })
    }

    /// At most `limit` ranked entities with their totals of distinct citing
    /// memories, the most cited first and equal totals by entity id. Reads at
    /// most `limit` rows.
    ///
    /// # Errors
    /// Storage errors from the snapshot.
    pub fn most_mentioned(&self, limit: usize) -> Result<Vec<(EntityId, u64)>, StorageError> {
        let ns = self.scope.namespace_id;
        let space = self.scope.space_id_bytes;
        let range = (ns, space, 0, [0; 16])..=(ns, space, u64::MAX, [u8::MAX; 16]);
        self.table
            .range(range)?
            .take(limit)
            .map(|entry| {
                let (key, _) = entry?;
                let (_, _, inverted, entity) = key.value();
                Ok((EntityId::from_bytes(entity), u64::MAX - inverted))
            })
            .collect()
    }
}

pub fn purge_entity_facets(txn: &WriteTransaction, scope: RowScope) -> Result<(), TableError> {
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let mut totals = txn.open_table(ENTITY_FACET_TOTALS)?;
    let total_keys = (ns, space, [0; 16])..=(ns, space, [u8::MAX; 16]);
    for entry in totals.extract_if(total_keys, |_, _| true)? {
        entry?;
    }
    let mut members = txn.open_table(ENTITY_FACET_MEMBERS)?;
    for entry in members.extract_if(
        (ns, space, [0; 16], [0; 16])..=(ns, space, [u8::MAX; 16], [u8::MAX; 16]),
        |_, _| true,
    )? {
        entry?;
    }
    let mut rank = txn.open_table(ENTITY_MENTION_RANK)?;
    for entry in rank.extract_if(
        (ns, space, 0, [0; 16])..=(ns, space, u64::MAX, [u8::MAX; 16]),
        |_, _| true,
    )? {
        entry?;
    }
    Ok(())
}

/// Scoped totals of distinct citing memories in one records snapshot.
pub struct EntityFacetTotals<'txn> {
    scope: RowScope,
    table: ReadOnlyTable<EntityFacetKey, u64>,
    snapshot: PhantomData<&'txn ReadTransaction>,
}

impl<'txn> EntityFacetTotals<'txn> {
    pub fn open(txn: &'txn ReadTransaction, scope: RowScope) -> Result<Self, TableError> {
        Ok(Self {
            scope,
            table: txn.open_table(ENTITY_FACET_TOTALS)?,
            snapshot: PhantomData,
        })
    }

    pub fn total(&self, entity: EntityId) -> Result<u64, StorageError> {
        Ok(self
            .table
            .get(self.key(entity.to_bytes()))?
            .map_or(0, |entry| entry.value()))
    }

    /// Stream nonzero totals by entity ID, strictly past the cursor.
    pub fn totals_after(
        &self,
        after: Option<EntityId>,
    ) -> Result<impl Iterator<Item = Result<(EntityId, u64), StorageError>> + '_, StorageError>
    {
        let first = match after {
            Some(entity) => Excluded(self.key(entity.to_bytes())),
            None => Included(self.key([0; 16])),
        };
        let last = Included(self.key([u8::MAX; 16]));
        Ok(self.table.range((first, last))?.map(|entry| {
            let (key, total) = entry?;
            Ok((EntityId::from_bytes(key.value().2), total.value()))
        }))
    }

    fn key(&self, id: [u8; 16]) -> EntityFacetKey {
        (self.scope.namespace_id, self.scope.space_id_bytes, id)
    }
}

/// Distinct memories citing one exact entity in the records snapshot.
/// Archived citations remain members; memory lifecycle is filtered separately.
pub struct EntityFacetReader<'txn> {
    entity: EntityId,
    totals: EntityFacetTotals<'txn>,
    members: ReadOnlyTable<EntityFacetMemberKey, ()>,
}

impl<'txn> EntityFacetReader<'txn> {
    pub fn open(
        txn: &'txn ReadTransaction,
        scope: RowScope,
        entity: EntityId,
    ) -> Result<Self, TableError> {
        Ok(Self {
            entity,
            totals: EntityFacetTotals::open(txn, scope)?,
            members: txn.open_table(ENTITY_FACET_MEMBERS)?,
        })
    }

    pub fn total(&self) -> Result<u64, StorageError> {
        self.totals.total(self.entity)
    }

    /// Stream distinct members in ascending order, strictly past the cursor.
    pub fn members_after(
        &self,
        after: Option<MemoryId>,
    ) -> Result<impl Iterator<Item = Result<MemoryId, StorageError>> + '_, StorageError> {
        let (ns, space, entity) = self.totals.key(self.entity.to_bytes());
        let first = match after {
            Some(memory) => Excluded((ns, space, entity, memory.to_be_bytes())),
            None => Included((ns, space, entity, [0; 16])),
        };
        let last = Included((ns, space, entity, [u8::MAX; 16]));
        Ok(self.members.range((first, last))?.map(|entry| {
            let (key, _) = entry?;
            Ok(MemoryId::from_be_bytes(key.value().3))
        }))
    }
}

/// `(namespace, space, session, entity, first_seen, sequence, memory)` → `()`.
pub type MentionBySessionKey = (u32, [u8; 16], u64, [u8; 16], u64, [u8; 16], [u8; 16]);

pub const ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE: TableDefinition<
    'static,
    MentionBySessionKey,
    (),
> = TableDefinition::new("entity_mention_citations_by_session");

/// The mention row key referenced by a by-memory index entry.
#[must_use]
pub fn mention_key_of_by_memory(k: MentionByMemoryKey) -> MentionKey {
    (k.0, k.1, k.3, k.4, k.5)
}

/// The citation row referenced by a by-memory index entry.
#[must_use]
pub fn citation_key_of_by_memory(k: MentionByMemoryKey) -> MentionCitationKey {
    (k.0, k.1, k.3, k.4, k.5, k.2)
}

/// The citation row referenced by a by-session index entry.
#[must_use]
pub fn citation_key_of_by_session(k: MentionBySessionKey) -> MentionCitationKey {
    (k.0, k.1, k.3, k.4, k.5, k.6)
}

/// Upsert a stable spelling and one citation, maintaining all scope-qualified
/// indexes in the caller's redb transaction. Existing stable spelling payloads
/// are immutable; a citation identity is `(stable key, memory id)`.
///
/// A failure aborts the caller's transaction, so neither row nor any index is
/// externally visible without the rest of the write.
pub fn put_mention_and_citation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    identity: Option<SpaceIdentity>,
    spelling: &EntityMentionRow,
    citation: &MentionCitationRow,
) -> Result<(), MentionStorageError> {
    let postings = MentionPostings::new(scope, spelling, citation)?;
    let stable_key = citation.stable_key();

    let mut mentions = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let existing = mentions.get(&stable_key)?.map(|guard| guard.value());
    let stable_was_new = existing.is_none();
    if let Some(existing) = existing {
        if !existing.same_identity(spelling) {
            return Err(MentionStorageError::StableIdentityMismatch);
        }
        postings.require_subject(wtxn)?;
        if spelling.sighting() < existing.sighting() {
            let earlier = existing.sighted(spelling.sighting());
            mentions.insert(&stable_key, &earlier)?;
        }
    } else {
        mentions.insert(&stable_key, spelling)?;
        wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?
            .insert(&postings.subject, &())?;
    }
    drop(mentions);

    let citation_key = citation.key();
    let mut citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let previous = citations.get(&citation_key)?.map(|guard| guard.value());
    if let Some(previous) = &previous {
        if stable_was_new {
            return Err(MentionStorageError::OrphanCitation);
        }
        if previous.key() != citation_key {
            return Err(MentionStorageError::RowKeyMismatch);
        }
        let previous = MentionPostings::new(scope, spelling, previous)?;
        previous.require_citation(wtxn)?;
        if previous.session != postings.session {
            wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?
                .remove(&previous.session)?;
        }
    }
    citations.insert(&citation_key, citation)?;
    drop(citations);
    if previous.is_none() {
        if let Some(identity) = identity {
            count_citation_transition(wtxn, scope, identity, citation, 1)?;
        }
        let mut by_memory = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        apply_entity_facet_change(wtxn, &by_memory, citation, EntityFacetChange::Added)?;
        by_memory.insert(&postings.memory, &())?;
    }
    wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?
        .insert(&postings.session, &())?;
    Ok(())
}

/// Whether one citation exists and is archived.
pub fn citation_archived(
    rtxn: &redb::ReadTransaction,
    key: MentionCitationKey,
) -> Result<Option<bool>, MentionStorageError> {
    let table = rtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let Some(row) = table.get(&key)?.map(|guard| guard.value()) else {
        return Ok(None);
    };
    if row.key() != key {
        return Err(MentionStorageError::RowKeyMismatch);
    }
    Ok(Some(row.is_archived()))
}

/// Set the residency of one exact citation.
pub fn set_citation_archived(
    wtxn: &WriteTransaction,
    key: MentionCitationKey,
    archived: bool,
) -> Result<bool, MentionStorageError> {
    let mut table = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let Some(row) = table.get(&key)?.map(|guard| guard.value()) else {
        return Ok(false);
    };
    if row.key() != key {
        return Err(MentionStorageError::RowKeyMismatch);
    }
    validate_citation_indexes(wtxn, row.scope(), &row)?;
    let stable_key = row.stable_key();
    table.insert(&key, &row.with_archived(archived))?;
    drop(table);
    resight_spelling(wtxn, stable_key)?;
    Ok(true)
}

/// Make a spelling's sighting the earliest sighting of its citations that
/// are not archived, so a spelling whose earliest contributor left is
/// sighted where it would be had that memory never cited it. A spelling no
/// readable citation holds keeps its sighting.
fn resight_spelling(wtxn: &WriteTransaction, key: MentionKey) -> Result<(), MentionStorageError> {
    let earliest = {
        let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
        let (lo, hi) = citations_for_mention_bounds(key);
        let mut earliest: Option<MentionSighting> = None;
        for entry in citations.range(lo..=hi)? {
            let citation = entry?.1.value();
            if !citation.is_archived() {
                earliest =
                    Some(earliest.map_or(citation.sighting(), |e| e.min(citation.sighting())));
            }
        }
        earliest
    };
    let Some(earliest) = earliest else {
        return Ok(());
    };
    let mut mentions = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let Some(spelling) = mentions.get(&key)?.map(|guard| guard.value()) else {
        return Ok(());
    };
    if spelling.sighting() != earliest {
        mentions.insert(&key, &spelling.with_sighting(earliest))?;
    }
    Ok(())
}

/// Remove one citation and its indexes. Remove its stable spelling and
/// subject index only when it was the last citation for that spelling.
pub fn remove_citation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    identity: Option<SpaceIdentity>,
    key: MentionCitationKey,
) -> Result<MentionRemoval, MentionStorageError> {
    if key.0 != scope.namespace_id || key.1 != scope.space_id_bytes {
        return Err(MentionStorageError::ScopeMismatch);
    }
    let mut citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let Some(citation) = citations.get(&key)?.map(|guard| guard.value()) else {
        return Ok(MentionRemoval::default());
    };
    if citation.key() != key {
        return Err(MentionStorageError::RowKeyMismatch);
    }
    let spelling = wtxn
        .open_table(ENTITY_MENTIONS_TABLE)?
        .get(&citation.stable_key())?
        .map(|guard| guard.value())
        .ok_or(MentionStorageError::MissingStableSpelling)?;
    let postings = MentionPostings::new(scope, &spelling, &citation)?;
    postings.require_subject(wtxn)?;
    postings.require_citation(wtxn)?;
    citations.remove(&key)?;
    drop(citations);
    {
        let mut by_memory = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        by_memory.remove(&postings.memory)?;
        apply_entity_facet_change(wtxn, &by_memory, &citation, EntityFacetChange::Removed)?;
    }
    wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?
        .remove(&postings.session)?;

    if let Some(identity) = identity {
        count_citation_transition(wtxn, scope, identity, &citation, -1)?;
    }
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let (lo, hi) = citations_for_mention_bounds(citation.stable_key());
    let has_more = match citations.range(lo..=hi)?.next() {
        None => false,
        Some(Ok(_)) => true,
        Some(Err(error)) => return Err(error.into()),
    };
    drop(citations);
    let spelling_removed = if has_more {
        resight_spelling(wtxn, citation.stable_key())?;
        false
    } else {
        let mut mentions = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
        mentions.remove(&citation.stable_key())?;
        wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?
            .remove(&postings.subject)?;
        true
    };
    Ok(MentionRemoval {
        citation_removed: true,
        spelling_removed,
    })
}

fn has_entity_citation(
    by_memory: &impl ReadableTable<MentionByMemoryKey, ()>,
    scope: RowScope,
    memory: MemoryId,
    entity: EntityId,
) -> Result<bool, MentionStorageError> {
    let (mut low, mut high) = mentions_of_memory_bounds(scope, memory);
    low.3 = entity.to_bytes();
    high.3 = low.3;
    Ok(by_memory.range(low..=high)?.next().transpose()?.is_some())
}

enum EntityFacetChange {
    Added,
    Removed,
}

// The memory index excludes the transitioning citation. Only the first and
// last citation change the distinct membership, regardless of archive state.
fn apply_entity_facet_change(
    wtxn: &WriteTransaction,
    by_memory: &impl ReadableTable<MentionByMemoryKey, ()>,
    citation: &MentionCitationRow,
    change: EntityFacetChange,
) -> Result<(), MentionStorageError> {
    let scope = citation.scope();
    let memory = citation.memory_id();
    let entity = citation.entity_id();
    if memory.is_null() || has_entity_citation(by_memory, scope, memory, entity)? {
        return Ok(());
    }

    let key = (scope.namespace_id, scope.space_id_bytes, entity.to_bytes());
    let member = (key.0, key.1, key.2, memory.to_be_bytes());
    let mut totals = wtxn.open_table(ENTITY_FACET_TOTALS)?;
    let mut members = wtxn.open_table(ENTITY_FACET_MEMBERS)?;
    let total = totals.get(key)?.map_or(0, |row| row.value());
    let next = match change {
        EntityFacetChange::Added => {
            if members.insert(member, ())?.is_some() {
                return Err(StorageError::Corrupted("duplicate entity facet member".into()).into());
            }
            total.checked_add(1)
        }
        EntityFacetChange::Removed => {
            if members.remove(member)?.is_none() {
                return Err(StorageError::Corrupted("missing entity facet member".into()).into());
            }
            total.checked_sub(1)
        }
    }
    .ok_or_else(|| StorageError::Corrupted("entity facet total out of range".into()))?;
    if next == 0 {
        totals.remove(key)?;
    } else {
        totals.insert(key, next)?;
    }
    drop(totals);
    drop(members);
    move_rank(wtxn, scope, entity, total, next)?;

    record_entity_facet_change(
        wtxn,
        scope,
        entity,
        matches!(change, EntityFacetChange::Added),
    )
    .map_err(|error| match error {
        SpaceStatsError::Storage(error) => error.into(),
        SpaceStatsError::Table(error) => error.into(),
        other => MentionStorageError::FacetChange(other),
    })
}

// The memory index excludes the transitioning citation in both directions.
fn count_citation_transition(
    wtxn: &WriteTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    citation: &MentionCitationRow,
    delta: i64,
) -> Result<(), MentionStorageError> {
    let memory = citation.memory_id();
    // A citation contributes to the count only if its memory has a row in this scope.
    if !wtxn
        .open_table(MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .is_some_and(|row| {
            let row = row.value();
            scope.owns(row.namespace_id, row.space_id_bytes)
        })
    {
        return Ok(());
    }

    let survivor = citation_survivor(wtxn, citation.entity_id())?;
    let mentions = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let cites = |entity| has_entity_citation(&mentions, scope, memory, entity);
    if cites(survivor)? {
        return Ok(());
    }
    let merged = crate::entity::ops::entity_merged_from_inside_wtxn(wtxn, scope, survivor)
        .map_err(|error| MentionStorageError::MergeIndex(Box::new(error)))?;
    for entity in merged.entities {
        if cites(entity)? {
            return Ok(());
        }
    }
    let is_person = wtxn
        .open_table(ENTITIES_TABLE)?
        .get(survivor.to_bytes())?
        .is_some_and(|row| row.value().is_person());
    apply_memory_count_delta(
        wtxn,
        scope,
        identity,
        memory,
        MemoryCountDelta::entity_change(delta, i64::from(is_person) * delta),
    )?;
    Ok(())
}

fn citation_survivor(
    wtxn: &WriteTransaction,
    entity: EntityId,
) -> Result<EntityId, MemoryCountError> {
    let entities = wtxn.open_table(ENTITIES_TABLE)?;
    let mut current = entity;
    for _ in 0..=crate::MERGE_REDIRECT_MAX_HOPS {
        let Some(next) = entities
            .get(current.to_bytes())?
            .and_then(|row| row.value().merged_into())
        else {
            return Ok(current);
        };
        current = next;
    }
    Err(MemoryCountError::MergeRedirectCycle(entity))
}

/// Outcome of removing one citation from the graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MentionRemoval {
    /// Whether the requested citation row existed and was removed.
    pub citation_removed: bool,
    /// Whether that was the stable spelling's final citation.
    pub spelling_removed: bool,
}

fn validate_citation_indexes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    citation: &MentionCitationRow,
) -> Result<(), MentionStorageError> {
    let stable = wtxn
        .open_table(ENTITY_MENTIONS_TABLE)?
        .get(&citation.stable_key())?
        .map(|guard| guard.value())
        .ok_or(MentionStorageError::MissingStableSpelling)?;
    let postings = MentionPostings::new(scope, &stable, citation)?;
    postings.require_subject(wtxn)?;
    postings.require_citation(wtxn)
}

struct MentionPostings {
    subject: MentionBySubjectKey,
    memory: MentionByMemoryKey,
    session: MentionBySessionKey,
}

impl MentionPostings {
    fn new(
        scope: RowScope,
        spelling: &EntityMentionRow,
        citation: &MentionCitationRow,
    ) -> Result<Self, MentionStorageError> {
        if spelling.scope() != scope || citation.scope() != scope {
            return Err(MentionStorageError::ScopeMismatch);
        }
        if citation.stable_key() != spelling.key() {
            return Err(MentionStorageError::CitationIdentityMismatch);
        }
        Ok(Self {
            subject: spelling.by_subject_key(),
            memory: citation.by_memory_key(),
            session: citation.by_session_key(),
        })
    }

    fn require_subject(&self, txn: &WriteTransaction) -> Result<(), MentionStorageError> {
        require_posting(
            txn,
            ENTITY_MENTIONS_BY_SUBJECT_TABLE,
            &self.subject,
            "entity_mentions_by_subject",
        )
    }

    fn require_citation(&self, txn: &WriteTransaction) -> Result<(), MentionStorageError> {
        require_posting(
            txn,
            ENTITY_MENTIONS_BY_MEMORY_TABLE,
            &self.memory,
            "entity_mentions_by_memory",
        )?;
        require_posting(
            txn,
            ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE,
            &self.session,
            "entity_mention_citations_by_session",
        )
    }
}

fn require_posting<K: redb::Key + 'static>(
    txn: &WriteTransaction,
    table: TableDefinition<'static, K, ()>,
    key: &K::SelfType<'_>,
    name: &'static str,
) -> Result<(), MentionStorageError> {
    if txn.open_table(table)?.get(key)?.is_none() {
        return Err(MentionStorageError::MissingIndex(name));
    }
    Ok(())
}

/// Storage primitive errors; callers abort the enclosing transaction on error.
#[derive(Debug, thiserror::Error)]
pub enum MentionStorageError {
    #[error("space records owner record is missing or malformed")]
    InvalidRecordsOwner,
    #[error(transparent)]
    MemoryCount(#[from] MemoryCountError),
    #[error("cannot read the merged entities for a citation")]
    MergeIndex(#[source] Box<crate::entity::ops::EntityOpError>),
    #[error("citation identity does not match the stable spelling row")]
    CitationIdentityMismatch,
    #[error("row scope does not match the requested namespace and space")]
    ScopeMismatch,
    #[error("stored row key disagrees with its exact scoped identity")]
    RowKeyMismatch,
    #[error("stored spelling identity disagrees with the requested row")]
    StableIdentityMismatch,
    #[error("citation points to a missing stable spelling")]
    MissingStableSpelling,
    #[error("citation exists without its stable spelling row")]
    OrphanCitation,
    #[error("citation metadata index is missing its {0} row")]
    MissingIndex(&'static str),
    #[error("cannot record a change in entity facet membership")]
    FacetChange(#[source] SpaceStatsError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Table(#[from] redb::TableError),
}

/// Citation rows for one stable spelling in key order.
#[must_use]
pub fn citations_for_mention_bounds(key: MentionKey) -> (MentionCitationKey, MentionCitationKey) {
    (
        (key.0, key.1, key.2, key.3, key.4, [0; 16]),
        (key.0, key.1, key.2, key.3, key.4, [0xFF; 16]),
    )
}

/// The mention row key referenced by a by-subject index entry.
#[must_use]
pub fn mention_key_of_by_subject(k: MentionBySubjectKey) -> MentionKey {
    (k.0, k.1, k.3, k.4, k.5)
}

/// `(namespace_id, space_id_bytes, subject, relation_id)` → `()`.
///
/// A relation row needs no tag — two entity ids and a declared type are
/// already comparable — but it does belong to the subject whose memory
/// asserted it, and it is erased with that subject's data key. Two
/// subjects asserting the same edge produce two rows a graph walk
/// unions. This is the index an erasure walks to drop exactly the edges
/// one subject asserted.
pub type RelationBySubjectKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

pub const RELATIONS_BY_SUBJECT_TABLE: TableDefinition<'static, RelationBySubjectKey, ()> =
    TableDefinition::new("relations_by_subject");

/// `(namespace_id, space_id_bytes, relation_id, subject)` → `()`.
pub const SUBJECTS_BY_RELATION_TABLE: TableDefinition<'static, RelationBySubjectKey, ()> =
    TableDefinition::new("subjects_by_relation");

type RelationAttributionTable<'txn> = Table<'txn, RelationBySubjectKey, ()>;

/// Open the paired attribution indexes. Abort the transaction on refusal.
pub fn open_relation_attribution_indexes(
    txn: &WriteTransaction,
) -> Result<(RelationAttributionTable<'_>, RelationAttributionTable<'_>), TableError> {
    let forward = txn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let reverse = txn.open_table(SUBJECTS_BY_RELATION_TABLE)?;
    if reverse.is_empty()? && !forward.is_empty()? {
        return Err(TableError::TableDoesNotExist(
            SUBJECTS_BY_RELATION_TABLE.name().to_owned(),
        ));
    }
    Ok((forward, reverse))
}

pub fn subjects_of_relation_bounds(
    scope: RowScope,
    relation: brain_core::RelationId,
) -> (RelationBySubjectKey, RelationBySubjectKey) {
    let key = |subject| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            relation.to_bytes(),
            subject,
        )
    };
    (key([0; 16]), key([u8::MAX; 16]))
}

// ---------------------------------------------------------------------------
// Status flags.
// ---------------------------------------------------------------------------

/// Bits in a [`MentionCitationRow`]'s status flags.
pub mod mention_flags {
    /// Bit 0: the mention has moved to the archive segment with its
    /// memory's text. Still ciphertext under the same live data key, so
    /// it is restorable by id until the grace window closes — which is
    /// why a read returns no name for the entity while every mention is
    /// archived, and collection still does not fire.
    pub const ARCHIVED: u32 = 1 << 0;

    /// Bits 1..=31 reserved.
    pub const RESERVED_MASK: u32 = !ARCHIVED;
}

// ---------------------------------------------------------------------------
// Value struct.
// ---------------------------------------------------------------------------

/// An entity-local creation sequence, ordered numerically in table keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MentionSequence(u128);

impl MentionSequence {
    /// The sequence assigned to an entity's first mention row.
    pub const FIRST: Self = Self(0);

    /// The next creation sequence, or `None` when the sequence is exhausted.
    #[must_use]
    pub fn next(self) -> Option<Self> {
        self.0.checked_add(1).map(Self)
    }

    /// Encode the sequence in key order.
    #[must_use]
    pub const fn to_key_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    /// Decode a creation sequence from its key bytes.
    #[must_use]
    pub const fn from_key_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }
}

/// The immutable identity of one subject's spelling of an entity.
pub struct MentionIdentity {
    scope: RowScope,
    entity_id: EntityId,
    first_seen_at: u64,
    sequence: MentionSequence,
    subject: Option<SubjectId>,
}

impl MentionIdentity {
    /// Fix the entity, first-seen time, creation sequence and subject of a mention.
    #[must_use]
    pub fn new(
        scope: RowScope,
        entity_id: EntityId,
        first_seen_at: u64,
        sequence: MentionSequence,
        subject: Option<SubjectId>,
    ) -> Self {
        Self {
            scope,
            entity_id,
            first_seen_at,
            sequence,
            subject,
        }
    }
}

/// The identity of one memory's citation of a stable spelling.
pub struct MentionCitation {
    memory_id: MemoryId,
    session: brain_core::SessionId,
    recorded_at_unix_nanos: u64,
}

impl MentionCitation {
    /// Identify the citing memory, session and record-axis instant.
    #[must_use]
    pub fn new(
        memory_id: MemoryId,
        session: brain_core::SessionId,
        recorded_at_unix_nanos: u64,
    ) -> Self {
        Self {
            memory_id,
            session,
            recorded_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    #[must_use]
    pub const fn session(&self) -> brain_core::SessionId {
        self.session
    }

    #[must_use]
    pub const fn recorded_at_unix_nanos(&self) -> u64 {
        self.recorded_at_unix_nanos
    }
}

/// One stable spelling of one entity. Citation provenance and attribute
/// writes live in [`MentionCitationRow`] and never accumulate on this row.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityMentionRow {
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    entity_id_bytes: [u8; 16],
    /// The subject whose memory supplied this spelling, and the one key
    /// that opens `sealed`.
    ///
    /// [`SubjectId::KNOWLEDGE_BASE`] on a tenant mention, which
    /// names no contributing end user and is sealed under the space-level
    /// payload key instead. Read it through [`Self::subject`], which
    /// reports those bytes as `None`.
    subject_bytes: [u8; 16],
    /// The record-axis instant when this spelling was first sighted.
    first_seen_at_unix_nanos: u64,
    /// Big-endian entity-local creation sequence.
    sequence: [u8; 16],
    /// The spelling, sealed under the subject's key and bound to the stable
    /// scope, entity, subject, first-seen time and sequence.
    sealed: MentionSeal,
    /// The instant of [`Self::sighting`].
    sighted_at_unix_nanos: u64,
    /// The claim place of [`Self::sighting`].
    sighted_claim: [u8; ClaimOrigin::ENCODED_LEN],
}

/// Where a spelling was first sighted in its space's write order: the instant
/// of the earliest write that gave it, then that write's claim place. A
/// spelling no derived write gave ranks by its record instant, after every
/// derived spelling of the same instant. Sightings order an entity's spellings
/// for rendering, so derived spellings rank in write order whichever
/// derivation commits first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MentionSighting {
    at_unix_nanos: u64,
    claim: [u8; ClaimOrigin::ENCODED_LEN],
}

impl MentionSighting {
    /// A spelling recorded with no origin, at `at_unix_nanos`.
    #[must_use]
    pub const fn arrival(at_unix_nanos: u64) -> Self {
        Self {
            at_unix_nanos,
            claim: [u8::MAX; ClaimOrigin::ENCODED_LEN],
        }
    }

    /// A spelling given by the claim `claim` of the write accepted at
    /// `written_at_unix_nanos`.
    #[must_use]
    pub fn derived(written_at_unix_nanos: u64, claim: ClaimOrigin) -> Self {
        Self {
            at_unix_nanos: written_at_unix_nanos,
            claim: claim.to_be_bytes(),
        }
    }

    /// The instant the spelling was first sighted at.
    #[must_use]
    pub const fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }

    /// The claim that gave the spelling, when a derived write gave it.
    #[must_use]
    pub fn claim(&self) -> Option<ClaimOrigin> {
        ClaimOrigin::from_be_bytes(self.claim)
            .filter(|_| self.claim != [u8::MAX; ClaimOrigin::ENCODED_LEN])
    }
}

impl EntityMentionRow {
    /// Create a stable spelling row with its identity and sealed payload,
    /// sighted at its first-seen time.
    #[must_use]
    pub fn new(identity: MentionIdentity, sealed: MentionSeal) -> Self {
        let sighting = MentionSighting::arrival(identity.first_seen_at);
        Self {
            namespace_id: identity.scope.namespace_id,
            space_id_bytes: identity.scope.space_id_bytes,
            entity_id_bytes: identity.entity_id.to_bytes(),
            subject_bytes: identity
                .subject
                .unwrap_or(SubjectId::KNOWLEDGE_BASE)
                .to_bytes(),
            first_seen_at_unix_nanos: identity.first_seen_at,
            sequence: identity.sequence.to_key_bytes(),
            sealed,
            sighted_at_unix_nanos: sighting.at_unix_nanos,
            sighted_claim: sighting.claim,
        }
    }

    /// Replace the sealed spelling payload without changing its identity.
    #[must_use]
    pub fn with_sealed(mut self, sealed: MentionSeal) -> Self {
        self.sealed = sealed;
        self
    }

    /// The row first sighted at `sighting`.
    #[must_use]
    pub fn with_sighting(mut self, sighting: MentionSighting) -> Self {
        self.sighted_at_unix_nanos = sighting.at_unix_nanos;
        self.sighted_claim = sighting.claim;
        self
    }

    /// The earliest sighting of the spelling: the row's own and `sighting`.
    #[must_use]
    pub fn sighted(mut self, sighting: MentionSighting) -> Self {
        let earliest = self.sighting().min(sighting);
        self.sighted_at_unix_nanos = earliest.at_unix_nanos;
        self.sighted_claim = earliest.claim;
        self
    }

    /// Where the spelling was first sighted in its space's write order.
    #[must_use]
    pub const fn sighting(&self) -> MentionSighting {
        MentionSighting {
            at_unix_nanos: self.sighted_at_unix_nanos,
            claim: self.sighted_claim,
        }
    }

    /// The record-axis time when this spelling was first sighted.
    #[must_use]
    pub const fn first_seen_at(&self) -> u64 {
        self.first_seen_at_unix_nanos
    }

    /// The creation sequence that orders mentions with the same first-seen time.
    #[must_use]
    pub const fn sequence(&self) -> MentionSequence {
        MentionSequence::from_key_bytes(self.sequence)
    }

    #[must_use]
    pub fn entity_id(&self) -> EntityId {
        EntityId::from(self.entity_id_bytes)
    }

    /// The subject whose memory supplied this spelling, or `None` for a
    /// knowledge-space mention, which names no contributing end user.
    ///
    /// A stored all-zero subject is reported as `None` rather than as the
    /// knowledge-base subject: no subject an application can name derives
    /// to those bytes, so they cannot have come from an attributed write,
    /// and treating them as a subject would hand an erasure a key to
    /// destroy that nothing is sealed under.
    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        Some(SubjectId::from_bytes(self.subject_bytes)).filter(|s| !s.is_knowledge_base())
    }

    /// Associated data for this stable spelling payload.
    #[must_use]
    pub fn aad(&self) -> MentionAad {
        MentionAad::stable(
            self.scope(),
            self.entity_id(),
            self.subject(),
            self.first_seen_at(),
            self.sequence(),
        )
    }

    /// Whether two stable rows name the same sealed-payload identity.
    #[must_use]
    pub fn same_identity(&self, other: &Self) -> bool {
        self.namespace_id == other.namespace_id
            && self.space_id_bytes == other.space_id_bytes
            && self.entity_id_bytes == other.entity_id_bytes
            && self.subject_bytes == other.subject_bytes
            && self.first_seen_at_unix_nanos == other.first_seen_at_unix_nanos
            && self.sequence == other.sequence
    }

    /// The encrypted stable spelling payload.
    #[must_use]
    pub const fn sealed(&self) -> &MentionSeal {
        &self.sealed
    }

    /// This stable spelling's key in [`ENTITY_MENTIONS_TABLE`].
    #[must_use]
    pub const fn key(&self) -> MentionKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.entity_id_bytes,
            self.first_seen_at(),
            self.sequence,
        )
    }

    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.namespace_id, self.space_id_bytes)
    }

    /// The index key that enumerates this row under its contributing subject.
    #[must_use]
    pub fn by_subject_key(&self) -> MentionBySubjectKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.subject_bytes,
            self.entity_id_bytes,
            self.first_seen_at(),
            self.sequence,
        )
    }
}

/// One independently indexed memory/session citation of a stable spelling.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct MentionCitationRow {
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    entity_id_bytes: [u8; 16],
    first_seen_at_unix_nanos: u64,
    sequence: [u8; 16],
    memory_id_bytes: [u8; 16],
    session_id: u64,
    recorded_at_unix_nanos: u64,
    sealed_attributes: MentionSeal,
    flags: u32,
    /// The instant of [`Self::sighting`].
    sighted_at_unix_nanos: u64,
    /// The claim place of [`Self::sighting`].
    sighted_claim: [u8; ClaimOrigin::ENCODED_LEN],
}

impl MentionCitationRow {
    /// Create one citation row. The sealed payload contains this citation's
    /// attribute intent, never the stable spelling.
    #[must_use]
    pub fn new(
        stable: &EntityMentionRow,
        citation: MentionCitation,
        sealed_attributes: MentionSeal,
    ) -> Self {
        Self {
            namespace_id: stable.namespace_id,
            space_id_bytes: stable.space_id_bytes,
            entity_id_bytes: stable.entity_id_bytes,
            first_seen_at_unix_nanos: stable.first_seen_at_unix_nanos,
            sequence: stable.sequence,
            memory_id_bytes: citation.memory_id.to_be_bytes(),
            session_id: citation.session.raw(),
            recorded_at_unix_nanos: citation.recorded_at_unix_nanos,
            sealed_attributes,
            flags: 0,
            sighted_at_unix_nanos: stable.sighted_at_unix_nanos,
            sighted_claim: stable.sighted_claim,
        }
    }

    /// The citation whose memory sighted its spelling at `sighting`.
    #[must_use]
    pub fn with_sighting(mut self, sighting: MentionSighting) -> Self {
        self.sighted_at_unix_nanos = sighting.at_unix_nanos;
        self.sighted_claim = sighting.claim;
        self
    }

    /// Where this citation's memory sighted the spelling in its space's write
    /// order.
    #[must_use]
    pub const fn sighting(&self) -> MentionSighting {
        MentionSighting {
            at_unix_nanos: self.sighted_at_unix_nanos,
            claim: self.sighted_claim,
        }
    }

    #[must_use]
    pub fn key(&self) -> MentionCitationKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.entity_id_bytes,
            self.first_seen_at_unix_nanos,
            self.sequence,
            self.memory_id_bytes,
        )
    }

    /// Associated data for this citation payload, refusing a mismatched
    /// stable row instead of authenticating it under another spelling.
    pub fn aad(&self, stable: &EntityMentionRow) -> Result<MentionAad, MentionStorageError> {
        if self.stable_key() != stable.key() || self.scope() != stable.scope() {
            return Err(MentionStorageError::CitationIdentityMismatch);
        }
        Ok(MentionAad::citation(
            MentionIdentity::new(
                self.scope(),
                stable.entity_id(),
                stable.first_seen_at(),
                stable.sequence(),
                stable.subject(),
            ),
            MentionCitation::new(
                self.memory_id(),
                self.session(),
                self.recorded_at_unix_nanos(),
            ),
        ))
    }

    #[must_use]
    pub fn stable_key(&self) -> MentionKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.entity_id_bytes,
            self.first_seen_at_unix_nanos,
            self.sequence,
        )
    }

    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.namespace_id, self.space_id_bytes)
    }

    #[must_use]
    pub fn entity_id(&self) -> EntityId {
        EntityId::from(self.entity_id_bytes)
    }

    #[must_use]
    pub fn memory_id(&self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes)
    }

    #[must_use]
    pub fn session(&self) -> brain_core::SessionId {
        brain_core::SessionId::from(self.session_id)
    }

    #[must_use]
    pub const fn recorded_at_unix_nanos(&self) -> u64 {
        self.recorded_at_unix_nanos
    }

    #[must_use]
    pub const fn sealed_attributes(&self) -> &MentionSeal {
        &self.sealed_attributes
    }

    #[must_use]
    pub const fn is_archived(&self) -> bool {
        self.flags & mention_flags::ARCHIVED != 0
    }

    #[must_use]
    pub fn with_archived(mut self, archived: bool) -> Self {
        if archived {
            self.flags |= mention_flags::ARCHIVED;
        } else {
            self.flags &= !mention_flags::ARCHIVED;
        }
        self
    }

    #[must_use]
    pub fn by_memory_key(&self) -> MentionByMemoryKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.memory_id_bytes,
            self.entity_id_bytes,
            self.first_seen_at_unix_nanos,
            self.sequence,
        )
    }

    #[must_use]
    pub fn by_session_key(&self) -> MentionBySessionKey {
        (
            self.namespace_id,
            self.space_id_bytes,
            self.session_id,
            self.entity_id_bytes,
            self.first_seen_at_unix_nanos,
            self.sequence,
            self.memory_id_bytes,
        )
    }
}

impl_redb_rkyv_value!(MentionCitationRow, "brain_metadata::MentionCitationRow");

impl_redb_rkyv_value!(EntityMentionRow, "brain_metadata::EntityMentionRow");

// ---------------------------------------------------------------------------
// Payload codec.
// ---------------------------------------------------------------------------

/// An attribute write carried by a mention.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AttributeIntent {
    /// Replace the attributes. An empty blob clears them.
    Set(Vec<u8>),
    /// Leave the attributes unchanged.
    #[default]
    Unchanged,
}

/// One spelling and its attribute intent, sealed together.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MentionPayload {
    /// The spelling the citation contributes.
    pub spelling: String,
    attribute_intent: AttributeIntent,
    attribute_recorded_at: Option<u64>,
    last_seen_at: Option<u64>,
    resolved_from: Option<brain_core::time::Span>,
}

impl MentionPayload {
    const UNCHANGED_MARK: u32 = 1 << 28;
    const SET_MARK: u32 = 1 << 31;
    const CARRIED_MARK: u32 = 1 << 30;
    const LAST_SEEN_MARK: u32 = 1 << 29;
    const RESOLVED_MARK: u32 = 1 << 27;

    #[must_use]
    pub fn named(spelling: impl Into<String>) -> Self {
        Self::new(spelling, AttributeIntent::Unchanged)
    }

    #[must_use]
    pub fn new(spelling: impl Into<String>, attribute_intent: AttributeIntent) -> Self {
        Self {
            spelling: spelling.into(),
            attribute_intent,
            attribute_recorded_at: None,
            last_seen_at: None,
            resolved_from: None,
        }
    }

    #[must_use]
    pub fn spelling(&self) -> &str {
        &self.spelling
    }

    #[must_use]
    pub fn attribute_intent(&self) -> &AttributeIntent {
        &self.attribute_intent
    }

    #[must_use]
    pub fn with_resolved_from(mut self, span: brain_core::time::Span) -> Self {
        self.resolved_from = Some(span);
        self
    }

    #[must_use]
    pub const fn resolved_from(&self) -> Option<brain_core::time::Span> {
        self.resolved_from
    }

    /// Carry a replaced attribute write at its original record time.
    #[must_use]
    pub fn with_carried_attributes(spelling: &str, recorded_at: u64, attributes: Vec<u8>) -> Self {
        Self {
            spelling: spelling.to_owned(),
            attribute_intent: AttributeIntent::Set(attributes),
            attribute_recorded_at: Some(recorded_at),
            last_seen_at: None,
            resolved_from: None,
        }
    }

    /// Store the latest sighting when it differs from the row's first sighting.
    #[must_use]
    pub fn with_last_seen_at(mut self, row_recorded_at: u64, last_seen_at: u64) -> Self {
        self.last_seen_at = (last_seen_at != row_recorded_at).then_some(last_seen_at);
        self
    }

    /// The latest sighting, using the row time for payloads without a separate time.
    #[must_use]
    pub fn last_seen_at(&self, row_recorded_at: u64) -> u64 {
        self.last_seen_at.unwrap_or(row_recorded_at)
    }

    /// Return the spelling and any attribute write with its own record time.
    #[must_use]
    pub fn into_parts(self, mention_recorded_at: u64) -> (String, Option<(u64, Vec<u8>)>) {
        let last_seen_at = self.last_seen_at(mention_recorded_at);
        let attributes = match self.attribute_intent {
            AttributeIntent::Set(bytes) => {
                Some((self.attribute_recorded_at.unwrap_or(last_seen_at), bytes))
            }
            AttributeIntent::Unchanged => None,
        };
        (self.spelling, attributes)
    }

    /// Encode the marked spelling length, spelling, optional last-seen timestamp,
    /// resolved citation span, and any attribute write.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let (mark, attributes) = match &self.attribute_intent {
            AttributeIntent::Set(bytes) => (Self::SET_MARK, bytes.as_slice()),
            AttributeIntent::Unchanged => (Self::UNCHANGED_MARK, &[][..]),
        };
        let timestamp = self.attribute_recorded_at.map(u64::to_be_bytes);
        let carried = if timestamp.is_some() {
            Self::CARRIED_MARK
        } else {
            0
        };
        let timestamp_len = if timestamp.is_some() { 8 } else { 0 };
        let (last_seen_mark, last_seen_len) = if self.last_seen_at.is_some() {
            (Self::LAST_SEEN_MARK, 8)
        } else {
            (0, 0)
        };
        let n = u32::try_from(self.spelling.len())
            .unwrap_or(u32::MAX)
            .min(Self::RESOLVED_MARK - 1);
        let n = self.spelling.floor_char_boundary(n as usize);
        let attribute_len = if mark == Self::SET_MARK {
            8 + attributes.len()
        } else {
            0
        };
        let (resolution_mark, resolution_len) = if self.resolved_from.is_some() {
            (Self::RESOLVED_MARK, 8)
        } else {
            (0, 0)
        };
        let capacity = 4 + n + last_seen_len + timestamp_len + attribute_len + resolution_len;
        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(
            &(n as u32 | mark | carried | last_seen_mark | resolution_mark).to_be_bytes(),
        );
        out.extend_from_slice(&self.spelling.as_bytes()[..n]);
        if let Some(last_seen_at) = self.last_seen_at {
            out.extend_from_slice(&last_seen_at.to_be_bytes());
        }
        if let Some(span) = self.resolved_from {
            out.extend_from_slice(&span.start().to_be_bytes());
            out.extend_from_slice(&span.end().to_be_bytes());
        }
        if let Some(timestamp) = timestamp {
            out.extend_from_slice(&timestamp);
        }
        if mark == Self::SET_MARK {
            out.extend_from_slice(&(attributes.len() as u64).to_be_bytes());
            out.extend_from_slice(attributes);
        }
        out
    }

    /// Decode a payload a seal just opened.
    ///
    /// # Errors
    /// [`MentionKeyError::Unreadable`] if the length, spelling or
    /// either marked timestamp is invalid.
    pub fn decode(bytes: &[u8]) -> Result<Self, MentionKeyError> {
        let (header, bytes) = bytes
            .split_first_chunk()
            .ok_or(MentionKeyError::Unreadable)?;
        let header = u32::from_be_bytes(*header);
        let is_set = header & Self::SET_MARK != 0;
        let unchanged = header & Self::UNCHANGED_MARK != 0;
        let is_carried = header & Self::CARRIED_MARK != 0;
        let has_last_seen = header & Self::LAST_SEEN_MARK != 0;
        if is_set == unchanged || (is_carried && !is_set) {
            return Err(MentionKeyError::Unreadable);
        }
        let n = header & (Self::RESOLVED_MARK - 1);
        let (spelling, bytes) = bytes
            .split_at_checked(n as usize)
            .ok_or(MentionKeyError::Unreadable)?;
        let spelling =
            String::from_utf8(spelling.to_vec()).map_err(|_| MentionKeyError::Unreadable)?;
        let (last_seen_at, bytes) = if has_last_seen {
            let (timestamp, rest) = bytes
                .split_first_chunk()
                .ok_or(MentionKeyError::Unreadable)?;
            (Some(u64::from_be_bytes(*timestamp)), rest)
        } else {
            (None, bytes)
        };
        let (resolved_from, bytes) = if header & Self::RESOLVED_MARK != 0 {
            let (start, bytes) = bytes
                .split_first_chunk()
                .ok_or(MentionKeyError::Unreadable)?;
            let (end, rest) = bytes
                .split_first_chunk()
                .ok_or(MentionKeyError::Unreadable)?;
            let span =
                brain_core::time::Span::new(u32::from_be_bytes(*start), u32::from_be_bytes(*end))
                    .map_err(|_| MentionKeyError::Unreadable)?;
            (Some(span), rest)
        } else {
            (None, bytes)
        };
        let (attribute_recorded_at, attributes) = if is_carried {
            let (timestamp, attributes) = bytes
                .split_first_chunk()
                .ok_or(MentionKeyError::Unreadable)?;
            (Some(u64::from_be_bytes(*timestamp)), attributes)
        } else {
            (None, bytes)
        };
        let attribute_intent = if is_set {
            let (length, bytes) = attributes
                .split_first_chunk()
                .ok_or(MentionKeyError::Unreadable)?;
            if u64::from_be_bytes(*length) != bytes.len() as u64 {
                return Err(MentionKeyError::Unreadable);
            }
            AttributeIntent::Set(bytes.to_vec())
        } else if attributes.is_empty() {
            AttributeIntent::Unchanged
        } else {
            return Err(MentionKeyError::Unreadable);
        };
        Ok(Self {
            spelling,
            attribute_intent,
            attribute_recorded_at,
            last_seen_at,
            resolved_from,
        })
    }
}

// ---------------------------------------------------------------------------
// Range bounds.
// ---------------------------------------------------------------------------

/// Inclusive key bounds over every mention of one entity in one exact
/// namespace-space generation, in first-seen order.
#[must_use]
pub fn mentions_of_entity_bounds(scope: RowScope, entity_id: EntityId) -> (MentionKey, MentionKey) {
    let e = entity_id.to_bytes();
    (
        (scope.namespace_id, scope.space_id_bytes, e, 0, [0x00; 16]),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            e,
            u64::MAX,
            [0xFF; 16],
        ),
    )
}

/// Inclusive key bounds over the citations of one entity in an exact space.
pub fn citations_of_entity_bounds(
    scope: RowScope,
    entity: EntityId,
) -> (MentionCitationKey, MentionCitationKey) {
    let (low, high) = mentions_of_entity_bounds(scope, entity);
    (
        (low.0, low.1, low.2, low.3, low.4, [0; 16]),
        (high.0, high.1, high.2, high.3, high.4, [0xff; 16]),
    )
}

/// Inclusive key bounds over every mention one subject contributed in
/// one scope.
///
/// Takes a real subject, so the band it covers never includes a
/// tenant mention: those sit under
/// [`SubjectId::KNOWLEDGE_BASE`], the all-zero id no application string
/// derives and no write may name. That is the whole of the guarantee —
/// the erasure sweep enumerates through these bounds, and a tenant-level
/// name is not in them.
#[must_use]
pub fn mentions_of_subject_bounds(
    scope: RowScope,
    subject: SubjectId,
) -> (MentionBySubjectKey, MentionBySubjectKey) {
    let s = subject.to_bytes();
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            s,
            [0x00; 16],
            0,
            [0x00; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            s,
            [0xFF; 16],
            u64::MAX,
            [0xFF; 16],
        ),
    )
}

/// Inclusive key bounds over every mention one memory produced in one
/// scope.
#[must_use]
pub fn mentions_of_memory_bounds(
    scope: RowScope,
    memory_id: MemoryId,
) -> (MentionByMemoryKey, MentionByMemoryKey) {
    let m = memory_id.to_be_bytes();
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            m,
            [0x00; 16],
            0,
            [0x00; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            m,
            [0xFF; 16],
            u64::MAX,
            [0xFF; 16],
        ),
    )
}

/// Inclusive key bounds over every citation in one exact session and scope.
#[must_use]
pub fn mentions_of_session_bounds(
    scope: RowScope,
    session: brain_core::SessionId,
) -> (MentionBySessionKey, MentionBySessionKey) {
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            session.raw(),
            [0; 16],
            0,
            [0; 16],
            [0; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            session.raw(),
            [0xFF; 16],
            u64::MAX,
            [0xFF; 16],
            [0xFF; 16],
        ),
    )
}

/// Inclusive key bounds over every relation row one subject asserted in
/// one scope.
#[must_use]
pub fn relations_of_subject_bounds(
    scope: RowScope,
    subject: SubjectId,
) -> (RelationBySubjectKey, RelationBySubjectKey) {
    let s = subject.to_bytes();
    (
        (scope.namespace_id, scope.space_id_bytes, s, [0x00; 16]),
        (scope.namespace_id, scope.space_id_bytes, s, [0xFF; 16]),
    )
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::NamespaceId;
    use proptest::prelude::*;
    use redb::ReadableTable;

    fn scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn ring() -> InMemoryEntityKeys {
        InMemoryEntityKeys::new([7u8; KEY_LEN])
    }

    fn entity_facet_citation(
        txn: &WriteTransaction,
        scope: RowScope,
        entity: EntityId,
        memory: MemoryId,
        at: u64,
    ) -> MentionCitationKey {
        let keys = ring();
        let identity = || MentionIdentity::new(scope, entity, at, MentionSequence::FIRST, None);
        let aad = MentionAad::stable(scope, entity, None, at, MentionSequence::FIRST);
        let spelling = keys
            .seal_mention(None, &aad, &MentionPayload::named(at.to_string()).encode())
            .unwrap();
        let spelling = EntityMentionRow::new(identity(), spelling);
        let source = || MentionCitation::new(memory, brain_core::SessionId::from(1), at);
        let aad = MentionAad::citation(identity(), source());
        let attributes = keys
            .seal_mention(None, &aad, &MentionPayload::named("").encode())
            .unwrap();
        let citation = MentionCitationRow::new(&spelling, source(), attributes);
        put_mention_and_citation(txn, scope, None, &spelling, &citation).unwrap();
        citation.key()
    }

    fn entity_facet_changes(
        snapshot: &redb::ReadTransaction,
        scope: RowScope,
        from: u64,
    ) -> Vec<crate::space_stats::FacetChange> {
        use crate::space_stats::{facet_change_position, visit_facet_changes};

        let head = facet_change_position(snapshot, scope).unwrap();
        let mut changed = Vec::new();
        assert!(visit_facet_changes(snapshot, scope, from, head, |change| {
            changed.push(change);
        })
        .unwrap());
        changed
    }

    #[test]
    fn entity_facet_total_and_ordered_members_follow_committed_citations() {
        use crate::statement::evidence::EntityEvidenceReader;
        use redb::ReadableDatabase;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = redb::Database::create(&path).unwrap();
        let scope = scope();
        let sibling = RowScope::from_bytes(scope.namespace_id, [0xCD; 16]);
        let entity = EntityId::new();
        let other_entity = EntityId::new();
        let [a, b, c, uncited] =
            [1, 5, 9, 20].map(|slot| MemoryId::pack(scope.namespace_id, slot, 1));
        let assert_members = |snapshot: &ReadTransaction, scope, entity, expected: &[MemoryId]| {
            let facet = EntityFacetReader::open(snapshot, scope, entity).unwrap();
            let scan = EntityEvidenceReader::open(snapshot, scope, entity).unwrap();
            let expected_from_citations: Vec<_> = [a, b, c, uncited]
                .into_iter()
                .filter(|&id| scan.contains(id).unwrap())
                .collect();
            assert_eq!(expected_from_citations, expected);
            assert_eq!(facet.total().unwrap(), expected.len() as u64);
            let members = facet
                .members_after(None)
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(members, expected);
            for cursor in [a, b, c, uncited] {
                let next = facet
                    .members_after(Some(cursor))
                    .unwrap()
                    .next()
                    .transpose()
                    .unwrap();
                assert_eq!(next, expected.iter().copied().find(|&id| id > cursor));
            }
        };

        let write = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&write).unwrap();
        write.commit().unwrap();
        let empty = db.begin_read().unwrap();
        let write = db.begin_write().unwrap();
        entity_facet_citation(&write, scope, entity, c, 10);
        let first = entity_facet_citation(&write, scope, entity, a, 10);
        assert_eq!(entity_facet_citation(&write, scope, entity, a, 10), first);
        let last = entity_facet_citation(&write, scope, entity, a, 20);
        set_citation_archived(&write, last, true).unwrap();
        entity_facet_citation(&write, scope, entity, b, 10);
        entity_facet_citation(&write, scope, other_entity, a, 10);
        entity_facet_citation(&write, sibling, entity, a, 10);
        entity_facet_citation(&write, scope, entity, MemoryId::NULL, 10);
        write.commit().unwrap();
        assert_members(&empty, scope, entity, &[]);
        let all = db.begin_read().unwrap();
        assert_members(&all, scope, entity, &[a, b, c]);

        let write = db.begin_write().unwrap();
        remove_citation(&write, scope, None, first).unwrap();
        write.commit().unwrap();
        assert_members(&db.begin_read().unwrap(), scope, entity, &[a, b, c]);

        let write = db.begin_write().unwrap();
        remove_citation(&write, scope, None, last).unwrap();
        write.abort().unwrap();
        assert_members(&db.begin_read().unwrap(), scope, entity, &[a, b, c]);

        let write = db.begin_write().unwrap();
        remove_citation(&write, scope, None, last).unwrap();
        write.commit().unwrap();
        assert_members(&all, scope, entity, &[a, b, c]);
        drop((empty, all, db));

        let reopened = redb::Database::open(path).unwrap();
        let snapshot = reopened.begin_read().unwrap();
        assert_members(&snapshot, scope, entity, &[b, c]);
        assert_members(&snapshot, scope, other_entity, &[a]);
        assert_members(&snapshot, sibling, entity, &[a]);
    }

    proptest! {
        #[test]
        fn entity_facet_member_pages_resume_after_the_cursor(
            operations in prop::collection::vec((0..8u16, any::<bool>()), 0..32),
            page_size in 1..8usize,
        ) {
            use redb::ReadableDatabase;

            let db = redb::Database::builder()
                .create_with_backend(redb::backends::InMemoryBackend::new())
                .unwrap();
            let scope = scope();
            let entity = EntityId::new();
            let write = db.begin_write().unwrap();
            materialize_entity_facets(&write).unwrap();
            let mut expected = BTreeMap::new();
            for (slot, add) in operations {
                let memory = MemoryId::pack(scope.namespace_id, u64::from(slot), 1);
                if add {
                    let key = entity_facet_citation(&write, scope, entity, memory, 10);
                    expected.insert(memory, key);
                } else if let Some(key) = expected.remove(&memory) {
                    remove_citation(&write, scope, None, key).unwrap();
                }
            }
            write.commit().unwrap();

            let snapshot = db.begin_read().unwrap();
            let facet = EntityFacetReader::open(&snapshot, scope, entity).unwrap();
            prop_assert_eq!(facet.total().unwrap(), expected.len() as u64);
            let expected: Vec<_> = expected.into_keys().collect();
            let mut cursor = None;
            for page in expected.chunks(page_size) {
                let members = facet.members_after(cursor).unwrap()
                    .take(page_size)
                    .collect::<Result<Vec<_>, _>>().unwrap();
                prop_assert_eq!(members, page);
                cursor = page.last().copied();
            }
            prop_assert!(facet.members_after(cursor).unwrap().next().is_none());
        }

        #[test]
        fn entity_facet_total_pages_cover_only_the_pinned_scope(
            citations in prop::collection::vec((0..8u8, 0..8u64), 1..32),
            page_size in 1..8usize,
        ) {
            use redb::ReadableDatabase;
            use std::collections::BTreeSet;

            let db = redb::Database::builder()
                .create_with_backend(redb::backends::InMemoryBackend::new())
                .unwrap();
            let scope = scope();
            let sibling = RowScope::from_bytes(scope.namespace_id, [0xCD; 16]);
            let write = db.begin_write().unwrap();
            let mut model = BTreeMap::<_, BTreeSet<_>>::new();
            for (entity, slot) in citations {
                let entity = EntityId::from_bytes([entity; 16]);
                let memory = MemoryId::pack(scope.namespace_id, slot, 1);
                entity_facet_citation(&write, scope, entity, memory, 10);
                model.entry(entity).or_default().insert(memory);
            }
            let later = EntityId::from_bytes([u8::MAX; 16]);
            let memory = MemoryId::pack(scope.namespace_id, 1, 1);
            entity_facet_citation(&write, sibling, later, memory, 10);
            write.commit().unwrap();

            let before = db.begin_read().unwrap();
            let totals = EntityFacetTotals::open(&before, scope).unwrap();
            let write = db.begin_write().unwrap();
            entity_facet_citation(&write, scope, later, memory, 10);
            write.commit().unwrap();

            let expected: Vec<_> = model
                .into_iter()
                .map(|(entity, members)| (entity, members.len() as u64))
                .collect();
            let mut cursor = None;
            for page in expected.chunks(page_size) {
                let actual = totals.totals_after(cursor).unwrap()
                    .take(page_size)
                    .collect::<Result<Vec<_>, _>>().unwrap();
                prop_assert_eq!(actual, page);
                for &(entity, count) in page {
                    prop_assert_eq!(totals.total(entity).unwrap(), count);
                }
                cursor = page.last().map(|(entity, _)| *entity);
            }
            prop_assert!(totals.totals_after(cursor).unwrap().next().is_none());
            prop_assert_eq!(totals.total(later).unwrap(), 0);
            let after = db.begin_read().unwrap();
            let current = EntityFacetTotals::open(&after, scope).unwrap();
            prop_assert_eq!(current.totals_after(cursor).unwrap().next().transpose().unwrap(),
                Some((later, 1)));
        }
    }

    /// The ranking of `scope` as `(entity, total)`, reading at most `limit` rows.
    fn ranked(db: &redb::Database, scope: RowScope, limit: usize) -> Vec<(EntityId, u64)> {
        use redb::ReadableDatabase;
        let snapshot = db.begin_read().unwrap();
        EntityMentionRanking::open(&snapshot, scope)
            .unwrap()
            .most_mentioned(limit)
            .unwrap()
    }

    #[test]
    fn the_most_mentioned_entities_of_a_space_are_a_bounded_prefix_kept_in_step_with_citations() {
        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = scope();
        let sibling = RowScope::from_bytes(scope.namespace_id, [0xCD; 16]);
        // A ward's attending physician, a pump in an ops log and a filed
        // contract: cited by three, two and one distinct memories.
        let physician = EntityId::from_bytes([3; 16]);
        let pump = EntityId::from_bytes([1; 16]);
        let contract = EntityId::from_bytes([2; 16]);
        let memory = |slot| MemoryId::pack(scope.namespace_id, slot, 1);
        let write = db.begin_write().unwrap();
        materialize_entity_facets(&write).unwrap();
        let mut physician_citations = Vec::new();
        for slot in 1..=3 {
            physician_citations.push(entity_facet_citation(
                &write,
                scope,
                physician,
                memory(slot),
                10,
            ));
        }
        // One memory citing the pump under two spellings counts once.
        entity_facet_citation(&write, scope, pump, memory(1), 10);
        entity_facet_citation(&write, scope, pump, memory(1), 20);
        entity_facet_citation(&write, scope, pump, memory(2), 10);
        entity_facet_citation(&write, scope, contract, memory(4), 10);
        entity_facet_citation(&write, sibling, contract, memory(5), 10);
        write.commit().unwrap();

        assert_eq!(
            ranked(&db, scope, 8),
            [(physician, 3), (pump, 2), (contract, 1)]
        );
        // A bounded read returns only the prefix.
        assert_eq!(ranked(&db, scope, 2), [(physician, 3), (pump, 2)]);
        assert!(ranked(&db, scope, 0).is_empty());
        // Another space's citations rank only there.
        assert_eq!(ranked(&db, sibling, 8), [(contract, 1)]);

        // A count change moves the entity: its old row is gone.
        let write = db.begin_write().unwrap();
        for slot in 5..=7 {
            entity_facet_citation(&write, scope, contract, memory(slot), 10);
        }
        remove_citation(&write, scope, None, physician_citations[0]).unwrap();
        write.commit().unwrap();
        assert_eq!(
            ranked(&db, scope, 8),
            [(contract, 4), (pump, 2), (physician, 2)],
            "equal totals rank by entity id, and each entity holds one row"
        );

        // The last citation removed leaves no row.
        let write = db.begin_write().unwrap();
        for key in &physician_citations[1..] {
            remove_citation(&write, scope, None, *key).unwrap();
        }
        write.commit().unwrap();
        assert_eq!(ranked(&db, scope, 8), [(contract, 4), (pump, 2)]);

        // An unranked entity leaves the ranking until it is ranked again.
        let write = db.begin_write().unwrap();
        unrank_entity(&write, scope, contract).unwrap();
        write.commit().unwrap();
        assert_eq!(ranked(&db, scope, 8), [(pump, 2)]);
        let write = db.begin_write().unwrap();
        rerank_entity(&write, scope, contract).unwrap();
        write.commit().unwrap();
        assert_eq!(ranked(&db, scope, 8), [(contract, 4), (pump, 2)]);

        // A purged space ranks nothing; its sibling keeps its ranking.
        let write = db.begin_write().unwrap();
        purge_entity_facets(&write, scope).unwrap();
        write.commit().unwrap();
        assert!(ranked(&db, scope, 8).is_empty());
        assert_eq!(ranked(&db, sibling, 8), [(contract, 1)]);
    }

    #[test]
    fn an_aborted_citation_leaves_the_ranking_unchanged() {
        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = scope();
        let entity = EntityId::from_bytes([9; 16]);
        let write = db.begin_write().unwrap();
        materialize_entity_facets(&write).unwrap();
        write.commit().unwrap();
        let write = db.begin_write().unwrap();
        entity_facet_citation(
            &write,
            scope,
            entity,
            MemoryId::pack(scope.namespace_id, 1, 1),
            10,
        );
        write.abort().unwrap();
        assert!(ranked(&db, scope, 8).is_empty());
    }

    #[test]
    fn entity_facet_feed_records_only_committed_membership_additions() {
        use crate::space_stats::FacetChange;
        use redb::ReadableDatabase;

        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
        let scope = scope();
        let sibling = RowScope::from_bytes(scope.namespace_id, [0xCD; 16]);
        let entity = EntityId::new();
        let before = db.begin_read().unwrap();
        let write = db.begin_write().unwrap();
        let memory = MemoryId::pack(scope.namespace_id, 1, 1);
        entity_facet_citation(&write, scope, entity, memory, 10);
        write.abort().unwrap();
        assert!(entity_facet_changes(&db.begin_read().unwrap(), scope, 0).is_empty());

        let write = db.begin_write().unwrap();
        let memories = [5, 2, 9].map(|slot| MemoryId::pack(scope.namespace_id, slot, 1));
        let entities = [entity, EntityId::new(), entity];
        entity_facet_citation(&write, scope, entity, MemoryId::NULL, 10);
        for (id, entity) in memories.into_iter().zip(entities) {
            let key = entity_facet_citation(&write, scope, entity, id, 10);
            assert_eq!(entity_facet_citation(&write, scope, entity, id, 10), key);
            entity_facet_citation(&write, scope, entity, id, 20);
            assert!(set_citation_archived(&write, key, true).unwrap());
            assert!(set_citation_archived(&write, key, false).unwrap());
        }
        entity_facet_citation(&write, sibling, entity, memory, 10);
        write.commit().unwrap();
        assert!(entity_facet_changes(&before, scope, 0).is_empty());
        let after = db.begin_read().unwrap();
        assert_eq!(
            entity_facet_changes(&after, scope, 0),
            entities.map(FacetChange::Entity)
        );
        assert_eq!(
            entity_facet_changes(&after, sibling, 0),
            [FacetChange::Entity(entity)]
        );
    }

    #[test]
    fn entity_facet_feed_records_only_the_last_removed_citation_of_each_entity() {
        use crate::space_stats::{facet_change_position, FacetChange};
        use crate::statement::evidence::EntityEvidenceReader;
        use redb::ReadableDatabase;

        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
        let scope = scope();
        let memory = MemoryId::pack(scope.namespace_id, 1, 1);
        let entity = EntityId::new();
        let other_entity = EntityId::new();
        let write = db.begin_write().unwrap();
        let first = entity_facet_citation(&write, scope, entity, memory, 10);
        let last = entity_facet_citation(&write, scope, entity, memory, 20);
        entity_facet_citation(&write, scope, other_entity, memory, 30);
        assert!(set_citation_archived(&write, last, true).unwrap());
        write.commit().unwrap();
        let before = db.begin_read().unwrap();
        let position = facet_change_position(&before, scope).unwrap();

        let write = db.begin_write().unwrap();
        assert!(
            remove_citation(&write, scope, None, first)
                .unwrap()
                .citation_removed
        );
        write.commit().unwrap();
        let after_first = db.begin_read().unwrap();
        assert!(entity_facet_changes(&after_first, scope, position).is_empty());
        assert!(EntityEvidenceReader::open(&after_first, scope, entity)
            .unwrap()
            .contains(memory)
            .unwrap());

        let write = db.begin_write().unwrap();
        assert!(
            remove_citation(&write, scope, None, last)
                .unwrap()
                .citation_removed
        );
        assert!(
            !remove_citation(&write, scope, None, last)
                .unwrap()
                .citation_removed
        );
        write.commit().unwrap();
        let after_last = db.begin_read().unwrap();
        assert_eq!(
            entity_facet_changes(&after_last, scope, position),
            [FacetChange::Entity(entity)]
        );
        assert!(!EntityEvidenceReader::open(&after_last, scope, entity)
            .unwrap()
            .contains(memory)
            .unwrap());
        assert!(EntityEvidenceReader::open(&after_last, scope, other_entity)
            .unwrap()
            .contains(memory)
            .unwrap());
    }

    #[test]
    fn name_tag_is_equal_for_two_subjects_and_differs_by_type() {
        // The tag is the whole reason the uniqueness constraint can
        // exist: it is computable by every writer in the space, so two
        // subjects spelling a name the same way land on one key.
        let k = ring();
        let a = k
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "acme corp",
            )
            .unwrap();
        let b = k
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "acme corp",
            )
            .unwrap();
        assert_eq!(a, b);
        let other_type = k
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(2),
                "acme corp",
            )
            .unwrap();
        assert_ne!(a, other_type);
    }

    #[test]
    fn name_tag_needs_its_key_and_differs_between_spaces() {
        // A tag under another space's key is a different tag, so no
        // index key crosses a space boundary; and once the space key is
        // destroyed no tag is computable at all.
        let a = InMemoryEntityKeys::new([1u8; KEY_LEN])
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "acme corp",
            )
            .unwrap();
        let b = InMemoryEntityKeys::new([2u8; KEY_LEN])
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "acme corp",
            )
            .unwrap();
        assert_ne!(a, b);

        let mut k = ring();
        k.destroy_space();
        assert_eq!(
            k.name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "acme corp"
            ),
            Err(MentionKeyError::NoSpaceKey)
        );
    }

    #[test]
    fn name_tag_preimage_is_length_prefixed_against_collision() {
        // (type, name) is a two-part preimage; without the length
        // prefix a type-boundary shift could produce one tag for two
        // different entities.
        let k = ring();
        let a = k
            .name_tag(crate::TagGeneration::FIRST, EntityTypeId::from(1), "ab")
            .unwrap();
        let b = k
            .name_tag(crate::TagGeneration::FIRST, EntityTypeId::from(1), "a")
            .unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn a_mention_opens_only_under_its_own_subject_key() {
        let mut k = ring();
        let s1 = SubjectId::from_bytes([1; 16]);
        let s2 = SubjectId::from_bytes([2; 16]);
        k.mint_subject(s1).unwrap();
        k.mint_subject(s2).unwrap();

        let eid = EntityId::new();
        let aad = MentionAad::stable(scope(), eid, Some(s1), 100, MentionSequence::FIRST);
        let sealed = k
            .seal_mention(Some(s1), &aad, &MentionPayload::named("Acme Corp").encode())
            .unwrap();

        let opened = k.open_mention(Some(s1), &aad, &sealed).unwrap();
        assert_eq!(
            MentionPayload::decode(&opened).unwrap().spelling,
            "Acme Corp"
        );
        assert_eq!(
            k.open_mention(Some(s2), &aad, &sealed),
            Err(MentionKeyError::Unreadable)
        );
    }

    #[test]
    fn a_mention_does_not_open_against_another_rows_associated_data() {
        // The seal is bound to the stable spelling identity, so a
        // ciphertext relocated to another entity, subject, sequence,
        // instant, or space fails to open rather than yielding a name.
        let mut k = ring();
        let s = SubjectId::from_bytes([1; 16]);
        k.mint_subject(s).unwrap();
        let eid = EntityId::new();
        let sequence = MentionSequence::FIRST;
        let aad = MentionAad::stable(scope(), eid, Some(s), 100, sequence);
        let sealed = k
            .seal_mention(Some(s), &aad, &MentionPayload::named("Acme Corp").encode())
            .unwrap();

        for other in [
            MentionAad::stable(scope(), EntityId::new(), Some(s), 100, sequence),
            MentionAad::stable(
                scope(),
                eid,
                Some(SubjectId::from_bytes([2; 16])),
                100,
                sequence,
            ),
            MentionAad::stable(
                scope(),
                eid,
                Some(s),
                100,
                MentionSequence::from_key_bytes([1; 16]),
            ),
            MentionAad::stable(scope(), eid, Some(s), 101, sequence),
            MentionAad::stable(
                RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]),
                eid,
                Some(s),
                100,
                sequence,
            ),
        ] {
            assert_eq!(
                k.open_mention(Some(s), &other, &sealed),
                Err(MentionKeyError::Unreadable)
            );
        }
    }

    #[test]
    fn destroying_a_subject_key_makes_its_mention_unreadable() {
        // This is erasure phase 1 as the entity layer sees it: the row
        // is untouched and the plaintext is gone, which is a different
        // claim from a range delete.
        let mut k = ring();
        let s = SubjectId::from_bytes([3; 16]);
        k.mint_subject(s).unwrap();
        let eid = EntityId::new();
        let aad = MentionAad::stable(scope(), eid, Some(s), 5, MentionSequence::FIRST);
        let sealed = k
            .seal_mention(Some(s), &aad, &MentionPayload::named("Priya").encode())
            .unwrap();
        assert!(k.open_mention(Some(s), &aad, &sealed).is_ok());

        assert!(k.destroy_subject(s));
        assert_eq!(
            k.open_mention(Some(s), &aad, &sealed),
            Err(MentionKeyError::NoSubjectKey)
        );
        assert!(!k.destroy_subject(s));
    }

    #[test]
    fn payload_round_trips_spelling_and_attributes() {
        for payload in [
            MentionPayload::new("São Paulo", AttributeIntent::Set(vec![0xDE, 0xAD])),
            MentionPayload::new("São Paulo", AttributeIntent::Set(Vec::new())),
            MentionPayload::with_carried_attributes("São Paulo", 42, Vec::new()),
        ] {
            assert_eq!(MentionPayload::decode(&payload.encode()).unwrap(), payload);
        }
        let empty = MentionPayload::default();
        assert_eq!(MentionPayload::decode(&empty.encode()).unwrap(), empty);
        assert_eq!(
            MentionPayload::decode(&[0u8; 2]),
            Err(MentionKeyError::Unreadable)
        );
    }

    #[test]
    fn payload_round_trips_last_seen_for_each_attribute_intent() {
        for (payload, expected) in [
            (
                MentionPayload::new("Alice", AttributeIntent::Set(vec![1])),
                Some((30, vec![1])),
            ),
            (
                MentionPayload::with_carried_attributes("Alice", 20, vec![2]),
                Some((20, vec![2])),
            ),
            (MentionPayload::named("Alice"), None),
        ] {
            assert_eq!(payload.clone().with_last_seen_at(10, 10), payload);
            let original = MentionPayload::decode(&payload.encode()).unwrap();
            assert_eq!(original, payload);
            assert_eq!(original.last_seen_at(10), 10);

            let marked = payload.with_last_seen_at(10, 30);
            let decoded = MentionPayload::decode(&marked.encode()).unwrap();
            assert_eq!(decoded, marked);
            assert_eq!(decoded.last_seen_at(10), 30);
            assert_eq!(decoded.into_parts(10), ("Alice".to_owned(), expected));
        }
    }

    #[test]
    fn payload_without_last_seen_mark_uses_row_time() {
        let length_one = 1u64.to_be_bytes();
        let length_zero = 0u64.to_be_bytes();
        let carried_at = 5u64.to_be_bytes();
        for (bytes, expected) in [
            (b"\x10\x00\x00\x01A".to_vec(), None),
            (
                [&b"\x80\x00\x00\x01A"[..], &length_one, &[1]].concat(),
                Some((10, vec![1])),
            ),
            (
                [&b"\x80\x00\x00\x01A"[..], &length_zero].concat(),
                Some((10, Vec::new())),
            ),
            (
                [&b"\xc0\x00\x00\x01A"[..], &carried_at, &length_one, &[1]].concat(),
                Some((5, vec![1])),
            ),
        ] {
            let payload = MentionPayload::decode(&bytes).unwrap();
            assert_eq!(payload.last_seen_at(10), 10);
            assert_eq!(payload.into_parts(10), ("A".to_owned(), expected));
        }
        for malformed in [
            &b"\x00\x00\x00\x01A"[..],
            &b"\x80\x00\x00\x01A"[..],
            &b"\x30\x00\x00\x01A"[..],
        ] {
            assert_eq!(
                MentionPayload::decode(malformed),
                Err(MentionKeyError::Unreadable)
            );
        }
    }

    #[test]
    fn mention_row_round_trips_through_redb() {
        use crate::tables::fresh_db;
        use redb::ReadableDatabase;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let mut k = ring();
        let s = SubjectId::from_bytes([4; 16]);
        k.mint_subject(s).unwrap();
        let eid = EntityId::new();
        let aad = MentionAad::stable(scope(), eid, Some(s), 42, MentionSequence::FIRST);
        let row = EntityMentionRow::new(
            MentionIdentity::new(scope(), eid, 42, MentionSequence::FIRST, Some(s)),
            k.seal_mention(Some(s), &aad, &MentionPayload::named("Acme").encode())
                .unwrap(),
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
            t.insert(&row.key(), &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
        let (lo, hi) = mentions_of_entity_bounds(scope(), eid);
        let got = t.range(lo..=hi).unwrap().next().unwrap().unwrap().1.value();
        assert_eq!(got, row);
        let opened = k
            .open_mention(
                got.subject(),
                &MentionAad::of_row(scope(), &got),
                &got.sealed,
            )
            .unwrap();
        assert_eq!(MentionPayload::decode(&opened).unwrap().spelling, "Acme");
    }

    #[test]
    fn stable_and_citation_aad_bind_distinct_identities() {
        let mut keys = ring();
        let subject = SubjectId::from_bytes([0x22; 16]);
        keys.mint_subject(subject).unwrap();
        let entity = EntityId::new();
        let sequence = MentionSequence::FIRST;
        let stable = MentionAad::stable(scope(), entity, Some(subject), 71, sequence);
        let citation = MentionAad::citation(
            MentionIdentity::new(scope(), entity, 71, sequence, Some(subject)),
            MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(3), 72),
        );
        let stable_seal = keys
            .seal_mention(
                Some(subject),
                &stable,
                &MentionPayload::named("Acme").encode(),
            )
            .unwrap();
        let citation_seal = keys
            .seal_mention(Some(subject), &citation, b"set:owner=team")
            .unwrap();
        assert!(keys
            .open_mention(Some(subject), &stable, &stable_seal)
            .is_ok());
        assert_eq!(
            keys.open_mention(Some(subject), &citation, &stable_seal),
            Err(MentionKeyError::Unreadable)
        );
        assert_eq!(
            keys.open_mention(Some(subject), &stable, &citation_seal),
            Err(MentionKeyError::Unreadable)
        );

        for changed in [
            MentionAad::citation(
                MentionIdentity::new(scope(), entity, 71, sequence, Some(subject)),
                MentionCitation::new(MemoryId::from_raw(10), brain_core::SessionId::from(3), 72),
            ),
            MentionAad::citation(
                MentionIdentity::new(scope(), entity, 71, sequence, Some(subject)),
                MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(4), 72),
            ),
            MentionAad::citation(
                MentionIdentity::new(scope(), entity, 71, sequence, Some(subject)),
                MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(3), 73),
            ),
        ] {
            assert_eq!(
                keys.open_mention(Some(subject), &changed, &citation_seal),
                Err(MentionKeyError::Unreadable)
            );
        }
    }

    #[test]
    fn mentions_of_one_entity_scan_in_recorded_at_order() {
        // The earliest surviving mention is what a read renders, so key
        // order has to be record-axis order, not insertion order.
        use crate::tables::fresh_db;
        use redb::ReadableDatabase;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let mut k = ring();
        let eid = EntityId::new();
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
            for (i, at) in [300u64, 100, 200].into_iter().enumerate() {
                let s = SubjectId::from_bytes([u8::try_from(i).unwrap() + 1; 16]);
                k.mint_subject(s).unwrap();
                let sequence =
                    MentionSequence::from_key_bytes(u128::try_from(i).unwrap().to_be_bytes());
                let aad = MentionAad::stable(scope(), eid, Some(s), at, sequence);
                let row = EntityMentionRow::new(
                    MentionIdentity::new(scope(), eid, at, sequence, Some(s)),
                    k.seal_mention(Some(s), &aad, &MentionPayload::named("x").encode())
                        .unwrap(),
                );
                t.insert(&row.key(), &row).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
        let (lo, hi) = mentions_of_entity_bounds(scope(), eid);
        let order: Vec<u64> = t
            .range(lo..=hi)
            .unwrap()
            .map(|e| e.unwrap().1.value().first_seen_at())
            .collect();
        assert_eq!(order, vec![100, 200, 300]);
    }

    #[test]
    fn the_knowledge_base_subject_is_outside_erasure() {
        // A KB entity has no contributing subject, so nothing an
        // erasure destroys reaches it.
        assert!(SubjectId::KNOWLEDGE_BASE.is_knowledge_base());
        assert!(!SubjectId::from_bytes([1; 16]).is_knowledge_base());
    }
}
