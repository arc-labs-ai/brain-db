//! The keystore, and the rule that it cannot be rolled back.
//!
//! The keystore holds every key below the deployment's key-encryption key:
//!
//! ```text
//! KEK            outside the data directory (`crate::kek_file`)
//!  ▼ wraps
//! SPACE KEY      one per (namespace, space), HERE and never in the space
//!  ▼ wraps       directory. Also the name-tag MAC key (`crate::space_key`).
//! SUBJECT DK     one per subject, 256-bit stored random
//!  ▼ wraps
//! ROW KEY        a shared row's own key, wrapped once per listed subject
//! ```
//!
//! Destroying a key makes every ciphertext under it unrecoverable wherever
//! that ciphertext exists, backups included — a subject's data key reaches
//! that subject's payloads, and a space key reaches every subject in the
//! space plus every name tag in it, which is why a space or namespace purge
//! destroys the space key first. That is the whole of Brain's erasure
//! guarantee, and it has exactly one way to fail: restore a keystore backup
//! taken before a destruction and the wrapped key is live again, so every
//! pre-erasure snapshot decrypts while the signed receipt still asserts the
//! destruction.
//!
//! # Rotation
//!
//! A space key rotates in two durable steps, so the engine can log the
//! rotation between them and re-key the entity name tags it alone can reach:
//!
//! 1. [`Keystore::stage_space_key_rotation`] mints the next generation and
//!    persists it sealed beside the active one, under a [`RotationId`]. The
//!    active generation is unchanged: every tag, wrap and unwrap still uses
//!    it. A space holds at most one staged rotation.
//! 2. [`Keystore::complete_space_key_rotation`] rewraps every subject data key
//!    under the staged generation and makes it the active one, in one write of
//!    the state file. Completing a rotation that is already active is a no-op,
//!    so completion is idempotent.
//!
//! Between the two, [`Keystore::rotation_tag_keys`] serves both name-tag MAC
//! keys, and [`Keystore::abandon_space_key_rotation`] drops a staged
//! generation that was never applied. A crash anywhere leaves either the old
//! generation fully active with the staged one recoverable, or the new
//! generation fully active — never a space with neither.
//!
//! [`Keystore::name_tag_mac_key_at`] serves the name-tag MAC key of a named
//! generation: the active one, the staged one, and the one the last
//! activation retired. The engine computes every tag under the generation
//! its own snapshot records, so a snapshot taken before an activation keeps
//! finding its tags after it, and an index already on a staged generation
//! whose activation failed keeps resolving under the staged key.
//!
//! The retired generation serves name-tag keys only — no data key is wrapped
//! under it — and lives in memory only: the activation's state write
//! replaces it on disk, so no state file written after the activation holds
//! it. It is retired for good when the space's next rotation is staged, when
//! the space key is destroyed, when its owner drops it
//! ([`Keystore::drop_retired_space_key`]), and when the process exits — no snapshot
//! survives a restart. One retired generation per space bounds what is held,
//! and a snapshot older than two activations is refused with
//! [`KeystoreError::TagGenerationUnavailable`] rather than answered under
//! another key.
//!
//! No payload is rewritten and a subject data key does not rotate here:
//! rewriting that subject's payloads is the engine's work, not the
//! keystore's. A rotation is not a destruction and appends no record. Nothing
//! stays encrypted under the retired generation once completion commits, so
//! there is no key whose absence anyone must be able to prove.
//!
//! # The open rule
//!
//! A keystore opens only **at or ahead of** the anchored destruction log.
//!
//! - A keystore whose applied position is behind the log's head does not open.
//!   It names how far behind it is and refuses; nothing activates, no read
//!   returns plaintext.
//! - An operator reconciles it **forward** with [`replay_destructions`], which
//!   applies each missing record — destroying the wrapped key that backup
//!   carried — and leaves the keystore at the anchored head, where it opens.
//!   Forward is the only reconciliation offered: a keystore backup already
//!   loses every key minted after it was taken, and this rule adds that it
//!   cannot *gain* one.
//! - A keystore that has applied a destruction the log does not carry has
//!   diverged and does not open either. Removing a record from the replica
//!   therefore takes the keystore offline rather than restoring a key.
//! - Only [`reanchor_destruction_log`] recovers a lost replica. It publishes a
//!   new log whose first record is a signed operator attestation of the
//!   keystore's head. That record exposes the loss of all preceding positions.
//!   The next open applies the attestation. A keystore older than the attested
//!   head is refused as diverged.
//!
//! # Erasure order
//!
//! A destruction is a record before it is an absence:
//!
//! 1. sign the record and make it durable in the keystore's own state;
//! 2. replicate it to write-once storage under separate custody, or **refuse
//!    the erasure** — a destruction the engine cannot prove is durable is one
//!    it must not certify in a receipt;
//! 3. destroy the wrapped key and write the tombstone.
//!
//! A crash anywhere in that sequence leaves a *pending* destruction rather
//! than a tombstone for a key that still exists. The next open re-replicates
//! and re-applies it, idempotently, so applying twice is indistinguishable
//! from applying once.
//!
//! The record's unit is one key, so erasing a subject across three spaces plus
//! its row-key wrappings is a run of destructions, each independently
//! recorded, confirmed and replayable. The caller names the subject and the
//! keystore names the slots: [`Keystore::wrappings_beneath`] enumerates the
//! row-key wrappings hanging from a subject's data key, so phase 1 destroys
//! every one of them without recomputing a row id, and a wrapping the caller
//! has forgotten about is not a wrapping that survives.
//!
//! # Dead slots, and when they go
//!
//! A purge destroys one key and appends one record, so every key beneath that
//! space key is left as ciphertext with no record of its own. Keeping them is
//! what lets a later unwrap cite the record that destroyed the space instead
//! of reporting a missing key. They are collected only once the purge is
//! complete — the space's storage released, nothing left anywhere holding an
//! id rooted at that space key — because at that point there is no caller
//! left to ask. The keystore cannot see a space directory, so the caller
//! certifies it ([`PurgeReleased`]), and the space key's tombstone and its
//! replicated record are never collected: a purge stays provable with no slot
//! beneath it.
//!
//! # What this does not bind
//!
//! The rule is enforced where the engine opens the keystore, so a rollback
//! cannot be *served*. An operator holding both the key-encryption key and the
//! replica, unwrapping a snapshot offline, is not bound by it — but the
//! anchored log then carries a record their restored keystore's chain lacks,
//! which is a divergence a tenant can verify without the operator's
//! cooperation.
//!
//! Destroying a wrapped key rewrites the state file, so the bytes of the key
//! that was destroyed are gone from the file the engine will read. Blocks a
//! previous version of the file occupied are the medium's business, as they
//! are for any store.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use aws_lc_rs::digest::{digest, SHA256};
use aws_lc_rs::rand::fill;
use zeroize::Zeroizing;

use crate::destruction_log::{
    hex, verify_chain, ChainHash, DestructionRecord, LogError, LogSigner, LogVerifier,
    SignedRecord, GENESIS, SIGNED_RECORD_LEN,
};
use crate::generation::{GenerationBindingId, GenerationKeyNames, GenerationProbe};
use crate::sealed::{Binding, CryptoError, KeyRing, SealedSecret};
use crate::space_key::{wrapping_ring, NameTagMacKey, SpaceKey};
use crate::write_once::{FileReplica, ReplicaError, WriteOnceReplica};

mod persistence;
pub use persistence::KeyPersistenceError;
use persistence::Persistence;

/// Bytes in a data key. A data key is 256 bits of stored randomness and is
/// never derived from the space key or the subject id: a derived key is
/// recomputable, and a recomputable key cannot be destroyed.
pub const DATA_KEY_LEN: usize = 32;

const GENERATION_ROOT_PURPOSE: &str = "brain/keystore/generation-root";

/// Which key tree a state file holds. A file names its kind and is opened
/// only as that kind.
///
/// [`Binding`]'s structural tag is part of the AEAD associated data of every
/// space-key slot and every wrapped key. The reader checks the custody tree kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CustodyKind {
    /// A namespace's registry or entity key tree, opened by [`Keystore::open`].
    Namespace,
    /// A namespace's generation custody of space keys, opened through
    /// [`crate::GenerationKeystore`].
    Generation,
}

#[derive(Clone, Copy)]
enum GenerationAdmission {
    Fresh,
    Existing,
}

/// The payload class of a space key's own slot, sealed under the deployment
/// key ring.
const SPACE_KEY_PURPOSE: &str = "brain/keystore/space-key";

/// The payload class of a key wrapped beneath a space key or beneath a
/// subject data key.
const DATA_KEY_PURPOSE: &str = "brain/keystore/wrapped-key";

/// How many wrapping levels a resolution will walk. The tree is three deep
/// below the KEK, so anything longer is a corrupt or cyclic state file rather
/// than a key.
const MAX_WRAP_DEPTH: usize = 8;

/// The first generation a minted space key carries. Generations start at 1 so
/// that 0 can mean "wrapped beneath a key that does not rotate" — a row key
/// under a subject data key.
const FIRST_GENERATION: u32 = 1;

/// The generation a key wrapped beneath a subject data key carries. A subject
/// data key does not rotate in the keystore, so its children have one
/// generation and it is not 1.
const UNROTATED: u32 = 0;

/// Identifies one destroyable key. An identifier, never content: it is what a
/// destruction record and a receipt name.
///
/// Derived from the scope the key belongs to, so the engine recomputes it from
/// `ns.meta` during an erasure rather than storing a second index. It is
/// stable and therefore a correlation handle inside one namespace; a surface
/// that shows it to a tenant owes it the engine's opaque-handle encoding.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyId([u8; 32]);

impl KeyId {
    /// The space key for one `(namespace, space)` — the key every subject
    /// data key in the space is wrapped under, the key the name-tag MAC key
    /// is derived from, and the key a space or namespace purge destroys
    /// first.
    ///
    /// The id does not carry the generation: a rotation replaces the key
    /// material in this slot and leaves the id alone, so a destruction
    /// record and a receipt name one id for the space however often it has
    /// rotated.
    #[must_use]
    pub fn space_key(namespace: &str, space: &str) -> Self {
        Self::derive(b"brain/keystore/space-key\0", &[namespace, space])
    }

    /// The data key for one subject in one space — the key an erasure
    /// destroys.
    #[must_use]
    pub fn subject_data_key(namespace: &str, space: &str, subject: &str) -> Self {
        Self::derive(b"brain/keystore/subject-dk\0", &[namespace, space, subject])
    }

    /// The **space-level payload key** for one `(namespace, space)` — the
    /// sibling of the subject data keys, for the payload classes of a row
    /// that names no contributing end user.
    ///
    /// Its own id space, and that is the whole of what this constructor is
    /// for. The key sits at the same level of the tree as a subject data key
    /// and is wrapped under the same space key, but it is not one: a
    /// destruction record naming it is a record about a key no subject
    /// erasure can reach, and a record derived from the subject domain would
    /// say otherwise. The id a receipt and a tombstone carry therefore reads
    /// under the class of key that was actually destroyed.
    ///
    /// It names no subject because there is none to name: this key exists
    /// precisely for the rows that have no subject, and an `ERASE` names a
    /// `SubjectId` and derives its slot from those bytes, so no erasure can
    /// address this id at all. A space purge destroys the parent space key
    /// and the payload dies with the space.
    #[must_use]
    pub fn space_payload_key(namespace: &str, space: &str) -> Self {
        Self::derive(b"brain/keystore/space-payload-key\0", &[namespace, space])
    }

    /// One subject's wrapping of a shared row's key. A shared row keeps its
    /// own key, wrapped once per listed subject; destroying the last wrapping
    /// destroys the row key with it.
    #[must_use]
    pub fn row_key_wrapping(namespace: &str, space: &str, subject: &str, row: &str) -> Self {
        Self::derive(
            b"brain/keystore/row-key-wrapping\0",
            &[namespace, space, subject, row],
        )
    }

    /// The signed re-anchor record's id names the operator-attested head.
    /// The record destroys no key.
    #[must_use]
    pub fn reanchor_attestation(head_seq: u64, head_hash: &ChainHash) -> Self {
        Self::derive(
            b"brain/destruction-log/reanchor-attestation\0",
            &[
                &head_seq.to_string(),
                &crate::destruction_log::hex(head_hash),
            ],
        )
    }

    fn derive(domain: &[u8], parts: &[&str]) -> Self {
        // NUL-separated: no namespace, space, subject or row identifier
        // contains a NUL, so two different scopes cannot produce one id.
        let mut preimage = Vec::with_capacity(domain.len() + 64);
        preimage.extend_from_slice(domain);
        for part in parts {
            preimage.extend_from_slice(part.as_bytes());
            preimage.push(0);
        }
        let d = digest(&SHA256, &preimage);
        let mut out = [0u8; 32];
        out.copy_from_slice(d.as_ref());
        Self(out)
    }

    /// Take an id back from its stored bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// The id's bytes, as a record carries them.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for KeyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex(&self.0))
    }
}

impl fmt::Debug for KeyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KeyId({})", hex(&self.0))
    }
}

/// What a keystore keeps where a destroyed key used to be: the destruction
/// record that destroyed it. A durable tombstone, so a restore replays
/// destructions rather than resurrecting keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tombstone {
    /// Position of the destruction record in the anchored log.
    pub seq: u64,
    /// That record's link hash, which is what ties this tombstone to the
    /// replicated evidence.
    pub record_hash: ChainHash,
    /// When the destruction was recorded.
    pub recorded_at_unix_ms: u64,
}

/// The outcome of a destruction, and the evidence a receipt cites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Destroyed {
    /// The key the destruction names.
    pub key_id: KeyId,
    /// What proves the destruction: its signed record, or the re-anchor that covers it.
    pub evidence: DestructionEvidence,
    /// The keystore's durable tombstone.
    pub tombstone: Tombstone,
    /// Whether a wrapped key was present to destroy. False when the
    /// destruction was already applied, or when a replay reached a key a
    /// backup never carried — both of which record the destruction anyway.
    pub key_was_live: bool,
}

/// Evidence for a key destruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestructionEvidence {
    /// The signed record in the anchored log.
    Logged(SignedRecord),
    /// Destroyed at a position the re-anchored log no longer carries.
    /// The operator attestation covers it, and the tombstone is the
    /// keystore's remaining evidence.
    BeforeReanchor {
        /// The sequence of the operator attestation.
        anchor_seq: u64,
    },
}

impl DestructionEvidence {
    /// Returns the signed record when the anchored log carries it.
    #[must_use]
    pub const fn logged(&self) -> Option<SignedRecord> {
        match self {
            Self::Logged(record) => Some(*record),
            Self::BeforeReanchor { .. } => None,
        }
    }
}

/// One staged rotation of one space key: random, minted when the rotation is
/// staged, and carried by the engine's log record of it, so a record names
/// exactly the staged generation it applies and no other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RotationId([u8; 16]);

impl RotationId {
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl fmt::Display for RotationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex(&self.0))
    }
}

/// A rotation persisted in the keystore and not yet active: the space is
/// still on `from_generation`, and `to_generation`'s key is sealed beside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedRotation {
    /// The space key's id, unchanged by the rotation.
    pub space_key: KeyId,
    /// The staged rotation.
    pub rotation: RotationId,
    /// The generation still active.
    pub from_generation: u32,
    /// The generation the rotation activates.
    pub to_generation: u32,
}

/// The name-tag MAC keys of a staged rotation: the active generation's and
/// the staged generation's. What re-keys every tag in the space.
#[derive(Debug)]
pub struct RotationTagKeys {
    pub old: NameTagMacKey,
    pub new: NameTagMacKey,
}

/// What completing a rotation did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationCompletion {
    /// The staged generation is now active.
    Activated(Rotated),
    /// The space was already on this generation or a later one: nothing
    /// changed.
    AlreadyActive { generation: u32 },
}

/// What a space-key rotation did. No payload is in it, because a rotation
/// rewrites none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rotated {
    /// The space key's id, unchanged by the rotation.
    pub space_key: KeyId,
    /// The generation that was retired.
    pub from_generation: u32,
    /// The generation now wrapping the subject data keys.
    pub to_generation: u32,
    /// How many subject data keys were rewrapped. Their key material is
    /// unchanged, so every payload under them still opens.
    pub data_keys_rewrapped: usize,
}

/// What a space purge destroyed: the space key, and the count of wrapped keys
/// that can never be unwrapped again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Purged {
    /// The space key's destruction, with the replicated record a receipt
    /// cites.
    pub space_key: Destroyed,
    /// How many wrapped keys in the space the destruction orphaned — every
    /// subject data key in it and every row-key wrapping beneath those. They
    /// stay in the keystore as ciphertext under a destroyed key, so a later
    /// unwrap of one answers with the record that destroyed the space rather
    /// than with a missing key. They leave once the purge is complete and
    /// nothing can name them, through
    /// [`Keystore::collect_purged_space`].
    pub keys_orphaned: usize,
}

/// What a collection removed from a purged space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Collected {
    /// The purged space key the collected slots were rooted at.
    pub space_key: KeyId,
    /// The destruction record that destroyed it. Still here as a tombstone
    /// and still in the replica, so the purge stays provable after the slots
    /// are gone — what a collection drops is ciphertext, never evidence.
    pub destroyed_by_seq: u64,
    /// How many dead slots left the state file.
    pub slots_collected: usize,
}

/// Why a collection was refused, as the caller that could not certify the
/// purge states it. A refusal leaves every dead slot in place, where each one
/// still cites the record that destroyed the space.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{detail}")]
pub struct PurgeIncomplete {
    /// What the caller could not vouch for, for the operator's log.
    pub detail: String,
}

impl PurgeIncomplete {
    /// Refuse with a reason.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

/// Certifying that a purged space holds nothing that can still name a key
/// beneath it.
///
/// A purge destroys one key and records one destruction, so every key under
/// that space key is left as a slot with no record of its own. Those slots
/// are kept deliberately — a later unwrap of one answers with the record that
/// destroyed the space rather than reporting a missing key — and the
/// condition for dropping one is that nothing can ask about it any more:
/// the space's directories released, no row and no index entry left anywhere
/// holding an id rooted at that space key.
///
/// The keystore cannot observe that. It never touches a space directory, so
/// the completion of a purge is a caller's statement, exactly as a tag
/// reindex is: pass [`SpaceStorageReleased`] from the caller that released
/// the storage, and [`RefuseCollection`] from one that does not know.
pub trait PurgeReleased {
    /// Whether `(namespace, space)`'s storage is gone, so that no readable
    /// structure can present a key id rooted at its space key.
    ///
    /// # Errors
    /// [`PurgeIncomplete`] when the caller cannot vouch for it — which
    /// refuses the collection rather than dropping a slot something can still
    /// ask about.
    fn released(&self, namespace: &str, space: &str) -> Result<(), PurgeIncomplete>;
}

/// A certifier that refuses every collection.
///
/// What a caller with no knowledge of the space's storage passes, so that the
/// refusal is explicit at the call site instead of a slot dropped on an
/// assumption. The state file keeps growing, which is the cheaper failure.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefuseCollection;

impl PurgeReleased for RefuseCollection {
    fn released(&self, _namespace: &str, _space: &str) -> Result<(), PurgeIncomplete> {
        Err(PurgeIncomplete::new(
            "this caller cannot tell whether the purged space's storage is released, so no slot is collected",
        ))
    }
}

/// A certifier for the caller that released the space's storage itself.
///
/// Passed by the purge path after it has released the space's directories and
/// dropped the structures that cited its rows — the one caller that knows the
/// ids are unaskable, because it is the one that made them so. Using it
/// anywhere else turns "this key was destroyed, here is the record" into "no
/// such key" for a slot something can still name, which is the distinction a
/// receipt rests on.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpaceStorageReleased;

impl PurgeReleased for SpaceStorageReleased {
    fn released(&self, _namespace: &str, _space: &str) -> Result<(), PurgeIncomplete> {
        Ok(())
    }
}

/// What an operator's forward reconciliation did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replayed {
    /// The position the keystore was at before the replay.
    pub from_seq: u64,
    /// The anchored head it now sits at.
    pub through_seq: u64,
    /// How many of the replayed records found a live wrapped key and destroyed
    /// it. These are the keys the backup resurrected.
    pub keys_destroyed: usize,
}

/// The attestation and pending destructions published to a re-anchored log.
#[derive(Debug)]
pub struct Reanchored {
    /// Position the operator attested.
    pub attested_head: u64,
    /// Hash at the attested position.
    pub attested_hash: ChainHash,
    /// Pending destructions carried into the new log.
    pub pending_carried: usize,
    /// The signed attestation that starts the new log.
    pub record: SignedRecord,
}

/// What can go wrong opening or using a keystore.
#[derive(Debug, thiserror::Error)]
pub enum KeystoreError {
    /// The attested position differs from the keystore's applied position.
    /// The re-anchor is refused before any writes.
    #[error("the operator attested head {attested}, but the keystore has applied through {applied_through}")]
    AttestationMismatch { attested: u64, applied_through: u64 },

    /// The replica path already exists. The re-anchor is refused before any writes.
    #[error("a destruction-log replica already exists at {path}; a re-anchor never replaces one")]
    ReplicaPresent { path: PathBuf },

    #[error("existing generation custody state is missing")]
    GenerationStateMissing,
    #[error("fresh generation custody already has state")]
    GenerationStateExists,
    #[error("generation custody owner or persisted state is unreconciled")]
    GenerationUnreconciled,
    #[error("generation custody state changed; reopen required")]
    GenerationStateChanged,
    #[error("generation root binding does not match")]
    GenerationBindingMismatch,
    #[error("generation root has an invalid binding envelope")]
    InvalidGenerationEnvelope,
    #[error("keystore persistence: {0}")]
    Persistence(#[from] KeyPersistenceError),
    /// The keystore is behind the anchored destruction log: it carries wrapped
    /// keys that have been destroyed. It does not open until the missing
    /// records are replayed into it.
    #[error(
        "the keystore is behind its destruction log: applied through {applied_through}, anchored head {anchored_head}, {missing} destruction(s) not applied"
    )]
    BehindDestructionLog {
        applied_through: u64,
        anchored_head: u64,
        missing: u64,
    },

    /// The keystore has applied a destruction the anchored log does not carry,
    /// or carries under a different hash. Neither side can be reconciled into
    /// the other, so the keystore does not open.
    #[error("the keystore has diverged from its destruction log at seq {seq}: {detail}")]
    Diverged { seq: u64, detail: &'static str },

    /// The log does not verify: a rewritten record, a removed record, or one
    /// this engine did not sign.
    #[error("the destruction log does not verify: {0}")]
    Chain(#[from] LogError),

    /// The write-once replica could not be read or written. A cold keystore
    /// open is refused; spaces already open keep serving.
    #[error("the destruction log's write-once replica is unavailable: {0}")]
    ReplicaUnavailable(#[from] ReplicaError),

    /// The erasure is refused: the destruction record could not be confirmed
    /// in the replica, and the wrapped key is left alone. The record stays
    /// pending and the next open re-replicates it.
    #[error("erasure refused: destruction record {seq} was not confirmed in the write-once replica: {source}")]
    ErasureUnconfirmed {
        seq: u64,
        #[source]
        source: ReplicaError,
    },

    /// The key was destroyed. The record that destroyed it is named, so a
    /// caller can cite the evidence rather than report a missing key.
    #[error("data key {key_id} was destroyed by destruction record {seq}")]
    KeyDestroyed { key_id: KeyId, seq: u64 },

    /// No such wrapped key, and no destruction record for it either.
    #[error("no data key {key_id} in this keystore")]
    UnknownDataKey { key_id: KeyId },

    /// A slot already holds a wrapped key. Overwriting it would orphan every
    /// payload under the key it replaced.
    #[error("data key {key_id} is already wrapped in this keystore")]
    AlreadyWrapped { key_id: KeyId },

    /// The space key this key would be wrapped under, or derived from, is not
    /// in the keystore. A space is minted before anything is written in it.
    #[error("no space key {key_id} in this keystore")]
    UnknownSpaceKey { key_id: KeyId },

    /// The space key was destroyed — a space or namespace purge. No subject
    /// data key in the space unwraps and no name tag is computable, and that
    /// is the purge's guarantee rather than a fault.
    #[error("space key {key_id} was destroyed by destruction record {seq}: no key in this space unwraps and no name tag is computable")]
    SpaceKeyDestroyed { key_id: KeyId, seq: u64 },

    /// A collection was asked for a space that still has a key. Collecting
    /// beneath a live space key would delete keys that still unwrap, so the
    /// space key must be destroyed first.
    #[error("space key {key_id} is live; only a purged space's dead slots are collected")]
    SpaceKeyLive { key_id: KeyId },

    /// The collection was refused because the caller could not certify that
    /// the purged space's storage is gone. Every dead slot stays, and every
    /// one of them still cites the record that destroyed the space.
    #[error(
        "collection of purged space key {key_id} refused: the purge is not complete: {source}"
    )]
    CollectionRefused {
        key_id: KeyId,
        #[source]
        source: PurgeIncomplete,
    },

    /// The space already has a key. Minting a second would orphan every
    /// payload in the space; a new key for an existing space is a rotation.
    #[error("space key {key_id} already exists; a new key for a live space is a rotation")]
    SpaceKeyExists { key_id: KeyId },

    /// A wrapped key names a generation of its parent that is no longer
    /// current, which means a rotation did not reach it. Named rather than
    /// reported as a failed decryption, because the repair is to rewrap it.
    #[error("data key {key_id} is wrapped under generation {wrapped_at} of its parent, which is at generation {current}")]
    StaleWrapping {
        key_id: KeyId,
        wrapped_at: u32,
        current: u32,
    },

    /// A wrapping chain did not reach a space key within eight levels, which
    /// is a corrupt or cyclic state file rather than a key.
    #[error("the wrapping chain for data key {key_id} does not reach a space key")]
    WrapChainUnrooted { key_id: KeyId },

    /// The space already has a staged rotation that is not complete. A
    /// second one is refused until the first is completed or abandoned, so a
    /// space never has two generations waiting to become active.
    #[error("space key {key_id} has a staged rotation {rotation} to generation {to_generation} that is not complete")]
    RotationPending {
        key_id: KeyId,
        rotation: RotationId,
        to_generation: u32,
    },

    /// No rotation with this id and target generation is staged for the space
    /// key, on top of the generation it would follow.
    #[error("space key {key_id} has no staged rotation {rotation} to generation {to_generation}")]
    RotationNotStaged {
        key_id: KeyId,
        rotation: RotationId,
        to_generation: u32,
    },

    /// The space key holds no name-tag key for this generation: it is not
    /// the active generation, the staged one, or the generation the last
    /// activation retired while it is still served.
    #[error("space key {key_id} serves no name-tag key for generation {generation}")]
    TagGenerationUnavailable { key_id: KeyId, generation: u32 },

    /// A data key must be [`DATA_KEY_LEN`] bytes of stored randomness.
    #[error("a data key is {DATA_KEY_LEN} raw random bytes")]
    InvalidDataKey,

    /// The state file could not be read or written.
    #[error("keystore state at {path}: {source}")]
    State {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// The state file is not a keystore this build reads.
    #[error("keystore state at {path} is malformed: {reason}")]
    StateMalformed { path: PathBuf, reason: String },

    /// Sealing or unwrapping failed.
    #[error("{0}")]
    Crypto(#[from] CryptoError),
}

/// Generate a data key from the system random source.
///
/// Stored random, never derived: a key derived from the space key and the
/// subject id costs no storage and is recomputable, so it cannot be destroyed
/// without destroying the space key and every other subject with it.
///
/// # Errors
/// [`KeystoreError::Crypto`] when the system random source fails.
pub fn generate_data_key() -> Result<Zeroizing<[u8; DATA_KEY_LEN]>, KeystoreError> {
    let mut key = Zeroizing::new([0u8; DATA_KEY_LEN]);
    fill(key.as_mut()).map_err(|_| CryptoError::SealFailed)?;
    Ok(key)
}

#[derive(Debug, Default, Clone)]
struct State {
    space_keys: BTreeMap<KeyId, SpaceKeyEntry>,
    rotations: BTreeMap<KeyId, StagedRoot>,
    wrapped: BTreeMap<KeyId, WrappedKey>,
    tombstones: BTreeMap<KeyId, Tombstone>,
    applied_through: u64,
    applied_head: ChainHash,
    pending: BTreeMap<u64, SignedRecord>,
}

/// One space's key, sealed under the deployment key ring.
#[derive(Debug, Clone)]
struct SpaceKeyEntry {
    /// Which rotation of this space's key the slot holds. Authenticated with
    /// the ciphertext, so an operator cannot make a retired generation
    /// current by editing the number.
    generation: u32,
    sealed: SealedSecret,
}

/// A space key's next generation, sealed and persisted before it is active.
#[derive(Debug, Clone)]
struct StagedRoot {
    rotation: RotationId,
    entry: SpaceKeyEntry,
}

/// One key wrapped beneath another: a subject data key under its space key, a
/// row-key wrapping under the subject data key that holds it.
///
/// `sealed.kek_id` carries the **parent's generation** rather than a
/// key-encryption key id, because the ring that wrapped it is the parent's
/// wrapping subkey at that generation.
#[derive(Debug, Clone)]
struct WrappedKey {
    /// The key one level up. Stored rather than recomputed, so a purge and a
    /// rotation enumerate a space's keys without the caller naming each
    /// subject.
    parent: KeyId,
    sealed: SealedSecret,
}

impl WrappedKey {
    /// The generation of the parent that wrapped this key.
    const fn generation(&self) -> u32 {
        self.sealed.kek_id
    }
}

/// The state file's layout: flat, sorted, and fixed-width where it can be, so
/// one keystore state has one encoding and two keystores that applied the same
/// destructions are byte-identical.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Persisted {
    kind: PersistedKind,
    applied_through: u64,
    applied_head: [u8; 32],
    space_keys: Vec<PersistedSpaceKey>,
    rotations: Vec<PersistedRotation>,
    wrapped: Vec<PersistedKey>,
    tombstones: Vec<PersistedTombstone>,
    pending: Vec<[u8; SIGNED_RECORD_LEN]>,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
enum PersistedKind {
    Namespace,
    Generation,
}

impl From<CustodyKind> for PersistedKind {
    fn from(kind: CustodyKind) -> Self {
        match kind {
            CustodyKind::Namespace => Self::Namespace,
            CustodyKind::Generation => Self::Generation,
        }
    }
}

impl From<PersistedKind> for CustodyKind {
    fn from(kind: PersistedKind) -> Self {
        match kind {
            PersistedKind::Namespace => Self::Namespace,
            PersistedKind::Generation => Self::Generation,
        }
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct PersistedSpaceKey {
    key_id: [u8; 32],
    generation: u32,
    sealed: SealedSecret,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct PersistedRotation {
    key_id: [u8; 32],
    rotation: [u8; 16],
    generation: u32,
    sealed: SealedSecret,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct PersistedKey {
    key_id: [u8; 32],
    parent: [u8; 32],
    wrapped: SealedSecret,
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct PersistedTombstone {
    key_id: [u8; 32],
    seq: u64,
    record_hash: [u8; 32],
    recorded_at_unix_ms: u64,
}

/// Which level of the key tree a wrapping hangs from. Named at the call site
/// rather than inferred from the state file, so a row key is never wrapped
/// under a space key because its subject's data key happened to be missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parent {
    /// A space key: what a subject data key wraps under.
    Space(KeyId),
    /// A subject data key: what a shared row's key wraps under, once per
    /// listed subject.
    DataKey(KeyId),
}

/// Whether a reconciliation may apply records the keystore has never seen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Behind {
    /// The engine's open: being behind is a refusal.
    Refuse,
    /// The operator's replay: being behind is the work.
    Replay,
}

/// An open keystore: at or ahead of the anchored destruction log, and able to
/// unwrap.
pub struct Keystore<R: WriteOnceReplica> {
    persistence: Persistence,
    kind: CustodyKind,
    state: State,
    /// Each space's generation retired by its last activation, held in
    /// memory only and serving name-tag keys only; see the module's
    /// rotation section for when it is retired.
    retired: BTreeMap<KeyId, SpaceKeyEntry>,
    replica: R,
    verifier: LogVerifier,
}

/// Authenticated observation, not a revocable lifecycle or plaintext-key lease.
#[derive(Debug)]
pub struct GenerationRootProof {
    names: GenerationKeyNames,
    binding: GenerationBindingId,
    key_id: KeyId,
    rotation: u32,
}

impl GenerationRootProof {
    pub fn names(&self) -> &GenerationKeyNames {
        &self.names
    }
    pub fn binding(&self) -> GenerationBindingId {
        self.binding
    }
    pub fn key_id(&self) -> KeyId {
        self.key_id
    }
    pub fn rotation(&self) -> u32 {
        self.rotation
    }
}

impl<R: WriteOnceReplica> fmt::Debug for Keystore<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Keystore")
            .field("path", &self.persistence.path())
            .field("space_keys", &self.state.space_keys.len())
            .field("wrapped", &self.state.wrapped.len())
            .field("destroyed", &self.state.tombstones.len())
            .field("applied_through", &self.state.applied_through)
            .finish()
    }
}

impl<R: WriteOnceReplica> Keystore<R> {
    #[cfg(test)]
    fn inject_persistence_fault(&mut self, point: Option<persistence::FaultPoint>) {
        self.persistence.inject(point);
    }

    #[cfg(test)]
    pub fn generation_sync_fault(&mut self, fail: bool) {
        self.inject_persistence_fault(if fail {
            Some(persistence::FaultPoint::DirectorySync)
        } else {
            None
        });
    }

    #[cfg(test)]
    pub fn rewrite_generation_binding_fixture(
        path: &Path,
        key_id: KeyId,
        binding: [u8; 16],
    ) -> Result<(), KeystoreError> {
        let mut state = load(path, CustodyKind::Generation)?;
        let entry = state
            .space_keys
            .get_mut(&key_id)
            .ok_or(KeystoreError::UnknownSpaceKey { key_id })?;
        entry.sealed.ciphertext[..16].copy_from_slice(&binding);
        save_kind(path, &state, CustodyKind::Generation)
    }

    /// Open the keystore at `path` against its destruction log.
    ///
    /// An absent file is a keystore with no keys, which is how a deployment
    /// starts. A present one is verified against the log before it serves
    /// anything: the whole chain is checked, a crashed erasure is
    /// re-replicated and re-applied, and a keystore behind the anchored head
    /// is refused.
    ///
    /// # Errors
    /// [`KeystoreError::BehindDestructionLog`] when destructions are missing,
    /// [`KeystoreError::Diverged`] when it has applied a destruction the log
    /// does not carry, [`KeystoreError::Chain`] when the log does not verify,
    /// [`KeystoreError::ReplicaUnavailable`] when the replica cannot be
    /// reached, [`KeystoreError::State`] when the file cannot be read.
    pub fn open(path: &Path, replica: R, verifier: LogVerifier) -> Result<Self, KeystoreError> {
        Self::open_kind(path, replica, verifier, CustodyKind::Namespace)
    }

    fn open_kind(
        path: &Path,
        replica: R,
        verifier: LogVerifier,
        kind: CustodyKind,
    ) -> Result<Self, KeystoreError> {
        let persistence = Persistence::open(path)?;
        let mut state = load(path, kind)?;
        reconcile(path, &mut state, &replica, &verifier, Behind::Refuse, kind)?;
        Ok(Self {
            persistence,
            kind,
            state,
            retired: BTreeMap::new(),
            replica,
            verifier,
        })
    }

    /// Explicit generation custody admission. A new owner cannot adopt an existing file;
    /// an existing owner cannot turn absence into a fresh keystore.
    pub fn create_generation(
        path: &Path,
        replica: R,
        verifier: LogVerifier,
    ) -> Result<Self, KeystoreError> {
        Self::admit_generation(path, replica, verifier, GenerationAdmission::Fresh)
    }

    pub fn open_existing_generation(
        path: &Path,
        replica: R,
        verifier: LogVerifier,
    ) -> Result<Self, KeystoreError> {
        Self::admit_generation(path, replica, verifier, GenerationAdmission::Existing)
    }

    fn admit_generation(
        path: &Path,
        replica: R,
        verifier: LogVerifier,
        admission: GenerationAdmission,
    ) -> Result<Self, KeystoreError> {
        match fs::symlink_metadata(path) {
            Ok(metadata) if !metadata.is_file() => {
                return Err(KeystoreError::GenerationUnreconciled)
            }
            Ok(_) if matches!(admission, GenerationAdmission::Fresh) => {
                return Err(KeystoreError::GenerationStateExists)
            }
            Ok(_) => {}
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && matches!(admission, GenerationAdmission::Existing) =>
            {
                return Err(KeystoreError::GenerationStateMissing)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(KeystoreError::State {
                    path: path.to_owned(),
                    source,
                })
            }
        }
        Self::open_kind(path, replica, verifier, CustodyKind::Generation)
    }

    /// Mint the space key for `(namespace, space)`, wrapped under the
    /// deployment key ring and held here — never in the space directory.
    ///
    /// One call per space, before anything is written in it. Minting a second
    /// key for a live space would orphan every payload in it, so that is a
    /// rotation ([`Keystore::stage_space_key_rotation`]) and not a mint.
    ///
    /// # Errors
    /// [`KeystoreError::SpaceKeyExists`] when the space already has a key;
    /// [`KeystoreError::SpaceKeyDestroyed`] when the space was purged — a
    /// purged space is not re-minted in its own slot, because the identity of
    /// a re-created space is a new identity and therefore a new id.
    pub fn mint_space_key(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
    ) -> Result<KeyId, KeystoreError> {
        self.mint_root(ring, namespace, space, None)
    }

    fn mint_root(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
        binding: Option<GenerationBindingId>,
    ) -> Result<KeyId, KeystoreError> {
        self.persistence.require_ready()?;
        if (self.kind == CustodyKind::Generation) != binding.is_some() {
            return Err(KeystoreError::InvalidGenerationEnvelope);
        }
        let key_id = KeyId::space_key(namespace, space);
        if let Some(t) = self.state.tombstones.get(&key_id) {
            return Err(KeystoreError::SpaceKeyDestroyed { key_id, seq: t.seq });
        }
        if self.state.space_keys.contains_key(&key_id) {
            return Err(KeystoreError::SpaceKeyExists { key_id });
        }
        let space_key = SpaceKey::generate()?;
        let slot = root_slot(key_id, FIRST_GENERATION, binding);
        let sealed = space_key.seal_under(ring, root_binding(namespace, &slot, binding))?;
        let sealed = with_binding_prefix(sealed, binding);
        self.state.space_keys.insert(
            key_id,
            SpaceKeyEntry {
                generation: FIRST_GENERATION,
                sealed,
            },
        );
        // The exclusive mutable borrow hides this insertion until commit returns.
        // A failed commit removes exactly this new slot, including on uncertainty.
        if let Err(error) = save_owned(&mut self.persistence, &self.state, self.kind) {
            self.state.space_keys.remove(&key_id);
            return Err(error);
        }
        Ok(key_id)
    }

    pub fn mint_generation_root(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
    ) -> Result<GenerationRootProof, KeystoreError> {
        let binding = GenerationBindingId::generate()?;
        self.mint_root(ring, names.namespace(), names.space(), Some(binding))?;
        match self.probe_generation_root(ring, names, Some(binding))? {
            GenerationProbe::Live(proof) => Ok(proof),
            _ => Err(KeystoreError::GenerationUnreconciled),
        }
    }

    /// Prove only this exact generation custody root after custody and anchored-log checks.
    pub fn probe_generation_root(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        expected: Option<GenerationBindingId>,
    ) -> Result<GenerationProbe, KeystoreError> {
        self.persistence.require_ready()?;
        if self.kind != CustodyKind::Generation {
            return Err(KeystoreError::InvalidGenerationEnvelope);
        }
        if !self.state.pending.is_empty() {
            return Err(KeystoreError::GenerationUnreconciled);
        }
        match fs::symlink_metadata(self.persistence.path().with_extension("tmp")) {
            Ok(_) => return Err(KeystoreError::GenerationUnreconciled),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(KeystoreError::State {
                    path: self.persistence.path().to_owned(),
                    source,
                })
            }
        }
        match fs::symlink_metadata(self.persistence.path()) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Err(KeystoreError::GenerationUnreconciled),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(KeystoreError::GenerationStateMissing)
            }
            Err(source) => {
                return Err(KeystoreError::State {
                    path: self.persistence.path().to_owned(),
                    source,
                })
            }
        }
        let disk = load(self.persistence.path(), self.kind)?;
        let key_id = KeyId::space_key(names.namespace(), names.space());
        if !same_root(
            self.state.space_keys.get(&key_id),
            disk.space_keys.get(&key_id),
        ) || !same_root(
            self.state
                .rotations
                .get(&key_id)
                .map(|staged| &staged.entry),
            disk.rotations.get(&key_id).map(|staged| &staged.entry),
        ) || self
            .state
            .tombstones
            .get(&key_id)
            .map(|t| (t.seq, t.record_hash))
            != disk.tombstones.get(&key_id).map(|t| (t.seq, t.record_hash))
            || self.state.applied_through != disk.applied_through
            || self.state.applied_head != disk.applied_head
            || !disk.pending.is_empty()
        {
            return Err(KeystoreError::GenerationStateChanged);
        }
        let records = self.replica.read_from(1)?;
        let (first_seq, prev) =
            log_anchor(&records).map_or((1, GENESIS), |a| (a.record.seq, a.record.prev));
        verify_chain(&records, first_seq, prev, &self.verifier)?;
        if records.last().map_or(0, |record| record.record.seq) != self.replica.head_seq()?
            || records.last().map_or(0, |record| record.record.seq) != self.state.applied_through
            || records.last().map_or(GENESIS, |record| record.hash()) != self.state.applied_head
        {
            return Err(KeystoreError::GenerationUnreconciled);
        }
        if let Some(tombstone) = self.state.tombstones.get(&key_id) {
            return Ok(GenerationProbe::Destroyed(*tombstone));
        }
        let Some(entry) = self.state.space_keys.get(&key_id) else {
            return Ok(GenerationProbe::Absent);
        };
        let binding = generation_binding(&entry.sealed)?;
        self.space_key(ring, names.namespace(), key_id)?;
        if expected.is_some_and(|expected| expected != binding) {
            return Err(KeystoreError::GenerationBindingMismatch);
        }
        Ok(GenerationProbe::Live(GenerationRootProof {
            names: names.clone(),
            binding,
            key_id,
            rotation: entry.generation,
        }))
    }

    /// Whether `(namespace, space)` has a live space key.
    #[must_use]
    pub fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
        let id = KeyId::space_key(namespace, space);
        self.persistence.ready()
            && !self.state.tombstones.contains_key(&id)
            && self.state.space_keys.contains_key(&id)
    }

    /// Which rotation of its key a space is on, or `None` if it has none.
    #[must_use]
    pub fn space_key_generation(&self, namespace: &str, space: &str) -> Option<u32> {
        if !self.persistence.ready() {
            return None;
        }
        self.state
            .space_keys
            .get(&KeyId::space_key(namespace, space))
            .map(|e| e.generation)
    }

    /// The MAC key for `(namespace, space)`'s entity name tags, derived from
    /// that space's key under its own domain.
    ///
    /// The tag has to be comparable across every subject in the space, so it
    /// cannot be keyed below space level; and because it is keyed at space
    /// level, no subject-key destruction reaches a tag. Destroying the space
    /// key makes every tag in the space incomputable at once, which is what a
    /// purge relies on.
    ///
    /// # Errors
    /// [`KeystoreError::SpaceKeyDestroyed`] after a purge — no tag is
    /// computable at all; [`KeystoreError::UnknownSpaceKey`] when the space
    /// has no key; [`KeystoreError::Crypto`] when the slot does not open
    /// under this ring.
    pub fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
    ) -> Result<NameTagMacKey, KeystoreError> {
        Ok(self
            .space_key(ring, namespace, KeyId::space_key(namespace, space))?
            .name_tag_mac_key())
    }

    /// The name-tag MAC key of generation `generation` of `(namespace,
    /// space)`'s key: the active generation, the staged one, or the
    /// generation the last activation retired, until it is retired for good.
    ///
    /// The engine keys every tag by the generation its own index records, so
    /// a reader whose snapshot predates an activation, and a writer whose
    /// index is on a staged generation whose activation has not happened yet,
    /// each compute the tags that index holds.
    ///
    /// # Errors
    /// [`KeystoreError::TagGenerationUnavailable`] for any other generation;
    /// otherwise as [`Keystore::name_tag_mac_key`].
    pub fn name_tag_mac_key_at(
        &self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError> {
        let key_id = KeyId::space_key(namespace, space);
        self.persistence.require_ready()?;
        if let Some(t) = self.state.tombstones.get(&key_id) {
            return Err(KeystoreError::SpaceKeyDestroyed { key_id, seq: t.seq });
        }
        let active = self
            .state
            .space_keys
            .get(&key_id)
            .ok_or(KeystoreError::UnknownSpaceKey { key_id })?;
        let entry = [
            Some(active),
            self.state
                .rotations
                .get(&key_id)
                .map(|staged| &staged.entry),
            self.retired.get(&key_id),
        ]
        .into_iter()
        .flatten()
        .find(|entry| entry.generation == generation)
        .ok_or(KeystoreError::TagGenerationUnavailable { key_id, generation })?;
        Ok(self
            .open_root_entry(ring, namespace, key_id, entry)?
            .name_tag_mac_key())
    }

    /// Wrap `data_key` — one subject's data key in one space — into the slot
    /// `key_id` names, **under that space's key**.
    ///
    /// # Errors
    /// [`KeystoreError::KeyDestroyed`] when that id has been destroyed — a
    /// destroyed key is never re-created in its own slot, because a re-created
    /// subject gets a new epoch and therefore a new id;
    /// [`KeystoreError::AlreadyWrapped`] when the slot is occupied;
    /// [`KeystoreError::InvalidDataKey`] for a key of the wrong length;
    /// [`KeystoreError::UnknownSpaceKey`] when the space has no key;
    /// [`KeystoreError::SpaceKeyDestroyed`] when the space was purged.
    pub fn wrap_data_key(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
        key_id: KeyId,
        data_key: &[u8],
    ) -> Result<(), KeystoreError> {
        self.wrap_under(
            ring,
            namespace,
            Parent::Space(KeyId::space_key(namespace, space)),
            key_id,
            data_key,
        )
    }

    /// Wrap a shared row's key for one of its listed subjects, **under that
    /// subject's data key**.
    ///
    /// A shared row keeps its own stored-random key, wrapped once per listed
    /// subject. Each wrapping is its own destroyable slot, so an erasure
    /// enumerates and destroys the wrappings the erased subject holds and
    /// leaves the row for the others; destroying the last wrapping destroys
    /// the row key with it. The wrapping also dies with the subject's data
    /// key, because that is what seals it.
    ///
    /// # Errors
    /// As [`Keystore::wrap_data_key`], plus [`KeystoreError::UnknownDataKey`]
    /// when `subject_data_key` is not wrapped here.
    pub fn wrap_row_key(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        subject_data_key: KeyId,
        key_id: KeyId,
        row_key: &[u8],
    ) -> Result<(), KeystoreError> {
        self.wrap_under(
            ring,
            namespace,
            Parent::DataKey(subject_data_key),
            key_id,
            row_key,
        )
    }

    /// Unwrap the data key `key_id` names, resolving its wrapping chain up to
    /// the space key.
    ///
    /// # Errors
    /// [`KeystoreError::KeyDestroyed`] naming the record that destroyed it;
    /// [`KeystoreError::SpaceKeyDestroyed`] when the space it belongs to was
    /// purged; [`KeystoreError::UnknownDataKey`] when no such key was ever
    /// wrapped; [`KeystoreError::StaleWrapping`] when a rotation did not
    /// reach it; [`KeystoreError::Crypto`] when the slot's ciphertext does
    /// not open under this namespace, this id and its parent's key.
    pub fn unwrap_data_key(
        &self,
        ring: &KeyRing,
        namespace: &str,
        key_id: KeyId,
    ) -> Result<Zeroizing<Vec<u8>>, KeystoreError> {
        self.persistence.require_ready()?;
        if let Some(t) = self.state.tombstones.get(&key_id) {
            return Err(KeystoreError::KeyDestroyed { key_id, seq: t.seq });
        }
        if !self.state.wrapped.contains_key(&key_id) {
            return Err(KeystoreError::UnknownDataKey { key_id });
        }
        self.wrapped_material(ring, namespace, key_id)
    }

    /// Admit one stored random payload key beneath the authenticated live root.
    pub fn admit_generation_payload(
        &mut self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<Zeroizing<Vec<u8>>, KeystoreError> {
        match self.probe_generation_root(ring, names, Some(binding))? {
            GenerationProbe::Live(_) => {}
            GenerationProbe::Absent => {
                return Err(KeystoreError::UnknownSpaceKey {
                    key_id: KeyId::space_key(names.namespace(), names.space()),
                })
            }
            GenerationProbe::Destroyed(tombstone) => {
                return Err(KeystoreError::KeyDestroyed {
                    key_id: KeyId::space_key(names.namespace(), names.space()),
                    seq: tombstone.seq,
                })
            }
        }
        match self.unwrap_generation_payload(ring, names, binding, subject) {
            Ok(material) => Ok(material),
            Err(KeystoreError::UnknownDataKey { key_id }) => {
                let material = generate_data_key()?;
                self.wrap_data_key(
                    ring,
                    names.namespace(),
                    names.space(),
                    key_id,
                    material.as_ref(),
                )?;
                self.unwrap_generation_payload(ring, names, binding, subject)
            }
            Err(error) => Err(error),
        }
    }

    /// Open a directly wrapped payload key under the admitted generation root.
    ///
    /// # Errors
    /// Returns [`KeystoreError::SpaceKeyDestroyed`] for a purged root or [`KeystoreError::UnknownSpaceKey`] for an unminted root.
    pub fn unwrap_generation_payload(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<Zeroizing<Vec<u8>>, KeystoreError> {
        let key_id = match subject {
            Some(subject) => KeyId::subject_data_key(names.namespace(), names.space(), subject),
            None => KeyId::space_payload_key(names.namespace(), names.space()),
        };
        let root = KeyId::space_key(names.namespace(), names.space());
        if let Some(t) = self.state.tombstones.get(&root) {
            return Err(KeystoreError::SpaceKeyDestroyed {
                key_id: root,
                seq: t.seq,
            });
        }
        let entry = self
            .state
            .space_keys
            .get(&root)
            .ok_or(KeystoreError::UnknownSpaceKey { key_id: root })?;
        if self.kind != CustodyKind::Generation || generation_binding(&entry.sealed)? != binding {
            return Err(KeystoreError::GenerationBindingMismatch);
        }
        if self
            .state
            .wrapped
            .get(&key_id)
            .is_some_and(|entry| entry.parent != root)
        {
            return Err(KeystoreError::GenerationBindingMismatch);
        }
        self.unwrap_data_key(ring, names.namespace(), key_id)
    }

    /// Every key wrapped directly beneath `parent`, in id order.
    ///
    /// Called with a subject's data key id, this **is** the per-subject index
    /// of that subject's row-key wrappings. Level 4 of the tree hangs each
    /// wrapping from the data key of the subject that holds it, so the parent
    /// pointer is already keyed per subject and a second index would store
    /// the same mapping under a second name — one more thing to keep
    /// consistent with the slots, and nothing a purge or a rotation does not
    /// already read.
    ///
    /// Erasure phase 1 enumerates here instead of recomputing row ids: a
    /// wrapping the caller has forgotten about is a wrapping that survives an
    /// erasure, which is the failure the enumeration exists to prevent. The
    /// caller names the subject — a scope it holds, not an id it guesses —
    /// and the keystore names the slots.
    ///
    /// Still answers the whole list once `parent` itself has been destroyed,
    /// because the pointer sits on the child: a run interrupted after the
    /// data key died resumes and finds every wrapping that was beneath it.
    #[must_use]
    pub fn wrappings_beneath(&self, parent: KeyId) -> Vec<KeyId> {
        self.state
            .wrapped
            .iter()
            .filter(|(_, entry)| entry.parent == parent)
            .map(|(id, _)| *id)
            .collect()
    }

    /// Every key whose wrapping chain roots at `(namespace, space)`'s key, in
    /// id order — every subject data key in the space and every row-key
    /// wrapping beneath those.
    ///
    /// What a purge reports as orphaned and what a collection removes.
    /// Unchanged by the space key's own destruction, which removes the space
    /// key's slot and no child's.
    #[must_use]
    pub fn keys_rooted_in_space(&self, namespace: &str, space: &str) -> Vec<KeyId> {
        let root = KeyId::space_key(namespace, space);
        self.state
            .wrapped
            .keys()
            .filter(|id| self.root_of(**id) == Some(root))
            .copied()
            .collect()
    }

    /// Whether the key `key_id` names can still be unwrapped: it is wrapped
    /// here, it has not been destroyed, and the space key its chain roots at
    /// has not been destroyed either.
    ///
    /// What a sweep that must not run before the destruction that justifies
    /// it asks. No crypto, so it is a predicate and not an attempt.
    #[must_use]
    pub fn holds_data_key(&self, key_id: KeyId) -> bool {
        if !self.persistence.ready() {
            return false;
        }
        if self.state.tombstones.contains_key(&key_id) || !self.state.wrapped.contains_key(&key_id)
        {
            return false;
        }
        self.root_of(key_id).is_some_and(|root| {
            self.state.space_keys.contains_key(&root) && !self.state.tombstones.contains_key(&root)
        })
    }

    /// Stage the next generation of `(namespace, space)`'s key: mint it, seal
    /// it under the deployment ring beside the active generation, and make it
    /// durable. Nothing else changes — the active generation still keys every
    /// tag and wraps every data key.
    ///
    /// # Errors
    /// [`KeystoreError::RotationPending`] when a staged rotation is not yet
    /// complete; [`KeystoreError::UnknownSpaceKey`],
    /// [`KeystoreError::SpaceKeyDestroyed`] and [`KeystoreError::Crypto`] as
    /// elsewhere; [`KeystoreError::State`] when the staged key cannot be made
    /// durable, which leaves nothing staged.
    pub fn stage_space_key_rotation(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
    ) -> Result<StagedRotation, KeystoreError> {
        let key_id = KeyId::space_key(namespace, space);
        let (_, from_generation) = self.open_space_key(ring, namespace, key_id)?;
        if let Some(staged) = self.state.rotations.get(&key_id) {
            return Err(KeystoreError::RotationPending {
                key_id,
                rotation: staged.rotation,
                to_generation: staged.entry.generation,
            });
        }
        let to_generation = from_generation + 1;
        let binding = if self.kind == CustodyKind::Generation {
            Some(generation_binding(
                &self
                    .state
                    .space_keys
                    .get(&key_id)
                    .ok_or(KeystoreError::UnknownSpaceKey { key_id })?
                    .sealed,
            )?)
        } else {
            None
        };
        let new = SpaceKey::generate()?;
        let sealed = with_binding_prefix(
            new.seal_under(
                ring,
                root_binding(
                    namespace,
                    &root_slot(key_id, to_generation, binding),
                    binding,
                ),
            )?,
            binding,
        );
        let mut id = [0u8; 16];
        fill(&mut id).map_err(|_| CryptoError::SealFailed)?;
        let rotation = RotationId(id);
        self.state.rotations.insert(
            key_id,
            StagedRoot {
                rotation,
                entry: SpaceKeyEntry {
                    generation: to_generation,
                    sealed,
                },
            },
        );
        if let Err(error) = save_owned(&mut self.persistence, &self.state, self.kind) {
            self.state.rotations.remove(&key_id);
            return Err(error);
        }
        self.retired.remove(&key_id);
        Ok(StagedRotation {
            space_key: key_id,
            rotation,
            from_generation,
            to_generation,
        })
    }

    /// Whether any space key in this keystore has a rotation staged. Reads
    /// the keystore's state only: no key is unwrapped and no space named.
    #[must_use]
    pub fn holds_staged_rotation(&self) -> bool {
        self.persistence.ready() && !self.state.rotations.is_empty()
    }

    /// The rotation staged for `(namespace, space)` and not yet complete.
    #[must_use]
    pub fn staged_space_key_rotation(
        &self,
        namespace: &str,
        space: &str,
    ) -> Option<StagedRotation> {
        if !self.persistence.ready() {
            return None;
        }
        let key_id = KeyId::space_key(namespace, space);
        let staged = self.state.rotations.get(&key_id)?;
        let active = self.state.space_keys.get(&key_id)?;
        Some(StagedRotation {
            space_key: key_id,
            rotation: staged.rotation,
            from_generation: active.generation,
            to_generation: staged.entry.generation,
        })
    }

    /// The active and the staged name-tag MAC keys of the rotation `rotation`
    /// to `to_generation`.
    ///
    /// # Errors
    /// [`KeystoreError::RotationNotStaged`] unless exactly that rotation is
    /// staged on top of the generation before it; otherwise as
    /// [`Keystore::name_tag_mac_key`].
    pub fn rotation_tag_keys(
        &self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, KeystoreError> {
        let key_id = KeyId::space_key(namespace, space);
        let (old, active) = self.open_space_key(ring, namespace, key_id)?;
        let staged = self.staged_root(key_id, active, rotation, to_generation)?;
        let new = self.open_root_entry(ring, namespace, key_id, &staged.entry)?;
        Ok(RotationTagKeys {
            old: old.name_tag_mac_key(),
            new: new.name_tag_mac_key(),
        })
    }

    /// Make the staged rotation `rotation` to `to_generation` active: rewrap
    /// every subject data key beneath the space key under the staged
    /// generation and replace the active generation with it, in one durable
    /// write. Idempotent: a space already on `to_generation` or later answers
    /// [`RotationCompletion::AlreadyActive`] and changes nothing.
    ///
    /// The subject data keys' material does not change, so every payload
    /// under them opens exactly as before, and so do the row-key wrappings
    /// sealed beneath them.
    ///
    /// # Errors
    /// [`KeystoreError::RotationNotStaged`] when that rotation is not staged;
    /// [`KeystoreError::State`] when the new generation cannot be made
    /// durable, which leaves the old one active and the rotation staged;
    /// otherwise as [`Keystore::unwrap_data_key`].
    pub fn complete_space_key_rotation(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        space: &str,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationCompletion, KeystoreError> {
        let key_id = KeyId::space_key(namespace, space);
        let (_, from_generation) = self.open_space_key(ring, namespace, key_id)?;
        if from_generation >= to_generation {
            return Ok(RotationCompletion::AlreadyActive {
                generation: from_generation,
            });
        }
        let staged = self
            .staged_root(key_id, from_generation, rotation, to_generation)?
            .clone();
        let new = self.open_root_entry(ring, namespace, key_id, &staged.entry)?;
        let new_ring = new.wrapping_ring(to_generation)?;
        let children = self.wrappings_beneath(key_id);
        let mut next = self.state.clone();
        for child in &children {
            let material = self.unwrap_data_key(ring, namespace, *child)?;
            next.wrapped.insert(
                *child,
                WrappedKey {
                    parent: key_id,
                    sealed: new_ring.seal(
                        &material,
                        wrapped_key_binding(
                            namespace,
                            &wrapped_slot(*child, key_id, to_generation),
                        ),
                    )?,
                },
            );
        }
        let retired = next.space_keys.insert(key_id, staged.entry);
        next.rotations.remove(&key_id);
        save_owned(&mut self.persistence, &next, self.kind)?;
        self.state = next;
        match retired {
            Some(retired) => self.retired.insert(key_id, retired),
            None => self.retired.remove(&key_id),
        };
        Ok(RotationCompletion::Activated(Rotated {
            space_key: key_id,
            from_generation,
            to_generation,
            data_keys_rewrapped: children.len(),
        }))
    }

    /// Stop serving the generation `(namespace, space)`'s last activation
    /// retired. A tag asked for under it is refused with
    /// [`KeystoreError::TagGenerationUnavailable`] from then on. Nothing on
    /// disk changes: the retired generation is held in memory only.
    pub fn drop_retired_space_key(&mut self, namespace: &str, space: &str) {
        self.retired.remove(&KeyId::space_key(namespace, space));
    }

    /// Drop the staged rotation `rotation`, leaving the active generation as
    /// it is. Returns whether that rotation was staged; any other staged
    /// rotation is left alone.
    ///
    /// # Errors
    /// [`KeystoreError::State`] when the drop cannot be made durable, which
    /// leaves the rotation staged.
    pub fn abandon_space_key_rotation(
        &mut self,
        namespace: &str,
        space: &str,
        rotation: RotationId,
    ) -> Result<bool, KeystoreError> {
        self.persistence.require_ready()?;
        let key_id = KeyId::space_key(namespace, space);
        if self
            .state
            .rotations
            .get(&key_id)
            .is_none_or(|staged| staged.rotation != rotation)
        {
            return Ok(false);
        }
        let mut next = self.state.clone();
        next.rotations.remove(&key_id);
        save_owned(&mut self.persistence, &next, self.kind)?;
        self.state = next;
        Ok(true)
    }

    /// The staged root of `rotation`, when it follows `active` and targets
    /// `to_generation`.
    fn staged_root(
        &self,
        key_id: KeyId,
        active: u32,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<&StagedRoot, KeystoreError> {
        self.state
            .rotations
            .get(&key_id)
            .filter(|staged| {
                staged.rotation == rotation
                    && staged.entry.generation == to_generation
                    && active.checked_add(1) == Some(to_generation)
            })
            .ok_or(KeystoreError::RotationNotStaged {
                key_id,
                rotation,
                to_generation,
            })
    }

    /// Destroy `(namespace, space)`'s key — the first step of a space or
    /// namespace purge.
    ///
    /// Recorded and replicated before the key dies, exactly as a subject
    /// erasure is. Afterwards no name tag in the space is computable and no
    /// key beneath it unwraps, which is why this precedes releasing the
    /// space's directories: a purge that only unlinked would leave every
    /// backup of that directory decryptable.
    ///
    /// # Errors
    /// As [`Keystore::destroy_data_key`].
    pub fn destroy_space_key(
        &mut self,
        signer: &LogSigner,
        namespace: &str,
        space: &str,
        now_unix_ms: u64,
    ) -> Result<Purged, KeystoreError> {
        let key_id = KeyId::space_key(namespace, space);
        let keys_orphaned = self.keys_rooted_in_space(namespace, space).len();
        let space_key = self.destroy_data_key(signer, key_id, now_unix_ms)?;
        Ok(Purged {
            space_key,
            keys_orphaned,
        })
    }

    /// Collect the dead slots a purge of `(namespace, space)` left behind.
    ///
    /// A purge destroys one key and appends one record, so every key beneath
    /// that space key — every subject data key in it, every row-key wrapping
    /// beneath those — stays in the state file as ciphertext with no record
    /// of its own. That is deliberate while anything can still name one: an
    /// unwrap of a dead slot answers with the record that destroyed the
    /// space, which is the distinction a receipt rests on, and a slot dropped
    /// too early turns that answer into
    /// [`KeystoreError::UnknownDataKey`]. Nothing collected them, so the file
    /// grew by one slot per purged subject and never shrank.
    ///
    /// **The condition is that the purge is complete.** A slot goes once the
    /// space's storage is released and no row or index entry anywhere still
    /// holds an id rooted at that space key — at which point there is no
    /// caller left to ask about it, and `UnknownDataKey` is the true answer
    /// rather than a lost citation. The keystore cannot see a space
    /// directory, so `released` is the caller's statement of that, refusable
    /// exactly as a tag reindex is.
    ///
    /// A purge is the only thing that orphans a slot. A subject erasure
    /// records every key it destroys — the data key and, through
    /// [`Keystore::wrappings_beneath`], every row-key wrapping the subject
    /// holds — so each slot it touches leaves a tombstone of its own and no
    /// residue. A slot orphaned any other way is one an erasure failed to
    /// reach, and the repair for that is to destroy it with a record, not to
    /// collect it; so this door takes a purged space and nothing else.
    ///
    /// What is dropped is only the unopenable ciphertext. The space key's
    /// tombstone is not collected, the signed record stays in the replica,
    /// and the space key's id is still refused by
    /// [`Keystore::mint_space_key`] — so the purge remains provable with no
    /// slot beneath it.
    ///
    /// # Errors
    /// [`KeystoreError::SpaceKeyLive`] when the space has not been purged;
    /// [`KeystoreError::UnknownSpaceKey`] when it never had a key;
    /// [`KeystoreError::CollectionRefused`] when the caller cannot certify
    /// the purge is complete; [`KeystoreError::State`] when the shrunk state
    /// cannot be made durable.
    pub fn collect_purged_space(
        &mut self,
        namespace: &str,
        space: &str,
        released: &impl PurgeReleased,
    ) -> Result<Collected, KeystoreError> {
        self.persistence.require_ready()?;
        let key_id = KeyId::space_key(namespace, space);
        if self.state.space_keys.contains_key(&key_id) {
            return Err(KeystoreError::SpaceKeyLive { key_id });
        }
        let tombstone = *self
            .state
            .tombstones
            .get(&key_id)
            .ok_or(KeystoreError::UnknownSpaceKey { key_id })?;

        released
            .released(namespace, space)
            .map_err(|source| KeystoreError::CollectionRefused { key_id, source })?;

        let dead = self.keys_rooted_in_space(namespace, space);
        for slot in &dead {
            self.state.wrapped.remove(slot);
        }
        save_owned(&mut self.persistence, &self.state, self.kind)?;

        Ok(Collected {
            space_key: key_id,
            destroyed_by_seq: tombstone.seq,
            slots_collected: dead.len(),
        })
    }

    /// Wrap `key` beneath `parent`, which is either a space key or a subject
    /// data key.
    fn wrap_under(
        &mut self,
        ring: &KeyRing,
        namespace: &str,
        parent: Parent,
        key_id: KeyId,
        key: &[u8],
    ) -> Result<(), KeystoreError> {
        self.persistence.require_ready()?;
        if key.len() != DATA_KEY_LEN {
            return Err(KeystoreError::InvalidDataKey);
        }
        if let Some(t) = self.state.tombstones.get(&key_id) {
            return Err(KeystoreError::KeyDestroyed { key_id, seq: t.seq });
        }
        if self.state.wrapped.contains_key(&key_id) {
            return Err(KeystoreError::AlreadyWrapped { key_id });
        }

        let (parent_id, generation, wrapping) = match parent {
            Parent::Space(id) => {
                let (space_key, generation) = self.open_space_key(ring, namespace, id)?;
                let wrapping = space_key.wrapping_ring(generation)?;
                (id, generation, wrapping)
            }
            Parent::DataKey(id) => {
                let material = self.unwrap_data_key(ring, namespace, id)?;
                (id, UNROTATED, wrapping_ring(&material, UNROTATED)?)
            }
        };

        let sealed = wrapping.seal(
            key,
            wrapped_key_binding(namespace, &wrapped_slot(key_id, parent_id, generation)),
        )?;
        self.state.wrapped.insert(
            key_id,
            WrappedKey {
                parent: parent_id,
                sealed,
            },
        );
        if let Err(error) = save_owned(&mut self.persistence, &self.state, self.kind) {
            self.state.wrapped.remove(&key_id);
            return Err(error);
        }
        Ok(())
    }

    /// The key material in a wrapped slot, resolved up its chain to the space
    /// key that roots it.
    fn wrapped_material(
        &self,
        ring: &KeyRing,
        namespace: &str,
        key_id: KeyId,
    ) -> Result<Zeroizing<Vec<u8>>, KeystoreError> {
        let mut chain: Vec<(KeyId, &WrappedKey)> = Vec::new();
        let mut cursor = key_id;
        let root = loop {
            if chain.len() > MAX_WRAP_DEPTH {
                return Err(KeystoreError::WrapChainUnrooted { key_id });
            }
            match self.state.wrapped.get(&cursor) {
                Some(entry) => {
                    chain.push((cursor, entry));
                    cursor = entry.parent;
                }
                // The chain left the wrapped keys: the parent is a space key,
                // or it is a key that has been destroyed — an erased
                // subject's data key under which a row-key wrapping of theirs
                // still sits, or a purged space key.
                None => {
                    if !self.state.space_keys.contains_key(&cursor) {
                        if let Some(t) = self.state.tombstones.get(&cursor) {
                            return Err(KeystoreError::KeyDestroyed {
                                key_id: cursor,
                                seq: t.seq,
                            });
                        }
                    }
                    break cursor;
                }
            }
        };

        let space_key = self.space_key(ring, namespace, root)?;
        let mut material: Option<Zeroizing<Vec<u8>>> = None;
        for (slot, entry) in chain.iter().rev() {
            let generation = entry.generation();
            if let Some(parent) = self.state.space_keys.get(&entry.parent) {
                if parent.generation != generation {
                    return Err(KeystoreError::StaleWrapping {
                        key_id: *slot,
                        wrapped_at: generation,
                        current: parent.generation,
                    });
                }
            }
            let wrapping = match &material {
                None => space_key.wrapping_ring(generation)?,
                Some(parent) => wrapping_ring(parent, generation)?,
            };
            material = Some(wrapping.open(
                &entry.sealed,
                wrapped_key_binding(namespace, &wrapped_slot(*slot, entry.parent, generation)),
            )?);
        }
        material.ok_or(KeystoreError::UnknownDataKey { key_id })
    }

    /// One space key, unwrapped from the deployment key ring.
    fn space_key(
        &self,
        ring: &KeyRing,
        namespace: &str,
        key_id: KeyId,
    ) -> Result<SpaceKey, KeystoreError> {
        self.open_space_key(ring, namespace, key_id)
            .map(|(key, _)| key)
    }

    fn open_space_key(
        &self,
        ring: &KeyRing,
        namespace: &str,
        key_id: KeyId,
    ) -> Result<(SpaceKey, u32), KeystoreError> {
        self.persistence.require_ready()?;
        if let Some(t) = self.state.tombstones.get(&key_id) {
            return Err(KeystoreError::SpaceKeyDestroyed { key_id, seq: t.seq });
        }
        let entry = self
            .state
            .space_keys
            .get(&key_id)
            .ok_or(KeystoreError::UnknownSpaceKey { key_id })?;
        Ok((
            self.open_root_entry(ring, namespace, key_id, entry)?,
            entry.generation,
        ))
    }

    /// A space key generation's material, from its sealed slot.
    fn open_root_entry(
        &self,
        ring: &KeyRing,
        namespace: &str,
        key_id: KeyId,
        entry: &SpaceKeyEntry,
    ) -> Result<SpaceKey, KeystoreError> {
        let material = if self.kind == CustodyKind::Generation {
            let (binding, sealed) = generation_envelope(&entry.sealed)?;
            let slot = root_slot(key_id, entry.generation, Some(binding));
            ring.open(&sealed, root_binding(namespace, &slot, Some(binding)))?
        } else {
            ring.open(
                &entry.sealed,
                space_key_binding(namespace, &space_slot(key_id, entry.generation)),
            )?
        };
        Ok(SpaceKey::from_unwrapped(material)?)
    }

    /// The space key a wrapped slot's chain roots at, for the enumerations a
    /// purge and a rotation need.
    fn root_of(&self, key_id: KeyId) -> Option<KeyId> {
        let mut cursor = key_id;
        for _ in 0..=MAX_WRAP_DEPTH {
            match self.state.wrapped.get(&cursor) {
                Some(entry) => cursor = entry.parent,
                None => return Some(cursor),
            }
        }
        None
    }

    /// Destroy the wrapped key `key_id` names, recording it first.
    ///
    /// The record is signed, made durable here, and replicated to write-once
    /// storage before the key is destroyed. An append that cannot be confirmed
    /// refuses the erasure and leaves the key intact.
    ///
    /// Already destroyed is success: the existing record and tombstone come
    /// back and no second record is appended.
    /// Already destroyed before a re-anchor's loss boundary is success too:
    /// the evidence is `BeforeReanchor`, and nothing is read from or written
    /// to positions the log no longer holds.
    ///
    /// The unit is one key at any level of the tree. A space key's
    /// destruction is a purge and has its own door,
    /// [`Keystore::destroy_space_key`], which reports what the purge
    /// orphaned.
    ///
    /// # Errors
    /// [`KeystoreError::ErasureUnconfirmed`] when the replica will not confirm
    /// the record; [`KeystoreError::BehindDestructionLog`] when the log has
    /// moved ahead of this keystore since it opened;
    /// [`KeystoreError::State`] when the record cannot be made durable.
    pub fn destroy_data_key(
        &mut self,
        signer: &LogSigner,
        key_id: KeyId,
        now_unix_ms: u64,
    ) -> Result<Destroyed, KeystoreError> {
        self.persistence.require_ready()?;
        reconcile(
            self.persistence.path(),
            &mut self.state,
            &self.replica,
            &self.verifier,
            Behind::Refuse,
            self.kind,
        )?;

        if let Some(tombstone) = self.state.tombstones.get(&key_id).copied() {
            return Ok(Destroyed {
                key_id,
                evidence: self.evidence_at(tombstone.seq)?,
                tombstone,
                key_was_live: false,
            });
        }

        let record = DestructionRecord {
            seq: self.state.applied_through + 1,
            prev: self.state.applied_head,
            key_id,
            recorded_at_unix_ms: now_unix_ms,
        };
        let signed = signer.sign(&record);

        // The record exists before the absence, and durably: a crash from here
        // on leaves a pending destruction, never a tombstone for a key that
        // still exists.
        self.state.pending.insert(record.seq, signed);
        save_owned(&mut self.persistence, &self.state, self.kind)?;

        self.replica
            .append(&signed)
            .map_err(|source| KeystoreError::ErasureUnconfirmed {
                seq: record.seq,
                source,
            })?;

        let key_was_live = apply(&mut self.state, &signed);
        let tombstones = &self.state.tombstones;
        self.retired.retain(|id, _| !tombstones.contains_key(id));
        save_owned(&mut self.persistence, &self.state, self.kind)?;

        Ok(Destroyed {
            key_id,
            evidence: DestructionEvidence::Logged(signed),
            tombstone: self.state.tombstones[&key_id],
            key_was_live,
        })
    }

    /// The destruction record that destroyed `key_id`, if it was destroyed.
    #[must_use]
    pub fn tombstone(&self, key_id: KeyId) -> Option<&Tombstone> {
        self.state.tombstones.get(&key_id)
    }

    /// How many wrapped keys this keystore holds.
    #[must_use]
    pub fn wrapped_count(&self) -> usize {
        self.state.wrapped.len()
    }

    /// How many destructions this keystore has applied.
    #[must_use]
    pub fn destroyed_count(&self) -> usize {
        self.state.tombstones.len()
    }

    /// The destruction-log position this keystore has applied through. Equal
    /// to or ahead of the anchored head, by the open rule.
    #[must_use]
    pub const fn applied_through(&self) -> u64 {
        self.state.applied_through
    }

    /// The replica this keystore is opened against.
    pub const fn replica(&self) -> &R {
        &self.replica
    }

    fn evidence_at(&self, seq: u64) -> Result<DestructionEvidence, KeystoreError> {
        let records = self.replica.read_from(seq)?;
        if let Some(record) = records.iter().find(|r| r.record.seq == seq) {
            return Ok(DestructionEvidence::Logged(*record));
        }
        if let Some(anchor) = log_anchor(&records).filter(|anchor| anchor.record.seq > seq) {
            return Ok(DestructionEvidence::BeforeReanchor {
                anchor_seq: anchor.record.seq,
            });
        }
        Err(KeystoreError::Diverged {
            seq,
            detail: "the anchored log no longer carries a destruction this keystore applied",
        })
    }
}

/// Replay the destruction records a keystore is missing, destroying the
/// wrapped keys its backup carried.
///
/// The operator's half of the open rule, and the reason the log replicates
/// records rather than a head: a head proves the chain was not rewritten,
/// while the records let a keystore that is behind be reconciled forward. It
/// needs no signing key — only the verifier — so replaying is not a power to
/// extend the log.
///
/// Applying a record twice is indistinguishable from applying it once, so a
/// replay interrupted part-way is resumed by running it again.
///
/// # Errors
/// [`KeystoreError::Chain`] when the log does not verify,
/// [`KeystoreError::Diverged`] when the keystore applied a destruction the log
/// does not carry, [`KeystoreError::ReplicaUnavailable`] when the replica
/// cannot be read, [`KeystoreError::State`] on a state file that cannot be
/// read or written.
pub fn replay_destructions(
    path: &Path,
    replica: &impl WriteOnceReplica,
    verifier: &LogVerifier,
) -> Result<Replayed, KeystoreError> {
    let mut state = load(path, CustodyKind::Namespace)?;
    let from_seq = state.applied_through;
    let destroyed = reconcile(
        path,
        &mut state,
        replica,
        verifier,
        Behind::Replay,
        CustodyKind::Namespace,
    )?;
    Ok(Replayed {
        from_seq,
        through_seq: state.applied_through,
        keys_destroyed: destroyed,
    })
}

/// Publish a new log at an operator-attested keystore head, carrying any
/// pending destructions. The next open applies the published records.
/// The operation reads the keystore file once and never writes it.
/// The signature records the operator's attestation without proving the head
/// was the latest position in the lost log.
///
/// # Errors
/// [`KeystoreError::ReplicaPresent`] when the replica path already exists at
/// the initial check. [`KeystoreError::ReplicaUnavailable`] when the path
/// cannot be inspected or the log cannot be published, including
/// [`ReplicaError::WouldOverwrite`] if the path appears before publication.
/// [`KeystoreError::State`] or [`KeystoreError::StateMalformed`] when the
/// keystore cannot be read or decoded. [`KeystoreError::StateMalformed`]
/// when the file is not of `kind`. [`KeystoreError::AttestationMismatch`]
/// when `attest_head` differs from the keystore's applied position.
/// [`KeystoreError::Chain`] when a pending destruction or the signed
/// attestation fails verification.
pub fn reanchor_destruction_log(
    keystore: &Path,
    kind: CustodyKind,
    replica_dir: &Path,
    signer: &LogSigner,
    verifier: &LogVerifier,
    attest_head: u64,
    now_unix_ms: u64,
) -> Result<Reanchored, KeystoreError> {
    match fs::symlink_metadata(replica_dir) {
        Ok(_) => {
            return Err(KeystoreError::ReplicaPresent {
                path: replica_dir.to_path_buf(),
            })
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(ReplicaError::Unavailable {
                detail: format!("{}: {error}", replica_dir.display()),
            }
            .into());
        }
    }
    let state = load_existing(keystore, kind)?;
    if attest_head != state.applied_through {
        return Err(KeystoreError::AttestationMismatch {
            attested: attest_head,
            applied_through: state.applied_through,
        });
    }

    let pending: Vec<_> = state.pending.values().copied().collect();
    let first_seq = state.applied_through + 1;
    let attested_hash = state.applied_head;
    if !pending.is_empty() {
        verify_chain(&pending, first_seq, attested_hash, verifier)?;
    }

    let record = signer.sign(&DestructionRecord {
        seq: first_seq,
        prev: attested_hash,
        key_id: KeyId::reanchor_attestation(attest_head, &attested_hash),
        recorded_at_unix_ms: now_unix_ms,
    });
    verifier.verify(&record)?;

    let mut records = Vec::with_capacity(1 + pending.len());
    records.push(record);
    let mut prev = record.hash();
    for original in &pending {
        let carried = signer.sign(&DestructionRecord {
            seq: original.record.seq + 1,
            prev,
            key_id: original.record.key_id,
            recorded_at_unix_ms: original.record.recorded_at_unix_ms,
        });
        prev = carried.hash();
        records.push(carried);
    }
    FileReplica::publish_log(replica_dir, &records)?;
    Ok(Reanchored {
        attested_head: attest_head,
        attested_hash,
        pending_carried: pending.len(),
        record,
    })
}

fn log_anchor(records: &[SignedRecord]) -> Option<SignedRecord> {
    let first = *records.first()?;
    let head_seq = first.record.seq.checked_sub(1)?;
    (first.record.key_id == KeyId::reanchor_attestation(head_seq, &first.record.prev))
        .then_some(first)
}

fn apply_attestation(state: &mut State, signed: &SignedRecord) {
    state.applied_through = signed.record.seq;
    state.applied_head = signed.hash();
}

fn apply_anchor(
    path: &Path,
    state: &mut State,
    records: &[SignedRecord],
    verifier: &LogVerifier,
    kind: CustodyKind,
) -> Result<usize, KeystoreError> {
    let anchor = &records[0];
    let first_seq = anchor.record.seq;
    if state.applied_head != anchor.record.prev {
        return Err(KeystoreError::Diverged {
            seq: first_seq,
            detail: "the re-anchor attestation names a head this keystore is not at",
        });
    }

    let pending: Vec<_> = state.pending.values().copied().collect();
    if let Some(first) = pending.first() {
        if first.record.seq != first_seq {
            return Err(KeystoreError::Diverged {
                seq: first.record.seq,
                detail: "a pending destruction does not continue this keystore's chain",
            });
        }
        verify_chain(&pending, first_seq, state.applied_head, verifier)?;
        for (index, original) in pending.iter().enumerate() {
            let carried = records.get(1 + index).is_some_and(|record| {
                record.record.seq == original.record.seq + 1
                    && record.record.key_id == original.record.key_id
            });
            if !carried {
                return Err(KeystoreError::Diverged {
                    seq: original.record.seq,
                    detail: "a pending destruction is not carried after the re-anchor attestation",
                });
            }
        }
    }

    apply_attestation(state, anchor);
    let mut destroyed = 0;
    for record in &records[1..1 + pending.len()] {
        if apply(state, record) {
            destroyed += 1;
        }
    }
    state.pending.clear();
    save_kind(path, state, kind)?;
    Ok(destroyed)
}

/// Bring `state` and the anchored log into agreement, returning how many live
/// wrapped keys were destroyed in doing so.
fn reconcile(
    path: &Path,
    state: &mut State,
    replica: &impl WriteOnceReplica,
    verifier: &LogVerifier,
    behind: Behind,
    kind: CustodyKind,
) -> Result<usize, KeystoreError> {
    let mut records = replica.read_from(1)?;
    let anchor = log_anchor(&records);
    let (first_seq, prev) = anchor.map_or((1, GENESIS), |a| (a.record.seq, a.record.prev));
    // Verify from genesis or from a re-anchor attestation. Only the first
    // record can re-base the chain, and its engine signature must verify.
    verify_chain(&records, first_seq, prev, verifier)?;

    let mut destroyed = 0;
    if anchor.is_some() {
        if state.applied_through < first_seq - 1 {
            return Err(KeystoreError::Diverged {
                seq: first_seq,
                detail: "this keystore is older than the re-anchor attestation; a restored keystore is refused",
            });
        }
        if state.applied_through == first_seq - 1 {
            destroyed = apply_anchor(path, state, &records, verifier, kind)?;
        }
    }

    if state.applied_through > 0 {
        let applied = records
            .iter()
            .find(|r| r.record.seq == state.applied_through)
            .ok_or(KeystoreError::Diverged {
                seq: state.applied_through,
                detail: "the anchored log does not carry a destruction this keystore applied",
            })?;
        if applied.hash() != state.applied_head {
            return Err(KeystoreError::Diverged {
                seq: state.applied_through,
                detail: "the anchored log carries a different record at this keystore's position",
            });
        }
    }

    if !state.pending.is_empty() {
        let pend: Vec<SignedRecord> = state.pending.values().copied().collect();
        let first = pend[0].record.seq;
        if first != state.applied_through + 1 {
            return Err(KeystoreError::Diverged {
                seq: first,
                detail: "a pending destruction does not continue this keystore's chain",
            });
        }
        // A pending record read back from the state file is verified before it
        // is replicated or applied, exactly as a replicated one is.
        verify_chain(&pend, first, state.applied_head, verifier)?;

        for signed in &pend {
            match replica.append(signed) {
                Ok(_) => {}
                Err(ReplicaError::WouldOverwrite { seq }) => {
                    return Err(KeystoreError::Diverged {
                        seq,
                        detail: "a pending destruction conflicts with the anchored log",
                    })
                }
                Err(source) => return Err(KeystoreError::ReplicaUnavailable(source)),
            }
            if apply(state, signed) {
                destroyed += 1;
            }
        }
        save_kind(path, state, kind)?;
        records = replica.read_from(1)?;
    }

    let head = records.last().map_or(0, |r| r.record.seq);
    if state.applied_through < head {
        match behind {
            Behind::Refuse => {
                return Err(KeystoreError::BehindDestructionLog {
                    applied_through: state.applied_through,
                    anchored_head: head,
                    missing: head - state.applied_through,
                })
            }
            Behind::Replay => {
                let missing: Vec<SignedRecord> = records
                    .iter()
                    .filter(|r| r.record.seq > state.applied_through)
                    .copied()
                    .collect();
                for signed in &missing {
                    if apply(state, signed) {
                        destroyed += 1;
                    }
                }
                save_kind(path, state, kind)?;
            }
        }
    }

    Ok(destroyed)
}

/// Apply one destruction record: the wrapped key goes, the tombstone stays.
///
/// Idempotent by construction — the tombstone is a function of the record and
/// the position never moves backwards — so a record applied twice leaves the
/// same state as a record applied once. Returns whether a live wrapped key was
/// destroyed, which is what a replay counts as keys the backup resurrected.
fn apply(state: &mut State, signed: &SignedRecord) -> bool {
    let key_id = signed.record.key_id;
    // One record destroys one key, whichever level it sits at: a wrapped key,
    // or a space key and with it every tag and every key beneath it.
    let wrapped_was_live = state.wrapped.remove(&key_id).is_some();
    let space_was_live = state.space_keys.remove(&key_id).is_some();
    state.rotations.remove(&key_id);
    let was_live = wrapped_was_live || space_was_live;
    state.tombstones.insert(
        key_id,
        Tombstone {
            seq: signed.record.seq,
            record_hash: signed.hash(),
            recorded_at_unix_ms: signed.record.recorded_at_unix_ms,
        },
    );
    if signed.record.seq > state.applied_through {
        state.applied_through = signed.record.seq;
        state.applied_head = signed.hash();
    }
    state.pending.remove(&signed.record.seq);
    was_live
}

/// A space key's slot id: the key id and the generation the slot holds.
/// Authenticating the generation stops an operator making a retired
/// generation current by editing the number beside the ciphertext.
fn space_slot(key_id: KeyId, generation: u32) -> String {
    format!("{key_id}#{generation}")
}

/// A wrapped key's slot id: the key id, the parent it hangs from and that
/// parent's generation. Taken from the slot the key sits in, never from the
/// ciphertext, so a wrapped key moved to another subject's slot, re-parented
/// to another space, or back-dated to an earlier generation fails to unwrap
/// rather than yielding a key.
fn wrapped_slot(key_id: KeyId, parent: KeyId, generation: u32) -> String {
    format!("{key_id}@{parent}#{generation}")
}

fn space_key_binding<'a>(namespace: &'a str, slot: &'a str) -> Binding<'a> {
    Binding::row(namespace, slot, SPACE_KEY_PURPOSE)
}

fn root_slot(key_id: KeyId, rotation: u32, binding: Option<GenerationBindingId>) -> String {
    match binding {
        Some(binding) => format!("{key_id}#{rotation}@{}", hex(binding.as_bytes())),
        None => space_slot(key_id, rotation),
    }
}

fn root_binding<'a>(
    namespace: &'a str,
    slot: &'a str,
    binding: Option<GenerationBindingId>,
) -> Binding<'a> {
    if binding.is_some() {
        Binding::row(namespace, slot, GENERATION_ROOT_PURPOSE)
    } else {
        space_key_binding(namespace, slot)
    }
}

fn with_binding_prefix(
    mut sealed: SealedSecret,
    binding: Option<GenerationBindingId>,
) -> SealedSecret {
    if let Some(binding) = binding {
        let mut envelope = Vec::with_capacity(16 + sealed.ciphertext.len());
        envelope.extend_from_slice(binding.as_bytes());
        envelope.extend_from_slice(&sealed.ciphertext);
        sealed.ciphertext = envelope;
    }
    sealed
}

fn generation_envelope(
    sealed: &SealedSecret,
) -> Result<(GenerationBindingId, SealedSecret), KeystoreError> {
    let binding = generation_binding(sealed)?;
    Ok((
        binding,
        SealedSecret {
            kek_id: sealed.kek_id,
            nonce: sealed.nonce,
            ciphertext: sealed.ciphertext[16..].to_vec(),
        },
    ))
}

fn generation_binding(sealed: &SealedSecret) -> Result<GenerationBindingId, KeystoreError> {
    let (id, ciphertext) = sealed
        .ciphertext
        .split_at_checked(16)
        .ok_or(KeystoreError::InvalidGenerationEnvelope)?;
    let binding = GenerationBindingId::from_bytes(
        id.try_into()
            .map_err(|_| KeystoreError::InvalidGenerationEnvelope)?,
    )
    .map_err(|_| KeystoreError::InvalidGenerationEnvelope)?;
    if ciphertext.is_empty() {
        return Err(KeystoreError::InvalidGenerationEnvelope);
    }
    Ok(binding)
}

fn same_root(first: Option<&SpaceKeyEntry>, second: Option<&SpaceKeyEntry>) -> bool {
    match (first, second) {
        (None, None) => true,
        (Some(first), Some(second)) => {
            first.generation == second.generation
                && first.sealed.kek_id == second.sealed.kek_id
                && first.sealed.nonce == second.sealed.nonce
                && first.sealed.ciphertext == second.sealed.ciphertext
        }
        _ => false,
    }
}

fn wrapped_key_binding<'a>(namespace: &'a str, slot: &'a str) -> Binding<'a> {
    Binding::row(namespace, slot, DATA_KEY_PURPOSE)
}

fn load(path: &Path, kind: CustodyKind) -> Result<State, KeystoreError> {
    if !path.exists() {
        return Ok(State::default());
    }
    load_existing(path, kind)
}

fn load_existing(path: &Path, kind: CustodyKind) -> Result<State, KeystoreError> {
    let bytes = fs::read(path).map_err(|source| KeystoreError::State {
        path: path.to_path_buf(),
        source,
    })?;
    decode_state(path, &bytes, kind)
}

fn decode_state(path: &Path, bytes: &[u8], expected: CustodyKind) -> Result<State, KeystoreError> {
    let persisted = rkyv::from_bytes::<Persisted, rkyv::rancor::Error>(bytes).map_err(|e| {
        KeystoreError::StateMalformed {
            path: path.to_path_buf(),
            reason: e.to_string(),
        }
    })?;
    let found = CustodyKind::from(persisted.kind);
    if found != expected {
        return Err(KeystoreError::StateMalformed {
            path: path.to_path_buf(),
            reason: format!("state file holds a {found:?} key tree, opened as {expected:?}"),
        });
    }

    let mut state = State {
        applied_through: persisted.applied_through,
        applied_head: persisted.applied_head,
        ..State::default()
    };
    for entry in persisted.space_keys {
        if expected == CustodyKind::Generation {
            generation_binding(&entry.sealed)?;
        }
        state.space_keys.insert(
            KeyId::from_bytes(entry.key_id),
            SpaceKeyEntry {
                generation: entry.generation,
                sealed: entry.sealed,
            },
        );
    }
    for staged in persisted.rotations {
        if expected == CustodyKind::Generation {
            generation_binding(&staged.sealed)?;
        }
        state.rotations.insert(
            KeyId::from_bytes(staged.key_id),
            StagedRoot {
                rotation: RotationId(staged.rotation),
                entry: SpaceKeyEntry {
                    generation: staged.generation,
                    sealed: staged.sealed,
                },
            },
        );
    }
    for entry in persisted.wrapped {
        state.wrapped.insert(
            KeyId::from_bytes(entry.key_id),
            WrappedKey {
                parent: KeyId::from_bytes(entry.parent),
                sealed: entry.wrapped,
            },
        );
    }
    for t in persisted.tombstones {
        state.tombstones.insert(
            KeyId::from_bytes(t.key_id),
            Tombstone {
                seq: t.seq,
                record_hash: t.record_hash,
                recorded_at_unix_ms: t.recorded_at_unix_ms,
            },
        );
    }
    for frame in persisted.pending {
        let signed =
            SignedRecord::from_bytes(&frame, 0).map_err(|e| KeystoreError::StateMalformed {
                path: path.to_path_buf(),
                reason: e.to_string(),
            })?;
        state.pending.insert(signed.record.seq, signed);
    }
    Ok(state)
}

#[cfg(test)]
fn save(path: &Path, state: &State) -> Result<(), KeystoreError> {
    save_kind(path, state, CustodyKind::Namespace)
}

fn save_kind(path: &Path, state: &State, kind: CustodyKind) -> Result<(), KeystoreError> {
    let mut persistence = Persistence::open(path)?;
    save_owned(&mut persistence, state, kind)
}

fn save_owned(
    persistence: &mut Persistence,
    state: &State,
    kind: CustodyKind,
) -> Result<(), KeystoreError> {
    let path = persistence.path();
    let persisted = Persisted {
        kind: kind.into(),
        applied_through: state.applied_through,
        applied_head: state.applied_head,
        space_keys: state
            .space_keys
            .iter()
            .map(|(id, entry)| PersistedSpaceKey {
                key_id: *id.as_bytes(),
                generation: entry.generation,
                sealed: entry.sealed.clone(),
            })
            .collect(),
        rotations: state
            .rotations
            .iter()
            .map(|(id, staged)| PersistedRotation {
                key_id: *id.as_bytes(),
                rotation: staged.rotation.0,
                generation: staged.entry.generation,
                sealed: staged.entry.sealed.clone(),
            })
            .collect(),
        wrapped: state
            .wrapped
            .iter()
            .map(|(id, entry)| PersistedKey {
                key_id: *id.as_bytes(),
                parent: *entry.parent.as_bytes(),
                wrapped: entry.sealed.clone(),
            })
            .collect(),
        tombstones: state
            .tombstones
            .iter()
            .map(|(id, t)| PersistedTombstone {
                key_id: *id.as_bytes(),
                seq: t.seq,
                record_hash: t.record_hash,
                recorded_at_unix_ms: t.recorded_at_unix_ms,
            })
            .collect(),
        pending: state
            .pending
            .values()
            .map(|signed| signed.to_bytes())
            .collect(),
    };

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&persisted).map_err(|e| {
        KeystoreError::StateMalformed {
            path: path.to_path_buf(),
            reason: e.to_string(),
        }
    })?;

    persistence.commit(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::{GenerationKeyNames, GenerationKeystore};
    use crate::sealed::generate_kek;
    use crate::write_once::{Confirmation, MemoryReplica};
    use std::sync::Arc;

    const NS: &str = "acme";
    const SPACE: &str = "prod";
    const T0: u64 = 1_700_000_000_000;

    /// Stores the record and then reports failure: the confirmation is lost,
    /// which is a crash between the replicated append and the destruction.
    struct LostConfirmation(Arc<MemoryReplica>);

    impl WriteOnceReplica for LostConfirmation {
        fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
            self.0.append(record)?;
            Err(ReplicaError::Unavailable {
                detail: "confirmation lost".into(),
            })
        }
        fn head_seq(&self) -> Result<u64, ReplicaError> {
            self.0.head_seq()
        }
        fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
            self.0.read_from(first_seq)
        }
    }

    /// Refuses the append without storing it: the record never reaches the
    /// replica at all.
    struct RejectsAppends(Arc<MemoryReplica>);

    impl WriteOnceReplica for RejectsAppends {
        fn append(&self, _record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
            Err(ReplicaError::Unavailable {
                detail: "write-once store refused the append".into(),
            })
        }
        fn head_seq(&self) -> Result<u64, ReplicaError> {
            self.0.head_seq()
        }
        fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
            self.0.read_from(first_seq)
        }
    }

    /// Unreachable entirely.
    struct Unreachable;

    impl WriteOnceReplica for Unreachable {
        fn append(&self, _record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
            Err(ReplicaError::Unavailable {
                detail: "no route".into(),
            })
        }
        fn head_seq(&self) -> Result<u64, ReplicaError> {
            Err(ReplicaError::Unavailable {
                detail: "no route".into(),
            })
        }
        fn read_from(&self, _first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
            Err(ReplicaError::Unavailable {
                detail: "no route".into(),
            })
        }
    }

    struct Fixture {
        dir: tempfile::TempDir,
        ring: KeyRing,
        signer: LogSigner,
        replica: Arc<MemoryReplica>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                ring: KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap(),
                signer: LogSigner::generate().unwrap(),
                replica: Arc::new(MemoryReplica::new()),
            }
        }

        fn path(&self) -> PathBuf {
            self.dir.path().join("keystore")
        }

        fn verifier(&self) -> LogVerifier {
            self.signer.verifier()
        }

        fn open(&self) -> Result<Keystore<Arc<MemoryReplica>>, KeystoreError> {
            Keystore::open(&self.path(), Arc::clone(&self.replica), self.verifier())
        }

        /// A keystore holding one space key and, under it, one subject's data
        /// key, with that data key's plaintext.
        fn with_one_key(&self) -> (Keystore<Arc<MemoryReplica>>, KeyId, Vec<u8>) {
            let mut ks = self.open().unwrap();
            ks.mint_space_key(&self.ring, NS, SPACE).unwrap();
            let id = KeyId::subject_data_key(NS, SPACE, "subject-7");
            let dk = generate_data_key().unwrap();
            ks.wrap_data_key(&self.ring, NS, SPACE, id, dk.as_ref())
                .unwrap();
            (ks, id, dk.to_vec())
        }

        /// A subject data key in `space`, which must already have a key.
        fn add_subject(
            &self,
            ks: &mut Keystore<Arc<MemoryReplica>>,
            space: &str,
            subject: &str,
        ) -> (KeyId, Vec<u8>) {
            let id = KeyId::subject_data_key(NS, space, subject);
            let dk = generate_data_key().unwrap();
            ks.wrap_data_key(&self.ring, NS, space, id, dk.as_ref())
                .unwrap();
            (id, dk.to_vec())
        }

        fn state_bytes(&self) -> Vec<u8> {
            fs::read(self.path()).unwrap()
        }

        fn backup(&self, name: &str) -> PathBuf {
            let to = self.dir.path().join(name);
            fs::copy(self.path(), &to).unwrap();
            to
        }
    }

    fn mint_faults_before_publish() -> [persistence::FaultPoint; 5] {
        use persistence::FaultPoint;
        [
            FaultPoint::DirectoryOpen,
            FaultPoint::Create,
            FaultPoint::Write,
            FaultPoint::FileSync,
            FaultPoint::Rename,
        ]
    }

    #[test]
    fn mint_durability_root_prepublication_faults_never_expose_the_candidate() {
        for point in mint_faults_before_publish() {
            let f = Fixture::new();
            let (mut ks, sibling, material) = f.with_one_key();
            let before = f.state_bytes();
            ks.inject_persistence_fault(Some(point));
            assert!(matches!(
                ks.mint_space_key(&f.ring, NS, "new-space"),
                Err(KeystoreError::Persistence(
                    KeyPersistenceError::BeforePublication(_)
                ))
            ));
            assert!(!ks.holds_space_key(NS, "new-space"));
            assert!(matches!(
                ks.name_tag_mac_key(&f.ring, NS, "new-space"),
                Err(KeystoreError::UnknownSpaceKey { .. })
            ));
            assert_eq!(
                ks.unwrap_data_key(&f.ring, NS, sibling).unwrap().as_slice(),
                material
            );
            assert_eq!(f.state_bytes(), before);
            let stage = f.path().with_extension("tmp");
            if stage.exists() {
                let retained = fs::read(&stage).unwrap();
                ks.inject_persistence_fault(None);
                assert!(matches!(
                    ks.mint_space_key(&f.ring, NS, "new-space"),
                    Err(KeystoreError::Persistence(
                        KeyPersistenceError::BeforePublication(_)
                    ))
                ));
                assert_eq!(fs::read(&stage).unwrap(), retained);
                assert!(!ks.holds_space_key(NS, "new-space"));
                assert!(f.open().is_err());
                // Only this fixture removes its known interrupted stage.
                fs::remove_file(stage).unwrap();
            }
            drop(ks);
            let reopened = f.open().unwrap();
            assert!(!reopened.holds_space_key(NS, "new-space"));
            assert_eq!(
                reopened
                    .unwrap_data_key(&f.ring, NS, sibling)
                    .unwrap()
                    .as_slice(),
                material
            );
            assert_eq!(f.state_bytes(), before);
        }
    }

    #[test]
    fn mint_durability_child_prepublication_faults_cannot_supply_sealing_material() {
        for point in mint_faults_before_publish() {
            let f = Fixture::new();
            let (mut ks, sibling, sibling_material) = f.with_one_key();
            let before = f.state_bytes();
            let child = KeyId::subject_data_key(NS, SPACE, "new-subject");
            let material = generate_data_key().unwrap();
            ks.inject_persistence_fault(Some(point));
            assert!(matches!(
                ks.wrap_data_key(&f.ring, NS, SPACE, child, material.as_ref()),
                Err(KeystoreError::Persistence(
                    KeyPersistenceError::BeforePublication(_)
                ))
            ));
            assert!(!ks.holds_data_key(child));
            assert!(matches!(
                ks.unwrap_data_key(&f.ring, NS, child),
                Err(KeystoreError::UnknownDataKey { .. })
            ));
            assert_eq!(
                ks.unwrap_data_key(&f.ring, NS, sibling).unwrap().as_slice(),
                sibling_material
            );
            assert_eq!(f.state_bytes(), before);
            let stage = f.path().with_extension("tmp");
            if stage.exists() {
                fs::remove_file(stage).unwrap();
            }
            drop(ks);
            let reopened = f.open().unwrap();
            assert!(!reopened.holds_data_key(child));
            assert_eq!(
                reopened
                    .unwrap_data_key(&f.ring, NS, sibling)
                    .unwrap()
                    .as_slice(),
                sibling_material
            );
        }
    }

    #[test]
    fn mint_durability_root_unknown_commit_quarantines_until_fresh_reopen() {
        let f = Fixture::new();
        let (mut ks, sibling, sibling_material) = f.with_one_key();
        ks.inject_persistence_fault(Some(persistence::FaultPoint::DirectorySync));
        assert!(matches!(
            ks.mint_space_key(&f.ring, NS, "new-space"),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::PublishedUncertain(_)
            ))
        ));
        let published = f.state_bytes();
        assert!(!ks.holds_space_key(NS, "new-space"));
        assert!(!ks.holds_space_key(NS, SPACE));
        assert_eq!(ks.space_key_generation(NS, SPACE), None);
        assert!(!ks.holds_data_key(sibling));
        ks.inject_persistence_fault(None);
        assert!(matches!(
            ks.mint_space_key(&f.ring, NS, "new-space"),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert!(matches!(
            ks.name_tag_mac_key(&f.ring, NS, SPACE),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, sibling),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert!(matches!(
            ks.destroy_data_key(&f.signer, sibling, T0),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert_eq!(f.state_bytes(), published);
        drop(ks);
        let mut reopened = f.open().unwrap();
        assert!(reopened.holds_space_key(NS, "new-space"));
        assert!(reopened.name_tag_mac_key(&f.ring, NS, "new-space").is_ok());
        assert!(matches!(
            reopened.mint_space_key(&f.ring, NS, "new-space"),
            Err(KeystoreError::SpaceKeyExists { .. })
        ));
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, sibling)
                .unwrap()
                .as_slice(),
            sibling_material
        );
        assert_eq!(f.state_bytes(), published);
    }

    #[test]
    fn mint_durability_child_unknown_commit_reopens_exact_original_material() {
        let f = Fixture::new();
        let (mut ks, sibling, sibling_material) = f.with_one_key();
        let child = KeyId::space_payload_key(NS, SPACE);
        let material = generate_data_key().unwrap();
        ks.inject_persistence_fault(Some(persistence::FaultPoint::DirectorySync));
        assert!(matches!(
            ks.wrap_data_key(&f.ring, NS, SPACE, child, material.as_ref()),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::PublishedUncertain(_)
            ))
        ));
        let published = f.state_bytes();
        assert!(!ks.holds_data_key(child));
        ks.inject_persistence_fault(None);
        assert!(matches!(
            ks.wrap_data_key(&f.ring, NS, SPACE, child, material.as_ref()),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, child),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        drop(ks);
        let mut reopened = f.open().unwrap();
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, child)
                .unwrap()
                .as_slice(),
            material.as_ref()
        );
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, sibling)
                .unwrap()
                .as_slice(),
            sibling_material
        );
        assert!(matches!(
            reopened.wrap_data_key(&f.ring, NS, SPACE, child, material.as_ref()),
            Err(KeystoreError::AlreadyWrapped { .. })
        ));
        assert_eq!(f.state_bytes(), published);
    }

    #[test]
    fn mint_durability_row_wrapping_uses_the_same_strict_commit_boundary() {
        for point in [
            persistence::FaultPoint::FileSync,
            persistence::FaultPoint::DirectorySync,
        ] {
            let f = Fixture::new();
            let (mut ks, parent, parent_material) = f.with_one_key();
            let row = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-1");
            let material = generate_data_key().unwrap();
            let before = f.state_bytes();
            ks.inject_persistence_fault(Some(point));
            assert!(ks
                .wrap_row_key(&f.ring, NS, parent, row, material.as_ref())
                .is_err());
            assert!(!ks.holds_data_key(row));
            let stage = f.path().with_extension("tmp");
            if stage.exists() {
                fs::remove_file(stage).unwrap();
            }
            drop(ks);
            let reopened = f.open().unwrap();
            assert_eq!(
                reopened
                    .unwrap_data_key(&f.ring, NS, parent)
                    .unwrap()
                    .as_slice(),
                parent_material
            );
            if point == persistence::FaultPoint::DirectorySync {
                assert_eq!(
                    reopened
                        .unwrap_data_key(&f.ring, NS, row)
                        .unwrap()
                        .as_slice(),
                    material.as_ref()
                );
            } else {
                assert!(!reopened.holds_data_key(row));
                assert_eq!(f.state_bytes(), before);
            }
        }
    }

    #[test]
    fn mint_durability_foreign_staging_artifacts_are_never_truncated_or_adopted() {
        for directory in [false, true] {
            let f = Fixture::new();
            let (mut ks, sibling, material) = f.with_one_key();
            let before = f.state_bytes();
            let stage = f.path().with_extension("tmp");
            if directory {
                fs::create_dir(&stage).unwrap();
                fs::write(stage.join("retained"), b"foreign bytes").unwrap();
            } else {
                fs::write(&stage, b"foreign bytes").unwrap();
            }
            assert!(matches!(
                ks.mint_space_key(&f.ring, NS, "new-space"),
                Err(KeystoreError::Persistence(
                    KeyPersistenceError::BeforePublication(_)
                ))
            ));
            assert!(f.open().is_err());
            assert!(!ks.holds_space_key(NS, "new-space"));
            assert_eq!(
                ks.unwrap_data_key(&f.ring, NS, sibling).unwrap().as_slice(),
                material
            );
            assert_eq!(
                fs::read(if directory {
                    stage.join("retained")
                } else {
                    stage
                })
                .unwrap(),
                b"foreign bytes"
            );
            assert_eq!(f.state_bytes(), before);
        }
    }

    #[cfg(unix)]
    #[test]
    fn mint_durability_staging_symlink_and_unusable_parent_refuse_real_io() {
        use std::os::unix::fs::symlink;
        let f = Fixture::new();
        let mut ks = f.open().unwrap();
        let foreign = f.dir.path().join("foreign");
        fs::write(&foreign, b"retained bytes").unwrap();
        let stage = f.path().with_extension("tmp");
        symlink(&foreign, &stage).unwrap();
        assert!(ks.mint_space_key(&f.ring, NS, SPACE).is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"retained bytes");
        assert_eq!(fs::read_link(&stage).unwrap(), foreign);
        assert!(!ks.holds_space_key(NS, SPACE));
        let parent = f.dir.path().join("parent");
        fs::create_dir(&parent).unwrap();
        let path = parent.join("keystore");
        let mut other = Keystore::open(&path, Arc::clone(&f.replica), f.verifier()).unwrap();
        fs::rename(&parent, f.dir.path().join("retained-parent")).unwrap();
        fs::write(&parent, b"unusable parent").unwrap();
        assert!(matches!(
            other.mint_space_key(&f.ring, NS, SPACE),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::BeforePublication(_)
            ))
        ));
        assert_eq!(fs::read(parent).unwrap(), b"unusable parent");
        assert!(!other.holds_space_key(NS, SPACE));
    }

    #[test]
    fn mint_durability_preserves_existing_encoding_and_successful_api() {
        let f = Fixture::new();
        let (ks, key, material) = f.with_one_key();
        let bytes = f.state_bytes();
        let stored = rkyv::from_bytes::<Persisted, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(CustodyKind::from(stored.kind), CustodyKind::Namespace);
        assert_eq!(stored.space_keys.len(), 1);
        assert_eq!(stored.wrapped.len(), 1);
        assert!(!f.path().with_extension("tmp").exists());
        drop(ks);
        let reopened = f.open().unwrap();
        assert_eq!(reopened.space_key_generation(NS, SPACE), Some(1));
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, key)
                .unwrap()
                .as_slice(),
            material
        );
        assert_eq!(f.state_bytes(), bytes);
    }

    #[test]
    fn a_wrapped_data_key_unwraps_to_exactly_what_went_in() {
        let f = Fixture::new();
        let (ks, id, dk) = f.with_one_key();
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );
    }

    #[test]
    fn a_wrapped_key_survives_a_restart() {
        let f = Fixture::new();
        let (ks, id, dk) = f.with_one_key();
        drop(ks);
        let reopened = f.open().unwrap();
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, id)
                .unwrap()
                .as_slice(),
            dk.as_slice()
        );
    }

    #[test]
    fn a_wrapped_key_does_not_unwrap_in_another_namespace_or_another_slot() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();

        assert!(matches!(
            ks.unwrap_data_key(&f.ring, "globex", id),
            Err(KeystoreError::Crypto(CryptoError::OpenFailed))
        ));

        // The id in the associated data comes from the slot, so a wrapped key
        // moved into another subject's slot fails to unwrap rather than
        // yielding that subject's key.
        let other = KeyId::subject_data_key(NS, SPACE, "subject-8");
        let moved = ks.state.wrapped[&id].clone();
        ks.state.wrapped.insert(other, moved);
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, other),
            Err(KeystoreError::Crypto(CryptoError::OpenFailed))
        ));
    }

    #[test]
    fn a_subject_data_key_unwraps_only_under_its_own_spaces_key() {
        // The middle level of the key tree, asserted as the mechanism it is:
        // a data key is sealed under its space's key, so the ciphertext in
        // the slot is meaningless to any other space — including a space in
        // the same namespace, and including the deployment key ring itself.
        let f = Fixture::new();
        let (mut ks, here, dk) = f.with_one_key();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();

        let entry = ks.state.wrapped[&here].clone();
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, here).unwrap().as_slice(),
            dk.as_slice(),
            "it opens under its own space's key"
        );

        // Re-parent the slot onto the other space's key, leaving the
        // ciphertext alone: the other space's key does not open it.
        ks.state.wrapped.insert(
            here,
            WrappedKey {
                parent: KeyId::space_key(NS, "staging"),
                sealed: entry.sealed.clone(),
            },
        );
        assert!(
            matches!(
                ks.unwrap_data_key(&f.ring, NS, here),
                Err(KeystoreError::Crypto(CryptoError::OpenFailed))
            ),
            "a data key re-parented onto another space's key must not unwrap"
        );

        // Nor does the deployment key ring, which is a level too high: the
        // ring wraps space keys and nothing beneath them.
        assert_eq!(
            f.ring.open(
                &entry.sealed,
                Binding::row(
                    NS,
                    &wrapped_slot(here, KeyId::space_key(NS, SPACE), FIRST_GENERATION),
                    DATA_KEY_PURPOSE
                )
            ),
            Err(CryptoError::OpenFailed),
            "a data key is no longer sealed directly under the deployment ring"
        );
    }

    #[test]
    fn a_space_has_one_key_and_a_second_mint_is_refused() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let id = KeyId::space_key(NS, SPACE);
        assert!(ks.holds_space_key(NS, SPACE));
        assert_eq!(ks.space_key_generation(NS, SPACE), Some(1));
        assert!(matches!(
            ks.mint_space_key(&f.ring, NS, SPACE),
            Err(KeystoreError::SpaceKeyExists { key_id }) if key_id == id
        ));
        assert!(!ks.holds_space_key(NS, "staging"));
        assert!(matches!(
            ks.wrap_data_key(
                &f.ring,
                NS,
                "staging",
                KeyId::subject_data_key(NS, "staging", "subject-7"),
                generate_data_key().unwrap().as_ref(),
            ),
            Err(KeystoreError::UnknownSpaceKey { .. })
        ));
    }

    #[test]
    fn a_row_key_wrapping_dies_with_the_subject_data_key_that_seals_it() {
        // Level four of the tree. A shared row's key is wrapped once per
        // listed subject, and each wrapping is sealed under that subject's
        // data key — so an erasure that destroys the data key leaves the
        // wrapping unopenable even before the enumeration reaches it.
        let f = Fixture::new();
        let (mut ks, dk_id, _) = f.with_one_key();
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        let row_key = generate_data_key().unwrap();
        ks.wrap_row_key(&f.ring, NS, dk_id, wrapping, row_key.as_ref())
            .unwrap();
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, wrapping)
                .unwrap()
                .as_slice(),
            row_key.as_ref(),
            "the row key resolves through its subject's data key"
        );

        ks.destroy_data_key(&f.signer, dk_id, T0).unwrap();
        assert!(
            matches!(
                ks.unwrap_data_key(&f.ring, NS, wrapping),
                Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == dk_id
            ),
            "the wrapping's chain is broken at the destroyed data key, and the error names it"
        );
    }

    #[test]
    fn a_data_key_is_stored_randomness_of_a_fixed_length() {
        let f = Fixture::new();
        let mut ks = f.open().unwrap();
        let id = KeyId::subject_data_key(NS, "prod", "s");
        assert!(matches!(
            ks.wrap_data_key(&f.ring, NS, SPACE, id, &[0u8; 16]),
            Err(KeystoreError::InvalidDataKey)
        ));
        assert_ne!(
            generate_data_key().unwrap().as_ref(),
            generate_data_key().unwrap().as_ref(),
            "a data key is random, never derived from its scope"
        );
    }

    #[test]
    fn two_scopes_never_share_a_key_id() {
        assert_ne!(
            KeyId::subject_data_key("a", "bc", "s"),
            KeyId::subject_data_key("ab", "c", "s"),
            "a shifted separator must not collapse two scopes"
        );
        assert_ne!(
            KeyId::subject_data_key(NS, "prod", "s"),
            KeyId::row_key_wrapping(NS, "prod", "s", ""),
            "a subject data key and a row-key wrapping are different id spaces"
        );
        assert_ne!(
            KeyId::space_key(NS, "prod"),
            KeyId::subject_data_key(NS, "prod", ""),
            "a space key and a subject data key are different id spaces"
        );
        assert_ne!(
            KeyId::space_key("a", "bc"),
            KeyId::space_key("ab", "c"),
            "a shifted separator must not collapse two spaces"
        );
        assert_eq!(
            KeyId::subject_data_key(NS, "prod", "s"),
            KeyId::subject_data_key(NS, "prod", "s"),
            "an erasure recomputes the id from ns.meta rather than storing it"
        );
        assert_ne!(
            KeyId::space_payload_key(NS, "prod"),
            KeyId::subject_data_key(NS, "prod", "space-payload"),
            "the space payload key no longer borrows the subject id space under a \
             sentinel name"
        );
        assert_ne!(
            KeyId::space_payload_key(NS, "prod"),
            KeyId::space_key(NS, "prod"),
            "a space's payload key and the space key that wraps it are different id spaces"
        );
        assert_ne!(
            KeyId::space_payload_key("a", "bc"),
            KeyId::space_payload_key("ab", "c"),
            "a shifted separator must not collapse two spaces"
        );
        assert_eq!(
            KeyId::space_payload_key(NS, "prod"),
            KeyId::space_payload_key(NS, "prod"),
            "a purge recomputes the id rather than storing it"
        );
    }

    /// A space-payload destruction record reads under ITS OWN domain, not the
    /// subject one.
    ///
    /// Not a correctness bug before this: the subject form always rendered 32
    /// lower-case hex digits and the sentinel was not that, so no subject
    /// could collide with it. An honesty one: the tombstone a later unwrap
    /// cites said a SUBJECT data key had been destroyed, for a key no subject
    /// erasure can reach. Asserted on the tombstone, because that is the
    /// artifact the claim is made in.
    #[test]
    fn a_space_payload_destruction_reads_under_its_own_domain() {
        let f = Fixture::new();
        let mut ks = f.open().unwrap();
        ks.mint_space_key(&f.ring, NS, SPACE).unwrap();

        let payload = KeyId::space_payload_key(NS, SPACE);
        let dk = generate_data_key().unwrap();
        ks.wrap_data_key(&f.ring, NS, SPACE, payload, dk.as_ref())
            .unwrap();
        ks.destroy_data_key(&f.signer, payload, 1_700_000_000_000)
            .unwrap();

        assert!(
            ks.tombstone(payload).is_some(),
            "the record is filed under the space payload key's own id"
        );
        assert!(
            ks.tombstone(KeyId::subject_data_key(NS, SPACE, "space-payload"))
                .is_none(),
            "and under no id in the subject data-key domain, which is what made the old \
             record say the wrong thing about what was destroyed"
        );
    }

    #[test]
    fn an_occupied_slot_is_never_silently_overwritten() {
        let f = Fixture::new();
        let (mut ks, id, dk) = f.with_one_key();
        let other = generate_data_key().unwrap();
        assert!(matches!(
            ks.wrap_data_key(&f.ring, NS, SPACE, id, other.as_ref()),
            Err(KeystoreError::AlreadyWrapped { .. })
        ));
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );
    }

    #[test]
    fn a_destruction_is_recorded_and_replicated_before_the_key_is_destroyed() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();

        let destroyed = ks.destroy_data_key(&f.signer, id, T0).unwrap();
        assert!(destroyed.key_was_live);
        assert_eq!(destroyed.evidence.logged().unwrap().record.key_id, id);
        assert_eq!(destroyed.evidence.logged().unwrap().record.prev, GENESIS);
        assert_eq!(destroyed.tombstone.seq, 1);
        assert_eq!(
            destroyed.tombstone.record_hash,
            destroyed.evidence.logged().unwrap().hash()
        );

        // The evidence is in the replica, signed, not merely in the keystore.
        let replicated = f.replica.read_from(1).unwrap();
        assert_eq!(replicated, vec![destroyed.evidence.logged().unwrap()]);
        f.verifier().verify(&replicated[0]).unwrap();

        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        assert_eq!(ks.wrapped_count(), 0);
    }

    #[test]
    fn a_destroyed_slot_cannot_be_rewrapped_through_the_engine() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();

        let fresh = generate_data_key().unwrap();
        assert!(matches!(
            ks.wrap_data_key(&f.ring, NS, SPACE, id, fresh.as_ref()),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
    }

    #[test]
    fn a_keystore_whose_chain_ends_before_a_destruction_refuses_to_open() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let before_erasure = f.backup("keystore.backup");

        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);

        // The operator restores the pre-erasure backup over the keystore.
        fs::copy(&before_erasure, f.path()).unwrap();

        match f.open() {
            Err(KeystoreError::BehindDestructionLog {
                applied_through,
                anchored_head,
                missing,
            }) => {
                assert_eq!((applied_through, anchored_head, missing), (0, 1, 1));
            }
            other => panic!("a rolled-back keystore must not open: {other:?}"),
        }
    }

    #[test]
    fn replaying_the_missing_records_destroys_the_resurrected_key_and_then_it_opens() {
        let f = Fixture::new();
        let (mut ks, id, dk) = f.with_one_key();
        let before_erasure = f.backup("keystore.backup");
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);
        fs::copy(&before_erasure, f.path()).unwrap();

        // The backup carries the wrapped key live: that is the defect.
        let resurrected = load(&f.path(), CustodyKind::Namespace).unwrap();
        assert!(resurrected.wrapped.contains_key(&id));

        let replayed = replay_destructions(&f.path(), &f.replica, &f.verifier()).unwrap();
        assert_eq!(
            replayed,
            Replayed {
                from_seq: 0,
                through_seq: 1,
                keys_destroyed: 1
            },
            "the replay destroyed the key the backup carried"
        );

        let ks = f.open().expect("it opens at the anchored head");
        assert_eq!(ks.applied_through(), 1);
        assert_eq!(ks.wrapped_count(), 0);
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        assert_eq!(
            ks.tombstone(id).unwrap().recorded_at_unix_ms,
            T0,
            "the tombstone carries the replayed record's own stamp"
        );
        drop(dk);
    }

    #[test]
    fn a_replay_leaves_the_keys_a_backup_never_carried_alone() {
        let f = Fixture::new();
        let (mut ks, erased, _) = f.with_one_key();
        let kept = KeyId::subject_data_key(NS, "prod", "subject-9");
        let kept_dk = generate_data_key().unwrap();
        ks.wrap_data_key(&f.ring, NS, SPACE, kept, kept_dk.as_ref())
            .unwrap();
        let before_erasure = f.backup("keystore.backup");
        ks.destroy_data_key(&f.signer, erased, T0).unwrap();
        drop(ks);
        fs::copy(&before_erasure, f.path()).unwrap();

        replay_destructions(&f.path(), &f.replica, &f.verifier()).unwrap();
        let ks = f.open().unwrap();
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, kept).unwrap().as_slice(),
            kept_dk.as_ref(),
            "forward reconciliation destroys what the log names and nothing else"
        );
    }

    #[test]
    fn an_unconfirmable_replica_refuses_the_erasure() {
        let f = Fixture::new();
        let (ks, id, dk) = f.with_one_key();
        drop(ks);

        let mut ks = Keystore::open(
            &f.path(),
            RejectsAppends(Arc::clone(&f.replica)),
            f.verifier(),
        )
        .unwrap();

        match ks.destroy_data_key(&f.signer, id, T0) {
            Err(KeystoreError::ErasureUnconfirmed { seq: 1, .. }) => {}
            other => panic!("an unconfirmable append must refuse the erasure: {other:?}"),
        }

        // Refused, not recorded where a rollback can lose it: no tombstone,
        // and the key is still there.
        assert!(ks.tombstone(id).is_none());
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );
        assert!(f.replica.is_empty(), "nothing reached the replica");
        assert_eq!(
            ks.state.pending.len(),
            1,
            "the record stays pending, so the erasure can be completed rather than lost"
        );
    }

    #[test]
    fn a_crash_between_append_and_destroy_leaves_a_pending_destruction() {
        let f = Fixture::new();
        let (ks, id, dk) = f.with_one_key();
        drop(ks);

        let mut ks = Keystore::open(
            &f.path(),
            LostConfirmation(Arc::clone(&f.replica)),
            f.verifier(),
        )
        .unwrap();
        assert!(ks.destroy_data_key(&f.signer, id, T0).is_err());
        drop(ks);

        // The record is in the replica; the keystore has no tombstone and the
        // key still exists.
        assert_eq!(f.replica.len(), 1);
        let crashed = load(&f.path(), CustodyKind::Namespace).unwrap();
        assert_eq!(crashed.pending.len(), 1);
        assert!(crashed.tombstones.is_empty());
        assert!(crashed.wrapped.contains_key(&id));
        assert_eq!(crashed.applied_through, 0);

        // Re-opening re-applies it.
        let ks = f.open().unwrap();
        assert_eq!(ks.applied_through(), 1);
        assert_eq!(ks.destroyed_count(), 1);
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        assert_eq!(f.replica.len(), 1, "recovery adds no second record");
        drop(dk);
    }

    #[test]
    fn a_crash_before_the_record_reached_the_replica_re_replicates_it_at_open() {
        let f = Fixture::new();
        let (ks, id, _) = f.with_one_key();
        drop(ks);

        let mut ks = Keystore::open(
            &f.path(),
            RejectsAppends(Arc::clone(&f.replica)),
            f.verifier(),
        )
        .unwrap();
        assert!(ks.destroy_data_key(&f.signer, id, T0).is_err());
        drop(ks);
        assert!(f.replica.is_empty());

        let ks = f.open().unwrap();
        assert_eq!(
            f.replica.len(),
            1,
            "a pending record with no confirmed replica is re-replicated"
        );
        assert_eq!(ks.destroyed_count(), 1);
        f.verifier()
            .verify(&f.replica.read_from(1).unwrap()[0])
            .unwrap();
    }

    #[test]
    fn applying_a_destruction_twice_is_indistinguishable_from_once() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let signed = f.signer.sign(&DestructionRecord {
            seq: 1,
            prev: GENESIS,
            key_id: id,
            recorded_at_unix_ms: T0,
        });

        let once = {
            apply(&mut ks.state, &signed);
            save(&f.path(), &ks.state).unwrap();
            f.state_bytes()
        };
        let twice = {
            apply(&mut ks.state, &signed);
            save(&f.path(), &ks.state).unwrap();
            f.state_bytes()
        };
        assert_eq!(once, twice, "the state file is byte-identical");
    }

    #[test]
    fn crash_recovery_and_an_operator_replay_reach_the_same_state() {
        // The two routes into a tombstone must agree, or "the keystore opens
        // at the anchored head" would mean two different things.
        let f = Fixture::new();
        let (ks, id, _) = f.with_one_key();
        drop(ks);
        let pristine = f.backup("keystore.pristine");

        let mut ks = Keystore::open(
            &f.path(),
            LostConfirmation(Arc::clone(&f.replica)),
            f.verifier(),
        )
        .unwrap();
        assert!(ks.destroy_data_key(&f.signer, id, T0).is_err());
        drop(ks);

        let recovered = {
            let ks = f.open().unwrap();
            assert_eq!(ks.applied_through(), 1);
            f.state_bytes()
        };

        // Same replica, a keystore that never saw the destruction at all.
        fs::copy(&pristine, f.path()).unwrap();
        replay_destructions(&f.path(), &f.replica, &f.verifier()).unwrap();
        let replayed = f.state_bytes();

        assert_eq!(recovered, replayed);
    }

    #[test]
    fn re_opening_an_applied_destruction_changes_nothing() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);

        let before = f.state_bytes();
        let ks = f.open().unwrap();
        assert_eq!(ks.applied_through(), 1);
        drop(ks);
        assert_eq!(f.state_bytes(), before);
        assert_eq!(f.replica.len(), 1);
    }

    #[test]
    fn destroying_an_already_destroyed_key_appends_no_second_record() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let first = ks.destroy_data_key(&f.signer, id, T0).unwrap();
        let again = ks.destroy_data_key(&f.signer, id, T0 + 5_000).unwrap();

        assert_eq!(
            first.evidence.logged().unwrap(),
            again.evidence.logged().unwrap()
        );
        assert_eq!(first.tombstone, again.tombstone);
        assert!(first.key_was_live);
        assert!(!again.key_was_live);
        assert_eq!(f.replica.len(), 1);
    }

    #[test]
    fn a_rewritten_record_in_the_log_refuses_the_keystore_open() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let other = KeyId::subject_data_key(NS, "prod", "subject-8");
        let other_dk = generate_data_key().unwrap();
        ks.wrap_data_key(&f.ring, NS, SPACE, other, other_dk.as_ref())
            .unwrap();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        ks.destroy_data_key(&f.signer, other, T0 + 1).unwrap();
        drop(ks);

        // Rewrite the first record to name a key that was never destroyed.
        let records = f.replica.read_from(1).unwrap();
        f.replica.forge(
            1,
            &f.signer.sign(&DestructionRecord {
                key_id: KeyId::subject_data_key(NS, "prod", "someone-else"),
                ..records[0].record
            }),
        );

        match f.open() {
            Err(KeystoreError::Chain(LogError::PrevMismatch { seq: 2 })) => {}
            other => panic!("a rewritten record must refuse the open: {other:?}"),
        }
    }

    #[test]
    fn a_record_signed_by_another_engine_refuses_the_keystore_open() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);

        let impostor = LogSigner::generate().unwrap();
        let records = f.replica.read_from(1).unwrap();
        f.replica.forge(1, &impostor.sign(&records[0].record));

        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 1 }))
        ));
    }

    #[test]
    fn a_destruction_record_cannot_be_deleted_through_the_engines_interface() {
        // Every mutating entry point the engine exposes, run against a
        // keystore that has already destroyed a key: the record count never
        // falls, and the destroyed key never comes back.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        let records = f.replica.read_from(1).unwrap();

        let fresh = generate_data_key().unwrap();
        let _ = ks.wrap_data_key(&f.ring, NS, SPACE, id, fresh.as_ref());
        let _ = ks.destroy_data_key(&f.signer, id, T0 + 1);
        let _ = ks.unwrap_data_key(&f.ring, NS, id);
        drop(ks);
        let _ = replay_destructions(&f.path(), &f.replica, &f.verifier());
        let _ = f.open();

        assert_eq!(f.replica.read_from(1).unwrap(), records);
        assert!(matches!(
            f.open().unwrap().unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
    }

    #[test]
    fn a_log_with_a_record_removed_refuses_the_open_rather_than_restoring_a_key() {
        // Deleting the evidence from the replica takes the keystore offline.
        // It does not make the destroyed key readable again.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);

        f.replica.erase(1);
        match f.open() {
            Err(KeystoreError::Diverged { seq: 1, .. }) => {}
            other => panic!("a truncated log must refuse the open: {other:?}"),
        }
    }

    #[test]
    fn an_unreachable_replica_refuses_a_cold_open() {
        let f = Fixture::new();
        let (ks, _, _) = f.with_one_key();
        drop(ks);
        assert!(matches!(
            Keystore::open(&f.path(), Unreachable, f.verifier()),
            Err(KeystoreError::ReplicaUnavailable(
                ReplicaError::Unavailable { .. }
            ))
        ));
    }

    #[test]
    fn a_tampered_pending_record_in_the_state_file_is_not_applied() {
        let f = Fixture::new();
        let (ks, id, _) = f.with_one_key();
        drop(ks);

        let mut ks = Keystore::open(
            &f.path(),
            RejectsAppends(Arc::clone(&f.replica)),
            f.verifier(),
        )
        .unwrap();
        assert!(ks.destroy_data_key(&f.signer, id, T0).is_err());

        // Repoint the pending record at a different key, as an operator with
        // write access to the keystore file would.
        let forged = LogSigner::generate().unwrap().sign(&DestructionRecord {
            key_id: KeyId::subject_data_key(NS, "prod", "subject-8"),
            ..ks.state.pending[&1].record
        });
        ks.state.pending.insert(1, forged);
        save(&f.path(), &ks.state).unwrap();
        drop(ks);

        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 1 }))
        ));
        assert!(f.replica.is_empty());
    }

    #[test]
    fn a_fresh_deployment_opens_with_no_keystore_file_and_no_log() {
        let f = Fixture::new();
        let ks = f.open().unwrap();
        assert_eq!(ks.applied_through(), 0);
        assert_eq!(ks.wrapped_count(), 0);
    }

    #[test]
    fn the_state_file_is_readable_only_by_its_owner() {
        let f = Fixture::new();
        let (_ks, _, _) = f.with_one_key();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(f.path()).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "mode was {:o}", mode & 0o777);
        }
    }

    #[test]
    fn a_state_file_of_the_other_kind_is_refused() {
        let f = Fixture::new();
        let mut owner =
            GenerationKeystore::create(&f.path(), Arc::clone(&f.replica), f.verifier()).unwrap();
        let names = GenerationKeyNames::new(
            "00000000-0000-0000-0000-000000000001",
            "space/00000000-0000-0000-0000-000000000002/00000000-0000-0000-0000-000000000003",
        )
        .unwrap();
        owner.mint_root(&f.ring, &names).unwrap();
        drop(owner);
        match f.open().map(|_| ()) {
            Err(KeystoreError::StateMalformed { reason, .. }) => {
                assert!(
                    reason.contains("Namespace") && reason.contains("Generation"),
                    "{reason}"
                );
            }
            other => panic!("expected StateMalformed, got {other:?}"),
        }

        let f = Fixture::new();
        fs::write(f.path(), b"not a keystore").unwrap();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::StateMalformed { .. })
        ));
    }

    #[test]
    fn unknown_and_destroyed_are_different_answers() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let never = KeyId::subject_data_key(NS, "prod", "never-existed");
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, never),
            Err(KeystoreError::UnknownDataKey { .. })
        ));
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::KeyDestroyed { .. })
        ));
    }

    #[test]
    fn an_erasure_spanning_several_keys_is_a_run_of_records() {
        // ns.meta names every space holding a subject, and a shared row adds
        // one wrapping per listed subject, so one erasure destroys several
        // keys — each its own record, each independently replayable.
        let f = Fixture::new();
        let mut ks = f.open().unwrap();
        ks.mint_space_key(&f.ring, NS, SPACE).unwrap();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();
        let ids = [
            KeyId::subject_data_key(NS, SPACE, "subject-7"),
            KeyId::subject_data_key(NS, "staging", "subject-7"),
            KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42"),
        ];
        f.add_subject(&mut ks, SPACE, "subject-7");
        f.add_subject(&mut ks, "staging", "subject-7");
        ks.wrap_row_key(
            &f.ring,
            NS,
            ids[0],
            ids[2],
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();
        for (i, id) in ids.iter().enumerate() {
            let d = ks.destroy_data_key(&f.signer, *id, T0 + i as u64).unwrap();
            assert_eq!(d.evidence.logged().unwrap().record.seq, i as u64 + 1);
        }
        assert_eq!(ks.wrapped_count(), 0);
        assert_eq!(ks.destroyed_count(), 3);
        verify_chain(&f.replica.read_from(1).unwrap(), 1, GENESIS, &f.verifier()).unwrap();
    }

    /// One entity's tag preimage, as the entity layer would build it from a
    /// type and a normalised name. Fixed, so a tag computed under one key is
    /// comparable with a tag computed under another.
    const TAG_PREIMAGE: &[u8] = b"Organisation\0acme corp";

    /// Stage and complete one rotation of the fixture space.
    fn rotate(ks: &mut Keystore<Arc<MemoryReplica>>, f: &Fixture) -> Rotated {
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        match ks
            .complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, staged.to_generation)
            .unwrap()
        {
            RotationCompletion::Activated(rotated) => rotated,
            other => panic!("a staged rotation activates: {other:?}"),
        }
    }

    #[test]
    fn rotating_a_space_key_rewraps_the_subject_dks_and_rewrites_no_payload() {
        let f = Fixture::new();
        let (mut ks, id, dk) = f.with_one_key();
        let (other, other_dk) = f.add_subject(&mut ks, SPACE, "subject-8");

        // A payload sealed under the subject's own data key, as the engine
        // stores one. A rotation must not touch these bytes — that asymmetry
        // is the whole point of the envelope.
        let row = Binding::row(NS, "prod:row-42:subject-7:1700000000", "memory");
        let payload = KeyRing::new(0, &dk)
            .unwrap()
            .seal(b"it rained", row)
            .unwrap();
        let payload_bytes = payload.ciphertext.clone();

        let wrapped_before = ks.state.wrapped[&id].sealed.ciphertext.clone();
        let tag_before = ks
            .name_tag_mac_key(&f.ring, NS, SPACE)
            .unwrap()
            .mac(TAG_PREIMAGE);
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        let tag_keys = ks
            .rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, staged.to_generation)
            .unwrap();
        assert_eq!(tag_keys.old.mac(TAG_PREIMAGE), tag_before);
        assert_ne!(
            tag_keys.new.mac(TAG_PREIMAGE),
            tag_before,
            "the tag key moves with the space key"
        );
        let rotated = match ks
            .complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, staged.to_generation)
            .unwrap()
        {
            RotationCompletion::Activated(rotated) => rotated,
            other => panic!("a staged rotation activates: {other:?}"),
        };

        assert_eq!(
            (rotated.from_generation, rotated.to_generation),
            (1, 2),
            "the slot's generation moves and its id does not"
        );
        assert_eq!(rotated.space_key, KeyId::space_key(NS, SPACE));
        assert_eq!(rotated.data_keys_rewrapped, 2);
        assert_eq!(ks.space_key_generation(NS, SPACE), Some(2));
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);

        // Rewrapped: the sealing changed, the key material did not.
        assert_ne!(
            ks.state.wrapped[&id].sealed.ciphertext, wrapped_before,
            "the data key is sealed under the new space key"
        );
        assert_eq!(ks.state.wrapped[&id].generation(), 2);
        let unwrapped = ks.unwrap_data_key(&f.ring, NS, id).unwrap();
        assert_eq!(
            unwrapped.as_slice(),
            dk.as_slice(),
            "a rewrap changes the wrapping, never the key"
        );
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, other).unwrap().as_slice(),
            other_dk.as_slice(),
            "every subject in the space was rewrapped, not just the first"
        );

        // The payload is byte-identical and opens under the rewrapped key.
        assert_eq!(payload.ciphertext, payload_bytes);
        assert_eq!(
            KeyRing::new(0, &unwrapped)
                .unwrap()
                .open(&payload, row)
                .unwrap()
                .as_slice(),
            b"it rained"
        );

        assert_eq!(
            tag_keys.new.mac(TAG_PREIMAGE),
            ks.name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            "the staged tag key is the one the space is on once the rotation completes"
        );

        assert!(
            f.replica.is_empty(),
            "a rotation destroys nothing, so it appends no destruction record"
        );

        drop(ks);
        let reopened = f.open().unwrap();
        assert_eq!(reopened.space_key_generation(NS, SPACE), Some(2));
        assert_eq!(
            reopened
                .unwrap_data_key(&f.ring, NS, id)
                .unwrap()
                .as_slice(),
            dk.as_slice(),
            "the rotation is durable"
        );
    }

    #[test]
    fn a_staged_rotation_changes_nothing_until_completed_and_survives_a_restart() {
        let f = Fixture::new();
        let (mut ks, id, dk) = f.with_one_key();
        let tag_before = ks
            .name_tag_mac_key(&f.ring, NS, SPACE)
            .unwrap()
            .mac(TAG_PREIMAGE);
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        assert_eq!((staged.from_generation, staged.to_generation), (1, 2));
        let staged_tag = ks
            .rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap()
            .new
            .mac(TAG_PREIMAGE);
        assert_eq!(ks.space_key_generation(NS, SPACE), Some(1));
        assert_eq!(
            ks.name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            tag_before,
            "the active generation still keys every tag"
        );
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );

        // A crash between staging and completing keeps the staged key.
        drop(ks);
        let mut ks = f.open().unwrap();
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), Some(staged));
        assert_eq!(ks.space_key_generation(NS, SPACE), Some(1));
        assert_eq!(
            ks.rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, 2)
                .unwrap()
                .new
                .mac(TAG_PREIMAGE),
            staged_tag,
            "the staged generation is recoverable after a restart"
        );
        ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap();
        assert_eq!(
            ks.name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            staged_tag
        );
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );
    }

    #[test]
    fn a_second_rotation_is_refused_while_one_is_staged() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let first = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        let state = f.state_bytes();
        match ks.stage_space_key_rotation(&f.ring, NS, SPACE) {
            Err(KeystoreError::RotationPending {
                rotation,
                to_generation: 2,
                ..
            }) => assert_eq!(rotation, first.rotation),
            other => panic!("a second staging is refused: {other:?}"),
        }
        assert_eq!(f.state_bytes(), state, "a refused staging writes nothing");
        ks.complete_space_key_rotation(&f.ring, NS, SPACE, first.rotation, 2)
            .unwrap();
        let second = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        assert_eq!((second.from_generation, second.to_generation), (2, 3));
        assert_ne!(second.rotation, first.rotation);
    }

    #[test]
    fn completing_a_rotation_again_changes_nothing() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap();
        let state = f.state_bytes();
        assert_eq!(
            ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
                .unwrap(),
            RotationCompletion::AlreadyActive { generation: 2 }
        );
        assert_eq!(f.state_bytes(), state);
    }

    #[test]
    fn an_abandoned_rotation_leaves_the_old_generation_active() {
        let f = Fixture::new();
        let (mut ks, id, dk) = f.with_one_key();
        let tag_before = ks
            .name_tag_mac_key(&f.ring, NS, SPACE)
            .unwrap()
            .mac(TAG_PREIMAGE);
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        assert!(!ks
            .abandon_space_key_rotation(NS, SPACE, RotationId::from_bytes([7; 16]))
            .unwrap());
        assert!(ks.staged_space_key_rotation(NS, SPACE).is_some());
        assert!(ks
            .abandon_space_key_rotation(NS, SPACE, staged.rotation)
            .unwrap());
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);
        assert!(matches!(
            ks.rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, 2),
            Err(KeystoreError::RotationNotStaged { .. })
        ));
        assert!(matches!(
            ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2),
            Err(KeystoreError::RotationNotStaged { .. })
        ));
        drop(ks);
        let ks = f.open().unwrap();
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);
        assert_eq!(ks.space_key_generation(NS, SPACE), Some(1));
        assert_eq!(
            ks.name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            tag_before
        );
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, id).unwrap().as_slice(),
            dk.as_slice()
        );
    }

    /// The MAC of `TAG_PREIMAGE` under generation `generation`'s tag key.
    fn tag_at(
        f: &Fixture,
        ks: &Keystore<Arc<MemoryReplica>>,
        generation: u32,
    ) -> Result<[u8; 32], KeystoreError> {
        ks.name_tag_mac_key_at(&f.ring, NS, SPACE, generation)
            .map(|key| key.mac(TAG_PREIMAGE))
    }

    #[test]
    fn a_named_generation_serves_its_tag_key_while_active_staged_or_just_retired() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let first = tag_at(&f, &ks, 1).unwrap();
        assert_eq!(
            first,
            ks.name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            "the active generation's tag key"
        );
        assert!(matches!(
            tag_at(&f, &ks, 2),
            Err(KeystoreError::TagGenerationUnavailable { generation: 2, .. })
        ));

        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        let second = tag_at(&f, &ks, 2).expect("a staged generation serves its tag key");
        assert_eq!(
            second,
            ks.rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, 2)
                .unwrap()
                .new
                .mac(TAG_PREIMAGE)
        );
        assert_eq!(tag_at(&f, &ks, 1).unwrap(), first);

        ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap();
        assert_eq!(tag_at(&f, &ks, 2).unwrap(), second);
        assert_eq!(
            tag_at(&f, &ks, 1).unwrap(),
            first,
            "the generation an activation retired still keys a snapshot taken before it"
        );

        ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        assert!(
            matches!(
                tag_at(&f, &ks, 1),
                Err(KeystoreError::TagGenerationUnavailable { generation: 1, .. })
            ),
            "staging the next rotation retires the previous generation for good"
        );
        assert_eq!(tag_at(&f, &ks, 2).unwrap(), second);
        assert!(tag_at(&f, &ks, 3).is_ok());
    }

    #[test]
    fn a_retired_generation_is_never_persisted_and_ends_with_the_process() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap();
        assert!(tag_at(&f, &ks, 1).is_ok());
        drop(ks);
        let ks = f.open().unwrap();
        assert!(matches!(
            tag_at(&f, &ks, 1),
            Err(KeystoreError::TagGenerationUnavailable { generation: 1, .. })
        ));
        assert!(tag_at(&f, &ks, 2).is_ok());
    }

    #[test]
    fn a_purge_drops_a_staged_rotation() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        ks.destroy_space_key(&f.signer, NS, SPACE, 1_700_000_000_000)
            .unwrap();
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);
        assert!(matches!(
            tag_at(&f, &ks, 2),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
        drop(ks);
        let ks = f.open().unwrap();
        assert_eq!(
            ks.staged_space_key_rotation(NS, SPACE),
            None,
            "the dropped staged generation stays dropped"
        );
    }

    #[test]
    fn a_purge_drops_the_retired_generation() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap();
        assert_eq!(ks.retired.len(), 1, "an activation retires its predecessor");
        ks.destroy_space_key(&f.signer, NS, SPACE, 1_700_000_000_000)
            .unwrap();
        assert!(ks.retired.is_empty(), "no key of a purged space is held");
        assert!(matches!(
            tag_at(&f, &ks, 1),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
    }

    #[test]
    fn staging_a_rotation_on_a_keystore_that_is_not_ready_mints_nothing() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        ks.inject_persistence_fault(Some(persistence::FaultPoint::DirectorySync));
        let id = KeyId::subject_data_key(NS, SPACE, "subject-8");
        let dk = generate_data_key().unwrap();
        assert!(ks
            .wrap_data_key(&f.ring, NS, SPACE, id, dk.as_ref())
            .is_err());
        ks.inject_persistence_fault(None);
        let state = f.state_bytes();

        assert!(matches!(
            ks.stage_space_key_rotation(&f.ring, NS, SPACE),
            Err(KeystoreError::Persistence(
                KeyPersistenceError::ReopenRequired
            ))
        ));
        assert_eq!(f.state_bytes(), state, "a refused staging writes nothing");
        drop(ks);
        let ks = f.open().unwrap();
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);
    }

    #[test]
    fn a_key_is_held_only_while_its_whole_chain_is() {
        // The predicate a sweep reads: it must answer false the instant
        // either the key or the space key above it is destroyed, because a
        // row must not be marked orphaned before the destruction that
        // orphaned it.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            id,
            wrapping,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();
        assert!(ks.holds_data_key(id));
        assert!(ks.holds_data_key(wrapping));
        assert!(!ks.holds_data_key(KeyId::subject_data_key(NS, SPACE, "never")));

        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        assert!(!ks.holds_data_key(id));
        assert!(
            !ks.holds_data_key(wrapping),
            "a wrapping whose chain is broken is not held, though its slot survives"
        );

        let (other, _) = f.add_subject(&mut ks, SPACE, "subject-8");
        assert!(ks.holds_data_key(other));
        ks.destroy_space_key(&f.signer, NS, SPACE, T0 + 1).unwrap();
        assert!(
            !ks.holds_data_key(other),
            "destroying the space key withdraws every key beneath it"
        );
    }

    #[test]
    fn no_key_in_the_tree_is_in_the_clear_at_rest() {
        // Every level is ciphertext in the state file: the space key under the
        // deployment ring, the data key under the space key. The tag key is
        // derived from the space key and is therefore stored nowhere at all.
        let f = Fixture::new();
        let (ks, _, dk) = f.with_one_key();
        let tag_key = *ks.name_tag_mac_key(&f.ring, NS, SPACE).unwrap().as_bytes();
        let at_rest = f.state_bytes();
        assert!(
            !at_rest.windows(dk.len()).any(|w| w == dk.as_slice()),
            "a data key's plaintext is not in the state file"
        );
        assert!(
            !at_rest.windows(tag_key.len()).any(|w| w == tag_key),
            "the name-tag MAC key is derived on demand and stored nowhere"
        );
    }

    #[test]
    fn rotating_a_purged_space_cites_its_purge_record() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let purged = ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        let purge_seq = purged.space_key.evidence.logged().unwrap().record.seq;

        let error = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap_err();
        assert!(
            matches!(error, KeystoreError::SpaceKeyDestroyed { key_id, seq }
                if key_id == KeyId::space_key(NS, SPACE) && seq == purge_seq),
            "{error}"
        );
    }

    #[test]
    fn purging_a_space_destroys_its_staged_generation_too() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let staged = ks.stage_space_key_rotation(&f.ring, NS, SPACE).unwrap();
        let staged_tag = *ks
            .rotation_tag_keys(&f.ring, NS, SPACE, staged.rotation, 2)
            .unwrap()
            .new
            .as_bytes();
        ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        assert_eq!(ks.staged_space_key_rotation(NS, SPACE), None);
        assert!(matches!(
            ks.complete_space_key_rotation(&f.ring, NS, SPACE, staged.rotation, 2),
            Err(KeystoreError::SpaceKeyDestroyed { .. })
        ));
        drop(ks);
        let at_rest = f.state_bytes();
        assert!(!at_rest.windows(staged_tag.len()).any(|w| w == staged_tag));
        assert_eq!(f.open().unwrap().staged_space_key_rotation(NS, SPACE), None);
    }

    #[test]
    fn unwrapping_a_purged_generation_payload_cites_its_purge_record() {
        let f = Fixture::new();
        let mut ks =
            Keystore::create_generation(&f.path(), Arc::clone(&f.replica), f.verifier()).unwrap();
        let names = GenerationKeyNames::new(
            "00000000-0000-0000-0000-000000000001",
            "space/00000000-0000-0000-0000-000000000002/00000000-0000-0000-0000-000000000003",
        )
        .unwrap();
        let proof = ks.mint_generation_root(&f.ring, &names).unwrap();
        ks.admit_generation_payload(&f.ring, &names, proof.binding(), None)
            .unwrap();
        let purged = ks
            .destroy_space_key(&f.signer, names.namespace(), names.space(), T0)
            .unwrap();
        let purge_seq = purged.space_key.evidence.logged().unwrap().record.seq;

        let error = ks
            .unwrap_generation_payload(&f.ring, &names, proof.binding(), None)
            .unwrap_err();
        assert!(
            matches!(error, KeystoreError::SpaceKeyDestroyed { key_id, seq }
                if key_id == proof.key_id() && seq == purge_seq),
            "{error}"
        );
    }

    #[test]
    fn destroying_a_space_key_makes_every_key_in_it_unopenable_and_every_tag_incomputable() {
        // A space or namespace purge destroys the space key first: no tag is
        // computable, no subject data key unwraps, and no backup of the
        // space's directories decrypts.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let (other, _) = f.add_subject(&mut ks, SPACE, "subject-8");
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            id,
            wrapping,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();
        let (elsewhere, elsewhere_dk) = f.add_subject(&mut ks, "staging", "subject-7");

        let purged = ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        assert_eq!(purged.space_key.key_id, KeyId::space_key(NS, SPACE));
        assert!(purged.space_key.key_was_live);
        assert_eq!(
            purged.keys_orphaned, 3,
            "both subject data keys and the row-key wrapping beneath one of them"
        );

        // Recorded and replicated before the key died, like any destruction.
        let replicated = f.replica.read_from(1).unwrap();
        assert_eq!(
            replicated,
            vec![purged.space_key.evidence.logged().unwrap()]
        );
        f.verifier().verify(&replicated[0]).unwrap();

        for dead in [id, other, wrapping] {
            assert!(
                matches!(
                    ks.unwrap_data_key(&f.ring, NS, dead),
                    Err(KeystoreError::KeyDestroyed { seq: 1, .. })
                ),
                "every key in a purged space must answer with the record that destroyed it"
            );
        }
        assert!(
            matches!(
                ks.name_tag_mac_key(&f.ring, NS, SPACE),
                Err(KeystoreError::SpaceKeyDestroyed { seq: 1, .. })
            ),
            "no name tag in a purged space is computable"
        );
        assert!(!ks.holds_space_key(NS, SPACE));
        assert!(
            matches!(
                ks.mint_space_key(&f.ring, NS, SPACE),
                Err(KeystoreError::SpaceKeyDestroyed { .. })
            ),
            "a purged space is not re-minted in its own slot"
        );

        // One space, not the namespace: the other space still reads.
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, elsewhere)
                .unwrap()
                .as_slice(),
            elsewhere_dk.as_slice()
        );
        ks.name_tag_mac_key(&f.ring, NS, "staging").unwrap();

        drop(ks);
        let reopened = f.open().unwrap();
        assert!(
            matches!(
                reopened.unwrap_data_key(&f.ring, NS, id),
                Err(KeystoreError::KeyDestroyed { seq: 1, .. })
            ),
            "the purge is a record, so a restart does not resurrect the space"
        );
    }

    #[test]
    fn a_name_tag_key_is_one_per_space_and_survives_a_restart() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();

        let here = ks
            .name_tag_mac_key(&f.ring, NS, SPACE)
            .unwrap()
            .mac(TAG_PREIMAGE);
        assert_ne!(
            here,
            ks.name_tag_mac_key(&f.ring, NS, "staging")
                .unwrap()
                .mac(TAG_PREIMAGE),
            "a tag is comparable within one space and across no two"
        );
        assert!(matches!(
            ks.name_tag_mac_key(&f.ring, NS, "never-minted"),
            Err(KeystoreError::UnknownSpaceKey { .. })
        ));

        drop(ks);
        assert_eq!(
            f.open()
                .unwrap()
                .name_tag_mac_key(&f.ring, NS, SPACE)
                .unwrap()
                .mac(TAG_PREIMAGE),
            here,
            "a tag written in one transaction is matched by one computed in the next"
        );
    }

    #[test]
    fn a_data_key_left_behind_by_a_rotation_names_the_generation_it_needs() {
        // A rewrap that missed a slot is reported as the stale wrapping it
        // is, not as a corrupt ciphertext, because the repair is to rewrap.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        let stale = ks.state.wrapped[&id].clone();
        rotate(&mut ks, &f);
        ks.state.wrapped.insert(id, stale);
        assert!(matches!(
            ks.unwrap_data_key(&f.ring, NS, id),
            Err(KeystoreError::StaleWrapping {
                wrapped_at: 1,
                current: 2,
                ..
            })
        ));
    }

    #[test]
    fn a_keystore_ahead_of_an_empty_log_has_diverged() {
        // A keystore that applied destructions no log carries is not "ahead"
        // in a way the open rule permits: its evidence is gone.
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();
        ks.destroy_data_key(&f.signer, id, T0).unwrap();
        drop(ks);

        let empty = Arc::new(MemoryReplica::new());
        assert!(matches!(
            Keystore::open(&f.path(), empty, f.verifier()),
            Err(KeystoreError::Diverged { seq: 1, .. })
        ));
    }

    #[test]
    fn a_second_writer_appending_to_the_log_refuses_the_erasure_rather_than_forking_it() {
        let f = Fixture::new();
        let (mut ks, id, _) = f.with_one_key();

        // Another engine destroys a different key against the same log.
        let other = f.signer.sign(&DestructionRecord {
            seq: 1,
            prev: GENESIS,
            key_id: KeyId::subject_data_key(NS, "prod", "elsewhere"),
            recorded_at_unix_ms: T0,
        });
        f.replica.append(&other).unwrap();

        match ks.destroy_data_key(&f.signer, id, T0 + 1) {
            Err(KeystoreError::BehindDestructionLog {
                anchored_head: 1, ..
            }) => {}
            other => panic!("a keystore behind the log must not extend it: {other:?}"),
        }
        assert_eq!(f.replica.len(), 1);
    }

    #[test]
    fn an_erasure_enumerates_a_subjects_row_key_wrappings_without_being_told_the_ids() {
        // Erasure phase 1 must destroy every row-key wrapping a subject
        // holds. It names the subject, which it has from ns.meta; the
        // keystore names the slots. Nothing here recomputes a row id, which
        // is the point: a row the caller has forgotten is a wrapping that
        // would otherwise survive the erasure.
        let f = Fixture::new();
        let (mut ks, dk_id, _) = f.with_one_key();
        let (other_dk, _) = f.add_subject(&mut ks, SPACE, "subject-8");

        let mine: Vec<KeyId> = ["row-42", "row-43", "row-44"]
            .iter()
            .map(|row| {
                let id = KeyId::row_key_wrapping(NS, SPACE, "subject-7", row);
                ks.wrap_row_key(
                    &f.ring,
                    NS,
                    dk_id,
                    id,
                    generate_data_key().unwrap().as_ref(),
                )
                .unwrap();
                id
            })
            .collect();
        // The same shared row, wrapped for the other listed subject: its own
        // slot beneath its own data key, and not this subject's to destroy.
        let theirs = KeyId::row_key_wrapping(NS, SPACE, "subject-8", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            other_dk,
            theirs,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();

        let mut found = ks.wrappings_beneath(dk_id);
        found.sort_unstable();
        let mut expected = mine.clone();
        expected.sort_unstable();
        assert_eq!(
            found, expected,
            "the parent pointer is the per-subject index: level 4 hangs each \
             wrapping from the data key of the subject that holds it"
        );
        assert_eq!(
            ks.wrappings_beneath(other_dk),
            vec![theirs],
            "and one subject's enumeration does not reach another's wrapping of the same row"
        );

        // Phase 1's order: the data key dies first, and the enumeration still
        // answers afterwards, because the pointer sits on the child. A run
        // interrupted here resumes and still finds every wrapping.
        ks.destroy_data_key(&f.signer, dk_id, T0).unwrap();
        let mut after = ks.wrappings_beneath(dk_id);
        after.sort_unstable();
        assert_eq!(
            after, expected,
            "a destroyed data key still enumerates the wrappings that hung from it"
        );

        for (i, slot) in after.iter().enumerate() {
            ks.destroy_data_key(&f.signer, *slot, T0 + 1 + i as u64)
                .unwrap();
        }
        assert!(
            ks.wrappings_beneath(dk_id).is_empty(),
            "the erasure reached every one of them"
        );
        for slot in &mine {
            assert!(
                ks.tombstone(*slot).is_some(),
                "and each has a destruction record of its own, so none is orphaned"
            );
        }
        assert!(
            ks.holds_data_key(theirs),
            "the other subject's wrapping of the shared row is untouched"
        );
    }

    #[test]
    fn a_purge_enumerates_every_key_in_the_space_at_any_depth() {
        // What a purge reports orphaned and what a collection removes: the
        // whole subtree, not only the space key's direct children.
        let f = Fixture::new();
        let (mut ks, dk_id, _) = f.with_one_key();
        let (other_dk, _) = f.add_subject(&mut ks, SPACE, "subject-8");
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            dk_id,
            wrapping,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();
        let (elsewhere, _) = f.add_subject(&mut ks, "staging", "subject-7");

        let mut here = ks.keys_rooted_in_space(NS, SPACE);
        here.sort_unstable();
        let mut expected = vec![dk_id, other_dk, wrapping];
        expected.sort_unstable();
        assert_eq!(
            here, expected,
            "both data keys and the wrapping beneath one"
        );
        assert_eq!(ks.keys_rooted_in_space(NS, "staging"), vec![elsewhere]);

        let purged = ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        assert_eq!(purged.keys_orphaned, 3);
        let mut after = ks.keys_rooted_in_space(NS, SPACE);
        after.sort_unstable();
        assert_eq!(
            after, expected,
            "the space key's destruction removes its own slot and no child's"
        );
    }

    /// A certifier that records the scope it was asked about, so a test can
    /// assert the keystore asks about the space it is collecting.
    #[derive(Debug, Default)]
    struct Asked(std::cell::RefCell<Vec<(String, String)>>);

    impl PurgeReleased for Asked {
        fn released(&self, namespace: &str, space: &str) -> Result<(), PurgeIncomplete> {
            self.0
                .borrow_mut()
                .push((namespace.to_string(), space.to_string()));
            Ok(())
        }
    }

    #[test]
    fn a_dead_slot_cites_the_record_that_destroyed_the_space_until_the_purge_is_complete() {
        // The citation property and its one condition. While anything can
        // still name a key beneath a purged space, every dead slot answers
        // with the record that destroyed the space — never with a missing
        // key — and a caller that cannot certify the purge complete gets a
        // refusal that leaves every slot and every citation in place.
        let f = Fixture::new();
        let (mut ks, dk_id, _) = f.with_one_key();
        let (other_dk, _) = f.add_subject(&mut ks, SPACE, "subject-8");
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            dk_id,
            wrapping,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();
        ks.mint_space_key(&f.ring, NS, "staging").unwrap();
        let (elsewhere, elsewhere_dk) = f.add_subject(&mut ks, "staging", "subject-7");
        let space_key = KeyId::space_key(NS, SPACE);

        // A live space is never collected: doing so would delete keys that
        // still unwrap.
        assert!(matches!(
            ks.collect_purged_space(NS, SPACE, &SpaceStorageReleased),
            Err(KeystoreError::SpaceKeyLive { key_id }) if key_id == space_key
        ));

        let purged = ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        let seq = purged.space_key.evidence.logged().unwrap().record.seq;
        let dead = [dk_id, other_dk, wrapping];

        // Refused: the slots stay, and so does the citation.
        let refusal = ks
            .collect_purged_space(NS, SPACE, &RefuseCollection)
            .unwrap_err();
        assert!(
            matches!(&refusal, KeystoreError::CollectionRefused { key_id, .. } if *key_id == space_key),
            "{refusal}"
        );
        assert_eq!(ks.wrapped_count(), 4, "nothing was dropped");
        for slot in dead {
            assert!(
                matches!(
                    ks.unwrap_data_key(&f.ring, NS, slot),
                    Err(KeystoreError::KeyDestroyed { key_id, seq: s })
                        if key_id == space_key && s == seq
                ),
                "a dead slot cites the space key's record, not a missing key"
            );
        }

        // Certified complete: the slots go, and the keystore asks about the
        // space it is collecting rather than about any other.
        let asked = Asked::default();
        let collected = ks.collect_purged_space(NS, SPACE, &asked).unwrap();
        assert_eq!(
            asked.0.into_inner(),
            vec![(NS.to_string(), SPACE.to_string())]
        );
        assert_eq!(
            (
                collected.space_key,
                collected.destroyed_by_seq,
                collected.slots_collected
            ),
            (space_key, seq, 3)
        );
        assert_eq!(
            ks.wrapped_count(),
            1,
            "only the other space's data key is left"
        );

        // The purge is still provable with no slot beneath it: the tombstone
        // and the replicated record are not collected, and the space key's id
        // is still refused.
        let tombstone = *ks.tombstone(space_key).expect("the tombstone survives");
        assert_eq!(tombstone.seq, seq);
        assert_eq!(
            tombstone.record_hash,
            purged.space_key.evidence.logged().unwrap().hash()
        );
        assert_eq!(
            f.replica.read_from(1).unwrap(),
            vec![purged.space_key.evidence.logged().unwrap()]
        );
        assert!(matches!(
            ks.mint_space_key(&f.ring, NS, SPACE),
            Err(KeystoreError::SpaceKeyDestroyed { seq: s, .. }) if s == seq
        ));

        // Nothing can name a collected slot any more, so unknown is the true
        // answer rather than a lost citation.
        for slot in dead {
            assert!(matches!(
                ks.unwrap_data_key(&f.ring, NS, slot),
                Err(KeystoreError::UnknownDataKey { key_id }) if key_id == slot
            ));
            assert!(!ks.holds_data_key(slot));
        }

        // Collecting one space reaches no other.
        assert_eq!(
            ks.unwrap_data_key(&f.ring, NS, elsewhere)
                .unwrap()
                .as_slice(),
            elsewhere_dk.as_slice()
        );
        ks.name_tag_mac_key(&f.ring, NS, "staging").unwrap();

        // Durable, and the collection resurrects nothing on reopen.
        drop(ks);
        let reopened = f.open().unwrap();
        assert_eq!(reopened.wrapped_count(), 1);
        assert_eq!(reopened.destroyed_count(), 1);
        assert_eq!(reopened.tombstone(space_key).unwrap().seq, seq);
    }

    #[test]
    fn a_space_that_never_had_a_key_is_not_a_collectable_purge() {
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let never = KeyId::space_key(NS, "never-existed");
        assert!(matches!(
            ks.collect_purged_space(NS, "never-existed", &SpaceStorageReleased),
            Err(KeystoreError::UnknownSpaceKey { key_id }) if key_id == never
        ));
    }

    #[test]
    fn collecting_twice_is_indistinguishable_from_collecting_once() {
        // A purge whose slots are already gone collects none and still
        // reports the record, so a retried collection is safe.
        let f = Fixture::new();
        let (mut ks, _, _) = f.with_one_key();
        let purged = ks.destroy_space_key(&f.signer, NS, SPACE, T0).unwrap();
        let first = ks
            .collect_purged_space(NS, SPACE, &SpaceStorageReleased)
            .unwrap();
        assert_eq!(first.slots_collected, 1);
        let second = ks
            .collect_purged_space(NS, SPACE, &SpaceStorageReleased)
            .unwrap();
        assert_eq!(second.slots_collected, 0);
        assert_eq!(
            second.destroyed_by_seq,
            purged.space_key.evidence.logged().unwrap().record.seq
        );
        assert_eq!(second.space_key, first.space_key);
    }

    #[test]
    fn a_subject_erasure_leaves_no_slot_for_a_collection_to_find() {
        // Why collection takes a purged space and nothing else: a subject
        // erasure records every key it destroys, so each slot it touches
        // leaves a tombstone of its own and no residue. The only operation
        // that orphans a slot is the one that records a single key for a
        // whole subtree.
        let f = Fixture::new();
        let (mut ks, dk_id, _) = f.with_one_key();
        let wrapping = KeyId::row_key_wrapping(NS, SPACE, "subject-7", "row-42");
        ks.wrap_row_key(
            &f.ring,
            NS,
            dk_id,
            wrapping,
            generate_data_key().unwrap().as_ref(),
        )
        .unwrap();

        let mut to_destroy = vec![dk_id];
        to_destroy.extend(ks.wrappings_beneath(dk_id));
        for (i, slot) in to_destroy.iter().enumerate() {
            ks.destroy_data_key(&f.signer, *slot, T0 + i as u64)
                .unwrap();
        }

        assert_eq!(
            ks.wrapped_count(),
            0,
            "the erasure left no slot behind in the space"
        );
        assert_eq!(ks.destroyed_count(), 2, "and a record for each key it took");
        assert!(
            ks.keys_rooted_in_space(NS, SPACE).is_empty(),
            "so there is nothing for a collection to do, and the space key is still live"
        );
        assert!(ks.holds_space_key(NS, SPACE));
    }

    #[test]
    fn the_keystore_debug_carries_no_key_material() {
        let f = Fixture::new();
        let (ks, _, dk) = f.with_one_key();
        let rendered = format!("{ks:?}");
        assert!(!rendered.contains(&hex(&dk)), "{rendered}");
        assert!(rendered.contains("wrapped: 1"), "{rendered}");
    }
}
