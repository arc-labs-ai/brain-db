//! The entity layer's key source: the keystore, read at space scope.
//!
//! ```text
//! SPACE KEY      one per (namespace, space), in the keystore
//!  ▼ derives                 ▼ wraps
//! NAME-TAG MAC   SUBJECT DK  one per subject, 256-bit stored random
//!                 ▼ wraps
//!                ROW KEY     a shared row's key, wrapped per subject
//! ```
//!
//! One handle per `(namespace, space)`, because a name tag is keyed at
//! space level and comparable across no two spaces. Everything it
//! answers comes from the keystore:
//!
//! - a **name tag** is MAC'd under the space key's name-tag subkey, so
//!   destroying the space key makes every tag in the space incomputable
//!   at once — which is what a purge relies on;
//! - a **mention** is sealed under the writing subject's data key,
//!   unwrapped from the keystore for the moment the seal takes;
//! - a **row key** is a shared row's own key, wrapped once per listed
//!   subject, so destroying the last wrapping destroys the row key.
//!
//! A space with no key computes no tag and wraps no data key. That is a
//! refusal ([`MentionKeyError::NoSpaceKey`]), never a default: a name tag
//! is only an index key for as long as every write in the space computes
//! the same one, so a handle that invented a key would mint entities no
//! later write can find.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use brain_crypto::{
    generate_data_key, Destroyed, KeyId, KeyRing, Keystore, KeystoreError, LogSigner, Purged,
    Rotated, SealedSecret, TagReindex, WriteOnceReplica,
};
use parking_lot::RwLock;
use zeroize::Zeroizing;

use crate::row_aad::RowBinding;
use crate::tables::entity_mention::{
    name_tag_with, subject_keyed_digest_with, MentionKeyError, NameTag, NameTagKey, RowAad,
    SubjectDataKeys, SubjectId, SubjectKeyState, KEY_LEN, SUBJECT_DIGEST_LEN,
};
use brain_core::EntityTypeId;

/// The key source the entity graph reads, backed by the keystore.
///
/// Bound to one `(namespace, space)`: the keystore names a space by the
/// strings it was minted under, and this handle carries them so a call
/// site passes neither.
///
/// The keystore is behind a lock because minting, rotating and destroying
/// take `&mut` while the key source is shared as
/// `Arc<dyn EntityKeys + Send + Sync>`. A reindexer handed to
/// [`KeystoreEntityKeys::rotate_space_key`] must not read this handle —
/// it opens the mentions through a [`SubjectKeySnapshot`] instead.
pub struct KeystoreEntityKeys<R: WriteOnceReplica> {
    namespace: String,
    space: String,
    ring: KeyRing,
    keystore: RwLock<Keystore<R>>,
}

/// Prints shape only. A `Debug` that rendered the ring or the keystore
/// would put key material in any log line that formats the handle.
impl<R: WriteOnceReplica> std::fmt::Debug for KeystoreEntityKeys<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeystoreEntityKeys")
            .field("namespace", &self.namespace)
            .field("space", &self.space)
            .field("holds_space_key", &self.holds_space_key())
            .finish()
    }
}

impl<R: WriteOnceReplica> KeystoreEntityKeys<R> {
    /// Bind a keystore to one `(namespace, space)`.
    ///
    /// `namespace` and `space` are the keystore's own names for the
    /// space — the strings its key ids are derived from — and must be the
    /// ones the space key was minted under, or every lookup answers
    /// `UnknownSpaceKey`.
    pub fn new(
        keystore: Keystore<R>,
        ring: KeyRing,
        namespace: impl Into<String>,
        space: impl Into<String>,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            space: space.into(),
            ring,
            keystore: RwLock::new(keystore),
        }
    }

    /// The space this handle keys.
    #[must_use]
    pub fn scope_names(&self) -> (&str, &str) {
        (&self.namespace, &self.space)
    }

    /// Mint this space's key — once, at space creation, before anything
    /// is written in it.
    ///
    /// Nothing in the space works before this call: no tag is computable
    /// and a data key cannot wrap, because there is no key to wrap it
    /// under.
    ///
    /// # Errors
    /// [`KeystoreError::SpaceKeyExists`] when the space already has one —
    /// a second key for a live space would orphan every payload in it, so
    /// a new key is a rotation; [`KeystoreError::SpaceKeyDestroyed`] when
    /// the space was purged.
    pub fn mint_space_key(&self) -> Result<KeyId, KeystoreError> {
        self.keystore
            .write()
            .mint_space_key(&self.ring, &self.namespace, &self.space)
    }

    /// Whether this space has a live key.
    #[must_use]
    pub fn holds_space_key(&self) -> bool {
        self.keystore
            .read()
            .holds_space_key(&self.namespace, &self.space)
    }

    /// Whether the bound space's key has been destroyed.
    #[must_use]
    pub fn space_key_retired(&self) -> bool {
        self.keystore
            .read()
            .tombstone(KeyId::space_key(&self.namespace, &self.space))
            .is_some()
    }

    /// Which rotation of its key this space is on, or `None` if it has
    /// none.
    #[must_use]
    pub fn space_key_generation(&self) -> Option<u32> {
        self.keystore
            .read()
            .space_key_generation(&self.namespace, &self.space)
    }

    /// This subject's data-key id — what a destruction record and a
    /// receipt name.
    #[must_use]
    pub fn subject_key_id(&self, subject: SubjectId) -> KeyId {
        KeyId::subject_data_key(&self.namespace, &self.space, &subject_name(subject))
    }

    /// Mint a subject's data key: 256-bit stored random, wrapped under
    /// this space's key.
    ///
    /// Stored random rather than derived, because a derived key is
    /// recomputable and a recomputable key cannot be destroyed.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownSpaceKey`] when the space has no key yet;
    /// [`KeystoreError::SpaceKeyDestroyed`] after a purge;
    /// [`KeystoreError::AlreadyWrapped`] when the subject already has
    /// one; [`KeystoreError::KeyDestroyed`] when that subject was erased —
    /// an erased subject is never re-created in its own slot.
    pub fn mint_subject(&self, subject: SubjectId) -> Result<KeyId, KeystoreError> {
        let key_id = self.subject_key_id(subject);
        let dk = generate_data_key()?;
        self.keystore.write().wrap_data_key(
            &self.ring,
            &self.namespace,
            &self.space,
            key_id,
            dk.as_ref(),
        )?;
        Ok(key_id)
    }

    /// This space's payload-key id — what a citation resolves through
    /// after a purge, and what a destruction record names.
    ///
    /// §3c records this key as a **sibling of the subject data key**, so it
    /// is wrapped under the space key exactly as one is and sits at the same
    /// level of §9a's tree. It is not a subject data key, so it has its own
    /// id space: a destruction record derived from the subject domain would
    /// read as a record about a subject's key, for a key no subject erasure
    /// can reach. No `ERASE` can address this id — an erasure names a
    /// `SubjectId` and derives its slot from those bytes — and a space purge
    /// destroys the space key above it.
    #[must_use]
    pub fn space_payload_key_id(&self) -> KeyId {
        KeyId::space_payload_key(&self.namespace, &self.space)
    }

    /// Mint this space's payload key: 256-bit stored random, wrapped
    /// under the space key.
    ///
    /// Stored random for the same reason a subject data key is: a derived
    /// key is recomputable and a recomputable key cannot be destroyed.
    /// Wrapped under the **space** key, not under any subject's, which is
    /// precisely what it buys and what it does not — a space purge
    /// destroys the parent and the payload dies with the space, while no
    /// subject erasure reaches it.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownSpaceKey`] when the space has no key yet;
    /// [`KeystoreError::SpaceKeyDestroyed`] after a purge;
    /// [`KeystoreError::AlreadyWrapped`] when the space already has one —
    /// a second payload key would orphan every unattributed payload in
    /// the space.
    pub fn mint_space_payload_key(&self) -> Result<KeyId, KeystoreError> {
        let key_id = self.space_payload_key_id();
        let dk = generate_data_key()?;
        self.keystore.write().wrap_data_key(
            &self.ring,
            &self.namespace,
            &self.space,
            key_id,
            dk.as_ref(),
        )?;
        Ok(key_id)
    }

    /// A ring over this space's payload key, for the moment a seal takes.
    fn space_payload_ring(&self) -> Result<KeyRing, MentionKeyError> {
        let dk = self
            .keystore
            .read()
            .unwrap_data_key(&self.ring, &self.namespace, self.space_payload_key_id())
            .map_err(|_| MentionKeyError::NoSpaceKey)?;
        Ok(KeyRing::new(0, dk.as_ref())?)
    }

    /// Destroy a subject's whole key subtree — the key half of erasure
    /// phase 1.
    ///
    /// Two levels die here, in this order, each with its own signed and
    /// replicated record: the subject's **data key**, and then **every
    /// row-key wrapping** that subject holds. A shared row whose last
    /// wrapping dies loses its row key with it, so the row becomes
    /// unrecoverable everywhere its ciphertext exists.
    ///
    /// The order is the one §9a names, and it is safe because the parent
    /// pointer sits on the child: a run interrupted after the data key
    /// died resumes and still finds every wrapping beneath it. Destroying
    /// the wrappings first would be the unresumable order, because the
    /// index they are enumerated from is the parent key.
    ///
    /// Afterwards every mention that subject contributed, live and
    /// archived, is unreadable at once — which is why there is no grace
    /// window on an erasure and why
    /// [`SubjectDataKeys::holds_subject`] answers false from this
    /// moment. Idempotent: a destruction already applied returns its
    /// existing record and appends no second one.
    ///
    /// # Errors
    /// As [`Keystore::destroy_data_key`]. An append that cannot be
    /// confirmed refuses the erasure, and the keys that are already
    /// destroyed stay destroyed — a resumed run finishes the rest.
    pub fn destroy_subject(
        &self,
        signer: &LogSigner,
        subject: SubjectId,
        now_unix_ms: u64,
    ) -> Result<SubjectDestruction, KeystoreError> {
        let key_id = self.subject_key_id(subject);
        let mut ks = self.keystore.write();
        let data_key = ks.destroy_data_key(signer, key_id, now_unix_ms)?;
        let wrappings = ks.wrappings_beneath(key_id);
        let mut row_keys = Vec::with_capacity(wrappings.len());
        for wrapping in wrappings {
            row_keys.push(ks.destroy_data_key(signer, wrapping, now_unix_ms)?);
        }
        Ok(SubjectDestruction { data_key, row_keys })
    }

    /// Every key id this subject's destruction must reach that is still
    /// wrapped: nothing when the subtree is gone, the remainder when a
    /// run was interrupted part-way through it.
    ///
    /// The resumability predicate, and it answers after the parent is
    /// destroyed because the pointer sits on the child.
    #[must_use]
    pub fn undestroyed_subject_keys(&self, subject: SubjectId) -> Vec<KeyId> {
        let key_id = self.subject_key_id(subject);
        let ks = self.keystore.read();
        let mut out = Vec::new();
        if ks.holds_data_key(key_id) {
            out.push(key_id);
        }
        out.extend(
            ks.wrappings_beneath(key_id)
                .into_iter()
                .filter(|id| ks.tombstone(*id).is_none()),
        );
        out
    }

    /// Destroy this space's key — the first step of a space or namespace
    /// purge.
    ///
    /// Afterwards no tag in the space is computable and no subject data
    /// key in it unwraps, which is why this precedes releasing the
    /// space's directories: a purge that only unlinked rows would leave
    /// every backup of them decryptable.
    ///
    /// # Errors
    /// As [`Keystore::destroy_space_key`].
    pub fn purge_space(
        &self,
        signer: &LogSigner,
        now_unix_ms: u64,
    ) -> Result<Purged, KeystoreError> {
        self.keystore
            .write()
            .destroy_space_key(signer, &self.namespace, &self.space, now_unix_ms)
    }

    /// Rotate this space's key, reindexing every stored name tag under
    /// the new MAC key in the same step.
    ///
    /// The rotation does not happen unless `reindex` reports the tags
    /// recomputed: a new space key is a new MAC key, so a rotation that
    /// skipped the reindex would leave every tag in the space
    /// incomputable and the uniqueness index silently void. A refusal
    /// leaves the space on its old key with every tag still valid.
    ///
    /// `reindex` must not read this handle — it holds the lock for the
    /// whole rotation. [`KeystoreEntityKeys::subject_keys`] is how a
    /// reindexer gets at the mentions instead.
    ///
    /// Which reindexer belongs here is the caller's statement about the
    /// space: [`crate::entity::reindex::EntityTagReindex`] for a space
    /// with entities, `NoEntityTags` for a space that refuses entity
    /// extraction and therefore holds no tag, and `RefuseReindex` from a
    /// caller with no route to the mentions — which refuses rather than
    /// voiding an index it cannot rebuild.
    ///
    /// # Errors
    /// [`KeystoreError::RotationRefused`] when the tags cannot be
    /// recomputed; [`KeystoreError::RotationNotDurable`] when they were
    /// recomputed and the new generation could not be written — the
    /// recovery is to run the rotation again;
    /// [`KeystoreError::UnknownSpaceKey`] and
    /// [`KeystoreError::SpaceKeyDestroyed`] as elsewhere.
    pub fn rotate_space_key(
        &self,
        reindex: &mut impl TagReindex,
    ) -> Result<Rotated, KeystoreError> {
        self.keystore
            .write()
            .rotate_space_key(&self.ring, &self.namespace, &self.space, reindex)
    }

    /// One subject's wrapping of a shared row's key.
    ///
    /// A shared row keeps its own stored-random key, wrapped once per
    /// listed subject under that subject's data key. Each wrapping is its
    /// own destroyable slot, so an erasure destroys the wrappings the
    /// erased subject holds and leaves the row for the others; destroying
    /// the last wrapping destroys the row key with it.
    ///
    /// # Errors
    /// [`KeystoreError::UnknownDataKey`] when the subject has no data
    /// key; [`KeystoreError::AlreadyWrapped`] when this subject already
    /// holds a wrapping of this row, and otherwise as
    /// [`Keystore::wrap_data_key`].
    pub fn wrap_row_key(
        &self,
        subject: SubjectId,
        row: &str,
        row_key: &[u8],
    ) -> Result<KeyId, KeystoreError> {
        let key_id = self.row_key_id(subject, row);
        self.keystore.write().wrap_row_key(
            &self.ring,
            &self.namespace,
            self.subject_key_id(subject),
            key_id,
            row_key,
        )?;
        Ok(key_id)
    }

    /// Unwrap a shared row's key through one subject's wrapping.
    ///
    /// # Errors
    /// [`KeystoreError::KeyDestroyed`] naming the record that destroyed
    /// the wrapping, [`KeystoreError::SpaceKeyDestroyed`] after a purge,
    /// [`KeystoreError::UnknownDataKey`] when this subject holds no
    /// wrapping of this row.
    pub fn row_key(
        &self,
        subject: SubjectId,
        row: &str,
    ) -> Result<Zeroizing<Vec<u8>>, KeystoreError> {
        self.keystore.read().unwrap_data_key(
            &self.ring,
            &self.namespace,
            self.row_key_id(subject, row),
        )
    }

    /// Whether this subject's wrapping of `row` can still be unwrapped.
    /// No crypto, so it is a predicate and not an attempt.
    #[must_use]
    pub fn holds_row_key(&self, subject: SubjectId, row: &str) -> bool {
        self.keystore
            .read()
            .holds_data_key(self.row_key_id(subject, row))
    }

    /// This subject's wrapping-slot id for `row`.
    #[must_use]
    pub fn row_key_id(&self, subject: SubjectId, row: &str) -> KeyId {
        KeyId::row_key_wrapping(&self.namespace, &self.space, &subject_name(subject), row)
    }

    /// The data keys of `subjects`, unwrapped into a snapshot a reindexer
    /// can open mentions with while the keystore is held for a rotation.
    ///
    /// Sound because a rotation rewraps a subject data key without
    /// changing its material: a snapshot taken before one opens exactly
    /// the mentions the rotation must re-derive the tags from. A subject
    /// whose key is destroyed is left out, so its mentions stay
    /// unreadable through the snapshot too.
    ///
    /// # Errors
    /// [`KeystoreError::Crypto`] when a slot does not open under this
    /// ring, and the storage errors of an unwrap.
    pub fn subject_keys(
        &self,
        subjects: impl IntoIterator<Item = SubjectId>,
    ) -> Result<SubjectKeySnapshot, KeystoreError> {
        let ks = self.keystore.read();
        let mut dks = BTreeMap::new();
        for subject in subjects {
            let key_id = self.subject_key_id(subject);
            if !ks.holds_data_key(key_id) {
                continue;
            }
            let dk = ks.unwrap_data_key(&self.ring, &self.namespace, key_id)?;
            let material: [u8; KEY_LEN] = dk
                .as_slice()
                .try_into()
                .map_err(|_| KeystoreError::InvalidDataKey)?;
            dks.insert(subject.to_bytes(), Zeroizing::new(material));
        }
        Ok(SubjectKeySnapshot { dks })
    }

    /// A ring over one subject's data key, for the moment a seal takes.
    fn subject_ring(&self, subject: SubjectId) -> Result<KeyRing, MentionKeyError> {
        let key_id = self.subject_key_id(subject);
        let dk = self
            .keystore
            .read()
            .unwrap_data_key(&self.ring, &self.namespace, key_id)
            .map_err(|_| MentionKeyError::NoSubjectKey)?;
        Ok(KeyRing::new(0, dk.as_ref())?)
    }

    /// One subject's data-key material, for a **keyed digest** rather than a
    /// seal.
    ///
    /// A digest is an index key, so it is deterministic and cannot go through
    /// a `KeyRing`, whose every seal carries a fresh nonce. The material
    /// leaves the keystore for the length of one MAC and is zeroed on drop.
    fn subject_dk_material(
        &self,
        subject: SubjectId,
    ) -> Result<Zeroizing<[u8; KEY_LEN]>, MentionKeyError> {
        let key_id = self.subject_key_id(subject);
        let dk = self
            .keystore
            .read()
            .unwrap_data_key(&self.ring, &self.namespace, key_id)
            .map_err(|_| MentionKeyError::NoSubjectKey)?;
        let material: [u8; KEY_LEN] = dk
            .as_slice()
            .try_into()
            .map_err(|_| MentionKeyError::NoSubjectKey)?;
        Ok(Zeroizing::new(material))
    }
}

impl<R: WriteOnceReplica> NameTagKey for KeystoreEntityKeys<R> {
    fn name_tag(
        &self,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        let mac = self
            .keystore
            .read()
            .name_tag_mac_key(&self.ring, &self.namespace, &self.space)
            .map_err(|_| MentionKeyError::NoSpaceKey)?;
        Ok(name_tag_with(mac.as_bytes(), entity_type, normalized_name))
    }
}

/// What one subject's erasure destroyed, and the evidence a receipt
/// cites for it.
///
/// One record per key (§9b's proof step 1), so an erasure spanning a
/// data key and three row-key wrappings is a **run** of four records,
/// each independently confirmed and independently replayable. The
/// receipt quotes their identifiers; the records themselves are the
/// proof, and they live in the replica rather than here.
#[derive(Debug, Clone)]
pub struct SubjectDestruction {
    /// The subject's data key. Destroyed first, and the reason there is
    /// no grace window on an erasure.
    pub data_key: Destroyed,
    /// Every row-key wrapping the subject held, destroyed after it. A
    /// shared row whose last wrapping is in this list loses its row key,
    /// and the row goes with it.
    pub row_keys: Vec<Destroyed>,
}

impl SubjectDestruction {
    /// Every destroyed key's identifier, in destruction order — what the
    /// receipt names and what a tenant verifies against the replica.
    #[must_use]
    pub fn key_ids(&self) -> Vec<KeyId> {
        let mut out = Vec::with_capacity(1 + self.row_keys.len());
        out.push(self.data_key.key_id);
        out.extend(self.row_keys.iter().map(|d| d.key_id));
        out
    }

    /// How many of the destroyed keys were still live. Zero means the
    /// whole subtree was already destroyed, which is a resumed run
    /// finding its own work done and not a failure.
    #[must_use]
    pub fn keys_destroyed(&self) -> usize {
        usize::from(self.data_key.key_was_live)
            + self.row_keys.iter().filter(|d| d.key_was_live).count()
    }
}

impl<R: WriteOnceReplica> SubjectDataKeys for KeystoreEntityKeys<R> {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.keystore
            .read()
            .holds_data_key(self.subject_key_id(subject))
    }

    /// Read off the keystore's durable tombstones, so `Erased` means a
    /// destruction record exists and this handle can name it. A space
    /// purge destroys the space key and leaves every subject slot
    /// wrapped under it, which `holds_data_key` reports as unopenable
    /// and this reports as `Unknown`: a purge is not a run of subject
    /// erasures and phase 1 must not treat it as one.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        let key_id = self.subject_key_id(subject);
        let ks = self.keystore.read();
        if ks.tombstone(key_id).is_some() {
            SubjectKeyState::Erased
        } else if ks.holds_data_key(key_id) {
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
        Ok(self.subject_ring(subject)?.seal(plaintext, aad.binding())?)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        Ok(self.subject_ring(subject)?.open(sealed, aad.binding())?)
    }

    /// Under the subject's own data key, so a destroyed key makes every
    /// digest that indexed its payloads incomputable — which is what stops a
    /// digest outliving the content it names and becoming a membership
    /// oracle for it.
    ///
    /// `aad` is unused here: this handle is already bound to one
    /// `(namespace, space)`, and the binding's namespace is read only by a
    /// source that routes between several.
    fn subject_keyed_digest(
        &self,
        subject: SubjectId,
        _aad: &RowAad,
        domain: &str,
        preimage: &[u8],
    ) -> Result<[u8; SUBJECT_DIGEST_LEN], MentionKeyError> {
        let material = self.subject_dk_material(subject)?;
        Ok(subject_keyed_digest_with(&material, domain, preimage))
    }

    /// Never mints, exactly as [`SubjectDataKeys::holds_subject`] never
    /// does. A purge destroys the space key this slot is wrapped under, so
    /// this answers false from that moment, and a probe that minted would
    /// make the purge's cover unobservable.
    fn holds_space_payload_key(&self) -> bool {
        self.keystore
            .read()
            .holds_data_key(self.space_payload_key_id())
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

/// Subject data keys taken out of the keystore, for the span of one
/// operation that cannot reach into it.
///
/// Constructible only by [`KeystoreEntityKeys::subject_keys`], so no
/// caller can put a key in here that the keystore did not wrap. It
/// computes no name tag — it is not an [`crate::EntityKeys`] — because a
/// tag key is held at space level and a snapshot of subject keys is not
/// a licence to compute one.
pub struct SubjectKeySnapshot {
    dks: BTreeMap<[u8; 16], Zeroizing<[u8; KEY_LEN]>>,
}

/// Prints shape only.
impl std::fmt::Debug for SubjectKeySnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubjectKeySnapshot")
            .field("subjects", &self.dks.len())
            .finish()
    }
}

impl SubjectKeySnapshot {
    /// How many subjects' keys the snapshot holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dks.len()
    }

    /// Whether the snapshot holds no key at all — a space whose every
    /// contributing subject has been erased.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dks.is_empty()
    }

    fn ring_for(&self, subject: SubjectId) -> Result<KeyRing, MentionKeyError> {
        let dk = self
            .dks
            .get(&subject.to_bytes())
            .ok_or(MentionKeyError::NoSubjectKey)?;
        Ok(KeyRing::new(0, dk.as_ref())?)
    }
}

impl SubjectDataKeys for SubjectKeySnapshot {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.dks.contains_key(&subject.to_bytes())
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

    /// From the snapshotted material, so an operation running without the
    /// keystore computes the same digest the keystore-backed source does —
    /// and computes none at all for a subject the snapshot does not hold.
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

    /// A snapshot of **subject** keys holds no space-level key, and
    /// refuses rather than reaching for one: it exists for a rotation's
    /// reindex, which re-derives name tags from mentions and touches no
    /// unattributed payload. A snapshot that could seal one would be a
    /// licence the rotation never asked for.
    fn holds_space_payload_key(&self) -> bool {
        false
    }

    fn seal_space_payload(
        &self,
        _aad: &RowAad,
        _plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        Err(MentionKeyError::NoSpaceKey)
    }

    fn open_space_payload(
        &self,
        _aad: &RowAad,
        _sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        Err(MentionKeyError::NoSpaceKey)
    }
}

/// A subject's name in the keystore: the hex of its 16 id bytes.
///
/// The keystore names a destroyable key by the scope it belongs to, so
/// the subject's id has to render as a string — and it renders as its
/// bytes, never as anything the application supplied, so the id a
/// destruction record names is derived from the same value the mention
/// rows are keyed on.
fn subject_name(subject: SubjectId) -> String {
    let mut out = String::with_capacity(32);
    for b in subject.to_bytes() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::sync::Arc;

    use brain_core::{EntityId, MemoryId, NamespaceId};
    use brain_crypto::{
        generate_kek, LogSigner, LogVerifier, MemoryReplica, NameTagMacKey, ReindexRefused,
    };

    use super::*;
    use crate::tables::entity_mention::{
        MentionAad, MentionCitation, MentionIdentity, MentionPayload, MentionSequence,
    };
    use crate::tables::scope::RowScope;

    const NS: &str = "acme";
    const SPACE: &str = "prod";

    struct Fixture {
        dir: tempfile::TempDir,
        signer: LogSigner,
        replica: Arc<MemoryReplica>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                signer: LogSigner::generate().unwrap(),
                replica: Arc::new(MemoryReplica::new()),
            }
        }

        fn verifier(&self) -> LogVerifier {
            self.signer.verifier()
        }

        /// A handle on `space`, sharing this fixture's destruction log.
        fn keys(&self, space: &str) -> KeystoreEntityKeys<Arc<MemoryReplica>> {
            let ks = Keystore::open(
                &self.dir.path().join(format!("keystore-{space}")),
                Arc::clone(&self.replica),
                self.verifier(),
            )
            .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            KeystoreEntityKeys::new(ks, ring, NS, space)
        }

        fn minted(&self, space: &str) -> KeystoreEntityKeys<Arc<MemoryReplica>> {
            let k = self.keys(space);
            k.mint_space_key().unwrap();
            k
        }
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn subject() -> SubjectId {
        SubjectId::from_bytes([3; 16])
    }

    #[test]
    fn a_space_with_no_key_refuses_rather_than_defaulting_to_any_key() {
        // The refusal is the whole guarantee: a handle that invented a
        // key would mint entities under a tag no later write computes.
        let f = Fixture::new();
        let k = f.keys(SPACE);
        assert!(!k.holds_space_key());
        assert_eq!(
            k.name_tag(EntityTypeId::from(1), "acme corp"),
            Err(MentionKeyError::NoSpaceKey),
        );
        assert!(
            matches!(
                k.mint_subject(subject()),
                Err(KeystoreError::UnknownSpaceKey { .. })
            ),
            "a data key cannot wrap before the space it belongs to has a key"
        );
    }

    #[test]
    fn a_name_tag_comes_from_the_space_key_and_differs_across_spaces() {
        let f = Fixture::new();
        let here = f.minted(SPACE);
        let there = f.minted("staging");

        let a = here.name_tag(EntityTypeId::from(1), "acme corp").unwrap();
        assert_eq!(
            a,
            here.name_tag(EntityTypeId::from(1), "acme corp").unwrap(),
            "a tag is comparable across every subject in one space"
        );
        assert_ne!(
            a,
            there.name_tag(EntityTypeId::from(1), "acme corp").unwrap(),
            "a tag is comparable across no two spaces"
        );
        assert_ne!(
            a,
            here.name_tag(EntityTypeId::from(2), "acme corp").unwrap(),
            "the type is in the preimage"
        );
    }

    #[test]
    fn destroying_the_space_key_makes_every_tag_incomputable_and_every_dk_unopenable() {
        // What a purge relies on: one destruction, and nothing in the
        // space is readable or findable again.
        let f = Fixture::new();
        let k = f.minted(SPACE);
        k.mint_subject(subject()).unwrap();
        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            7,
            MentionSequence::FIRST,
        );
        let sealed = k
            .seal_mention(
                Some(subject()),
                &aad,
                &MentionPayload::named("Priya").encode(),
            )
            .unwrap();
        assert!(k.open_mention(Some(subject()), &aad, &sealed).is_ok());

        let purged = k.purge_space(&f.signer, 1_700_000_000_000).unwrap();
        assert!(
            purged.keys_orphaned >= 1,
            "the subject data key under it is orphaned by the same destruction"
        );
        assert_eq!(
            k.name_tag(EntityTypeId::from(1), "acme corp"),
            Err(MentionKeyError::NoSpaceKey),
        );
        assert_eq!(
            k.open_mention(Some(subject()), &aad, &sealed),
            Err(MentionKeyError::NoSubjectKey),
        );
        assert!(
            !k.holds_subject(subject()),
            "a subject data key is gone the instant the space key above it is"
        );
    }

    #[test]
    fn a_purge_leaves_every_subject_unopenable_and_none_of_them_erased() {
        // The distinction erasure phase 1 refuses on. A purge destroys
        // the space key and records no per-subject destruction, so every
        // subject beneath it is unopenable with nothing to cite — and a
        // sweep that read that as an erasure would strip the live store
        // of a whole namespace with no record justifying one row of it.
        let f = Fixture::new();
        let k = f.minted(SPACE);
        k.mint_subject(subject()).unwrap();
        assert_eq!(k.subject_key_state(subject()), SubjectKeyState::Live);

        k.purge_space(&f.signer, 1_700_000_000_000).unwrap();

        assert!(!k.holds_subject(subject()), "no key in the space unwraps");
        assert_eq!(
            k.subject_key_state(subject()),
            SubjectKeyState::Unknown,
            "unopenable is not erased",
        );
    }

    #[test]
    fn an_erased_subject_is_the_only_one_that_reads_as_erased() {
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let other = SubjectId::from_bytes([4; 16]);
        let never = SubjectId::from_bytes([9; 16]);
        k.mint_subject(subject()).unwrap();
        k.mint_subject(other).unwrap();

        k.destroy_subject(&f.signer, subject(), 1_700_000_000_000)
            .unwrap();

        assert_eq!(k.subject_key_state(subject()), SubjectKeyState::Erased);
        assert_eq!(k.subject_key_state(other), SubjectKeyState::Live);
        assert_eq!(
            k.subject_key_state(never),
            SubjectKeyState::Unknown,
            "a subject the key tree never heard of is not an erasure either",
        );
    }

    #[test]
    fn a_subject_data_key_seals_its_own_mentions_and_dies_with_its_erasure() {
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let other = SubjectId::from_bytes([4; 16]);
        k.mint_subject(subject()).unwrap();
        k.mint_subject(other).unwrap();
        assert!(k.holds_subject(subject()) && k.holds_subject(other));

        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            7,
            MentionSequence::FIRST,
        );
        let sealed = k
            .seal_mention(
                Some(subject()),
                &aad,
                &MentionPayload::named("Priya").encode(),
            )
            .unwrap();
        assert_eq!(
            k.open_mention(Some(other), &aad, &sealed),
            Err(MentionKeyError::Unreadable),
            "a mention opens under no other subject's key"
        );

        k.destroy_subject(&f.signer, subject(), 1_700_000_000_000)
            .unwrap();
        assert!(!k.holds_subject(subject()));
        assert!(k.holds_subject(other), "an erasure reaches one subject");
        assert_eq!(
            k.open_mention(Some(subject()), &aad, &sealed),
            Err(MentionKeyError::NoSubjectKey),
        );
    }

    #[test]
    fn a_mention_does_not_open_against_another_rows_associated_data() {
        // Stable spelling binds only to its immutable row identity. Citation
        // payloads have a separate domain that additionally binds the exact
        // memory, session and citation time.
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let other_subject = SubjectId::from_bytes([9; 16]);
        k.mint_subject(subject()).unwrap();
        k.mint_subject(other_subject).unwrap();
        let eid = EntityId::new();
        let aad = MentionAad::stable(scope(), eid, Some(subject()), 100, MentionSequence::FIRST);
        let sealed = k
            .seal_mention(
                Some(subject()),
                &aad,
                &MentionPayload::named("Acme Corp").encode(),
            )
            .unwrap();

        for other in [
            MentionAad::stable(
                scope(),
                EntityId::new(),
                Some(subject()),
                100,
                MentionSequence::FIRST,
            ),
            MentionAad::stable(
                scope(),
                eid,
                Some(other_subject),
                100,
                MentionSequence::FIRST,
            ),
            MentionAad::stable(scope(), eid, Some(subject()), 101, MentionSequence::FIRST),
            MentionAad::stable(
                scope(),
                eid,
                Some(subject()),
                100,
                MentionSequence::FIRST.next().unwrap(),
            ),
            MentionAad::stable(
                RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]),
                eid,
                Some(subject()),
                100,
                MentionSequence::FIRST,
            ),
        ] {
            assert_eq!(
                k.open_mention(Some(subject()), &other, &sealed),
                Err(MentionKeyError::Unreadable),
            );
        }

        let citation = MentionAad::citation(
            MentionIdentity::new(scope(), eid, 100, MentionSequence::FIRST, Some(subject())),
            MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(7), 101),
        );
        let sealed_attributes = k
            .seal_mention(Some(subject()), &citation, b"attributes")
            .unwrap();
        for other in [
            MentionAad::citation(
                MentionIdentity::new(scope(), eid, 100, MentionSequence::FIRST, Some(subject())),
                MentionCitation::new(MemoryId::from_raw(10), brain_core::SessionId::from(7), 101),
            ),
            MentionAad::citation(
                MentionIdentity::new(scope(), eid, 100, MentionSequence::FIRST, Some(subject())),
                MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(8), 101),
            ),
            MentionAad::citation(
                MentionIdentity::new(scope(), eid, 100, MentionSequence::FIRST, Some(subject())),
                MentionCitation::new(MemoryId::from_raw(9), brain_core::SessionId::from(7), 102),
            ),
        ] {
            assert_eq!(
                k.open_mention(Some(subject()), &other, &sealed_attributes),
                Err(MentionKeyError::Unreadable),
            );
        }
    }

    #[test]
    fn a_row_key_is_wrapped_per_subject_and_each_wrapping_dies_alone() {
        // A shared row keeps its own key; destroying one listed subject's
        // wrapping leaves the row readable to the others.
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let other = SubjectId::from_bytes([4; 16]);
        k.mint_subject(subject()).unwrap();
        k.mint_subject(other).unwrap();

        let row_key = generate_data_key().unwrap();
        k.wrap_row_key(subject(), "row-1", row_key.as_slice())
            .unwrap();
        k.wrap_row_key(other, "row-1", row_key.as_slice()).unwrap();
        assert_eq!(
            k.row_key(subject(), "row-1").unwrap().as_slice(),
            row_key.as_slice(),
            "both wrappings carry one row key"
        );

        k.destroy_subject(&f.signer, subject(), 1_700_000_000_000)
            .unwrap();
        assert!(
            !k.holds_row_key(subject(), "row-1"),
            "a wrapping dies with the subject data key that sealed it"
        );
        assert_eq!(
            k.row_key(other, "row-1").unwrap().as_slice(),
            row_key.as_slice(),
            "and the row stays readable to every other listed subject"
        );
    }

    #[test]
    fn a_rotation_is_refused_when_its_reindexer_cannot_run() {
        // The refusal leaves the space on its old key, where every
        // stored tag is still valid — asserted by recomputing one.
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let before = k.name_tag(EntityTypeId::from(1), "acme corp").unwrap();
        assert_eq!(k.space_key_generation(), Some(1));

        let err = k
            .rotate_space_key(&mut brain_crypto::RefuseReindex)
            .unwrap_err();
        assert!(matches!(err, KeystoreError::RotationRefused { .. }));
        assert_eq!(k.space_key_generation(), Some(1));
        assert_eq!(
            k.name_tag(EntityTypeId::from(1), "acme corp").unwrap(),
            before,
            "a refused rotation changes no key, so no tag moved"
        );
    }

    #[test]
    fn a_rotation_changes_the_tag_key_and_keeps_every_data_key_openable() {
        let f = Fixture::new();
        let k = f.minted(SPACE);
        k.mint_subject(subject()).unwrap();
        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            7,
            MentionSequence::FIRST,
        );
        let sealed = k
            .seal_mention(
                Some(subject()),
                &aad,
                &MentionPayload::named("Priya").encode(),
            )
            .unwrap();
        let before = k.name_tag(EntityTypeId::from(1), "acme corp").unwrap();

        /// Accepts the rotation and records the keys it was handed.
        struct Accept {
            moved: bool,
        }
        impl TagReindex for Accept {
            fn reindex(
                &mut self,
                _namespace: &str,
                _space: &str,
                old: &NameTagMacKey,
                new: &NameTagMacKey,
            ) -> Result<usize, ReindexRefused> {
                self.moved = old.as_bytes() != new.as_bytes();
                Ok(1)
            }
        }

        let mut accept = Accept { moved: false };
        let rotated = k.rotate_space_key(&mut accept).unwrap();
        assert!(accept.moved, "the reindexer is handed two different keys");
        assert_eq!((rotated.from_generation, rotated.to_generation), (1, 2));
        assert_eq!(rotated.tags_reindexed, 1);

        assert_ne!(
            k.name_tag(EntityTypeId::from(1), "acme corp").unwrap(),
            before,
            "a new space key is a new MAC key"
        );
        assert_eq!(
            k.open_mention(Some(subject()), &aad, &sealed)
                .map(|p| MentionPayload::decode(&p).unwrap().spelling),
            Ok("Priya".to_string()),
            "a rotation rewraps the data keys and rewrites no payload"
        );
    }

    #[test]
    fn a_subject_key_snapshot_holds_only_keys_the_keystore_wrapped() {
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let erased = SubjectId::from_bytes([5; 16]);
        k.mint_subject(subject()).unwrap();
        k.mint_subject(erased).unwrap();
        k.destroy_subject(&f.signer, erased, 1_700_000_000_000)
            .unwrap();

        let never_minted = SubjectId::from_bytes([6; 16]);
        let snap = k.subject_keys([subject(), erased, never_minted]).unwrap();
        assert_eq!(snap.len(), 1);
        assert!(snap.holds_subject(subject()));
        assert!(
            !snap.holds_subject(erased) && !snap.holds_subject(never_minted),
            "a destroyed or absent key is left out, so its mentions stay unreadable"
        );

        let aad = MentionAad::stable(
            scope(),
            EntityId::new(),
            Some(subject()),
            7,
            MentionSequence::FIRST,
        );
        let sealed = k
            .seal_mention(
                Some(subject()),
                &aad,
                &MentionPayload::named("Priya").encode(),
            )
            .unwrap();
        assert_eq!(
            snap.open_mention(Some(subject()), &aad, &sealed)
                .map(|p| MentionPayload::decode(&p).unwrap().spelling),
            Ok("Priya".to_string()),
            "the snapshot is the same key material, so it opens the same mentions"
        );
    }

    #[test]
    fn a_subject_name_is_its_id_bytes() {
        assert_eq!(
            subject_name(SubjectId::from_bytes([0x0A; 16])),
            "0a".repeat(16)
        );
        assert_ne!(
            subject_name(SubjectId::from_bytes([1; 16])),
            subject_name(SubjectId::from_bytes([2; 16])),
        );
    }

    #[test]
    fn key_material_is_not_rendered_by_debug() {
        let f = Fixture::new();
        let k = f.minted(SPACE);
        let shown = format!("{k:?}");
        assert!(shown.contains("holds_space_key: true"), "{shown}");
        assert_eq!(
            format!("{:?}", k.subject_keys([]).unwrap()),
            "SubjectKeySnapshot { subjects: 0 }"
        );
    }
}
