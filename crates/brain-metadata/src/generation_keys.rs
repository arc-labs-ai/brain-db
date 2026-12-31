//! Root observations for one checked physical generation. The caller owns
//! custody I/O, lifecycle authority and blocking execution; this facade opens
//! no files and attaches no graph or payload source.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::EntityTypeId;
use brain_crypto::sealed::{generate_lexical_file_id, DerivedLexicalFile, DerivedLexicalRecord};
use brain_crypto::{
    Binding, CryptoError, Destroyed, GenerationBindingId, GenerationInputError, GenerationKeyNames,
    GenerationKeyReader, GenerationKeystore, GenerationProbe, GenerationRootProof, KeyId, KeyRing,
    KeystoreError, LogSigner, NameTagMacKey, RotationCompletion, RotationId, RotationTagKeys,
    SealedSecret, StagedRotation, Tombstone, WriteOnceReplica,
};
use brain_storage::SpaceIdentity;
use zeroize::Zeroizing;

use crate::row_aad::RowBinding;
use crate::tables::entity_mention::{
    name_tag_with, MentionKeyError, NameTag, NameTagKey, RowAad, SubjectDataKeys, SubjectId,
    SubjectKeyState, TagGeneration,
};

/// Payload keys one [`GenerationEntityKeys`] holds at once; the oldest is
/// evicted first.
const ENTITY_KEY_CACHE: usize = 16;
use crate::tables::llm_credential::{CredentialPurpose, ProviderKind};

#[derive(Debug, thiserror::Error)]
pub enum GenerationKeyError {
    #[error("generation key names: {0}")]
    Names(#[from] GenerationInputError),
    #[error("generation root custody: {0}")]
    Custody(#[from] KeystoreError),
    #[error("authenticated generation key proof has a different owner")]
    ScopeMismatch,
    #[error("space provider credential: {0}")]
    Credential(#[from] CryptoError),
}

/// The sole physical-owner to canonical custody-name conversion.
#[derive(Clone, Debug)]
pub struct GenerationKeyScope {
    identity: SpaceIdentity,
    names: GenerationKeyNames,
}

impl GenerationKeyScope {
    pub fn new(identity: SpaceIdentity) -> Result<Self, GenerationKeyError> {
        let namespace = identity.namespace().to_string();
        let space = format!("space/{}/{}", identity.space().0, identity.generation());
        Ok(Self {
            identity,
            names: GenerationKeyNames::new(&namespace, &space)?,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn names(&self) -> &GenerationKeyNames {
        &self.names
    }

    /// The custody id of `subject`'s payload key in this generation.
    #[must_use]
    pub fn subject_data_key(&self, subject: SubjectId) -> KeyId {
        KeyId::subject_data_key(
            self.names.namespace(),
            self.names.space(),
            &subject_key_name(subject),
        )
    }

    /// What a payload key lookup of `subject` says about its key: live when
    /// it opened, erased only when custody cites the destruction of this
    /// subject's key in this generation, unknown otherwise.
    fn subject_key_state<T>(
        &self,
        subject: SubjectId,
        lookup: &Result<T, GenerationKeyError>,
    ) -> SubjectKeyState {
        match lookup {
            Ok(_) => SubjectKeyState::Live,
            Err(GenerationKeyError::Custody(KeystoreError::KeyDestroyed { key_id, .. }))
                if *key_id == self.subject_data_key(subject) =>
            {
                SubjectKeyState::Erased
            }
            Err(_) => SubjectKeyState::Unknown,
        }
    }
}

/// Authenticated point-in-time evidence, with no plaintext key or live lease.
#[derive(Debug)]
pub struct GenerationKeySnapshot {
    identity: SpaceIdentity,
    binding: GenerationBindingId,
    key_id: KeyId,
    rotation: u32,
}

impl GenerationKeySnapshot {
    fn checked(
        scope: &GenerationKeyScope,
        proof: GenerationRootProof,
    ) -> Result<Self, GenerationKeyError> {
        if proof.names() != scope.names() {
            return Err(GenerationKeyError::ScopeMismatch);
        }
        Ok(Self {
            identity: scope.identity(),
            binding: proof.binding(),
            key_id: proof.key_id(),
            rotation: proof.rotation(),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    #[must_use]
    pub fn binding(&self) -> GenerationBindingId {
        self.binding
    }
    #[must_use]
    pub fn key_id(&self) -> KeyId {
        self.key_id
    }
    #[must_use]
    pub fn rotation(&self) -> u32 {
        self.rotation
    }
}

#[derive(Debug)]
pub struct GenerationKeyDestruction {
    identity: SpaceIdentity,
    tombstone: Tombstone,
}

impl GenerationKeyDestruction {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.tombstone.seq
    }
    #[must_use]
    pub fn record_hash(&self) -> &[u8; 32] {
        &self.tombstone.record_hash
    }
    #[must_use]
    pub fn recorded_at_unix_ms(&self) -> u64 {
        self.tombstone.recorded_at_unix_ms
    }
}

/// What erasing one subject from one generation's custody destroyed: the
/// subject's payload key, proven by its destruction record, and how many
/// row-key wrappings beneath it this erasure destroyed.
#[derive(Debug)]
pub struct GenerationSubjectDestruction {
    data_key: Destroyed,
    wrappings: usize,
}

impl GenerationSubjectDestruction {
    /// The payload key's destruction, the licence every sweep of the
    /// subject's rows in this generation cites.
    #[must_use]
    pub fn data_key(&self) -> &Destroyed {
        &self.data_key
    }
    /// False when the key was already destroyed, or never held.
    #[must_use]
    pub fn key_was_live(&self) -> bool {
        self.data_key.key_was_live
    }
    /// Row-key wrappings beneath the payload key this erasure destroyed.
    #[must_use]
    pub fn wrappings(&self) -> usize {
        self.wrappings
    }
}

#[derive(Debug)]
pub enum GenerationKeyState {
    Live(GenerationKeySnapshot),
    Absent,
    Destroyed(GenerationKeyDestruction),
}

/// Borrows one existing custody owner for one scope; it never opens a second
/// store or selects a namespace fallback after an error.
pub struct GenerationRootKeys<'a, R: WriteOnceReplica> {
    scope: GenerationKeyScope,
    custody: &'a mut GenerationKeystore<R>,
    ring: &'a KeyRing,
}

impl<'a, R: WriteOnceReplica> GenerationRootKeys<'a, R> {
    pub fn new(
        identity: SpaceIdentity,
        custody: &'a mut GenerationKeystore<R>,
        ring: &'a KeyRing,
    ) -> Result<Self, GenerationKeyError> {
        Ok(Self {
            scope: GenerationKeyScope::new(identity)?,
            custody,
            ring,
        })
    }

    #[must_use]
    pub fn scope(&self) -> &GenerationKeyScope {
        &self.scope
    }

    pub fn mint_root(&mut self) -> Result<GenerationKeySnapshot, GenerationKeyError> {
        let proof = self.custody.mint_root(self.ring, self.scope.names())?;
        GenerationKeySnapshot::checked(&self.scope, proof)
    }

    pub fn lookup_existing(&self) -> Result<GenerationKeyState, GenerationKeyError> {
        self.project(
            self.custody
                .lookup_existing(self.ring, self.scope.names())?,
        )
    }

    pub fn probe_exact(
        &self,
        binding: GenerationBindingId,
    ) -> Result<GenerationKeyState, GenerationKeyError> {
        self.project(
            self.custody
                .probe_exact(self.ring, self.scope.names(), binding)?,
        )
    }

    /// Admit the durable payload key before sealing a live write.
    pub fn admit_payload_key(
        &mut self,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<GenerationPayloadKey, GenerationKeyError> {
        let name = payload_subject_name(subject);
        let ring = self.custody.admit_payload_ring(
            self.ring,
            self.scope.names(),
            binding,
            name.as_deref(),
        )?;
        Ok(GenerationPayloadKey { subject, ring })
    }

    /// Load only the existing payload key named by this admitted record.
    pub fn replay_payload_key(
        &self,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<GenerationPayloadKey, GenerationKeyError> {
        let subject_name = payload_subject_name(subject);
        let ring = self.custody.payload_ring(
            self.ring,
            self.scope.names(),
            binding,
            subject_name.as_deref(),
        )?;
        Ok(GenerationPayloadKey { subject, ring })
    }

    /// Erase `subject` from this generation's custody: destroy its payload key
    /// and every row-key wrapping beneath it, each with a signed record at
    /// `at_unix_ms`. The root, the space payload key and every other subject
    /// stay live. A repeat records nothing twice and answers the existing
    /// destruction; a subject that never held a key gets a destruction record
    /// all the same, so it can never be admitted in this generation.
    pub fn destroy_subject_payload(
        &mut self,
        signer: &LogSigner,
        binding: GenerationBindingId,
        subject: SubjectId,
        at_unix_ms: u64,
    ) -> Result<GenerationSubjectDestruction, GenerationKeyError> {
        let destroyed = self.custody.destroy_subject_payload(
            self.ring,
            signer,
            self.scope.names(),
            binding,
            &subject_key_name(subject),
            at_unix_ms,
        )?;
        Ok(GenerationSubjectDestruction {
            wrappings: destroyed.wrappings().len(),
            data_key: *destroyed.data_key(),
        })
    }

    /// The entity key source for this exact root binding. Name tags are keyed
    /// by the root generation the caller's snapshot records; payload keys are
    /// opened only when they already exist, so reading through this source
    /// never mints a key.
    pub fn entity_keys(
        &self,
        binding: GenerationBindingId,
    ) -> Result<GenerationEntityKeys<'_, 'a, R>, GenerationKeyError> {
        let generation = self
            .custody
            .root_generation(self.ring, self.scope.names(), binding)?;
        let key =
            self.custody
                .name_tag_mac_key(self.ring, self.scope.names(), binding, generation)?;
        let mut tags = TagKeys::default();
        tags.insert(generation, key);
        Ok(GenerationEntityKeys {
            root: self,
            binding,
            tags: RefCell::new(tags),
            payloads: RefCell::new(VecDeque::with_capacity(ENTITY_KEY_CACHE)),
        })
    }

    /// The root generation, after proving the root live under `binding`.
    pub fn root_generation(&self, binding: GenerationBindingId) -> Result<u32, GenerationKeyError> {
        Ok(self
            .custody
            .root_generation(self.ring, self.scope.names(), binding)?)
    }

    /// Stage the root's next generation. The root stays on its active
    /// generation, and every payload key beneath it keeps opening, until the
    /// rotation completes.
    ///
    /// # Errors
    /// [`KeystoreError::RotationPending`] while a rotation is staged.
    pub fn stage_rotation(&mut self) -> Result<StagedRotation, GenerationKeyError> {
        Ok(self
            .custody
            .stage_root_rotation(self.ring, self.scope.names())?)
    }

    /// The root's staged rotation, if one is not complete.
    #[must_use]
    pub fn staged_rotation(&self) -> Option<StagedRotation> {
        self.custody.staged_root_rotation(self.scope.names())
    }

    /// The active and the staged name-tag MAC keys of `rotation`.
    pub fn rotation_tag_keys(
        &self,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, GenerationKeyError> {
        Ok(self.custody.root_rotation_tag_keys(
            self.ring,
            self.scope.names(),
            rotation,
            to_generation,
        )?)
    }

    /// Activate `rotation`: the root moves to `to_generation`, and every
    /// payload key beneath it is rewrapped under the new generation with its
    /// material unchanged, so every sealed payload opens as before.
    pub fn complete_rotation(
        &mut self,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationCompletion, GenerationKeyError> {
        Ok(self.custody.complete_root_rotation(
            self.ring,
            self.scope.names(),
            rotation,
            to_generation,
        )?)
    }

    /// Drop `rotation` if it is staged. Returns whether it was.
    pub fn abandon_rotation(&mut self, rotation: RotationId) -> Result<bool, GenerationKeyError> {
        Ok(self
            .custody
            .abandon_root_rotation(self.scope.names(), rotation)?)
    }

    /// Stop serving the root generation the last activation retired.
    pub fn drop_retired_generation(&mut self) {
        self.custody.drop_retired_root(self.scope.names());
    }

    /// Admit the space-wide key under the exact live root for registration.
    pub fn admit_space_credential_key(
        &mut self,
        binding: GenerationBindingId,
    ) -> Result<GenerationCredentialKey, GenerationKeyError> {
        let ring = self
            .custody
            .admit_payload_ring(self.ring, self.scope.names(), binding, None)?;
        Ok(GenerationCredentialKey {
            identity: self.scope.identity(),
            ring,
        })
    }

    /// Open only the existing space-wide key under the exact live root.
    pub fn open_space_credential_key(
        &self,
        binding: GenerationBindingId,
    ) -> Result<GenerationCredentialKey, GenerationKeyError> {
        let ring = self
            .custody
            .payload_ring(self.ring, self.scope.names(), binding, None)?;
        Ok(GenerationCredentialKey {
            identity: self.scope.identity(),
            ring,
        })
    }

    fn project(&self, proof: GenerationProbe) -> Result<GenerationKeyState, GenerationKeyError> {
        Ok(match proof {
            GenerationProbe::Live(proof) => {
                GenerationKeyState::Live(GenerationKeySnapshot::checked(&self.scope, proof)?)
            }
            GenerationProbe::Absent => GenerationKeyState::Absent,
            GenerationProbe::Destroyed(tombstone) => {
                GenerationKeyState::Destroyed(GenerationKeyDestruction {
                    identity: self.scope.identity(),
                    tombstone,
                })
            }
        })
    }
}

/// Canonical provider routing fields authenticated with a space credential.
#[derive(Clone, Copy)]
pub struct GenerationCredentialRoute<'a> {
    purpose: CredentialPurpose,
    kind: ProviderKind,
    provider: &'a str,
    base_url: &'a str,
    model: &'a str,
}

impl<'a> GenerationCredentialRoute<'a> {
    #[must_use]
    pub const fn new(
        purpose: CredentialPurpose,
        kind: ProviderKind,
        provider: &'a str,
        base_url: &'a str,
        model: &'a str,
    ) -> Self {
        Self {
            purpose,
            kind,
            provider,
            base_url,
            model,
        }
    }

    fn digest(&self) -> [u8; 32] {
        let mut digest = blake3::Hasher::new();
        digest.update(b"brain.space-provider-route\0");
        for field in [self.kind.as_str(), self.provider, self.base_url, self.model] {
            digest.update(&(field.len() as u64).to_be_bytes());
            digest.update(field.as_bytes());
        }
        *digest.finalize().as_bytes()
    }
}

/// The exact generation's space-wide key projected onto the credential domain.
/// The owner's counted lease and current custody must remain held while used.
pub struct GenerationCredentialKey {
    identity: SpaceIdentity,
    ring: KeyRing,
}

impl GenerationCredentialKey {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn seal(
        &self,
        route: GenerationCredentialRoute<'_>,
        plaintext: &[u8],
    ) -> Result<SealedSecret, GenerationKeyError> {
        self.with_binding(route, |binding| self.ring.seal(plaintext, binding))
    }

    pub fn open(
        &self,
        route: GenerationCredentialRoute<'_>,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, GenerationKeyError> {
        self.with_binding(route, |binding| self.ring.open(sealed, binding))
    }

    fn with_binding<T>(
        &self,
        route: GenerationCredentialRoute<'_>,
        apply: impl FnOnce(Binding<'_>) -> Result<T, CryptoError>,
    ) -> Result<T, GenerationKeyError> {
        let namespace = self.identity.namespace();
        let space = self.identity.space();
        let generation = self.identity.generation();
        let route_digest = route.digest();
        Ok(apply(Binding::space_credential(
            namespace.as_bytes(),
            space.0.as_bytes(),
            generation.as_bytes(),
            &route_digest,
            route.purpose.as_str(),
        ))?)
    }
}

/// The existing space payload key scoped to this generation's lexical files.
pub struct GenerationLexicalKey {
    identity: SpaceIdentity,
    payload: Arc<GenerationPayloadKey>,
}

impl GenerationLexicalKey {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn seal_lexical(
        &self,
        file: DerivedLexicalFile<'_>,
        record: DerivedLexicalRecord,
        plaintext: &[u8],
    ) -> Result<SealedSecret, CryptoError> {
        self.with_binding(file, record, |binding| {
            self.payload.ring.seal(plaintext, binding)
        })
    }

    pub fn open_lexical(
        &self,
        file: DerivedLexicalFile<'_>,
        record: DerivedLexicalRecord,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, CryptoError> {
        self.with_binding(file, record, |binding| {
            self.payload.ring.open(sealed, binding)
        })
        .map_err(|_| CryptoError::OpenFailed)
    }

    pub fn new_file_id(&self) -> Result<[u8; 16], CryptoError> {
        generate_lexical_file_id()
    }

    fn with_binding<T>(
        &self,
        file: DerivedLexicalFile<'_>,
        record: DerivedLexicalRecord,
        apply: impl FnOnce(Binding<'_>) -> T,
    ) -> T {
        let namespace = self.identity.namespace();
        let space = self.identity.space();
        let generation = self.identity.generation();
        apply(Binding::derived_lexical(
            namespace.as_bytes(),
            space.0.as_bytes(),
            generation.as_bytes(),
            file,
            record,
        ))
    }
}

fn payload_subject_name(subject: Option<SubjectId>) -> Option<String> {
    subject.map(subject_key_name)
}

/// The custody name of a subject's payload key: its 16 bytes in lowercase hex.
fn subject_key_name(subject: SubjectId) -> String {
    let mut name = String::with_capacity(32);
    for byte in subject.to_bytes() {
        let _ = write!(name, "{byte:02x}");
    }
    name
}

/// The generation owner's key for one admitted live or replayed record.
pub struct GenerationPayloadKey {
    subject: Option<SubjectId>,
    ring: KeyRing,
}

impl SubjectDataKeys for GenerationPayloadKey {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.subject == Some(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        if !self.holds_subject(subject) {
            return Err(MentionKeyError::NoSubjectKey);
        }
        Ok(self.ring.seal(plaintext, aad.binding())?)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        if !self.holds_subject(subject) {
            return Err(MentionKeyError::NoSubjectKey);
        }
        Ok(self.ring.open(sealed, aad.binding())?)
    }

    fn holds_space_payload_key(&self) -> bool {
        self.subject.is_none()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        if !self.holds_space_payload_key() {
            return Err(MentionKeyError::NoSpaceKey);
        }
        Ok(self.ring.seal(plaintext, aad.binding())?)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        if !self.holds_space_payload_key() {
            return Err(MentionKeyError::NoSpaceKey);
        }
        Ok(self.ring.open(sealed, aad.binding())?)
    }
}

/// One generation's [`crate::tables::entity_mention::EntityKeys`]: name tags
/// under the generation root, and the existing payload keys of at most
/// [`ENTITY_KEY_CACHE`] subjects held at once. A subject whose key was never
/// admitted is refused with [`MentionKeyError::NoSubjectKey`], and the space
/// payload key likewise with [`MentionKeyError::NoSpaceKey`].
pub struct GenerationEntityKeys<'k, 'a, R: WriteOnceReplica> {
    root: &'k GenerationRootKeys<'a, R>,
    binding: GenerationBindingId,
    tags: RefCell<TagKeys>,
    payloads: RefCell<VecDeque<GenerationPayloadKey>>,
}

/// The name-tag MAC keys of at most [`TagKeys::CAPACITY`] root generations:
/// the active one and the one a rotation stages or just retired. The oldest
/// is evicted first.
#[derive(Default)]
struct TagKeys {
    keys: Vec<(u32, NameTagMacKey)>,
}

impl TagKeys {
    const CAPACITY: usize = 2;

    fn tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Option<NameTag> {
        self.keys
            .iter()
            .find(|(held, _)| *held == generation.get())
            .map(|(_, key)| name_tag_with(key.as_bytes(), entity_type, normalized_name))
    }

    fn insert(&mut self, generation: u32, key: NameTagMacKey) {
        if self.keys.iter().any(|(held, _)| *held == generation) {
            return;
        }
        if self.keys.len() == Self::CAPACITY {
            let oldest = self
                .keys
                .iter()
                .enumerate()
                .min_by_key(|(_, (held, _))| *held)
                .map_or(0, |(index, _)| index);
            self.keys.swap_remove(oldest);
        }
        self.keys.push((generation, key));
    }

    /// Keep only generations `from` and later.
    fn retain_from(&mut self, from: u32) {
        self.keys.retain(|(held, _)| *held >= from);
    }
}

/// A root generation custody does not serve is a tag nothing computes; any
/// other refusal means the root itself is gone.
fn tag_key_refusal(error: &KeystoreError) -> MentionKeyError {
    match error {
        KeystoreError::TagGenerationUnavailable { generation, .. } => {
            MentionKeyError::TagGenerationUnavailable {
                generation: *generation,
            }
        }
        _ => MentionKeyError::NoSpaceKey,
    }
}

impl<R: WriteOnceReplica> GenerationEntityKeys<'_, '_, R> {
    fn with_payload_key<T>(
        &self,
        subject: Option<SubjectId>,
        apply: impl FnOnce(&GenerationPayloadKey) -> Result<T, MentionKeyError>,
    ) -> Result<T, MentionKeyError> {
        let mut payloads = self.payloads.borrow_mut();
        if let Some(key) = payloads.iter().find(|key| key.subject == subject) {
            return apply(key);
        }
        let key = self
            .root
            .replay_payload_key(self.binding, subject)
            .map_err(|_| match subject {
                Some(_) => MentionKeyError::NoSubjectKey,
                None => MentionKeyError::NoSpaceKey,
            })?;
        let result = apply(&key);
        if payloads.len() == ENTITY_KEY_CACHE {
            payloads.pop_front();
        }
        payloads.push_back(key);
        result
    }
}

/// A tag under the root generation the caller's snapshot records.
impl<R: WriteOnceReplica> NameTagKey for GenerationEntityKeys<'_, '_, R> {
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        if let Some(tag) = self
            .tags
            .borrow()
            .tag(generation, entity_type, normalized_name)
        {
            return Ok(tag);
        }
        let key = self
            .root
            .custody
            .name_tag_mac_key(
                self.root.ring,
                self.root.scope.names(),
                self.binding,
                generation.get(),
            )
            .map_err(|error| tag_key_refusal(&error))?;
        let tag = name_tag_with(key.as_bytes(), entity_type, normalized_name);
        self.tags.borrow_mut().insert(generation.get(), key);
        Ok(tag)
    }
}

impl<R: WriteOnceReplica> SubjectDataKeys for GenerationEntityKeys<'_, '_, R> {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.with_payload_key(Some(subject), |_| Ok(())).is_ok()
    }

    /// Erased only on custody's tombstone for this subject's key.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        let cached = self
            .payloads
            .borrow()
            .iter()
            .any(|key| key.subject == Some(subject));
        if cached {
            return SubjectKeyState::Live;
        }
        let lookup = self.root.replay_payload_key(self.binding, Some(subject));
        self.root.scope.subject_key_state(subject, &lookup)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.with_payload_key(Some(subject), |key| {
            key.seal_subject_payload(subject, aad, plaintext)
        })
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.with_payload_key(Some(subject), |key| {
            key.open_subject_payload(subject, aad, sealed)
        })
    }

    fn holds_space_payload_key(&self) -> bool {
        self.with_payload_key(None, |_| Ok(())).is_ok()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.with_payload_key(None, |key| key.seal_space_payload(aad, plaintext))
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.with_payload_key(None, |key| key.open_space_payload(aad, sealed))
    }
}

/// A shareable, read-only key source for one exact generation root binding.
///
/// Opening it derives the name-tag key, which proves the root live under
/// `binding`. Payload keys are opened only when they already exist: this
/// source never mints, admits, rotates or destroys a key, so it needs no
/// exclusive custody and serves any number of concurrent readers. Opened
/// payload keys stay in a least-recently-used cache of at most the configured
/// capacity; key material is zeroized when evicted or dropped and never
/// appears in `Debug`. A subject whose key was never admitted is refused with
/// [`MentionKeyError::NoSubjectKey`], the space payload key likewise with
/// [`MentionKeyError::NoSpaceKey`]. Once a subject's key is destroyed,
/// [`GenerationReadKeys::forget_subject`] drops its cached ring; no ring
/// opened before that call is cached after it.
pub struct GenerationReadKeys {
    scope: GenerationKeyScope,
    binding: GenerationBindingId,
    ring: Arc<KeyRing>,
    custody: Arc<dyn GenerationKeyReader + Send + Sync>,
    tags: parking_lot::RwLock<TagKeys>,
    payloads: parking_lot::Mutex<ReadKeyCache>,
}

struct ReadKeyCache {
    capacity: NonZeroUsize,
    keys: VecDeque<Arc<GenerationPayloadKey>>,
    /// Counts [`GenerationReadKeys::forget_subject`] calls. A ring opened
    /// while it moved is served once and never cached.
    forgets: u64,
}

impl ReadKeyCache {
    fn get(&mut self, subject: Option<SubjectId>) -> Option<Arc<GenerationPayloadKey>> {
        let index = self.keys.iter().position(|key| key.subject == subject)?;
        let key = self.keys.remove(index)?;
        self.keys.push_back(Arc::clone(&key));
        Some(key)
    }

    fn insert(&mut self, key: GenerationPayloadKey) -> Arc<GenerationPayloadKey> {
        if let Some(existing) = self.get(key.subject) {
            return existing;
        }
        if self.keys.len() == self.capacity.get() {
            self.keys.pop_front();
        }
        let key = Arc::new(key);
        self.keys.push_back(Arc::clone(&key));
        key
    }
}

impl GenerationReadKeys {
    pub fn open(
        identity: SpaceIdentity,
        binding: GenerationBindingId,
        ring: Arc<KeyRing>,
        custody: Arc<dyn GenerationKeyReader + Send + Sync>,
        cache: NonZeroUsize,
    ) -> Result<Self, GenerationKeyError> {
        let scope = GenerationKeyScope::new(identity)?;
        let generation = custody.root_generation(&ring, scope.names(), binding)?;
        let key = custody.name_tag_mac_key(&ring, scope.names(), binding, generation)?;
        let mut tags = TagKeys::default();
        tags.insert(generation, key);
        Ok(Self {
            scope,
            binding,
            ring,
            custody,
            tags: parking_lot::RwLock::new(tags),
            payloads: parking_lot::Mutex::new(ReadKeyCache {
                capacity: cache,
                keys: VecDeque::with_capacity(cache.get()),
                forgets: 0,
            }),
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.scope.identity()
    }

    #[must_use]
    pub fn binding(&self) -> GenerationBindingId {
        self.binding
    }

    #[must_use]
    pub fn cache_capacity(&self) -> NonZeroUsize {
        self.payloads.lock().capacity
    }

    /// Admit lexical access using only existing space payload custody.
    pub fn lexical_key(&self) -> Result<GenerationLexicalKey, GenerationKeyError> {
        Ok(GenerationLexicalKey {
            identity: self.identity(),
            payload: self.payload_key(None)?,
        })
    }

    /// The existing payload key of `subject`, or the space payload key for
    /// `None`. Custody is consulted only on a cache miss, outside the cache lock.
    pub fn payload_key(
        &self,
        subject: Option<SubjectId>,
    ) -> Result<Arc<GenerationPayloadKey>, GenerationKeyError> {
        let forgets = {
            let mut cache = self.payloads.lock();
            if let Some(key) = cache.get(subject) {
                return Ok(key);
            }
            cache.forgets
        };
        let name = payload_subject_name(subject);
        let ring = self.custody.payload_ring(
            &self.ring,
            self.scope.names(),
            self.binding,
            name.as_deref(),
        )?;
        let key = GenerationPayloadKey { subject, ring };
        let mut cache = self.payloads.lock();
        if cache.forgets != forgets {
            return Ok(Arc::new(key));
        }
        Ok(cache.insert(key))
    }

    /// Stop holding the tag key of every root generation before `from`, as
    /// custody stops serving it: a later tag of such a generation goes to
    /// custody, which refuses it once the generation is retired for good.
    pub fn retain_tag_generations(&self, from: u32) {
        self.tags.write().retain_from(from);
    }

    /// A generation-local fence for scoped reads that retain decrypted values.
    #[must_use]
    pub fn custody_revision(&self) -> impl Copy + Eq {
        self.payloads.lock().forgets
    }

    /// Drop `subject`'s cached ring once its key is destroyed. Later lookups
    /// go to custody, which refuses a destroyed key, and a ring a lookup
    /// opened before this call is not cached. Readers already holding the
    /// ring keep it until they finish.
    pub fn forget_subject(&self, subject: SubjectId) {
        let mut cache = self.payloads.lock();
        cache.keys.retain(|key| key.subject != Some(subject));
        cache.forgets = cache.forgets.wrapping_add(1);
    }

    fn with_payload_key<T>(
        &self,
        subject: Option<SubjectId>,
        apply: impl FnOnce(&GenerationPayloadKey) -> Result<T, MentionKeyError>,
    ) -> Result<T, MentionKeyError> {
        let key = self.payload_key(subject).map_err(|_| match subject {
            Some(_) => MentionKeyError::NoSubjectKey,
            None => MentionKeyError::NoSpaceKey,
        })?;
        apply(&key)
    }
}

/// Prints identity, binding and cache occupancy only.
impl std::fmt::Debug for GenerationReadKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cache = self.payloads.lock();
        f.debug_struct("GenerationReadKeys")
            .field("identity", &self.scope.identity())
            .field("binding", &self.binding)
            .field("cached", &cache.keys.len())
            .field("capacity", &cache.capacity)
            .finish_non_exhaustive()
    }
}

/// A tag under the root generation the caller's snapshot records. Custody
/// is consulted only for a generation not yet held, outside the lock.
impl NameTagKey for GenerationReadKeys {
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        if let Some(tag) = self
            .tags
            .read()
            .tag(generation, entity_type, normalized_name)
        {
            return Ok(tag);
        }
        let key = self
            .custody
            .name_tag_mac_key(
                &self.ring,
                self.scope.names(),
                self.binding,
                generation.get(),
            )
            .map_err(|error| tag_key_refusal(&error))?;
        let tag = name_tag_with(key.as_bytes(), entity_type, normalized_name);
        self.tags.write().insert(generation.get(), key);
        Ok(tag)
    }
}

impl SubjectDataKeys for GenerationReadKeys {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.with_payload_key(Some(subject), |_| Ok(())).is_ok()
    }

    /// Erased only on custody's tombstone for this subject's key.
    fn subject_key_state(&self, subject: SubjectId) -> SubjectKeyState {
        let lookup = self.payload_key(Some(subject));
        self.scope.subject_key_state(subject, &lookup)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.with_payload_key(Some(subject), |key| {
            key.seal_subject_payload(subject, aad, plaintext)
        })
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.with_payload_key(Some(subject), |key| {
            key.open_subject_payload(subject, aad, sealed)
        })
    }

    fn holds_space_payload_key(&self) -> bool {
        self.with_payload_key(None, |_| Ok(())).is_ok()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.with_payload_key(None, |key| key.seal_space_payload(aad, plaintext))
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.with_payload_key(None, |key| key.open_space_payload(aad, sealed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::SpaceId;
    use brain_crypto::{generate_kek, LogSigner, MemoryReplica};
    use brain_storage::NamespaceUuid;
    use std::fs;
    use std::sync::Arc;
    use uuid::Uuid;

    fn identity(generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn subject(byte: u8) -> SubjectId {
        SubjectId::from_bytes([byte; 16])
    }

    fn aad() -> RowAad {
        RowAad::new("ns".into(), "row".into(), "brain:test")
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
        fn path(&self) -> std::path::PathBuf {
            self.dir.path().join("custody")
        }
        fn create(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
            GenerationKeystore::create(
                &self.path(),
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
            .unwrap()
        }
        fn reopen(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
            GenerationKeystore::open_existing(
                &self.path(),
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
            .unwrap()
        }
    }

    fn mint(
        custody: &mut GenerationKeystore<Arc<MemoryReplica>>,
        ring: &KeyRing,
        identity: SpaceIdentity,
    ) -> GenerationBindingId {
        GenerationRootKeys::new(identity, custody, ring)
            .unwrap()
            .mint_root()
            .unwrap()
            .binding()
    }

    fn tag(
        custody: &mut GenerationKeystore<Arc<MemoryReplica>>,
        ring: &KeyRing,
        identity: SpaceIdentity,
        binding: GenerationBindingId,
    ) -> NameTag {
        let root = GenerationRootKeys::new(identity, custody, ring).unwrap();
        let keys = root.entity_keys(binding).unwrap();
        keys.name_tag(
            crate::TagGeneration::FIRST,
            EntityTypeId::from(1),
            "alice johnson",
        )
        .unwrap()
    }

    #[test]
    fn two_generations_of_one_space_tag_differently() {
        let f = Fixture::new();
        let mut custody = f.create();
        let first = mint(&mut custody, &f.ring, identity(3));
        let second = mint(&mut custody, &f.ring, identity(4));
        assert_ne!(
            tag(&mut custody, &f.ring, identity(3), first),
            tag(&mut custody, &f.ring, identity(4), second)
        );
    }

    #[test]
    fn one_generation_tags_alike_across_reopen() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let before = tag(&mut custody, &f.ring, identity(3), binding);
        drop(custody);
        let mut custody = f.reopen();
        assert_eq!(tag(&mut custody, &f.ring, identity(3), binding), before);
    }

    #[test]
    fn destroyed_root_refuses_entity_keys() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let names = GenerationKeyScope::new(identity(3)).unwrap();
        custody.destroy_root(&f.signer, names.names(), 1).unwrap();
        let root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        assert!(matches!(
            root.entity_keys(binding),
            Err(GenerationKeyError::Custody(
                KeystoreError::SpaceKeyDestroyed { .. }
            ))
        ));
    }

    #[test]
    fn foreign_binding_and_absent_root_refuse_entity_keys() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        assert!(matches!(
            root.entity_keys(GenerationBindingId::from_bytes([9; 16]).unwrap()),
            Err(GenerationKeyError::Custody(
                KeystoreError::GenerationBindingMismatch
            ))
        ));
        let root = GenerationRootKeys::new(identity(5), &mut custody, &f.ring).unwrap();
        assert!(matches!(
            root.entity_keys(binding),
            Err(GenerationKeyError::Custody(
                KeystoreError::UnknownSpaceKey { .. }
            ))
        ));
    }

    #[test]
    fn admitted_payloads_open_through_entity_keys() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let by_subject = root
            .admit_payload_key(binding, Some(subject(7)))
            .unwrap()
            .seal_subject_payload(subject(7), &aad(), b"alice")
            .unwrap();
        let by_space = root
            .admit_payload_key(binding, None)
            .unwrap()
            .seal_space_payload(&aad(), b"acme")
            .unwrap();
        let keys = root.entity_keys(binding).unwrap();
        assert!(keys.holds_subject(subject(7)));
        assert!(keys.holds_space_payload_key());
        assert_eq!(
            keys.open_subject_payload(subject(7), &aad(), &by_subject)
                .unwrap()
                .as_slice(),
            b"alice"
        );
        assert_eq!(
            keys.open_space_payload(&aad(), &by_space)
                .unwrap()
                .as_slice(),
            b"acme"
        );
        let resealed = keys
            .seal_subject_payload(subject(7), &aad(), b"bob")
            .unwrap();
        assert!(matches!(
            keys.open_subject_payload(subject(8), &aad(), &resealed),
            Err(MentionKeyError::NoSubjectKey)
        ));
    }

    #[test]
    fn unadmitted_keys_are_refused_and_never_minted() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let before = fs::read(f.path()).unwrap();
        let root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let keys = root.entity_keys(binding).unwrap();
        assert!(!keys.holds_subject(subject(7)));
        assert!(!keys.holds_space_payload_key());
        assert!(matches!(
            keys.seal_subject_payload(subject(7), &aad(), b"alice"),
            Err(MentionKeyError::NoSubjectKey)
        ));
        assert!(matches!(
            keys.seal_space_payload(&aad(), b"acme"),
            Err(MentionKeyError::NoSpaceKey)
        ));
        assert!(keys.payloads.borrow().is_empty());
        assert_eq!(fs::read(f.path()).unwrap(), before);
    }

    #[test]
    fn payload_key_cache_is_bounded_oldest_first() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let count = u8::try_from(ENTITY_KEY_CACHE).unwrap() + 4;
        for byte in 1..=count {
            root.admit_payload_key(binding, Some(subject(byte)))
                .unwrap();
        }
        let keys = root.entity_keys(binding).unwrap();
        for byte in 1..=count {
            assert!(keys.holds_subject(subject(byte)));
        }
        let cached: Vec<_> = keys
            .payloads
            .borrow()
            .iter()
            .map(|key| key.subject)
            .collect();
        assert_eq!(cached.len(), ENTITY_KEY_CACHE);
        assert_eq!(cached.first(), Some(&Some(subject(5))));
        assert_eq!(cached.last(), Some(&Some(subject(count))));
        assert!(keys.holds_subject(subject(1)));
        assert_eq!(keys.payloads.borrow().len(), ENTITY_KEY_CACHE);
    }

    #[test]
    fn read_keys_tag_under_each_root_generation_a_rotation_leaves_served() {
        let f = Fixture::new();
        let custody = Arc::new(SharedCustody(parking_lot::RwLock::new(f.create())));
        let ring = Arc::new(f.ring);
        let binding = mint(&mut custody.0.write(), &ring, identity(3));
        let sealed = GenerationRootKeys::new(identity(3), &mut custody.0.write(), &ring)
            .unwrap()
            .admit_payload_key(binding, Some(subject(7)))
            .unwrap()
            .seal_subject_payload(subject(7), &aad(), b"alice")
            .unwrap();
        let open = || {
            GenerationReadKeys::open(
                identity(3),
                binding,
                Arc::clone(&ring),
                Arc::clone(&custody) as Arc<dyn GenerationKeyReader + Send + Sync>,
                NonZeroUsize::new(4).unwrap(),
            )
            .unwrap()
        };
        let tag = |keys: &GenerationReadKeys, generation: u32| {
            keys.name_tag(
                TagGeneration::from_keystore(generation),
                EntityTypeId::from(1),
                "alice johnson",
            )
        };
        let before = open();
        let first = tag(&before, 1).unwrap();
        assert!(matches!(
            tag(&before, 2),
            Err(MentionKeyError::TagGenerationUnavailable { generation: 2 })
        ));
        let staged = GenerationRootKeys::new(identity(3), &mut custody.0.write(), &ring)
            .unwrap()
            .stage_rotation()
            .unwrap();
        let second = tag(&before, 2).unwrap();
        assert_ne!(first, second);
        let mut held = custody.0.write();
        let mut root = GenerationRootKeys::new(identity(3), &mut held, &ring).unwrap();
        root.complete_rotation(staged.rotation, staged.to_generation)
            .unwrap();
        assert_eq!(root.root_generation(binding).unwrap(), 2);
        drop(root);
        drop(held);
        let after = open();
        assert_eq!(tag(&after, 2).unwrap(), second);
        assert_eq!(tag(&after, 1).unwrap(), first);
        GenerationRootKeys::new(identity(3), &mut custody.0.write(), &ring)
            .unwrap()
            .drop_retired_generation();
        assert!(matches!(
            tag(&open(), 1),
            Err(MentionKeyError::TagGenerationUnavailable { generation: 1 })
        ));
        before.retain_tag_generations(2);
        assert!(tag(&before, 1).is_err());
        assert_eq!(tag(&before, 2).unwrap(), second);
        assert_eq!(
            open()
                .open_subject_payload(subject(7), &aad(), &sealed)
                .unwrap()
                .as_slice(),
            b"alice"
        );
    }

    #[test]
    fn read_keys_open_what_the_custody_path_opens() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let by_subject = root
            .admit_payload_key(binding, Some(subject(7)))
            .unwrap()
            .seal_subject_payload(subject(7), &aad(), b"alice")
            .unwrap();
        let by_space = root
            .admit_payload_key(binding, None)
            .unwrap()
            .seal_space_payload(&aad(), b"acme")
            .unwrap();
        let owner = root.entity_keys(binding).unwrap();
        let owner_tag = owner
            .name_tag(
                crate::TagGeneration::FIRST,
                EntityTypeId::from(1),
                "alice johnson",
            )
            .unwrap();
        let owner_sealed = owner
            .seal_subject_payload(subject(7), &aad(), b"bob")
            .unwrap();
        drop(owner);
        drop(root);
        let ring = Arc::new(f.ring);
        let reader = GenerationReadKeys::open(
            identity(3),
            binding,
            Arc::clone(&ring),
            Arc::new(custody),
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();
        assert_eq!(
            reader
                .name_tag(
                    crate::TagGeneration::FIRST,
                    EntityTypeId::from(1),
                    "alice johnson"
                )
                .unwrap(),
            owner_tag
        );
        for (sealed, plain) in [(&by_subject, &b"alice"[..]), (&owner_sealed, &b"bob"[..])] {
            assert_eq!(
                reader
                    .open_subject_payload(subject(7), &aad(), sealed)
                    .unwrap()
                    .as_slice(),
                plain
            );
        }
        assert_eq!(
            reader
                .open_space_payload(&aad(), &by_space)
                .unwrap()
                .as_slice(),
            b"acme"
        );
        assert!(matches!(
            reader.open_subject_payload(subject(8), &aad(), &by_subject),
            Err(MentionKeyError::NoSubjectKey)
        ));
        assert!(!format!("{reader:?}").contains("ring"));
    }

    #[test]
    fn read_keys_refuse_foreign_binding_and_absent_root() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let ring = Arc::new(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        let custody: Arc<dyn GenerationKeyReader + Send + Sync> = Arc::new(custody);
        let cache = NonZeroUsize::MIN;
        assert!(GenerationReadKeys::open(
            identity(3),
            binding,
            Arc::clone(&ring),
            Arc::clone(&custody),
            cache
        )
        .is_err());
        let ring = Arc::new(f.ring);
        assert!(matches!(
            GenerationReadKeys::open(
                identity(3),
                GenerationBindingId::from_bytes([9; 16]).unwrap(),
                Arc::clone(&ring),
                Arc::clone(&custody),
                cache
            ),
            Err(GenerationKeyError::Custody(
                KeystoreError::GenerationBindingMismatch
            ))
        ));
        assert!(matches!(
            GenerationReadKeys::open(identity(5), binding, ring, custody, cache),
            Err(GenerationKeyError::Custody(
                KeystoreError::UnknownSpaceKey { .. }
            ))
        ));
    }

    #[test]
    fn read_keys_cache_is_bounded_least_recently_used() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        for byte in 1..=5 {
            root.admit_payload_key(binding, Some(subject(byte)))
                .unwrap();
        }
        drop(root);
        let path = f.path();
        let before = fs::read(&path).unwrap();
        let reader = GenerationReadKeys::open(
            identity(3),
            binding,
            Arc::new(f.ring),
            Arc::new(custody),
            NonZeroUsize::new(3).unwrap(),
        )
        .unwrap();
        for byte in [1, 2, 3, 1, 4, 5] {
            assert!(reader.holds_subject(subject(byte)));
        }
        let cached: Vec<_> = reader
            .payloads
            .lock()
            .keys
            .iter()
            .map(|key| key.subject)
            .collect();
        assert_eq!(
            cached,
            vec![Some(subject(1)), Some(subject(4)), Some(subject(5))]
        );
        assert_eq!(reader.cache_capacity().get(), 3);
        assert!(!reader.holds_subject(subject(9)));
        assert!(!reader.holds_space_payload_key());
        assert_eq!(reader.payloads.lock().keys.len(), 3);
        assert_eq!(fs::read(path).unwrap(), before);
    }

    #[test]
    fn read_keys_serve_concurrent_readers() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let sealed = root
            .admit_payload_key(binding, Some(subject(7)))
            .unwrap()
            .seal_subject_payload(subject(7), &aad(), b"alice")
            .unwrap();
        drop(root);
        let reader = Arc::new(
            GenerationReadKeys::open(
                identity(3),
                binding,
                Arc::new(f.ring),
                Arc::new(custody),
                NonZeroUsize::new(2).unwrap(),
            )
            .unwrap(),
        );
        let sealed = Arc::new(sealed);
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let reader = Arc::clone(&reader);
                let sealed = Arc::clone(&sealed);
                std::thread::spawn(move || {
                    reader
                        .open_subject_payload(subject(7), &aad(), &sealed)
                        .unwrap()
                        .to_vec()
                })
            })
            .collect();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), b"alice");
        }
        assert_eq!(reader.payloads.lock().keys.len(), 1);
    }
    /// One keystore that a reader shares while its owner destroys keys, as
    /// the shard's namespace custody is shared.
    struct SharedCustody(parking_lot::RwLock<GenerationKeystore<Arc<MemoryReplica>>>);

    impl GenerationKeyReader for SharedCustody {
        fn payload_ring(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            subject: Option<&str>,
        ) -> Result<KeyRing, KeystoreError> {
            self.0.read().payload_ring(ring, names, binding, subject)
        }

        fn root_generation(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
        ) -> Result<u32, KeystoreError> {
            self.0.read().root_generation(ring, names, binding)
        }

        fn name_tag_mac_key(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            generation: u32,
        ) -> Result<NameTagMacKey, KeystoreError> {
            self.0
                .read()
                .name_tag_mac_key(ring, names, binding, generation)
        }
    }

    /// A reader whose custody forgets `subject` on the reader in the middle
    /// of every payload lookup, as an erasure racing a cache miss does.
    struct ForgetsMidLookup {
        inner: SharedCustody,
        reader: std::sync::OnceLock<std::sync::Weak<GenerationReadKeys>>,
        subject: SubjectId,
    }

    impl GenerationKeyReader for ForgetsMidLookup {
        fn payload_ring(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            subject: Option<&str>,
        ) -> Result<KeyRing, KeystoreError> {
            let opened = self.inner.payload_ring(ring, names, binding, subject);
            if let Some(reader) = self.reader.get().and_then(std::sync::Weak::upgrade) {
                reader.forget_subject(self.subject);
            }
            opened
        }

        fn root_generation(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
        ) -> Result<u32, KeystoreError> {
            self.inner.root_generation(ring, names, binding)
        }

        fn name_tag_mac_key(
            &self,
            ring: &KeyRing,
            names: &GenerationKeyNames,
            binding: GenerationBindingId,
            generation: u32,
        ) -> Result<NameTagMacKey, KeystoreError> {
            self.inner
                .name_tag_mac_key(ring, names, binding, generation)
        }
    }

    fn cached(reader: &GenerationReadKeys) -> Vec<Option<SubjectId>> {
        reader
            .payloads
            .lock()
            .keys
            .iter()
            .map(|key| key.subject)
            .collect()
    }

    #[test]
    fn forget_subject_drops_the_cached_ring_of_a_destroyed_key_only() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        let sealed = root
            .admit_payload_key(binding, Some(subject(7)))
            .unwrap()
            .seal_subject_payload(subject(7), &aad(), b"alice")
            .unwrap();
        root.admit_payload_key(binding, Some(subject(8))).unwrap();
        drop(root);
        let ring = Arc::new(f.ring);
        let shared = Arc::new(SharedCustody(parking_lot::RwLock::new(custody)));
        let reader = GenerationReadKeys::open(
            identity(3),
            binding,
            Arc::clone(&ring),
            Arc::clone(&shared) as Arc<dyn GenerationKeyReader + Send + Sync>,
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();
        assert!(reader.holds_subject(subject(7)));
        assert!(reader.holds_subject(subject(8)));

        let destroyed = {
            let mut custody = shared.0.write();
            let mut root = GenerationRootKeys::new(identity(3), &mut custody, &ring).unwrap();
            root.destroy_subject_payload(&f.signer, binding, subject(7), 5)
                .unwrap()
        };
        assert!(destroyed.key_was_live());
        assert_eq!(
            destroyed.data_key().key_id,
            GenerationKeyScope::new(identity(3))
                .unwrap()
                .subject_data_key(subject(7))
        );
        // The destroyed key's ring is still cached: it still opens.
        assert_eq!(
            reader
                .open_subject_payload(subject(7), &aad(), &sealed)
                .unwrap()
                .as_slice(),
            b"alice"
        );

        reader.forget_subject(subject(7));
        assert_eq!(cached(&reader), vec![Some(subject(8))]);
        assert!(matches!(
            reader.open_subject_payload(subject(7), &aad(), &sealed),
            Err(MentionKeyError::NoSubjectKey)
        ));
        assert!(!reader.holds_subject(subject(7)));
        assert_eq!(cached(&reader), vec![Some(subject(8))]);
        assert_eq!(
            reader.subject_key_state(subject(7)),
            SubjectKeyState::Erased
        );
        assert_eq!(reader.subject_key_state(subject(8)), SubjectKeyState::Live);
        assert_eq!(
            reader.subject_key_state(subject(9)),
            SubjectKeyState::Unknown
        );
    }

    #[test]
    fn forget_subject_during_a_lookup_never_caches_the_ring_it_opened() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        root.admit_payload_key(binding, Some(subject(7))).unwrap();
        drop(root);
        let racing = Arc::new(ForgetsMidLookup {
            inner: SharedCustody(parking_lot::RwLock::new(custody)),
            reader: std::sync::OnceLock::new(),
            subject: subject(7),
        });
        let reader = Arc::new(
            GenerationReadKeys::open(
                identity(3),
                binding,
                Arc::new(f.ring),
                Arc::clone(&racing) as Arc<dyn GenerationKeyReader + Send + Sync>,
                NonZeroUsize::new(4).unwrap(),
            )
            .unwrap(),
        );
        racing.reader.set(Arc::downgrade(&reader)).unwrap();
        assert!(reader.holds_subject(subject(7)));
        assert!(cached(&reader).is_empty());
    }

    #[test]
    fn forget_subject_tombstone_reads_erased_through_entity_keys() {
        let f = Fixture::new();
        let mut custody = f.create();
        let binding = mint(&mut custody, &f.ring, identity(3));
        let mut root = GenerationRootKeys::new(identity(3), &mut custody, &f.ring).unwrap();
        for byte in [7, 8] {
            root.admit_payload_key(binding, Some(subject(byte)))
                .unwrap();
        }
        let first = root
            .destroy_subject_payload(&f.signer, binding, subject(7), 5)
            .unwrap();
        let repeat = root
            .destroy_subject_payload(&f.signer, binding, subject(7), 6)
            .unwrap();
        assert!(first.key_was_live());
        assert!(!repeat.key_was_live());
        assert_eq!(
            repeat.data_key().tombstone.recorded_at_unix_ms,
            first.data_key().tombstone.recorded_at_unix_ms
        );
        assert!(root.replay_payload_key(binding, Some(subject(7))).is_err());

        let keys = root.entity_keys(binding).unwrap();
        assert_eq!(keys.subject_key_state(subject(7)), SubjectKeyState::Erased);
        assert_eq!(keys.subject_key_state(subject(8)), SubjectKeyState::Live);
        assert_eq!(keys.subject_key_state(subject(9)), SubjectKeyState::Unknown);
        assert!(!keys.holds_subject(subject(7)));
        drop(keys);

        // Another generation's destruction of the same subject is not this
        // generation's tombstone.
        let other = mint(&mut custody, &f.ring, identity(4));
        let mut root = GenerationRootKeys::new(identity(4), &mut custody, &f.ring).unwrap();
        root.admit_payload_key(other, Some(subject(7))).unwrap();
        let keys = root.entity_keys(other).unwrap();
        assert_eq!(keys.subject_key_state(subject(7)), SubjectKeyState::Live);
    }
}
