//! Root observations for one checked physical generation. The caller owns
//! custody I/O, lifecycle authority and blocking execution; this facade opens
//! no files and attaches no graph or payload source.

use std::fmt::Write as _;

use brain_crypto::{
    Binding, CryptoError, GenerationBindingId, GenerationInputError, GenerationKeyNames,
    GenerationKeystore, GenerationProbe, GenerationRootProof, KeyId, KeyRing, KeystoreError,
    SealedSecret, Tombstone, WriteOnceReplica,
};
use brain_storage::SpaceIdentity;
use zeroize::Zeroizing;

use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys, SubjectId};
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

#[derive(Debug)]
pub enum GenerationKeyState {
    Live(GenerationKeySnapshot),
    Absent,
    Destroyed(GenerationKeyDestruction),
}

/// Borrows one existing custody owner for one scope; it never opens a second
/// store or selects a namespace/legacy fallback after an error.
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

fn payload_subject_name(subject: Option<SubjectId>) -> Option<String> {
    subject.map(|subject| {
        let mut name = String::with_capacity(32);
        for byte in subject.to_bytes() {
            let _ = write!(name, "{byte:02x}");
        }
        name
    })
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
