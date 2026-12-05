//! Root observations for one checked physical generation. The caller owns
//! custody I/O, lifecycle authority and blocking execution; this facade opens
//! no files and attaches no graph or payload source.

use std::fmt::Write as _;

use brain_crypto::{
    GenerationBindingId, GenerationInputError, GenerationKeyNames, GenerationKeystore,
    GenerationProbe, GenerationRootProof, KeyId, KeyRing, KeystoreError, SealedSecret, Tombstone,
    WriteOnceReplica,
};
use brain_storage::SpaceIdentity;
use zeroize::Zeroizing;

use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys, SubjectId};

#[derive(Debug, thiserror::Error)]
pub enum GenerationKeyError {
    #[error("generation key names: {0}")]
    Names(#[from] GenerationInputError),
    #[error("generation root custody: {0}")]
    Custody(#[from] KeystoreError),
    #[error("authenticated generation key proof has a different owner")]
    ScopeMismatch,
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
        let space = format!("space-v2/{}/{}", identity.space().0, identity.generation());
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

    /// Load only the existing payload key named by this admitted record.
    pub fn replay_payload_key(
        &self,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<ReplayPayloadKey, GenerationKeyError> {
        let subject_name = subject.map(|subject| {
            let mut name = String::with_capacity(32);
            for byte in subject.to_bytes() {
                let _ = write!(name, "{byte:02x}");
            }
            name
        });
        let ring = self.custody.payload_ring(
            self.ring,
            self.scope.names(),
            binding,
            subject_name.as_deref(),
        )?;
        Ok(ReplayPayloadKey { subject, ring })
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

/// The replay owner's key for a single admitted record.
pub struct ReplayPayloadKey {
    subject: Option<SubjectId>,
    ring: KeyRing,
}

impl SubjectDataKeys for ReplayPayloadKey {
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
