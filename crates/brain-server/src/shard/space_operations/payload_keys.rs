//! The payload rings one write commits under.

use brain_core::SubjectId;
use brain_crypto::{GenerationBindingId, SealedSecret, WriteOnceReplica};
use brain_metadata::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use brain_metadata::{GenerationKeyError, GenerationPayloadKey, GenerationRootKeys};
use zeroize::Zeroizing;

/// The keys one write commits under: the subject's payload ring, or the
/// space payload ring for a write naming no subject, plus the space payload
/// ring that seals the generation's lexical term key. Subject operations
/// answer from the subject ring; space operations from the space ring.
pub struct PayloadKeys {
    primary: GenerationPayloadKey,
    space: Option<GenerationPayloadKey>,
}

impl PayloadKeys {
    /// Admit the subject's ring and the space ring for a live write. The
    /// space ring is minted on the generation's first write.
    pub fn admit<R: WriteOnceReplica>(
        source: &mut GenerationRootKeys<'_, R>,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<Self, GenerationKeyError> {
        let primary = source.admit_payload_key(binding, subject)?;
        let space = match subject {
            Some(_) => Some(source.admit_payload_key(binding, None)?),
            None => None,
        };
        Ok(Self { primary, space })
    }

    /// Open the existing rings for a replayed record. Never mints: a ring
    /// that cannot be opened is the error.
    pub fn replay<R: WriteOnceReplica>(
        source: &GenerationRootKeys<'_, R>,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<Self, GenerationKeyError> {
        let primary = source.replay_payload_key(binding, subject)?;
        let space = match subject {
            Some(_) => Some(source.replay_payload_key(binding, None)?),
            None => None,
        };
        Ok(Self { primary, space })
    }

    fn space_ring(&self) -> Option<&GenerationPayloadKey> {
        if self.primary.holds_space_payload_key() {
            Some(&self.primary)
        } else {
            self.space.as_ref()
        }
    }
}

impl SubjectDataKeys for PayloadKeys {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.primary.holds_subject(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.primary.seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.primary.open_subject_payload(subject, aad, sealed)
    }

    fn holds_space_payload_key(&self) -> bool {
        self.space_ring().is_some()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.space_ring()
            .ok_or(MentionKeyError::NoSpaceKey)?
            .seal_space_payload(aad, plaintext)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.space_ring()
            .ok_or(MentionKeyError::NoSpaceKey)?
            .open_space_payload(aad, sealed)
    }
}
