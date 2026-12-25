//! Seals of one space generation's disk IVF chunks and manifests.
//!
//! A chunk of the space key domain is sealed under the space payload key and
//! a chunk of a subject's domain under that subject's data key, so destroying
//! a subject's key erases its codes. A manifest payload is sealed under the
//! space payload key. Each seal is bound to where it lives: a chunk to its
//! generation and to its pointer's segment and offset, a manifest to its
//! authenticated bytes. A seal moved anywhere else does not open.
//!
//! The storage framing nonce carries the key source's seal header: the seal's
//! nonce, then its key-encryption key id (u32 little-endian), then zero bytes.
//! A framing nonce with a nonzero tail does not open.

use std::fmt::Write as _;
use std::mem::size_of;

use brain_crypto::{KekId, SealedSecret};
use brain_metadata::{MentionKeyError, RowAad, SubjectDataKeys, SubjectKeyState};
use brain_storage::frames::FRAME_NONCE_BYTES;
use brain_storage::vector_index::{ChunkPointer, Manifest, ManifestDraft, SealedChunk};
use brain_storage::SpaceIdentity;

use super::disk_ivf::{
    ChunkKeys, ChunkOpenRefused, KeyDomain, ManifestOpenRefused, ManifestOpener,
};

/// The row class of a sealed chunk.
const CHUNK_PURPOSE: &str = "memory_ivf_chunk";
/// The row class of a sealed manifest payload.
const MANIFEST_PURPOSE: &str = "memory_ivf_manifest";

/// A sealed payload in the storage framing.
#[derive(Debug)]
pub struct FramedSeal {
    nonce: [u8; FRAME_NONCE_BYTES],
    sealed: Vec<u8>,
}

impl FramedSeal {
    /// The framing nonce the storage writer records.
    pub fn nonce(&self) -> &[u8; FRAME_NONCE_BYTES] {
        &self.nonce
    }

    /// The ciphertext with its authentication tag.
    pub fn sealed(&self) -> &[u8] {
        &self.sealed
    }
}

/// Why a chunk or manifest payload was not sealed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SealRefused {
    #[error("the domain's key is unavailable")]
    NoKey,
    #[error("the key source refused the seal")]
    Failed,
    #[error("the key source's seal header does not fit the framing nonce")]
    Header,
}

/// The payload keys of one space generation, as the disk IVF index seals and
/// opens its chunks and manifests with them.
pub struct SpaceIvfKeys<'k> {
    keys: &'k dyn SubjectDataKeys,
    identity: SpaceIdentity,
    namespace: String,
}

impl<'k> SpaceIvfKeys<'k> {
    /// `keys` must hold generation `identity`'s payload keys.
    pub fn new(keys: &'k dyn SubjectDataKeys, identity: SpaceIdentity) -> Self {
        Self {
            keys,
            identity,
            namespace: identity.namespace().to_string(),
        }
    }

    /// The generation whose keys these are.
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// Seal a chunk's plaintext under `domain`'s key for the chunk that will
    /// be appended at `offset` of segment `segment`.
    ///
    /// # Errors
    /// The domain's key is absent or the key source refuses the seal.
    pub fn seal_chunk(
        &self,
        domain: KeyDomain,
        segment: u64,
        offset: u64,
        plaintext: &[u8],
    ) -> Result<FramedSeal, SealRefused> {
        let aad = self.chunk_aad(segment, offset);
        let sealed = match domain {
            KeyDomain::Space => self.keys.seal_space_payload(&aad, plaintext),
            KeyDomain::Subject(subject) => self.keys.seal_subject_payload(subject, &aad, plaintext),
        };
        frame(sealed.map_err(seal_refused)?)
    }

    /// Seal a manifest payload under the space payload key, bound to the
    /// draft's authenticated bytes.
    ///
    /// # Errors
    /// The space payload key is absent or the key source refuses the seal.
    pub fn seal_manifest(
        &self,
        draft: &ManifestDraft,
        plaintext: &[u8],
    ) -> Result<FramedSeal, SealRefused> {
        let aad = self.manifest_aad(draft.authenticated_bytes());
        frame(
            self.keys
                .seal_space_payload(&aad, plaintext)
                .map_err(seal_refused)?,
        )
    }

    fn chunk_aad(&self, segment: u64, offset: u64) -> RowAad {
        let row = format!(
            "memory-ivf/{}/{}/{segment}:{offset}",
            self.identity.space().0,
            self.identity.generation(),
        );
        RowAad::new(self.namespace.clone(), row, CHUNK_PURPOSE)
    }

    fn manifest_aad(&self, authenticated: &[u8]) -> RowAad {
        // Two hex digits per byte.
        let mut row = String::with_capacity(2 * authenticated.len());
        for byte in authenticated {
            let _ = write!(row, "{byte:02x}");
        }
        RowAad::new(self.namespace.clone(), row, MANIFEST_PURPOSE)
    }
}

impl ChunkKeys for SpaceIvfKeys<'_> {
    fn state(&self, domain: KeyDomain) -> SubjectKeyState {
        match domain {
            KeyDomain::Space if self.keys.holds_space_payload_key() => SubjectKeyState::Live,
            KeyDomain::Space => SubjectKeyState::Unknown,
            KeyDomain::Subject(subject) => self.keys.subject_key_state(subject),
        }
    }

    fn open(
        &self,
        domain: KeyDomain,
        pointer: ChunkPointer,
        chunk: SealedChunk<'_>,
    ) -> Result<Vec<u8>, ChunkOpenRefused> {
        let secret = unframe(chunk.nonce(), chunk.sealed()).ok_or(ChunkOpenRefused::Unreadable)?;
        let aad = self.chunk_aad(pointer.segment(), pointer.offset());
        let opened = match domain {
            KeyDomain::Space => self.keys.open_space_payload(&aad, &secret),
            KeyDomain::Subject(subject) => self.keys.open_subject_payload(subject, &aad, &secret),
        };
        match opened {
            Ok(mut plaintext) => Ok(std::mem::take(&mut *plaintext)),
            Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => {
                Err(ChunkOpenRefused::NoKey)
            }
            Err(_) => Err(ChunkOpenRefused::Unreadable),
        }
    }
}

impl ManifestOpener for SpaceIvfKeys<'_> {
    fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
        let secret = unframe(manifest.nonce(), manifest.sealed_payload())
            .ok_or(ManifestOpenRefused::Unreadable)?;
        let aad = self.manifest_aad(manifest.authenticated_bytes());
        match self.keys.open_space_payload(&aad, &secret) {
            Ok(mut plaintext) => Ok(std::mem::take(&mut *plaintext)),
            Err(MentionKeyError::NoSpaceKey) => Err(ManifestOpenRefused::NoKey),
            Err(_) => Err(ManifestOpenRefused::Unreadable),
        }
    }
}

fn seal_refused(error: MentionKeyError) -> SealRefused {
    match error {
        MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey => SealRefused::NoKey,
        _ => SealRefused::Failed,
    }
}

fn frame(secret: SealedSecret) -> Result<FramedSeal, SealRefused> {
    let nonce_len = secret.nonce.len();
    let kek_end = nonce_len + size_of::<KekId>();
    if kek_end > FRAME_NONCE_BYTES {
        return Err(SealRefused::Header);
    }
    let mut nonce = [0; FRAME_NONCE_BYTES];
    nonce[..nonce_len].copy_from_slice(&secret.nonce);
    nonce[nonce_len..kek_end].copy_from_slice(&secret.kek_id.to_le_bytes());
    Ok(FramedSeal {
        nonce,
        sealed: secret.ciphertext,
    })
}

fn unframe(nonce: &[u8; FRAME_NONCE_BYTES], sealed: &[u8]) -> Option<SealedSecret> {
    let mut secret = SealedSecret {
        kek_id: 0,
        nonce: Default::default(),
        ciphertext: Vec::new(),
    };
    let (seal_nonce, rest) = nonce.split_at_checked(secret.nonce.len())?;
    let (kek, tail) = rest.split_at_checked(size_of::<KekId>())?;
    if tail.iter().any(|byte| *byte != 0) {
        return None;
    }
    secret.nonce.copy_from_slice(seal_nonce);
    secret.kek_id = KekId::from_le_bytes(kek.try_into().ok()?);
    secret.ciphertext = sealed.to_vec();
    Some(secret)
}

#[cfg(test)]
mod tests {
    use brain_core::{SpaceId, SubjectId};
    use brain_metadata::InMemoryEntityKeys;
    use brain_storage::layout::SpacePaths;
    use brain_storage::namespace_catalog::NamespaceUuid;
    use brain_storage::vector_index::ChunkSegmentWriter;

    use super::*;

    const SUBJECT: SubjectId = SubjectId::from_bytes([3; 16]);

    fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([7; 32]);
        keys.admit_subject(SUBJECT, [9; 32]);
        keys
    }

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId(uuid::Uuid::new_v4()),
            uuid::Uuid::new_v4(),
        )
        .unwrap()
    }

    /// One chunk segment of `identity`'s generation.
    struct Segment {
        _dir: tempfile::TempDir,
        paths: SpacePaths,
        writer: ChunkSegmentWriter,
    }

    impl Segment {
        fn new(identity: SpaceIdentity) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let paths = SpacePaths::at(dir.path(), identity.space());
            paths.ensure_dirs().unwrap();
            std::fs::create_dir_all(paths.memory_ivf_chunks()).unwrap();
            let writer = ChunkSegmentWriter::create(&paths, identity.space(), 0).unwrap();
            Self {
                _dir: dir,
                paths,
                writer,
            }
        }

        fn append(&mut self, seal: &FramedSeal) -> (ChunkPointer, Vec<u8>) {
            let pointer = self.writer.append(seal.nonce(), seal.sealed()).unwrap();
            self.writer.sync().unwrap();
            let segment = std::fs::read(self.paths.memory_ivf_chunk_segment(0)).unwrap();
            let framed =
                segment[pointer.offset() as usize..pointer.end().unwrap() as usize].to_vec();
            (pointer, framed)
        }
    }

    #[test]
    fn a_chunk_opens_only_at_the_pointer_it_was_sealed_for() {
        let keys = keys();
        let identity = identity();
        let ivf = SpaceIvfKeys::new(&keys, identity);
        let open = |ivf: &SpaceIvfKeys<'_>, domain, (pointer, framed): &(ChunkPointer, Vec<u8>)| {
            ChunkKeys::open(ivf, domain, *pointer, pointer.accept(framed).unwrap())
        };
        for domain in [KeyDomain::Space, KeyDomain::Subject(SUBJECT)] {
            let mut segment = Segment::new(identity);
            let first_offset = segment.writer.next_offset();
            let first = ivf.seal_chunk(domain, 0, first_offset, b"codes").unwrap();
            let first = segment.append(&first);
            assert_eq!(first.0.offset(), first_offset);
            let misplaced = ivf.seal_chunk(domain, 0, first_offset, b"codes").unwrap();
            let misplaced = segment.append(&misplaced);
            let at = segment.writer.next_offset();
            let placed = ivf.seal_chunk(domain, 0, at, b"codes").unwrap();
            let placed = segment.append(&placed);

            assert_eq!(open(&ivf, domain, &first).unwrap(), b"codes");
            assert_eq!(
                open(&ivf, domain, &misplaced).unwrap_err(),
                ChunkOpenRefused::Unreadable,
                "a chunk sealed for one pointer refuses at another"
            );
            assert_eq!(open(&ivf, domain, &placed).unwrap(), b"codes");
            let other = identity_in(identity);
            assert_eq!(
                open(&SpaceIvfKeys::new(&keys, other), domain, &first).unwrap_err(),
                ChunkOpenRefused::Unreadable,
                "a chunk sealed for one generation refuses in another"
            );
        }
    }

    /// Another generation of `identity`'s space.
    fn identity_in(identity: SpaceIdentity) -> SpaceIdentity {
        SpaceIdentity::new(identity.namespace(), identity.space(), uuid::Uuid::new_v4()).unwrap()
    }

    #[test]
    fn a_framing_nonce_with_a_nonzero_tail_refuses() {
        let keys = keys();
        let identity = identity();
        let ivf = SpaceIvfKeys::new(&keys, identity);
        let mut segment = Segment::new(identity);
        let at = segment.writer.next_offset();
        let sealed = ivf.seal_chunk(KeyDomain::Space, 0, at, b"codes").unwrap();
        let mut tampered = FramedSeal {
            nonce: *sealed.nonce(),
            sealed: sealed.sealed().to_vec(),
        };
        *tampered.nonce.last_mut().unwrap() = 1;
        let tampered = segment.append(&tampered);
        assert_eq!(tampered.0.offset(), at);
        let (pointer, framed) = &tampered;
        assert_eq!(
            ChunkKeys::open(
                &ivf,
                KeyDomain::Space,
                *pointer,
                pointer.accept(framed).unwrap()
            )
            .unwrap_err(),
            ChunkOpenRefused::Unreadable
        );

        let mut segment = Segment::new(identity);
        let (pointer, framed) = &segment.append(&sealed);
        assert_eq!(
            ChunkKeys::open(
                &ivf,
                KeyDomain::Space,
                *pointer,
                pointer.accept(framed).unwrap()
            )
            .unwrap(),
            b"codes"
        );
    }

    #[test]
    fn key_state_follows_the_domain_key() {
        let mut keys = keys();
        keys.destroy_subject(SUBJECT);
        let ivf = SpaceIvfKeys::new(&keys, identity());
        assert_eq!(ivf.state(KeyDomain::Space), SubjectKeyState::Live);
        assert_eq!(
            ivf.state(KeyDomain::Subject(SUBJECT)),
            SubjectKeyState::Erased
        );
        assert_eq!(
            ivf.state(KeyDomain::Subject(SubjectId::from_bytes([4; 16]))),
            SubjectKeyState::Unknown
        );
        let mut purged = InMemoryEntityKeys::new([7; 32]);
        purged.destroy_space();
        let ivf = SpaceIvfKeys::new(&purged, identity());
        assert_eq!(ivf.state(KeyDomain::Space), SubjectKeyState::Unknown);
    }
}
