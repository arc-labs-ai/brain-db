//! The disk vector index's manifest: what one publication of the index holds.
//!
//! ```text
//! magic 8 | sequence u64 | binding 80 | chunk count u32 | chunk table (count × 24)
//!   | nonce 24 | sealed payload length u32 | sealed payload | CRC32C u32
//! ```
//!
//! All integers are little-endian. The binding names the generation the index
//! was built from: namespace, space and generation, the generation's records
//! file identity and the embedding model's fingerprint. The chunk table lists
//! every chunk the publication names. The sealed payload (centroids, list
//! directory, rotation seed, watermark) is the caller's, sealed under the space
//! key with [`ManifestDraft::authenticated_bytes`] as associated data, so the
//! binding and the chunk table are authenticated by the seal as well as by the
//! CRC32C trailer, which covers every byte before it.

use crate::frames::FRAME_NONCE_BYTES;
use crate::layout::SpaceIdentity;
use crate::GenerationFileIdentity;

use super::chunks::{ChunkPointer, CHUNK_POINTER_BYTES};

/// Magic at the head of every manifest.
pub const MANIFEST_MAGIC: [u8; 8] = *b"BRNIVFM\0";

const SEQUENCE_AT: usize = MANIFEST_MAGIC.len();
const BINDING_AT: usize = SEQUENCE_AT + core::mem::size_of::<u64>();
/// Bytes of one binding identifier: a UUID, a records file identity or a
/// model fingerprint.
const IDENTIFIER_BYTES: usize = 16;
/// Namespace, space, generation, records file identity and model fingerprint.
const BINDING_BYTES: usize = 5 * IDENTIFIER_BYTES;
const CHUNK_COUNT_AT: usize = BINDING_AT + BINDING_BYTES;
const CHUNK_TABLE_AT: usize = CHUNK_COUNT_AT + core::mem::size_of::<u32>();
const PAYLOAD_LEN_BYTES: usize = core::mem::size_of::<u32>();
const CRC_BYTES: usize = core::mem::size_of::<u32>();
/// The smallest manifest: no chunk and an empty payload.
const MANIFEST_MIN_BYTES: usize =
    CHUNK_TABLE_AT + FRAME_NONCE_BYTES + PAYLOAD_LEN_BYTES + CRC_BYTES;

/// The part of the binding that differs from the one the reader expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingField {
    Namespace,
    Space,
    Generation,
    Records,
    ModelFingerprint,
}

/// A manifest that cannot be read for this generation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest has {found} bytes; its layout needs {needed}")]
    Truncated { found: usize, needed: usize },
    #[error("manifest checksum failed")]
    Checksum,
    #[error("not a vector index manifest")]
    NotAManifest,
    #[error("manifest is bound to another {0:?}")]
    ForeignBinding(BindingField),
    #[error("manifest has {0} bytes past its sealed payload")]
    TrailingBytes(usize),
    #[error("manifest names {0} chunks; its count field holds at most u32::MAX")]
    TooManyChunks(usize),
    #[error("manifest payload has {0} bytes; its length field holds at most u32::MAX")]
    PayloadTooLarge(usize),
}

/// What an index is built from: one generation, its records file and the
/// embedding model whose vectors it encodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBinding {
    identity: SpaceIdentity,
    records: GenerationFileIdentity,
    model_fingerprint: [u8; IDENTIFIER_BYTES],
}

impl IndexBinding {
    #[must_use]
    pub const fn new(
        identity: SpaceIdentity,
        records: GenerationFileIdentity,
        model_fingerprint: [u8; IDENTIFIER_BYTES],
    ) -> Self {
        Self {
            identity,
            records,
            model_fingerprint,
        }
    }

    #[must_use]
    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    fn to_bytes(self) -> [u8; BINDING_BYTES] {
        let fields = [
            *self.identity.namespace().as_bytes(),
            *self.identity.space().0.as_bytes(),
            *self.identity.generation().as_bytes(),
            self.records.as_bytes(),
            self.model_fingerprint,
        ];
        let mut raw = [0; BINDING_BYTES];
        for (slot, field) in raw
            .as_chunks_mut::<IDENTIFIER_BYTES>()
            .0
            .iter_mut()
            .zip(fields)
        {
            *slot = field;
        }
        raw
    }

    /// The first field of `raw` that differs from this binding.
    fn mismatch(self, raw: &[u8]) -> Option<BindingField> {
        let expected = self.to_bytes();
        [
            BindingField::Namespace,
            BindingField::Space,
            BindingField::Generation,
            BindingField::Records,
            BindingField::ModelFingerprint,
        ]
        .into_iter()
        .zip(
            expected
                .as_chunks::<IDENTIFIER_BYTES>()
                .0
                .iter()
                .zip(raw.as_chunks::<IDENTIFIER_BYTES>().0),
        )
        .find_map(|(field, (want, found))| (want != found).then_some(field))
    }
}

/// A manifest whose chunk table is fixed and whose payload is not sealed yet.
#[derive(Debug, Clone)]
pub struct ManifestDraft {
    authenticated: Vec<u8>,
    chunks: Vec<ChunkPointer>,
    sequence: u64,
}

impl ManifestDraft {
    /// Lay out the authenticated prefix of manifest `sequence`.
    pub fn new(
        sequence: u64,
        binding: IndexBinding,
        chunks: Vec<ChunkPointer>,
    ) -> Result<Self, ManifestError> {
        let count =
            u32::try_from(chunks.len()).map_err(|_| ManifestError::TooManyChunks(chunks.len()))?;
        let mut authenticated = Vec::with_capacity(
            CHUNK_TABLE_AT.saturating_add(chunks.len().saturating_mul(CHUNK_POINTER_BYTES)),
        );
        authenticated.extend_from_slice(&MANIFEST_MAGIC);
        authenticated.extend_from_slice(&sequence.to_le_bytes());
        authenticated.extend_from_slice(&binding.to_bytes());
        authenticated.extend_from_slice(&count.to_le_bytes());
        for pointer in &chunks {
            authenticated.extend_from_slice(&pointer.to_bytes());
        }
        Ok(Self {
            authenticated,
            chunks,
            sequence,
        })
    }

    /// The bytes the caller's seal must authenticate as associated data.
    #[must_use]
    pub fn authenticated_bytes(&self) -> &[u8] {
        &self.authenticated
    }

    /// Complete the manifest with the caller's sealed payload.
    pub fn finish(
        self,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<Manifest, ManifestError> {
        let sealed_len = u32::try_from(sealed.len())
            .map_err(|_| ManifestError::PayloadTooLarge(sealed.len()))?;
        let payload_at = self.authenticated.len() + FRAME_NONCE_BYTES + PAYLOAD_LEN_BYTES;
        let mut bytes = self.authenticated;
        bytes.reserve(FRAME_NONCE_BYTES + PAYLOAD_LEN_BYTES + sealed.len() + CRC_BYTES);
        bytes.extend_from_slice(nonce);
        bytes.extend_from_slice(&sealed_len.to_le_bytes());
        bytes.extend_from_slice(sealed);
        let crc = crc32c::crc32c(&bytes);
        bytes.extend_from_slice(&crc.to_le_bytes());
        Ok(Manifest {
            bytes,
            chunks: self.chunks,
            nonce: *nonce,
            sequence: self.sequence,
            payload_at,
        })
    }
}

/// One whole manifest, either finished by its writer or read back and checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    bytes: Vec<u8>,
    chunks: Vec<ChunkPointer>,
    nonce: [u8; FRAME_NONCE_BYTES],
    sequence: u64,
    payload_at: usize,
}

impl Manifest {
    /// Parse a manifest and refuse one that is damaged or built for anything
    /// but `binding`.
    ///
    /// The checksum is checked before any field is trusted; the binding is
    /// checked before the chunk table is read.
    pub fn decode(bytes: Vec<u8>, binding: &IndexBinding) -> Result<Self, ManifestError> {
        let found = bytes.len();
        if found < MANIFEST_MIN_BYTES {
            return Err(ManifestError::Truncated {
                found,
                needed: MANIFEST_MIN_BYTES,
            });
        }
        let (body, trailer) = bytes.split_at(found - CRC_BYTES);
        let mut stored = [0; CRC_BYTES];
        stored.copy_from_slice(trailer);
        if crc32c::crc32c(body) != u32::from_le_bytes(stored) {
            return Err(ManifestError::Checksum);
        }
        if body[..SEQUENCE_AT] != MANIFEST_MAGIC {
            return Err(ManifestError::NotAManifest);
        }
        if let Some(field) = binding.mismatch(&body[BINDING_AT..CHUNK_COUNT_AT]) {
            return Err(ManifestError::ForeignBinding(field));
        }
        let mut sequence = [0; 8];
        sequence.copy_from_slice(&body[SEQUENCE_AT..BINDING_AT]);
        let mut count = [0; 4];
        count.copy_from_slice(&body[CHUNK_COUNT_AT..CHUNK_TABLE_AT]);
        let count = u32::from_le_bytes(count) as usize;
        let nonce_at = count
            .checked_mul(CHUNK_POINTER_BYTES)
            .and_then(|table| table.checked_add(CHUNK_TABLE_AT))
            .filter(|at| {
                at.checked_add(FRAME_NONCE_BYTES + PAYLOAD_LEN_BYTES)
                    .is_some_and(|end| end <= body.len())
            })
            .ok_or(ManifestError::Truncated {
                found,
                needed: MANIFEST_MIN_BYTES
                    .saturating_add(count.saturating_mul(CHUNK_POINTER_BYTES)),
            })?;
        let chunks = body[CHUNK_TABLE_AT..nonce_at]
            .as_chunks::<CHUNK_POINTER_BYTES>()
            .0
            .iter()
            .map(ChunkPointer::from_bytes)
            .collect();
        let mut nonce = [0; FRAME_NONCE_BYTES];
        let length_at = nonce_at + FRAME_NONCE_BYTES;
        nonce.copy_from_slice(&body[nonce_at..length_at]);
        let payload_at = length_at + PAYLOAD_LEN_BYTES;
        let mut length = [0; PAYLOAD_LEN_BYTES];
        length.copy_from_slice(&body[length_at..payload_at]);
        let payload_end = payload_at.saturating_add(u32::from_le_bytes(length) as usize);
        if payload_end > body.len() {
            return Err(ManifestError::Truncated {
                found,
                needed: payload_end.saturating_add(CRC_BYTES),
            });
        }
        if payload_end < body.len() {
            return Err(ManifestError::TrailingBytes(body.len() - payload_end));
        }
        Ok(Self {
            chunks,
            nonce,
            sequence: u64::from_le_bytes(sequence),
            payload_at,
            bytes,
        })
    }

    /// The publication order of this manifest within its index.
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Every chunk this manifest publishes, in table order.
    #[must_use]
    pub fn chunks(&self) -> &[ChunkPointer] {
        &self.chunks
    }

    /// The bytes the payload's seal authenticates as associated data.
    #[must_use]
    pub fn authenticated_bytes(&self) -> &[u8] {
        &self.bytes[..self.payload_at - FRAME_NONCE_BYTES - PAYLOAD_LEN_BYTES]
    }

    /// The nonce the payload was sealed under.
    #[must_use]
    pub const fn nonce(&self) -> &[u8; FRAME_NONCE_BYTES] {
        &self.nonce
    }

    /// The caller's sealed payload, authentication tag included.
    #[must_use]
    pub fn sealed_payload(&self) -> &[u8] {
        &self.bytes[self.payload_at..self.bytes.len() - CRC_BYTES]
    }

    /// The manifest exactly as it is stored.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Whether this manifest was built for `binding`.
    #[must_use]
    pub fn is_bound_to(&self, binding: &IndexBinding) -> bool {
        binding
            .mismatch(&self.bytes[BINDING_AT..CHUNK_COUNT_AT])
            .is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespace_catalog::NamespaceUuid;

    fn binding() -> IndexBinding {
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::new_v4()),
            uuid::Uuid::new_v4(),
        )
        .unwrap();
        IndexBinding::new(identity, GenerationFileIdentity::mint(), [3; 16])
    }

    /// A finished manifest reads back field for field, so the chunks and the
    /// sealed payload a reader opens are the ones the writer published.
    #[test]
    fn a_manifest_reads_back_as_written() {
        let binding = binding();
        let chunks = vec![ChunkPointer::from_bytes(&[9; CHUNK_POINTER_BYTES])];
        let draft = ManifestDraft::new(5, binding, chunks.clone()).unwrap();
        let aad = draft.authenticated_bytes().to_vec();
        let manifest = draft
            .finish(&[4; FRAME_NONCE_BYTES], b"sealed payload")
            .unwrap();
        let read = Manifest::decode(manifest.as_bytes().to_vec(), &binding).unwrap();
        assert_eq!(read, manifest);
        assert_eq!(read.sequence(), 5);
        assert_eq!(read.chunks(), chunks.as_slice());
        assert_eq!(read.authenticated_bytes(), aad.as_slice());
        assert_eq!(read.nonce(), &[4; FRAME_NONCE_BYTES]);
        assert_eq!(read.sealed_payload(), b"sealed payload");
    }
}
