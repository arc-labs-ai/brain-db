//! The disk vector index's manifest: what one publication of the index holds.
//!
//! ```text
//! magic 8 | sequence u64 | binding 80 | kind u8 | base sequence u64
//!   base (kind 0):  chunk count u32 | chunk table (count × 24)
//!   delta (kind 1): added count u32 | added table (count × 24)
//!                 | retired count u32 | retired table (count × 24)
//! nonce 24 | sealed payload length u32 | sealed payload | CRC32C u32
//! ```
//!
//! All integers are little-endian. The binding names the generation the index
//! was built from: namespace, space and generation, the generation's records
//! file identity and the embedding model's fingerprint. A base names its own
//! sequence and every live chunk. A delta names its base and only the chunks
//! it adds or retires. The caller's sealed payload describes the whole index
//! for a base and only the changed lists for a delta. Its seal authenticates
//! everything before the nonce using [`ManifestDraft::authenticated_bytes`].
//! The CRC32C trailer covers every byte before it.

use std::collections::HashSet;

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
/// The kind follows the binding and occupies one byte.
const KIND_AT: usize = BINDING_AT + BINDING_BYTES;
const BASE_SEQUENCE_AT: usize = KIND_AT + core::mem::size_of::<u8>();
/// The first count follows the u64 base sequence.
const CHUNK_COUNT_AT: usize = BASE_SEQUENCE_AT + core::mem::size_of::<u64>();
/// Each chunk table starts with a u32 count.
const CHUNK_COUNT_BYTES: usize = core::mem::size_of::<u32>();
const PAYLOAD_LEN_BYTES: usize = core::mem::size_of::<u32>();
const CRC_BYTES: usize = core::mem::size_of::<u32>();
/// A table ends before the nonce, length, and checksum, even for an empty payload.
const SUFFIX_MIN_BYTES: usize = FRAME_NONCE_BYTES + PAYLOAD_LEN_BYTES + CRC_BYTES;
/// The smallest manifest: a base with an empty table and payload.
const MANIFEST_MIN_BYTES: usize = CHUNK_COUNT_AT + CHUNK_COUNT_BYTES + SUFFIX_MIN_BYTES;

/// Whether a publication supplies the full view or changes an existing base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestKind {
    Base,
    Delta { base: u64 },
}

impl ManifestKind {
    fn check_sequence(self, sequence: u64) -> Result<(), ManifestError> {
        if let Self::Delta { base } = self {
            if base >= sequence {
                return Err(ManifestError::BaseNotBefore { base, sequence });
            }
        }
        Ok(())
    }
}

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
    #[error("unknown manifest kind {0}")]
    UnknownKind(u8),
    #[error("base manifest {sequence} names base sequence {base}")]
    BaseSequenceMismatch { base: u64, sequence: u64 },
    #[error("delta {sequence} must follow its base {base}")]
    BaseNotBefore { base: u64, sequence: u64 },
    #[error("chunk {0:?} is already named")]
    DuplicateChunk(ChunkPointer),
    #[error("a manifest chain must start with a base")]
    NotABase,
    #[error("manifest naming base {base} is not a delta of base {expected}")]
    ForeignBase { base: u64, expected: u64 },
    #[error("delta {sequence} must follow the newest manifest {newest}")]
    SequenceNotAfter { sequence: u64, newest: u64 },
    #[error("delta retires unknown chunk {0:?}")]
    RetiresUnknownChunk(ChunkPointer),
    #[error("manifest named {named} carries sequence {found}")]
    SequenceMismatch { named: u64, found: u64 },
    #[error("the manifest batch has no starting base")]
    NoBase,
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
        binding_mismatch(&self.to_bytes(), raw)
    }
}

fn binding_mismatch(expected: &[u8], raw: &[u8]) -> Option<BindingField> {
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

/// A manifest whose chunk table is fixed and whose payload is not sealed yet.
#[derive(Debug, Clone)]
pub struct ManifestDraft {
    authenticated: Vec<u8>,
    kind: ManifestKind,
    added: Vec<ChunkPointer>,
    retired: Vec<ChunkPointer>,
    sequence: u64,
}

impl ManifestDraft {
    /// Lay out a base manifest with every chunk in the view.
    pub fn base(
        sequence: u64,
        binding: IndexBinding,
        chunks: Vec<ChunkPointer>,
    ) -> Result<Self, ManifestError> {
        Self::build(sequence, binding, ManifestKind::Base, chunks, Vec::new())
    }

    /// Lay out a delta with only the added and retired chunks.
    pub fn delta(
        sequence: u64,
        base: u64,
        binding: IndexBinding,
        added: Vec<ChunkPointer>,
        retired: Vec<ChunkPointer>,
    ) -> Result<Self, ManifestError> {
        Self::build(
            sequence,
            binding,
            ManifestKind::Delta { base },
            added,
            retired,
        )
    }

    fn build(
        sequence: u64,
        binding: IndexBinding,
        kind: ManifestKind,
        added: Vec<ChunkPointer>,
        retired: Vec<ChunkPointer>,
    ) -> Result<Self, ManifestError> {
        kind.check_sequence(sequence)?;
        let added_count = table_count(&added)?;
        let retired_count = table_count(&retired)?;
        check_unique(&added, &retired)?;
        let mut authenticated = Vec::with_capacity(
            CHUNK_COUNT_AT
                + CHUNK_COUNT_BYTES
                + (added.len() + retired.len()) * CHUNK_POINTER_BYTES
                + if kind == ManifestKind::Base {
                    0
                } else {
                    CHUNK_COUNT_BYTES
                },
        );
        authenticated.extend_from_slice(&MANIFEST_MAGIC);
        authenticated.extend_from_slice(&sequence.to_le_bytes());
        authenticated.extend_from_slice(&binding.to_bytes());
        match kind {
            ManifestKind::Base => {
                authenticated.push(0);
                authenticated.extend_from_slice(&sequence.to_le_bytes());
                write_table(&mut authenticated, added_count, &added);
            }
            ManifestKind::Delta { base } => {
                authenticated.push(1);
                authenticated.extend_from_slice(&base.to_le_bytes());
                write_table(&mut authenticated, added_count, &added);
                write_table(&mut authenticated, retired_count, &retired);
            }
        }
        Ok(Self {
            authenticated,
            kind,
            added,
            retired,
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
            kind: self.kind,
            added: self.added,
            retired: self.retired,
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
    kind: ManifestKind,
    added: Vec<ChunkPointer>,
    retired: Vec<ChunkPointer>,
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
        if let Some(field) = binding.mismatch(&body[BINDING_AT..KIND_AT]) {
            return Err(ManifestError::ForeignBinding(field));
        }
        let mut sequence = [0; 8];
        sequence.copy_from_slice(&body[SEQUENCE_AT..BINDING_AT]);
        let sequence = u64::from_le_bytes(sequence);
        let mut base = [0; 8];
        base.copy_from_slice(&body[BASE_SEQUENCE_AT..CHUNK_COUNT_AT]);
        let base = u64::from_le_bytes(base);
        let kind = match body[KIND_AT] {
            0 if base == sequence => ManifestKind::Base,
            0 => return Err(ManifestError::BaseSequenceMismatch { base, sequence }),
            1 => ManifestKind::Delta { base },
            tag => return Err(ManifestError::UnknownKind(tag)),
        };
        kind.check_sequence(sequence)?;
        let (added, after_added) = read_table(
            body,
            CHUNK_COUNT_AT,
            matches!(kind, ManifestKind::Delta { .. }),
        )?;
        let (retired, nonce_at) = match kind {
            ManifestKind::Base => (Vec::new(), after_added),
            ManifestKind::Delta { .. } => read_table(body, after_added, false)?,
        };
        check_unique(&added, &retired)?;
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
            kind,
            added,
            retired,
            nonce,
            sequence,
            payload_at,
            bytes,
        })
    }

    /// The publication order of this manifest within its index.
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Whether this is a base or a delta, and which base the delta extends.
    #[must_use]
    pub const fn kind(&self) -> ManifestKind {
        self.kind
    }

    /// The chunks added by this publication, in table order. A base adds all
    /// its chunks.
    #[must_use]
    pub fn added(&self) -> &[ChunkPointer] {
        &self.added
    }

    /// The chunks retired by this delta, in table order. A base has none.
    #[must_use]
    pub fn retired(&self) -> &[ChunkPointer] {
        &self.retired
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
        binding.mismatch(self.binding_bytes()).is_none()
    }

    fn binding_bytes(&self) -> &[u8] {
        &self.bytes[BINDING_AT..KIND_AT]
    }
}

fn table_count(chunks: &[ChunkPointer]) -> Result<u32, ManifestError> {
    u32::try_from(chunks.len()).map_err(|_| ManifestError::TooManyChunks(chunks.len()))
}

fn write_table(bytes: &mut Vec<u8>, count: u32, chunks: &[ChunkPointer]) {
    bytes.extend_from_slice(&count.to_le_bytes());
    for pointer in chunks {
        bytes.extend_from_slice(&pointer.to_bytes());
    }
}

fn read_table(
    body: &[u8],
    count_at: usize,
    following_table: bool,
) -> Result<(Vec<ChunkPointer>, usize), ManifestError> {
    let table_at = count_at + CHUNK_COUNT_BYTES;
    let mut count = [0; CHUNK_COUNT_BYTES];
    count.copy_from_slice(&body[count_at..table_at]);
    let count = u32::from_le_bytes(count) as usize;
    let table_end = table_at.saturating_add(count.saturating_mul(CHUNK_POINTER_BYTES));
    let needed = table_end
        .saturating_add(SUFFIX_MIN_BYTES + usize::from(following_table) * CHUNK_COUNT_BYTES);
    if needed - CRC_BYTES > body.len() {
        return Err(ManifestError::Truncated {
            found: body.len() + CRC_BYTES,
            needed,
        });
    }
    let chunks = body[table_at..table_end]
        .as_chunks::<CHUNK_POINTER_BYTES>()
        .0
        .iter()
        .map(ChunkPointer::from_bytes)
        .collect();
    Ok((chunks, table_end))
}

fn check_unique(added: &[ChunkPointer], retired: &[ChunkPointer]) -> Result<(), ManifestError> {
    let mut seen = HashSet::with_capacity(added.len() + retired.len());
    for pointer in added.iter().chain(retired) {
        if !seen.insert(pointer) {
            return Err(ManifestError::DuplicateChunk(*pointer));
        }
    }
    Ok(())
}

pub fn decode_named(
    named: u64,
    bytes: Vec<u8>,
    binding: &IndexBinding,
) -> Result<Manifest, ManifestError> {
    let manifest = Manifest::decode(bytes, binding)?;
    let found = manifest.sequence();
    if found != named {
        return Err(ManifestError::SequenceMismatch { named, found });
    }
    Ok(manifest)
}

/// One published view: a base followed by the deltas that extend it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestChain {
    base: Manifest,
    deltas: Vec<Manifest>,
    chunks: Vec<ChunkPointer>,
    delta_bytes: usize,
}

impl ManifestChain {
    pub fn new(base: Manifest) -> Result<Self, ManifestError> {
        if base.kind() != ManifestKind::Base {
            return Err(ManifestError::NotABase);
        }
        let mut chunks = base.added().to_vec();
        chunks.sort_unstable();
        Ok(Self {
            base,
            deltas: Vec::new(),
            chunks,
            delta_bytes: 0,
        })
    }

    /// Check whether a delta can extend this view without changing the chain.
    pub fn check_apply(&self, delta: &Manifest) -> Result<(), ManifestError> {
        let expected = self.base.sequence();
        if delta.kind() != (ManifestKind::Delta { base: expected }) {
            let base = match delta.kind() {
                ManifestKind::Base => delta.sequence(),
                ManifestKind::Delta { base } => base,
            };
            return Err(ManifestError::ForeignBase { base, expected });
        }
        let sequence = delta.sequence();
        let newest = self.sequence();
        if sequence <= newest {
            return Err(ManifestError::SequenceNotAfter { sequence, newest });
        }
        if let Some(field) = binding_mismatch(self.base.binding_bytes(), delta.binding_bytes()) {
            return Err(ManifestError::ForeignBinding(field));
        }
        for pointer in delta.retired() {
            if self.chunks.binary_search(pointer).is_err() {
                return Err(ManifestError::RetiresUnknownChunk(*pointer));
            }
        }
        for pointer in delta.added() {
            if self.chunks.binary_search(pointer).is_ok() {
                return Err(ManifestError::DuplicateChunk(*pointer));
            }
        }
        Ok(())
    }

    /// Extend the view atomically in memory. A refused delta leaves it intact.
    /// Validation takes O(change · log view). Rebuilding the sorted view takes
    /// O(view + change · log change) with one exact-capacity output allocation.
    pub fn apply(&mut self, delta: Manifest) -> Result<(), ManifestError> {
        self.check_apply(&delta)?;

        let mut retired = delta.retired().to_vec();
        let mut added = delta.added().to_vec();
        retired.sort_unstable();
        added.sort_unstable();

        let final_len = self.chunks.len() - retired.len() + added.len();
        let mut chunks = Vec::with_capacity(final_len);
        let mut retired = retired.as_slice();
        let mut added = added.as_slice();
        for pointer in &self.chunks {
            if retired.first() == Some(pointer) {
                retired = &retired[1..];
                continue;
            }
            while let Some((addition, remaining)) = added.split_first() {
                if addition >= pointer {
                    break;
                }
                chunks.push(*addition);
                added = remaining;
            }
            chunks.push(*pointer);
        }
        chunks.extend_from_slice(added);
        self.chunks = chunks;
        self.delta_bytes += delta.as_bytes().len();
        self.deltas.push(delta);
        Ok(())
    }

    #[must_use]
    pub const fn base(&self) -> &Manifest {
        &self.base
    }

    #[must_use]
    pub fn deltas(&self) -> &[Manifest] {
        &self.deltas
    }

    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.deltas.last().unwrap_or(&self.base).sequence()
    }

    /// The effective chunk set, sorted by pointer.
    #[must_use]
    pub fn chunks(&self) -> &[ChunkPointer] {
        &self.chunks
    }

    /// The base followed by its deltas, in sequence order.
    pub fn manifests(&self) -> impl Iterator<Item = &Manifest> {
        std::iter::once(&self.base).chain(&self.deltas)
    }

    #[must_use]
    pub const fn delta_bytes(&self) -> usize {
        self.delta_bytes
    }

    #[must_use]
    pub fn base_bytes(&self) -> usize {
        self.base.as_bytes().len()
    }

    /// Require a base once its deltas occupy at least as many bytes as it does.
    #[must_use]
    pub fn next_kind(&self) -> ManifestKind {
        // At each rebase the accumulated changes have at least doubled the
        // bytes carried by the base. Those delta bytes pay for the rewrite
        // (base plus changes), bounding total manifest bytes per byte of change.
        if self.delta_bytes() >= self.base_bytes() {
            ManifestKind::Base
        } else {
            ManifestKind::Delta {
                base: self.base.sequence(),
            }
        }
    }

    /// Assemble one view from a batch of named manifest bytes, without I/O.
    pub fn decode(
        mut reads: Vec<(u64, Vec<u8>)>,
        binding: &IndexBinding,
    ) -> Result<Self, ManifestError> {
        reads.sort_unstable_by_key(|(sequence, _)| *sequence);
        let mut manifests = reads
            .into_iter()
            .map(|(named, bytes)| decode_named(named, bytes, binding));
        let base = manifests.next().ok_or(ManifestError::NoBase)??;
        let mut chain = Self::new(base).map_err(|_| ManifestError::NoBase)?;
        for delta in manifests {
            chain.apply(delta?)?;
        }
        Ok(chain)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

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
        let draft = ManifestDraft::base(5, binding, chunks.clone()).unwrap();
        let aad = draft.authenticated_bytes().to_vec();
        let manifest = draft
            .finish(&[4; FRAME_NONCE_BYTES], b"sealed payload")
            .unwrap();
        let read = Manifest::decode(manifest.as_bytes().to_vec(), &binding).unwrap();
        assert_eq!(read, manifest);
        assert_eq!(read.sequence(), 5);
        assert_eq!(read.kind(), ManifestKind::Base);
        assert_eq!(read.added(), chunks.as_slice());
        assert!(read.retired().is_empty());
        assert_eq!(read.authenticated_bytes(), aad.as_slice());
        assert_eq!(read.nonce(), &[4; FRAME_NONCE_BYTES]);
        assert_eq!(read.sealed_payload(), b"sealed payload");
    }

    #[test]
    fn a_delta_manifest_reads_back_as_written() {
        let binding = binding();
        let added = ChunkPointer::from_bytes(&[9; CHUNK_POINTER_BYTES]);
        let retired = ChunkPointer::from_bytes(&[8; CHUNK_POINTER_BYTES]);
        let draft = ManifestDraft::delta(7, 5, binding, vec![added], vec![retired]).unwrap();
        let aad = draft.authenticated_bytes().to_vec();
        let manifest = draft
            .finish(&[4; FRAME_NONCE_BYTES], b"changed lists")
            .unwrap();
        let read = Manifest::decode(manifest.as_bytes().to_vec(), &binding).unwrap();
        assert_eq!(read, manifest);
        assert_eq!(read.sequence(), 7);
        assert_eq!(read.kind(), ManifestKind::Delta { base: 5 });
        assert_eq!(read.added(), &[added]);
        assert_eq!(read.retired(), &[retired]);
        assert_eq!(read.authenticated_bytes(), aad);
        assert_eq!(read.nonce(), &[4; FRAME_NONCE_BYTES]);
        assert_eq!(read.sealed_payload(), b"changed lists");
    }

    #[test]
    fn drafts_and_decoding_refuse_invalid_base_sequences_and_duplicate_pointers() {
        let binding = binding();
        let added = ChunkPointer::from_bytes(&[9; CHUNK_POINTER_BYTES]);
        let retired = ChunkPointer::from_bytes(&[8; CHUNK_POINTER_BYTES]);
        let duplicate = ManifestError::DuplicateChunk(added);
        let invalid_base = ManifestError::BaseNotBefore {
            base: 7,
            sequence: 7,
        };
        assert_eq!(
            ManifestDraft::base(7, binding, vec![added, added]).unwrap_err(),
            duplicate
        );
        for (a, r) in [
            (vec![added, added], vec![]),
            (vec![], vec![added, added]),
            (vec![added], vec![added]),
        ] {
            assert_eq!(
                ManifestDraft::delta(7, 5, binding, a, r).unwrap_err(),
                duplicate
            );
        }
        assert_eq!(
            ManifestDraft::delta(7, 7, binding, vec![], vec![]).unwrap_err(),
            invalid_base
        );

        let valid = ManifestDraft::delta(7, 5, binding, vec![added], vec![retired])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        let retired_at = CHUNK_COUNT_AT + 2 * CHUNK_COUNT_BYTES + CHUNK_POINTER_BYTES;
        for (at, field, expected) in [
            (BASE_SEQUENCE_AT, 7_u64.to_le_bytes().to_vec(), invalid_base),
            (retired_at, added.to_bytes().to_vec(), duplicate),
        ] {
            let mut bytes = valid.as_bytes().to_vec();
            bytes[at..at + field.len()].copy_from_slice(&field);
            let crc_at = bytes.len() - CRC_BYTES;
            let crc = crc32c::crc32c(&bytes[..crc_at]);
            bytes[crc_at..].copy_from_slice(&crc.to_le_bytes());
            assert_eq!(Manifest::decode(bytes, &binding).unwrap_err(), expected);
        }
    }

    #[test]
    fn applying_a_delta_keeps_the_view_sorted_and_exact() {
        let binding = binding();
        let pointer = |byte| ChunkPointer::from_bytes(&[byte; CHUNK_POINTER_BYTES]);
        let initial = [8, 2, 4, 6, 10].map(pointer);
        let added = [11, 7, 1, 3].map(pointer);
        let retired = [10, 4, 2].map(pointer);
        let base = ManifestDraft::base(1, binding, initial.to_vec())
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        let delta = ManifestDraft::delta(2, 1, binding, added.to_vec(), retired.to_vec())
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();

        let mut model = BTreeSet::from(initial);
        for pointer in retired {
            assert!(model.remove(&pointer));
        }
        model.extend(added);
        let expected: Vec<_> = model.into_iter().collect();

        let mut chain = ManifestChain::new(base).unwrap();
        chain.apply(delta).unwrap();
        assert_eq!(chain.chunks(), expected);
        assert_eq!(chain.deltas()[0].added(), added);
        assert_eq!(chain.deltas()[0].retired(), retired);
    }

    #[test]
    fn a_rejected_delta_leaves_the_effective_chunk_set_intact() {
        let binding = binding();
        let held = ChunkPointer::from_bytes(&[1; CHUNK_POINTER_BYTES]);
        let absent = ChunkPointer::from_bytes(&[2; CHUNK_POINTER_BYTES]);
        let base = ManifestDraft::base(1, binding, vec![held])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        let mut chain = ManifestChain::new(base).unwrap();
        let original = chain.clone();
        let retire_unknown = ManifestDraft::delta(2, 1, binding, vec![], vec![held, absent])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        let add_duplicate = ManifestDraft::delta(2, 1, binding, vec![absent, held], vec![])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        assert_eq!(
            chain.apply(retire_unknown),
            Err(ManifestError::RetiresUnknownChunk(absent))
        );
        assert_eq!(
            chain.apply(add_duplicate),
            Err(ManifestError::DuplicateChunk(held))
        );
        assert_eq!(chain, original);
    }

    #[test]
    fn a_manifest_batch_requires_a_starting_base_and_matching_file_sequences() {
        let binding = binding();
        let base = ManifestDraft::base(1, binding, vec![])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        let delta = ManifestDraft::delta(2, 1, binding, vec![], vec![])
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], b"")
            .unwrap();
        assert_eq!(
            ManifestChain::new(delta.clone()),
            Err(ManifestError::NotABase)
        );
        assert_eq!(
            ManifestChain::decode(vec![], &binding),
            Err(ManifestError::NoBase)
        );
        assert_eq!(
            ManifestChain::decode(vec![(2, delta.as_bytes().to_vec())], &binding),
            Err(ManifestError::NoBase)
        );
        assert_eq!(
            ManifestChain::decode(vec![(2, base.as_bytes().to_vec())], &binding),
            Err(ManifestError::SequenceMismatch { named: 2, found: 1 })
        );
        assert_eq!(
            ManifestChain::decode(
                vec![
                    (1, base.as_bytes().to_vec()),
                    (2, delta.as_bytes().to_vec()),
                    (2, delta.as_bytes().to_vec()),
                ],
                &binding
            ),
            Err(ManifestError::SequenceNotAfter {
                sequence: 2,
                newest: 2
            })
        );
    }
}
