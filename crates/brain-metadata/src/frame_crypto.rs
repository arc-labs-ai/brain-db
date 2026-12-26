//! Wrap frame keys under their space or subject payload key and seal rows.
//!
//! A successful open authenticates the plaintext bytes, namespace, space,
//! subject (or space-keyed ownership), segment, segment-local frame index,
//! and payload class. A relocated frame, altered seal, or unavailable key
//! refuses to open. Authentication establishes the sealing domain. The writer
//! is responsible for placing only rows that belong to that domain.
//!
//! The associated data is the existing row-binding encoding:
//!
//! ```text
//! 0x02 || NUL || decimal(namespace) || NUL || target || NUL || purpose
//! target  = hex(space) || ':' || subject-or-space || ':' || hex(destination)
//! subject-or-space = hex(subject) when named, otherwise the literal 'space'
//! destination = b"brain:vector-frame\0" || LE64(segment)
//!               || LE64(frame_index) || UTF8(class)
//! purpose = "brain:vector-frame-payload"
//! ```
//!
//! Hex is lowercase, two digits per byte. `destination` is exactly
//! [`FrameBinding::associated_data`]; its hex encoding keeps every class byte,
//! including NUL, within one unambiguous row-binding field. A row record
//! uses purpose `"brain:vector-frame-row"` followed by its LE16 row index.
//!
//! Each seal generates a fresh AES-256 frame key. The frame's 24-byte nonce
//! field holds the key wrap's 12-byte nonce followed by twelve zero bytes.
//! Nonzero suffixes are refused. The sealed bytes begin with the 52-byte
//! wrap (LE32 key selector, 32-byte ciphertext, 16-byte Poly1305 tag). The
//! remaining bytes are fixed-width AES-GCM row records, each carrying its
//! encrypted id and vector followed by its 16-byte tag. The scan unwraps
//! one key and authenticates every record. A point read needs only the wrap
//! and its record.

use brain_core::{SpaceId, VECTOR_DIM};
use brain_crypto::{CryptoError, FrameRowKey, SealedSecret, FRAME_ROW_TAG_LEN};
use brain_storage::frames::pipeline::{
    FrameBinding, FrameHead, FrameOpener, FrameSealer, PipelineError,
};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{
    body_rows, build_body, sealed_frame_bytes, sealed_rows, FrameError, FRAME_NONCE_BYTES,
    ROW_ID_BYTES, ROW_PLAINTEXT_BYTES, ROW_RECORD_BYTES, ROW_TAG_BYTES, SEALED_FRAME_KEY_BYTES,
};

use crate::row_aad::{push_hex, SPACE_KEYED};
use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use crate::tables::scope::RowScope;

/// The keystore binding purpose for vector frame key wraps.
pub const FRAME_PAYLOAD_PURPOSE: &str = "brain:vector-frame-payload";

/// The authenticated purpose assigned to independently sealed frame rows.
pub const FRAME_ROW_PURPOSE: &str = "brain:vector-frame-row";

// The keystore's ChaCha20-Poly1305 nonce is 96 bits.
const PAYLOAD_NONCE_BYTES: usize = 12;
// The key selector is the keystore's little-endian KekId.
const KEY_ID_BYTES: usize = core::mem::size_of::<brain_crypto::KekId>();
// Storage and the cipher agree on the nonce field and row tag widths.
const _: () = assert!(FRAME_NONCE_BYTES == 2 * PAYLOAD_NONCE_BYTES);
const _: () = assert!(ROW_TAG_BYTES == FRAME_ROW_TAG_LEN);

struct FrameRowAad(Vec<u8>);

impl FrameRowAad {
    fn new(namespace: &str, target: &str) -> Self {
        let index = 0u16.to_le_bytes();
        let mut bytes = Vec::with_capacity(
            4 + namespace.len() + target.len() + FRAME_ROW_PURPOSE.len() + index.len(),
        );
        bytes.extend_from_slice(b"\x02\0");
        bytes.extend_from_slice(namespace.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(target.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(FRAME_ROW_PURPOSE.as_bytes());
        bytes.extend_from_slice(&index);
        Self(bytes)
    }

    fn at(&mut self, row_index: u16) -> &[u8] {
        let index = row_index.to_le_bytes();
        let at = self.0.len() - index.len();
        self.0[at..].copy_from_slice(&index);
        &self.0
    }
}

/// A frame cannot be sealed or opened under the requested identity and key.
///
/// These are the typed sources of [`PipelineError::Seal`] and
/// [`PipelineError::Open`]. An open refusal is distinct from the pipeline's
/// storage and I/O errors: unreadable content is never an empty frame.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum FrameCryptoError {
    /// The subject data key is absent or has been destroyed.
    #[error("no data key for frame subject")]
    NoSubjectKey,

    /// The space payload key is absent or its parent space was purged.
    #[error("no space payload key for frame")]
    NoSpaceKey,

    /// The frame's seal, nonce, key, or authenticated identity does not match.
    #[error("frame did not open")]
    Unreadable,

    /// A space's key source cannot seal or open another space's frames.
    #[error("frame space {found:?} differs from key source space {expected:?}")]
    ForeignSpace { expected: SpaceId, found: SpaceId },

    /// The writer supplied an invalid plaintext frame body.
    #[error(transparent)]
    Body(#[from] FrameError),

    /// The cipher could not generate a frame key or seal a row.
    #[error("frame sealing failed: {0}")]
    Cipher(#[source] CryptoError),

    /// The key source refused the operation for another domain condition.
    #[error("frame key source refused: {0}")]
    KeySource(#[source] MentionKeyError),
}

impl From<MentionKeyError> for FrameCryptoError {
    fn from(error: MentionKeyError) -> Self {
        match error {
            MentionKeyError::NoSubjectKey => Self::NoSubjectKey,
            MentionKeyError::NoSpaceKey => Self::NoSpaceKey,
            MentionKeyError::Unreadable => Self::Unreadable,
            other => Self::KeySource(other),
        }
    }
}

/// One space's frame sealer and opener, backed by its live payload key source.
///
/// `None` in [`FrameKey::subject`] selects only the space payload key; `Some`
/// selects only that subject's data key. Neither operation falls back to a
/// different payload key or retains the frame key across operations.
/// Destruction observed by the key source therefore refuses subsequent
/// seals and opens.
///
/// A successful open proves the bytes were sealed for this namespace, space,
/// subject-or-space ownership, segment, local frame index, and class under
/// the selected key. Pointer freshness requires checking the sealed row id.
pub struct FrameCrypto<'a> {
    scope: RowScope,
    keys: &'a dyn SubjectDataKeys,
}

impl<'a> FrameCrypto<'a> {
    /// Use the live key source belonging to `scope` for every frame operation.
    ///
    /// The source must resolve this scope's key tree. A source bound to another
    /// scope or a snapshot retaining destroyed keys cannot supply that guarantee.
    #[must_use]
    pub const fn new(scope: RowScope, keys: &'a dyn SubjectDataKeys) -> Self {
        Self { scope, keys }
    }

    fn associated_data(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
    ) -> Result<(RowAad, FrameRowAad), FrameCryptoError> {
        if key.space != self.scope.space() {
            return Err(FrameCryptoError::ForeignSpace {
                expected: self.scope.space(),
                found: key.space,
            });
        }
        let mut target = String::new();
        push_hex(&mut target, key.space.0.as_bytes());
        target.push(':');
        match key.subject {
            Some(subject) => push_hex(&mut target, &subject.to_bytes()),
            None => target.push_str(SPACE_KEYED),
        }
        target.push(':');
        push_hex(&mut target, &binding.associated_data());
        let namespace = self.scope.namespace_id.to_string();
        let rows = FrameRowAad::new(&namespace, &target);
        Ok((RowAad::new(namespace, target, FRAME_PAYLOAD_PURPOSE), rows))
    }

    fn seal_frame(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        body: &[u8],
    ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), FrameCryptoError> {
        let (wrap_aad, mut row_aad) = self.associated_data(key, binding)?;
        let rows = body_rows(body)?;
        let (frame_key, material) = FrameRowKey::generate().map_err(FrameCryptoError::Cipher)?;
        let secret = match key.subject {
            Some(subject) => {
                self.keys
                    .seal_subject_payload(subject, &wrap_aad, material.as_ref())?
            }
            None => self.keys.seal_space_payload(&wrap_aad, material.as_ref())?,
        };
        drop(material);
        if KEY_ID_BYTES + secret.ciphertext.len() != SEALED_FRAME_KEY_BYTES {
            return Err(FrameCryptoError::Unreadable);
        }
        let mut nonce = [0; FRAME_NONCE_BYTES];
        nonce[..PAYLOAD_NONCE_BYTES].copy_from_slice(&secret.nonce);
        let mut sealed = Vec::with_capacity(sealed_frame_bytes(rows.len()));
        sealed.extend_from_slice(&secret.kek_id.to_le_bytes());
        sealed.extend_from_slice(&secret.ciphertext);
        let mut plaintext = [0; ROW_PLAINTEXT_BYTES];
        for ((id, vector), index) in rows.zip(0u16..) {
            let (id_out, vector_out) = plaintext.split_at_mut(ROW_ID_BYTES);
            id_out.copy_from_slice(id);
            vector_out.copy_from_slice(vector);
            frame_key
                .seal_row(index, row_aad.at(index), &plaintext, &mut sealed)
                .map_err(FrameCryptoError::Cipher)?;
        }
        Ok((nonce, sealed))
    }

    fn unwrap_frame_key(
        &self,
        key: FrameKey,
        aad: &RowAad,
        head: FrameHead<'_>,
    ) -> Result<FrameRowKey, FrameCryptoError> {
        let (nonce, padding) = head
            .nonce
            .split_first_chunk::<PAYLOAD_NONCE_BYTES>()
            .unwrap();
        if padding.iter().any(|byte| *byte != 0) {
            return Err(FrameCryptoError::Unreadable);
        }
        let (key_id, ciphertext) = head
            .wrapped_key
            .split_first_chunk::<KEY_ID_BYTES>()
            .unwrap();
        let secret = SealedSecret {
            kek_id: brain_crypto::KekId::from_le_bytes(*key_id),
            nonce: *nonce,
            ciphertext: ciphertext.to_vec(),
        };
        let material = match key.subject {
            Some(subject) => self.keys.open_subject_payload(subject, aad, &secret)?,
            None => self.keys.open_space_payload(aad, &secret)?,
        };
        FrameRowKey::from_material(material.as_slice()).map_err(|_| FrameCryptoError::Unreadable)
    }

    fn open_frame(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<Vec<u8>, FrameCryptoError> {
        let (wrap_aad, mut row_aad) = self.associated_data(key, binding)?;
        let rows = sealed_rows(sealed.len()).map_err(|_| FrameCryptoError::Unreadable)?;
        let (wrapped_key, records) = sealed
            .split_first_chunk::<SEALED_FRAME_KEY_BYTES>()
            .unwrap();
        let frame_key = self.unwrap_frame_key(key, &wrap_aad, FrameHead { nonce, wrapped_key })?;
        let records = records.as_chunks::<ROW_RECORD_BYTES>().0;
        let mut record = [0; ROW_RECORD_BYTES];
        build_body(rows, |index, id, vector| {
            record.copy_from_slice(&records[usize::from(index)]);
            let plaintext = open_record(&frame_key, &mut row_aad, index, &mut record)?;
            let (plain_id, plain_vector) = plaintext.split_at(ROW_ID_BYTES);
            id.copy_from_slice(plain_id);
            vector.copy_from_slice(plain_vector);
            Ok(())
        })
    }

    fn open_frame_row(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        head: FrameHead<'_>,
        row_index: u16,
        record: &mut [u8; ROW_RECORD_BYTES],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<u128, FrameCryptoError> {
        let (wrap_aad, mut row_aad) = self.associated_data(key, binding)?;
        let frame_key = self.unwrap_frame_key(key, &wrap_aad, head)?;
        let plaintext = open_record(&frame_key, &mut row_aad, row_index, record)?;
        let (id, vector) = plaintext.split_first_chunk::<ROW_ID_BYTES>().unwrap();
        for (lane, bytes) in out.iter_mut().zip(vector.as_chunks().0) {
            *lane = f32::from_le_bytes(*bytes);
        }
        Ok(u128::from_le_bytes(*id))
    }
}

fn open_record<'a>(
    key: &FrameRowKey,
    aad: &mut FrameRowAad,
    index: u16,
    record: &'a mut [u8; ROW_RECORD_BYTES],
) -> Result<&'a [u8; ROW_PLAINTEXT_BYTES], FrameCryptoError> {
    key.open_row(index, aad.at(index), record)
        .map_err(|_| FrameCryptoError::Unreadable)?
        .try_into()
        .map_err(|_| FrameCryptoError::Unreadable)
}

impl FrameSealer for FrameCrypto<'_> {
    fn seal(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        body: &[u8],
    ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
        self.seal_frame(key, binding, body)
            .map_err(|source| PipelineError::Seal {
                key,
                source: Box::new(source),
            })
    }
}

impl FrameOpener for FrameCrypto<'_> {
    fn open(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<Vec<u8>, PipelineError> {
        self.open_frame(key, binding, nonce, sealed)
            .map_err(|source| PipelineError::Open {
                key,
                source: Box::new(source),
            })
    }

    fn open_row(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        head: FrameHead<'_>,
        row_index: u16,
        record: &mut [u8; ROW_RECORD_BYTES],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<u128, PipelineError> {
        self.open_frame_row(key, binding, head, row_index, record, out)
            .map_err(|source| PipelineError::Open {
                key,
                source: Box::new(source),
            })
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::FileExt;

    use brain_core::SubjectId;
    use brain_crypto::{Binding, KeyRing, FRAME_ROW_KEY_LEN};
    use brain_storage::frames::pipeline::{
        open_frame_held, open_row_held, FrameAppender, Placement,
    };
    use brain_storage::frames::{
        decode_body, encode_body, row_record_offset, HeldSegment, FRAME_HEAD_BYTES,
        FRAME_LEN_BYTES, FRAME_MAX_ROWS,
    };
    use brain_storage::layout::SpacePaths;

    use crate::tables::entity_mention::InMemoryEntityKeys;

    use super::*;

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };
    const OTHER_SUBJECT: SubjectId = SubjectId::from_bytes([3; 16]);
    const BINDING: FrameBinding<'static> = FrameBinding {
        segment: 7,
        frame_index: 11,
        class: "memory_embedding",
    };
    const DATA_KEY: [u8; 32] = [0xee; 32];

    fn scope() -> RowScope {
        RowScope::from_bytes(17, *KEY.space.0.as_bytes())
    }

    fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([0x11; 32]);
        keys.admit_subject(KEY.subject.unwrap(), DATA_KEY);
        keys.admit_subject(OTHER_SUBJECT, DATA_KEY);
        keys
    }

    fn body(rows: usize) -> Vec<u8> {
        let rows: Vec<_> = (0..rows)
            .map(|row| (row as u128 + 42, [row as f32 + 0.5; VECTOR_DIM]))
            .collect();
        encode_body(&rows).unwrap()
    }

    fn open_refusal(error: &PipelineError) -> &FrameCryptoError {
        let PipelineError::Open { key, source } = error else {
            panic!("expected a frame open refusal, got {error:?}");
        };
        assert_eq!(key.space, KEY.space);
        source.downcast_ref::<FrameCryptoError>().unwrap()
    }

    #[test]
    fn subject_frames_round_trip_short_and_full_bodies() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        for rows in [1, FRAME_MAX_ROWS] {
            let body = body(rows);
            let (nonce, sealed) = crypto.seal(KEY, BINDING, &body).unwrap();
            assert_eq!(sealed.len(), sealed_frame_bytes(rows));
            assert_ne!(&sealed[SEALED_FRAME_KEY_BYTES..], body.as_slice());
            let opened = crypto.open(KEY, BINDING, &nonce, &sealed).unwrap();
            assert_eq!(opened, body);
            assert_eq!(decode_body(&opened).unwrap().len(), rows);
        }
    }

    #[test]
    fn space_sealed_frame_round_trips() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let key = FrameKey {
            subject: None,
            ..KEY
        };
        let body = body(2);
        let (nonce, sealed) = crypto.seal(key, BINDING, &body).unwrap();
        assert_eq!(crypto.open(key, BINDING, &nonce, &sealed).unwrap(), body);
    }

    fn refuses_binding(binding: FrameBinding<'_>) {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        for key in [
            KEY,
            FrameKey {
                subject: None,
                ..KEY
            },
        ] {
            let (nonce, sealed) = crypto.seal(key, BINDING, &body(1)).unwrap();
            let error = crypto.open(key, binding, &nonce, &sealed).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
    }

    #[test]
    fn wrong_segment_is_refused() {
        refuses_binding(FrameBinding {
            segment: 8,
            ..BINDING
        });
    }

    #[test]
    fn wrong_frame_index_is_refused() {
        refuses_binding(FrameBinding {
            frame_index: 12,
            ..BINDING
        });
    }

    #[test]
    fn wrong_class_is_refused() {
        refuses_binding(FrameBinding {
            class: "statement_embedding",
            ..BINDING
        });
    }

    #[test]
    fn subject_and_space_ownership_are_bound_even_with_identical_key_material() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let other_subject = FrameKey {
            subject: Some(OTHER_SUBJECT),
            ..KEY
        };
        for (source, destination) in [(KEY, space_key), (space_key, KEY), (KEY, other_subject)] {
            let (nonce, sealed) = crypto.seal(source, BINDING, &body(1)).unwrap();
            let error = crypto
                .open(destination, BINDING, &nonce, &sealed)
                .unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
    }

    #[test]
    fn space_and_namespace_are_bound_even_with_identical_key_material() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body(1)).unwrap();
        for foreign_scope in [
            RowScope::from_bytes(18, scope().space_id_bytes),
            RowScope::from_bytes(17, [9; 16]),
        ] {
            let foreign = FrameCrypto::new(foreign_scope, &keys);
            let key = FrameKey {
                space: foreign_scope.space(),
                ..KEY
            };
            let error = foreign.open(key, BINDING, &nonce, &sealed).unwrap_err();
            let PipelineError::Open { source, .. } = error else {
                panic!("expected an open refusal");
            };
            assert_eq!(
                source.downcast_ref::<FrameCryptoError>(),
                Some(&FrameCryptoError::Unreadable),
            );
        }
        let key = FrameKey {
            space: SpaceId::from([9; 16]),
            ..KEY
        };
        let error = crypto.open(key, BINDING, &nonce, &sealed).unwrap_err();
        let PipelineError::Open { source, .. } = error else {
            panic!("expected an open refusal");
        };
        assert!(matches!(
            source.downcast_ref::<FrameCryptoError>(),
            Some(FrameCryptoError::ForeignSpace { .. }),
        ));
        assert!(matches!(
            crypto.seal(key, BINDING, &body(1)),
            Err(PipelineError::Seal { .. }),
        ));
    }

    #[test]
    fn destroyed_subject_refuses_open_and_seal_while_space_frames_remain_readable() {
        let mut keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let body = body(1);
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body).unwrap();
        let (space_nonce, space_sealed) = crypto.seal(space_key, BINDING, &body).unwrap();
        assert!(keys.destroy_subject(KEY.subject.unwrap()));
        let crypto = FrameCrypto::new(scope(), &keys);
        let error = crypto.open(KEY, BINDING, &nonce, &sealed).unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::NoSubjectKey);
        let PipelineError::Seal { source, .. } = crypto.seal(KEY, BINDING, &body).unwrap_err()
        else {
            panic!("expected a seal refusal");
        };
        assert_eq!(
            source.downcast_ref::<FrameCryptoError>(),
            Some(&FrameCryptoError::NoSubjectKey),
        );
        assert_eq!(
            crypto
                .open(space_key, BINDING, &space_nonce, &space_sealed)
                .unwrap(),
            body,
        );
    }

    #[test]
    fn purged_space_refuses_both_key_domains() {
        let mut keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body(1)).unwrap();
        let (space_nonce, space_sealed) = crypto.seal(space_key, BINDING, &body(1)).unwrap();
        keys.destroy_space();
        let crypto = FrameCrypto::new(scope(), &keys);
        let error = crypto.open(KEY, BINDING, &nonce, &sealed).unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::NoSubjectKey);
        let error = crypto
            .open(space_key, BINDING, &space_nonce, &space_sealed)
            .unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::NoSpaceKey);
        assert!(matches!(
            crypto.seal(space_key, BINDING, &body(1)),
            Err(PipelineError::Seal { .. }),
        ));
    }

    #[test]
    fn every_nonce_byte_and_every_sealed_byte_is_checked() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body(2)).unwrap();
        for index in 0..nonce.len() {
            let mut changed = nonce;
            changed[index] ^= 1;
            let error = crypto.open(KEY, BINDING, &changed, &sealed).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
        let mut changed = sealed.clone();
        for index in 0..sealed.len() {
            changed[index] ^= 1;
            let error = crypto.open(KEY, BINDING, &nonce, &changed).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
            changed[index] ^= 1;
        }
        for length in [
            0,
            SEALED_FRAME_KEY_BYTES - 1,
            SEALED_FRAME_KEY_BYTES,
            sealed.len() - 1,
        ] {
            let error = crypto
                .open(KEY, BINDING, &nonce, &sealed[..length])
                .unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
    }

    #[test]
    fn associated_data_layout_and_frame_purpose_are_pinned() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let body = body(2);
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body).unwrap();
        let target = concat!(
            "01010101010101010101010101010101:",
            "02020202020202020202020202020202:",
            "627261696e3a766563746f722d6672616d6500",
            "07000000000000000b00000000000000",
            "6d656d6f72795f656d62656464696e67",
        );
        let ring = KeyRing::new(0, &DATA_KEY).unwrap();
        let mut payload_nonce = [0; PAYLOAD_NONCE_BYTES];
        payload_nonce.copy_from_slice(&nonce[..PAYLOAD_NONCE_BYTES]);
        assert_eq!(&nonce[PAYLOAD_NONCE_BYTES..], &[0; PAYLOAD_NONCE_BYTES]);
        assert_eq!(&sealed[..KEY_ID_BYTES], &0u32.to_le_bytes());
        let secret = SealedSecret {
            kek_id: 0,
            nonce: payload_nonce,
            ciphertext: sealed[KEY_ID_BYTES..SEALED_FRAME_KEY_BYTES].to_vec(),
        };
        let expected = Binding::row("17", target, "brain:vector-frame-payload");
        let material = ring.open(&secret, expected).unwrap();
        assert_eq!(material.len(), FRAME_ROW_KEY_LEN);
        let other_purpose = Binding::row("17", target, "brain:memory-vector");
        assert!(ring.open(&secret, other_purpose).is_err());

        let key = FrameRowKey::from_material(material.as_slice()).unwrap();
        let row_at = SEALED_FRAME_KEY_BYTES + ROW_RECORD_BYTES;
        let mut record = sealed[row_at..].to_vec();
        let row_aad = [
            b"\x02\0" as &[u8],
            b"17\0",
            target.as_bytes(),
            b"\0brain:vector-frame-row\x01\0",
        ]
        .concat();
        let plaintext = key.open_row(1, &row_aad, &mut record).unwrap();
        let (id, vector) = body_rows(&body).unwrap().nth(1).unwrap();
        assert_eq!(plaintext, [id.as_slice(), vector.as_slice()].concat());

        let wrong_wrap = ring.seal(material.as_slice(), other_purpose).unwrap();
        let mut wrong_nonce = [0; FRAME_NONCE_BYTES];
        wrong_nonce[..PAYLOAD_NONCE_BYTES].copy_from_slice(&wrong_wrap.nonce);
        let mut wrong_sealed = wrong_wrap.kek_id.to_le_bytes().to_vec();
        wrong_sealed.extend_from_slice(&wrong_wrap.ciphertext);
        wrong_sealed.extend_from_slice(&sealed[SEALED_FRAME_KEY_BYTES..]);
        let error = crypto
            .open(KEY, BINDING, &wrong_nonce, &wrong_sealed)
            .unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
    }

    #[test]
    fn resealing_a_frame_uses_a_fresh_row_key() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let body = body(1);
        let (_, mut first) = crypto.seal(KEY, BINDING, &body).unwrap();
        let (nonce, second) = crypto.seal(KEY, BINDING, &body).unwrap();
        assert_eq!(crypto.open(KEY, BINDING, &nonce, &second).unwrap(), body);
        first[..SEALED_FRAME_KEY_BYTES].copy_from_slice(&second[..SEALED_FRAME_KEY_BYTES]);
        assert_eq!(
            open_refusal(&crypto.open(KEY, BINDING, &nonce, &first).unwrap_err()),
            &FrameCryptoError::Unreadable,
        );
    }

    #[test]
    fn nul_and_non_ascii_class_bytes_round_trip_without_binding_ambiguity() {
        let keys = keys();
        let crypto = FrameCrypto::new(scope(), &keys);
        let body = body(1);
        let binding = FrameBinding {
            class: "memory\0embedding:λ",
            ..BINDING
        };
        let (nonce, sealed) = crypto.seal(KEY, binding, &body).unwrap();
        assert_eq!(crypto.open(KEY, binding, &nonce, &sealed).unwrap(), body);
        let changed = FrameBinding {
            class: "memory\0embedding:μ",
            ..BINDING
        };
        let error = crypto.open(KEY, changed, &nonce, &sealed).unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
    }

    struct RowFixture {
        _directory: tempfile::TempDir,
        paths: SpacePaths,
        keys: InMemoryEntityKeys,
        placements: Vec<Placement>,
        segment: HeldSegment,
    }

    impl RowFixture {
        fn new(groups: &[(FrameKey, usize)]) -> Self {
            let directory = tempfile::tempdir().unwrap();
            let paths = SpacePaths::at(directory.path(), KEY.space);
            let keys = keys();
            let crypto = FrameCrypto::new(scope(), &keys);
            let mut appender =
                FrameAppender::open(paths.clone(), KEY.space, BINDING.class).unwrap();
            let mut next_id = 42;
            for &(key, count) in groups {
                for _ in 0..count {
                    assert!(appender
                        .push(&crypto, key, next_id, fixture_vector(next_id))
                        .unwrap()
                        .is_empty());
                    next_id += 1;
                }
            }
            let placements = appender.flush(&crypto).unwrap();
            drop(appender);
            let sequence = placements[0].segment;
            assert!(placements
                .iter()
                .all(|placement| placement.segment == sequence));
            let index_budget = groups.len() * core::mem::size_of::<u64>();
            let segment = HeldSegment::open(&paths, KEY.space, sequence, index_budget).unwrap();
            assert!(segment.is_indexed());
            Self {
                _directory: directory,
                paths,
                keys,
                placements,
                segment,
            }
        }

        fn writable_segment(&self) -> File {
            OpenOptions::new()
                .write(true)
                .read(true)
                .open(self.paths.vector_segment(self.segment.header().sequence))
                .unwrap()
        }

        fn open_row(
            &self,
            pointer: Placement,
            expected: u128,
            out: &mut [f32; VECTOR_DIM],
        ) -> Result<(), PipelineError> {
            let crypto = FrameCrypto::new(scope(), &self.keys);
            open_row_held(
                &self.segment,
                &crypto,
                pointer.key,
                pointer.frame_offset,
                pointer.row_index,
                BINDING.class,
                expected,
                out,
            )
        }

        fn open_frame(&self, pointer: Placement) -> Result<Vec<u8>, PipelineError> {
            let crypto = FrameCrypto::new(scope(), &self.keys);
            open_frame_held(
                &self.segment,
                &crypto,
                pointer.key,
                pointer.frame_offset,
                BINDING.class,
            )
        }
    }

    fn fixture_vector(id: u128) -> [f32; VECTOR_DIM] {
        std::array::from_fn(|lane| id as f32 + lane as f32 / VECTOR_DIM as f32)
    }

    #[test]
    fn a_single_row_opens_without_reading_its_frame() {
        let fixture = RowFixture::new(&[(KEY, 4)]);
        let target = fixture.placements[2];
        let file = fixture.writable_segment();
        let target_at = row_record_offset(target.frame_offset, target.row_index).unwrap();
        assert_eq!(
            target_at,
            target.frame_offset + (FRAME_HEAD_BYTES + 2 * ROW_RECORD_BYTES) as u64,
        );
        let mut head = [0; FRAME_HEAD_BYTES];
        let mut target_record = [0; ROW_RECORD_BYTES];
        file.read_exact_at(&mut head, target.frame_offset).unwrap();
        file.read_exact_at(&mut target_record, target_at).unwrap();

        for row in fixture
            .placements
            .iter()
            .filter(|row| row.row_id != target.row_id)
        {
            assert_eq!(row.frame_offset, target.frame_offset);
            let offset = row_record_offset(row.frame_offset, row.row_index).unwrap();
            let mut record = [0; ROW_RECORD_BYTES];
            file.read_exact_at(&mut record, offset).unwrap();
            for byte in &mut record {
                *byte = !*byte;
            }
            file.write_all_at(&record, offset).unwrap();
        }

        let mut record = [0; ROW_RECORD_BYTES];
        let read = fixture
            .segment
            .read_row_into(target.frame_offset, target.row_index, &mut record)
            .unwrap();
        assert_eq!(read.nonce, head[..FRAME_NONCE_BYTES]);
        assert_eq!(
            read.wrapped_key,
            head[FRAME_NONCE_BYTES + FRAME_LEN_BYTES..]
        );
        assert_eq!(record, target_record);
        assert_eq!(head.len() + record.len(), 4_208);

        let mut vector = [0.0; VECTOR_DIM];
        fixture
            .open_row(target, target.row_id, &mut vector)
            .unwrap();
        assert_eq!(vector, fixture_vector(target.row_id));
        assert_eq!(
            open_refusal(&fixture.open_frame(target).unwrap_err()),
            &FrameCryptoError::Unreadable,
        );
    }

    #[test]
    fn a_row_moved_within_its_frame_refuses_to_open() {
        let fixture = RowFixture::new(&[(KEY, 2)]);
        let file = fixture.writable_segment();
        let offsets: Vec<_> = fixture
            .placements
            .iter()
            .map(|row| row_record_offset(row.frame_offset, row.row_index).unwrap())
            .collect();
        let mut first = [0; ROW_RECORD_BYTES];
        let mut second = [0; ROW_RECORD_BYTES];
        file.read_exact_at(&mut first, offsets[0]).unwrap();
        file.read_exact_at(&mut second, offsets[1]).unwrap();
        file.write_all_at(&first, offsets[1]).unwrap();
        file.write_all_at(&second, offsets[0]).unwrap();

        let mut vector = [0.0; VECTOR_DIM];
        for &row in &fixture.placements {
            let error = fixture.open_row(row, row.row_id, &mut vector).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
        assert_eq!(
            open_refusal(&fixture.open_frame(fixture.placements[0]).unwrap_err()),
            &FrameCryptoError::Unreadable,
        );
    }

    #[test]
    fn a_row_read_with_another_rows_id_is_refused() {
        let fixture = RowFixture::new(&[(KEY, 2)]);
        let row = fixture.placements[0];
        let another = fixture.placements[1];
        assert_eq!(row.frame_offset, another.frame_offset);
        let error = fixture
            .open_row(row, another.row_id, &mut [0.0; VECTOR_DIM])
            .unwrap_err();
        assert!(matches!(
            error, PipelineError::RowIdMismatch { expected, found }
                if expected == another.row_id && found == row.row_id
        ));
    }

    #[test]
    fn rows_of_an_erased_subject_never_open_one_at_a_time() {
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let mut fixture = RowFixture::new(&[(KEY, 2), (space_key, 2)]);
        let mut vector = [0.0; VECTOR_DIM];
        for &row in &fixture.placements {
            fixture.open_row(row, row.row_id, &mut vector).unwrap();
            assert_eq!(vector, fixture_vector(row.row_id));
        }
        assert!(fixture.keys.destroy_subject(KEY.subject.unwrap()));
        for &row in &fixture.placements {
            let opened = fixture.open_row(row, row.row_id, &mut vector);
            if row.key.subject.is_some() {
                assert_eq!(
                    open_refusal(&opened.unwrap_err()),
                    &FrameCryptoError::NoSubjectKey
                );
            } else {
                opened.unwrap();
                assert_eq!(vector, fixture_vector(row.row_id));
            }
        }
    }

    #[test]
    fn durable_frames_use_live_keystore_keys_and_refuse_after_recorded_destruction() {
        use std::sync::Arc;

        use brain_crypto::{generate_kek, Keystore, LogSigner, MemoryReplica};
        use brain_storage::frames::pipeline::open_frame;
        use brain_storage::frames::segment::VectorSegment;

        use crate::entity::keys::KeystoreEntityKeys;
        use crate::registry::keys::keystore_names;

        let directory = tempfile::tempdir().unwrap();
        let signer = LogSigner::generate().unwrap();
        let keystore = Keystore::open(
            &directory.path().join("keystore"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let (namespace, space) = keystore_names(scope());
        let keys = KeystoreEntityKeys::new(keystore, ring, namespace, space);
        keys.mint_space_key().unwrap();
        keys.mint_space_payload_key().unwrap();
        keys.mint_subject(KEY.subject.unwrap()).unwrap();
        let crypto = FrameCrypto::new(scope(), &keys);
        let paths = SpacePaths::at(directory.path(), KEY.space);
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, BINDING.class).unwrap();
        assert!(appender
            .push(&crypto, KEY, 42, [0.5; VECTOR_DIM])
            .unwrap()
            .is_empty());
        assert!(appender
            .push(&crypto, space_key, 43, [1.5; VECTOR_DIM])
            .unwrap()
            .is_empty());
        let placements = appender.flush(&crypto).unwrap();
        assert_eq!(placements.len(), 2);
        drop(appender);
        for placement in &placements {
            let segment = VectorSegment::open(&paths, KEY.space, placement.segment).unwrap();
            let opened = open_frame(
                &segment,
                &crypto,
                placement.key,
                placement.frame_offset,
                BINDING.class,
            )
            .unwrap();
            let vector = if placement.key.subject.is_some() {
                0.5
            } else {
                1.5
            };
            assert_eq!(
                decode_body(&opened).unwrap(),
                vec![(placement.row_id, [vector; VECTOR_DIM])],
            );
        }
        keys.destroy_subject(&signer, KEY.subject.unwrap(), 1_000)
            .unwrap();
        for placement in &placements {
            let segment = VectorSegment::open(&paths, KEY.space, placement.segment).unwrap();
            let opened = open_frame(
                &segment,
                &crypto,
                placement.key,
                placement.frame_offset,
                BINDING.class,
            );
            if placement.key.subject.is_some() {
                let error = opened.unwrap_err();
                assert_eq!(open_refusal(&error), &FrameCryptoError::NoSubjectKey);
            } else {
                assert!(opened.is_ok());
            }
        }
        keys.purge_space(&signer, 2_000).unwrap();
        let placement = placements
            .iter()
            .find(|item| item.key.subject.is_none())
            .unwrap();
        let segment = VectorSegment::open(&paths, KEY.space, placement.segment).unwrap();
        let error = open_frame(
            &segment,
            &crypto,
            placement.key,
            placement.frame_offset,
            BINDING.class,
        )
        .unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::NoSpaceKey);
    }
}
