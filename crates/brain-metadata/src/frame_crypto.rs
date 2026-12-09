//! Seal and open vector frames under their space or subject payload key.
//!
//! A successful open authenticates the plaintext bytes, namespace, space,
//! subject (or space-keyed ownership), segment, segment-local frame index,
//! and payload class. A relocated frame, altered seal, or unavailable key
//! refuses to open. Authentication does not validate the frame body's layout
//! or establish that each row belongs to the named subject.
//!
//! The associated data is the existing row-binding encoding:
//!
//! ```text
//! 0x02 || NUL || decimal(namespace) || NUL || target || NUL || purpose
//! target  = hex(space) || ':' || subject-or-space || ':' || hex(destination)
//! subject-or-space = hex(subject) when named, otherwise the literal 'space'
//! destination = b"brain:vector-frame:v1\0" || LE64(segment)
//!               || LE64(frame_index) || UTF8(class)
//! purpose = "brain:vector-frame-payload:v1"
//! ```
//!
//! Hex is lowercase, two digits per byte. `destination` is exactly
//! [`FrameBinding::associated_data`]; its hex encoding keeps every class byte,
//! including NUL, within one unambiguous row-binding field. A single row's
//! vector uses a different purpose and cannot open as a frame.
//!
//! The frame's 24-byte nonce field holds the cipher's 12-byte nonce followed
//! by twelve zero bytes. Nonzero suffixes are refused. The sealed bytes are
//! `LE32(kek_id) || ciphertext || authentication_tag`; the selector is retained
//! for the key source, and the body has exactly one AEAD seal.

use brain_core::SpaceId;
use brain_crypto::SealedSecret;
use brain_storage::frames::pipeline::{FrameBinding, FrameOpener, FrameSealer, PipelineError};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::FRAME_NONCE_BYTES;

use crate::row_aad::{push_hex, SPACE_KEYED};
use crate::tables::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys};
use crate::tables::scope::RowScope;

/// Authenticated purpose of a vector frame, distinct from a single row's vector.
pub const FRAME_PAYLOAD_PURPOSE: &str = "brain:vector-frame-payload:v1";

const PAYLOAD_NONCE_BYTES: usize = 12;
const KEY_ID_BYTES: usize = core::mem::size_of::<brain_crypto::KekId>();
const _: () = assert!(FRAME_NONCE_BYTES == 2 * PAYLOAD_NONCE_BYTES);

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
/// different key, mints a key, or retains unwrapped key material. Destruction
/// observed by the key source therefore refuses subsequent seals and opens.
///
/// A successful open proves the bytes were sealed for this namespace, space,
/// subject-or-space ownership, segment, local frame index, and class under
/// the selected key. It does not prove freshness or validate the body's rows.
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

    fn aad(&self, key: FrameKey, binding: FrameBinding<'_>) -> Result<RowAad, FrameCryptoError> {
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
        Ok(RowAad::new(
            self.scope.namespace_id.to_string(),
            target,
            FRAME_PAYLOAD_PURPOSE,
        ))
    }

    fn seal_frame(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        body: &[u8],
    ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), FrameCryptoError> {
        let aad = self.aad(key, binding)?;
        let secret = match key.subject {
            Some(subject) => self.keys.seal_subject_payload(subject, &aad, body)?,
            None => self.keys.seal_space_payload(&aad, body)?,
        };
        let mut nonce = [0; FRAME_NONCE_BYTES];
        nonce[..PAYLOAD_NONCE_BYTES].copy_from_slice(&secret.nonce);
        let mut sealed = Vec::with_capacity(KEY_ID_BYTES + secret.ciphertext.len());
        sealed.extend_from_slice(&secret.kek_id.to_le_bytes());
        sealed.extend_from_slice(&secret.ciphertext);
        Ok((nonce, sealed))
    }

    fn open_frame(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<Vec<u8>, FrameCryptoError> {
        let aad = self.aad(key, binding)?;
        if nonce[PAYLOAD_NONCE_BYTES..].iter().any(|byte| *byte != 0) {
            return Err(FrameCryptoError::Unreadable);
        }
        let (selector, ciphertext) = sealed
            .split_at_checked(KEY_ID_BYTES)
            .ok_or(FrameCryptoError::Unreadable)?;
        let mut key_id = [0; KEY_ID_BYTES];
        key_id.copy_from_slice(selector);
        let mut payload_nonce = [0; PAYLOAD_NONCE_BYTES];
        payload_nonce.copy_from_slice(&nonce[..PAYLOAD_NONCE_BYTES]);
        let secret = SealedSecret {
            kek_id: brain_crypto::KekId::from_le_bytes(key_id),
            nonce: payload_nonce,
            ciphertext: ciphertext.to_vec(),
        };
        let plaintext = match key.subject {
            Some(subject) => self.keys.open_subject_payload(subject, &aad, &secret)?,
            None => self.keys.open_space_payload(&aad, &secret)?,
        };
        Ok(plaintext.to_vec())
    }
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
}

#[cfg(test)]
mod tests {
    use brain_core::{SubjectId, VECTOR_DIM};
    use brain_crypto::{Binding, KeyRing};
    use brain_storage::frames::{decode_body, encode_body, FRAME_MAX_ROWS};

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
            assert_ne!(&sealed[KEY_ID_BYTES..], body.as_slice());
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
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body(1)).unwrap();
        for index in 0..nonce.len() {
            let mut changed = nonce;
            changed[index] ^= 1;
            let error = crypto.open(KEY, BINDING, &changed, &sealed).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
        for index in 0..sealed.len() {
            let mut changed = sealed.clone();
            changed[index] ^= 1;
            let error = crypto.open(KEY, BINDING, &nonce, &changed).unwrap_err();
            assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
        }
        for length in 0..KEY_ID_BYTES + 16 {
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
        let body = body(1);
        let (nonce, sealed) = crypto.seal(KEY, BINDING, &body).unwrap();
        let target = concat!(
            "01010101010101010101010101010101:",
            "02020202020202020202020202020202:",
            "627261696e3a766563746f722d6672616d653a763100",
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
            ciphertext: sealed[KEY_ID_BYTES..].to_vec(),
        };
        let expected = Binding::row("17", target, "brain:vector-frame-payload:v1");
        assert_eq!(ring.open(&secret, expected).unwrap().as_slice(), body);
        let row_binding = Binding::row("17", target, "brain:memory-vector:v1");
        assert!(ring.open(&secret, row_binding).is_err());
        let row = ring.seal(&body, row_binding).unwrap();
        let mut row_nonce = [0; FRAME_NONCE_BYTES];
        row_nonce[..PAYLOAD_NONCE_BYTES].copy_from_slice(&row.nonce);
        let mut row_sealed = row.kek_id.to_le_bytes().to_vec();
        row_sealed.extend_from_slice(&row.ciphertext);
        let error = crypto
            .open(KEY, BINDING, &row_nonce, &row_sealed)
            .unwrap_err();
        assert_eq!(open_refusal(&error), &FrameCryptoError::Unreadable);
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

    #[test]
    fn durable_frames_use_live_keystore_keys_and_refuse_after_recorded_destruction() {
        use std::sync::Arc;

        use brain_crypto::{generate_kek, Keystore, LogSigner, MemoryReplica};
        use brain_storage::frames::pipeline::{open_frame, FrameAppender};
        use brain_storage::frames::segment::VectorSegment;
        use brain_storage::layout::SpacePaths;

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
