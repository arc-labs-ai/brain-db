//! A space derivation belongs to one physical generation. It carries one memory's extracted
//! graph, or one requested graph write, as a body sealed under the record subject's key; this
//! layer never interprets the body. Replay applies it only through that generation's owner.

use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord, MAX_PAYLOAD};

const MARKER: &[u8] = b"space-native-derivation\0";
const SCHEMA: u8 = 1;
const ORIGIN_EXTRACTION: u8 = 0;
const ORIGIN_REQUEST: u8 = 1;

/// What produced a derivation: the background extraction of one memory, or one caller request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceDerivationOrigin {
    Extraction {
        memory_id: MemoryId,
    },
    Request {
        request_id: RequestId,
        request_hash: [u8; 32],
    },
}

impl SpaceDerivationOrigin {
    fn encoded_len(self) -> usize {
        1 + match self {
            Self::Extraction { .. } => 16,
            Self::Request { .. } => 16 + 32,
        }
    }
}

/// A payload guarantees a bounded record in a tenant namespace, a non-zero derivation time, a
/// non-nil origin, a subject that is never the knowledge base, and a non-empty sealed body.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDerivationPayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    origin: SpaceDerivationOrigin,
    subject: Option<[u8; 16]>,
    derived_at_unix_nanos: u64,
    sealed_body: Vec<u8>,
}

impl SpaceDerivationPayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: SpaceDerivationOrigin,
        subject: Option<[u8; 16]>,
        derived_at_unix_nanos: u64,
        sealed_body: Vec<u8>,
    ) -> Result<Self, SpaceDerivationPayloadError> {
        if namespace.is_system() {
            return Err(SpaceDerivationPayloadError::SystemNamespace);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceDerivationPayloadError::ZeroTime);
        }
        match origin {
            SpaceDerivationOrigin::Extraction { memory_id } if memory_id.is_null() => {
                return Err(SpaceDerivationPayloadError::NilMemory);
            }
            SpaceDerivationOrigin::Request { request_id, .. } if request_id.0.is_nil() => {
                return Err(SpaceDerivationPayloadError::ZeroRequest);
            }
            SpaceDerivationOrigin::Request { request_hash, .. } if request_hash == [0; 32] => {
                return Err(SpaceDerivationPayloadError::ZeroDigest);
            }
            _ => {}
        }
        if subject == Some([0; 16]) {
            return Err(SpaceDerivationPayloadError::KnowledgeBaseSubject);
        }
        if sealed_body.is_empty() {
            return Err(SpaceDerivationPayloadError::EmptyBody);
        }
        let value = Self {
            identity,
            namespace,
            origin,
            subject,
            derived_at_unix_nanos,
            sealed_body,
        };
        if value.encoded_len() > MAX_PAYLOAD as usize {
            return Err(SpaceDerivationPayloadError::BodyTooLarge {
                len: value.sealed_body.len(),
            });
        }
        Ok(value)
    }
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn origin(&self) -> SpaceDerivationOrigin {
        self.origin
    }
    /// The subject whose key seals the body. `None` seals it under the space payload key.
    pub fn subject(&self) -> Option<[u8; 16]> {
        self.subject
    }
    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }
    pub fn sealed_body(&self) -> &[u8] {
        &self.sealed_body
    }
    fn encoded_len(&self) -> usize {
        MARKER.len()
            + 1
            + 48
            + 4
            + self.origin.encoded_len()
            + 1
            + if self.subject.is_some() { 16 } else { 0 }
            + 8
            + 4
            + self.sealed_body.len()
    }
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(&self.namespace.raw().to_le_bytes());
        match self.origin {
            SpaceDerivationOrigin::Extraction { memory_id } => {
                out.push(ORIGIN_EXTRACTION);
                out.extend_from_slice(&memory_id.to_be_bytes());
            }
            SpaceDerivationOrigin::Request {
                request_id,
                request_hash,
            } => {
                out.push(ORIGIN_REQUEST);
                out.extend_from_slice(request_id.0.as_bytes());
                out.extend_from_slice(&request_hash);
            }
        }
        out.push(u8::from(self.subject.is_some()));
        if let Some(subject) = self.subject {
            out.extend_from_slice(&subject);
        }
        out.extend_from_slice(&self.derived_at_unix_nanos.to_le_bytes());
        out.extend_from_slice(&(self.sealed_body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.sealed_body);
        debug_assert_eq!(out.len(), self.encoded_len());
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceDerivationPayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(MARKER.len())? != MARKER {
            return Err(SpaceDerivationPayloadError::Marker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceDerivationPayloadError::Schema(schema));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceDerivationPayloadError::Identity)?;
        let namespace = NamespaceId::from(r.u32()?);
        let origin = match r.u8()? {
            ORIGIN_EXTRACTION => SpaceDerivationOrigin::Extraction {
                memory_id: MemoryId::from_be_bytes(r.a16()?),
            },
            ORIGIN_REQUEST => SpaceDerivationOrigin::Request {
                request_id: RequestId(Uuid::from_bytes(r.a16()?)),
                request_hash: r.a32()?,
            },
            n => return Err(SpaceDerivationPayloadError::UnknownOrigin(n)),
        };
        let subject = match r.u8()? {
            0 => None,
            1 => Some(r.a16()?),
            n => return Err(SpaceDerivationPayloadError::InvalidPresence(n)),
        };
        let derived_at = r.u64()?;
        let len = r.u32()? as usize;
        if len > MAX_PAYLOAD as usize {
            return Err(SpaceDerivationPayloadError::BodyTooLarge { len });
        }
        let body = r.take(len)?.to_vec();
        if !r.end() {
            return Err(SpaceDerivationPayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, origin, subject, derived_at, body)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceDerivation,
            flags: 0,
            timestamp_ns: self.derived_at_unix_nanos,
            space_id_lo64: self.identity.space().0.as_u128() as u64,
            payload: self.encode(),
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceDerivationPayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceDerivationPayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceDerivationPayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, SpaceDerivationPayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64, SpaceDerivationPayloadError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceDerivationPayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn a32(&mut self) -> Result<[u8; 32], SpaceDerivationPayloadError> {
        Ok(self.take(32)?.try_into().expect("32-byte slice"))
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes and records that violate storage invariants.
#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationPayloadError {
    #[error("space derivation payload is truncated")]
    Truncated,
    #[error("bad space derivation marker")]
    Marker,
    #[error("unsupported space derivation schema {0}")]
    Schema(u8),
    #[error("unknown space derivation origin tag {0}")]
    UnknownOrigin(u8),
    #[error("space derivation in the system namespace")]
    SystemNamespace,
    #[error("space derivation time is zero")]
    ZeroTime,
    #[error("space derivation names the null memory")]
    NilMemory,
    #[error("space derivation request id is nil")]
    ZeroRequest,
    #[error("space derivation request digest is zero")]
    ZeroDigest,
    #[error("space derivation body is empty")]
    EmptyBody,
    #[error("space derivation body of {len} bytes exceeds the record limit")]
    BodyTooLarge { len: usize },
    #[error("trailing space derivation bytes")]
    TrailingBytes,
    #[error("invalid space derivation identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("invalid optional-subject presence byte {0}")]
    InvalidPresence(u8),
    #[error("space derivation subject is the knowledge base")]
    KnowledgeBaseSubject,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN};
    use super::super::{WalPayload, WalPayloadError};
    use super::*;

    const ORIGIN_AT: usize = MARKER.len() + 1 + 48 + 4;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([2; 16]),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap()
    }
    fn ns() -> NamespaceId {
        NamespaceId::from(7)
    }
    fn extraction() -> SpaceDerivationOrigin {
        SpaceDerivationOrigin::Extraction {
            memory_id: MemoryId::pack(7, 9, 1),
        }
    }
    fn request() -> SpaceDerivationOrigin {
        SpaceDerivationOrigin::Request {
            request_id: RequestId::from([4; 16]),
            request_hash: [5; 32],
        }
    }
    fn payload(origin: SpaceDerivationOrigin, subject: Option<[u8; 16]>) -> SpaceDerivationPayload {
        SpaceDerivationPayload::new(identity(), ns(), origin, subject, 11, vec![0xAA; 40]).unwrap()
    }

    #[test]
    fn space_derivation_payload_round_trips() {
        for origin in [extraction(), request()] {
            for subject in [None, Some([6; 16])] {
                let p = payload(origin, subject);
                let decoded = SpaceDerivationPayload::decode(&p.encode()).unwrap();
                assert_eq!(decoded, p);
                assert_eq!(decoded.identity(), identity());
                assert_eq!(decoded.local_namespace(), ns());
                assert_eq!(decoded.origin(), origin);
                assert_eq!(decoded.subject(), subject);
                assert_eq!(decoded.derived_at_unix_nanos(), 11);
                assert_eq!(decoded.sealed_body(), &[0xAA; 40][..]);
            }
        }
    }

    #[test]
    fn space_derivation_wal_record_frames_round_trip() {
        let p = payload(request(), Some([6; 16]));
        let record = p.wal_record();
        assert_eq!(record.kind, WalRecordKind::SpaceDerivation);
        assert_eq!(record.flags, 0);
        assert_eq!(record.timestamp_ns, 11);
        assert_eq!(record.space_id_lo64, identity().space().0.as_u128() as u64);
        let mut framed = record.clone();
        framed.lsn = Lsn(3);
        let DecodeOutcome::Record {
            record: decoded, ..
        } = WalRecord::decode_one(&framed.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        assert_eq!(decoded.kind, WalRecordKind::SpaceDerivation);
        assert_eq!(SpaceDerivationPayload::decode(&decoded.payload).unwrap(), p);
    }

    #[test]
    fn space_derivation_generic_decode_requires_exact_dispatch() {
        let p = payload(extraction(), None);
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceDerivation, &p.encode()),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn space_derivation_frame_crc_refuses_corruption() {
        let mut record = payload(extraction(), None).wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[HEADER_LEN + MARKER.len() + 1] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_derivation_new_refuses_invalid_fields() {
        use SpaceDerivationPayloadError as E;
        let new = |namespace: NamespaceId,
                   origin: SpaceDerivationOrigin,
                   subject: Option<[u8; 16]>,
                   at: u64,
                   body: Vec<u8>| {
            SpaceDerivationPayload::new(identity(), namespace, origin, subject, at, body)
        };
        assert!(matches!(
            new(NamespaceId::SYSTEM, extraction(), None, 11, vec![1]),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(
            new(ns(), extraction(), None, 0, vec![1]),
            Err(E::ZeroTime)
        ));
        assert!(matches!(
            new(
                ns(),
                SpaceDerivationOrigin::Extraction {
                    memory_id: MemoryId::NULL
                },
                None,
                11,
                vec![1]
            ),
            Err(E::NilMemory)
        ));
        assert!(matches!(
            new(
                ns(),
                SpaceDerivationOrigin::Request {
                    request_id: RequestId(Uuid::nil()),
                    request_hash: [5; 32]
                },
                None,
                11,
                vec![1]
            ),
            Err(E::ZeroRequest)
        ));
        assert!(matches!(
            new(
                ns(),
                SpaceDerivationOrigin::Request {
                    request_id: RequestId::from([4; 16]),
                    request_hash: [0; 32]
                },
                None,
                11,
                vec![1]
            ),
            Err(E::ZeroDigest)
        ));
        assert!(matches!(
            new(ns(), extraction(), Some([0; 16]), 11, vec![1]),
            Err(E::KnowledgeBaseSubject)
        ));
        assert!(matches!(
            new(ns(), extraction(), None, 11, Vec::new()),
            Err(E::EmptyBody)
        ));
        let big = MAX_PAYLOAD as usize;
        assert!(matches!(
            new(ns(), request(), Some([6; 16]), 11, vec![1; big]),
            Err(E::BodyTooLarge { len }) if len == big
        ));
        let fixed = payload(request(), Some([6; 16])).encode().len() - 40;
        let largest = big - fixed;
        assert!(new(ns(), request(), Some([6; 16]), 11, vec![1; largest]).is_ok());
        assert!(matches!(
            new(ns(), request(), Some([6; 16]), 11, vec![1; largest + 1]),
            Err(E::BodyTooLarge { len }) if len == largest + 1
        ));
    }

    #[test]
    fn space_derivation_decode_refuses_corruption() {
        use SpaceDerivationPayloadError as E;
        let bytes = payload(extraction(), Some([6; 16])).encode();

        let mut bad = bytes.clone();
        bad[0] ^= 1;
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Marker)
        ));

        let mut bad = bytes.clone();
        bad[MARKER.len()] = 9;
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Schema(9))
        ));

        let mut bad = bytes.clone();
        bad[MARKER.len() + 1..MARKER.len() + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Identity(_))
        ));

        let mut bad = bytes.clone();
        bad[ORIGIN_AT - 4..ORIGIN_AT].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::SystemNamespace)
        ));

        let mut bad = bytes.clone();
        bad[ORIGIN_AT] = 7;
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::UnknownOrigin(7))
        ));

        let mut bad = bytes.clone();
        bad[ORIGIN_AT + 1..ORIGIN_AT + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::NilMemory)
        ));

        let presence_at = ORIGIN_AT + 17;
        let mut bad = bytes.clone();
        bad[presence_at] = 2;
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::InvalidPresence(2))
        ));

        let mut bad = bytes.clone();
        bad[presence_at + 1..presence_at + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::KnowledgeBaseSubject)
        ));

        let time_at = presence_at + 17;
        let mut bad = bytes.clone();
        bad[time_at..time_at + 8].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroTime)
        ));

        let len_at = time_at + 8;
        let mut bad = bytes.clone();
        bad[len_at..len_at + 4].copy_from_slice(&0u32.to_le_bytes());
        bad.truncate(len_at + 4);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::EmptyBody)
        ));

        let mut bad = bytes.clone();
        bad[len_at..len_at + 4].copy_from_slice(&(MAX_PAYLOAD + 1).to_le_bytes());
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::BodyTooLarge { .. })
        ));

        for n in [
            0,
            MARKER.len(),
            ORIGIN_AT,
            presence_at + 1,
            len_at + 2,
            bytes.len() - 1,
        ] {
            assert!(matches!(
                SpaceDerivationPayload::decode(&bytes[..n]),
                Err(E::Truncated)
            ));
        }

        let mut trail = bytes.clone();
        trail.push(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&trail),
            Err(E::TrailingBytes)
        ));

        let request_bytes = payload(request(), None).encode();
        let mut bad = request_bytes.clone();
        bad[ORIGIN_AT + 1..ORIGIN_AT + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroRequest)
        ));
        let mut bad = request_bytes;
        bad[ORIGIN_AT + 17..ORIGIN_AT + 49].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroDigest)
        ));
    }

    fn all_shapes() -> Vec<SpaceDerivationPayload> {
        let mut out = Vec::new();
        for origin in [extraction(), request()] {
            for subject in [None, Some([6; 16])] {
                out.push(payload(origin, subject));
            }
        }
        out
    }

    #[test]
    fn space_derivation_every_strict_prefix_is_truncated() {
        for p in all_shapes() {
            let bytes = p.encode();
            for n in 0..bytes.len() {
                let result = SpaceDerivationPayload::decode(&bytes[..n]);
                assert!(
                    matches!(result, Err(SpaceDerivationPayloadError::Truncated)),
                    "prefix {n} of {} gave {result:?}",
                    bytes.len()
                );
            }
            assert_eq!(SpaceDerivationPayload::decode(&bytes).unwrap(), p);
        }
    }

    #[test]
    fn space_derivation_trailing_bytes_are_refused_for_every_shape() {
        for p in all_shapes() {
            for extra in [&[0u8][..], &[0xFF], &[0; 7]] {
                let mut bytes = p.encode();
                bytes.extend_from_slice(extra);
                assert!(matches!(
                    SpaceDerivationPayload::decode(&bytes),
                    Err(SpaceDerivationPayloadError::TrailingBytes)
                ));
            }
        }
    }

    /// Layout of `payload(extraction(), Some([6; 16]))` with a 40-byte body.
    #[test]
    fn space_derivation_flipped_byte_in_each_header_field() {
        use SpaceDerivationPayloadError as E;
        let original = payload(extraction(), Some([6; 16]));
        let bytes = original.encode();
        let decode_flipped = |at: usize, mask: u8| {
            let mut bad = bytes.clone();
            bad[at] ^= mask;
            SpaceDerivationPayload::decode(&bad)
        };

        for at in 0..MARKER.len() {
            assert!(matches!(decode_flipped(at, 0x01), Err(E::Marker)), "{at}");
            assert!(matches!(decode_flipped(at, 0x80), Err(E::Marker)), "{at}");
        }
        assert!(matches!(
            decode_flipped(MARKER.len(), 0xFF),
            Err(E::Schema(0xFE))
        ));
        assert!(matches!(
            decode_flipped(MARKER.len(), 0x01),
            Err(E::Schema(0))
        ));

        // A flipped identity byte names another valid generation; the frame CRC,
        // not this codec, detects it. Zeroing each part names a nil identity.
        let identity_at = MARKER.len() + 1;
        for at in identity_at..identity_at + 48 {
            let decoded = decode_flipped(at, 0x10).unwrap();
            assert_ne!(decoded.identity(), identity(), "{at}");
            assert_eq!(decoded.sealed_body(), original.sealed_body());
        }
        for (part, which) in ["namespace", "space", "generation"].iter().enumerate() {
            let start = identity_at + part * 16;
            let mut bad = bytes.clone();
            bad[start..start + 16].fill(0);
            assert!(matches!(
                SpaceDerivationPayload::decode(&bad),
                Err(E::Identity(SpaceLayoutError::NilIdentity(w))) if w == *which
            ));
        }

        let namespace_at = identity_at + 48;
        for at in namespace_at..namespace_at + 4 {
            let decoded = decode_flipped(at, 0x40).unwrap();
            assert_ne!(decoded.local_namespace(), ns());
        }
        // 7 ^ 7 = 0 is the system namespace.
        assert!(matches!(
            decode_flipped(namespace_at, 0x07),
            Err(E::SystemNamespace)
        ));

        assert!(matches!(
            decode_flipped(ORIGIN_AT, 0xFF),
            Err(E::UnknownOrigin(0xFF))
        ));
        assert!(matches!(
            decode_flipped(ORIGIN_AT, 0x02),
            Err(E::UnknownOrigin(2))
        ));
        // Extraction read as Request consumes 48 bytes: memory, presence,
        // subject, time and length (45) plus three body bytes, so the presence
        // byte is the fourth body byte.
        assert!(matches!(
            decode_flipped(ORIGIN_AT, 0x01),
            Err(E::InvalidPresence(0xAA))
        ));
        for at in ORIGIN_AT + 1..ORIGIN_AT + 17 {
            let decoded = decode_flipped(at, 0x20).unwrap();
            assert_ne!(decoded.origin(), extraction(), "{at}");
        }

        let presence_at = ORIGIN_AT + 17;
        assert!(matches!(
            decode_flipped(presence_at, 0xFF),
            Err(E::InvalidPresence(0xFE))
        ));
        // Without a subject the subject bytes become time and length:
        // 0x06060606 bytes exceeds the record limit.
        assert!(matches!(
            decode_flipped(presence_at, 0x01),
            Err(E::BodyTooLarge { len: 0x0606_0606 })
        ));
        for at in presence_at + 1..presence_at + 17 {
            let decoded = decode_flipped(at, 0x01).unwrap();
            assert_ne!(decoded.subject(), Some([6; 16]), "{at}");
        }

        let time_at = presence_at + 17;
        for at in time_at..time_at + 8 {
            let decoded = decode_flipped(at, 0x80).unwrap();
            assert_ne!(decoded.derived_at_unix_nanos(), 11, "{at}");
        }
        assert!(matches!(decode_flipped(time_at, 11), Err(E::ZeroTime)));

        let len_at = time_at + 8;
        // 40 ^ 0x01 = 41: one byte more than present.
        assert!(matches!(decode_flipped(len_at, 0x01), Err(E::Truncated)));
        // 40 ^ 0x08 = 32: eight bytes left over.
        assert!(matches!(
            decode_flipped(len_at, 0x08),
            Err(E::TrailingBytes)
        ));
        assert!(matches!(
            decode_flipped(len_at + 3, 0x80),
            Err(E::BodyTooLarge { len }) if len == 0x8000_0028
        ));
        // 40 ^ 40 = 0 leaves 40 trailing bytes, refused before the empty body.
        assert!(matches!(decode_flipped(len_at, 40), Err(E::TrailingBytes)));

        let body_at = len_at + 4;
        let decoded = decode_flipped(body_at, 0xFF).unwrap();
        assert_ne!(decoded.sealed_body(), original.sealed_body());
        assert_eq!(bytes.len(), body_at + 40);
    }

    #[test]
    fn space_derivation_largest_body_is_accepted_and_one_more_is_refused() {
        use SpaceDerivationPayloadError as E;
        let max = MAX_PAYLOAD as usize;
        for shape in all_shapes() {
            let fixed = shape.encode().len() - shape.sealed_body().len();
            let largest = max - fixed;
            let p = SpaceDerivationPayload::new(
                identity(),
                ns(),
                shape.origin(),
                shape.subject(),
                11,
                vec![0x5C; largest],
            )
            .unwrap();
            let mut bytes = p.encode();
            assert_eq!(bytes.len(), max);
            assert_eq!(SpaceDerivationPayload::decode(&bytes).unwrap(), p);

            let mut record = p.wal_record();
            record.lsn = Lsn(1);
            let DecodeOutcome::Record { record, .. } =
                WalRecord::decode_one(&record.encode()).unwrap()
            else {
                panic!("a maximal frame decodes to one record");
            };
            assert_eq!(record.payload.len(), max);
            drop(record);

            assert!(matches!(
                SpaceDerivationPayload::new(
                    identity(),
                    ns(),
                    shape.origin(),
                    shape.subject(),
                    11,
                    vec![0x5C; largest + 1],
                ),
                Err(E::BodyTooLarge { len }) if len == largest + 1
            ));

            let len_at = fixed - 4;
            bytes[len_at..fixed].copy_from_slice(&((largest + 1) as u32).to_le_bytes());
            bytes.push(0x5C);
            assert!(matches!(
                SpaceDerivationPayload::decode(&bytes),
                Err(E::BodyTooLarge { len }) if len == largest + 1
            ));
        }
    }

    mod properties {
        use super::*;
        use proptest::prelude::*;

        fn nonzero16() -> impl Strategy<Value = [u8; 16]> {
            proptest::array::uniform16(any::<u8>()).prop_filter("non-nil", |b| *b != [0; 16])
        }

        fn arb_origin() -> impl Strategy<Value = SpaceDerivationOrigin> {
            prop_oneof![
                nonzero16().prop_map(|b| SpaceDerivationOrigin::Extraction {
                    memory_id: MemoryId::from_be_bytes(b),
                }),
                (
                    nonzero16(),
                    proptest::array::uniform32(any::<u8>())
                        .prop_filter("nonzero", |d| *d != [0; 32])
                )
                    .prop_map(|(id, request_hash)| {
                        SpaceDerivationOrigin::Request {
                            request_id: RequestId(Uuid::from_bytes(id)),
                            request_hash,
                        }
                    }),
            ]
        }

        fn arb_payload() -> impl Strategy<Value = SpaceDerivationPayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                arb_origin(),
                proptest::option::of(nonzero16()),
                1u64..,
                proptest::collection::vec(any::<u8>(), 1..256),
            )
                .prop_map(|((n, s, g), namespace, origin, subject, at, body)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    SpaceDerivationPayload::new(
                        identity,
                        NamespaceId::from(namespace),
                        origin,
                        subject,
                        at,
                        body,
                    )
                    .unwrap()
                })
        }

        /// A successful decode is canonical: re-encoding gives the same bytes.
        fn decode_is_canonical(bytes: &[u8]) {
            if let Ok(p) = SpaceDerivationPayload::decode(bytes) {
                assert_eq!(p.encode(), bytes);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, .. ProptestConfig::default() })]

            #[test]
            fn space_derivation_prop_round_trips(p in arb_payload()) {
                let bytes = p.encode();
                prop_assert_eq!(bytes.len(), p.encoded_len());
                prop_assert_eq!(SpaceDerivationPayload::decode(&bytes).unwrap(), p);
            }

            #[test]
            fn space_derivation_prop_prefix_is_truncated(p in arb_payload(), cut in any::<prop::sample::Index>()) {
                let bytes = p.encode();
                let n = cut.index(bytes.len());
                prop_assert!(matches!(
                    SpaceDerivationPayload::decode(&bytes[..n]),
                    Err(SpaceDerivationPayloadError::Truncated)
                ));
            }

            #[test]
            fn space_derivation_prop_random_bytes_never_panic(bytes in proptest::collection::vec(any::<u8>(), 0..512)) {
                decode_is_canonical(&bytes);
                let mut framed = MARKER.to_vec();
                framed.push(SCHEMA);
                framed.extend_from_slice(&bytes);
                decode_is_canonical(&framed);
            }

            #[test]
            fn space_derivation_prop_mutated_encoding_never_panics(
                p in arb_payload(),
                at in any::<prop::sample::Index>(),
                mask in 1u8..,
                cut in any::<prop::sample::Index>(),
                tail in proptest::collection::vec(any::<u8>(), 0..8),
            ) {
                let mut bytes = p.encode();
                let i = at.index(bytes.len());
                bytes[i] ^= mask;
                decode_is_canonical(&bytes);
                let n = cut.index(bytes.len());
                decode_is_canonical(&bytes[..n]);
                bytes.extend_from_slice(&tail);
                decode_is_canonical(&bytes);
            }
        }
    }
}
