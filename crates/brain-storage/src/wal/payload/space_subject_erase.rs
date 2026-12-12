//! A space subject erasure removes one subject from one physical generation of a space. The
//! record names the generation exactly (namespace, space and generation), the shard-local
//! namespace, the subject, the erasure request, the time the erasure was staged at, and how many
//! of the subject's memories one sweep step withdraws. Once the record is synced the erasure must
//! complete: replay destroys the subject's keys in that generation and sweeps its rows, and no
//! other generation, space or subject is touched by it.

use brain_core::{NamespaceId, RequestId, SpaceId, SubjectId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord};

const MARKER: &[u8] = b"space-native-subject-erase\0";
const SCHEMA: u8 = 1;

/// The most memories one sweep step of a subject erasure withdraws.
pub const MAX_SPACE_SUBJECT_ERASE_LIMIT: u16 = 1024;

/// The exact size of every encoded space subject erasure: marker, schema, identity, namespace,
/// subject, request id, time and sweep limit.
pub const SPACE_SUBJECT_ERASE_PAYLOAD_LEN: usize = MARKER.len() + 1 + 48 + 4 + 16 + 16 + 8 + 2;

/// A payload guarantees a tenant namespace, an end-user subject (never the knowledge base), a
/// non-nil request id, a non-zero time and a sweep limit of 1 to
/// [`MAX_SPACE_SUBJECT_ERASE_LIMIT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceSubjectErasePayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    subject: SubjectId,
    request_id: RequestId,
    at_unix_nanos: u64,
    limit: u16,
}

impl SpaceSubjectErasePayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        subject: SubjectId,
        request_id: RequestId,
        at_unix_nanos: u64,
        limit: u16,
    ) -> Result<Self, SpaceSubjectErasePayloadError> {
        if namespace.is_system() {
            return Err(SpaceSubjectErasePayloadError::SystemNamespace);
        }
        if subject.is_knowledge_base() {
            return Err(SpaceSubjectErasePayloadError::KnowledgeBaseSubject);
        }
        if request_id.0.is_nil() {
            return Err(SpaceSubjectErasePayloadError::NilRequestId);
        }
        if at_unix_nanos == 0 {
            return Err(SpaceSubjectErasePayloadError::ZeroTime);
        }
        if !(1..=MAX_SPACE_SUBJECT_ERASE_LIMIT).contains(&limit) {
            return Err(SpaceSubjectErasePayloadError::Limit(limit));
        }
        Ok(Self {
            identity,
            namespace,
            subject,
            request_id,
            at_unix_nanos,
            limit,
        })
    }
    /// The generation this record erases the subject from, and no other.
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    /// The subject whose keys and rows in the generation are erased.
    pub fn subject(&self) -> SubjectId {
        self.subject
    }
    /// The erasure request that staged this record.
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    /// The time the erasure was staged at. Replay destroys the subject's keys at this time.
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
    /// How many of the subject's memories one sweep step withdraws.
    pub fn limit(&self) -> u16 {
        self.limit
    }
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SPACE_SUBJECT_ERASE_PAYLOAD_LEN);
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(&self.namespace.raw().to_le_bytes());
        out.extend_from_slice(&self.subject.to_bytes());
        out.extend_from_slice(self.request_id.0.as_bytes());
        out.extend_from_slice(&self.at_unix_nanos.to_le_bytes());
        out.extend_from_slice(&self.limit.to_le_bytes());
        debug_assert_eq!(out.len(), SPACE_SUBJECT_ERASE_PAYLOAD_LEN);
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceSubjectErasePayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(MARKER.len())? != MARKER {
            return Err(SpaceSubjectErasePayloadError::Marker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceSubjectErasePayloadError::Schema(schema));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceSubjectErasePayloadError::Identity)?;
        let namespace = NamespaceId::from(r.u32()?);
        let subject = SubjectId::from_bytes(r.a16()?);
        let request_id = RequestId(Uuid::from_bytes(r.a16()?));
        let at = u64::from_le_bytes(r.take(8)?.try_into().expect("eight-byte slice"));
        let limit = u16::from_le_bytes(r.take(2)?.try_into().expect("two-byte slice"));
        if !r.end() {
            return Err(SpaceSubjectErasePayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, subject, request_id, at, limit)
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame whose space differs
    /// from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceSubjectErasePayloadError> {
        if record.kind != WalRecordKind::SpaceSubjectErase {
            return Err(SpaceSubjectErasePayloadError::WrongKind(
                record.kind.as_u8(),
            ));
        }
        if record.flags != 0 {
            return Err(SpaceSubjectErasePayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceSubjectErasePayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceSubjectErase,
            flags: 0,
            timestamp_ns: self.at_unix_nanos,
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
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceSubjectErasePayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceSubjectErasePayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceSubjectErasePayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, SpaceSubjectErasePayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceSubjectErasePayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes, records that violate storage invariants, and frames
/// that disagree with their payload.
#[derive(Debug, thiserror::Error)]
pub enum SpaceSubjectErasePayloadError {
    #[error("space subject erasure payload is truncated")]
    Truncated,
    #[error("bad space subject erasure marker")]
    Marker,
    #[error("unsupported space subject erasure schema {0}")]
    Schema(u8),
    #[error("space subject erasure in the system namespace")]
    SystemNamespace,
    #[error("space subject erasure names the knowledge base, which no erasure reaches")]
    KnowledgeBaseSubject,
    #[error("space subject erasure request id is nil")]
    NilRequestId,
    #[error("space subject erasure time is zero")]
    ZeroTime,
    #[error(
        "space subject erasure sweeps 1 to {MAX_SPACE_SUBJECT_ERASE_LIMIT} memories per step, not {0}"
    )]
    Limit(u16),
    #[error("trailing space subject erasure bytes")]
    TrailingBytes,
    #[error("invalid space subject erasure identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("record kind 0x{0:02X} is not a space subject erasure")]
    WrongKind(u8),
    #[error("space subject erasure record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space subject erasure frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN as FRAME_HEADER};
    use super::super::{SpaceRetirePayload, WalPayload, WalPayloadError};
    use super::*;

    const IDENTITY_AT: usize = MARKER.len() + 1;
    const NAMESPACE_AT: usize = IDENTITY_AT + 48;
    const SUBJECT_AT: usize = NAMESPACE_AT + 4;
    const REQUEST_AT: usize = SUBJECT_AT + 16;
    const TIME_AT: usize = REQUEST_AT + 16;
    const LIMIT_AT: usize = TIME_AT + 8;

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
    fn subject() -> SubjectId {
        SubjectId::from_bytes([6; 16])
    }
    fn rid() -> RequestId {
        RequestId::from([4; 16])
    }
    fn payload() -> SpaceSubjectErasePayload {
        SpaceSubjectErasePayload::new(identity(), ns(), subject(), rid(), 11, 1000).unwrap()
    }
    fn framed(p: &SpaceSubjectErasePayload) -> WalRecord {
        let mut record = p.wal_record();
        record.lsn = Lsn(3);
        let DecodeOutcome::Record { record, .. } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        record
    }

    #[test]
    fn space_subject_erase_payload_round_trips_at_its_fixed_size() {
        let p = payload();
        let bytes = p.encode();
        assert_eq!(bytes.len(), SPACE_SUBJECT_ERASE_PAYLOAD_LEN);
        assert_eq!(SPACE_SUBJECT_ERASE_PAYLOAD_LEN, 122);
        assert!(bytes.starts_with(MARKER));
        let decoded = SpaceSubjectErasePayload::decode(&bytes).unwrap();
        assert_eq!(decoded, p);
        assert_eq!(decoded.identity(), identity());
        assert_eq!(decoded.local_namespace(), ns());
        assert_eq!(decoded.subject(), subject());
        assert_eq!(decoded.request_id(), rid());
        assert_eq!(decoded.at_unix_nanos(), 11);
        assert_eq!(decoded.limit(), 1000);
    }

    #[test]
    fn space_subject_erase_wal_record_frames_round_trip() {
        let p = payload();
        let record = p.wal_record();
        assert_eq!(record.kind, WalRecordKind::SpaceSubjectErase);
        assert_eq!(record.kind.as_u8(), 0x6F);
        assert_eq!(record.flags, 0);
        assert_eq!(record.timestamp_ns, 11);
        assert_eq!(record.space_id_lo64, identity().space().0.as_u128() as u64);
        let decoded = framed(&p);
        assert_eq!(decoded.kind, WalRecordKind::SpaceSubjectErase);
        assert_eq!(
            SpaceSubjectErasePayload::from_wal_record(&decoded).unwrap(),
            p
        );
    }

    #[test]
    fn space_subject_erase_generic_decode_requires_exact_dispatch() {
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceSubjectErase, &payload().encode()),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn space_subject_erase_frame_crc_refuses_corruption() {
        let mut record = payload().wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[FRAME_HEADER + SUBJECT_AT] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_subject_erase_from_wal_record_refuses_another_envelope() {
        use SpaceSubjectErasePayloadError as E;
        let p = payload();

        let mut record = framed(&p);
        record.space_id_lo64 ^= 1;
        assert!(matches!(
            SpaceSubjectErasePayload::from_wal_record(&record),
            Err(E::SpaceMismatch)
        ));

        // A payload for a sibling space inside a frame addressed to this one.
        let sibling = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([9; 16]),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let mut record = framed(&p);
        record.payload = SpaceSubjectErasePayload::new(sibling, ns(), subject(), rid(), 11, 1000)
            .unwrap()
            .encode();
        assert!(matches!(
            SpaceSubjectErasePayload::from_wal_record(&record),
            Err(E::SpaceMismatch)
        ));

        let mut record = framed(&p);
        record.flags = 1;
        assert!(matches!(
            SpaceSubjectErasePayload::from_wal_record(&record),
            Err(E::Flags(1))
        ));

        let mut record = framed(&p);
        record.kind = WalRecordKind::SpaceRetire;
        assert!(matches!(
            SpaceSubjectErasePayload::from_wal_record(&record),
            Err(E::WrongKind(0x6E))
        ));

        let mut record = framed(&p);
        record.payload[0] ^= 1;
        assert!(matches!(
            SpaceSubjectErasePayload::from_wal_record(&record),
            Err(E::Marker)
        ));
    }

    #[test]
    fn space_subject_erase_never_decodes_as_a_retirement() {
        let retire = SpaceRetirePayload::new(identity(), ns(), rid(), [5; 32], 11).unwrap();
        assert!(matches!(
            SpaceSubjectErasePayload::decode(&retire.encode()),
            Err(SpaceSubjectErasePayloadError::Marker)
        ));
        assert!(SpaceRetirePayload::decode(&payload().encode()).is_err());
    }

    #[test]
    fn space_subject_erase_new_refuses_invalid_fields() {
        use SpaceSubjectErasePayloadError as E;
        let new = |namespace: NamespaceId,
                   subject: SubjectId,
                   request: RequestId,
                   at: u64,
                   limit: u16| {
            SpaceSubjectErasePayload::new(identity(), namespace, subject, request, at, limit)
        };
        assert!(matches!(
            new(NamespaceId::SYSTEM, subject(), rid(), 11, 1),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(
            new(ns(), SubjectId::KNOWLEDGE_BASE, rid(), 11, 1),
            Err(E::KnowledgeBaseSubject)
        ));
        assert!(matches!(
            new(ns(), subject(), RequestId::from([0; 16]), 11, 1),
            Err(E::NilRequestId)
        ));
        assert!(matches!(
            new(ns(), subject(), rid(), 0, 1),
            Err(E::ZeroTime)
        ));
        assert!(matches!(
            new(ns(), subject(), rid(), 11, 0),
            Err(E::Limit(0))
        ));
        assert!(matches!(
            new(
                ns(),
                subject(),
                rid(),
                11,
                MAX_SPACE_SUBJECT_ERASE_LIMIT + 1
            ),
            Err(E::Limit(1025))
        ));
        assert!(new(ns(), subject(), rid(), 1, 1).is_ok());
        assert!(new(ns(), subject(), rid(), 1, MAX_SPACE_SUBJECT_ERASE_LIMIT).is_ok());
    }

    #[test]
    fn space_subject_erase_decode_refuses_corruption() {
        use SpaceSubjectErasePayloadError as E;
        let bytes = payload().encode();
        let decode_with = |at: std::ops::Range<usize>, value: &[u8]| {
            let mut bad = bytes.clone();
            bad[at].copy_from_slice(value);
            SpaceSubjectErasePayload::decode(&bad)
        };
        let marker = MARKER.len();

        assert!(matches!(decode_with(0..1, b"t"), Err(E::Marker)));
        assert!(matches!(
            decode_with(marker - 1..marker, b"x"),
            Err(E::Marker)
        ));
        assert!(matches!(
            decode_with(marker..marker + 1, &[9]),
            Err(E::Schema(9))
        ));
        for (part, which) in ["namespace", "space", "generation"].iter().enumerate() {
            let start = IDENTITY_AT + part * 16;
            assert!(matches!(
                decode_with(start..start + 16, &[0; 16]),
                Err(E::Identity(SpaceLayoutError::NilIdentity(w))) if w == *which
            ));
        }
        assert!(matches!(
            decode_with(NAMESPACE_AT..NAMESPACE_AT + 4, &[0; 4]),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(
            decode_with(SUBJECT_AT..SUBJECT_AT + 16, &[0; 16]),
            Err(E::KnowledgeBaseSubject)
        ));
        assert!(matches!(
            decode_with(REQUEST_AT..REQUEST_AT + 16, &[0; 16]),
            Err(E::NilRequestId)
        ));
        assert!(matches!(
            decode_with(TIME_AT..TIME_AT + 8, &[0; 8]),
            Err(E::ZeroTime)
        ));
        assert!(matches!(
            decode_with(LIMIT_AT..LIMIT_AT + 2, &[0; 2]),
            Err(E::Limit(0))
        ));
        assert!(matches!(
            decode_with(LIMIT_AT..LIMIT_AT + 2, &1025u16.to_le_bytes()),
            Err(E::Limit(1025))
        ));
        assert_eq!(LIMIT_AT + 2, SPACE_SUBJECT_ERASE_PAYLOAD_LEN);
    }

    #[test]
    fn space_subject_erase_decode_refuses_every_truncation_and_any_trailing_byte() {
        use SpaceSubjectErasePayloadError as E;
        let bytes = payload().encode();
        for n in 0..bytes.len() {
            let result = SpaceSubjectErasePayload::decode(&bytes[..n]);
            assert!(
                matches!(result, Err(E::Truncated)),
                "prefix {n} of {} gave {result:?}",
                bytes.len()
            );
        }
        for extra in [&[0u8][..], &[0xFF], &[0; 7]] {
            let mut trail = bytes.clone();
            trail.extend_from_slice(extra);
            assert!(matches!(
                SpaceSubjectErasePayload::decode(&trail),
                Err(E::TrailingBytes)
            ));
        }
    }

    mod properties {
        use super::*;
        use proptest::prelude::*;

        fn nonzero16() -> impl Strategy<Value = [u8; 16]> {
            proptest::array::uniform16(any::<u8>()).prop_filter("non-nil", |b| *b != [0; 16])
        }

        fn arb_payload() -> impl Strategy<Value = SpaceSubjectErasePayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                nonzero16(),
                nonzero16(),
                1u64..,
                1u16..=MAX_SPACE_SUBJECT_ERASE_LIMIT,
            )
                .prop_map(|((n, s, g), namespace, subject, request, at, limit)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    SpaceSubjectErasePayload::new(
                        identity,
                        NamespaceId::from(namespace),
                        SubjectId::from_bytes(subject),
                        RequestId::from(request),
                        at,
                        limit,
                    )
                    .unwrap()
                })
        }

        /// A successful decode is canonical: re-encoding gives the same bytes.
        fn decode_is_canonical(bytes: &[u8]) {
            if let Ok(p) = SpaceSubjectErasePayload::decode(bytes) {
                assert_eq!(p.encode(), bytes);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, .. ProptestConfig::default() })]

            #[test]
            fn space_subject_erase_prop_round_trips(p in arb_payload()) {
                let bytes = p.encode();
                prop_assert_eq!(bytes.len(), SPACE_SUBJECT_ERASE_PAYLOAD_LEN);
                prop_assert_eq!(SpaceSubjectErasePayload::decode(&bytes).unwrap(), p);
            }

            #[test]
            fn space_subject_erase_prop_mutated_encoding_never_panics(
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
