//! A space retirement ends one physical generation of a space. The record names the generation
//! exactly (namespace, space and generation), the shard-local namespace, the delete request that
//! retired it and that request's digest, and the time the retirement was staged at. Once the
//! record is synced the retirement must complete: replay drives it to the end through the
//! generation's owner, and a later generation of the same space is never touched by it.

use brain_core::{NamespaceId, RequestId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord};

const MARKER: &[u8] = b"space-native-retire\0";
const SCHEMA: u8 = 1;

/// The exact size of every encoded space retirement: marker, schema, identity, namespace, request
/// id, request digest and time.
pub const SPACE_RETIRE_PAYLOAD_LEN: usize = MARKER.len() + 1 + 48 + 4 + 16 + 32 + 8;

/// A payload guarantees a tenant namespace, a non-nil request id, a non-zero request digest and a
/// non-zero time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceRetirePayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    at_unix_nanos: u64,
}

impl SpaceRetirePayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        request_digest: [u8; 32],
        at_unix_nanos: u64,
    ) -> Result<Self, SpaceRetirePayloadError> {
        if namespace.is_system() {
            return Err(SpaceRetirePayloadError::SystemNamespace);
        }
        if request_id.0.is_nil() {
            return Err(SpaceRetirePayloadError::NilRequestId);
        }
        if request_digest == [0; 32] {
            return Err(SpaceRetirePayloadError::ZeroDigest);
        }
        if at_unix_nanos == 0 {
            return Err(SpaceRetirePayloadError::ZeroTime);
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            request_digest,
            at_unix_nanos,
        })
    }
    /// The generation this record retires, and no other.
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    /// The delete request that retired the generation.
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    /// The digest of the delete request; a repeat of the same id must carry the same digest.
    pub fn request_digest(&self) -> [u8; 32] {
        self.request_digest
    }
    /// The time the retirement was staged at. Replay destroys the generation's keys at this time.
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SPACE_RETIRE_PAYLOAD_LEN);
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(&self.namespace.raw().to_le_bytes());
        out.extend_from_slice(self.request_id.0.as_bytes());
        out.extend_from_slice(&self.request_digest);
        out.extend_from_slice(&self.at_unix_nanos.to_le_bytes());
        debug_assert_eq!(out.len(), SPACE_RETIRE_PAYLOAD_LEN);
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceRetirePayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(MARKER.len())? != MARKER {
            return Err(SpaceRetirePayloadError::Marker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceRetirePayloadError::Schema(schema));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceRetirePayloadError::Identity)?;
        let namespace = NamespaceId::from(r.u32()?);
        let request_id = RequestId(Uuid::from_bytes(r.a16()?));
        let request_digest: [u8; 32] = r.take(32)?.try_into().expect("32-byte slice");
        let at = u64::from_le_bytes(r.take(8)?.try_into().expect("eight-byte slice"));
        if !r.end() {
            return Err(SpaceRetirePayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, request_id, request_digest, at)
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame whose space differs
    /// from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceRetirePayloadError> {
        if record.kind != WalRecordKind::SpaceRetire {
            return Err(SpaceRetirePayloadError::WrongKind(record.kind.as_u8()));
        }
        if record.flags != 0 {
            return Err(SpaceRetirePayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceRetirePayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceRetire,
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
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceRetirePayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceRetirePayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceRetirePayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, SpaceRetirePayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceRetirePayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes, records that violate storage invariants, and frames
/// that disagree with their payload.
#[derive(Debug, thiserror::Error)]
pub enum SpaceRetirePayloadError {
    #[error("space retirement payload is truncated")]
    Truncated,
    #[error("bad space retirement marker")]
    Marker,
    #[error("unsupported space retirement schema {0}")]
    Schema(u8),
    #[error("space retirement in the system namespace")]
    SystemNamespace,
    #[error("space retirement request id is nil")]
    NilRequestId,
    #[error("space retirement request digest is zero")]
    ZeroDigest,
    #[error("space retirement time is zero")]
    ZeroTime,
    #[error("trailing space retirement bytes")]
    TrailingBytes,
    #[error("invalid space retirement identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("record kind 0x{0:02X} is not a space retirement")]
    WrongKind(u8),
    #[error("space retirement record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space retirement frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN as FRAME_HEADER};
    use super::super::{SpaceEditPayload, WalPayload, WalPayloadError};
    use super::*;

    const IDENTITY_AT: usize = MARKER.len() + 1;
    const NAMESPACE_AT: usize = IDENTITY_AT + 48;
    const REQUEST_AT: usize = NAMESPACE_AT + 4;
    const DIGEST_AT: usize = REQUEST_AT + 16;
    const TIME_AT: usize = DIGEST_AT + 32;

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
    fn rid() -> RequestId {
        RequestId::from([4; 16])
    }
    fn digest() -> [u8; 32] {
        [5; 32]
    }
    fn payload() -> SpaceRetirePayload {
        SpaceRetirePayload::new(identity(), ns(), rid(), digest(), 11).unwrap()
    }
    fn framed(p: &SpaceRetirePayload) -> WalRecord {
        let mut record = p.wal_record();
        record.lsn = Lsn(3);
        let DecodeOutcome::Record { record, .. } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        record
    }

    #[test]
    fn space_retire_payload_round_trips_at_its_fixed_size() {
        let p = payload();
        let bytes = p.encode();
        assert_eq!(bytes.len(), SPACE_RETIRE_PAYLOAD_LEN);
        assert_eq!(SPACE_RETIRE_PAYLOAD_LEN, 129);
        assert!(bytes.starts_with(MARKER));
        let decoded = SpaceRetirePayload::decode(&bytes).unwrap();
        assert_eq!(decoded, p);
        assert_eq!(decoded.identity(), identity());
        assert_eq!(decoded.local_namespace(), ns());
        assert_eq!(decoded.request_id(), rid());
        assert_eq!(decoded.request_digest(), digest());
        assert_eq!(decoded.at_unix_nanos(), 11);
    }

    #[test]
    fn space_retire_wal_record_frames_round_trip() {
        let p = payload();
        let record = p.wal_record();
        assert_eq!(record.kind, WalRecordKind::SpaceRetire);
        assert_eq!(record.kind.as_u8(), 0x6E);
        assert_eq!(record.flags, 0);
        assert_eq!(record.timestamp_ns, 11);
        assert_eq!(record.space_id_lo64, identity().space().0.as_u128() as u64);
        let decoded = framed(&p);
        assert_eq!(decoded.kind, WalRecordKind::SpaceRetire);
        assert_eq!(SpaceRetirePayload::from_wal_record(&decoded).unwrap(), p);
    }

    #[test]
    fn space_retire_generic_decode_requires_exact_dispatch() {
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceRetire, &payload().encode()),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn space_retire_frame_crc_refuses_corruption() {
        let mut record = payload().wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[FRAME_HEADER + TIME_AT] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_retire_from_wal_record_refuses_another_envelope() {
        use SpaceRetirePayloadError as E;
        let p = payload();

        let mut record = framed(&p);
        record.space_id_lo64 ^= 1;
        assert!(matches!(
            SpaceRetirePayload::from_wal_record(&record),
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
        record.payload = SpaceRetirePayload::new(sibling, ns(), rid(), digest(), 11)
            .unwrap()
            .encode();
        assert!(matches!(
            SpaceRetirePayload::from_wal_record(&record),
            Err(E::SpaceMismatch)
        ));

        let mut record = framed(&p);
        record.flags = 1;
        assert!(matches!(
            SpaceRetirePayload::from_wal_record(&record),
            Err(E::Flags(1))
        ));

        let mut record = framed(&p);
        record.kind = WalRecordKind::SpaceUsage;
        assert!(matches!(
            SpaceRetirePayload::from_wal_record(&record),
            Err(E::WrongKind(0x6D))
        ));

        let mut record = framed(&p);
        record.payload[0] ^= 1;
        assert!(matches!(
            SpaceRetirePayload::from_wal_record(&record),
            Err(E::Marker)
        ));
    }

    #[test]
    fn space_retire_never_decodes_as_another_kind() {
        let edit = SpaceEditPayload::new(identity(), ns(), rid(), 11, vec![0xAA; 40]).unwrap();
        assert!(matches!(
            SpaceRetirePayload::decode(&edit.encode()),
            Err(SpaceRetirePayloadError::Marker)
        ));
        assert!(SpaceEditPayload::decode(&payload().encode()).is_err());
    }

    #[test]
    fn space_retire_new_refuses_invalid_fields() {
        use SpaceRetirePayloadError as E;
        let new = |namespace: NamespaceId, request: RequestId, digest: [u8; 32], at: u64| {
            SpaceRetirePayload::new(identity(), namespace, request, digest, at)
        };
        assert!(matches!(
            new(NamespaceId::SYSTEM, rid(), digest(), 11),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(
            new(ns(), RequestId::from([0; 16]), digest(), 11),
            Err(E::NilRequestId)
        ));
        assert!(matches!(new(ns(), rid(), [0; 32], 11), Err(E::ZeroDigest)));
        assert!(matches!(new(ns(), rid(), digest(), 0), Err(E::ZeroTime)));
        assert!(new(ns(), rid(), digest(), 1).is_ok());
    }

    #[test]
    fn space_retire_decode_refuses_corruption() {
        use SpaceRetirePayloadError as E;
        let bytes = payload().encode();
        let decode_with = |at: std::ops::Range<usize>, value: &[u8]| {
            let mut bad = bytes.clone();
            bad[at].copy_from_slice(value);
            SpaceRetirePayload::decode(&bad)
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
            decode_with(REQUEST_AT..REQUEST_AT + 16, &[0; 16]),
            Err(E::NilRequestId)
        ));
        assert!(matches!(
            decode_with(DIGEST_AT..DIGEST_AT + 32, &[0; 32]),
            Err(E::ZeroDigest)
        ));
        assert!(matches!(
            decode_with(TIME_AT..TIME_AT + 8, &[0; 8]),
            Err(E::ZeroTime)
        ));
        assert_eq!(TIME_AT + 8, SPACE_RETIRE_PAYLOAD_LEN);
    }

    #[test]
    fn space_retire_decode_refuses_every_truncation_and_any_trailing_byte() {
        use SpaceRetirePayloadError as E;
        let bytes = payload().encode();
        for n in 0..bytes.len() {
            let result = SpaceRetirePayload::decode(&bytes[..n]);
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
                SpaceRetirePayload::decode(&trail),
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

        fn arb_payload() -> impl Strategy<Value = SpaceRetirePayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                nonzero16(),
                proptest::array::uniform32(any::<u8>()).prop_filter("non-zero", |b| *b != [0; 32]),
                1u64..,
            )
                .prop_map(|((n, s, g), namespace, request, digest, at)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    SpaceRetirePayload::new(
                        identity,
                        NamespaceId::from(namespace),
                        RequestId::from(request),
                        digest,
                        at,
                    )
                    .unwrap()
                })
        }

        /// A successful decode is canonical: re-encoding gives the same bytes.
        fn decode_is_canonical(bytes: &[u8]) {
            if let Ok(p) = SpaceRetirePayload::decode(bytes) {
                assert_eq!(p.encode(), bytes);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, .. ProptestConfig::default() })]

            #[test]
            fn space_retire_prop_round_trips(p in arb_payload()) {
                let bytes = p.encode();
                prop_assert_eq!(bytes.len(), SPACE_RETIRE_PAYLOAD_LEN);
                prop_assert_eq!(SpaceRetirePayload::decode(&bytes).unwrap(), p);
            }

            #[test]
            fn space_retire_prop_mutated_encoding_never_panics(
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
