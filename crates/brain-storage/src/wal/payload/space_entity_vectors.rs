//! A space entity vectors record belongs to one physical generation. It carries one batch of
//! entity embeddings as a sealed body: each entry's vector is sealed under its subject's key, or
//! under the space payload key when it has none. This layer never interprets the body. Replay
//! applies it only through that generation's owner.

use brain_core::{NamespaceId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord};

const MARKER: &[u8] = b"space-native-entity-vectors\0";
const SCHEMA: u8 = 1;
/// Bytes before the body: marker, schema, identity, namespace, batch, time and body length.
const HEADER_LEN: usize = MARKER.len() + 1 + 48 + 4 + 16 + 8 + 4;

/// The largest body one space entity vectors record carries.
pub const MAX_SPACE_ENTITY_VECTORS_BODY: usize = 256 * 1024;

/// A payload guarantees a tenant namespace, a non-nil batch id, a non-zero derivation time and
/// a body of 1..=[`MAX_SPACE_ENTITY_VECTORS_BODY`] bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceEntityVectorsPayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    body: Vec<u8>,
}

impl SpaceEntityVectorsPayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        body: Vec<u8>,
    ) -> Result<Self, SpaceEntityVectorsPayloadError> {
        if namespace.is_system() {
            return Err(SpaceEntityVectorsPayloadError::SystemNamespace);
        }
        if batch == [0; 16] {
            return Err(SpaceEntityVectorsPayloadError::NilBatch);
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceEntityVectorsPayloadError::ZeroTime);
        }
        if body.is_empty() {
            return Err(SpaceEntityVectorsPayloadError::EmptyBody);
        }
        if body.len() > MAX_SPACE_ENTITY_VECTORS_BODY {
            return Err(SpaceEntityVectorsPayloadError::BodyTooLarge { len: body.len() });
        }
        Ok(Self {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            body,
        })
    }
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    /// The batch id; a repeat of the same id must carry the same body.
    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }
    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }
    /// The entity vector entries; every vector in it is sealed.
    pub fn body(&self) -> &[u8] {
        &self.body
    }
    fn encoded_len(&self) -> usize {
        HEADER_LEN + self.body.len()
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
        out.extend_from_slice(&self.batch);
        out.extend_from_slice(&self.derived_at_unix_nanos.to_le_bytes());
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.body);
        debug_assert_eq!(out.len(), self.encoded_len());
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceEntityVectorsPayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(MARKER.len())? != MARKER {
            return Err(SpaceEntityVectorsPayloadError::Marker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceEntityVectorsPayloadError::Schema(schema));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceEntityVectorsPayloadError::Identity)?;
        let namespace = NamespaceId::from(r.u32()?);
        let batch = r.a16()?;
        let derived_at = r.u64()?;
        let len = r.u32()? as usize;
        if len > MAX_SPACE_ENTITY_VECTORS_BODY {
            return Err(SpaceEntityVectorsPayloadError::BodyTooLarge { len });
        }
        let body = r.take(len)?.to_vec();
        if !r.end() {
            return Err(SpaceEntityVectorsPayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, batch, derived_at, body)
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame whose space differs
    /// from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceEntityVectorsPayloadError> {
        if record.kind != WalRecordKind::SpaceEntityVectors {
            return Err(SpaceEntityVectorsPayloadError::WrongKind(
                record.kind.as_u8(),
            ));
        }
        if record.flags != 0 {
            return Err(SpaceEntityVectorsPayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceEntityVectorsPayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceEntityVectors,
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
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceEntityVectorsPayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceEntityVectorsPayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceEntityVectorsPayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, SpaceEntityVectorsPayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64, SpaceEntityVectorsPayloadError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceEntityVectorsPayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes, records that violate storage invariants, and frames
/// that disagree with their payload.
#[derive(Debug, thiserror::Error)]
pub enum SpaceEntityVectorsPayloadError {
    #[error("space entity vectors payload is truncated")]
    Truncated,
    #[error("bad space entity vectors marker")]
    Marker,
    #[error("unsupported space entity vectors schema {0}")]
    Schema(u8),
    #[error("space entity vectors in the system namespace")]
    SystemNamespace,
    #[error("space entity vectors batch id is nil")]
    NilBatch,
    #[error("space entity vectors time is zero")]
    ZeroTime,
    #[error("space entity vectors body is empty")]
    EmptyBody,
    #[error("space entity vectors body of {len} bytes exceeds the record limit")]
    BodyTooLarge { len: usize },
    #[error("trailing space entity vectors bytes")]
    TrailingBytes,
    #[error("invalid space entity vectors identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("record kind 0x{0:02X} is not a space entity vectors record")]
    WrongKind(u8),
    #[error("space entity vectors record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space entity vectors frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN as FRAME_HEADER};
    use super::super::{WalPayload, WalPayloadError};
    use super::*;

    const IDENTITY_AT: usize = MARKER.len() + 1;
    const NAMESPACE_AT: usize = IDENTITY_AT + 48;
    const BATCH_AT: usize = NAMESPACE_AT + 4;
    const TIME_AT: usize = BATCH_AT + 16;
    const LEN_AT: usize = TIME_AT + 8;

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
    fn payload() -> SpaceEntityVectorsPayload {
        SpaceEntityVectorsPayload::new(identity(), ns(), [4; 16], 11, vec![0xAA; 40]).unwrap()
    }
    fn framed(p: &SpaceEntityVectorsPayload) -> WalRecord {
        let mut record = p.wal_record();
        record.lsn = Lsn(3);
        let DecodeOutcome::Record { record, .. } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        record
    }

    #[test]
    fn space_entity_vectors_payload_round_trips() {
        let p = payload();
        let bytes = p.encode();
        assert_eq!(bytes.len(), HEADER_LEN + 40);
        let decoded = SpaceEntityVectorsPayload::decode(&bytes).unwrap();
        assert_eq!(decoded, p);
        assert_eq!(decoded.identity(), identity());
        assert_eq!(decoded.local_namespace(), ns());
        assert_eq!(decoded.batch(), [4; 16]);
        assert_eq!(decoded.derived_at_unix_nanos(), 11);
        assert_eq!(decoded.body(), &[0xAA; 40][..]);
    }

    #[test]
    fn space_entity_vectors_wal_record_frames_round_trip() {
        let p = payload();
        let record = p.wal_record();
        assert_eq!(record.kind, WalRecordKind::SpaceEntityVectors);
        assert_eq!(record.flags, 0);
        assert_eq!(record.timestamp_ns, 11);
        assert_eq!(record.space_id_lo64, identity().space().0.as_u128() as u64);
        let decoded = framed(&p);
        assert_eq!(decoded.kind, WalRecordKind::SpaceEntityVectors);
        assert_eq!(
            SpaceEntityVectorsPayload::from_wal_record(&decoded).unwrap(),
            p
        );
    }

    #[test]
    fn space_entity_vectors_generic_decode_requires_exact_dispatch() {
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceEntityVectors, &payload().encode()),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn space_entity_vectors_frame_crc_refuses_corruption() {
        let mut record = payload().wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[FRAME_HEADER + LEN_AT + 4] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_entity_vectors_from_wal_record_refuses_identity_mismatch() {
        use SpaceEntityVectorsPayloadError as E;
        let p = payload();
        let mut record = framed(&p);
        record.space_id_lo64 ^= 1;
        assert!(matches!(
            SpaceEntityVectorsPayload::from_wal_record(&record),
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
        record.payload = SpaceEntityVectorsPayload::new(sibling, ns(), [4; 16], 11, vec![0xAA; 40])
            .unwrap()
            .encode();
        assert!(matches!(
            SpaceEntityVectorsPayload::from_wal_record(&record),
            Err(E::SpaceMismatch)
        ));

        let mut record = framed(&p);
        record.flags = 1;
        assert!(matches!(
            SpaceEntityVectorsPayload::from_wal_record(&record),
            Err(E::Flags(1))
        ));

        let mut record = framed(&p);
        record.kind = WalRecordKind::SpaceLink;
        assert!(matches!(
            SpaceEntityVectorsPayload::from_wal_record(&record),
            Err(E::WrongKind(0x69))
        ));

        let mut record = framed(&p);
        record.payload[0] ^= 1;
        assert!(matches!(
            SpaceEntityVectorsPayload::from_wal_record(&record),
            Err(E::Marker)
        ));
    }

    #[test]
    fn space_entity_vectors_new_refuses_invalid_fields() {
        use SpaceEntityVectorsPayloadError as E;
        let new = |namespace: NamespaceId, batch: [u8; 16], at: u64, body: Vec<u8>| {
            SpaceEntityVectorsPayload::new(identity(), namespace, batch, at, body)
        };
        assert!(matches!(
            new(NamespaceId::SYSTEM, [4; 16], 11, vec![1]),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(new(ns(), [0; 16], 11, vec![1]), Err(E::NilBatch)));
        assert!(matches!(new(ns(), [4; 16], 0, vec![1]), Err(E::ZeroTime)));
        assert!(matches!(
            new(ns(), [4; 16], 11, Vec::new()),
            Err(E::EmptyBody)
        ));
        assert!(new(ns(), [4; 16], 11, vec![1; MAX_SPACE_ENTITY_VECTORS_BODY]).is_ok());
        assert!(matches!(
            new(ns(), [4; 16], 11, vec![1; MAX_SPACE_ENTITY_VECTORS_BODY + 1]),
            Err(E::BodyTooLarge { len }) if len == MAX_SPACE_ENTITY_VECTORS_BODY + 1
        ));
    }

    #[test]
    fn space_entity_vectors_decode_refuses_corruption() {
        use SpaceEntityVectorsPayloadError as E;
        let bytes = payload().encode();
        let decode_with = |at: std::ops::Range<usize>, value: &[u8]| {
            let mut bad = bytes.clone();
            bad[at].copy_from_slice(value);
            SpaceEntityVectorsPayload::decode(&bad)
        };

        assert!(matches!(decode_with(0..1, b"t"), Err(E::Marker)));
        assert!(matches!(
            decode_with(MARKER.len()..MARKER.len() + 1, &[9]),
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
            decode_with(BATCH_AT..BATCH_AT + 16, &[0; 16]),
            Err(E::NilBatch)
        ));
        assert!(matches!(
            decode_with(TIME_AT..TIME_AT + 8, &[0; 8]),
            Err(E::ZeroTime)
        ));
        assert!(matches!(
            decode_with(
                LEN_AT..LEN_AT + 4,
                &(MAX_SPACE_ENTITY_VECTORS_BODY as u32 + 1).to_le_bytes()
            ),
            Err(E::BodyTooLarge { len }) if len == MAX_SPACE_ENTITY_VECTORS_BODY + 1
        ));

        let mut empty = bytes[..LEN_AT].to_vec();
        empty.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            SpaceEntityVectorsPayload::decode(&empty),
            Err(E::EmptyBody)
        ));

        for n in 0..bytes.len() {
            let result = SpaceEntityVectorsPayload::decode(&bytes[..n]);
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
                SpaceEntityVectorsPayload::decode(&trail),
                Err(E::TrailingBytes)
            ));
        }
    }

    #[test]
    fn space_entity_vectors_largest_body_is_accepted_and_one_more_is_refused() {
        use SpaceEntityVectorsPayloadError as E;
        let p = SpaceEntityVectorsPayload::new(
            identity(),
            ns(),
            [4; 16],
            11,
            vec![0x5C; MAX_SPACE_ENTITY_VECTORS_BODY],
        )
        .unwrap();
        let mut bytes = p.encode();
        assert_eq!(SpaceEntityVectorsPayload::decode(&bytes).unwrap(), p);
        assert_eq!(
            framed(&p).payload.len(),
            HEADER_LEN + MAX_SPACE_ENTITY_VECTORS_BODY
        );

        bytes[LEN_AT..LEN_AT + 4]
            .copy_from_slice(&(MAX_SPACE_ENTITY_VECTORS_BODY as u32 + 1).to_le_bytes());
        bytes.push(0x5C);
        assert!(matches!(
            SpaceEntityVectorsPayload::decode(&bytes),
            Err(E::BodyTooLarge { len }) if len == MAX_SPACE_ENTITY_VECTORS_BODY + 1
        ));
    }

    mod properties {
        use super::*;
        use proptest::prelude::*;

        fn nonzero16() -> impl Strategy<Value = [u8; 16]> {
            proptest::array::uniform16(any::<u8>()).prop_filter("non-nil", |b| *b != [0; 16])
        }

        fn arb_payload() -> impl Strategy<Value = SpaceEntityVectorsPayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                nonzero16(),
                1u64..,
                proptest::collection::vec(any::<u8>(), 1..256),
            )
                .prop_map(|((n, s, g), namespace, batch, at, body)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    SpaceEntityVectorsPayload::new(
                        identity,
                        NamespaceId::from(namespace),
                        batch,
                        at,
                        body,
                    )
                    .unwrap()
                })
        }

        /// A successful decode is canonical: re-encoding gives the same bytes.
        fn decode_is_canonical(bytes: &[u8]) {
            if let Ok(p) = SpaceEntityVectorsPayload::decode(bytes) {
                assert_eq!(p.encode(), bytes);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, .. ProptestConfig::default() })]

            #[test]
            fn space_entity_vectors_prop_round_trips(p in arb_payload()) {
                let bytes = p.encode();
                prop_assert_eq!(bytes.len(), p.encoded_len());
                prop_assert_eq!(SpaceEntityVectorsPayload::decode(&bytes).unwrap(), p);
            }

            #[test]
            fn space_entity_vectors_prop_mutated_encoding_never_panics(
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
