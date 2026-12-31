//! A space key rotation moves one physical generation of a space onto the next generation of its
//! root key. The record names the generation exactly (namespace, space and generation), the
//! shard-local namespace, the rotation the keystore staged, the root generation it activates and
//! the time it was logged at. It carries no key material: the staged key stays sealed in the
//! namespace's custody, and the record names it. Once the record is synced the rotation must
//! complete: replay re-keys the generation's name tags under the staged key, publishes them at the
//! record's position and activates the staged generation; no other generation or space is touched.

use brain_core::{NamespaceId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord};

const MARKER: &[u8] = b"space-native-key-rotation\0";
const SCHEMA: u8 = 1;

/// The exact size of every encoded space key rotation: marker, schema, identity, namespace,
/// rotation id, target generation and time.
pub const SPACE_KEY_ROTATION_PAYLOAD_LEN: usize = MARKER.len() + 1 + 48 + 4 + 16 + 4 + 8;

/// A payload guarantees a tenant namespace, a non-nil rotation id, a target generation past the
/// first (a root is minted on generation 1) and a non-zero time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceKeyRotationPayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    rotation: [u8; 16],
    to_generation: u32,
    at_unix_nanos: u64,
}

impl SpaceKeyRotationPayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        rotation: [u8; 16],
        to_generation: u32,
        at_unix_nanos: u64,
    ) -> Result<Self, SpaceKeyRotationPayloadError> {
        if namespace.is_system() {
            return Err(SpaceKeyRotationPayloadError::SystemNamespace);
        }
        if rotation == [0; 16] {
            return Err(SpaceKeyRotationPayloadError::NilRotation);
        }
        if to_generation < 2 {
            return Err(SpaceKeyRotationPayloadError::Generation(to_generation));
        }
        if at_unix_nanos == 0 {
            return Err(SpaceKeyRotationPayloadError::ZeroTime);
        }
        Ok(Self {
            identity,
            namespace,
            rotation,
            to_generation,
            at_unix_nanos,
        })
    }
    /// The generation whose root key rotates, and no other.
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    /// The rotation the keystore staged.
    pub fn rotation(&self) -> [u8; 16] {
        self.rotation
    }
    /// The root generation the rotation activates.
    pub fn target_generation(&self) -> u32 {
        self.to_generation
    }
    /// The time the rotation was logged at; its re-keyed tags publish at it.
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SPACE_KEY_ROTATION_PAYLOAD_LEN);
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(&self.namespace.raw().to_le_bytes());
        out.extend_from_slice(&self.rotation);
        out.extend_from_slice(&self.to_generation.to_le_bytes());
        out.extend_from_slice(&self.at_unix_nanos.to_le_bytes());
        debug_assert_eq!(out.len(), SPACE_KEY_ROTATION_PAYLOAD_LEN);
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceKeyRotationPayloadError> {
        if bytes.len() != SPACE_KEY_ROTATION_PAYLOAD_LEN {
            return Err(SpaceKeyRotationPayloadError::Length(bytes.len()));
        }
        let (marker, rest) = bytes.split_at(MARKER.len());
        if marker != MARKER {
            return Err(SpaceKeyRotationPayloadError::Marker);
        }
        let (schema, rest) = rest.split_at(1);
        if schema[0] != SCHEMA {
            return Err(SpaceKeyRotationPayloadError::Schema(schema[0]));
        }
        let (namespace_uuid, rest) = rest.split_at(16);
        let (space, rest) = rest.split_at(16);
        let (generation, rest) = rest.split_at(16);
        let (namespace, rest) = rest.split_at(4);
        let (rotation, rest) = rest.split_at(16);
        let (to_generation, at) = rest.split_at(4);
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(array(namespace_uuid)),
            SpaceId::from(array::<16>(space)),
            Uuid::from_bytes(array(generation)),
        )
        .map_err(SpaceKeyRotationPayloadError::Identity)?;
        Self::new(
            identity,
            NamespaceId::from(u32::from_le_bytes(array(namespace))),
            array(rotation),
            u32::from_le_bytes(array(to_generation)),
            u64::from_le_bytes(array(at)),
        )
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame whose space differs
    /// from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceKeyRotationPayloadError> {
        if record.kind != WalRecordKind::SpaceKeyRotation {
            return Err(SpaceKeyRotationPayloadError::WrongKind(record.kind.as_u8()));
        }
        if record.flags != 0 {
            return Err(SpaceKeyRotationPayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceKeyRotationPayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceKeyRotation,
            flags: 0,
            timestamp_ns: self.at_unix_nanos,
            space_id_lo64: self.identity.space().0.as_u128() as u64,
            payload: self.encode(),
        }
    }
}

fn array<const N: usize>(bytes: &[u8]) -> [u8; N] {
    bytes
        .try_into()
        .expect("a split of the exact payload length")
}

/// Payload errors identify corrupt bytes, records that violate storage invariants, and frames
/// that disagree with their payload.
#[derive(Debug, thiserror::Error)]
pub enum SpaceKeyRotationPayloadError {
    #[error("space key rotation payload is {0} bytes, not {SPACE_KEY_ROTATION_PAYLOAD_LEN}")]
    Length(usize),
    #[error("bad space key rotation marker")]
    Marker,
    #[error("unsupported space key rotation schema {0}")]
    Schema(u8),
    #[error("space key rotation in the system namespace")]
    SystemNamespace,
    #[error("space key rotation id is nil")]
    NilRotation,
    #[error("space key rotation targets generation {0}, which no rotation reaches")]
    Generation(u32),
    #[error("space key rotation time is zero")]
    ZeroTime,
    #[error("invalid space key rotation identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("record kind 0x{0:02X} is not a space key rotation")]
    WrongKind(u8),
    #[error("space key rotation record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space key rotation frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::DecodeOutcome;
    use super::super::{WalPayload, WalPayloadError};
    use super::*;

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([2; 16]),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap()
    }
    fn payload() -> SpaceKeyRotationPayload {
        SpaceKeyRotationPayload::new(identity(), NamespaceId::from(7), [9; 16], 2, 11).unwrap()
    }

    #[test]
    fn a_rotation_record_round_trips_through_its_frame_and_carries_no_key_material() {
        let p = payload();
        let bytes = p.encode();
        assert_eq!(bytes.len(), SPACE_KEY_ROTATION_PAYLOAD_LEN);
        assert_eq!(SpaceKeyRotationPayload::decode(&bytes).unwrap(), p);
        let mut record = p.wal_record();
        assert_eq!(record.kind.as_u8(), 0x72);
        assert!(!record.kind.has_opaque_body());
        record.lsn = Lsn(3);
        let DecodeOutcome::Record { record, .. } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        let decoded = SpaceKeyRotationPayload::from_wal_record(&record).unwrap();
        assert_eq!(decoded, p);
        assert_eq!(decoded.identity(), identity());
        assert_eq!(decoded.local_namespace(), NamespaceId::from(7));
        assert_eq!(decoded.rotation(), [9; 16]);
        assert_eq!(decoded.target_generation(), 2);
        assert_eq!(decoded.at_unix_nanos(), 11);
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceKeyRotation, &bytes),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn a_rotation_record_refuses_what_no_rotation_writes() {
        let refused = |namespace: u32, rotation: [u8; 16], to: u32, at: u64| {
            SpaceKeyRotationPayload::new(identity(), NamespaceId::from(namespace), rotation, to, at)
                .unwrap_err()
        };
        assert!(matches!(
            refused(0, [9; 16], 2, 11),
            SpaceKeyRotationPayloadError::SystemNamespace
        ));
        assert!(matches!(
            refused(7, [0; 16], 2, 11),
            SpaceKeyRotationPayloadError::NilRotation
        ));
        assert!(matches!(
            refused(7, [9; 16], 1, 11),
            SpaceKeyRotationPayloadError::Generation(1)
        ));
        assert!(matches!(
            refused(7, [9; 16], 2, 0),
            SpaceKeyRotationPayloadError::ZeroTime
        ));
        let bytes = payload().encode();
        assert!(matches!(
            SpaceKeyRotationPayload::decode(&bytes[..bytes.len() - 1]),
            Err(SpaceKeyRotationPayloadError::Length(_))
        ));
        let mut marked = bytes.clone();
        marked[0] ^= 1;
        assert!(matches!(
            SpaceKeyRotationPayload::decode(&marked),
            Err(SpaceKeyRotationPayloadError::Marker)
        ));
        let mut moved = payload().wal_record();
        moved.space_id_lo64 ^= 1;
        assert!(matches!(
            SpaceKeyRotationPayload::from_wal_record(&moved),
            Err(SpaceKeyRotationPayloadError::SpaceMismatch)
        ));
    }
}
