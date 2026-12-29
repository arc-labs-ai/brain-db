//! Space request records belong to one physical generation. Each carries one authorised request
//! against that generation: an edit of its claims or graph (`SpaceEdit`), a change to its schema
//! (`SpaceSchema`), a batch of usage feedback (`SpaceUsage`), or one consolidation step
//! (`SpaceConsolidation`). Every record is the same
//! envelope (the space identity, the shard-local namespace, the request id, the time the request
//! was staged at) around its operation body. Each kind has its own marker, so the bytes of one
//! kind never decode as another.
//! Replay applies a record only through its generation's owner.

use std::marker::PhantomData;

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord};
use super::{is_tenant_memory, Reader as PayloadReader, WalPayloadError};

const SCHEMA: u8 = 1;
/// Bytes after the marker and before the body: schema, identity, namespace, request id, time and
/// body length.
const FIXED_LEN: usize = 1 + 48 + 4 + 16 + 8 + 4;

/// The largest body one space edit record carries.
pub const MAX_SPACE_EDIT_BODY: usize = 64 * 1024;
/// The largest body one space schema record carries.
pub const MAX_SPACE_SCHEMA_BODY: usize = 1024 * 1024;
/// The largest body one space usage record carries.
pub const MAX_SPACE_USAGE_BODY: usize = 64 * 1024;
/// The largest body one space consolidation record carries.
pub const MAX_SPACE_CONSOLIDATION_BODY: usize = 1024 * 1024;

mod sealed {
    pub trait Sealed {}
}

/// One kind of space request record: its WAL kind, its marker and its body bound.
pub trait SpaceRequestRecord:
    sealed::Sealed + Clone + Copy + std::fmt::Debug + PartialEq + Eq
{
    const KIND: WalRecordKind;
    const MARKER: &'static [u8];
    const MAX_BODY: usize;
}

/// An edit of a space's claims, entities or relations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceEditRecord {}
impl sealed::Sealed for SpaceEditRecord {}
impl SpaceRequestRecord for SpaceEditRecord {
    const KIND: WalRecordKind = WalRecordKind::SpaceEdit;
    const MARKER: &'static [u8] = b"space-native-edit\0";
    const MAX_BODY: usize = MAX_SPACE_EDIT_BODY;
}

/// An upload, replacement or drop of a space's schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSchemaRecord {}
impl sealed::Sealed for SpaceSchemaRecord {}
impl SpaceRequestRecord for SpaceSchemaRecord {
    const KIND: WalRecordKind = WalRecordKind::SpaceSchema;
    const MARKER: &'static [u8] = b"space-native-schema\0";
    const MAX_BODY: usize = MAX_SPACE_SCHEMA_BODY;
}

/// A batch of usage feedback on a space's memories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceUsageRecord {}
impl sealed::Sealed for SpaceUsageRecord {}
impl SpaceRequestRecord for SpaceUsageRecord {
    const KIND: WalRecordKind = WalRecordKind::SpaceUsage;
    const MARKER: &'static [u8] = b"space-native-usage\0";
    const MAX_BODY: usize = MAX_SPACE_USAGE_BODY;
}

/// One consolidation step of a space: at most one consolidated memory and the memories that leave
/// the consolidation queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceConsolidationRecord {}
impl sealed::Sealed for SpaceConsolidationRecord {}
impl SpaceRequestRecord for SpaceConsolidationRecord {
    const KIND: WalRecordKind = WalRecordKind::SpaceConsolidation;
    const MARKER: &'static [u8] = b"space-native-consolidation\0";
    const MAX_BODY: usize = MAX_SPACE_CONSOLIDATION_BODY;
}

/// The 0x6B record.
pub type SpaceEditPayload = SpaceRequestPayload<SpaceEditRecord>;
/// The 0x6C record.
pub type SpaceSchemaPayload = SpaceRequestPayload<SpaceSchemaRecord>;
/// The 0x6D record.
pub type SpaceUsagePayload = SpaceRequestPayload<SpaceUsageRecord>;
/// The 0x70 record.
pub type SpaceConsolidationPayload = SpaceRequestPayload<SpaceConsolidationRecord>;

const SCHEMA_REQUEST_DIGEST_BYTES: usize = 32;
const ACTIVATION_FIXED_BYTES: usize = 4 + 8 + 32 + 4 + 1;
const SCAN_START_BYTES: usize = 16 + 8;

/// The pinned upper key and accepted-write cutoff of an activation's initial scan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchemaScanStart {
    upper: MemoryId,
    cutoff_lsn: Lsn,
}

impl SchemaScanStart {
    pub fn new(upper: MemoryId, cutoff_lsn: Lsn) -> Result<Self, SchemaActivationRecordError> {
        if !is_tenant_memory(upper) {
            return Err(SchemaActivationRecordError::Scope);
        }
        if cutoff_lsn == Lsn::ZERO {
            return Err(SchemaActivationRecordError::Cutoff);
        }
        Ok(Self { upper, cutoff_lsn })
    }

    pub const fn upper(self) -> MemoryId {
        self.upper
    }

    pub const fn cutoff_lsn(self) -> Lsn {
        self.cutoff_lsn
    }
}

/// The checked activation sealed by a SpaceSchema request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaActivationRecord {
    expected_version: u32,
    effective_epoch: u64,
    schema_generation_id: SchemaGenerationId,
    overlay: Vec<u8>,
    rebuild: Option<SchemaScanStart>,
}

impl SchemaActivationRecord {
    pub fn new(
        expected_version: u32,
        effective_epoch: u64,
        schema_generation_id: SchemaGenerationId,
        overlay: Vec<u8>,
        rebuild: Option<SchemaScanStart>,
    ) -> Result<Self, SchemaActivationRecordError> {
        let max = activation_overlay_limit(rebuild.is_some());
        if overlay.len() > max {
            return Err(SchemaActivationRecordError::OverlayLimit {
                len: overlay.len(),
                max,
            });
        }
        if effective_epoch == 0 && rebuild.is_some() {
            return Err(SchemaActivationRecordError::BaselineScan);
        }
        Ok(Self {
            expected_version,
            effective_epoch,
            schema_generation_id,
            overlay,
            rebuild,
        })
    }

    pub const fn expected_version(&self) -> u32 {
        self.expected_version
    }

    pub const fn effective_epoch(&self) -> u64 {
        self.effective_epoch
    }

    pub const fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    pub fn overlay(&self) -> &[u8] {
        &self.overlay
    }

    pub const fn rebuild(&self) -> Option<SchemaScanStart> {
        self.rebuild
    }

    fn check_namespace(&self, namespace: NamespaceId) -> Result<(), SchemaActivationRecordError> {
        if self
            .rebuild
            .is_some_and(|scan| scan.upper.namespace() != namespace)
        {
            return Err(SchemaActivationRecordError::Scope);
        }
        Ok(())
    }

    fn encode_into(&self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(&self.expected_version.to_le_bytes());
        bytes.extend_from_slice(&self.effective_epoch.to_le_bytes());
        bytes.extend_from_slice(self.schema_generation_id.as_bytes());
        bytes.extend_from_slice(&(self.overlay.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&self.overlay);
        bytes.push(u8::from(self.rebuild.is_some()));
        if let Some(scan) = self.rebuild {
            bytes.extend_from_slice(&scan.upper.to_be_bytes());
            bytes.extend_from_slice(&scan.cutoff_lsn.raw().to_le_bytes());
        }
    }

    fn decode_from(r: &mut PayloadReader<'_>) -> Result<Self, SchemaActivationRecordError> {
        let expected_version = r.u32_le()?;
        let effective_epoch = r.u64_le()?;
        let schema_generation_id = SchemaGenerationId::from_bytes(r.array32()?);
        let overlay_len = r.u32_le()? as usize;
        let overlay = r.take(overlay_len)?;
        let rebuild = match r.u8()? {
            0 => None,
            1 => Some(SchemaScanStart::new(r.memory_id()?, Lsn(r.u64_le()?))?),
            tag => return Err(WalPayloadError::BadOptionTag(tag).into()),
        };
        if !r.is_at_end() {
            return Err(SchemaActivationRecordError::TrailingBytes);
        }
        Self::new(
            expected_version,
            effective_epoch,
            schema_generation_id,
            overlay.to_vec(),
            rebuild,
        )
    }
}

const fn activation_overlay_limit(rebuild: bool) -> usize {
    MAX_SPACE_SCHEMA_BODY
        - SCHEMA_REQUEST_DIGEST_BYTES
        - ACTIVATION_FIXED_BYTES
        - if rebuild { SCAN_START_BYTES } else { 0 }
}

impl SpaceSchemaPayload {
    /// Binds a checked activation and its request digest to the exact WAL owner.
    pub fn new_activation(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        at_unix_nanos: u64,
        request_digest: [u8; SCHEMA_REQUEST_DIGEST_BYTES],
        activation: &SchemaActivationRecord,
    ) -> Result<Self, SchemaActivationRecordError> {
        activation.check_namespace(namespace)?;
        check_schema_digest(request_digest)?;
        let mut body = Vec::with_capacity(
            MAX_SPACE_SCHEMA_BODY - activation_overlay_limit(activation.rebuild.is_some())
                + activation.overlay.len(),
        );
        body.extend_from_slice(&request_digest);
        activation.encode_into(&mut body);
        Ok(Self::new(
            identity,
            namespace,
            request_id,
            at_unix_nanos,
            body,
        )?)
    }

    /// Reads the request digest and the activation validated against this envelope's namespace.
    pub fn activation_record(
        &self,
    ) -> Result<
        ([u8; SCHEMA_REQUEST_DIGEST_BYTES], SchemaActivationRecord),
        SchemaActivationRecordError,
    > {
        let mut r = PayloadReader::new(self.body());
        let digest = r.array32()?;
        check_schema_digest(digest)?;
        let activation = SchemaActivationRecord::decode_from(&mut r)?;
        activation.check_namespace(self.local_namespace())?;
        Ok((digest, activation))
    }
}

fn check_schema_digest(
    digest: [u8; SCHEMA_REQUEST_DIGEST_BYTES],
) -> Result<(), SchemaActivationRecordError> {
    if digest == [0; SCHEMA_REQUEST_DIGEST_BYTES] {
        return Err(SchemaActivationRecordError::ZeroDigest);
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum SchemaActivationRecordError {
    #[error("schema activation request digest is zero")]
    ZeroDigest,
    #[error("schema activation scan memory is outside its tenant namespace")]
    Scope,
    #[error("schema activation scan requires a nonzero write cutoff")]
    Cutoff,
    #[error("the initial baseline cannot start a schema scan")]
    BaselineScan,
    #[error("schema overlay of {len} bytes exceeds the activation limit of {max}")]
    OverlayLimit { len: usize, max: usize },
    #[error("invalid schema activation bytes: {0}")]
    Read(#[from] WalPayloadError),
    #[error("trailing schema activation bytes")]
    TrailingBytes,
    #[error("schema activation envelope: {0}")]
    Envelope(#[from] SpaceRequestPayloadError),
}

/// A payload guarantees a tenant namespace, a non-nil request id, a non-zero time and a body of
/// 1..=`R::MAX_BODY` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceRequestPayload<R: SpaceRequestRecord> {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    at_unix_nanos: u64,
    body: Vec<u8>,
    record: PhantomData<R>,
}

impl<R: SpaceRequestRecord> SpaceRequestPayload<R> {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        at_unix_nanos: u64,
        body: Vec<u8>,
    ) -> Result<Self, SpaceRequestPayloadError> {
        if namespace.is_system() {
            return Err(SpaceRequestPayloadError::SystemNamespace);
        }
        if request_id.0.is_nil() {
            return Err(SpaceRequestPayloadError::NilRequestId);
        }
        if at_unix_nanos == 0 {
            return Err(SpaceRequestPayloadError::ZeroTime);
        }
        if body.is_empty() {
            return Err(SpaceRequestPayloadError::EmptyBody);
        }
        if body.len() > R::MAX_BODY {
            return Err(SpaceRequestPayloadError::BodyTooLarge {
                len: body.len(),
                max: R::MAX_BODY,
            });
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            at_unix_nanos,
            body,
            record: PhantomData,
        })
    }
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    /// Shard-local locator. The owner must verify it against its durable address.
    pub fn local_namespace(&self) -> NamespaceId {
        self.namespace
    }
    /// The request id; a repeat of the same id must carry the same body.
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    /// The time the request was staged at. Replay applies the request at this time.
    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
    /// The encoded operation body.
    pub fn body(&self) -> &[u8] {
        &self.body
    }
    fn encoded_len(&self) -> usize {
        R::MARKER.len() + FIXED_LEN + self.body.len()
    }
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(R::MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(&self.namespace.raw().to_le_bytes());
        out.extend_from_slice(self.request_id.0.as_bytes());
        out.extend_from_slice(&self.at_unix_nanos.to_le_bytes());
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.body);
        debug_assert_eq!(out.len(), self.encoded_len());
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceRequestPayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(R::MARKER.len())? != R::MARKER {
            return Err(SpaceRequestPayloadError::Marker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceRequestPayloadError::Schema(schema));
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceRequestPayloadError::Identity)?;
        let namespace = NamespaceId::from(r.u32()?);
        let request_id = RequestId(Uuid::from_bytes(r.a16()?));
        let at = r.u64()?;
        let len = r.u32()? as usize;
        if len > R::MAX_BODY {
            return Err(SpaceRequestPayloadError::BodyTooLarge {
                len,
                max: R::MAX_BODY,
            });
        }
        let body = r.take(len)?.to_vec();
        if !r.end() {
            return Err(SpaceRequestPayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, request_id, at, body)
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame whose space differs
    /// from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceRequestPayloadError> {
        if record.kind != R::KIND {
            return Err(SpaceRequestPayloadError::WrongKind(record.kind.as_u8()));
        }
        if record.flags != 0 {
            return Err(SpaceRequestPayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceRequestPayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: R::KIND,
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
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceRequestPayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceRequestPayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceRequestPayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, SpaceRequestPayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64, SpaceRequestPayloadError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceRequestPayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes, records that violate storage invariants, and frames
/// that disagree with their payload.
#[derive(Debug, thiserror::Error)]
pub enum SpaceRequestPayloadError {
    #[error("space request payload is truncated")]
    Truncated,
    #[error("bad space request marker")]
    Marker,
    #[error("unsupported space request schema {0}")]
    Schema(u8),
    #[error("space request in the system namespace")]
    SystemNamespace,
    #[error("space request id is nil")]
    NilRequestId,
    #[error("space request time is zero")]
    ZeroTime,
    #[error("space request body is empty")]
    EmptyBody,
    #[error("space request body of {len} bytes exceeds the record limit of {max}")]
    BodyTooLarge { len: usize, max: usize },
    #[error("trailing space request bytes")]
    TrailingBytes,
    #[error("invalid space request identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("record kind 0x{0:02X} is not this space request kind")]
    WrongKind(u8),
    #[error("space request record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space request frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN as FRAME_HEADER};
    use super::super::{WalPayload, WalPayloadError};
    use super::*;

    fn identity_at<R: SpaceRequestRecord>() -> usize {
        R::MARKER.len() + 1
    }
    fn namespace_at<R: SpaceRequestRecord>() -> usize {
        identity_at::<R>() + 48
    }
    fn request_at<R: SpaceRequestRecord>() -> usize {
        namespace_at::<R>() + 4
    }
    fn time_at<R: SpaceRequestRecord>() -> usize {
        request_at::<R>() + 16
    }
    fn len_at<R: SpaceRequestRecord>() -> usize {
        time_at::<R>() + 8
    }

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
    fn payload<R: SpaceRequestRecord>() -> SpaceRequestPayload<R> {
        SpaceRequestPayload::new(identity(), ns(), rid(), 11, vec![0xAA; 40]).unwrap()
    }
    fn framed<R: SpaceRequestRecord>(p: &SpaceRequestPayload<R>) -> WalRecord {
        let mut record = p.wal_record();
        record.lsn = Lsn(3);
        let DecodeOutcome::Record { record, .. } = WalRecord::decode_one(&record.encode()).unwrap()
        else {
            panic!("a whole frame decodes to one record");
        };
        record
    }

    /// Runs `check` once per request kind.
    macro_rules! for_each_kind {
        ($check:ident) => {
            $check::<SpaceEditRecord>();
            $check::<SpaceSchemaRecord>();
            $check::<SpaceUsageRecord>();
            $check::<SpaceConsolidationRecord>();
        };
    }

    #[test]
    fn space_edit_kinds_and_bounds() {
        assert_eq!(SpaceEditRecord::KIND, WalRecordKind::SpaceEdit);
        assert_eq!(SpaceSchemaRecord::KIND, WalRecordKind::SpaceSchema);
        assert_eq!(SpaceUsageRecord::KIND, WalRecordKind::SpaceUsage);
        assert_eq!(
            SpaceConsolidationRecord::KIND,
            WalRecordKind::SpaceConsolidation
        );
        assert_eq!(SpaceEditRecord::MAX_BODY, 64 * 1024);
        assert_eq!(SpaceSchemaRecord::MAX_BODY, 1024 * 1024);
        assert_eq!(SpaceUsageRecord::MAX_BODY, 64 * 1024);
        assert_eq!(SpaceConsolidationRecord::MAX_BODY, 1024 * 1024);
        let markers = [
            SpaceEditRecord::MARKER,
            SpaceSchemaRecord::MARKER,
            SpaceUsageRecord::MARKER,
            SpaceConsolidationRecord::MARKER,
        ];
        for (i, a) in markers.iter().enumerate() {
            for b in &markers[i + 1..] {
                assert!(!a.starts_with(b) && !b.starts_with(a), "markers overlap");
            }
        }
    }

    #[test]
    fn space_edit_payload_round_trips() {
        fn check<R: SpaceRequestRecord>() {
            let p = payload::<R>();
            let bytes = p.encode();
            assert_eq!(bytes.len(), R::MARKER.len() + FIXED_LEN + 40);
            assert!(bytes.starts_with(R::MARKER));
            let decoded = SpaceRequestPayload::<R>::decode(&bytes).unwrap();
            assert_eq!(decoded, p);
            assert_eq!(decoded.identity(), identity());
            assert_eq!(decoded.local_namespace(), ns());
            assert_eq!(decoded.request_id(), rid());
            assert_eq!(decoded.at_unix_nanos(), 11);
            assert_eq!(decoded.body(), &[0xAA; 40][..]);
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_wal_record_frames_round_trip() {
        fn check<R: SpaceRequestRecord>() {
            let p = payload::<R>();
            let record = p.wal_record();
            assert_eq!(record.kind, R::KIND);
            assert_eq!(record.flags, 0);
            assert_eq!(record.timestamp_ns, 11);
            assert_eq!(record.space_id_lo64, identity().space().0.as_u128() as u64);
            let decoded = framed(&p);
            assert_eq!(decoded.kind, R::KIND);
            assert_eq!(
                SpaceRequestPayload::<R>::from_wal_record(&decoded).unwrap(),
                p
            );
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_generic_decode_requires_exact_dispatch() {
        fn check<R: SpaceRequestRecord>() {
            assert!(matches!(
                WalPayload::decode(R::KIND, &payload::<R>().encode()),
                Err(WalPayloadError::ExactSpaceDispatch)
            ));
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_one_kind_never_decodes_as_another() {
        use SpaceRequestPayloadError as E;
        let edit = payload::<SpaceEditRecord>();
        assert!(matches!(
            SpaceSchemaPayload::decode(&edit.encode()),
            Err(E::Marker)
        ));
        assert!(matches!(
            SpaceUsagePayload::decode(&edit.encode()),
            Err(E::Marker)
        ));
        assert!(matches!(
            SpaceEditPayload::decode(&payload::<SpaceSchemaRecord>().encode()),
            Err(E::Marker)
        ));
        assert!(matches!(
            SpaceEditPayload::decode(&payload::<SpaceUsageRecord>().encode()),
            Err(E::Marker)
        ));
        assert!(matches!(
            SpaceSchemaPayload::from_wal_record(&framed(&edit)),
            Err(E::WrongKind(0x6B))
        ));
        assert!(matches!(
            SpaceUsagePayload::from_wal_record(&framed(&payload::<SpaceSchemaRecord>())),
            Err(E::WrongKind(0x6C))
        ));
        assert!(matches!(
            SpaceEditPayload::from_wal_record(&framed(&payload::<SpaceUsageRecord>())),
            Err(E::WrongKind(0x6D))
        ));
    }

    #[test]
    fn space_edit_frame_crc_refuses_corruption() {
        fn check<R: SpaceRequestRecord>() {
            let mut record = payload::<R>().wal_record();
            record.lsn = Lsn(4);
            let mut frame = record.encode();
            frame[FRAME_HEADER + len_at::<R>() + 4] ^= 1;
            assert!(matches!(
                WalRecord::decode_one(&frame),
                Err(WalRecordError::CrcMismatch { .. })
            ));
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_from_wal_record_refuses_identity_mismatch() {
        fn check<R: SpaceRequestRecord>() {
            use SpaceRequestPayloadError as E;
            let p = payload::<R>();
            let mut record = framed(&p);
            record.space_id_lo64 ^= 1;
            assert!(matches!(
                SpaceRequestPayload::<R>::from_wal_record(&record),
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
            record.payload =
                SpaceRequestPayload::<R>::new(sibling, ns(), rid(), 11, vec![0xAA; 40])
                    .unwrap()
                    .encode();
            assert!(matches!(
                SpaceRequestPayload::<R>::from_wal_record(&record),
                Err(E::SpaceMismatch)
            ));

            let mut record = framed(&p);
            record.flags = 1;
            assert!(matches!(
                SpaceRequestPayload::<R>::from_wal_record(&record),
                Err(E::Flags(1))
            ));

            let mut record = framed(&p);
            record.kind = WalRecordKind::SpaceDerivation;
            assert!(matches!(
                SpaceRequestPayload::<R>::from_wal_record(&record),
                Err(E::WrongKind(0x68))
            ));

            let mut record = framed(&p);
            record.payload[0] ^= 1;
            assert!(matches!(
                SpaceRequestPayload::<R>::from_wal_record(&record),
                Err(E::Marker)
            ));
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_new_refuses_invalid_fields() {
        fn check<R: SpaceRequestRecord>() {
            use SpaceRequestPayloadError as E;
            let new = |namespace: NamespaceId, request: RequestId, at: u64, body: Vec<u8>| {
                SpaceRequestPayload::<R>::new(identity(), namespace, request, at, body)
            };
            assert!(matches!(
                new(NamespaceId::SYSTEM, rid(), 11, vec![1]),
                Err(E::SystemNamespace)
            ));
            assert!(matches!(
                new(ns(), RequestId::from([0; 16]), 11, vec![1]),
                Err(E::NilRequestId)
            ));
            assert!(matches!(new(ns(), rid(), 0, vec![1]), Err(E::ZeroTime)));
            assert!(matches!(
                new(ns(), rid(), 11, Vec::new()),
                Err(E::EmptyBody)
            ));
            assert!(new(ns(), rid(), 11, vec![1; R::MAX_BODY]).is_ok());
            assert!(matches!(
                new(ns(), rid(), 11, vec![1; R::MAX_BODY + 1]),
                Err(E::BodyTooLarge { len, max }) if len == R::MAX_BODY + 1 && max == R::MAX_BODY
            ));
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_decode_refuses_corruption() {
        fn check<R: SpaceRequestRecord>() {
            use SpaceRequestPayloadError as E;
            let bytes = payload::<R>().encode();
            let decode_with = |at: std::ops::Range<usize>, value: &[u8]| {
                let mut bad = bytes.clone();
                bad[at].copy_from_slice(value);
                SpaceRequestPayload::<R>::decode(&bad)
            };
            let marker = R::MARKER.len();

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
                let start = identity_at::<R>() + part * 16;
                assert!(matches!(
                    decode_with(start..start + 16, &[0; 16]),
                    Err(E::Identity(SpaceLayoutError::NilIdentity(w))) if w == *which
                ));
            }
            let at = namespace_at::<R>();
            assert!(matches!(
                decode_with(at..at + 4, &[0; 4]),
                Err(E::SystemNamespace)
            ));
            let at = request_at::<R>();
            assert!(matches!(
                decode_with(at..at + 16, &[0; 16]),
                Err(E::NilRequestId)
            ));
            let at = time_at::<R>();
            assert!(matches!(decode_with(at..at + 8, &[0; 8]), Err(E::ZeroTime)));
            let at = len_at::<R>();
            assert!(matches!(
                decode_with(at..at + 4, &(R::MAX_BODY as u32 + 1).to_le_bytes()),
                Err(E::BodyTooLarge { len, .. }) if len == R::MAX_BODY + 1
            ));

            let mut empty = bytes[..at].to_vec();
            empty.extend_from_slice(&0u32.to_le_bytes());
            assert!(matches!(
                SpaceRequestPayload::<R>::decode(&empty),
                Err(E::EmptyBody)
            ));

            for n in 0..bytes.len() {
                let result = SpaceRequestPayload::<R>::decode(&bytes[..n]);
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
                    SpaceRequestPayload::<R>::decode(&trail),
                    Err(E::TrailingBytes)
                ));
            }
        }
        for_each_kind!(check);
    }

    #[test]
    fn space_edit_largest_body_is_accepted_and_one_more_is_refused() {
        fn check<R: SpaceRequestRecord>() {
            use SpaceRequestPayloadError as E;
            let p =
                SpaceRequestPayload::<R>::new(identity(), ns(), rid(), 11, vec![0x5C; R::MAX_BODY])
                    .unwrap();
            let mut bytes = p.encode();
            assert_eq!(SpaceRequestPayload::<R>::decode(&bytes).unwrap(), p);
            assert_eq!(
                framed(&p).payload.len(),
                R::MARKER.len() + FIXED_LEN + R::MAX_BODY
            );

            let at = len_at::<R>();
            bytes[at..at + 4].copy_from_slice(&(R::MAX_BODY as u32 + 1).to_le_bytes());
            bytes.push(0x5C);
            assert!(matches!(
                SpaceRequestPayload::<R>::decode(&bytes),
                Err(E::BodyTooLarge { len, .. }) if len == R::MAX_BODY + 1
            ));
        }
        for_each_kind!(check);
    }

    mod properties {
        use super::*;
        use proptest::prelude::*;

        fn nonzero16() -> impl Strategy<Value = [u8; 16]> {
            proptest::array::uniform16(any::<u8>()).prop_filter("non-nil", |b| *b != [0; 16])
        }

        fn arb_payload() -> impl Strategy<Value = SpaceEditPayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                nonzero16(),
                1u64..,
                proptest::collection::vec(any::<u8>(), 1..256),
            )
                .prop_map(|((n, s, g), namespace, request, at, body)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    SpaceEditPayload::new(
                        identity,
                        NamespaceId::from(namespace),
                        RequestId::from(request),
                        at,
                        body,
                    )
                    .unwrap()
                })
        }

        /// A successful decode is canonical: re-encoding gives the same bytes.
        fn decode_is_canonical(bytes: &[u8]) {
            if let Ok(p) = SpaceEditPayload::decode(bytes) {
                assert_eq!(p.encode(), bytes);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 512, .. ProptestConfig::default() })]

            #[test]
            fn space_edit_prop_round_trips(p in arb_payload()) {
                let bytes = p.encode();
                prop_assert_eq!(bytes.len(), p.encoded_len());
                prop_assert_eq!(SpaceEditPayload::decode(&bytes).unwrap(), p);
            }

            #[test]
            fn space_edit_prop_mutated_encoding_never_panics(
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
