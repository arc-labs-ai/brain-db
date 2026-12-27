//! A space derivation record belongs to one physical generation. It carries
//! 1..=[`MAX_DERIVATIONS_PER_RECORD`] derivations of that generation. The
//! owner replays the recorded assertion sets, terminal settlements and authored
//! graph writes under one transaction. Every entry carries its own place in
//! the space's write order and its own record time; the entries share the
//! record's LSN, which is commit history and orders nothing.

use brain_core::derivation_order::{DerivationStamp, OriginKey};
use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity, SpaceLayoutError};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord, MAX_PAYLOAD};

const MARKER: &[u8] = b"space-native-derivation\0";
const SCHEMA: u8 = 4;
const ORIGIN_EXTRACTION: u8 = 0;
const ORIGIN_REQUEST: u8 = 1;
const BODY_ASSERTION_SET: u8 = 0;
const BODY_TERMINAL_SETTLEMENT: u8 = 1;
const BODY_AUTHORED_GRAPH: u8 = 2;
const BODY_DETECTION_CATCH_UP: u8 = 3;

/// The most derivations one record carries.
pub const MAX_DERIVATIONS_PER_RECORD: usize = 16;

/// The largest encoded derivation record, so one record never monopolises a
/// group-commit batch.
pub const MAX_DERIVATION_RECORD_BYTES: usize = 256 * 1024;

/// The fixed bytes before the first entry: marker, schema, identity,
/// namespace and entry count.
const HEADER_LEN: usize = MARKER.len() + 1 + 48 + 4 + 2;

/// The bytes of an entry's stamp: origin LSN, then record time.
const STAMP_LEN: usize = 8 + 8;

const _: () = assert!(MAX_DERIVATION_RECORD_BYTES <= MAX_PAYLOAD as usize);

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

    /// The identity a generation records the origin under: the memory, or the
    /// request id whatever its digest.
    fn key(self) -> (u8, [u8; 16]) {
        match self {
            Self::Extraction { memory_id } => (ORIGIN_EXTRACTION, memory_id.to_be_bytes()),
            Self::Request { request_id, .. } => (ORIGIN_REQUEST, *request_id.0.as_bytes()),
        }
    }
}

/// Sealed owner input. An assertion set includes its checked rows, generation,
/// receipt and resolved changes in one seal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpaceDerivationBody {
    AssertionSet(Vec<u8>),
    TerminalSettlement(Vec<u8>),
    AuthoredGraph(Vec<u8>),
    DetectionCatchUp(Vec<u8>),
}

impl SpaceDerivationBody {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::AssertionSet(seal)
            | Self::TerminalSettlement(seal)
            | Self::DetectionCatchUp(seal)
            | Self::AuthoredGraph(seal) => seal,
        }
    }

    fn tag(&self) -> u8 {
        match self {
            Self::AssertionSet(_) => BODY_ASSERTION_SET,
            Self::TerminalSettlement(_) => BODY_TERMINAL_SETTLEMENT,
            Self::AuthoredGraph(_) => BODY_AUTHORED_GRAPH,
            Self::DetectionCatchUp(_) => BODY_DETECTION_CATCH_UP,
        }
    }

    fn decode(tag: u8, seal: Vec<u8>) -> Result<Self, SpaceDerivationPayloadError> {
        match tag {
            BODY_ASSERTION_SET => Ok(Self::AssertionSet(seal)),
            BODY_TERMINAL_SETTLEMENT => Ok(Self::TerminalSettlement(seal)),
            BODY_AUTHORED_GRAPH => Ok(Self::AuthoredGraph(seal)),
            BODY_DETECTION_CATCH_UP => Ok(Self::DetectionCatchUp(seal)),
            tag => Err(SpaceDerivationPayloadError::UnknownBody(tag)),
        }
    }
}

/// How a committed entry settles the background extraction of its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtractionSettlement {
    /// The entry records the memory's extracted assertion set.
    Asserted,
    /// The entry records that the extraction ended without one: it failed or
    /// was abandoned.
    Terminal,
}

/// An entry binds a non-empty seal to its extraction or request origin, and
/// stamps it with its place in write order and its record time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceDerivationEntry {
    origin: SpaceDerivationOrigin,
    stamp: DerivationStamp,
    subject: Option<[u8; 16]>,
    body: SpaceDerivationBody,
}

impl SpaceDerivationEntry {
    pub fn new(
        origin: SpaceDerivationOrigin,
        stamp: DerivationStamp,
        subject: Option<[u8; 16]>,
        body: SpaceDerivationBody,
    ) -> Result<Self, SpaceDerivationPayloadError> {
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
        if !matches!(
            (origin, &body),
            (
                SpaceDerivationOrigin::Extraction { .. },
                SpaceDerivationBody::AssertionSet(_)
                    | SpaceDerivationBody::TerminalSettlement(_)
                    | SpaceDerivationBody::DetectionCatchUp(_),
            ) | (
                SpaceDerivationOrigin::Request { .. },
                SpaceDerivationBody::AuthoredGraph(_),
            )
        ) {
            return Err(SpaceDerivationPayloadError::OriginBodyMismatch);
        }
        if body.as_bytes().is_empty() {
            return Err(SpaceDerivationPayloadError::EmptyBody);
        }
        Ok(Self {
            origin,
            stamp,
            subject,
            body,
        })
    }
    pub fn origin(&self) -> SpaceDerivationOrigin {
        self.origin
    }
    /// The entry's place in the space's write order and its record time.
    pub fn stamp(&self) -> DerivationStamp {
        self.stamp
    }
    /// The subject whose key seals the body. `None` seals it under the space payload key.
    pub fn subject(&self) -> Option<[u8; 16]> {
        self.subject
    }
    pub fn body(&self) -> &SpaceDerivationBody {
        &self.body
    }
    /// The memory whose extraction this entry settles, and how. An authored
    /// request or an entry recording catch-up work settles no extraction.
    pub fn extraction(&self) -> Option<(MemoryId, ExtractionSettlement)> {
        match (self.origin, &self.body) {
            (
                SpaceDerivationOrigin::Extraction { memory_id },
                SpaceDerivationBody::AssertionSet(_),
            ) => Some((memory_id, ExtractionSettlement::Asserted)),
            (
                SpaceDerivationOrigin::Extraction { memory_id },
                SpaceDerivationBody::TerminalSettlement(_),
            ) => Some((memory_id, ExtractionSettlement::Terminal)),
            _ => None,
        }
    }
    fn encoded_len(&self) -> usize {
        self.origin.encoded_len()
            + STAMP_LEN
            + 1
            + if self.subject.is_some() { 16 } else { 0 }
            + 1
            + 4
            + self.body.as_bytes().len()
    }
    fn encode_into(&self, out: &mut Vec<u8>) {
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
        out.extend_from_slice(&self.stamp.origin().lsn().to_le_bytes());
        out.extend_from_slice(&self.stamp.at_unix_nanos().to_le_bytes());
        out.push(u8::from(self.subject.is_some()));
        if let Some(subject) = self.subject {
            out.extend_from_slice(&subject);
        }
        out.push(self.body.tag());
        let seal = self.body.as_bytes();
        out.extend_from_slice(&(seal.len() as u32).to_le_bytes());
        out.extend_from_slice(seal);
    }
    fn decode_from(r: &mut Reader<'_>) -> Result<Self, SpaceDerivationPayloadError> {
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
        let key = OriginKey::new(r.u64()?).ok_or(SpaceDerivationPayloadError::ZeroOrigin)?;
        let stamp =
            DerivationStamp::new(key, r.u64()?).ok_or(SpaceDerivationPayloadError::ZeroTime)?;
        let subject = match r.u8()? {
            0 => None,
            1 => Some(r.a16()?),
            n => return Err(SpaceDerivationPayloadError::InvalidPresence(n)),
        };
        let tag = r.u8()?;
        let len = r.u32()? as usize;
        let body = SpaceDerivationBody::decode(tag, r.take(len)?.to_vec())?;
        Self::new(origin, stamp, subject, body)
    }
}

/// A record guarantees a tenant namespace,
/// 1..=[`MAX_DERIVATIONS_PER_RECORD`] entries with distinct origins, and an
/// encoding of at most [`MAX_DERIVATION_RECORD_BYTES`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceDerivationPayload {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    entries: Vec<SpaceDerivationEntry>,
}

impl SpaceDerivationPayload {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        entries: Vec<SpaceDerivationEntry>,
    ) -> Result<Self, SpaceDerivationPayloadError> {
        if namespace.is_system() {
            return Err(SpaceDerivationPayloadError::SystemNamespace);
        }
        if entries.is_empty() {
            return Err(SpaceDerivationPayloadError::EmptyBatch);
        }
        if entries.len() > MAX_DERIVATIONS_PER_RECORD {
            return Err(SpaceDerivationPayloadError::TooManyEntries {
                count: entries.len(),
            });
        }
        for (index, entry) in entries.iter().enumerate() {
            let key = entry.origin.key();
            if entries[..index].iter().any(|e| e.origin.key() == key) {
                return Err(SpaceDerivationPayloadError::DuplicateOrigin);
            }
        }
        let value = Self {
            identity,
            namespace,
            entries,
        };
        let len = value.encoded_len();
        if len > MAX_DERIVATION_RECORD_BYTES {
            return Err(SpaceDerivationPayloadError::RecordTooLarge { len });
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
    /// The latest record time of its entries: the frame's timestamp.
    pub fn recorded_at_unix_nanos(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.stamp.at_unix_nanos())
            .max()
            .expect("a record holds an entry")
    }
    /// The entries in the order they apply.
    pub fn entries(&self) -> &[SpaceDerivationEntry] {
        &self.entries
    }
    /// The encoded length of a record holding `entries`, so a writer can
    /// keep a record within [`MAX_DERIVATION_RECORD_BYTES`] before building it.
    pub fn record_len(entries: &[SpaceDerivationEntry]) -> usize {
        HEADER_LEN
            + entries
                .iter()
                .map(SpaceDerivationEntry::encoded_len)
                .sum::<usize>()
    }
    fn encoded_len(&self) -> usize {
        Self::record_len(&self.entries)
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
        out.extend_from_slice(&(self.entries.len() as u16).to_le_bytes());
        for entry in &self.entries {
            entry.encode_into(&mut out);
        }
        debug_assert_eq!(out.len(), self.encoded_len());
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceDerivationPayloadError> {
        if bytes.len() > MAX_DERIVATION_RECORD_BYTES {
            return Err(SpaceDerivationPayloadError::RecordTooLarge { len: bytes.len() });
        }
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
        let count = usize::from(r.u16()?);
        if count > MAX_DERIVATIONS_PER_RECORD {
            return Err(SpaceDerivationPayloadError::TooManyEntries { count });
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(SpaceDerivationEntry::decode_from(&mut r)?);
        }
        if !r.end() {
            return Err(SpaceDerivationPayloadError::TrailingBytes);
        }
        Self::new(identity, namespace, entries)
    }
    /// Decodes a framed record, refusing another kind, any flag, or a frame
    /// whose space differs from the payload's identity.
    pub fn from_wal_record(record: &WalRecord) -> Result<Self, SpaceDerivationPayloadError> {
        if record.kind != WalRecordKind::SpaceDerivation {
            return Err(SpaceDerivationPayloadError::WrongKind(record.kind.as_u8()));
        }
        if record.flags != 0 {
            return Err(SpaceDerivationPayloadError::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if payload.identity.space().0.as_u128() as u64 != record.space_id_lo64 {
            return Err(SpaceDerivationPayloadError::SpaceMismatch);
        }
        Ok(payload)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceDerivation,
            flags: 0,
            timestamp_ns: self.recorded_at_unix_nanos(),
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
    fn u16(&mut self) -> Result<u16, SpaceDerivationPayloadError> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("two-byte slice"),
        ))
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
    #[error("unknown space derivation body tag {0}")]
    UnknownBody(u8),
    #[error("space derivation body does not match its origin")]
    OriginBodyMismatch,
    #[error("space derivation in the system namespace")]
    SystemNamespace,
    #[error("space derivation time is zero")]
    ZeroTime,
    #[error("space derivation names no origin write")]
    ZeroOrigin,
    #[error("space derivation names the null memory")]
    NilMemory,
    #[error("space derivation request id is nil")]
    ZeroRequest,
    #[error("space derivation request digest is zero")]
    ZeroDigest,
    #[error("space derivation body is empty")]
    EmptyBody,
    #[error("space derivation record holds no entry")]
    EmptyBatch,
    #[error("space derivation record of {count} entries exceeds {MAX_DERIVATIONS_PER_RECORD}")]
    TooManyEntries { count: usize },
    #[error("space derivation record repeats an origin")]
    DuplicateOrigin,
    #[error("space derivation record of {len} bytes exceeds the record limit")]
    RecordTooLarge { len: usize },
    #[error("trailing space derivation bytes")]
    TrailingBytes,
    #[error("invalid space derivation identity: {0}")]
    Identity(#[source] SpaceLayoutError),
    #[error("invalid optional-subject presence byte {0}")]
    InvalidPresence(u8),
    #[error("space derivation subject is the knowledge base")]
    KnowledgeBaseSubject,
    #[error("record kind 0x{0:02X} is not a space derivation")]
    WrongKind(u8),
    #[error("space derivation record carries flags 0x{0:02X}")]
    Flags(u8),
    #[error("space derivation frame names another space than its payload")]
    SpaceMismatch,
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{DecodeOutcome, WalRecordError, HEADER_LEN as FRAME_HEADER};
    use super::super::{WalPayload, WalPayloadError};
    use super::*;

    const NAMESPACE_AT: usize = MARKER.len() + 1 + 48;
    const COUNT_AT: usize = NAMESPACE_AT + 4;
    const ENTRY_AT: usize = HEADER_LEN;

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
    fn extraction(slot: u64) -> SpaceDerivationOrigin {
        SpaceDerivationOrigin::Extraction {
            memory_id: MemoryId::pack(7, slot, 1),
        }
    }
    fn request(tag: u8) -> SpaceDerivationOrigin {
        SpaceDerivationOrigin::Request {
            request_id: RequestId::from([tag; 16]),
            request_hash: [5; 32],
        }
    }
    fn body_for(origin: SpaceDerivationOrigin, seal: Vec<u8>) -> SpaceDerivationBody {
        match origin {
            SpaceDerivationOrigin::Extraction { .. } => SpaceDerivationBody::AssertionSet(seal),
            SpaceDerivationOrigin::Request { .. } => SpaceDerivationBody::AuthoredGraph(seal),
        }
    }
    fn stamp(origin: u64, at: u64) -> DerivationStamp {
        DerivationStamp::new(OriginKey::new(origin).unwrap(), at).unwrap()
    }
    fn entry(origin: SpaceDerivationOrigin, subject: Option<[u8; 16]>) -> SpaceDerivationEntry {
        SpaceDerivationEntry::new(
            origin,
            stamp(5, 11),
            subject,
            body_for(origin, vec![0xAA; 40]),
        )
        .unwrap()
    }
    fn record(entries: Vec<SpaceDerivationEntry>) -> SpaceDerivationPayload {
        SpaceDerivationPayload::new(identity(), ns(), entries).unwrap()
    }
    fn single(origin: SpaceDerivationOrigin, subject: Option<[u8; 16]>) -> SpaceDerivationPayload {
        record(vec![entry(origin, subject)])
    }
    fn three() -> SpaceDerivationPayload {
        record(vec![
            entry(extraction(9), Some([6; 16])),
            entry(request(4), None),
            SpaceDerivationEntry::new(
                extraction(10),
                stamp(3, 9),
                None,
                SpaceDerivationBody::TerminalSettlement(vec![0xAA; 40]),
            )
            .unwrap(),
        ])
    }

    fn all_shapes() -> Vec<SpaceDerivationPayload> {
        let mut out = Vec::new();
        for origin in [extraction(9), request(4)] {
            for subject in [None, Some([6; 16])] {
                out.push(single(origin, subject));
            }
        }
        out.push(three());
        out
    }

    #[test]
    fn space_derivation_payload_round_trips() {
        for p in all_shapes() {
            let decoded = SpaceDerivationPayload::decode(&p.encode()).unwrap();
            assert_eq!(decoded, p);
            assert_eq!(decoded.identity(), identity());
            assert_eq!(decoded.local_namespace(), ns());
            assert_eq!(decoded.recorded_at_unix_nanos(), 11);
            assert_eq!(decoded.entries(), p.entries());
            assert_eq!(
                p.encode().len(),
                SpaceDerivationPayload::record_len(p.entries())
            );
        }
    }

    #[test]
    fn space_derivation_three_entries_keep_their_order_and_fields() {
        let p = three();
        let decoded = SpaceDerivationPayload::decode(&p.encode()).unwrap();
        let entries = decoded.entries();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].origin(), extraction(9));
        assert_eq!(entries[0].subject(), Some([6; 16]));
        assert_eq!(entries[1].origin(), request(4));
        assert_eq!(entries[1].subject(), None);
        assert_eq!(entries[2].origin(), extraction(10));
        assert_eq!(entries[0].stamp(), stamp(5, 11));
        assert_eq!(entries[2].stamp(), stamp(3, 9));
        assert!(matches!(
            entries[0].body(),
            SpaceDerivationBody::AssertionSet(_)
        ));
        assert!(matches!(
            entries[1].body(),
            SpaceDerivationBody::AuthoredGraph(_)
        ));
        assert!(matches!(
            entries[2].body(),
            SpaceDerivationBody::TerminalSettlement(_)
        ));
        for entry in entries {
            assert_eq!(entry.body().as_bytes(), &[0xAA; 40][..]);
        }
        let bytes = p.encode();
        assert_eq!(bytes[MARKER.len()], SCHEMA);
        assert_eq!(&bytes[COUNT_AT..COUNT_AT + 2], &3u16.to_le_bytes());
    }

    #[test]
    fn space_derivation_wal_record_frames_round_trip() {
        let p = three();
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
    fn space_derivation_from_wal_record_refuses_another_frame() {
        use SpaceDerivationPayloadError as E;
        let p = three();
        let framed = || {
            let mut record = p.wal_record();
            record.lsn = Lsn(3);
            let DecodeOutcome::Record { record, .. } =
                WalRecord::decode_one(&record.encode()).unwrap()
            else {
                panic!("a whole frame decodes to one record");
            };
            record
        };
        assert_eq!(
            SpaceDerivationPayload::from_wal_record(&framed()).unwrap(),
            p
        );

        let mut record = framed();
        record.space_id_lo64 ^= 1;
        assert!(matches!(
            SpaceDerivationPayload::from_wal_record(&record),
            Err(E::SpaceMismatch)
        ));
        let mut record = framed();
        record.flags = 1;
        assert!(matches!(
            SpaceDerivationPayload::from_wal_record(&record),
            Err(E::Flags(1))
        ));
        let mut record = framed();
        record.kind = WalRecordKind::SpaceLink;
        assert!(matches!(
            SpaceDerivationPayload::from_wal_record(&record),
            Err(E::WrongKind(0x69))
        ));
    }

    #[test]
    fn space_derivation_entry_names_the_extraction_it_settles() {
        let p = three();
        let settled: Vec<_> = p
            .entries()
            .iter()
            .map(SpaceDerivationEntry::extraction)
            .collect();
        assert_eq!(
            settled,
            vec![
                Some((MemoryId::pack(7, 9, 1), ExtractionSettlement::Asserted)),
                None,
                Some((MemoryId::pack(7, 10, 1), ExtractionSettlement::Terminal)),
            ]
        );
    }

    #[test]
    fn space_derivation_generic_decode_requires_exact_dispatch() {
        let p = three();
        assert!(matches!(
            WalPayload::decode(WalRecordKind::SpaceDerivation, &p.encode()),
            Err(WalPayloadError::ExactSpaceDispatch)
        ));
    }

    #[test]
    fn space_derivation_frame_crc_refuses_corruption() {
        let mut record = three().wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[FRAME_HEADER + ENTRY_AT + 1] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn space_derivation_entry_refuses_invalid_fields() {
        use SpaceDerivationBody::{AssertionSet, AuthoredGraph, TerminalSettlement};
        use SpaceDerivationPayloadError as E;
        let new =
            |origin, subject, body| SpaceDerivationEntry::new(origin, stamp(5, 11), subject, body);
        assert!(matches!(
            new(
                SpaceDerivationOrigin::Extraction {
                    memory_id: MemoryId::NULL
                },
                None,
                AssertionSet(vec![1])
            ),
            Err(E::NilMemory)
        ));
        assert!(matches!(
            new(
                SpaceDerivationOrigin::Request {
                    request_id: RequestId(Uuid::nil()),
                    request_hash: [5; 32]
                },
                None,
                AuthoredGraph(vec![1])
            ),
            Err(E::ZeroRequest)
        ));
        assert!(matches!(
            new(
                SpaceDerivationOrigin::Request {
                    request_id: RequestId::from([4; 16]),
                    request_hash: [0; 32]
                },
                None,
                AuthoredGraph(vec![1])
            ),
            Err(E::ZeroDigest)
        ));
        assert!(matches!(
            new(extraction(9), Some([0; 16]), AssertionSet(vec![1])),
            Err(E::KnowledgeBaseSubject)
        ));
        assert!(matches!(
            new(extraction(9), None, AssertionSet(Vec::new())),
            Err(E::EmptyBody)
        ));
        for (origin, body) in [
            (extraction(9), AuthoredGraph(vec![1])),
            (request(4), AssertionSet(vec![1])),
            (request(4), TerminalSettlement(vec![1])),
        ] {
            assert!(matches!(
                new(origin, None, body),
                Err(E::OriginBodyMismatch)
            ));
        }
    }

    #[test]
    fn space_derivation_record_refuses_invalid_batches() {
        use SpaceDerivationPayloadError as E;
        let new = |namespace: NamespaceId, entries: Vec<SpaceDerivationEntry>| {
            SpaceDerivationPayload::new(identity(), namespace, entries)
        };
        assert!(matches!(
            new(NamespaceId::SYSTEM, vec![entry(extraction(9), None)]),
            Err(E::SystemNamespace)
        ));
        assert!(matches!(new(ns(), Vec::new()), Err(E::EmptyBatch)));

        let full: Vec<_> = (1..=MAX_DERIVATIONS_PER_RECORD as u64)
            .map(|slot| entry(extraction(slot), None))
            .collect();
        assert_eq!(new(ns(), full.clone()).unwrap().entries().len(), 16);
        let mut over = full;
        over.push(entry(extraction(99), None));
        assert!(matches!(
            new(ns(), over),
            Err(E::TooManyEntries { count: 17 })
        ));

        assert!(matches!(
            new(
                ns(),
                vec![
                    entry(extraction(9), None),
                    entry(extraction(9), Some([6; 16]))
                ]
            ),
            Err(E::DuplicateOrigin)
        ));
        // One request id with another digest is the same origin.
        let other_digest = SpaceDerivationOrigin::Request {
            request_id: RequestId::from([4; 16]),
            request_hash: [8; 32],
        };
        assert!(matches!(
            new(
                ns(),
                vec![entry(request(4), None), entry(other_digest, None)]
            ),
            Err(E::DuplicateOrigin)
        ));
        // A memory and a request with the same id bytes are distinct origins.
        let same_bytes = SpaceDerivationOrigin::Request {
            request_id: RequestId(Uuid::from_bytes(MemoryId::pack(7, 9, 1).to_be_bytes())),
            request_hash: [5; 32],
        };
        assert!(new(
            ns(),
            vec![entry(extraction(9), None), entry(same_bytes, None)]
        )
        .is_ok());
    }

    #[test]
    fn space_derivation_largest_record_is_accepted_and_one_more_byte_is_refused() {
        use SpaceDerivationPayloadError as E;
        let max = MAX_DERIVATION_RECORD_BYTES;
        for shape in all_shapes() {
            let mut entries = shape.entries().to_vec();
            let fixed = SpaceDerivationPayload::record_len(&entries) - 40;
            let last = entries.pop().unwrap();
            let body = |len: usize| {
                let body = SpaceDerivationBody::decode(last.body().tag(), vec![0x5C; len]).unwrap();
                SpaceDerivationEntry::new(last.origin(), last.stamp(), last.subject(), body)
                    .unwrap()
            };
            let largest = max - fixed;
            let mut fits = entries.clone();
            fits.push(body(largest));
            let p = SpaceDerivationPayload::new(identity(), ns(), fits).unwrap();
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

            let mut over = entries;
            over.push(body(largest + 1));
            assert!(matches!(
                SpaceDerivationPayload::new(identity(), ns(), over),
                Err(E::RecordTooLarge { len }) if len == max + 1
            ));

            bytes.push(0x5C);
            assert!(matches!(
                SpaceDerivationPayload::decode(&bytes),
                Err(E::RecordTooLarge { len }) if len == max + 1
            ));
        }
    }

    #[test]
    fn space_derivation_decode_refuses_corruption() {
        use SpaceDerivationPayloadError as E;
        let bytes = single(extraction(9), Some([6; 16])).encode();
        let flipped = |at: usize, value: u8| {
            let mut bad = bytes.clone();
            bad[at] = value;
            SpaceDerivationPayload::decode(&bad)
        };

        let mut bad = bytes.clone();
        bad[0] ^= 1;
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Marker)
        ));
        assert!(matches!(flipped(MARKER.len(), 2), Err(E::Schema(2))));
        assert!(matches!(flipped(MARKER.len(), 9), Err(E::Schema(9))));

        let mut bad = bytes.clone();
        bad[MARKER.len() + 1..MARKER.len() + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Identity(_))
        ));

        let mut bad = bytes.clone();
        bad[NAMESPACE_AT..NAMESPACE_AT + 4].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::SystemNamespace)
        ));

        let mut bad = bytes[..ENTRY_AT].to_vec();
        bad[COUNT_AT..COUNT_AT + 2].copy_from_slice(&0u16.to_le_bytes());
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::EmptyBatch)
        ));
        assert!(matches!(
            flipped(COUNT_AT, 17),
            Err(E::TooManyEntries { count: 17 })
        ));
        assert!(matches!(flipped(COUNT_AT, 2), Err(E::Truncated)));

        assert!(matches!(flipped(ENTRY_AT, 7), Err(E::UnknownOrigin(7))));
        let mut bad = bytes.clone();
        bad[ENTRY_AT + 1..ENTRY_AT + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::NilMemory)
        ));

        let stamp_at = ENTRY_AT + 17;
        let mut bad = bytes.clone();
        bad[stamp_at..stamp_at + 8].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroOrigin)
        ));
        let mut bad = bytes.clone();
        bad[stamp_at + 8..stamp_at + 16].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroTime)
        ));

        let presence_at = stamp_at + STAMP_LEN;
        assert!(matches!(
            flipped(presence_at, 2),
            Err(E::InvalidPresence(2))
        ));
        let mut bad = bytes.clone();
        bad[presence_at + 1..presence_at + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::KnowledgeBaseSubject)
        ));

        let body_at = presence_at + 17;
        assert!(matches!(flipped(body_at, 7), Err(E::UnknownBody(7))));
        assert!(matches!(
            flipped(body_at, BODY_AUTHORED_GRAPH),
            Err(E::OriginBodyMismatch)
        ));

        let len_at = body_at + 1;
        let mut bad = bytes.clone();
        bad[len_at..len_at + 4].copy_from_slice(&0u32.to_le_bytes());
        bad.truncate(len_at + 4);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::EmptyBody)
        ));
        let mut bad = bytes.clone();
        bad[len_at..len_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::Truncated)
        ));

        let mut trail = bytes.clone();
        trail.push(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&trail),
            Err(E::TrailingBytes)
        ));

        let request_bytes = single(request(4), None).encode();
        let mut bad = request_bytes.clone();
        bad[ENTRY_AT + 1..ENTRY_AT + 17].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroRequest)
        ));
        let mut bad = request_bytes;
        bad[ENTRY_AT + 17..ENTRY_AT + 49].fill(0);
        assert!(matches!(
            SpaceDerivationPayload::decode(&bad),
            Err(E::ZeroDigest)
        ));
    }

    #[test]
    fn space_derivation_decode_refuses_a_repeated_origin() {
        let one = single(extraction(9), None).encode();
        let entry_bytes = &one[ENTRY_AT..];
        let mut doubled = one.clone();
        doubled[COUNT_AT..COUNT_AT + 2].copy_from_slice(&2u16.to_le_bytes());
        doubled.extend_from_slice(entry_bytes);
        assert!(matches!(
            SpaceDerivationPayload::decode(&doubled),
            Err(SpaceDerivationPayloadError::DuplicateOrigin)
        ));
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

        fn arb_entry() -> impl Strategy<Value = SpaceDerivationEntry> {
            (
                arb_origin(),
                (1u64.., 1u64..),
                proptest::option::of(nonzero16()),
                proptest::collection::vec(any::<u8>(), 1..128),
            )
                .prop_map(|(origin, (key, at), subject, body)| {
                    SpaceDerivationEntry::new(
                        origin,
                        stamp(key, at),
                        subject,
                        body_for(origin, body),
                    )
                    .unwrap()
                })
        }

        fn arb_payload() -> impl Strategy<Value = SpaceDerivationPayload> {
            (
                (nonzero16(), nonzero16(), nonzero16()),
                1u32..,
                proptest::collection::vec(arb_entry(), 1..=MAX_DERIVATIONS_PER_RECORD),
            )
                .prop_map(|((n, s, g), namespace, mut entries)| {
                    let identity = SpaceIdentity::new(
                        NamespaceUuid::from_bytes(n),
                        SpaceId::from(s),
                        Uuid::from_bytes(g),
                    )
                    .unwrap();
                    let mut seen = Vec::new();
                    entries.retain(|entry| {
                        let key = entry.origin().key();
                        let fresh = !seen.contains(&key);
                        seen.push(key);
                        fresh
                    });
                    SpaceDerivationPayload::new(identity, NamespaceId::from(namespace), entries)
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
