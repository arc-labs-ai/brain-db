//! A standalone claim belongs to one physical generation and is never a transaction member.
//! Replay applies it only through that generation's owner, and its evidence names 1..=8 memories
//! from the same generation.

use brain_core::{
    EntityId, MemoryId, RequestId, SpaceId, StatedTime, StatementId, StatementKind,
    StatementObject, StatementValue, TrustTier,
};
use uuid::Uuid;

use crate::{NamespaceUuid, SpaceIdentity};

use super::super::kinds::WalRecordKind;
use super::super::record::{Lsn, WalRecord, MAX_PAYLOAD};

const MARKER: &[u8] = b"space-native-claim\0";
const SCHEMA: u8 = 1;
pub const MAX_SPACE_CLAIM_EVIDENCE: usize = 8;
const WRITER_FIXED_LEN: usize = 1 + 8 + 8;

/// The authenticated writer of a claim. Its tier is one a credential can hold, so it is never
/// `Curated`; replay applies the claim under this writer, not the replaying process's identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClaimWriter {
    tier: TrustTier,
    key_id: u64,
    source_group_id: u64,
    acts_as: Option<[u8; 16]>,
    asserted_by: Option<[u8; 16]>,
}

impl ClaimWriter {
    pub fn new(
        tier: u8,
        key_id: u64,
        source_group_id: u64,
        acts_as: Option<[u8; 16]>,
        asserted_by: Option<[u8; 16]>,
    ) -> Result<Self, SpaceClaimPayloadError> {
        let tier = match tier {
            0 => TrustTier::Reported,
            1 => TrustTier::Observed,
            2 => TrustTier::Asserted,
            3 => return Err(SpaceClaimPayloadError::CuratedTier),
            n => return Err(SpaceClaimPayloadError::UnknownTier(n)),
        };
        Ok(Self {
            tier,
            key_id,
            source_group_id,
            acts_as,
            asserted_by,
        })
    }
    pub fn tier(&self) -> TrustTier {
        self.tier
    }
    pub fn key_id(&self) -> u64 {
        self.key_id
    }
    pub fn source_group_id(&self) -> u64 {
        self.source_group_id
    }
    pub fn acts_as(&self) -> Option<[u8; 16]> {
        self.acts_as
    }
    pub fn asserted_by(&self) -> Option<[u8; 16]> {
        self.asserted_by
    }
    fn tier_byte(&self) -> u8 {
        self.tier as u8
    }
    fn encoded_len(&self) -> usize {
        WRITER_FIXED_LEN + subject_len(self.acts_as) + subject_len(self.asserted_by)
    }
}

/// A claim guarantees validated fields and unique evidence memories.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceClaim {
    statement_id: StatementId,
    kind: StatementKind,
    subject: [u8; 16],
    predicate: String,
    object: StatementObject,
    confidence: f32,
    extractor_id: u32,
    schema_version: u32,
    session_id: u64,
    valid_from_unix_nanos: Option<u64>,
    valid_to_unix_nanos: Option<u64>,
    event_at_unix_nanos: Option<u64>,
    evidence: Vec<MemoryId>,
    writer: ClaimWriter,
}

impl SpaceClaim {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        statement_id: StatementId,
        kind: StatementKind,
        subject: [u8; 16],
        predicate: String,
        object: StatementObject,
        confidence: f32,
        extractor_id: u32,
        schema_version: u32,
        session_id: u64,
        valid_from_unix_nanos: Option<u64>,
        valid_to_unix_nanos: Option<u64>,
        event_at_unix_nanos: Option<u64>,
        evidence: Vec<MemoryId>,
        writer: ClaimWriter,
    ) -> Result<Self, SpaceClaimPayloadError> {
        if StatementKind::from_u8(kind.as_u8()) != kind {
            return Err(SpaceClaimPayloadError::NonCanonicalKind(kind.as_u8()));
        }
        if predicate.is_empty()
            || predicate
                .split_once(':')
                .is_none_or(|(a, b)| a.is_empty() || b.is_empty())
        {
            return Err(SpaceClaimPayloadError::InvalidPredicate);
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(SpaceClaimPayloadError::InvalidConfidence);
        }
        if matches!((valid_from_unix_nanos, valid_to_unix_nanos), (Some(a),Some(b)) if a > b) {
            return Err(SpaceClaimPayloadError::InvalidValidity);
        }
        if event_at_unix_nanos.is_some() != (kind == StatementKind::Event) {
            return Err(SpaceClaimPayloadError::EventTimeMismatch);
        }
        if evidence.is_empty() || evidence.len() > MAX_SPACE_CLAIM_EVIDENCE {
            return Err(SpaceClaimPayloadError::EvidenceCount(evidence.len()));
        }
        for (i, id) in evidence.iter().enumerate() {
            if evidence[..i].contains(id) {
                return Err(SpaceClaimPayloadError::DuplicateEvidence);
            }
        }
        Ok(Self {
            statement_id,
            kind,
            subject,
            predicate,
            object,
            confidence,
            extractor_id,
            schema_version,
            session_id,
            valid_from_unix_nanos,
            valid_to_unix_nanos,
            event_at_unix_nanos,
            evidence,
            writer,
        })
    }
    pub fn statement_id(&self) -> StatementId {
        self.statement_id
    }
    pub fn kind(&self) -> StatementKind {
        self.kind
    }
    pub fn subject(&self) -> [u8; 16] {
        self.subject
    }
    pub fn predicate(&self) -> &str {
        &self.predicate
    }
    pub fn object(&self) -> &StatementObject {
        &self.object
    }
    pub fn confidence(&self) -> f32 {
        self.confidence
    }
    pub fn extractor_id(&self) -> u32 {
        self.extractor_id
    }
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }
    pub fn session_id(&self) -> u64 {
        self.session_id
    }
    pub fn valid_from_unix_nanos(&self) -> Option<u64> {
        self.valid_from_unix_nanos
    }
    pub fn valid_to_unix_nanos(&self) -> Option<u64> {
        self.valid_to_unix_nanos
    }
    pub fn event_at_unix_nanos(&self) -> Option<u64> {
        self.event_at_unix_nanos
    }
    pub fn evidence(&self) -> &[MemoryId] {
        &self.evidence
    }
    pub fn writer(&self) -> ClaimWriter {
        self.writer
    }
}

/// A payload guarantees a bounded, space-identified standalone claim record.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceClaimPayload {
    identity: SpaceIdentity,
    request_id: RequestId,
    request_hash: [u8; 32],
    created_at_unix_nanos: u64,
    claim: SpaceClaim,
}

impl SpaceClaimPayload {
    pub fn new(
        identity: SpaceIdentity,
        request_id: RequestId,
        request_hash: [u8; 32],
        created_at_unix_nanos: u64,
        claim: SpaceClaim,
    ) -> Result<Self, SpaceClaimPayloadError> {
        if request_hash == [0; 32] {
            return Err(SpaceClaimPayloadError::ZeroRequestHash);
        }
        if created_at_unix_nanos == 0 {
            return Err(SpaceClaimPayloadError::ZeroCreatedAt);
        }
        let value = Self {
            identity,
            request_id,
            request_hash,
            created_at_unix_nanos,
            claim,
        };
        let len = value.encoded_len();
        if len > MAX_PAYLOAD as usize {
            return Err(SpaceClaimPayloadError::TooLarge(len));
        }
        Ok(value)
    }
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    pub fn request_hash(&self) -> [u8; 32] {
        self.request_hash
    }
    pub fn created_at_unix_nanos(&self) -> u64 {
        self.created_at_unix_nanos
    }
    pub fn claim(&self) -> &SpaceClaim {
        &self.claim
    }
    fn encoded_len(&self) -> usize {
        MARKER.len()
            + 1
            + 48
            + 16
            + 32
            + 8
            + 16
            + 1
            + 16
            + 4
            + self.claim.predicate.len()
            + self.object_len()
            + 4
            + 4
            + 4
            + 8
            + self.claim.writer.encoded_len()
            + option_len(self.claim.valid_from_unix_nanos)
            + option_len(self.claim.valid_to_unix_nanos)
            + option_len(self.claim.event_at_unix_nanos)
            + 2
            + 16 * self.claim.evidence.len()
    }
    fn object_len(&self) -> usize {
        match &self.claim.object {
            StatementObject::Entity(_)
            | StatementObject::Memory(_)
            | StatementObject::Statement(_) => 17,
            StatementObject::Value(StatementValue::Text(s)) => 2 + 4 + s.len(),
            StatementObject::Value(
                StatementValue::Integer(_)
                | StatementValue::Float(_)
                | StatementValue::UnixNanos(_),
            ) => 10,
            StatementObject::Value(StatementValue::Bool(_)) => 3,
            StatementObject::Value(StatementValue::Blob(b)) => 2 + 4 + b.len(),
            StatementObject::Value(StatementValue::Time(t)) => 2 + 4 + t.as_str().len(),
        }
    }
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(MARKER);
        out.push(SCHEMA);
        out.extend_from_slice(self.identity.namespace().as_bytes());
        out.extend_from_slice(self.identity.space().0.as_bytes());
        out.extend_from_slice(self.identity.generation().as_bytes());
        out.extend_from_slice(self.request_id.0.as_bytes());
        out.extend_from_slice(&self.request_hash);
        out.extend_from_slice(&self.created_at_unix_nanos.to_le_bytes());
        let c = &self.claim;
        out.extend_from_slice(&c.statement_id.to_bytes());
        out.push(c.kind.as_u8());
        out.extend_from_slice(&c.subject);
        put_string(&mut out, &c.predicate);
        encode_object(&mut out, &c.object);
        out.extend_from_slice(&c.confidence.to_le_bytes());
        out.extend_from_slice(&c.extractor_id.to_le_bytes());
        out.extend_from_slice(&c.schema_version.to_le_bytes());
        out.extend_from_slice(&c.session_id.to_le_bytes());
        out.push(c.writer.tier_byte());
        out.extend_from_slice(&c.writer.key_id.to_le_bytes());
        out.extend_from_slice(&c.writer.source_group_id.to_le_bytes());
        put_subject(&mut out, c.writer.acts_as);
        put_subject(&mut out, c.writer.asserted_by);
        put_option(&mut out, c.valid_from_unix_nanos);
        put_option(&mut out, c.valid_to_unix_nanos);
        put_option(&mut out, c.event_at_unix_nanos);
        out.extend_from_slice(&(c.evidence.len() as u16).to_le_bytes());
        for id in &c.evidence {
            out.extend_from_slice(&id.to_be_bytes());
        }
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SpaceClaimPayloadError> {
        if bytes.len() > MAX_PAYLOAD as usize {
            return Err(SpaceClaimPayloadError::TooLarge(bytes.len()));
        }
        let mut r = Reader::new(bytes);
        if r.take(MARKER.len())? != MARKER {
            return Err(SpaceClaimPayloadError::BadMarker);
        }
        let schema = r.u8()?;
        if schema != SCHEMA {
            return Err(SpaceClaimPayloadError::UnsupportedSchema { found: schema });
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(r.a16()?),
            SpaceId::from(r.a16()?),
            Uuid::from_bytes(r.a16()?),
        )
        .map_err(SpaceClaimPayloadError::InvalidIdentity)?;
        let request_id = RequestId(Uuid::from_bytes(r.a16()?));
        let hash = r.a32()?;
        let created = r.u64()?;
        let id = StatementId::from_bytes(r.a16()?);
        let kb = r.u8()?;
        let kind = StatementKind::from_u8(kb);
        let subject = r.a16()?;
        let predicate = r.string()?;
        let object = decode_object(&mut r)?;
        let confidence = f32::from_le_bytes(r.take(4)?.try_into().expect("four bytes"));
        let extractor = r.u32()?;
        let version = r.u32()?;
        let session = r.u64()?;
        let tier = r.u8()?;
        let key_id = r.u64()?;
        let source_group_id = r.u64()?;
        let acts_as = r.subject()?;
        let asserted_by = r.subject()?;
        let writer = ClaimWriter::new(tier, key_id, source_group_id, acts_as, asserted_by)?;
        let from = r.option()?;
        let to = r.option()?;
        let event = r.option()?;
        let count = r.u16()? as usize;
        if count == 0 || count > MAX_SPACE_CLAIM_EVIDENCE {
            return Err(SpaceClaimPayloadError::EvidenceCount(count));
        }
        let mut evidence = Vec::with_capacity(count.min(MAX_SPACE_CLAIM_EVIDENCE));
        for _ in 0..count {
            evidence.push(MemoryId::from_be_bytes(r.a16()?));
        }
        if !r.end() {
            return Err(SpaceClaimPayloadError::TrailingBytes);
        }
        let claim = SpaceClaim::new(
            id, kind, subject, predicate, object, confidence, extractor, version, session, from,
            to, event, evidence, writer,
        )?;
        Self::new(identity, request_id, hash, created, claim)
    }
    #[must_use]
    pub fn wal_record(&self) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::SpaceClaim,
            flags: 0,
            timestamp_ns: self.created_at_unix_nanos,
            space_id_lo64: self.identity.space().0.as_u128() as u64,
            payload: self.encode_to_bytes(),
        }
    }
}

fn put_string(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u32).to_le_bytes());
    o.extend_from_slice(s.as_bytes())
}
fn option_len(v: Option<u64>) -> usize {
    1 + if v.is_some() { 8 } else { 0 }
}
fn subject_len(v: Option<[u8; 16]>) -> usize {
    1 + if v.is_some() { 16 } else { 0 }
}
fn put_subject(o: &mut Vec<u8>, v: Option<[u8; 16]>) {
    o.push(u8::from(v.is_some()));
    if let Some(s) = v {
        o.extend_from_slice(&s)
    }
}
fn put_option(o: &mut Vec<u8>, v: Option<u64>) {
    o.push(u8::from(v.is_some()));
    if let Some(n) = v {
        o.extend_from_slice(&n.to_le_bytes())
    }
}
fn encode_object(o: &mut Vec<u8>, v: &StatementObject) {
    match v {
        StatementObject::Entity(x) => {
            o.push(0);
            o.extend_from_slice(&x.to_bytes())
        }
        StatementObject::Value(v) => {
            o.push(1);
            match v {
                StatementValue::Text(x) => {
                    o.push(0);
                    put_string(o, x)
                }
                StatementValue::Integer(x) => {
                    o.push(1);
                    o.extend_from_slice(&x.to_le_bytes())
                }
                StatementValue::Float(x) => {
                    o.push(2);
                    o.extend_from_slice(&x.to_le_bytes())
                }
                StatementValue::Bool(x) => {
                    o.push(3);
                    o.push(u8::from(*x))
                }
                StatementValue::UnixNanos(x) => {
                    o.push(4);
                    o.extend_from_slice(&x.to_le_bytes())
                }
                StatementValue::Blob(x) => {
                    o.push(5);
                    o.extend_from_slice(&(x.len() as u32).to_le_bytes());
                    o.extend_from_slice(x)
                }
                StatementValue::Time(x) => {
                    o.push(6);
                    put_string(o, x.as_str())
                }
            }
        }
        StatementObject::Memory(x) => {
            o.push(2);
            o.extend_from_slice(&x.to_be_bytes())
        }
        StatementObject::Statement(x) => {
            o.push(3);
            o.extend_from_slice(&x.to_bytes())
        }
    }
}
fn decode_object(r: &mut Reader<'_>) -> Result<StatementObject, SpaceClaimPayloadError> {
    Ok(match r.u8()? {
        0 => StatementObject::Entity(EntityId::from_bytes(r.a16()?)),
        1 => StatementObject::Value(match r.u8()? {
            0 => StatementValue::Text(r.string()?),
            1 => StatementValue::Integer(r.i64()?),
            2 => StatementValue::Float(r.f64()?),
            3 => StatementValue::Bool(match r.u8()? {
                0 => false,
                1 => true,
                n => return Err(SpaceClaimPayloadError::InvalidBool(n)),
            }),
            4 => StatementValue::UnixNanos(r.u64()?),
            5 => StatementValue::Blob(r.bytes()?),
            6 => StatementValue::Time(
                StatedTime::parse(&r.string()?).ok_or(SpaceClaimPayloadError::InvalidTime)?,
            ),
            n => return Err(SpaceClaimPayloadError::UnknownValueTag(n)),
        }),
        2 => StatementObject::Memory(MemoryId::from_be_bytes(r.a16()?)),
        3 => StatementObject::Statement(StatementId::from_bytes(r.a16()?)),
        n => return Err(SpaceClaimPayloadError::UnknownObjectTag(n)),
    })
}
struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceClaimPayloadError> {
        if self.b.len().saturating_sub(self.p) < n {
            return Err(SpaceClaimPayloadError::Truncated);
        }
        let x = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(x)
    }
    fn u8(&mut self) -> Result<u8, SpaceClaimPayloadError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, SpaceClaimPayloadError> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("two-byte slice"),
        ))
    }
    fn u32(&mut self) -> Result<u32, SpaceClaimPayloadError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four-byte slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64, SpaceClaimPayloadError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn i64(&mut self) -> Result<i64, SpaceClaimPayloadError> {
        Ok(i64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn f64(&mut self) -> Result<f64, SpaceClaimPayloadError> {
        Ok(f64::from_le_bytes(
            self.take(8)?.try_into().expect("eight-byte slice"),
        ))
    }
    fn a16(&mut self) -> Result<[u8; 16], SpaceClaimPayloadError> {
        Ok(self.take(16)?.try_into().expect("16-byte slice"))
    }
    fn a32(&mut self) -> Result<[u8; 32], SpaceClaimPayloadError> {
        Ok(self.take(32)?.try_into().expect("32-byte slice"))
    }
    fn string(&mut self) -> Result<String, SpaceClaimPayloadError> {
        let len = self.u32()? as usize;
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| SpaceClaimPayloadError::NonUtf8Field)
    }
    fn bytes(&mut self) -> Result<Vec<u8>, SpaceClaimPayloadError> {
        let len = self.u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }
    fn option(&mut self) -> Result<Option<u64>, SpaceClaimPayloadError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()?)),
            n => Err(SpaceClaimPayloadError::InvalidPresence(n)),
        }
    }
    fn subject(&mut self) -> Result<Option<[u8; 16]>, SpaceClaimPayloadError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.a16()?)),
            n => Err(SpaceClaimPayloadError::InvalidPresence(n)),
        }
    }
    fn end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// Payload errors identify corrupt bytes and claims that violate storage invariants.
#[derive(Debug, thiserror::Error)]
pub enum SpaceClaimPayloadError {
    #[error("bad space claim marker")]
    BadMarker,
    #[error("unsupported space claim schema {found}")]
    UnsupportedSchema { found: u8 },
    #[error("invalid space identity: {0}")]
    InvalidIdentity(#[source] crate::SpaceLayoutError),
    #[error("request hash is zero")]
    ZeroRequestHash,
    #[error("created timestamp is zero")]
    ZeroCreatedAt,
    #[error("invalid qualified predicate")]
    InvalidPredicate,
    #[error("non-canonical statement kind {0}")]
    NonCanonicalKind(u8),
    #[error("unknown object tag {0}")]
    UnknownObjectTag(u8),
    #[error("unknown value tag {0}")]
    UnknownValueTag(u8),
    #[error("invalid boolean byte {0}")]
    InvalidBool(u8),
    #[error("a time value is not a stated time")]
    InvalidTime,
    #[error("invalid optional-field presence byte {0}")]
    InvalidPresence(u8),
    #[error("unknown trust tier byte {0}")]
    UnknownTier(u8),
    #[error("a claim writer cannot hold the curated tier")]
    CuratedTier,
    #[error("invalid confidence")]
    InvalidConfidence,
    #[error("invalid validity interval")]
    InvalidValidity,
    #[error("event timestamp does not match statement kind")]
    EventTimeMismatch,
    #[error("evidence count {0} is outside 1..=8")]
    EvidenceCount(usize),
    #[error("duplicate evidence memory")]
    DuplicateEvidence,
    #[error("claim field is not UTF-8")]
    NonUtf8Field,
    #[error("trailing payload bytes")]
    TrailingBytes,
    #[error("payload is truncated")]
    Truncated,
    #[error("payload of {0} bytes exceeds limit")]
    TooLarge(usize),
}

#[cfg(test)]
mod tests {
    use super::super::super::record::{WalRecordError, HEADER_LEN};
    use super::*;
    use brain_core::NamespaceId;
    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([2; 16]),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap()
    }
    fn mem(n: u64) -> MemoryId {
        MemoryId::pack(NamespaceId::from(1).raw(), n, 1)
    }
    fn writer() -> ClaimWriter {
        ClaimWriter::new(2, 11, 12, None, Some([13; 16])).unwrap()
    }
    fn claim(kind: StatementKind, object: StatementObject, event: Option<u64>) -> SpaceClaim {
        SpaceClaim::new(
            StatementId::from_bytes([4; 16]),
            kind,
            [5; 16],
            "ns:likes".into(),
            object,
            0.8,
            1,
            2,
            3,
            Some(10),
            Some(20),
            event,
            vec![mem(8)],
            writer(),
        )
        .unwrap()
    }
    fn payload(c: SpaceClaim) -> SpaceClaimPayload {
        SpaceClaimPayload::new(identity(), RequestId::from([6; 16]), [7; 32], 8, c).unwrap()
    }
    fn fixture() -> SpaceClaimPayload {
        payload(claim(
            StatementKind::Fact,
            StatementObject::Value(StatementValue::Text("tea".into())),
            None,
        ))
    }
    #[test]
    fn space_claim_payload_round_trips() {
        let cases = vec![
            claim(
                StatementKind::Event,
                StatementObject::Value(StatementValue::Bool(true)),
                Some(15),
            ),
            claim(
                StatementKind::Attribute,
                StatementObject::Value(StatementValue::Text("x".into())),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Time(
                    StatedTime::parse("2026-12-21T10:00").unwrap(),
                )),
                None,
            ),
            claim(
                StatementKind::Relation,
                StatementObject::Value(StatementValue::Text("x".into())),
                None,
            ),
            claim(
                StatementKind::Directive,
                StatementObject::Value(StatementValue::Text("x".into())),
                None,
            ),
            claim(
                StatementKind::Custom(200),
                StatementObject::Value(StatementValue::Text("x".into())),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Text("t".into())),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Integer(-7)),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Float(1.25)),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Bool(false)),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::UnixNanos(42)),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Value(StatementValue::Blob(vec![1, 2])),
                None,
            ),
            claim(
                StatementKind::Fact,
                StatementObject::Entity(EntityId::from_bytes([9; 16])),
                None,
            ),
            claim(StatementKind::Fact, StatementObject::Memory(mem(7)), None),
            claim(
                StatementKind::Fact,
                StatementObject::Statement(StatementId::from_bytes([8; 16])),
                None,
            ),
        ];
        for c in cases {
            let p = payload(c);
            assert_eq!(SpaceClaimPayload::decode(&p.encode_to_bytes()).unwrap(), p);
        }
    }
    #[test]
    fn space_claim_writer_round_trips_each_tier() {
        let tiers = [
            (0, TrustTier::Reported),
            (1, TrustTier::Observed),
            (2, TrustTier::Asserted),
        ];
        for (byte, tier) in tiers {
            for (acts_as, asserted_by) in [(None, None), (Some([14; 16]), Some([15; 16]))] {
                let writer = ClaimWriter::new(byte, 21, 22, acts_as, asserted_by).unwrap();
                let mut c = claim(
                    StatementKind::Fact,
                    StatementObject::Value(StatementValue::Text("tea".into())),
                    None,
                );
                c.writer = writer;
                let p = payload(c);
                let decoded = SpaceClaimPayload::decode(&p.encode_to_bytes()).unwrap();
                let w = decoded.claim().writer();
                assert_eq!(w.tier(), tier);
                assert_eq!(w.key_id(), 21);
                assert_eq!(w.source_group_id(), 22);
                assert_eq!(w.acts_as(), acts_as);
                assert_eq!(w.asserted_by(), asserted_by);
                assert_eq!(decoded, p);
            }
        }
    }
    #[test]
    fn space_claim_writer_refuses_curated_and_unknown_tiers() {
        assert!(matches!(
            ClaimWriter::new(3, 1, 1, None, None),
            Err(SpaceClaimPayloadError::CuratedTier)
        ));
        assert!(matches!(
            ClaimWriter::new(4, 1, 1, None, None),
            Err(SpaceClaimPayloadError::UnknownTier(4))
        ));
        let bytes = fixture().encode_to_bytes();
        let tier_at = MARKER.len()
            + 1
            + 48
            + 16
            + 32
            + 8
            + 16
            + 1
            + 16
            + 4
            + "ns:likes".len()
            + 1
            + 1
            + 4
            + 3
            + 4
            + 4
            + 4
            + 8;
        assert_eq!(bytes[tier_at], 2);
        for (byte, expect_curated) in [(3u8, true), (9u8, false)] {
            let mut bad = bytes.clone();
            bad[tier_at] = byte;
            let err = SpaceClaimPayload::decode(&bad).unwrap_err();
            if expect_curated {
                assert!(matches!(err, SpaceClaimPayloadError::CuratedTier));
            } else {
                assert!(matches!(err, SpaceClaimPayloadError::UnknownTier(9)));
            }
        }
        let presence_at = tier_at + 1 + 8 + 8;
        let mut bad = bytes.clone();
        bad[presence_at] = 7;
        assert!(matches!(
            SpaceClaimPayload::decode(&bad),
            Err(SpaceClaimPayloadError::InvalidPresence(7))
        ));
        for n in [tier_at, tier_at + 5, presence_at + 1, presence_at + 1 + 8] {
            assert!(matches!(
                SpaceClaimPayload::decode(&bytes[..n]),
                Err(SpaceClaimPayloadError::Truncated)
            ));
        }
    }
    #[test]
    fn space_claim_frame_crc_refuses_corruption() {
        let p = fixture();
        let mut record = p.wal_record();
        record.lsn = Lsn(4);
        let mut frame = record.encode();
        frame[HEADER_LEN + MARKER.len() + 1] ^= 1;
        assert!(matches!(
            WalRecord::decode_one(&frame),
            Err(WalRecordError::CrcMismatch { .. })
        ));
    }
    #[test]
    fn space_claim_payload_rejects_corruption() {
        let p = fixture();
        let bytes = p.encode_to_bytes();
        let mut bad = bytes.clone();
        bad[0] ^= 1;
        assert!(matches!(
            SpaceClaimPayload::decode(&bad),
            Err(SpaceClaimPayloadError::BadMarker)
        ));
        let mut bad = bytes.clone();
        bad[MARKER.len()] = 255;
        assert!(matches!(
            SpaceClaimPayload::decode(&bad),
            Err(SpaceClaimPayloadError::UnsupportedSchema { found: 255 })
        ));
        for n in [0, 1, MARKER.len(), bytes.len() / 2, bytes.len() - 1] {
            assert!(matches!(
                SpaceClaimPayload::decode(&bytes[..n]),
                Err(SpaceClaimPayloadError::Truncated)
            ));
        }
        let mut trail = bytes.clone();
        trail.push(0);
        assert!(matches!(
            SpaceClaimPayload::decode(&trail),
            Err(SpaceClaimPayloadError::TrailingBytes)
        ));
        let object_at = MARKER.len() + 1 + 48 + 16 + 32 + 8 + 16 + 1 + 16 + 4 + "ns:likes".len();
        let mut bad = bytes.clone();
        bad[object_at] = 99;
        assert!(matches!(
            SpaceClaimPayload::decode(&bad),
            Err(SpaceClaimPayloadError::UnknownObjectTag(99))
        ));
        let evidence_count = bytes.len() - 18;
        for count in [0u16, 9] {
            let mut bad = bytes.clone();
            bad[evidence_count..evidence_count + 2].copy_from_slice(&count.to_le_bytes());
            assert!(matches!(
                SpaceClaimPayload::decode(&bad),
                Err(SpaceClaimPayloadError::EvidenceCount(_))
            ));
        }
        let duplicate_claim = SpaceClaim::new(
            StatementId::from_bytes([4; 16]),
            StatementKind::Fact,
            [5; 16],
            "ns:likes".into(),
            StatementObject::Value(StatementValue::Text("tea".into())),
            0.8,
            1,
            2,
            3,
            Some(10),
            Some(20),
            None,
            vec![mem(8), mem(8)],
            writer(),
        );
        assert!(matches!(
            duplicate_claim,
            Err(SpaceClaimPayloadError::DuplicateEvidence)
        ));
        let mut duplicate = payload(
            SpaceClaim::new(
                StatementId::from_bytes([4; 16]),
                StatementKind::Fact,
                [5; 16],
                "ns:likes".into(),
                StatementObject::Value(StatementValue::Text("tea".into())),
                0.8,
                1,
                2,
                3,
                Some(10),
                Some(20),
                None,
                vec![mem(8), mem(9)],
                writer(),
            )
            .unwrap(),
        )
        .encode_to_bytes();
        let end = duplicate.len();
        let first = end - 32;
        let second = end - 16;
        let first_id: [u8; 16] = duplicate[first..first + 16]
            .try_into()
            .expect("16-byte slice");
        duplicate[second..second + 16].copy_from_slice(&first_id);
        assert!(matches!(
            SpaceClaimPayload::decode(&duplicate),
            Err(SpaceClaimPayloadError::DuplicateEvidence)
        ));
        assert!(matches!(
            SpaceClaim::new(
                StatementId::from_bytes([4; 16]),
                StatementKind::Custom(2),
                [5; 16],
                "ns:likes".into(),
                StatementObject::Value(StatementValue::Text("tea".into())),
                0.8,
                1,
                2,
                3,
                Some(10),
                Some(20),
                None,
                vec![mem(8)],
                writer(),
            ),
            Err(SpaceClaimPayloadError::NonCanonicalKind(2))
        ));
        let mut nan = bytes.clone();
        let confidence_at = object_at + 1 + 1 + 4 + 3;
        nan[confidence_at..confidence_at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            SpaceClaimPayload::decode(&nan),
            Err(SpaceClaimPayloadError::InvalidConfidence)
        ));
    }
}
