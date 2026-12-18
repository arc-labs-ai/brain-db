//! The body of a `SpaceEdit` record: everything the edit reads that the
//! generation does not hold, so the owner and replay commit the same rows.
//!
//! Layout:
//! `schema u8 | digest (32) | writer | subject | op u8 | op body`, where the
//! writer is `tier u8 | key id u64 | source group u64 | acts_as | asserted_by`
//! and each optional 16-byte id is a presence byte followed by the id.
//!
//! Op bodies, by the operation byte of the edit's receipt:
//! - supersede: `old (16) | replacement`
//! - tombstone: `id (16) | reason u8`
//! - retract: `id (16)`
//! - void: `id (16) | caused end (optional u64) | count u8 | count × id (16)`
//! - resolve-conflict: `subject (16) | predicate u32 | survivor (16)`
//! - retier: `id (16) | tier u8`
//! - entity update: `id (16) | session u64 | sealed spellings`
//! - entity rename: `id (16) | session u64 | sealed spelling`
//! - entity merge: `survivor (16) | merged (16) | confidence f32 |
//!   grace seconds u64 | reason bytes`
//! - entity unmerge, entity tombstone: `id (16)`
//! - relation supersede: `old (16) | relation replacement`
//! - relation tombstone: `id (16)`
//!
//! A replacement is `id (16) | kind u8 | object | confidence f32 |
//! count u8 | count × memory (16, big-endian) | valid from | valid to |
//! extractor u32 | session u64 | schema version u32`. A relation replacement
//! is `id (16) | confidence f32 | count u8 | count × memory (16, big-endian) |
//! valid from | valid to | extractor u32 | session u64`. The old relation id
//! identifies the row whose ordered endpoints, polarity and modality the
//! owner carries into the replacement. Bytes are a u32 length and the bytes.
//! Integers are little-endian.
//!
//! Spellings are a subject's data: they are sealed under the edit subject's
//! data key, or under the space payload key when the edit names no subject,
//! bound to the generation and the request id. A sealed part is
//! `key u8 (0 subject, 1 space) | kek id u32 | nonce (12) | ciphertext bytes`
//! over `count u8 | count × spelling bytes | attributes (presence u8, bytes)`
//! for an update and `spelling bytes` for a rename.

use brain_core::truth::TrustTier;
use brain_core::{
    EntityId, ExtractorId, MemoryId, PredicateId, RelationId, SessionId, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectId, TombstoneReason,
};
use brain_crypto::SealedSecret;
use brain_metadata::space_edit::{
    EntityMergeTerms, EntitySpelling, EntitySpellings, RelationReplacement,
    RelationReplacementFields, Replacement, ReplacementFields, SpaceEdit, SpaceEditInvalid,
    SpaceEditKind, SpaceEditOp, SpaceEditOrigin,
};
use brain_metadata::statement::resolve::{tier_from_byte, tier_to_byte};
use brain_metadata::{MentionKeyError, RowAad, SubjectDataKeys};
use brain_storage::wal::payload::{
    ClaimWriter, SpaceClaimPayloadError, SpaceEditPayload, SpaceRequestPayloadError,
};
use brain_storage::SpaceIdentity;

const BODY_SCHEMA: u8 = 2;
const SPELLINGS_PURPOSE: &str = "brain:space-edit-spellings";
const SEALED_SUBJECT: u8 = 0;
const SEALED_SPACE: u8 = 1;

/// A `SpaceEdit` record body this shard cannot rebuild into an edit.
#[derive(Debug, thiserror::Error)]
pub enum EditRecordError {
    #[error("edit record body is truncated")]
    Truncated,
    #[error("edit record body schema {0} is unknown")]
    Schema(u8),
    #[error("edit record body has trailing bytes")]
    TrailingBytes,
    #[error("edit record presence byte {0} is neither 0 nor 1")]
    Presence(u8),
    #[error("edit record operation {0} is unknown")]
    Operation(u8),
    #[error("edit record tier {0} names no trust tier")]
    Tier(u8),
    #[error("edit record tombstone reason {0} is unknown")]
    Reason(u8),
    #[error("edit record object tag {0} is unknown")]
    ObjectTag(u8),
    #[error("edit record value tag {0} is unknown")]
    ValueTag(u8),
    #[error("edit record bool byte {0} is neither 0 nor 1")]
    Bool(u8),
    #[error("edit record text is not UTF-8")]
    Text,
    #[error("edit record time value is no stated time")]
    Time,
    #[error("edit record holds {0} items, more than one count byte names")]
    TooMany(usize),
    #[error("edit record sealed part names key {0}, neither subject nor space")]
    SealKey(u8),
    #[error("edit record sealed part: {0}")]
    Seal(MentionKeyError),
    #[error("edit record writer: {0}")]
    Writer(#[from] SpaceClaimPayloadError),
    #[error("edit record edit: {0}")]
    Invalid(#[from] SpaceEditInvalid),
    #[error("edit record envelope: {0}")]
    Payload(#[from] SpaceRequestPayloadError),
}

/// What a record says in the clear: its digest, its operation and the
/// subject its sealed part is sealed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditRecordHeader {
    pub request_digest: [u8; 32],
    pub kind: SpaceEditKind,
    pub subject: Option<SubjectId>,
}

/// The fields every record carries in the clear, before the op body.
struct Header {
    request_digest: [u8; 32],
    writer: ClaimWriter,
    subject: Option<SubjectId>,
    kind: SpaceEditKind,
}

/// The clear part of `record`, read without opening anything it seals.
pub fn edit_record_header(record: &SpaceEditPayload) -> Result<EditRecordHeader, EditRecordError> {
    let header = Reader(record.body()).header()?;
    Ok(EditRecordHeader {
        request_digest: header.request_digest,
        kind: header.kind,
        subject: header.subject,
    })
}

/// The edit `record` carries: its generation, local namespace, request id
/// and staging time from the envelope, the rest from its body, its sealed
/// part opened under `keys`.
pub fn edit_of_record(
    record: &SpaceEditPayload,
    keys: &dyn SubjectDataKeys,
) -> Result<SpaceEdit, EditRecordError> {
    let mut body = Reader(record.body());
    let header = body.header()?;
    let unseal = |body: &mut Reader<'_>| {
        let aad = spellings_aad(record.identity(), record.request_id());
        body.sealed(keys, header.subject, &aad)
    };
    let op = match header.kind {
        SpaceEditKind::Supersede => SpaceEditOp::Supersede {
            old: body.statement()?,
            new: body.replacement()?,
        },
        SpaceEditKind::Tombstone => SpaceEditOp::Tombstone {
            id: body.statement()?,
            reason: {
                let byte = body.u8()?;
                TombstoneReason::from_u8(byte).ok_or(EditRecordError::Reason(byte))?
            },
        },
        SpaceEditKind::Retract => SpaceEditOp::Retract {
            id: body.statement()?,
        },
        SpaceEditKind::Void => SpaceEditOp::Void {
            id: body.statement()?,
            caused_end_unix_nanos: body.optional_u64()?,
            displaced: {
                let count = usize::from(body.u8()?);
                (0..count)
                    .map(|_| body.statement())
                    .collect::<Result<_, _>>()?
            },
        },
        SpaceEditKind::ResolveConflict => SpaceEditOp::ResolveConflict {
            subject: body.entity()?,
            predicate: PredicateId::from(body.u32()?),
            survivor: body.statement()?,
        },
        SpaceEditKind::Retier => SpaceEditOp::Retier {
            id: body.statement()?,
            new_tier: body.tier()?,
        },
        SpaceEditKind::EntityUpdate => {
            let id = body.entity()?;
            let session = SessionId::from(body.u64()?);
            let plain = unseal(&mut body)?;
            let mut plain = Reader(&plain);
            let count = usize::from(plain.u8()?);
            let spellings = (0..count)
                .map(|_| Ok(EntitySpelling::new(plain.text()?)?))
                .collect::<Result<_, EditRecordError>>()?;
            let attributes = if plain.present()? {
                Some(plain.bytes()?)
            } else {
                None
            };
            plain.finish()?;
            SpaceEditOp::EntityUpdate {
                id,
                session,
                spellings: EntitySpellings::new(spellings, attributes)?,
            }
        }
        SpaceEditKind::EntityRename => {
            let id = body.entity()?;
            let session = SessionId::from(body.u64()?);
            let plain = unseal(&mut body)?;
            let mut plain = Reader(&plain);
            let spelling = EntitySpelling::new(plain.text()?)?;
            plain.finish()?;
            SpaceEditOp::EntityRename {
                id,
                session,
                spelling,
            }
        }
        SpaceEditKind::EntityMerge => SpaceEditOp::EntityMerge {
            survivor: body.entity()?,
            merged: body.entity()?,
            terms: {
                let confidence = f32::from_le_bytes(body.array()?);
                let grace_seconds = body.u64()?;
                EntityMergeTerms::new(confidence, body.text()?, grace_seconds)?
            },
        },
        SpaceEditKind::EntityUnmerge => SpaceEditOp::EntityUnmerge {
            merged: body.entity()?,
        },
        SpaceEditKind::EntityTombstone => SpaceEditOp::EntityTombstone { id: body.entity()? },
        SpaceEditKind::RelationSupersede => SpaceEditOp::RelationSupersede {
            old: body.relation()?,
            new: body.relation_replacement()?,
        },
        SpaceEditKind::RelationTombstone => SpaceEditOp::RelationTombstone {
            id: body.relation()?,
        },
    };
    body.finish()?;
    let origin = SpaceEditOrigin {
        identity: record.identity(),
        namespace: record.local_namespace(),
        request_id: record.request_id(),
        request_digest: header.request_digest,
        at_unix_nanos: record.at_unix_nanos(),
        writer: header.writer,
        subject: header.subject,
    };
    Ok(SpaceEdit::new(origin, op)?)
}

/// The `SpaceEdit` record that carries `edit`, its spellings sealed under
/// `keys`.
pub fn edit_record(
    edit: &SpaceEdit,
    keys: &dyn SubjectDataKeys,
) -> Result<SpaceEditPayload, EditRecordError> {
    let origin = edit.origin();
    let mut out = vec![BODY_SCHEMA];
    out.extend_from_slice(&origin.request_digest);
    let writer = origin.writer;
    out.push(tier_to_byte(writer.tier()));
    out.extend_from_slice(&writer.key_id().to_le_bytes());
    out.extend_from_slice(&writer.source_group_id().to_le_bytes());
    put_optional_id(&mut out, writer.acts_as());
    put_optional_id(&mut out, writer.asserted_by());
    put_optional_id(&mut out, origin.subject.map(SubjectId::to_bytes));
    let op = edit.op();
    out.push(op.kind().as_u8());
    let seal = |out: &mut Vec<u8>, plain: &[u8]| {
        let aad = spellings_aad(origin.identity, origin.request_id);
        put_sealed(out, keys, origin.subject, &aad, plain)
    };
    match op {
        SpaceEditOp::Supersede { old, new } => {
            out.extend_from_slice(&old.to_bytes());
            put_replacement(&mut out, new)?;
        }
        SpaceEditOp::Tombstone { id, reason } => {
            out.extend_from_slice(&id.to_bytes());
            out.push(reason.as_u8());
        }
        SpaceEditOp::Retract { id } => out.extend_from_slice(&id.to_bytes()),
        SpaceEditOp::Void {
            id,
            caused_end_unix_nanos,
            displaced,
        } => {
            out.extend_from_slice(&id.to_bytes());
            put_optional_u64(&mut out, *caused_end_unix_nanos);
            out.push(count_byte(displaced.len())?);
            for restored in displaced {
                out.extend_from_slice(&restored.to_bytes());
            }
        }
        SpaceEditOp::ResolveConflict {
            subject,
            predicate,
            survivor,
        } => {
            out.extend_from_slice(&subject.to_bytes());
            out.extend_from_slice(&predicate.raw().to_le_bytes());
            out.extend_from_slice(&survivor.to_bytes());
        }
        SpaceEditOp::Retier { id, new_tier } => {
            out.extend_from_slice(&id.to_bytes());
            out.push(tier_to_byte(*new_tier));
        }
        SpaceEditOp::EntityUpdate {
            id,
            session,
            spellings,
        } => {
            out.extend_from_slice(&id.to_bytes());
            out.extend_from_slice(&session.raw().to_le_bytes());
            let mut plain = zeroize::Zeroizing::new(Vec::new());
            plain.push(count_byte(spellings.spellings().len())?);
            for spelling in spellings.spellings() {
                put_bytes(&mut plain, spelling.as_str().as_bytes());
            }
            plain.push(u8::from(spellings.attributes().is_some()));
            if let Some(attributes) = spellings.attributes() {
                put_bytes(&mut plain, attributes);
            }
            seal(&mut out, &plain)?;
        }
        SpaceEditOp::EntityRename {
            id,
            session,
            spelling,
        } => {
            out.extend_from_slice(&id.to_bytes());
            out.extend_from_slice(&session.raw().to_le_bytes());
            let mut plain = zeroize::Zeroizing::new(Vec::new());
            put_bytes(&mut plain, spelling.as_str().as_bytes());
            seal(&mut out, &plain)?;
        }
        SpaceEditOp::EntityMerge {
            survivor,
            merged,
            terms,
        } => {
            out.extend_from_slice(&survivor.to_bytes());
            out.extend_from_slice(&merged.to_bytes());
            out.extend_from_slice(&terms.confidence().to_le_bytes());
            out.extend_from_slice(&terms.grace_seconds().to_le_bytes());
            put_bytes(&mut out, terms.reason().as_bytes());
        }
        SpaceEditOp::EntityUnmerge { merged: id } | SpaceEditOp::EntityTombstone { id } => {
            out.extend_from_slice(&id.to_bytes());
        }
        SpaceEditOp::RelationSupersede { old, new } => {
            out.extend_from_slice(&old.to_bytes());
            put_relation_replacement(&mut out, new)?;
        }
        SpaceEditOp::RelationTombstone { id } => out.extend_from_slice(&id.to_bytes()),
    }
    Ok(SpaceEditPayload::new(
        origin.identity,
        origin.namespace,
        origin.request_id,
        origin.at_unix_nanos,
        out,
    )?)
}

/// Binds a sealed part to its generation and request, so it opens only in
/// the record it was sealed for.
fn spellings_aad(identity: SpaceIdentity, request_id: brain_core::RequestId) -> RowAad {
    let row = format!(
        "space-edit/{}/{}/{}",
        identity.space().0,
        identity.generation(),
        request_id.0.simple()
    );
    RowAad::new(identity.namespace().to_string(), row, SPELLINGS_PURPOSE)
}

fn put_sealed(
    out: &mut Vec<u8>,
    keys: &dyn SubjectDataKeys,
    subject: Option<SubjectId>,
    aad: &RowAad,
    plain: &[u8],
) -> Result<(), EditRecordError> {
    let (tag, sealed) = match subject {
        Some(subject) => (
            SEALED_SUBJECT,
            keys.seal_subject_payload(subject, aad, plain),
        ),
        None => (SEALED_SPACE, keys.seal_space_payload(aad, plain)),
    };
    let sealed = sealed.map_err(EditRecordError::Seal)?;
    out.push(tag);
    out.extend_from_slice(&sealed.kek_id.to_le_bytes());
    out.extend_from_slice(&sealed.nonce);
    put_bytes(out, &sealed.ciphertext);
    Ok(())
}

fn put_replacement(out: &mut Vec<u8>, new: &Replacement) -> Result<(), EditRecordError> {
    let fields = new.fields();
    out.extend_from_slice(&fields.statement_id.to_bytes());
    out.push(fields.kind.as_u8());
    put_object(out, &fields.object);
    out.extend_from_slice(&fields.confidence.to_le_bytes());
    put_memories(out, &fields.evidence)?;
    put_optional_u64(out, fields.valid_from_unix_nanos);
    put_optional_u64(out, fields.valid_to_unix_nanos);
    out.extend_from_slice(&fields.extractor_id.raw().to_le_bytes());
    out.extend_from_slice(&fields.session_id.raw().to_le_bytes());
    out.extend_from_slice(&fields.schema_version.to_le_bytes());
    Ok(())
}

fn put_relation_replacement(
    out: &mut Vec<u8>,
    new: &RelationReplacement,
) -> Result<(), EditRecordError> {
    let fields = new.fields();
    out.extend_from_slice(&fields.relation_id.to_bytes());
    out.extend_from_slice(&fields.confidence.to_le_bytes());
    put_memories(out, &fields.evidence)?;
    put_optional_u64(out, fields.valid_from_unix_nanos);
    put_optional_u64(out, fields.valid_to_unix_nanos);
    out.extend_from_slice(&fields.extractor_id.raw().to_le_bytes());
    out.extend_from_slice(&fields.session_id.raw().to_le_bytes());
    Ok(())
}

fn put_memories(out: &mut Vec<u8>, memories: &[MemoryId]) -> Result<(), EditRecordError> {
    out.push(count_byte(memories.len())?);
    for memory in memories {
        out.extend_from_slice(&memory.to_be_bytes());
    }
    Ok(())
}

fn put_object(out: &mut Vec<u8>, object: &StatementObject) {
    match object {
        StatementObject::Entity(id) => {
            out.push(0);
            out.extend_from_slice(&id.to_bytes());
        }
        StatementObject::Value(value) => {
            out.push(1);
            match value {
                StatementValue::Text(text) => {
                    out.push(0);
                    put_bytes(out, text.as_bytes());
                }
                StatementValue::Integer(n) => {
                    out.push(1);
                    out.extend_from_slice(&n.to_le_bytes());
                }
                StatementValue::Float(x) => {
                    out.push(2);
                    out.extend_from_slice(&x.to_le_bytes());
                }
                StatementValue::Bool(b) => {
                    out.push(3);
                    out.push(u8::from(*b));
                }
                StatementValue::UnixNanos(t) => {
                    out.push(4);
                    out.extend_from_slice(&t.to_le_bytes());
                }
                StatementValue::Blob(bytes) => {
                    out.push(5);
                    put_bytes(out, bytes);
                }
                StatementValue::Time(time) => {
                    out.push(6);
                    put_bytes(out, time.as_str().as_bytes());
                }
            }
        }
        StatementObject::Memory(id) => {
            out.push(2);
            out.extend_from_slice(&id.to_be_bytes());
        }
        StatementObject::Statement(id) => {
            out.push(3);
            out.extend_from_slice(&id.to_bytes());
        }
    }
}

/// Bytes are bounded by the record's body cap, which the payload enforces.
fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn put_optional_id(out: &mut Vec<u8>, id: Option<[u8; 16]>) {
    out.push(u8::from(id.is_some()));
    if let Some(id) = id {
        out.extend_from_slice(&id);
    }
}

fn put_optional_u64(out: &mut Vec<u8>, value: Option<u64>) {
    out.push(u8::from(value.is_some()));
    if let Some(value) = value {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn count_byte(len: usize) -> Result<u8, EditRecordError> {
    u8::try_from(len).map_err(|_| EditRecordError::TooMany(len))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], EditRecordError> {
        if self.0.len() < len {
            return Err(EditRecordError::Truncated);
        }
        let (head, rest) = self.0.split_at(len);
        self.0 = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], EditRecordError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, EditRecordError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, EditRecordError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, EditRecordError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn a16(&mut self) -> Result<[u8; 16], EditRecordError> {
        self.array()
    }

    fn a32(&mut self) -> Result<[u8; 32], EditRecordError> {
        self.array()
    }

    fn statement(&mut self) -> Result<StatementId, EditRecordError> {
        Ok(StatementId::from_bytes(self.a16()?))
    }

    fn entity(&mut self) -> Result<EntityId, EditRecordError> {
        Ok(EntityId::from_bytes(self.a16()?))
    }

    fn relation(&mut self) -> Result<RelationId, EditRecordError> {
        Ok(RelationId::from_bytes(self.a16()?))
    }

    fn finish(&self) -> Result<(), EditRecordError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(EditRecordError::TrailingBytes)
        }
    }

    fn header(&mut self) -> Result<Header, EditRecordError> {
        let schema = self.u8()?;
        if schema != BODY_SCHEMA {
            return Err(EditRecordError::Schema(schema));
        }
        let request_digest = self.a32()?;
        let writer = ClaimWriter::new(
            self.u8()?,
            self.u64()?,
            self.u64()?,
            self.optional_id()?,
            self.optional_id()?,
        )?;
        let subject = self.optional_id()?.map(SubjectId::from_bytes);
        let operation = self.u8()?;
        let kind =
            SpaceEditKind::from_u8(operation).ok_or(EditRecordError::Operation(operation))?;
        Ok(Header {
            request_digest,
            writer,
            subject,
            kind,
        })
    }

    /// Opens a sealed part under `subject`'s key, or the space payload key
    /// when the record names no subject; a part sealed under the other key
    /// does not open.
    fn sealed(
        &mut self,
        keys: &dyn SubjectDataKeys,
        subject: Option<SubjectId>,
        aad: &RowAad,
    ) -> Result<zeroize::Zeroizing<Vec<u8>>, EditRecordError> {
        let tag = self.u8()?;
        let sealed = SealedSecret {
            kek_id: self.u32()?,
            nonce: self.array()?,
            ciphertext: self.bytes()?,
        };
        match (tag, subject) {
            (SEALED_SUBJECT, Some(subject)) => keys.open_subject_payload(subject, aad, &sealed),
            (SEALED_SPACE, None) => keys.open_space_payload(aad, &sealed),
            (SEALED_SUBJECT | SEALED_SPACE, _) => Err(MentionKeyError::VariantMismatch),
            (other, _) => return Err(EditRecordError::SealKey(other)),
        }
        .map_err(EditRecordError::Seal)
    }

    fn text(&mut self) -> Result<String, EditRecordError> {
        String::from_utf8(self.bytes()?).map_err(|_| EditRecordError::Text)
    }

    fn memories(&mut self) -> Result<Vec<MemoryId>, EditRecordError> {
        let count = usize::from(self.u8()?);
        (0..count)
            .map(|_| Ok(MemoryId::from_be_bytes(self.a16()?)))
            .collect()
    }

    fn present(&mut self) -> Result<bool, EditRecordError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(EditRecordError::Presence(other)),
        }
    }

    fn optional_id(&mut self) -> Result<Option<[u8; 16]>, EditRecordError> {
        Ok(if self.present()? {
            Some(self.a16()?)
        } else {
            None
        })
    }

    fn optional_u64(&mut self) -> Result<Option<u64>, EditRecordError> {
        Ok(if self.present()? {
            Some(self.u64()?)
        } else {
            None
        })
    }

    fn tier(&mut self) -> Result<TrustTier, EditRecordError> {
        let byte = self.u8()?;
        tier_from_byte(byte).ok_or(EditRecordError::Tier(byte))
    }

    fn bytes(&mut self) -> Result<Vec<u8>, EditRecordError> {
        let len = self.u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn object(&mut self) -> Result<StatementObject, EditRecordError> {
        Ok(match self.u8()? {
            0 => StatementObject::Entity(EntityId::from_bytes(self.a16()?)),
            1 => StatementObject::Value(match self.u8()? {
                0 => StatementValue::Text(self.text()?),
                1 => StatementValue::Integer(i64::from_le_bytes(self.array()?)),
                2 => StatementValue::Float(f64::from_le_bytes(self.array()?)),
                3 => StatementValue::Bool(match self.u8()? {
                    0 => false,
                    1 => true,
                    other => return Err(EditRecordError::Bool(other)),
                }),
                4 => StatementValue::UnixNanos(self.u64()?),
                5 => StatementValue::Blob(self.bytes()?),
                6 => StatementValue::Time(
                    brain_core::StatedTime::parse(&self.text()?).ok_or(EditRecordError::Time)?,
                ),
                other => return Err(EditRecordError::ValueTag(other)),
            }),
            2 => StatementObject::Memory(MemoryId::from_be_bytes(self.a16()?)),
            3 => StatementObject::Statement(self.statement()?),
            other => return Err(EditRecordError::ObjectTag(other)),
        })
    }

    fn replacement(&mut self) -> Result<Replacement, EditRecordError> {
        let statement_id = self.statement()?;
        let kind = StatementKind::from_u8(self.u8()?);
        let object = self.object()?;
        let confidence = f32::from_le_bytes(self.array()?);
        let evidence = self.memories()?;
        Ok(Replacement::new(ReplacementFields {
            statement_id,
            kind,
            object,
            confidence,
            evidence,
            valid_from_unix_nanos: self.optional_u64()?,
            valid_to_unix_nanos: self.optional_u64()?,
            extractor_id: ExtractorId::from(self.u32()?),
            session_id: SessionId::from(self.u64()?),
            schema_version: self.u32()?,
        })?)
    }

    fn relation_replacement(&mut self) -> Result<RelationReplacement, EditRecordError> {
        Ok(RelationReplacement::new(RelationReplacementFields {
            relation_id: self.relation()?,
            confidence: f32::from_le_bytes(self.array()?),
            evidence: self.memories()?,
            valid_from_unix_nanos: self.optional_u64()?,
            valid_to_unix_nanos: self.optional_u64()?,
            extractor_id: ExtractorId::from(self.u32()?),
            session_id: SessionId::from(self.u64()?),
        })?)
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{NamespaceId, RequestId, SpaceId};
    use brain_metadata::space_edit::MERGE_GRACE_MAX_SECONDS;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_storage::NamespaceUuid;

    use super::*;

    const NAMESPACE: u32 = 7;

    fn origin(subject: Option<SubjectId>) -> SpaceEditOrigin {
        SpaceEditOrigin {
            identity: SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId(uuid::Uuid::from_bytes([0x5A; 16])),
                uuid::Uuid::now_v7(),
            )
            .unwrap(),
            namespace: NamespaceId::from(NAMESPACE),
            request_id: RequestId::from([1; 16]),
            request_digest: [9; 32],
            at_unix_nanos: 1_700_000_000_000_000_000,
            writer: ClaimWriter::new(2, 11, 12, Some([13; 16]), Some([14; 16])).unwrap(),
            subject,
        }
    }

    fn id(byte: u8) -> StatementId {
        StatementId::from_bytes([byte; 16])
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn replacement(object: StatementObject, valid_to: Option<u64>) -> Replacement {
        Replacement::new(ReplacementFields {
            statement_id: id(0x20),
            kind: StatementKind::Attribute,
            object,
            confidence: 0.75,
            evidence: vec![
                MemoryId::pack(NAMESPACE, 1, 1),
                MemoryId::pack(NAMESPACE, 2, 1),
            ],
            valid_from_unix_nanos: Some(5),
            valid_to_unix_nanos: valid_to,
            extractor_id: ExtractorId::from(3),
            session_id: SessionId::from(4),
            schema_version: 2,
        })
        .unwrap()
    }

    fn spellings(names: &[&str], attributes: Option<Vec<u8>>) -> EntitySpellings {
        EntitySpellings::new(
            names
                .iter()
                .map(|name| EntitySpelling::new(*name).unwrap())
                .collect(),
            attributes,
        )
        .unwrap()
    }

    fn update() -> SpaceEditOp {
        SpaceEditOp::EntityUpdate {
            id: entity(0x50),
            session: SessionId::from(6),
            spellings: spellings(&["Ada", "Countess Lovelace"], Some(vec![1, 2, 3])),
        }
    }

    /// Every operation, with every object shape.
    fn carried() -> Vec<SpaceEditOp> {
        let objects = [
            StatementObject::Entity(EntityId::from_bytes([0x30; 16])),
            StatementObject::Value(StatementValue::Text("green tea".into())),
            StatementObject::Value(StatementValue::Integer(-3)),
            StatementObject::Value(StatementValue::Float(2.5)),
            StatementObject::Value(StatementValue::Bool(true)),
            StatementObject::Value(StatementValue::UnixNanos(17)),
            StatementObject::Value(StatementValue::Blob(vec![0, 1, 2])),
            StatementObject::Value(StatementValue::Time(
                brain_core::StatedTime::parse("T09:30").unwrap(),
            )),
            StatementObject::Memory(MemoryId::pack(NAMESPACE, 3, 1)),
            StatementObject::Statement(id(0x31)),
        ];
        let mut ops: Vec<SpaceEditOp> = objects
            .into_iter()
            .map(|object| SpaceEditOp::Supersede {
                old: id(0x10),
                new: replacement(object, Some(9)),
            })
            .collect();
        ops.extend([
            SpaceEditOp::Supersede {
                old: id(0x10),
                new: replacement(StatementObject::Value(StatementValue::Bool(false)), None),
            },
            SpaceEditOp::Tombstone {
                id: id(0x11),
                reason: TombstoneReason::UserRequest,
            },
            SpaceEditOp::Retract { id: id(0x12) },
            SpaceEditOp::Void {
                id: id(0x13),
                caused_end_unix_nanos: Some(44),
                displaced: vec![id(0x14), id(0x15)],
            },
            SpaceEditOp::Void {
                id: id(0x13),
                caused_end_unix_nanos: None,
                displaced: Vec::new(),
            },
            SpaceEditOp::ResolveConflict {
                subject: EntityId::from_bytes([0x16; 16]),
                predicate: PredicateId::from(77),
                survivor: id(0x17),
            },
            SpaceEditOp::Retier {
                id: id(0x18),
                new_tier: TrustTier::Observed,
            },
            update(),
            SpaceEditOp::EntityUpdate {
                id: entity(0x50),
                session: SessionId::DEFAULT,
                spellings: spellings(&["Ada"], None),
            },
            SpaceEditOp::EntityRename {
                id: entity(0x51),
                session: SessionId::from(6),
                spelling: EntitySpelling::new("Ada Lovelace").unwrap(),
            },
            SpaceEditOp::EntityMerge {
                survivor: entity(0x52),
                merged: entity(0x53),
                terms: EntityMergeTerms::new(0.9, "same person", MERGE_GRACE_MAX_SECONDS).unwrap(),
            },
            SpaceEditOp::EntityUnmerge {
                merged: entity(0x53),
            },
            SpaceEditOp::EntityTombstone { id: entity(0x54) },
            SpaceEditOp::RelationSupersede {
                old: RelationId::from_bytes([0x60; 16]),
                new: RelationReplacement::new(RelationReplacementFields {
                    relation_id: RelationId::from_bytes([0x61; 16]),
                    confidence: 0.6,
                    evidence: vec![MemoryId::pack(NAMESPACE, 4, 1)],
                    valid_from_unix_nanos: Some(5),
                    valid_to_unix_nanos: None,
                    extractor_id: ExtractorId::from(3),
                    session_id: SessionId::from(4),
                })
                .unwrap(),
            },
            SpaceEditOp::RelationTombstone {
                id: RelationId::from_bytes([0x62; 16]),
            },
        ]);
        ops
    }

    #[test]
    fn edit_record_body_rebuilds_the_staged_edit() {
        let keys = fixture_entity_keys();
        for subject in [None, Some(FIXTURE_SUBJECT)] {
            for op in carried() {
                let kind = op.kind();
                let edit = SpaceEdit::new(origin(subject), op).unwrap();
                let record = edit_record(&edit, &keys).unwrap();
                let decoded = SpaceEditPayload::decode(&record.encode()).unwrap();
                assert_eq!(edit_of_record(&decoded, &keys).unwrap(), edit);
                assert_eq!(
                    edit_record_header(&decoded).unwrap(),
                    EditRecordHeader {
                        request_digest: [9; 32],
                        kind,
                        subject,
                    }
                );
            }
        }
    }

    /// Spellings are never in the clear, and open only under the key and
    /// in the record they were sealed for.
    #[test]
    fn edit_record_seals_spellings_to_their_subject_and_request() {
        let keys = fixture_entity_keys();
        let edit = SpaceEdit::new(origin(Some(FIXTURE_SUBJECT)), update()).unwrap();
        let record = edit_record(&edit, &keys).unwrap();
        let body = record.body();
        for spelling in [&b"Countess Lovelace"[..], &b"Ada"[..], &[1, 2, 3][..]] {
            assert!(
                !body
                    .windows(spelling.len())
                    .any(|window| window == spelling),
                "the spelling {spelling:?} is sealed"
            );
        }

        let moved = SpaceEditPayload::new(
            record.identity(),
            record.local_namespace(),
            RequestId::from([2; 16]),
            record.at_unix_nanos(),
            body.to_vec(),
        )
        .unwrap();
        assert!(matches!(
            edit_of_record(&moved, &keys),
            Err(EditRecordError::Seal(MentionKeyError::Unreadable))
        ));

        // The subject byte sits after the header and writer; with it absent
        // the body names no subject, and the subject-sealed part refuses.
        let subject_at = 1 + 32 + 1 + 8 + 8 + 17 + 17;
        let mut unattributed = body[..subject_at].to_vec();
        unattributed.push(0);
        unattributed.extend_from_slice(&body[subject_at + 17..]);
        let unattributed = SpaceEditPayload::new(
            record.identity(),
            record.local_namespace(),
            record.request_id(),
            record.at_unix_nanos(),
            unattributed,
        )
        .unwrap();
        assert_eq!(edit_record_header(&unattributed).unwrap().subject, None);
        assert!(matches!(
            edit_of_record(&unattributed, &keys),
            Err(EditRecordError::Seal(MentionKeyError::VariantMismatch))
        ));

        let mut erased = fixture_entity_keys();
        assert!(erased.destroy_subject(FIXTURE_SUBJECT));
        assert!(matches!(
            edit_of_record(&record, &erased),
            Err(EditRecordError::Seal(MentionKeyError::NoSubjectKey))
        ));
        assert_eq!(
            edit_record_header(&record).unwrap().subject,
            Some(FIXTURE_SUBJECT),
            "the header reads without a key"
        );
    }

    fn with_body(edit: &SpaceEdit, edit_body: impl FnOnce(&mut Vec<u8>)) -> SpaceEditPayload {
        let record = edit_record(edit, &fixture_entity_keys()).unwrap();
        let mut body = record.body().to_vec();
        edit_body(&mut body);
        SpaceEditPayload::new(
            record.identity(),
            record.local_namespace(),
            record.request_id(),
            record.at_unix_nanos(),
            body,
        )
        .unwrap()
    }

    #[test]
    fn edit_record_body_refuses_malformed_bytes() {
        let keys = fixture_entity_keys();
        let retract = SpaceEdit::new(origin(None), SpaceEditOp::Retract { id: id(0x12) }).unwrap();
        let schema = with_body(&retract, |body| body[0] = 1);
        assert!(matches!(
            edit_of_record(&schema, &keys),
            Err(EditRecordError::Schema(1))
        ));
        let truncated = with_body(&retract, |body| {
            body.pop();
        });
        assert!(matches!(
            edit_of_record(&truncated, &keys),
            Err(EditRecordError::Truncated)
        ));
        let trailing = with_body(&retract, |body| body.push(0));
        assert!(matches!(
            edit_of_record(&trailing, &keys),
            Err(EditRecordError::TrailingBytes)
        ));
        // The operation byte follows the header, writer and absent subject.
        let op_at = 1 + 32 + 1 + 8 + 8 + 17 + 17 + 1;
        let unknown = with_body(&retract, |body| body[op_at] = 0);
        assert!(matches!(
            edit_of_record(&unknown, &keys),
            Err(EditRecordError::Operation(0))
        ));
        assert!(matches!(
            edit_record_header(&unknown),
            Err(EditRecordError::Operation(0))
        ));
        let presence = with_body(&retract, |body| body[op_at - 1] = 2);
        assert!(matches!(
            edit_of_record(&presence, &keys),
            Err(EditRecordError::Presence(2))
        ));
        let nil = with_body(&retract, |body| body[op_at + 1..].fill(0));
        assert!(matches!(
            edit_of_record(&nil, &keys),
            Err(EditRecordError::Invalid(SpaceEditInvalid::NilStatement))
        ));

        let rename = SpaceEdit::new(
            origin(None),
            SpaceEditOp::EntityRename {
                id: entity(0x51),
                session: SessionId::DEFAULT,
                spelling: EntitySpelling::new("Ada").unwrap(),
            },
        )
        .unwrap();
        let seal_key = with_body(&rename, |body| body[op_at + 1 + 16 + 8] = 7);
        assert!(matches!(
            edit_of_record(&seal_key, &keys),
            Err(EditRecordError::SealKey(7))
        ));
    }
}
