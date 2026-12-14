//! Sealing for memory text, write-artifact bundles, and WAL embeddings.
//!
//! Text and artifacts persist as sealed row payloads. Embeddings use this seal
//! only in the WAL; their durable vectors live in sealed frames addressed by
//! metadata pointers. No per-memory vector payload is stored in redb.
//!
//! # Which key seals which row
//!
//! A row's **subject column** decides, and nothing else does.
//!
//! - A memory that names a subject (§3c: "a first-party write names
//!   itself") has all three payloads sealed under that subject's data key.
//!   Destroying the key makes them unreadable wherever their ciphertext
//!   exists — the live store, a snapshot, a backup — and the read refuses
//!   rather than returning less.
//! - A memory that names **no** subject — §3c's delegated write, a
//!   consolidated memory, a first-party key minted with no user identity —
//!   has them sealed under the **space-level payload key**, §3c's sibling of
//!   the subject data key in §9a's tree.
//!
//! # What the space-level key buys, and what it does not
//!
//! It buys **cover**. The key is wrapped under the space key, so a space
//! purge destroys it and every unattributed payload in the space becomes
//! unreadable with it — the same cover §6b's name tags have.
//!
//! It buys **no erasure**. No subject erasure reaches it, because §3c
//! refuses every candidate attribution for such a write — the delegating
//! credential, the knowledge-base subject, an all-zero id — on the grounds
//! that each would put content beyond the reach of *every* erasure. So this
//! class stays in **I4**'s not-reached column; what changed is its stated
//! cover, not its column. §3c's reason for closing the gap anyway is that
//! the delegated path is the **hosted** path, and leaving the paid surface's
//! memory text in plaintext while first-party writes are sealed is the one
//! asymmetry that section must not ship.
//!
//! # No fallback from a seal to plaintext
//!
//! Which variant a row may legally hold is a function of the memory row's
//! subject column, never of the stored bytes. A space-sealed payload on a
//! subject-named row is [`MemoryPayloadError::VariantMismatch`] — a refusal,
//! never a second way to read the row. Neither variant is plaintext: there is
//! no unsealed form left for a reader to fall back to.
//!
//! # The other direction is an erasure, and it is its own refusal
//!
//! A **subject-sealed payload on a row that names no subject** has exactly one
//! producer. `seal` keys off the column, so a subject-sealed payload is only
//! ever written to a row that named a subject at the time; the only transition
//! that leaves the pair mismatched is §9a phase 1 overwriting the row's
//! plaintext subject column. So the pair is the erasure's own residue, and it
//! answers [`MemoryPayloadError::SubjectUnnamed`] rather than
//! `VariantMismatch`: an operator reading "variant does not match" goes
//! looking for a tampered row, and §13a is explicit that a fault reporting
//! itself as a generic failure is worse than the fault. Both reach the tenant
//! as one authorisation-or-existence code (**I5**); only a log tells them
//! apart.
//!
//! # A write to an unnamed row is refused, not re-keyed
//!
//! The same pair is a hazard on the **write** side, and it is the reason the
//! keyed put does a point lookup it would otherwise not need. A payload write
//! to a row phase 1 unnamed finds no subject on the row, so `seal` would key
//! the new payload under the **space-level payload key** — a key no subject
//! erasure can ever name — and the row would be readable again under cover
//! that is not erasure. The guard refuses instead: a row holding a payload
//! sealed under a subject, and now naming none, takes no further payload of
//! that class.
//!
//! The guard is one-directional on purpose. A **space-sealed** payload on a
//! row that now names a subject is a legal reassignment: §3c's re-key puts the
//! payload under the destination subject's key in the same transaction as the
//! column write, so that write must be allowed to replace what is stored.

use std::borrow::Cow;

use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    Attachment, AudienceMember, CreatedAt, SegmentSource, Source, SourceContext,
    SourceContextError, SourceContextParts, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use brain_crypto::SealedSecret;
use redb::ReadableTable;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use super::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys, SubjectId};
use super::memory::MemoryMetadata;
use super::scope::RowScope;
use crate::row_aad::{push_hex, SPACE_KEYED};

/// The per-memory payload class authenticated by the seal.
///
/// Authenticated in the associated data, so a memory's text does not open as
/// its source context, artifacts or embedding. Each seal binds the payload class
/// and row ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPayloadClass {
    /// The memory's own UTF-8 text.
    Text,
    /// Provenance supplied alongside the memory text.
    SourceContext,
    /// The per-memory write-artifact bundle: analyzed terms, HyPE question
    /// text, and the extracted graph's node display names.
    Artifacts,
    /// The memory's embedding — `VECTOR_DIM` little-endian `f32`s. The
    /// little-endian run is the plaintext shape; the encode and decode live
    /// in `brain_ops::memory_artifact`, the only crate that knows the
    /// dimension.
    Vector,
}

impl MemoryPayloadClass {
    /// The row class the AEAD associated data carries.
    #[must_use]
    pub const fn purpose(self) -> &'static str {
        match self {
            Self::Text => "brain:memory-text",
            Self::SourceContext => "brain:memory-source-context",
            Self::Artifacts => "brain:memory-artifacts",
            Self::Vector => "brain:memory-vector",
        }
    }
}

/// What can go wrong reading or writing a per-memory payload.
///
/// Coarse at the surface, exactly as the mention path is: a caller learns
/// that the payload is unreadable, never why (**I5**). Operators get the
/// detail from logs.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum MemoryPayloadError {
    /// No memory row for this id in this scope, so there is no subject to
    /// pick a key by. Also what a read outside the caller's scope answers.
    #[error("no memory row in scope")]
    NoRow,

    /// The row names a subject whose data key is absent or destroyed.
    #[error("no data key for subject")]
    NoSubjectKey,

    /// The row names no subject, and the space-level payload key its
    /// payloads are under is absent, destroyed by a purge, or was never
    /// attached.
    ///
    /// A separate value from [`Self::NoSubjectKey`] for the operator, not
    /// for the tenant: both reach the wire as **I5**'s single
    /// authorisation-or-existence code, and only a log says which key was
    /// missing.
    #[error("no space-level payload key")]
    NoSpaceKey,

    /// The ciphertext did not open: a wrong key, a tampered row, or a seal
    /// made for another row, scope or payload class. One value for all
    /// three, because telling them apart answers questions about data the
    /// caller is not entitled to.
    #[error("payload did not open")]
    Unreadable,

    /// A space-sealed payload on a row that names a subject. Never repaired
    /// by reading the other way — a seal that could fall back to another key
    /// is not a seal.
    #[error("payload variant does not match the row's subject column")]
    VariantMismatch,

    /// The row holds a payload sealed under a subject and the row now names
    /// none: §9a phase 1 overwrote its plaintext subject column, and the
    /// ciphertext stays as a payload under a destroyed key.
    ///
    /// On a **read** this is the guarantee holding, not a fault: the payload
    /// is unreadable and the read refuses rather than returning nothing
    /// stored. On a **write** it is a refusal that matters more: sealing the
    /// new bytes under the space-level payload key would put an erased
    /// subject's content back under a key no erasure reaches.
    ///
    /// Separate from [`Self::VariantMismatch`] for the operator and not for
    /// the tenant: both reach the wire as **I5**'s single
    /// authorisation-or-existence code, and only a log says which happened.
    #[error("payload is sealed under a subject the row no longer names")]
    SubjectUnnamed,

    /// The segment was absent and a subsequent snapshot still points to it.
    #[error("memory {memory_id:?} has a vector pointer to absent segment {segment}")]
    AbsentVectorSegment { memory_id: MemoryId, segment: u64 },

    /// Reclamation kept moving the vector through the read's retry budget.
    #[error("memory {memory_id:?} moved during every vector read attempt")]
    VectorRelocationLimit { memory_id: MemoryId },

    /// redb failed.
    #[error("storage: {0}")]
    Storage(String),
}

impl From<MentionKeyError> for MemoryPayloadError {
    fn from(e: MentionKeyError) -> Self {
        match e {
            MentionKeyError::NoSubjectKey => Self::NoSubjectKey,
            MentionKeyError::NoSpaceKey => Self::NoSpaceKey,
            _ => Self::Unreadable,
        }
    }
}

/// One memory's payload as it is stored.
///
/// Two variants for two **keys**, not two formats of one class. Which one a
/// row may hold is a function of the memory row's subject column, so a
/// reader never chooses between them and a tampered row cannot be read as
/// the other. Neither is plaintext.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub enum MemoryPayload {
    /// Sealed under the row's subject data key and bound to the
    /// scope-qualified row id. Reached by that subject's erasure.
    Subject(SealedSecret),
    /// Sealed under the **space-level payload key** (§3c), because the
    /// memory names no contributing end user and §3c refuses every
    /// candidate attribution for one.
    ///
    /// Cover, not erasure: a space purge destroys the space key this one is
    /// wrapped under, and no subject erasure reaches it. Registered in
    /// **I4**'s not-reached column with exactly that cover.
    Space(SealedSecret),
}

crate::impl_redb_rkyv_value!(MemoryPayload, "brain_metadata::MemoryPayload");

/// Everything a seal or an open needs off the memory row: the scope, the
/// subject whose key it is under, and the row id it is bound to.
///
/// Read from the memory row rather than supplied, because the row is the one
/// place that states whose content this is. A reader that passed its own
/// subject would be choosing the key it wants rather than the key the row
/// names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryKeying {
    scope: RowScope,
    memory: MemoryId,
    subject: Option<SubjectId>,
}

impl MemoryKeying {
    /// The keying a memory row implies.
    ///
    /// # Errors
    /// [`MemoryPayloadError::NoRow`] when the row belongs to another scope —
    /// a cross-scope read is the same refusal as a missing row (**I5**).
    pub fn of_row(scope: RowScope, row: &MemoryMetadata) -> Result<Self, MemoryPayloadError> {
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(MemoryPayloadError::NoRow);
        }
        Ok(Self {
            scope,
            memory: row.memory_id(),
            subject: row.subject(),
        })
    }

    /// The subject whose data key this memory's payloads are under, or `None`
    /// for an unattributed memory.
    #[must_use]
    pub const fn subject(&self) -> Option<SubjectId> {
        self.subject
    }

    /// The scope-qualified row id the associated data binds: the space, the
    /// memory and the key the payload is under. A payload relocated to
    /// another memory, another subject or another space fails to open rather
    /// than decrypting as that row's content.
    ///
    /// The third component is the subject's own id, or [`SPACE_KEYED`] for a
    /// row that names none. That literal is not 32 hex digits, so no subject
    /// renders to it: a space-sealed payload cannot be presented as some
    /// subject's, and a reassignment that moved only the column leaves a
    /// payload that opens under neither key.
    ///
    /// The timestamps are deliberately absent. They add no binding the triple
    /// does not already give — a `MemoryId` carries its slot version — and a
    /// row whose timestamp is later rewritten would stop opening.
    fn aad(&self, class: MemoryPayloadClass) -> RowAad {
        let mut row = String::with_capacity(104);
        push_hex(&mut row, &self.scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &self.memory.to_be_bytes());
        row.push(':');
        match self.subject {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        RowAad::new(self.scope.namespace_id.to_string(), row, class.purpose())
    }
}

/// Seal `plaintext` as this memory's payload of `class`, under whichever key
/// the row's subject column names.
///
/// `keys` stays an `Option` because a store may be opened before anyone
/// attaches key material. There is no longer a payload class that needs none:
/// a store handed `None` writes nothing, which is the state to be in rather
/// than one to discover later.
///
/// # Errors
/// [`MemoryPayloadError::NoSubjectKey`] when the row names a subject whose
/// key is absent, destroyed, or whose source was never attached;
/// [`MemoryPayloadError::NoSpaceKey`] when it names none and the space-level
/// payload key is absent, purged or unattached. A write that cannot seal is
/// refused, never silently downgraded to plaintext: §9a refuses an erasure it
/// cannot honour, and the write side of that rule is the same.
pub fn seal(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    class: MemoryPayloadClass,
    plaintext: &[u8],
) -> Result<MemoryPayload, MemoryPayloadError> {
    let aad = keying.aad(class);
    match keying.subject {
        Some(subject) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSubjectKey)?;
            Ok(MemoryPayload::Subject(
                keys.seal_subject_payload(subject, &aad, plaintext)?,
            ))
        }
        None => {
            let keys = keys.ok_or(MemoryPayloadError::NoSpaceKey)?;
            Ok(MemoryPayload::Space(
                keys.seal_space_payload(&aad, plaintext)?,
            ))
        }
    }
}

/// Open this memory's stored payload of `class`.
///
/// # Errors
/// [`MemoryPayloadError::NoSubjectKey`] once the subject's key is destroyed —
/// which is the guarantee: the text, the bundle and the embedding of an
/// erased subject's memory are unreadable together.
/// [`MemoryPayloadError::NoSpaceKey`] once a purge destroyed the space key —
/// which is the only cover an unattributed payload has.
/// [`MemoryPayloadError::Unreadable`] for a wrong key, a tampered row or a
/// payload bound to another row, scope or class.
/// [`MemoryPayloadError::VariantMismatch`] when a space-sealed payload sits
/// on a row that names a subject.
/// [`MemoryPayloadError::SubjectUnnamed`] when a subject-sealed payload sits
/// on a row phase 1 unnamed — the guarantee holding, and a refusal rather
/// than an empty read.
pub fn open(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    class: MemoryPayloadClass,
    stored: &MemoryPayload,
) -> Result<Zeroizing<Vec<u8>>, MemoryPayloadError> {
    // A store with no key source is in the same position as one whose key was
    // destroyed: the payload is unreadable, and the caller learns that and
    // not why (**I5**).
    match (keying.subject, stored) {
        (Some(subject), MemoryPayload::Subject(sealed)) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSubjectKey)?;
            let aad = keying.aad(class);
            Ok(keys.open_subject_payload(subject, &aad, sealed)?)
        }
        (None, MemoryPayload::Space(sealed)) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSpaceKey)?;
            let aad = keying.aad(class);
            Ok(keys.open_space_payload(&aad, sealed)?)
        }
        // Phase 1 unnamed the row and left the ciphertext. The payload is
        // under a destroyed key, so the read refuses rather than reporting
        // nothing stored.
        (None, MemoryPayload::Subject(_)) => Err(MemoryPayloadError::SubjectUnnamed),
        (Some(_), MemoryPayload::Space(_)) => Err(MemoryPayloadError::VariantMismatch),
    }
}

/// Seal the source-supplied provenance under the memory's payload key.
pub fn seal_source_context(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    source: &SourceContext,
) -> Result<MemoryPayload, MemoryPayloadError> {
    let plaintext = Zeroizing::new(
        serde_json::to_vec(&SourceContextRecord::from(source))
            .map_err(|_| MemoryPayloadError::Unreadable)?,
    );
    seal(keys, keying, MemoryPayloadClass::SourceContext, &plaintext)
}

/// Open the provenance and validate its segment citations against the memory text.
pub fn open_source_context(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    stored: &MemoryPayload,
    text: &str,
) -> Result<SourceContext, MemoryPayloadError> {
    let plaintext = open(keys, keying, MemoryPayloadClass::SourceContext, stored)?;
    let record: SourceContextRecord<'_> =
        serde_json::from_slice(&plaintext).map_err(|_| MemoryPayloadError::Unreadable)?;
    record
        .into_context(text)
        .map_err(|_| MemoryPayloadError::Unreadable)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceContextRecord<'a> {
    created_at: Option<CreatedAtRecord<'a>>,
    creator: Option<Cow<'a, SourceIdentity>>,
    submitter: Option<Cow<'a, SourceIdentity>>,
    audience: Vec<AudienceRecord<'a>>,
    source: Option<SourceRecord<'a>>,
    attachments: Vec<AttachmentRecord<'a>>,
    lang: Option<Cow<'a, str>>,
    region: Option<Cow<'a, str>>,
    segments: Vec<SegmentRecord<'a>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AudienceRecord<'a> {
    agent: Cow<'a, SourceIdentity>,
    primary: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceRecord<'a> {
    id: Option<Cow<'a, str>>,
    title: Option<Cow<'a, str>>,
    part_of: Option<Cow<'a, str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttachmentRecord<'a> {
    text: Cow<'a, str>,
    media_type: Cow<'a, str>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentRecord<'a> {
    span: Span,
    created_at: Option<CreatedAtRecord<'a>>,
    creator: Option<Cow<'a, SourceIdentity>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CreatedAtRecord<'a> {
    value: TimePoint,
    precision: TimePrecision,
    zone: Option<ZoneRecord<'a>>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ZoneRecord<'a> {
    Iana(Cow<'a, str>),
    Offset(ZoneOffset),
    Floating,
}

impl<'a> From<&'a SourceContext> for SourceContextRecord<'a> {
    fn from(source: &'a SourceContext) -> Self {
        Self {
            created_at: source.created_at().map(CreatedAtRecord::from),
            creator: source.creator().map(Cow::Borrowed),
            submitter: source.submitter().map(Cow::Borrowed),
            audience: source
                .audience()
                .iter()
                .map(|member| AudienceRecord {
                    agent: Cow::Borrowed(&member.agent),
                    primary: member.primary,
                })
                .collect(),
            source: source.source().map(|record| SourceRecord {
                id: record.id.as_deref().map(Cow::Borrowed),
                title: record.title.as_deref().map(Cow::Borrowed),
                part_of: record.part_of.as_deref().map(Cow::Borrowed),
            }),
            attachments: source
                .attachments()
                .iter()
                .map(|attachment| AttachmentRecord {
                    text: Cow::Borrowed(&attachment.text),
                    media_type: Cow::Borrowed(&attachment.media_type),
                })
                .collect(),
            lang: source.lang().map(Cow::Borrowed),
            region: source.region().map(Cow::Borrowed),
            segments: source
                .segments()
                .iter()
                .map(|segment| SegmentRecord {
                    span: segment.span(),
                    created_at: segment.created_at().map(CreatedAtRecord::from),
                    creator: segment.creator().map(Cow::Borrowed),
                })
                .collect(),
        }
    }
}

impl SourceContextRecord<'_> {
    fn into_context(self, text: &str) -> Result<SourceContext, SourceContextError> {
        let segments = self
            .segments
            .into_iter()
            .map(|segment| {
                Ok(SegmentSource::new(
                    segment.span,
                    segment.created_at.map(CreatedAt::try_from).transpose()?,
                    segment.creator.map(Cow::into_owned),
                ))
            })
            .collect::<Result<_, SourceContextError>>()?;
        SourceContext::new(
            SourceContextParts {
                created_at: self.created_at.map(CreatedAt::try_from).transpose()?,
                creator: self.creator.map(Cow::into_owned),
                submitter: self.submitter.map(Cow::into_owned),
                audience: self
                    .audience
                    .into_iter()
                    .map(|member| AudienceMember {
                        agent: member.agent.into_owned(),
                        primary: member.primary,
                    })
                    .collect(),
                source: self.source.map(|record| Source {
                    id: record.id.map(owned_text),
                    title: record.title.map(owned_text),
                    part_of: record.part_of.map(owned_text),
                }),
                attachments: self
                    .attachments
                    .into_iter()
                    .map(|attachment| Attachment {
                        text: owned_text(attachment.text),
                        media_type: owned_text(attachment.media_type),
                    })
                    .collect(),
                lang: self.lang.map(owned_text),
                region: self.region.map(owned_text),
                segments,
            },
            text,
        )
    }
}

fn owned_text(text: Cow<'_, str>) -> Box<str> {
    text.into_owned().into_boxed_str()
}

impl<'a> From<&'a CreatedAt> for CreatedAtRecord<'a> {
    fn from(created_at: &'a CreatedAt) -> Self {
        Self {
            value: created_at.value(),
            precision: created_at.precision(),
            zone: created_at.zone().map(|zone| match zone {
                Zone::Iana(name) => ZoneRecord::Iana(Cow::Borrowed(name)),
                Zone::Offset(offset) => ZoneRecord::Offset(*offset),
                Zone::Floating => ZoneRecord::Floating,
            }),
        }
    }
}

impl TryFrom<CreatedAtRecord<'_>> for CreatedAt {
    type Error = SourceContextError;

    fn try_from(record: CreatedAtRecord<'_>) -> Result<Self, Self::Error> {
        let zone = record.zone.map(|zone| match zone {
            ZoneRecord::Iana(name) => Zone::Iana(owned_text(name)),
            ZoneRecord::Offset(offset) => Zone::Offset(offset),
            ZoneRecord::Floating => Zone::Floating,
        });
        Self::new(record.value, record.precision, zone)
    }
}

/// Open a stored payload against the memory row it belongs to, taking the
/// keying from that row's **own** scope.
///
/// For a sweep that walks every row in a store and therefore has no single
/// caller scope to assert — an index rebuild, a reclamation pass. A scoped
/// read uses [`TextReader`] or [`ArtifactReader`], which refuse a row outside
/// the caller's scope exactly as a missing row does (**I5**).
///
/// # Errors
/// As [`open`].
pub fn open_of_row(
    keys: Option<&dyn SubjectDataKeys>,
    row: &MemoryMetadata,
    class: MemoryPayloadClass,
    stored: &MemoryPayload,
) -> Result<Zeroizing<Vec<u8>>, MemoryPayloadError> {
    let keying = MemoryKeying::of_row(
        RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        row,
    )?;
    open(keys, &keying, class, stored)
}

// ---------------------------------------------------------------------------
// Table-level access. The only way in or out of either table.
// ---------------------------------------------------------------------------

use super::memory::MEMORIES_TABLE;
use super::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use super::text::TEXTS_TABLE;

fn storage<E: std::fmt::Display>(what: &str, e: &E) -> MemoryPayloadError {
    MemoryPayloadError::Storage(format!("{what}: {e}"))
}

/// The keying a committed memory row implies, read inside `rtxn`.
///
/// # Errors
/// [`MemoryPayloadError::NoRow`] when no row exists in `scope`.
pub fn keying(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let t = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| storage("open MEMORIES", &e))?;
    let row = t
        .get(id.to_be_bytes())
        .map_err(|e| storage("MEMORIES get", &e))?
        .ok_or(MemoryPayloadError::NoRow)?;
    MemoryKeying::of_row(scope, &row.value())
}

/// The keying a memory row implies, read inside the write transaction that
/// may have just inserted it.
///
/// # Errors
/// [`MemoryPayloadError::NoRow`] when no row exists in `scope`. A payload
/// write that cannot find its memory row is refused: the row is what names
/// the subject whose key the payload seals under.
pub fn keying_in_write(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| storage("open MEMORIES", &e))?;
    let row = t
        .get(id.to_be_bytes())
        .map_err(|e| storage("MEMORIES get", &e))?
        .ok_or(MemoryPayloadError::NoRow)?;
    MemoryKeying::of_row(scope, &row.value())
}

/// The keying a memory row implies, taken from the row's **own** scope.
///
/// For a write or a read-modify-write against a row the tenant wall has
/// already admitted. The row is the authority on which space it belongs to,
/// and the associated data must bind that scope or the payload will not open
/// later; re-asserting the caller's scope here would be a second, weaker copy
/// of a check the write path has already made, and a background producer
/// merging into a row it was handed has no caller scope to assert.
///
/// A **read** uses [`keying`] instead, which refuses a row outside the
/// caller's scope exactly as a missing row does (**I5**).
///
/// # Errors
/// [`MemoryPayloadError::NoRow`] when no row exists for this id.
pub fn keying_of_row_in_write(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let t = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| storage("open MEMORIES", &e))?;
    let row = t
        .get(id.to_be_bytes())
        .map_err(|e| storage("MEMORIES get", &e))?
        .ok_or(MemoryPayloadError::NoRow)?;
    let row = row.value();
    MemoryKeying::of_row(
        RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        &row,
    )
}

macro_rules! payload_table_api {
    (
        $class:expr,
        $table:expr,
        $reader:ident,
        $put:ident,
        $put_keyed:ident,
        $put_self_scoped:ident,
        $open_in_write:ident,
        $remove:ident,
        $doc:literal
    ) => {
        #[doc = $doc]
        ///
        /// Holds both its payload table and the memory table open, so a loop
        /// over many ids pays one open. The key source and the scope are
        /// captured, because a payload cannot be read without them.
        pub struct $reader<'k> {
            /// `None` when this payload class's table does not exist. A class
            /// nothing has ever written holds no payload for any memory, which
            /// is the same answer as an empty table.
            payloads: Option<redb::ReadOnlyTable<[u8; 16], MemoryPayload>>,
            memories: redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
            keys: Option<&'k dyn SubjectDataKeys>,
            scope: RowScope,
        }

        impl<'k> $reader<'k> {
            /// Open both tables.
            ///
            /// An absent payload table represents an empty class. The memory
            /// table is required.
            ///
            /// # Errors
            /// [`MemoryPayloadError::Storage`] on a redb failure, and on an
            /// absent memory table.
            pub fn open(
                rtxn: &redb::ReadTransaction,
                keys: Option<&'k dyn SubjectDataKeys>,
                scope: RowScope,
            ) -> Result<Self, MemoryPayloadError> {
                let payloads = match rtxn.open_table($table) {
                    Ok(table) => Some(table),
                    Err(redb::TableError::TableDoesNotExist(_)) => None,
                    Err(e) => return Err(storage("open payload table", &e)),
                };
                Ok(Self {
                    payloads,
                    memories: rtxn
                        .open_table(MEMORIES_TABLE)
                        .map_err(|e| storage("open MEMORIES", &e))?,
                    keys,
                    scope,
                })
            }

            /// This memory's payload, opened. `Ok(None)` means the memory has
            /// no payload of this class — never that one could not be read.
            ///
            /// # Errors
            /// [`MemoryPayloadError::NoSubjectKey`] once the subject's data
            /// key is destroyed, which is §9a's guarantee;
            /// [`MemoryPayloadError::Unreadable`] for a wrong key, a tampered
            /// row or a payload bound elsewhere; [`MemoryPayloadError::NoRow`]
            /// when the memory row is absent or out of scope.
            pub fn get(
                &self,
                id: MemoryId,
            ) -> Result<Option<Zeroizing<Vec<u8>>>, MemoryPayloadError> {
                let Some(payloads) = self.payloads.as_ref() else {
                    return Ok(None);
                };
                let Some(stored) = payloads
                    .get(id.to_be_bytes())
                    .map_err(|e| storage("payload get", &e))?
                else {
                    return Ok(None);
                };
                let row = self
                    .memories
                    .get(id.to_be_bytes())
                    .map_err(|e| storage("MEMORIES get", &e))?
                    .ok_or(MemoryPayloadError::NoRow)?;
                let keying = MemoryKeying::of_row(self.scope, &row.value())?;
                open(self.keys, &keying, $class, &stored.value()).map(Some)
            }

            /// The payload as UTF-8.
            ///
            /// # Errors
            /// As [`Self::get`], plus [`MemoryPayloadError::Unreadable`] when
            /// the opened bytes are not UTF-8 — which, after a successful
            /// AEAD open, is storage corruption rather than a wrong key.
            pub fn get_string(&self, id: MemoryId) -> Result<Option<String>, MemoryPayloadError> {
                match self.get(id)? {
                    None => Ok(None),
                    Some(bytes) => String::from_utf8(bytes.to_vec())
                        .map(Some)
                        .map_err(|_| MemoryPayloadError::Unreadable),
                }
            }

            /// This memory's payload, opened against the keying its **own**
            /// row implies rather than this reader's captured scope.
            ///
            /// For a caller whose tenant wall is wider than one space — a
            /// namespace-wide read — and which has therefore already decided
            /// that this row is admissible. The caller passes the row it
            /// admitted, so the scope check is the one the caller made and not
            /// a second, narrower copy of it.
            ///
            /// # Errors
            /// As [`Self::get`], minus the scope refusal.
            pub fn get_of_row(
                &self,
                row: &MemoryMetadata,
            ) -> Result<Option<Zeroizing<Vec<u8>>>, MemoryPayloadError> {
                let id = row.memory_id();
                let Some(payloads) = self.payloads.as_ref() else {
                    return Ok(None);
                };
                let Some(stored) = payloads
                    .get(id.to_be_bytes())
                    .map_err(|e| storage("payload get", &e))?
                else {
                    return Ok(None);
                };
                open_of_row(self.keys, row, $class, &stored.value()).map(Some)
            }

            /// [`Self::get_of_row`] as UTF-8.
            ///
            /// # Errors
            /// As [`Self::get_of_row`], plus
            /// [`MemoryPayloadError::Unreadable`] when the opened bytes are
            /// not UTF-8.
            pub fn get_string_of_row(
                &self,
                row: &MemoryMetadata,
            ) -> Result<Option<String>, MemoryPayloadError> {
                match self.get_of_row(row)? {
                    None => Ok(None),
                    Some(bytes) => String::from_utf8(bytes.to_vec())
                        .map(Some)
                        .map_err(|_| MemoryPayloadError::Unreadable),
                }
            }

            /// Whether a payload row exists, without opening it. No crypto, so
            /// it is a predicate and not an attempt.
            ///
            /// # Errors
            /// [`MemoryPayloadError::Storage`] on a redb failure.
            pub fn present(&self, id: MemoryId) -> Result<bool, MemoryPayloadError> {
                let Some(payloads) = self.payloads.as_ref() else {
                    return Ok(false);
                };
                Ok(payloads
                    .get(id.to_be_bytes())
                    .map_err(|e| storage("payload get", &e))?
                    .is_some())
            }
        }

        /// Seal and store this memory's payload, taking the keying from the
        /// memory row in the same transaction.
        ///
        /// # Errors
        /// [`MemoryPayloadError::NoRow`] with no memory row in `scope`;
        /// [`MemoryPayloadError::NoSubjectKey`] when the row names a subject
        /// whose key is absent or destroyed. A payload that cannot be sealed
        /// is refused, never written in the clear.
        pub fn $put(
            wtxn: &redb::WriteTransaction,
            keys: Option<&dyn SubjectDataKeys>,
            scope: RowScope,
            id: MemoryId,
            plaintext: &[u8],
        ) -> Result<(), MemoryPayloadError> {
            let keying = keying_in_write(wtxn, scope, id)?;
            $put_keyed(wtxn, keys, &keying, id, plaintext)
        }

        /// Seal and store this memory's payload against a keying the caller
        /// already read off the row.
        ///
        /// **Every payload write funnels through here**, which is why the
        /// unname guard lives here and not at the callers: one point lookup
        /// per write, against the row this write is about.
        ///
        /// The guard refuses a write to a row §9a phase 1 **unnamed**. Such a
        /// row holds a payload sealed under a subject and names no subject, so
        /// `seal` would key the new bytes under the space-level payload key —
        /// a key no subject erasure can ever name — and an erased subject's
        /// row would hold readable content again, under cover rather than
        /// erasure. Only that direction is refused: a space-sealed payload on
        /// a row that now names a subject is §3c's reassignment re-keying its
        /// own row, and that write must land.
        ///
        /// # Errors
        /// Every error the sibling that looks the row up returns, without the
        /// lookup's own, plus
        /// [`MemoryPayloadError::SubjectUnnamed`] when the stored payload is
        /// sealed under a subject and the row now names none.
        pub fn $put_keyed(
            wtxn: &redb::WriteTransaction,
            keys: Option<&dyn SubjectDataKeys>,
            keying: &MemoryKeying,
            id: MemoryId,
            plaintext: &[u8],
        ) -> Result<(), MemoryPayloadError> {
            if keying.subject().is_none() {
                use redb::ReadableTable as _;
                let t = wtxn
                    .open_table($table)
                    .map_err(|e| storage("open payload table", &e))?;
                let sealed_under_a_subject = t
                    .get(&id.to_be_bytes())
                    .map_err(|e| storage("payload get", &e))?
                    .is_some_and(|stored| matches!(stored.value(), MemoryPayload::Subject(_)));
                if sealed_under_a_subject {
                    return Err(MemoryPayloadError::SubjectUnnamed);
                }
            }
            let value = seal(keys, keying, $class, plaintext)?;
            wtxn.open_table($table)
                .map_err(|e| storage("open payload table", &e))?
                .insert(&id.to_be_bytes(), value)
                .map_err(|e| storage("payload insert", &e))?;
            Ok(())
        }

        /// Open this memory's payload inside the write transaction that is
        /// about to replace it, taking the keying from the row's own scope.
        ///
        /// `Ok(None)` means no payload row yet. This is the read half of a
        /// read-modify-write: the whole payload is re-sealed on write, because
        /// a partial rewrite of a ciphertext is not a thing.
        ///
        /// # Errors
        /// As the reader's `get`, plus [`MemoryPayloadError::NoRow`] when the
        /// memory row is absent — a payload cannot be keyed without it, and
        /// [`MemoryPayloadError::SubjectUnnamed`] on a row phase 1 unnamed,
        /// so a read-modify-write cannot read an erased payload and then
        /// re-seal it under the space key.
        pub fn $open_in_write(
            wtxn: &redb::WriteTransaction,
            keys: Option<&dyn SubjectDataKeys>,
            id: MemoryId,
        ) -> Result<Option<Zeroizing<Vec<u8>>>, MemoryPayloadError> {
            use redb::ReadableTable;
            let t = wtxn
                .open_table($table)
                .map_err(|e| storage("open payload table", &e))?;
            let stored = match t
                .get(&id.to_be_bytes())
                .map_err(|e| storage("payload get", &e))?
            {
                None => return Ok(None),
                Some(g) => g.value(),
            };
            drop(t);
            let keying = keying_of_row_in_write(wtxn, id)?;
            open(keys, &keying, $class, &stored).map(Some)
        }

        /// Seal and store this memory's payload, taking the keying from the
        /// row's own scope. For a write path the tenant wall has already
        /// admitted — see [`keying_of_row_in_write`].
        ///
        /// # Errors
        /// As the scoped put, without the caller-scope check.
        pub fn $put_self_scoped(
            wtxn: &redb::WriteTransaction,
            keys: Option<&dyn SubjectDataKeys>,
            id: MemoryId,
            plaintext: &[u8],
        ) -> Result<(), MemoryPayloadError> {
            let keying = keying_of_row_in_write(wtxn, id)?;
            $put_keyed(wtxn, keys, &keying, id, plaintext)
        }

        /// Drop this memory's payload row. Needs no key: an absence is not a
        /// read.
        ///
        /// # Errors
        /// [`MemoryPayloadError::Storage`] on a redb failure.
        pub fn $remove(
            wtxn: &redb::WriteTransaction,
            id: MemoryId,
        ) -> Result<bool, MemoryPayloadError> {
            Ok(wtxn
                .open_table($table)
                .map_err(|e| storage("open payload table", &e))?
                .remove(&id.to_be_bytes())
                .map_err(|e| storage("payload remove", &e))?
                .is_some())
        }
    };
}

payload_table_api!(
    MemoryPayloadClass::Text,
    TEXTS_TABLE,
    TextReader,
    put_text,
    put_text_keyed,
    put_text_self_scoped,
    open_text_in_write,
    remove_text,
    "Reader for memory text."
);

payload_table_api!(
    MemoryPayloadClass::Artifacts,
    MEMORY_ARTIFACTS_TABLE,
    ArtifactReader,
    put_artifacts,
    put_artifacts_keyed,
    put_artifacts_self_scoped,
    open_artifacts_in_write,
    remove_artifacts,
    "Reader for the per-memory write-artifact bundle."
);
