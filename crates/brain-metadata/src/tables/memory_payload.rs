//! Sealing for memory text, speakers, write artifacts, source attribution,
//! and WAL embeddings.
//!
//! Text, artifacts and source attribution persist as sealed row payloads.
//! Embeddings use this seal only in the WAL. Their durable vectors live in
//! sealed frames addressed by metadata pointers.
//!
//! # Which key seals which row
//!
//! A row's **subject column** decides, and nothing else does.
//!
//! - A memory that names a subject (§3c: "a first-party write names
//!   itself") has its payloads sealed under that subject's data key.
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
    AgentKind, Attachment, AudienceMember, CreatedAt, SegmentSource, Source, SourceContext,
    SourceContextError, SourceContextParts, SourceKind, Utterance, UtteranceParts, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use brain_crypto::SealedSecret;
use redb::ReadableTable;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use super::entity_mention::{MentionKeyError, RowAad, SubjectDataKeys, SubjectId};
use super::memory::{MemoryMetadata, MemorySubject};
use super::scope::RowScope;
use crate::row_aad::{push_hex, SPACE_KEYED};

/// A WAL payload and the scope its producer sealed it under.
///
/// The scope remains readable when authentication refuses a relocated payload.
/// It must agree with the replayed record before any payload is reconstructed.
/// The ciphertext also authenticates this scope through its associated data.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct ScopedWalPayload {
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    payload: MemoryPayload,
}

/// A sealed payload and its sealing scope as the WAL carries them.
///
/// The WAL layer treats these bytes as opaque and links no cryptographic
/// implementation; this is the one place that renders them, so the producer
/// and replay share an encoding by construction rather than by convention.
#[must_use]
pub fn encode_sealed_payload(scope: RowScope, payload: &MemoryPayload) -> Vec<u8> {
    let stored = ScopedWalPayload {
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
        payload: payload.clone(),
    };
    rkyv::to_bytes::<rkyv::rancor::Error>(&stored)
        .expect("ScopedWalPayload is rkyv-serializable")
        .into_vec()
}

pub fn decode_scoped_wal_payload(
    bytes: &[u8],
) -> Result<(RowScope, MemoryPayload), MemoryPayloadError> {
    let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    buf.extend_from_slice(bytes);
    rkyv::from_bytes::<ScopedWalPayload, rkyv::rancor::Error>(&buf)
        .map(|stored| {
            (
                RowScope {
                    namespace_id: stored.namespace_id,
                    space_id_bytes: stored.space_id_bytes,
                },
                stored.payload,
            )
        })
        .map_err(|_| MemoryPayloadError::Unreadable)
}

/// Derive the payload key binding from the scope, memory ID and subject before insertion.
pub fn keying_before_the_row(
    scope: RowScope,
    memory_id: MemoryId,
    subject: Option<MemorySubject>,
) -> Result<MemoryKeying, MemoryPayloadError> {
    let row = MemoryMetadata::new_active(
        memory_id,
        brain_core::NamespaceId::from(scope.namespace_id),
        brain_core::SpaceId::from(scope.space_id_bytes),
        brain_core::SessionId(0),
        memory_id.slot(),
        memory_id.version(),
        subject,
        brain_core::TrustTier::Asserted,
        brain_core::MemoryKind::Episodic,
        [0u8; 16],
        0.0,
        0,
        0,
    );
    MemoryKeying::of_row(scope, &row)
}

/// The per-memory payload class authenticated by the seal.
///
/// Authenticated in the associated data, so a memory's text does not open as
/// its source context, artifacts, source or embedding. Each seal binds the
/// payload class and row ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPayloadClass {
    /// The memory's own UTF-8 text.
    Text,
    /// Provenance supplied alongside the memory text.
    SourceContext,
    /// The per-memory write-artifact bundle: analyzed terms, HyPE question
    /// text, and the extracted graph's node display names.
    Artifacts,
    /// The caller request identifier and the authenticated principal's key ID.
    Source,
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
            Self::Source => "brain:memory-source",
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

    /// A write whose encoded artifact section is larger than the per-section
    /// limit. Refused before anything is sealed or stored.
    #[error("artifact section {section:?} is {bytes} bytes, over the {limit}-byte limit")]
    SectionTooLarge {
        section: ArtifactSection,
        bytes: usize,
        limit: usize,
    },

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

    /// The space the memory's payloads are sealed in, whose keys open them.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        self.scope
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory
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
    fn aad(&self, class: MemoryPayloadClass, section: Option<ArtifactSection>) -> RowAad {
        let mut row = String::with_capacity(104);
        push_hex(&mut row, &self.scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &self.memory.to_be_bytes());
        row.push(':');
        match self.subject {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        if let Some(section) = section {
            row.push(':');
            push_hex(&mut row, &[section as u8]);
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
    seal_with_aad(keys, keying, &keying.aad(class, None), plaintext)
}

fn seal_with_aad(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    aad: &RowAad,
    plaintext: &[u8],
) -> Result<MemoryPayload, MemoryPayloadError> {
    match keying.subject {
        Some(subject) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSubjectKey)?;
            Ok(MemoryPayload::Subject(
                keys.seal_subject_payload(subject, aad, plaintext)?,
            ))
        }
        None => {
            let keys = keys.ok_or(MemoryPayloadError::NoSpaceKey)?;
            Ok(MemoryPayload::Space(
                keys.seal_space_payload(aad, plaintext)?,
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
    open_with_aad(keys, keying, &keying.aad(class, None), stored)
}

fn open_with_aad(
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    aad: &RowAad,
    stored: &MemoryPayload,
) -> Result<Zeroizing<Vec<u8>>, MemoryPayloadError> {
    // A store with no key source is in the same position as one whose key was
    // destroyed: the payload is unreadable, and the caller learns that and
    // not why (**I5**).
    match (keying.subject, stored) {
        (Some(subject), MemoryPayload::Subject(sealed)) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSubjectKey)?;
            Ok(keys.open_subject_payload(subject, aad, sealed)?)
        }
        (None, MemoryPayload::Space(sealed)) => {
            let keys = keys.ok_or(MemoryPayloadError::NoSpaceKey)?;
            Ok(keys.open_space_payload(aad, sealed)?)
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
    #[serde(default)]
    utterance: UtteranceRecord<'a>,
}

/// The declared utterance: content kind, creator kind and the agents around it.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UtteranceRecord<'a> {
    source_kind: Option<Cow<'a, str>>,
    creator_kind: Option<Cow<'a, str>>,
    participants: Vec<Cow<'a, SourceIdentity>>,
    audience_group: Option<Cow<'a, SourceIdentity>>,
    on_behalf_of: Option<Cow<'a, SourceIdentity>>,
    organization: Option<Cow<'a, SourceIdentity>>,
}

impl<'a> From<&'a Utterance> for UtteranceRecord<'a> {
    fn from(utterance: &'a Utterance) -> Self {
        Self {
            source_kind: utterance
                .source_kind()
                .map(|kind| Cow::Borrowed(kind.as_str())),
            creator_kind: utterance
                .creator_kind()
                .map(|kind| Cow::Borrowed(kind.as_str())),
            participants: utterance.participants().iter().map(Cow::Borrowed).collect(),
            audience_group: utterance.audience_group().map(Cow::Borrowed),
            on_behalf_of: utterance.on_behalf_of().map(Cow::Borrowed),
            organization: utterance.organization().map(Cow::Borrowed),
        }
    }
}

impl UtteranceRecord<'_> {
    fn into_utterance(self) -> Result<Utterance, SourceContextError> {
        let source_kind = match self.source_kind {
            Some(name) => Some(SourceKind::parse(&name).ok_or(SourceContextError::UnknownKind)?),
            None => None,
        };
        let creator_kind = match self.creator_kind {
            Some(name) => Some(AgentKind::parse(&name).ok_or(SourceContextError::UnknownKind)?),
            None => None,
        };
        Utterance::new(UtteranceParts {
            source_kind,
            creator_kind,
            participants: self.participants.into_iter().map(Cow::into_owned).collect(),
            audience_group: self.audience_group.map(Cow::into_owned),
            on_behalf_of: self.on_behalf_of.map(Cow::into_owned),
            organization: self.organization.map(Cow::into_owned),
        })
    }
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
            utterance: UtteranceRecord::from(source.utterance()),
        }
    }
}

impl SourceContextRecord<'_> {
    fn into_context(self, text: &str) -> Result<SourceContext, SourceContextError> {
        let utterance = self.utterance.into_utterance()?;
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
        .map(|context| context.with_utterance(utterance))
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
use super::memory_artifacts::{
    ArtifactQuestion, ArtifactSection, ArtifactSectionData, ArtifactSectionPage,
    ARTIFACT_SECTIONS_TABLE,
};
use super::text::TEXTS_TABLE;
use brain_protocol::envelope::response::{
    EncodeStageArtifact, EncodeStageGraph, EncodeStageKeywordField, EncodeStageRecord,
};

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

/// Maximum decoded bytes in one artifact section.
const MAX_ARTIFACT_SECTION_BYTES: usize = 8 * 1024 * 1024;

/// Maximum items returned from a single anatomy artifact section.
pub const MAX_ARTIFACT_SECTION_ITEMS: usize = 256;

#[derive(Debug, thiserror::Error)]
#[error("artifact section {section:?}: {source}")]
pub struct ArtifactSectionError {
    pub section: ArtifactSection,
    #[source]
    pub source: MemoryPayloadError,
}

fn with_section(section: ArtifactSection, source: MemoryPayloadError) -> ArtifactSectionError {
    ArtifactSectionError { section, source }
}

/// The stored form of one artifact section: a single CBOR item, so every
/// 16-byte id is a 16-byte byte string at rest exactly as on the wire. A
/// section over [`MAX_ARTIFACT_SECTION_BYTES`] is refused before it is sealed
/// with [`MemoryPayloadError::SectionTooLarge`].
fn encode_artifact_section<T: serde::Serialize>(
    section: ArtifactSection,
    value: &T,
) -> Result<Zeroizing<Vec<u8>>, MemoryPayloadError> {
    let mut bytes = Zeroizing::new(Vec::new());
    ciborium::into_writer(value, &mut *bytes).map_err(|_| MemoryPayloadError::Unreadable)?;
    if bytes.len() > MAX_ARTIFACT_SECTION_BYTES {
        return Err(MemoryPayloadError::SectionTooLarge {
            section,
            bytes: bytes.len(),
            limit: MAX_ARTIFACT_SECTION_BYTES,
        });
    }
    Ok(bytes)
}

/// Decode an opened artifact section. Anything but exactly one well-formed
/// CBOR item of the section's shape — truncated, trailing bytes, an id that is
/// not a 16-byte byte string — is [`MemoryPayloadError::Unreadable`].
fn decode_artifact_section<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, MemoryPayloadError> {
    if bytes.len() > MAX_ARTIFACT_SECTION_BYTES {
        return Err(MemoryPayloadError::Unreadable);
    }
    let mut rest = bytes;
    let value = ciborium::from_reader(&mut rest).map_err(|_| MemoryPayloadError::Unreadable)?;
    if !rest.is_empty() {
        return Err(MemoryPayloadError::Unreadable);
    }
    Ok(value)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredQuestions {
    revision: Option<u64>,
    questions: Vec<ArtifactQuestion>,
}

fn open_artifact_section(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    section: ArtifactSection,
) -> Result<Option<ArtifactSectionData>, MemoryPayloadError> {
    if section == ArtifactSection::Questions {
        return Ok(open_questions(table, keys, keying)?
            .map(|stored| ArtifactSectionData::Questions(stored.questions)));
    }
    let Some(bytes) = open_artifact_section_bytes(table, keys, keying, section)? else {
        return Ok(None);
    };
    let data: ArtifactSectionData = decode_artifact_section(&bytes)?;
    if data.section() != section {
        return Err(MemoryPayloadError::Unreadable);
    }
    Ok(Some(data))
}

fn open_questions(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
) -> Result<Option<StoredQuestions>, MemoryPayloadError> {
    open_artifact_section_bytes(table, keys, keying, ArtifactSection::Questions)?
        .map(|bytes| decode_artifact_section(&bytes))
        .transpose()
}

fn open_artifact_section_bytes(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    section: ArtifactSection,
) -> Result<Option<Zeroizing<Vec<u8>>>, MemoryPayloadError> {
    let Some(stored) = table
        .get(section.key(keying.memory))
        .map_err(|e| storage("artifact section get", &e))?
    else {
        return Ok(None);
    };
    let aad = keying.aad(MemoryPayloadClass::Artifacts, Some(section));
    Ok(Some(open_with_aad(keys, keying, &aad, &stored.value())?))
}

/// A scoped reader for independently sealed artifact sections.
pub struct ArtifactReader<'k> {
    sections: Option<redb::ReadOnlyTable<[u8; 17], MemoryPayload>>,
    memories: redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    keys: Option<ReaderKeys<'k>>,
    scope: RowScope,
}

/// The subject data keys a reader opens sections with: borrowed from the
/// caller, or the reader's own handle on its space's keys.
enum ReaderKeys<'k> {
    Borrowed(&'k dyn SubjectDataKeys),
    Space(crate::SpaceEntityKeys),
}

impl ReaderKeys<'_> {
    fn get(&self) -> &dyn SubjectDataKeys {
        match self {
            Self::Borrowed(keys) => *keys,
            Self::Space(keys) => &**keys,
        }
    }
}

impl<'k> ArtifactReader<'k> {
    pub fn open(
        rtxn: &redb::ReadTransaction,
        keys: Option<&'k dyn SubjectDataKeys>,
        scope: RowScope,
    ) -> Result<Self, MemoryPayloadError> {
        Self::open_with(rtxn, keys.map(ReaderKeys::Borrowed), scope)
    }

    /// A reader that holds its space's keys itself, for a caller that keeps
    /// one reader per space without holding the keys alongside.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_for_space(
        rtxn: &redb::ReadTransaction,
        keys: Option<crate::SpaceEntityKeys>,
        scope: RowScope,
    ) -> Result<Self, MemoryPayloadError> {
        Self::open_with(rtxn, keys.map(ReaderKeys::Space), scope)
    }

    fn open_with(
        rtxn: &redb::ReadTransaction,
        keys: Option<ReaderKeys<'k>>,
        scope: RowScope,
    ) -> Result<Self, MemoryPayloadError> {
        let sections = match rtxn.open_table(ARTIFACT_SECTIONS_TABLE) {
            Ok(table) => Some(table),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(e) => return Err(storage("open artifact sections", &e)),
        };
        Ok(Self {
            sections,
            memories: rtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| storage("open MEMORIES", &e))?,
            keys,
            scope,
        })
    }

    fn keys(&self) -> Option<&dyn SubjectDataKeys> {
        self.keys.as_ref().map(ReaderKeys::get)
    }

    fn keying(&self, id: MemoryId) -> Result<MemoryKeying, MemoryPayloadError> {
        let row = self
            .memories
            .get(id.to_be_bytes())
            .map_err(|e| storage("MEMORIES get", &e))?
            .ok_or(MemoryPayloadError::NoRow)?;
        MemoryKeying::of_row(self.scope, &row.value())
    }

    /// Read one section and its exact count, with a capped projection.
    pub fn section(
        &self,
        id: MemoryId,
        section: ArtifactSection,
        limit: usize,
    ) -> Result<Option<ArtifactSectionPage>, ArtifactSectionError> {
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        let keying = self
            .keying(id)
            .map_err(|source| with_section(section, source))?;
        let data = open_artifact_section(table, self.keys(), &keying, section)
            .map_err(|source| with_section(section, source))?;
        Ok(data.map(|data| data.into_page(limit.min(MAX_ARTIFACT_SECTION_ITEMS))))
    }

    /// Return the revision of the committed Questions section in this snapshot.
    pub fn questions_revision(&self, id: MemoryId) -> Result<Option<u64>, ArtifactSectionError> {
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        let section = ArtifactSection::Questions;
        let keying = self
            .keying(id)
            .map_err(|source| with_section(section, source))?;
        Ok(open_questions(table, self.keys(), &keying)
            .map_err(|source| with_section(section, source))?
            .and_then(|stored| stored.revision))
    }

    /// Read the full graph for internal maintenance predicates.
    pub fn graph(&self, id: MemoryId) -> Result<Option<EncodeStageGraph>, ArtifactSectionError> {
        let section = ArtifactSection::Graph;
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        let keying = self
            .keying(id)
            .map_err(|source| with_section(section, source))?;
        match open_artifact_section(table, self.keys(), &keying, section)
            .map_err(|source| with_section(section, source))?
        {
            Some(ArtifactSectionData::Graph(graph)) => Ok(graph),
            None => Ok(None),
            Some(_) => Err(with_section(section, MemoryPayloadError::Unreadable)),
        }
    }

    pub fn outputs(&self, id: MemoryId) -> Result<Option<EncodeStageArtifact>, MemoryPayloadError> {
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        if !artifact_sections_present(table, id)? {
            return Ok(None);
        }
        read_artifact_outputs(table, self.keys(), &self.keying(id)?)
    }

    /// Every section of one memory as one typed bundle, or `None` when the
    /// memory has no section.
    pub fn bundle(&self, id: MemoryId) -> Result<Option<ArtifactBundle>, MemoryPayloadError> {
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        if !artifact_sections_present(table, id)? {
            return Ok(None);
        }
        read_artifact_bundle(table, self.keys(), &self.keying(id)?)
    }

    /// [`Self::bundle`] keyed by a row the caller already holds.
    pub fn bundle_of_row(
        &self,
        row: &MemoryMetadata,
    ) -> Result<Option<ArtifactBundle>, MemoryPayloadError> {
        let Some(table) = &self.sections else {
            return Ok(None);
        };
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        read_artifact_bundle(table, self.keys(), &MemoryKeying::of_row(scope, row)?)
    }

    pub fn present(&self, id: MemoryId) -> Result<bool, MemoryPayloadError> {
        match &self.sections {
            Some(table) => artifact_sections_present(table, id),
            None => Ok(false),
        }
    }
}

/// Whether any section exists, without opening any ciphertext.
pub fn artifact_sections_present(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    id: MemoryId,
) -> Result<bool, MemoryPayloadError> {
    for section in ArtifactSection::ALL {
        if table
            .get(section.key(id))
            .map_err(|e| storage("artifact section presence", &e))?
            .is_some()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The questions section of an [`ArtifactBundle`]. Read back, `Absent` is a
/// memory with no stored questions section; written, `Absent` leaves a stored
/// questions section as it is and `Present` replaces it.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum QuestionsSection {
    #[default]
    Absent,
    /// HyPE questions generated at `revision`.
    Present {
        revision: Option<u64>,
        questions: Vec<ArtifactQuestion>,
    },
}

/// Every artifact section of one memory as one value: the record, the keyword
/// fields, the graph and the questions section. Reads assemble it from the
/// sealed sections and writes split it back into them; it has no byte form of
/// its own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArtifactBundle {
    record: Option<EncodeStageRecord>,
    keyword_fields: Vec<EncodeStageKeywordField>,
    graph: Option<EncodeStageGraph>,
    questions: QuestionsSection,
}

impl ArtifactBundle {
    /// A bundle of the record, keyword fields and graph of `outputs` and no
    /// questions section. The vector and the derivation receipt are not
    /// artifact sections and are not kept.
    pub fn of_outputs(outputs: EncodeStageArtifact) -> Self {
        Self {
            record: outputs.record,
            keyword_fields: outputs.keyword_fields,
            graph: outputs.graph,
            questions: QuestionsSection::Absent,
        }
    }

    /// This bundle with `questions` as its questions section.
    pub fn with_questions(self, questions: QuestionsSection) -> Self {
        Self { questions, ..self }
    }

    pub fn record(&self) -> Option<&EncodeStageRecord> {
        self.record.as_ref()
    }

    pub fn keyword_fields(&self) -> &[EncodeStageKeywordField] {
        &self.keyword_fields
    }

    pub fn graph(&self) -> Option<&EncodeStageGraph> {
        self.graph.as_ref()
    }

    pub fn questions(&self) -> &QuestionsSection {
        &self.questions
    }
}

fn read_artifact_outputs(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
) -> Result<Option<EncodeStageArtifact>, MemoryPayloadError> {
    let mut artifact = EncodeStageArtifact::default();
    let mut found = false;
    for section in [
        ArtifactSection::Record,
        ArtifactSection::Keywords,
        ArtifactSection::Graph,
    ] {
        let Some(data) = open_artifact_section(table, keys, keying, section)? else {
            continue;
        };
        found = true;
        match data {
            ArtifactSectionData::Record(record) => artifact.record = record,
            ArtifactSectionData::Keywords(fields) => artifact.keyword_fields = fields,
            ArtifactSectionData::Graph(graph) => artifact.graph = graph,
            ArtifactSectionData::Questions(_) => return Err(MemoryPayloadError::Unreadable),
        }
    }
    Ok(found.then_some(artifact))
}

fn read_artifact_bundle(
    table: &impl ReadableTable<[u8; 17], MemoryPayload>,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
) -> Result<Option<ArtifactBundle>, MemoryPayloadError> {
    let outputs = read_artifact_outputs(table, keys, keying)?;
    let questions = match open_questions(table, keys, keying)? {
        Some(stored) => QuestionsSection::Present {
            revision: stored.revision,
            questions: stored.questions,
        },
        None if outputs.is_none() => return Ok(None),
        None => QuestionsSection::Absent,
    };
    let outputs = outputs.unwrap_or_default();
    Ok(Some(ArtifactBundle {
        record: outputs.record,
        keyword_fields: outputs.keyword_fields,
        graph: outputs.graph,
        questions,
    }))
}

pub fn artifact_outputs_in_write(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
) -> Result<EncodeStageArtifact, MemoryPayloadError> {
    let table = wtxn
        .open_table(ARTIFACT_SECTIONS_TABLE)
        .map_err(|e| storage("open artifact sections", &e))?;
    Ok(read_artifact_outputs(&table, keys, keying)?.unwrap_or_default())
}

pub fn put_artifacts(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    id: MemoryId,
    bundle: ArtifactBundle,
) -> Result<(), MemoryPayloadError> {
    put_artifacts_keyed(wtxn, keys, &keying_in_write(wtxn, scope, id)?, id, bundle)
}

pub fn put_artifacts_self_scoped(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    id: MemoryId,
    bundle: ArtifactBundle,
) -> Result<(), MemoryPayloadError> {
    put_artifacts_keyed(wtxn, keys, &keying_of_row_in_write(wtxn, id)?, id, bundle)
}

/// Write every section `bundle` carries for memory `id`. Its record, keyword
/// and graph sections are always written; its questions section only when it
/// is [`QuestionsSection::Present`].
pub fn put_artifacts_keyed(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    id: MemoryId,
    bundle: ArtifactBundle,
) -> Result<(), MemoryPayloadError> {
    if keying.memory != id {
        return Err(MemoryPayloadError::NoRow);
    }
    let ArtifactBundle {
        record,
        keyword_fields,
        graph,
        questions,
    } = bundle;
    let outputs = [
        ArtifactSectionData::Record(record),
        ArtifactSectionData::Keywords(keyword_fields),
        ArtifactSectionData::Graph(graph),
    ];
    match questions {
        QuestionsSection::Absent => put_artifact_sections(wtxn, keys, keying, outputs),
        QuestionsSection::Present {
            revision,
            questions,
        } => put_artifact_sections_at_revision(
            wtxn,
            keys,
            keying,
            outputs
                .into_iter()
                .chain([ArtifactSectionData::Questions(questions)]),
            revision,
        ),
    }
}

pub fn artifact_output_sections(artifact: EncodeStageArtifact) -> [ArtifactSectionData; 3] {
    [
        ArtifactSectionData::Record(artifact.record),
        ArtifactSectionData::Keywords(artifact.keyword_fields),
        ArtifactSectionData::Graph(artifact.graph),
    ]
}

/// Seal each supplied section before publishing any of them in the caller's
/// transaction. Sections omitted by a producer retain their existing rows.
pub fn put_artifact_sections<const N: usize>(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    sections: [ArtifactSectionData; N],
) -> Result<(), MemoryPayloadError> {
    put_artifact_sections_at_revision(wtxn, keys, keying, sections, None)
}

pub fn put_artifact_questions(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    revision: brain_storage::wal::Lsn,
    questions: Vec<ArtifactQuestion>,
) -> Result<(), MemoryPayloadError> {
    put_artifact_sections_at_revision(
        wtxn,
        keys,
        keying,
        [ArtifactSectionData::Questions(questions)],
        Some(revision.raw()),
    )
}

fn put_artifact_sections_at_revision(
    wtxn: &redb::WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    sections: impl IntoIterator<Item = ArtifactSectionData>,
    revision: Option<u64>,
) -> Result<(), MemoryPayloadError> {
    let mut table = wtxn
        .open_table(ARTIFACT_SECTIONS_TABLE)
        .map_err(|e| storage("open artifact sections", &e))?;
    if keying.subject().is_none() {
        for section in ArtifactSection::ALL {
            let subject_sealed = table
                .get(section.key(keying.memory))
                .map_err(|e| storage("artifact section get", &e))?
                .is_some_and(|stored| matches!(stored.value(), MemoryPayload::Subject(_)));
            if subject_sealed {
                return Err(MemoryPayloadError::SubjectUnnamed);
            }
        }
    }
    let sections = sections.into_iter();
    let mut sealed = Vec::with_capacity(sections.size_hint().0);
    for data in sections {
        let section = data.section();
        let bytes = match data {
            ArtifactSectionData::Questions(questions) => encode_artifact_section(
                section,
                &StoredQuestions {
                    revision,
                    questions,
                },
            )?,
            other => encode_artifact_section(section, &other)?,
        };
        let aad = keying.aad(MemoryPayloadClass::Artifacts, Some(section));
        let value = seal_with_aad(keys, keying, &aad, &bytes)?;
        sealed.push((section.key(keying.memory), value));
    }
    for (key, value) in sealed {
        table
            .insert(key, value)
            .map_err(|e| storage("artifact section insert", &e))?;
    }
    Ok(())
}

/// Delete every section by its exact key. Missing sections are no-ops.
pub fn remove_artifacts(
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
) -> Result<bool, MemoryPayloadError> {
    let mut table = wtxn
        .open_table(ARTIFACT_SECTIONS_TABLE)
        .map_err(|e| storage("open artifact sections", &e))?;
    let mut removed = false;
    for section in ArtifactSection::ALL {
        removed |= table
            .remove(section.key(id))
            .map_err(|e| storage("artifact section remove", &e))?
            .is_some();
    }
    Ok(removed)
}

#[cfg(test)]
mod artifact_section_tests {
    use super::super::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use super::super::memory::MemorySubject;
    use super::super::memory_artifacts::ArtifactQuestionSource;
    use super::*;
    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use brain_protocol::envelope::response::EncodeStageKeywordField;

    struct CountingKeys {
        keys: super::super::entity_mention::InMemoryEntityKeys,
        opens: std::cell::Cell<usize>,
    }

    impl SubjectDataKeys for CountingKeys {
        fn holds_subject(&self, subject: SubjectId) -> bool {
            self.keys.holds_subject(subject)
        }

        fn seal_subject_payload(
            &self,
            subject: SubjectId,
            aad: &RowAad,
            plaintext: &[u8],
        ) -> Result<SealedSecret, MentionKeyError> {
            self.keys.seal_subject_payload(subject, aad, plaintext)
        }

        fn open_subject_payload(
            &self,
            subject: SubjectId,
            aad: &RowAad,
            stored: &SealedSecret,
        ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
            self.opens.set(self.opens.get() + 1);
            self.keys.open_subject_payload(subject, aad, stored)
        }

        fn holds_space_payload_key(&self) -> bool {
            self.keys.holds_space_payload_key()
        }

        fn seal_space_payload(
            &self,
            aad: &RowAad,
            plaintext: &[u8],
        ) -> Result<SealedSecret, MentionKeyError> {
            self.keys.seal_space_payload(aad, plaintext)
        }

        fn open_space_payload(
            &self,
            aad: &RowAad,
            stored: &SealedSecret,
        ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
            self.opens.set(self.opens.get() + 1);
            self.keys.open_space_payload(aad, stored)
        }
    }

    #[test]
    fn memories_artifact_sections_counted() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let keys = CountingKeys {
            keys: fixture_entity_keys(),
            opens: std::cell::Cell::new(0),
        };
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::from([1; 16]);
        let scope = RowScope::new(namespace, space);
        let target = MemoryId::from_be_bytes([1; 16]);

        for (first, last) in [(1, 10), (11, 20)] {
            let write = db.write_txn().unwrap();
            for n in first..=last {
                let id = MemoryId::from_be_bytes([n; 16]);
                let row = MemoryMetadata::new_active(
                    id,
                    namespace,
                    space,
                    SessionId::from(0),
                    id.slot(),
                    id.version(),
                    Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1_000,
                );
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                write
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), row)
                    .unwrap();
                let questions = (0..MAX_ARTIFACT_SECTION_ITEMS as u32 + 1)
                    .map(|ordinal| ArtifactQuestion {
                        ordinal,
                        text: format!("What is item {ordinal}?"),
                        source: ArtifactQuestionSource::Templated,
                        answer: None,
                    })
                    .collect();
                put_artifact_sections(
                    &write,
                    Some(&keys),
                    &keying,
                    [
                        ArtifactSectionData::Questions(questions),
                        ArtifactSectionData::Keywords(vec![EncodeStageKeywordField {
                            field: "memory_text".into(),
                            terms: vec!["alpha".into(), "beta".into()],
                        }]),
                    ],
                )
                .unwrap();
            }
            write.commit().unwrap();

            let read = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
            keys.opens.set(0);
            let questions = reader
                .section(target, ArtifactSection::Questions, usize::MAX)
                .unwrap()
                .unwrap();
            assert_eq!(keys.opens.get(), 1);
            assert_eq!(questions.total, MAX_ARTIFACT_SECTION_ITEMS + 1);
            let ArtifactSectionData::Questions(questions) = questions.data else {
                panic!("wrong section");
            };
            assert_eq!(questions.len(), MAX_ARTIFACT_SECTION_ITEMS);
            assert_eq!(questions[0].text, "What is item 0?");
            assert!(matches!(
                questions[0].source,
                ArtifactQuestionSource::Templated
            ));
            let page = reader
                .section(target, ArtifactSection::Keywords, 1)
                .unwrap()
                .unwrap();
            assert_eq!(keys.opens.get(), 2);
            assert_eq!(page.total, 2);
            let ArtifactSectionData::Keywords(fields) = page.data else {
                panic!("wrong section");
            };
            assert_eq!(fields[0].terms, ["alpha"]);
        }

        let write = db.write_txn().unwrap();
        {
            let mut table = write.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
            let copied = table
                .get(ArtifactSection::Questions.key(target))
                .unwrap()
                .unwrap()
                .value();
            table
                .insert(ArtifactSection::Keywords.key(target), copied)
                .unwrap();
        }
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
        let error = reader
            .section(target, ArtifactSection::Keywords, 1)
            .unwrap_err();
        assert_eq!(error.section, ArtifactSection::Keywords);
        assert_eq!(error.source, MemoryPayloadError::Unreadable);
        let questions = reader
            .section(target, ArtifactSection::Questions, 0)
            .unwrap()
            .unwrap();
        assert_eq!(questions.total, MAX_ARTIFACT_SECTION_ITEMS + 1);
        assert!(
            matches!(questions.data, ArtifactSectionData::Questions(items) if items.is_empty())
        );
        drop(reader);
        drop(read);

        let write = db.write_txn().unwrap();
        assert!(remove_artifacts(&write, target).unwrap());
        assert!(!remove_artifacts(&write, target).unwrap());
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
        assert!(!reader.present(target).unwrap());
        assert!(reader.present(MemoryId::from_be_bytes([2; 16])).unwrap());
    }
    /// One keyword section whose encoded form is exactly `bytes` long: one
    /// field holding one term padded to the size.
    fn keywords_encoding_to(bytes: usize) -> ArtifactSectionData {
        let keywords = |len: usize| {
            ArtifactSectionData::Keywords(vec![EncodeStageKeywordField {
                field: "text".into(),
                terms: vec!["k".repeat(len)],
            }])
        };
        let probe = 1 << 20;
        let overhead = encode_artifact_section(ArtifactSection::Keywords, &keywords(probe))
            .unwrap()
            .len()
            - probe;
        keywords(bytes - overhead)
    }

    #[test]
    fn an_artifact_section_over_the_size_limit_is_refused_on_write_and_on_read() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let keys = fixture_entity_keys();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::from([1; 16]);
        let scope = RowScope::new(namespace, space);
        let id = MemoryId::from_be_bytes([1; 16]);
        let row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            SessionId::from(0),
            id.slot(),
            id.version(),
            Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1_000,
        );
        let keying = MemoryKeying::of_row(scope, &row).unwrap();
        let write = db.write_txn().unwrap();
        write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        write.commit().unwrap();

        let write = db.write_txn().unwrap();
        assert_eq!(
            put_artifact_sections(
                &write,
                Some(&keys),
                &keying,
                [keywords_encoding_to(MAX_ARTIFACT_SECTION_BYTES + 1)],
            ),
            Err(MemoryPayloadError::SectionTooLarge {
                section: ArtifactSection::Keywords,
                bytes: MAX_ARTIFACT_SECTION_BYTES + 1,
                limit: MAX_ARTIFACT_SECTION_BYTES,
            }),
            "a section one byte over the limit is refused before it is sealed"
        );
        write.commit().unwrap();
        {
            let read = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
            assert!(
                !reader.present(id).unwrap(),
                "the refused write stored nothing"
            );
        }

        let at_limit = keywords_encoding_to(MAX_ARTIFACT_SECTION_BYTES);
        let ArtifactSectionData::Keywords(written) = &at_limit else {
            unreachable!("the fixture is a keyword section");
        };
        let written = written.clone();
        let write = db.write_txn().unwrap();
        put_artifact_sections(&write, Some(&keys), &keying, [at_limit])
            .expect("a section of exactly the limit is accepted");
        write.commit().unwrap();
        {
            let read = db.read_txn().unwrap();
            let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
            let page = reader
                .section(id, ArtifactSection::Keywords, usize::MAX)
                .unwrap()
                .expect("the section at the limit is stored");
            let ArtifactSectionData::Keywords(read_back) = page.data else {
                panic!("a keyword section reads as keywords");
            };
            assert_eq!(read_back, written);
        }

        let mut oversized = Vec::new();
        ciborium::into_writer(
            &keywords_encoding_to(MAX_ARTIFACT_SECTION_BYTES + 1),
            &mut oversized,
        )
        .unwrap();
        assert_eq!(oversized.len(), MAX_ARTIFACT_SECTION_BYTES + 1);
        let aad = keying.aad(
            MemoryPayloadClass::Artifacts,
            Some(ArtifactSection::Keywords),
        );
        let sealed = seal_with_aad(Some(&keys), &keying, &aad, &oversized).unwrap();
        let write = db.write_txn().unwrap();
        write
            .open_table(ARTIFACT_SECTIONS_TABLE)
            .unwrap()
            .insert(ArtifactSection::Keywords.key(id), sealed)
            .unwrap();
        write.commit().unwrap();
        let read = db.read_txn().unwrap();
        let reader = ArtifactReader::open(&read, Some(&keys), scope).unwrap();
        let error = reader
            .section(id, ArtifactSection::Keywords, usize::MAX)
            .unwrap_err();
        assert_eq!(error.section, ArtifactSection::Keywords);
        assert_eq!(
            error.source,
            MemoryPayloadError::Unreadable,
            "a stored section over the limit is refused on read, though it is well-formed CBOR"
        );
    }
}

#[cfg(test)]
mod artifact_section_codec_tests {
    use super::super::memory_artifacts::ArtifactQuestionSource;
    use super::*;
    use crate::test_support::graph_with_nodes_and_edges;

    fn graph() -> ArtifactSectionData {
        ArtifactSectionData::Graph(Some(graph_with_nodes_and_edges()))
    }

    #[test]
    fn a_stored_graph_section_keeps_every_id_a_byte_string_and_decodes_equal() {
        let written = graph();
        let bytes = encode_artifact_section(ArtifactSection::Graph, &written).unwrap();
        let ArtifactSectionData::Graph(Some(expected)) = written else {
            unreachable!("the fixture is a graph");
        };
        let ArtifactSectionData::Graph(Some(read)) =
            decode_artifact_section::<ArtifactSectionData>(&bytes).unwrap()
        else {
            panic!("a graph section decodes as a graph");
        };
        assert_eq!(read, expected);

        let value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
        let node_id = value
            .as_map()
            .and_then(|outer| outer.first())
            .and_then(|(_, graph)| graph.as_map())
            .and_then(|fields| fields.iter().find(|(k, _)| k.as_text() == Some("nodes")))
            .and_then(|(_, nodes)| nodes.as_array()?.first()?.as_map())
            .and_then(|node| node.iter().find(|(k, _)| k.as_text() == Some("id")))
            .map(|(_, id)| id.clone());
        assert_eq!(
            node_id,
            Some(ciborium::Value::Bytes(vec![0xA1; 16])),
            "a node id is a 16-byte byte string at rest, as on the wire"
        );
    }

    #[test]
    fn a_truncated_or_padded_section_is_refused_as_unreadable() {
        let bytes = encode_artifact_section(ArtifactSection::Graph, &graph()).unwrap();
        for cut in [0, 1, bytes.len() / 2, bytes.len() - 1] {
            assert_eq!(
                decode_artifact_section::<ArtifactSectionData>(&bytes[..cut]).err(),
                Some(MemoryPayloadError::Unreadable),
                "a section cut at {cut} of {} bytes is refused",
                bytes.len()
            );
        }
        let mut padded = bytes.to_vec();
        padded.push(0);
        assert_eq!(
            decode_artifact_section::<ArtifactSectionData>(&padded).err(),
            Some(MemoryPayloadError::Unreadable),
            "bytes after the section's one CBOR item are refused"
        );
    }

    #[test]
    fn a_stored_node_id_written_as_an_integer_array_is_refused() {
        let as_array = ciborium::Value::Map(vec![(
            ciborium::Value::Text("Graph".into()),
            ciborium::Value::Map(vec![
                (
                    ciborium::Value::Text("nodes".into()),
                    ciborium::Value::Array(vec![ciborium::Value::Map(vec![
                        (
                            ciborium::Value::Text("id".into()),
                            ciborium::Value::Array(
                                (0..16)
                                    .map(|_| ciborium::Value::Integer(7.into()))
                                    .collect(),
                            ),
                        ),
                        (ciborium::Value::Text("name".into()), ciborium::Value::Null),
                        (
                            ciborium::Value::Text("kind".into()),
                            ciborium::Value::Text("entity".into()),
                        ),
                        (
                            ciborium::Value::Text("type_qname".into()),
                            ciborium::Value::Text(String::new()),
                        ),
                    ])]),
                ),
                (
                    ciborium::Value::Text("edges".into()),
                    ciborium::Value::Array(Vec::new()),
                ),
            ]),
        )]);
        let mut bytes = Vec::new();
        ciborium::into_writer(&as_array, &mut bytes).unwrap();
        assert_eq!(
            decode_artifact_section::<ArtifactSectionData>(&bytes).err(),
            Some(MemoryPayloadError::Unreadable)
        );
    }
    /// A section stored as JSON — the graph holding a node, the questions
    /// with their revision, the record — is not the stored format and is
    /// refused as unreadable; no reader falls back to JSON.
    #[test]
    fn a_section_stored_as_json_is_refused_as_unreadable() {
        let graph = serde_json::to_vec(&graph()).unwrap();
        assert_eq!(
            decode_artifact_section::<ArtifactSectionData>(&graph).err(),
            Some(MemoryPayloadError::Unreadable),
            "a JSON graph section holding a node is refused"
        );

        let questions = serde_json::to_vec(&StoredQuestions {
            revision: Some(3),
            questions: vec![ArtifactQuestion {
                ordinal: 0,
                text: "Where did alice bank?".into(),
                source: ArtifactQuestionSource::Turn,
                answer: None,
            }],
        })
        .unwrap();
        assert_eq!(
            decode_artifact_section::<StoredQuestions>(&questions).err(),
            Some(MemoryPayloadError::Unreadable),
            "a JSON questions section is refused"
        );

        let record = serde_json::to_vec(&ArtifactSectionData::Record(Some(EncodeStageRecord {
            memory_id: u128::MAX - 7,
            kind: 1,
            salience: 0.5,
            ingested_at: 1_700_000_000_000_000_000,
            created_at: None,
            vector_dim: 384,
            text_len: 51,
            lsn: 42,
        })))
        .unwrap();
        assert_eq!(
            decode_artifact_section::<ArtifactSectionData>(&record).err(),
            Some(MemoryPayloadError::Unreadable),
            "a JSON record section is refused"
        );
    }
}

#[cfg(test)]
mod source_context_record_tests {
    use super::*;

    fn agent(name: &str) -> SourceIdentity {
        SourceIdentity::new(name.into()).unwrap()
    }

    #[test]
    fn a_declared_utterance_survives_the_stored_record() {
        let text = "We require badges";
        let source = SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(agent("HR")),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: Some("en".into()),
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap()
        .with_utterance(
            Utterance::new(UtteranceParts {
                source_kind: Some(SourceKind::Document),
                creator_kind: Some(AgentKind::Service),
                participants: vec![agent("HR"), agent("Li")],
                audience_group: Some(agent("employees")),
                on_behalf_of: Some(agent("Acme board")),
                organization: Some(agent("Acme")),
            })
            .unwrap(),
        );
        let stored = serde_json::to_vec(&SourceContextRecord::from(&source)).unwrap();
        let record: SourceContextRecord<'_> = serde_json::from_slice(&stored).unwrap();
        assert_eq!(record.into_context(text).unwrap(), source);
    }

    #[test]
    fn a_stored_record_naming_no_known_kind_is_refused() {
        let stored = br#"{"created_at":null,"creator":null,"submitter":null,"audience":[],"source":null,"attachments":[],"lang":null,"region":null,"segments":[],"utterance":{"source_kind":"diary","creator_kind":null,"participants":[],"audience_group":null,"on_behalf_of":null,"organization":null}}"#;
        let record: SourceContextRecord<'_> = serde_json::from_slice(stored).unwrap();
        assert_eq!(
            record.into_context("text").unwrap_err(),
            SourceContextError::UnknownKind
        );
    }
}
