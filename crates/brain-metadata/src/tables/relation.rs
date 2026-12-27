//! Relation sidecar metadata + evidence reverse index.
//!
//! The `(from, to, type)` pair lives in the unified
//! [`crate::tables::edge::EDGES_TABLE`]; this module owns the
//! per-relation fields that have no substrate analog — qualifiers, confidence,
//! validity window, supersession chain, evidence pointers,
//! tombstone state, and the per-row properties.
//!
//! ## A relation's properties are payload
//!
//! The row's **subject column** decides which key its properties are
//! under, and nothing else does — the same rule
//! [`crate::tables::memory_payload`] states for a memory's payloads.
//!
//! A relation row in an ordinary space belongs to **one** contributing
//! subject — the subject whose memory asserted it — and its properties
//! are that subject's content. They are sealed under that subject's data
//! key and never stored in the clear: destroying the key makes them
//! unreadable in every copy that key reaches, a pre-erasure snapshot
//! included.
//!
//! A relation row in a namespace's reserved KNOWLEDGE SPACE
//! ([`crate::tables::scope::knowledge_space`]) asserts something true for
//! the tenant rather than for one end user, so it names **no** subject
//! and its properties are sealed under the **space-level payload key**.
//! That is cover and not erasure: the properties die with the space, and
//! no subject erasure reaches them — which is the point, since a
//! tenant-level assertion must not be destroyable by one end user's
//! erasure request.
//!
//! Everything else on the row is plaintext scope by necessity, because
//! the indexes a `FORGET`, an erasure and a graph walk range over are
//! keyed on it. That split is deliberate: erasure must still be able to
//! **find** the row it has made unreadable, so the shape stays
//! enumerable after the key is gone.
//!
//! A relation takes no row key. A row key is for a row shared between
//! subjects, and two subjects asserting the same edge produce two rows a
//! graph walk unions rather than one shared row.
//!
//! A row in an ordinary space whose writer could not name a contributing
//! subject carries **no** properties — [`RelationAttribution::Unattributed`]
//! refuses them rather than storing them unsealed.
//!
//! ## Tables
//!
//! - [`RELATION_METADATA_TABLE`] keyed by `RelationId.to_bytes()` →
//!   [`RelationMetadata`]. The sidecar carries `from: NodeRef`,
//!   `to: NodeRef`, and `relation_type_id` so `relation_get(id)`
//!   reconstructs a [`Relation`] without a back-scan over the edge
//!   table.
//! - [`RELATION_BY_EVIDENCE_TABLE`] keyed by `(MemoryId.to_be_bytes(),
//!   RelationId.to_bytes())` → `()`. FORGET cascade reads this to
//!   discover which relations cite a forgotten memory.
//! - [`RELATIONS_BY_SESSION_TABLE`] keyed by `(namespace_id,
//!   space_id_bytes, session_id, RelationId.to_bytes())` → `()`. A
//!   session-scoped read ranges over one session's relations instead of
//!   every edge at an endpoint.
//!
//! The unified edge table is the directional index.

use crate::impl_redb_rkyv_value;
use crate::row_aad::{push_hex, SPACE_KEYED};
use crate::tables::entity_mention::{
    MentionKeyError, MentionSeal, RowAad, SubjectDataKeys, SubjectId,
};
use crate::tables::scope::RowScope;
use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::relation::{GenericRelationSlot, OpenRelationLabel, RelationRole};
use brain_core::Relation;
use brain_core::{
    EntityId, ExtractorId, MemoryId, NamespaceId, NodeRef, PredicateId, RelationId, RelationTypeId,
    SpaceId,
};
use redb::TableDefinition;
use zeroize::Zeroizing;

// ---------------------------------------------------------------------------
// Tables.
// ---------------------------------------------------------------------------

/// Scope-prefixed evidence key: `(namespace_id, space_id_bytes, MemoryId,
/// RelationId)`. Named so the `(namespace, space)` prefix stays under
/// clippy's type-complexity threshold.
type EvidenceKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// Session-anchored key: `(namespace_id, space_id_bytes, session_id,
/// relation_id)`. Named so the scope prefix stays under clippy's
/// type-complexity threshold.
type SessionKey = (u32, [u8; 16], u64, [u8; 16]);

pub const RELATION_METADATA_TABLE: TableDefinition<'static, [u8; 16], RelationMetadata> =
    TableDefinition::new("relation_metadata");

/// `(namespace_id, space_id_bytes, MemoryId.to_be_bytes(),
/// RelationId.to_bytes())` → `()`. FORGET cascade lookup index. The
/// leading scope prefix keeps each tenant's evidence rows in a private
/// keyspace; the relation read path itself filters by the sidecar's
/// scope (the shared `EDGES_TABLE` is not re-keyed).
pub const RELATION_BY_EVIDENCE_TABLE: TableDefinition<'static, EvidenceKey, ()> =
    TableDefinition::new("relation_by_evidence");

/// Postings keyed by (namespace, space, memory, relation).
/// A posting exists exactly while the relation is current, untombstoned, and cites the memory.
pub const CURRENT_RELATIONS_BY_MEMORY: TableDefinition<'static, EvidenceKey, ()> =
    TableDefinition::new("current_relations_by_memory");

/// `(namespace_id, space_id_bytes, session_id, relation_id)` → `()`.
///
/// Session-anchored listing index. A range scan over
/// `(namespace, space, session, *)` yields exactly the relations extracted
/// within that session. `session_id` is carried verbatim, `0` included: a
/// relation with no session occupies the `session_id = 0` range and is
/// unreachable from a scan for any other session, and a scan for `0`
/// reaches only relations with no session. "Every session" is the absence
/// of a scan bound, never the value `0`.
///
/// The trailing `relation_id` never changes, so supersession and tombstoning
/// leave a row where it is.
pub const RELATIONS_BY_SESSION_TABLE: TableDefinition<'static, SessionKey, ()> =
    TableDefinition::new("relations_by_session");

/// `relation_type_embeddings` — per-relation-type semantic vector, keyed
/// by `RelationTypeId.raw()` (u32). Value is the embedding as
/// little-endian `f32` bytes (`VECTOR_DIM` lanes → 4096 bytes). Written
/// when a relation type is first interned at extraction time; read by the
/// grounded answer engine to match a query's relation against a subject's
/// relation types by cosine (the "two-way match", alongside the exact
/// qname index). Open-vocab relation types are never gated, so this is how
/// a free relation type stays *findable* by a paraphrased question.
/// Mirrors [`crate::tables::predicate::PREDICATE_EMBEDDINGS_TABLE`].
pub const RELATION_TYPE_EMBEDDINGS_TABLE: TableDefinition<'static, u32, &[u8]> =
    TableDefinition::new("relation_type_embeddings");

// ---------------------------------------------------------------------------
// Properties as payload: attribution, associated data, errors.
// ---------------------------------------------------------------------------

/// What can go wrong sealing or opening a relation's properties.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum RelationPropertyError {
    /// Properties were supplied by a writer that cannot name the subject
    /// whose memory asserted the relation. Refused: there is no key to
    /// seal them under, and storing them in the clear would leave them
    /// readable in a snapshot after every key is destroyed.
    #[error("relation properties need a contributing subject to seal them under")]
    Unattributed,

    /// A write named a contributing end user for a row in the
    /// namespace's reserved knowledge space.
    ///
    /// Refused. A knowledge-space row asserts something true for the
    /// whole tenant, and sealing its properties under one end user's data
    /// key would let that user's erasure destroy the tenant's content.
    #[error("a knowledge-space relation names no contributing end user")]
    SubjectInKnowledgeSpace,

    /// A write asked for space-level keying on a row outside the
    /// namespace's reserved knowledge space.
    ///
    /// Refused. The space-level payload key is reached by no subject
    /// erasure, so an ordinary space's row sealed under it would hold an
    /// end user's own content beyond the reach of their erasure request.
    #[error("space-level keying is for the knowledge space only")]
    TenantOutsideKnowledgeSpace,

    /// The subject's data key could not seal or open the properties.
    #[error("{0}")]
    Key(#[from] MentionKeyError),
}

/// Who asserted a relation, and the keys its properties seal under.
///
/// A relation row belongs to the subject whose memory asserted it, so
/// the write path has to name that subject or admit that it cannot. The
/// live-write cases are a value rather than an `Option<SubjectId>` because the
/// second one is a refusal with consequences: it is what a caller with
/// no subject gets, and it stores no properties at all. Replay supplies the
/// producer-sealed properties and their subject without a key source.
pub enum RelationAttribution<'a> {
    /// The subject whose memory asserted the relation, with the key
    /// source its properties seal under. Refused in the knowledge space,
    /// whose rows name no contributing end user.
    Subject {
        subject: SubjectId,
        keys: &'a dyn SubjectDataKeys,
    },

    /// A write into the namespace's reserved KNOWLEDGE SPACE: the row
    /// names no contributing end user and its properties seal under the
    /// **space-level payload key**.
    ///
    /// The assertion is the tenant's, so no subject erasure reaches it
    /// and a space purge is its only cover. Refused outside the knowledge
    /// space, where a row sealed under that key would be an end user's
    /// own content beyond the reach of their erasure.
    Tenant { keys: &'a dyn SubjectDataKeys },

    /// No contributing subject is known here. The relation row is
    /// written — a graph edge is still an edge — and its properties are
    /// **refused**, because a property blob with no subject and no
    /// knowledge space to put it in has no key at all.
    Unattributed,

    /// Producer-sealed properties and their contributing subject for replay.
    Sealed {
        subject: Option<SubjectId>,
        properties: Option<&'a MentionSeal>,
    },
}

impl std::fmt::Debug for RelationAttribution<'_> {
    /// Prints the subject only. A `Debug` that rendered `keys` would put
    /// key material in any log line that formats an attribution.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Subject { subject, .. } => f
                .debug_struct("RelationAttribution::Subject")
                .field("subject", subject)
                .finish_non_exhaustive(),
            Self::Sealed { subject, .. } => f
                .debug_struct("RelationAttribution::Sealed")
                .field("subject", subject)
                .finish_non_exhaustive(),
            Self::Tenant { .. } => f.write_str("RelationAttribution::Tenant"),
            Self::Unattributed => f.write_str("RelationAttribution::Unattributed"),
        }
    }
}

impl RelationAttribution<'_> {
    /// The subject this attribution names, or `None`.
    #[must_use]
    pub fn subject(&self) -> Option<SubjectId> {
        match self {
            Self::Subject { subject, .. } => Some(*subject),
            Self::Sealed { subject, .. } => *subject,
            Self::Tenant { .. } | Self::Unattributed => None,
        }
    }
}

/// The reserved id retained in the relation row binding's memory slot.
const RELATION_PROPERTIES_SLOT: [u8; 16] = [0xFF; 16];

/// The associated data a relation's sealed properties authenticate: the
/// scope-qualified relation row.
///
/// Bound to the space, the relation id, the contributing subject and the
/// instant the relation was extracted, so a ciphertext cannot be
/// relocated to another row, subject, space or instant and still open.
pub struct RelationAad(RowAad);

impl RelationAad {
    /// `subject` is the row's subject column: `None` for a
    /// knowledge-space row, whose properties are under the space-level
    /// payload key.
    #[must_use]
    pub fn new(
        scope: RowScope,
        relation_id: RelationId,
        subject: Option<SubjectId>,
        extracted_at_unix_nanos: u64,
    ) -> Self {
        let mut row = String::with_capacity(160);
        push_hex(&mut row, &scope.space_id_bytes);
        row.push(':');
        push_hex(&mut row, &relation_id.to_bytes());
        row.push(':');
        match subject {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push(':');
        push_hex(&mut row, &RELATION_PROPERTIES_SLOT);
        row.push(':');
        row.push_str(&extracted_at_unix_nanos.to_string());
        Self(RowAad::new(
            scope.namespace_id.to_string(),
            row,
            "brain:relation-properties",
        ))
    }

    /// The associated data a stored row's own columns imply.
    #[must_use]
    pub fn of_row(scope: RowScope, id: RelationId, m: &RelationMetadata) -> Self {
        Self::new(scope, id, m.asserted_by(), m.extracted_at_unix_nanos)
    }
}

/// Seal a relation's properties under the key the row's scope and
/// attribution imply, bound to the scope-qualified relation row.
///
/// `scope` is the gate, and it is checked in both directions. A row in
/// the namespace's reserved knowledge space names no contributing end
/// user and takes [`RelationAttribution::Tenant`]; a row in any other
/// space names one and may not take `Tenant`. Neither mismatch is
/// reconciled: the first would make one end user's erasure destroy the
/// tenant's assertion, the second would put an end user's own content
/// beyond the reach of every erasure.
///
/// On a live write, an empty blob seals to `None`: a row with no properties stores no
/// ciphertext, so an open never has to distinguish "no properties" from
/// "properties that will not open". Replay copies the supplied ciphertext.
///
/// # Errors
/// [`RelationPropertyError::Unattributed`] when a non-empty blob arrives
/// with no subject and no knowledge space to seal it under;
/// [`RelationPropertyError::SubjectInKnowledgeSpace`] and
/// [`RelationPropertyError::TenantOutsideKnowledgeSpace`] for the two
/// scope mismatches; [`RelationPropertyError::Key`] when the key the row
/// names is absent or destroyed.
pub fn seal_relation_properties(
    scope: RowScope,
    relation_id: RelationId,
    extracted_at_unix_nanos: u64,
    properties: &[u8],
    attribution: &RelationAttribution<'_>,
) -> Result<Option<MentionSeal>, RelationPropertyError> {
    let knowledge = scope.is_knowledge_space();
    match attribution {
        RelationAttribution::Sealed {
            subject,
            properties,
        } => {
            if subject.is_some() && knowledge {
                return Err(RelationPropertyError::SubjectInKnowledgeSpace);
            }
            match (properties, subject) {
                (Some(MentionSeal::Subject(_)), None) | (Some(MentionSeal::Space(_)), Some(_)) => {
                    Err(RelationPropertyError::Key(MentionKeyError::VariantMismatch))
                }
                (Some(MentionSeal::Space(_)), None) if !knowledge => {
                    Err(RelationPropertyError::TenantOutsideKnowledgeSpace)
                }
                _ => Ok(properties.cloned()),
            }
        }
        RelationAttribution::Unattributed => {
            if properties.is_empty() {
                Ok(None)
            } else {
                Err(RelationPropertyError::Unattributed)
            }
        }
        RelationAttribution::Tenant { keys } => {
            if !knowledge {
                return Err(RelationPropertyError::TenantOutsideKnowledgeSpace);
            }
            if properties.is_empty() {
                return Ok(None);
            }
            let aad = RelationAad::new(scope, relation_id, None, extracted_at_unix_nanos);
            Ok(Some(MentionSeal::Space(
                keys.seal_space_payload(&aad.0, properties)?,
            )))
        }
        RelationAttribution::Subject { subject, keys } => {
            if knowledge {
                return Err(RelationPropertyError::SubjectInKnowledgeSpace);
            }
            if properties.is_empty() {
                return Ok(None);
            }
            let aad = RelationAad::new(scope, relation_id, Some(*subject), extracted_at_unix_nanos);
            Ok(Some(MentionSeal::Subject(
                keys.seal_subject_payload(*subject, &aad.0, properties)?,
            )))
        }
    }
}

/// Open a stored relation's properties.
///
/// `Ok(None)` means the row carries none. An error means the row carries
/// properties that this key source cannot open — which is what erasure
/// leaves behind, and is deliberately distinguishable from their
/// absence.
///
/// # Errors
/// [`MentionKeyError::NoSubjectKey`] once the contributing subject's key
/// is destroyed, [`MentionKeyError::Unreadable`] for a ciphertext that
/// belongs to another row.
pub fn relation_properties(
    keys: &dyn SubjectDataKeys,
    scope: RowScope,
    id: RelationId,
    m: &RelationMetadata,
) -> Result<Option<Zeroizing<Vec<u8>>>, MentionKeyError> {
    let Some(sealed) = m.sealed_properties.as_ref() else {
        return Ok(None);
    };
    let subject = m.asserted_by();
    let aad = RelationAad::new(scope, id, subject, m.extracted_at_unix_nanos);
    match (subject, sealed) {
        (Some(subject), MentionSeal::Subject(sealed)) => {
            keys.open_subject_payload(subject, &aad.0, sealed).map(Some)
        }
        (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad.0, sealed).map(Some),
        (Some(_), MentionSeal::Space(_)) | (None, MentionSeal::Subject(_)) => {
            Err(MentionKeyError::VariantMismatch)
        }
    }
}

// ---------------------------------------------------------------------------
// Status flags.
// ---------------------------------------------------------------------------

/// Bits in [`RelationMetadata::flags`].
pub mod relation_flags {
    /// Bit 0: the relation row has moved to the archive segment with the
    /// text of the memory that evidenced it. Still restorable for as
    /// long as the grace window lasts, which is why an archived row is
    /// not a deleted one.
    pub const ARCHIVED: u32 = 1 << 0;

    /// Bits 1..=31 reserved.
    pub const RESERVED_MASK: u32 = !ARCHIVED;
}

// ---------------------------------------------------------------------------
// Sidecar value type.
// ---------------------------------------------------------------------------

/// Per-relation metadata that doesn't fit in the unified edge row's
/// `EdgeData`. The `from` / `to` endpoints are duplicated here so a
/// `RelationId`-keyed lookup can rebuild the full `Relation` without
/// scanning the edge table.
///
/// `from_tag` / `to_tag` are the 1-byte `NodeRef` discriminator
/// (`0` = Memory, `1` = Entity); paired with `from_bytes` / `to_bytes`
/// they encode the full `NodeRef`. The split is a side-effect of
/// rkyv's `check_bytes` mode rejecting nested enums on the bytes-of
/// fast path.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct RelationMetadata {
    /// Owning namespace (tenant) — the outer half of the
    /// `(namespace, space)` scope key. Required; stamped from the
    /// caller's scope at create time (fail-closed by construction).
    pub namespace_id: u32,
    /// Owning space (app) — the inner half of the scope key.
    pub space_id_bytes: [u8; 16],
    /// Conversation/run this relation was extracted from — the REAL
    /// per-utterance `session_id`, copied from the source memory (or the
    /// explicit `RELATION_CREATE` request). `0` means the relation carries
    /// no session, and a filter naming a session never admits it.
    ///
    /// A GROUPING column, not an isolation boundary: `(namespace, space)`
    /// alone is the tenant wall. [`RELATIONS_BY_SESSION_TABLE`] keys on
    /// this value below that prefix, so a session-scoped read ranges over
    /// one session inside one tenant.
    pub session_id: u64,
    pub from_tag: u8,
    pub from_bytes: [u8; 16],
    pub to_tag: u8,
    pub to_bytes: [u8; 16],
    pub relation_type_id: u32,
    open_label: Option<StoredOpenLabel>,
    #[rkyv(with = qualification_codec::PolarityTag)]
    polarity: Polarity,
    #[rkyv(with = qualification_codec::ModalityTag)]
    modality: Modality,
    pub chain_root_bytes: [u8; 16],
    /// The subject whose memory asserted this relation. Its data key is
    /// the only key that opens `sealed_properties`, and destroying that
    /// key is what makes the properties unrecoverable everywhere.
    ///
    /// Plaintext beside the other scope columns, because the enumeration
    /// an erasure walks is keyed on it: erasure must be able to find the
    /// rows it has made unreadable.
    ///
    /// `None` on a knowledge-space row, whose assertion is the tenant's
    /// and whose properties are under the space-level payload key, and on
    /// a row written by a path that cannot name a contributing subject —
    /// which carries no properties at all.
    pub asserted_by_bytes: Option<[u8; 16]>,
    /// The properties, sealed under the key `asserted_by_bytes` names —
    /// the contributing subject's data key, or the space-level payload
    /// key on a knowledge-space row — and bound to this row's
    /// scope-qualified id. `None` when the row has no properties.
    pub sealed_properties: Option<MentionSeal>,
    pub version: u32,
    pub confidence: f32,
    pub extractor_id: u32,
    pub extracted_at_unix_nanos: u64,
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    pub superseded_by_bytes: Option<[u8; 16]>,
    pub supersedes_bytes: Option<[u8; 16]>,
    pub evidence_inline: Vec<[u8; 16]>,
    pub tombstoned: u8,
    pub tombstoned_at_unix_nanos: Option<u64>,
    pub is_current: u8,
    pub is_symmetric: u8,
    /// Status bits; see [`relation_flags`]. `ARCHIVED` is set when a
    /// `FORGET` of an evidencing memory moves this row to the archive.
    pub flags: u32,
}

/// An open label as stored: text, definition, the projected role's slot tag
/// and name, and the canonical predicate the edge states.
pub type StoredRole = (u8, Option<String>);
type StoredOpenLabel = (
    String,
    String,
    Option<StoredRole>,
    Option<StoredRole>,
    Option<u32>,
);

fn stored_role(role: &RelationRole) -> StoredRole {
    (role.slot().tag(), role.name().map(str::to_owned))
}

fn open_role((tag, name): &StoredRole) -> Option<RelationRole> {
    RelationRole::new(
        GenericRelationSlot::from_tag(*tag)?,
        name.as_deref().map(Into::into),
    )
    .ok()
}

fn stored_open_label(label: &OpenRelationLabel) -> StoredOpenLabel {
    (
        label.text.clone(),
        label.definition.clone(),
        label.role.as_ref().map(stored_role),
        label.source_role.as_ref().map(stored_role),
        label.predicate.map(PredicateId::raw),
    )
}

impl RelationMetadata {
    pub fn assertion_roles(&self) -> Option<(u32, &StoredRole, &StoredRole)> {
        let (_, _, to, from, predicate) = self.open_label.as_ref()?;
        Some(((*predicate)?, from.as_ref()?, to.as_ref()?))
    }

    pub fn open_label(&self) -> Option<OpenRelationLabel> {
        self.open_label
            .as_ref()
            .map(
                |(text, definition, role, source_role, predicate)| OpenRelationLabel {
                    text: text.clone(),
                    definition: definition.clone(),
                    role: role.as_ref().and_then(open_role),
                    source_role: source_role.as_ref().and_then(open_role),
                    predicate: predicate.map(PredicateId::from),
                },
            )
    }

    /// Whether the row's label names the same relation as `label`: projected
    /// labels by canonical predicate and role, authored labels by every field.
    pub fn matches_open_label(&self, label: Option<&OpenRelationLabel>) -> bool {
        match (self.open_label(), label) {
            (None, None) => true,
            (Some(stored), Some(label)) => stored.same_relation(label),
            _ => false,
        }
    }

    pub fn same_open_label(&self, other: &Self) -> bool {
        self.matches_open_label(other.open_label().as_ref())
    }

    /// The row labelled as `other` is.
    #[must_use]
    pub fn with_open_label_of(mut self, other: &Self) -> Self {
        self.open_label.clone_from(&other.open_label);
        self
    }

    /// Decode the source endpoint of this relation row.
    ///
    /// # Errors
    /// Returns [`NodeRefError`] if the stored discriminant is not a
    /// known [`NodeRef`] variant — only possible on corrupted rows.
    ///
    /// [`NodeRefError`]: brain_core::NodeRefError
    pub fn source_node(&self) -> Result<NodeRef, brain_core::NodeRefError> {
        let mut bytes = [0u8; 17];
        bytes[0] = self.from_tag;
        bytes[1..].copy_from_slice(&self.from_bytes);
        NodeRef::from_bytes(bytes)
    }

    /// Decode the destination endpoint of this relation row.
    ///
    /// # Errors
    /// Returns [`NodeRefError`] if the stored discriminant is not a
    /// known [`NodeRef`] variant — only possible on corrupted rows.
    ///
    /// [`NodeRefError`]: brain_core::NodeRefError
    pub fn target_node(&self) -> Result<NodeRef, brain_core::NodeRefError> {
        let mut bytes = [0u8; 17];
        bytes[0] = self.to_tag;
        bytes[1..].copy_from_slice(&self.to_bytes);
        NodeRef::from_bytes(bytes)
    }

    #[must_use]
    pub fn chain_root(&self) -> RelationId {
        RelationId::from(self.chain_root_bytes)
    }

    /// The owning namespace (tenant) of this relation.
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        NamespaceId::from(self.namespace_id)
    }

    /// The owning space of this relation.
    #[must_use]
    pub fn space_id(&self) -> SpaceId {
        SpaceId::from(self.space_id_bytes)
    }

    /// The `(namespace, space)` scope this relation belongs to.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.namespace_id, self.space_id_bytes)
    }

    /// The conversation/run this relation was extracted from.
    #[must_use]
    pub fn session(&self) -> brain_core::SessionId {
        brain_core::SessionId::from(self.session_id)
    }

    /// The subject whose memory asserted this relation, or `None` on a
    /// knowledge-space row and on a row written with no attribution.
    #[must_use]
    pub fn asserted_by(&self) -> Option<SubjectId> {
        self.asserted_by_bytes.map(SubjectId::from_bytes)
    }

    /// Whether this row carries sealed properties. A predicate over the
    /// row's shape, so it answers after the key that opens them is gone.
    #[must_use]
    pub fn has_properties(&self) -> bool {
        self.sealed_properties.is_some()
    }

    /// Project the `(from, to)` pair as [`EntityId`]s. Returns `None`
    /// if either endpoint is not an `Entity` — typed-graph
    /// relations canonically have entity endpoints; a Memory endpoint
    /// indicates a future mention-style typed relation.
    #[must_use]
    pub fn entity_endpoints(&self) -> Option<(EntityId, EntityId)> {
        match (self.source_node().ok()?, self.target_node().ok()?) {
            (NodeRef::Entity(a), NodeRef::Entity(b)) => Some((a, b)),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_current(&self) -> bool {
        self.is_current != 0
    }

    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric != 0
    }

    #[must_use]
    pub fn is_tombstoned(&self) -> bool {
        self.tombstoned != 0
    }

    #[must_use]
    pub const fn polarity(&self) -> Polarity {
        self.polarity
    }

    #[must_use]
    pub const fn modality(&self) -> Modality {
        self.modality
    }
}

impl_redb_rkyv_value!(RelationMetadata, "brain_metadata::RelationMetadata");

/// Codec for a retained relation sidecar. Properties retain the same sealed
/// representation and row binding as the current sidecar.
pub struct RelationVersion;

impl RelationVersion {
    pub fn open(
        image: &crate::VersionImage<'_>,
    ) -> Result<RelationMetadata, crate::VersionStoreError> {
        let header = image.header();
        let id = header.id();
        let crate::VersionRow::Relation(relation) = id.row() else {
            return Err(crate::VersionStoreError::Corrupt("expected relation image"));
        };
        let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(image.payload().len());
        aligned.extend_from_slice(image.payload());
        let (key, row) =
            rkyv::from_bytes::<([u8; 16], RelationMetadata), rkyv::rancor::Error>(&aligned)
                .map_err(crate::snapshot::version_storage_error)?;
        if key != relation.to_bytes()
            || row.scope() != id.scope()
            || row.version_validity() != header.validity()
            || row.version_disposition() != header.disposition()
        {
            return Err(crate::VersionStoreError::Corrupt("relation image identity"));
        }
        Ok(row)
    }

    pub fn publish(
        writer: &mut crate::VersionWriter<'_>,
        record: crate::RecordStamp,
        relation: RelationId,
        row: RelationMetadata,
    ) -> Result<(), crate::VersionStoreError> {
        let validity = row.version_validity();
        let disposition = row.version_disposition();
        let archive = rkyv::to_bytes::<rkyv::rancor::Error>(&(relation.to_bytes(), row))
            .map_err(crate::snapshot::version_storage_error)?;
        writer.put_changed(
            record,
            crate::VersionRow::Relation(relation),
            validity,
            disposition,
            &archive,
        )
    }
}

impl RelationMetadata {
    /// End the effective region where the successor displaces this relation.
    /// An earlier stated end leaves its original gap.
    pub fn close_validity_at(&mut self, successor_start: u64) {
        let end = self
            .valid_from_unix_nanos
            .map_or(successor_start, |start| start.max(successor_start));
        self.valid_to_unix_nanos = Some(
            self.valid_to_unix_nanos
                .map_or(end, |end_before| end_before.min(end)),
        );
    }

    fn version_validity(&self) -> brain_core::nodes::relation::ValidityInterval {
        brain_core::nodes::relation::ValidityInterval::stored(
            self.valid_from_unix_nanos,
            self.valid_to_unix_nanos,
        )
    }

    fn version_disposition(&self) -> crate::VersionDisposition {
        use crate::{VersionDisposition, VersionRow};
        if self.is_tombstoned() || self.flags & relation_flags::ARCHIVED != 0 {
            VersionDisposition::Tombstone {
                reason: self.tombstoned,
            }
        } else if let Some(next) = self.superseded_by_bytes {
            VersionDisposition::Superseded {
                by: VersionRow::Relation(RelationId::from_bytes(next)),
            }
        } else {
            VersionDisposition::Value
        }
    }
}

mod qualification_codec {
    use brain_core::nodes::assertion::{Modality, Polarity};

    #[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
    #[rkyv(remote = Polarity)]
    pub enum PolarityTag {
        Affirmed,
        Denied,
    }

    impl From<PolarityTag> for Polarity {
        fn from(tag: PolarityTag) -> Self {
            match tag {
                PolarityTag::Affirmed => Self::Affirmed,
                PolarityTag::Denied => Self::Denied,
            }
        }
    }

    #[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
    #[rkyv(remote = Modality)]
    pub enum ModalityTag {
        Actual,
        Habitual,
        Planned,
        Scheduled,
        Hypothetical,
        Permitted,
        Desired,
        Possible,
        Expected,
        Required,
        Counterfactual,
        Recommended,
        Asked,
    }

    impl From<ModalityTag> for Modality {
        fn from(tag: ModalityTag) -> Self {
            match tag {
                ModalityTag::Actual => Self::Actual,
                ModalityTag::Habitual => Self::Habitual,
                ModalityTag::Planned => Self::Planned,
                ModalityTag::Scheduled => Self::Scheduled,
                ModalityTag::Hypothetical => Self::Hypothetical,
                ModalityTag::Permitted => Self::Permitted,
                ModalityTag::Desired => Self::Desired,
                ModalityTag::Possible => Self::Possible,
                ModalityTag::Expected => Self::Expected,
                ModalityTag::Required => Self::Required,
                ModalityTag::Counterfactual => Self::Counterfactual,
                ModalityTag::Recommended => Self::Recommended,
                ModalityTag::Asked => Self::Asked,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Projections — Relation (brain-core) ↔ RelationMetadata (rkyv row).
// ---------------------------------------------------------------------------

/// `Relation → RelationMetadata`. Derives the `is_current` byte from
/// `superseded_by / tombstoned` only — validity-window timing is left
/// to query-time.
///
/// Seals `r.properties_blob` under the key `scope` and `attribution`
/// imply; the plaintext never reaches the row.
///
/// # Errors
/// As [`seal_relation_properties`]: properties with no key to go under
/// are refused, a subject and a knowledge space together are refused,
/// and a subject whose key is absent or destroyed cannot seal.
pub fn metadata_from_relation(
    r: &Relation,
    scope: RowScope,
    attribution: &RelationAttribution<'_>,
) -> Result<RelationMetadata, RelationPropertyError> {
    let is_current = u8::from(!r.tombstoned && r.superseded_by.is_none());
    let evidence_inline: Vec<[u8; 16]> = r.evidence.iter().map(|m| m.to_be_bytes()).collect();
    let sealed_properties = seal_relation_properties(
        scope,
        r.id,
        r.extracted_at_unix_nanos,
        &r.properties_blob,
        attribution,
    )?;

    Ok(RelationMetadata {
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
        // Default session; `relation_create`/`relation_supersede` stamp the
        // real per-utterance session onto the row after building it (the
        // brain-core `Relation` carries no session slot).
        session_id: brain_core::SessionId::NONE.raw(),
        from_tag: NodeRef::Entity(r.from_entity).tag(),
        from_bytes: r.from_entity.to_bytes(),
        to_tag: NodeRef::Entity(r.to_entity).tag(),
        to_bytes: r.to_entity.to_bytes(),
        relation_type_id: r.relation_type.raw(),
        open_label: r.open_label.as_ref().map(stored_open_label),
        polarity: r.polarity,
        modality: r.modality,
        chain_root_bytes: r.chain_root.to_bytes(),
        asserted_by_bytes: attribution.subject().map(SubjectId::to_bytes),
        sealed_properties,
        version: r.version,
        confidence: r.confidence,
        extractor_id: r.extractor_id.raw(),
        extracted_at_unix_nanos: r.extracted_at_unix_nanos,
        valid_from_unix_nanos: r.valid_from_unix_nanos,
        valid_to_unix_nanos: r.valid_to_unix_nanos,
        superseded_by_bytes: r.superseded_by.map(RelationId::to_bytes),
        supersedes_bytes: r.supersedes.map(RelationId::to_bytes),
        evidence_inline,
        tombstoned: u8::from(r.tombstoned),
        tombstoned_at_unix_nanos: r.tombstoned_at_unix_nanos,
        is_current,
        is_symmetric: u8::from(r.is_symmetric),
        flags: 0,
    })
}

/// `(RelationId, RelationMetadata) → Relation`, **shape only**. The
/// `id` is supplied separately because the sidecar table key carries the
/// authoritative `RelationId`.
///
/// `properties_blob` comes back empty, always: the properties are
/// payload under the contributing subject's data key, and a projection
/// takes no key. This is what keeps the row enumerable after an erasure
/// — the shape of a relation whose subject has been erased reads
/// exactly like the shape of one whose has not, which is what lets
/// erasure find what to remove. [`relation_with_properties`] is the
/// keyed projection.
#[must_use]
pub fn relation_from_metadata(id: RelationId, m: &RelationMetadata) -> Relation {
    let (from_entity, to_entity) = m
        .entity_endpoints()
        .unwrap_or_else(|| (EntityId::from_bytes([0; 16]), EntityId::from_bytes([0; 16])));
    let evidence: Vec<MemoryId> = m
        .evidence_inline
        .iter()
        .map(|b| MemoryId::from_be_bytes(*b))
        .collect();
    Relation {
        id,
        relation_type: RelationTypeId::from(m.relation_type_id),
        open_label: m.open_label(),
        from_entity,
        to_entity,
        polarity: m.polarity(),
        modality: m.modality(),
        properties_blob: Vec::new(),
        confidence: m.confidence,
        evidence,
        extractor_id: ExtractorId::from(m.extractor_id),
        extracted_at_unix_nanos: m.extracted_at_unix_nanos,
        asserted_by: m.asserted_by(),
        valid_from_unix_nanos: m.valid_from_unix_nanos,
        valid_to_unix_nanos: m.valid_to_unix_nanos,
        version: m.version,
        superseded_by: m.superseded_by_bytes.map(RelationId::from),
        supersedes: m.supersedes_bytes.map(RelationId::from),
        chain_root: m.chain_root(),
        tombstoned: m.is_tombstoned(),
        tombstoned_at_unix_nanos: m.tombstoned_at_unix_nanos,
        is_symmetric: m.is_symmetric(),
    }
}

/// `(RelationId, RelationMetadata) → Relation` with its properties
/// opened under the contributing subject's data key.
///
/// # Errors
/// As [`relation_properties`]: once the contributing subject's key is
/// destroyed this refuses, where [`relation_from_metadata`] still
/// renders the shape.
pub fn relation_with_properties(
    keys: &dyn SubjectDataKeys,
    scope: RowScope,
    id: RelationId,
    m: &RelationMetadata,
) -> Result<Relation, MentionKeyError> {
    let properties = relation_properties(keys, scope, id, m)?;
    let mut r = relation_from_metadata(id, m);
    r.properties_blob = properties.map(|p| p.to_vec()).unwrap_or_default();
    Ok(r)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity_mention::{InMemoryEntityKeys, KEY_LEN};
    use crate::tables::fresh_db;
    use brain_core::Relation;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    /// Fixed test scope: system namespace + a stable test space.
    fn test_scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn subject() -> SubjectId {
        SubjectId::from_bytes([0x33; 16])
    }

    /// A key source holding [`subject`]'s data key.
    fn keys() -> InMemoryEntityKeys {
        let mut k = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
        k.mint_subject(subject()).unwrap();
        k
    }

    fn sample_relation() -> Relation {
        let id = RelationId::new();
        Relation::new_root(
            id,
            RelationTypeId::from(3),
            EntityId::new(),
            EntityId::new(),
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            false,
        )
    }

    fn with_properties(blob: &[u8]) -> Relation {
        let mut r = sample_relation();
        r.properties_blob = blob.to_vec();
        r
    }

    #[test]
    fn sidecar_metadata_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let r = sample_relation();
        let row =
            metadata_from_relation(&r, test_scope(), &RelationAttribution::Unattributed).unwrap();
        let key = r.id.to_bytes();

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(RELATION_METADATA_TABLE).unwrap();
            t.insert(&key, &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got, row);
        assert!(got.is_current());
        assert!(!got.is_symmetric());

        let back = relation_from_metadata(r.id, &got);
        assert_eq!(back, r);
    }

    #[test]
    fn endpoint_projection_recovers_entity_pair() {
        let r = sample_relation();
        let row =
            metadata_from_relation(&r, test_scope(), &RelationAttribution::Unattributed).unwrap();
        let (a, b) = row.entity_endpoints().unwrap();
        assert_eq!(a, r.from_entity);
        assert_eq!(b, r.to_entity);
    }

    #[test]
    fn a_rows_properties_never_reach_the_row_in_the_clear() {
        // The plaintext blob is nowhere in the stored row's bytes: what
        // is there is a ciphertext under the contributing subject's key.
        let k = keys();
        let r = with_properties(b"since=2024-03-01;weight=0.80");
        let row = metadata_from_relation(
            &r,
            test_scope(),
            &RelationAttribution::Subject {
                subject: subject(),
                keys: &k,
            },
        )
        .unwrap();

        let bytes = <RelationMetadata as redb::Value>::as_bytes(&row);
        assert!(
            !bytes
                .windows(r.properties_blob.len())
                .any(|w| w == r.properties_blob.as_slice()),
            "the properties plaintext is present in the encoded row"
        );
        assert!(row.has_properties());
        assert_eq!(row.asserted_by(), Some(subject()));
        assert_eq!(
            relation_properties(&k, test_scope(), r.id, &row)
                .unwrap()
                .map(|p| p.to_vec()),
            Some(r.properties_blob.clone()),
        );
    }

    #[test]
    fn relation_properties_use_the_relation_payload_domain() {
        let keys = keys();
        let relation = with_properties(b"relation-properties");
        let scope = test_scope();
        let row = metadata_from_relation(
            &relation,
            scope,
            &RelationAttribution::Subject {
                subject: subject(),
                keys: &keys,
            },
        )
        .unwrap();
        let MentionSeal::Subject(ciphertext) = row.sealed_properties.as_ref().unwrap() else {
            panic!("subject relation properties use the subject key");
        };
        let mention_aad = crate::tables::entity_mention::MentionAad::stable(
            scope,
            EntityId::from_bytes(relation.id.to_bytes()),
            Some(subject()),
            relation.extracted_at_unix_nanos,
            crate::tables::entity_mention::MentionSequence::FIRST,
        );
        assert_eq!(
            keys.open_subject_payload(subject(), mention_aad.as_row_aad(), ciphertext),
            Err(MentionKeyError::Unreadable),
        );
        assert_eq!(
            relation_properties(&keys, scope, relation.id, &row)
                .unwrap()
                .unwrap()
                .as_slice(),
            relation.properties_blob,
        );
    }

    #[test]
    fn properties_do_not_open_under_another_row_subject_space_or_instant() {
        // The seal is bound to the scope-qualified relation row, so a
        // ciphertext relocated to any other row fails to open rather
        // than decrypting as that row's properties.
        let mut k = keys();
        let other_subject = SubjectId::from_bytes([0x44; 16]);
        k.mint_subject(other_subject).unwrap();
        let r = with_properties(b"weight=0.80");
        let row = metadata_from_relation(
            &r,
            test_scope(),
            &RelationAttribution::Subject {
                subject: subject(),
                keys: &k,
            },
        )
        .unwrap();
        let sealed = row.sealed_properties.clone().unwrap();

        let other_scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        let cases: [(&str, RowScope, RelationId, SubjectId, u64); 4] = [
            (
                "another row",
                test_scope(),
                RelationId::new(),
                subject(),
                r.extracted_at_unix_nanos,
            ),
            (
                "another subject",
                test_scope(),
                r.id,
                other_subject,
                r.extracted_at_unix_nanos,
            ),
            (
                "another space",
                other_scope,
                r.id,
                subject(),
                r.extracted_at_unix_nanos,
            ),
            (
                "another instant",
                test_scope(),
                r.id,
                subject(),
                r.extracted_at_unix_nanos + 1,
            ),
        ];
        for (what, scope, id, subj, at) in cases {
            let mut moved = row.clone();
            moved.asserted_by_bytes = Some(subj.to_bytes());
            moved.extracted_at_unix_nanos = at;
            moved.sealed_properties = Some(sealed.clone());
            assert_eq!(
                relation_properties(&k, scope, id, &moved).err(),
                Some(MentionKeyError::Unreadable),
                "a relation's properties opened under {what}"
            );
        }
    }

    #[test]
    fn destroying_the_contributing_subjects_key_leaves_the_shape_enumerable() {
        // Erasure phase 1 as the relation row sees it: the properties
        // are unrecoverable and every plaintext scope column is intact,
        // because erasure has to be able to find what to remove.
        let mut k = keys();
        let r = with_properties(b"since=2024-03-01");
        let row = metadata_from_relation(
            &r,
            test_scope(),
            &RelationAttribution::Subject {
                subject: subject(),
                keys: &k,
            },
        )
        .unwrap();
        assert!(relation_properties(&k, test_scope(), r.id, &row).is_ok());

        assert!(k.destroy_subject(subject()));
        assert_eq!(
            relation_properties(&k, test_scope(), r.id, &row).err(),
            Some(MentionKeyError::NoSubjectKey),
        );
        assert_eq!(
            relation_with_properties(&k, test_scope(), r.id, &row).err(),
            Some(MentionKeyError::NoSubjectKey),
        );

        // The shape is still there, and still says which subject held it.
        assert_eq!(row.asserted_by(), Some(subject()));
        assert!(row.has_properties());
        assert_eq!(row.scope(), test_scope());
        assert_eq!(row.entity_endpoints(), Some((r.from_entity, r.to_entity)));
        assert_eq!(row.session(), brain_core::SessionId::NONE);
        let shape = relation_from_metadata(r.id, &row);
        assert_eq!(shape.relation_type, r.relation_type);
        assert!(
            shape.properties_blob.is_empty(),
            "the shape projection renders no properties, with or without a key"
        );
    }

    #[test]
    fn properties_with_no_contributing_subject_are_refused_not_stored() {
        // There is no key to seal them under, so storing them would
        // leave them readable in a snapshot after every key is gone.
        let r = with_properties(b"weight=0.80");
        assert_eq!(
            metadata_from_relation(&r, test_scope(), &RelationAttribution::Unattributed).err(),
            Some(RelationPropertyError::Unattributed),
        );

        // A row with no properties needs no subject.
        let bare = sample_relation();
        let row = metadata_from_relation(&bare, test_scope(), &RelationAttribution::Unattributed)
            .unwrap();
        assert!(!row.has_properties() && row.asserted_by().is_none());
    }

    #[test]
    fn a_subject_whose_key_is_gone_cannot_seal_new_properties() {
        let mut k = keys();
        assert!(k.destroy_subject(subject()));
        let r = with_properties(b"weight=0.80");
        assert_eq!(
            metadata_from_relation(
                &r,
                test_scope(),
                &RelationAttribution::Subject {
                    subject: subject(),
                    keys: &k,
                },
            )
            .err(),
            Some(RelationPropertyError::Key(MentionKeyError::NoSubjectKey)),
        );
    }

    #[test]
    fn an_attribution_does_not_render_its_keys() {
        let k = keys();
        let shown = format!(
            "{:?}",
            RelationAttribution::Subject {
                subject: subject(),
                keys: &k,
            }
        );
        assert!(shown.contains("subject"), "{shown}");
        assert!(!shown.contains("5a"), "{shown}");
        assert_eq!(
            format!("{:?}", RelationAttribution::Unattributed),
            "RelationAttribution::Unattributed"
        );
    }

    #[test]
    fn evidence_index_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rel_id = RelationId::new();
        let mem = [7u8; 16];
        let s = test_scope();
        let key = (s.namespace_id, s.space_id_bytes, mem, rel_id.to_bytes());

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
            t.insert(&key, &()).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        assert!(t.get(&key).unwrap().is_some());
    }
}
