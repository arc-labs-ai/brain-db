//! Typed CRUD over the entity tables.
//!
//! Free functions over [`redb::ReadTransaction`] /
//! [`redb::WriteTransaction`]. Callers compose them inside their own
//! redb transactions — that matters when callers need multi-table
//! atomicity (HNSW insert + trigram write + this CRUD in a single txn).
//!
//! ## An entity's name is not on the entity
//!
//! An entity row is an identity row: id, type, name tag, optional
//! `kb_ref`. Every spelling lives on a per-subject **mention**, payload
//! under that subject's data key. So:
//!
//! - **Creating** an entity records its first mention, and an entity
//!   can never exist without one having been recorded.
//! - **Reading** an entity needs the keyring: a read renders the entity
//!   by its earliest surviving stated spelling, with resolved spellings as
//!   fallback. Equal record instants are ordered
//!   by normalized spelling, raw spelling bytes, then stable subject identity;
//!   insertion sequence never selects the canonical name. An entity with no
//!   surviving citation is returned **unnamed**.
//! - **Resolving** a name goes through the name tag — a keyed digest of
//!   `(entity type, normalised name)` under the space key — never
//!   through a stored name. Two spellings that normalise alike are one
//!   entity; the constraint cannot distinguish them and no exact-match
//!   form of it is offered.
//!
//! ## Out of scope
//!
//! - Trigram index writes ([`super::trigram`] owns the table; this
//!   module calls it so a mention's spelling and its trigrams land in
//!   one transaction).
//! - Entity HNSW writes.
//! - Merge / unmerge ([`super::merge`]).
//! - Wire protocol.
//! - The lifecycle events ([`super::lifecycle`]).
//!
//! ## Atomicity
//!
//! Every write function operates inside the caller-supplied
//! `WriteTransaction`. A single redb transaction therefore covers:
//!
//! - The primary row in [`ENTITIES_TABLE`].
//! - The uniqueness index ([`ENTITY_BY_NAME_TAG_TABLE`]).
//! - The alias-tag index ([`ENTITY_ALIAS_TAGS_TABLE`]).
//! - The mention and its two enumeration indexes.
//!
//! Callers must call `wtxn.commit()` themselves.

use crate::space_stats::GraphRowTable;
use std::collections::{BTreeMap, HashSet};
use std::ops::Bound;

use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::SpanId;
use brain_core::nodes::entity::AliasEvidence;
use brain_core::{Entity, EntityId, EntityTypeId, MemoryId, SessionId, VECTOR_DIM};
use redb::{ReadTransaction, ReadableTable, Table, WriteTransaction};

use crate::assertion_ports::AdmissionInput;
use crate::tables::entity::{
    flags, kind_vote_key, merged_from_bounds, put_alias_binding, put_name_binding,
    remove_name_binding, track_alias_binding, AliasTagKey, ByNameTagKey, ByTypeKey, EntityMetadata,
    IdentityShape, KindEvidence, MergedFromKey, OpenIdentity, RenderedName, ENTITIES_TABLE,
    ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
    ENTITY_KIND_VOTES_TABLE, ENTITY_MERGED_FROM_TABLE, ENTITY_VECTORS_TABLE, ENTITY_VECTOR_BYTES,
};
use crate::tables::entity_mention::{
    citation_key_of_by_session, citations_for_mention_bounds, citations_of_entity_bounds,
    mention_key_of_by_subject, mentions_of_entity_bounds, mentions_of_session_bounds,
    mentions_of_subject_bounds, put_mention_and_citation, AttributeIntent, EntityKeys,
    EntityMentionRow, MentionAad, MentionByMemoryKey, MentionBySessionKey, MentionBySubjectKey,
    MentionCitation, MentionCitationKey, MentionCitationRow, MentionIdentity, MentionKey,
    MentionKeyError, MentionPayload, MentionSequence, MentionSighting, MentionStorageError,
    NameTag, SubjectId, TagGeneration, ENTITY_MENTIONS_BY_MEMORY_TABLE,
    ENTITY_MENTIONS_BY_SUBJECT_TABLE, ENTITY_MENTIONS_TABLE,
    ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use crate::tables::entity_type::ENTITY_TYPES_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

use super::duplicates::{merge_proposal_put, MergeProposal, ProposalRule, SCORE_SCALE};
use super::rotation::TagSnapshot;
use super::subject_names::{subject_name_tag, SUBJECT_NAMES_TABLE};
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// Errors from the entity CRUD layer.
#[derive(thiserror::Error, Debug)]
pub enum EntityOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("entity mention storage invariant failed: {0}")]
    MentionStorage(#[from] MentionStorageError),

    #[error("entity mention citation index refers to missing or mismatched data")]
    MentionIndexCorrupt,

    #[error("entity {0:?} not found")]
    NotFound(EntityId),

    #[error("entity {0:?} is tombstoned")]
    Tombstoned(EntityId),

    #[error("entity was merged into {into:?}")]
    Merged { id: EntityId, into: EntityId },

    /// The entity holds `max` mention rows, including archived rows.
    /// This write would add a row because the subject has no row for the
    /// normalized spelling, even if another subject contributed it.
    /// The refusal writes nothing.
    #[error("entity {entity:?} has the maximum number of mentions ({max})")]
    MentionCap { entity: EntityId, max: usize },

    /// A write was handed an entity that renders unnamed: there is no
    /// spelling to file as its mention.
    #[error("entity {0:?} is unnamed; there is no spelling to record")]
    Unnamed(EntityId),

    /// The `merged_into` redirect chain starting at this entity exceeded
    /// [`MERGE_REDIRECT_MAX_HOPS`] — a corrupted cycle — or the set merged
    /// into it, which a merge bounds, exceeded [`MERGE_FAN_IN_MAX`] entities
    /// or [`MERGE_REDIRECT_MAX_HOPS`] levels. Fail-stop.
    #[error("entity {0:?} merge-redirect chain exceeds the hop cap (cycle?)")]
    MergeRedirectCycle(EntityId),

    #[error("entity type {0:?} is not registered")]
    UnknownEntityType(EntityTypeId),

    /// The name tag for `(entity type, normalised name)` already names
    /// another entity in this space. This **is** the §6b constraint: a
    /// canonical name is unique within `(space, entity type)`, so the
    /// second of two concurrent writes creating "Acme Corp" is refused
    /// and the caller resolves to the existing id.
    ///
    /// The offending name is NOT carried: a tag is engine-internal and
    /// a refusal is not a surface for the name either.
    #[error("name tag for entity_type {type_id:?} already names entity {existing:?}")]
    DuplicateNameTag {
        type_id: EntityTypeId,
        existing: EntityId,
    },

    /// A write or read needed a key the keyring does not hold — the
    /// space key after a purge, or a subject's data key after an
    /// erasure.
    #[error("key: {0}")]
    Key(#[from] MentionKeyError),

    /// Trigram index write/read failure. Forwarded from
    /// [`crate::entity::trigram::TrigramOpError`] when a mention write
    /// or a teardown touches the trigram index transactionally.
    #[error("trigram op: {0}")]
    TrigramOp(#[from] super::trigram::TrigramOpError),

    /// Merge-proposal table failure, forwarded when a tombstone removes the
    /// proposals naming the entity.
    #[error("merge proposal: {0}")]
    MergeProposal(#[from] super::duplicates::MergeProposalError),
}

impl From<crate::open_reference::OpenReferenceError> for EntityOpError {
    fn from(error: crate::open_reference::OpenReferenceError) -> Self {
        use crate::open_reference::OpenReferenceError;
        match error {
            OpenReferenceError::Table(error) => Self::Table(error),
            OpenReferenceError::Storage(error) => Self::Storage(error),
            OpenReferenceError::Version(error) => Self::from(error),
            // A stored key of no known kind is a corrupt index row; a key
            // count past the bound is refused before anything is written.
            error @ (OpenReferenceError::UnknownKeyKind(_)
            | OpenReferenceError::TooManyKeys { .. }) => {
                Self::Storage(crate::snapshot::version_storage_error(error))
            }
        }
    }
}

impl From<crate::space_settlement::SettlementError> for EntityOpError {
    fn from(error: crate::space_settlement::SettlementError) -> Self {
        Self::Storage(crate::snapshot::version_storage_error(error))
    }
}

impl From<crate::VersionStoreError> for EntityOpError {
    fn from(error: crate::VersionStoreError) -> Self {
        match error {
            crate::VersionStoreError::Table(error) => Self::Table(error),
            crate::VersionStoreError::Storage(error) => Self::Storage(error),
            error => Self::Storage(crate::snapshot::version_storage_error(error)),
        }
    }
}

// ---------------------------------------------------------------------------
// Normalization.
// ---------------------------------------------------------------------------

/// Fold spelling for name tagging and cue detection, removing default-ignorable characters.
#[must_use]
pub fn fold_name(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;

    s.chars()
        .filter(|&ch| !brain_core::is_default_ignorable(ch))
        .nfc()
        .collect::<String>()
        .trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Name tags use the Unicode and whitespace fold of the complete spelling.
#[must_use]
pub fn normalize_name(s: &str) -> String {
    fold_name(s)
}

/// The name tag of a raw (un-normalised) spelling under `entity_type`, in
/// tag generation `generation`.
///
/// # Errors
/// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed —
/// after a space or namespace purge no tag is computable at all.
pub fn name_tag_of(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    entity_type: EntityTypeId,
    spelling: &str,
) -> Result<NameTag, EntityOpError> {
    Ok(keys.name_tag(generation, entity_type, &normalize_name(spelling))?)
}

// ---------------------------------------------------------------------------
// Mentions.
// ---------------------------------------------------------------------------

/// One subject's spelling of an entity, as a write supplies it.
///
/// Carries the four plaintext columns a `FORGET` and an erasure
/// enumerate on — subject, session, memory, instant — and the payload
/// those two operations make unreadable.
#[derive(Debug, Clone)]
pub struct MentionWrite {
    /// The subject whose memory supplied the spelling, and the one key
    /// that opens the payload.
    ///
    /// `None` when the name is the tenant's own rather than an end user's:
    /// always in the namespace's reserved knowledge space, and in any other
    /// space for a name written with no end user. It seals under the
    /// space-level payload key, which a space purge destroys and no subject
    /// erasure reaches. A subject is refused in the knowledge space — see
    /// [`entity_mention_record`].
    pub subject: Option<SubjectId>,
    pub session: SessionId,
    /// The memory that cited the entity. A `FORGET` of this memory
    /// archives the mention.
    pub memory_id: MemoryId,
    /// Record-axis instant used to order mentions for rendering.
    pub recorded_at_unix_nanos: u64,
    pub payload: MentionPayload,
}

impl MentionWrite {
    /// A mention that says only how the subject spelled the name.
    #[must_use]
    pub fn named(
        subject: SubjectId,
        session: SessionId,
        memory_id: MemoryId,
        recorded_at_unix_nanos: u64,
        spelling: impl Into<String>,
    ) -> Self {
        Self {
            subject: Some(subject),
            session,
            memory_id,
            recorded_at_unix_nanos,
            payload: MentionPayload::named(spelling),
        }
    }

    /// A mention of a knowledge-space entity: the tenant's own spelling
    /// of the name, under no end user at all.
    ///
    /// Accepted only for an entity in the namespace's reserved knowledge
    /// space, and the only form accepted there.
    #[must_use]
    pub fn tenant_named(
        session: SessionId,
        memory_id: MemoryId,
        recorded_at_unix_nanos: u64,
        spelling: impl Into<String>,
    ) -> Self {
        Self {
            subject: None,
            session,
            memory_id,
            recorded_at_unix_nanos,
            payload: MentionPayload::named(spelling),
        }
    }
}

/// Record one mention of an existing entity.
///
/// Seals the spelling under the key the ENTITY'S OWN SPACE implies,
/// bound to the mention's own scope-qualified key, and extends the
/// resolver structures the spelling implies: a spelling that normalises
/// away from the entity's identity tag becomes an **alias tag**, and its
/// trigrams join the entity's fuzzy set.
///
/// **A mention naming a subject seals under that subject's data key; one
/// naming none is the tenant's and seals under the space-level payload
/// key.** An entity in the namespace's reserved knowledge space takes only
/// tenant mentions: a subject there is refused rather than re-keyed, because
/// one end user's erasure would destroy the whole tenant's name for the
/// entity. An entity in any other space takes both: an end user's spelling
/// names that user, and a spelling written with no end user is the
/// tenant's.
///
/// Each subject has one stable row per normalized spelling. Every citing
/// memory/session and its attribute intent is stored in its own indexed row.
/// Repeating a spelling therefore preserves provenance for earlier sessions;
/// a citation retry updates only that `(spelling, memory)` row.
///
/// # Errors
/// [`EntityOpError::NotFound`] if the entity has no row;
/// [`EntityOpError::MentionCap`] if a distinct mention would exceed the cap;
/// [`EntityOpError::Key`] carrying
/// [`MentionKeyError::SubjectScopeMismatch`] when the write names a subject
/// for a knowledge-space entity, [`MentionKeyError::NoSubjectKey`] if the
/// named subject's data key is not loaded — an erased subject cannot
/// contribute a mention — or [`MentionKeyError::NoSpaceKey`] if the
/// space's payload key is gone for a tenant mention.
pub fn entity_mention_record(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    entity_mention_record_ordered(wtxn, keys, entity_id, mention, MentionOrder::Arrival)
}

/// [`entity_mention_record`], with the spelling taking its place among the
/// entity's spellings by `order`.
pub fn entity_mention_record_ordered(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    let row =
        read_entity_inside_wtxn(wtxn, entity_id)?.ok_or(EntityOpError::NotFound(entity_id))?;
    require_live(&row)?;
    record_mention(wtxn, keys, &row, mention, order)
}

/// Where a mention takes its place among its entity's spellings, and where
/// the kind evidence it carries stands in its space's write order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MentionOrder {
    /// An operator, authored or test write: its spelling ranks by the
    /// mention's record instant, and its kind evidence has no origin.
    Arrival,
    /// A derived mention: its spelling ranks by the instant its source write
    /// was accepted and then its claim place, and its kind evidence by the
    /// claim's origin, so an entity's spellings and kind end the same in any
    /// order derivations commit.
    Origin {
        written_at_unix_nanos: u64,
        claim: brain_core::derivation_order::ClaimOrigin,
    },
}

impl MentionOrder {
    /// The origin of the write the mention was derived from.
    #[must_use]
    pub const fn origin(self) -> Option<brain_core::derivation_order::OriginKey> {
        match self {
            Self::Arrival => None,
            Self::Origin { claim, .. } => Some(claim.origin()),
        }
    }

    fn sighting(self, mention: &MentionWrite) -> MentionSighting {
        match self {
            Self::Arrival => MentionSighting::arrival(mention.recorded_at_unix_nanos),
            Self::Origin {
                written_at_unix_nanos,
                claim,
            } => MentionSighting::derived(written_at_unix_nanos, claim),
        }
    }
}

/// Records `mention`'s spelling as another spelling of `entity`, as the
/// `evidence` class allows. A confirmed spelling is indexed as an alias
/// unless another live entity already holds it, which raises a merge
/// proposal instead, none for a holder review judged distinct from
/// `entity` ([`crate::entity::distinct::judged_distinct`]); a stated one is
/// kept with its memory ([`super::stated_aliases::record_stated_alias`]).
/// Returns whether a mention row was written.
pub fn entity_record_resolved_alias(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity: EntityId,
    evidence: AliasEvidence,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<bool, EntityOpError> {
    match evidence {
        AliasEvidence::Confirmed => record_confirmed_alias(txn, keys, entity, mention, order),
        AliasEvidence::Stated => {
            super::stated_aliases::record_stated_alias(txn, keys, entity, mention, order)
        }
    }
}

fn record_confirmed_alias(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity: EntityId,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<bool, EntityOpError> {
    let row = read_entity_inside_wtxn(txn, entity)?.ok_or(EntityOpError::NotFound(entity))?;
    require_live(&row)?;
    let spelling = mention.payload.spelling();
    let generation = txn.tag_generation(row.scope())?;
    if name_tag_of(keys, generation, row.entity_type(), spelling)? == row.name_tag {
        return Ok(false);
    }
    let scope = row.scope();
    let Some(tag) = subject_name_tag(keys, generation, spelling)? else {
        return Ok(false);
    };
    let mut collisions = HashSet::new();
    let names = txn.open_table(SUBJECT_NAMES_TABLE)?;
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let range = (ns, space, tag, [0; 16])..=(ns, space, tag, [255; 16]);
    let mut crowded = false;
    for (index, entry) in names.range(range)?.enumerate() {
        if index == MERGE_FAN_IN_MAX {
            crowded = true;
            break;
        }
        let (key, _) = entry?;
        let id = EntityId::from_bytes(key.value().3);
        let Some(identity) = entity_identity_get_inside_wtxn(txn, id)? else {
            return Err(EntityOpError::MentionIndexCorrupt);
        };
        if let Some(other) = scoped_assertion_survivor(txn, scope, identity.entity_type(), id)? {
            if other != entity {
                collisions.insert(other);
            }
        }
    }
    drop(names);
    if crowded || !collisions.is_empty() {
        let mut collisions: Vec<EntityId> = collisions.into_iter().collect();
        collisions.sort_unstable();
        for candidate in crate::entity::merge::candidate_holders(txn, scope, entity, &collisions)? {
            merge_proposal_put(
                txn,
                entity,
                MergeProposal {
                    candidate,
                    score: SCORE_SCALE,
                    rule: ProposalRule::ResolvedAlias,
                    at_unix_nanos: mention.recorded_at_unix_nanos,
                },
            )?;
        }
        return Ok(false);
    }
    match record_mention(txn, keys, &row, mention, order) {
        Ok(()) => Ok(true),
        Err(EntityOpError::MentionCap { .. }) => Ok(false),
        Err(error) => Err(error),
    }
}

fn record_mention(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    row: &EntityMetadata,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    let entity_id = row.entity_id();
    let scope = row.scope();
    if mention.subject.is_some() && scope.is_knowledge_space() {
        return Err(EntityOpError::Key(MentionKeyError::SubjectScopeMismatch));
    }

    let normalized = normalize_name(&mention.payload.spelling);
    let subject = mention.subject.unwrap_or(SubjectId::KNOWLEDGE_BASE);
    let mut count = 0;
    let mut max_sequence = None;
    let mut matched: Option<EntityMentionRow> = None;
    let incoming_at = mention.recorded_at_unix_nanos;
    {
        let table = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
        let (lo, hi) = mentions_of_entity_bounds(scope, entity_id);
        for entry in table.range(lo..=hi)? {
            let (_, value) = entry?;
            let existing = value.value();
            count += 1;
            max_sequence = max_sequence.max(Some(existing.sequence()));
            let existing_subject = existing.subject();
            let same_subject = existing_subject.unwrap_or(SubjectId::KNOWLEDGE_BASE) == subject;
            if matched.is_some() || !same_subject {
                continue;
            }
            let aad = existing.aad();
            let plain = keys.open_mention(existing_subject, &aad, existing.sealed())?;
            let payload = MentionPayload::decode(&plain)?;
            if normalize_name(payload.spelling()) == normalized {
                matched = Some(existing);
            }
        }
    }

    let sighting = order.sighting(mention);
    let stable = if let Some(existing) = matched {
        existing.sighted(sighting)
    } else {
        let cap = EntityOpError::MentionCap {
            entity: entity_id,
            max: MAX_ENTITY_MENTIONS,
        };
        if count >= MAX_ENTITY_MENTIONS {
            return Err(cap);
        }
        let sequence = match max_sequence {
            Some(max) => max.next().ok_or(cap)?,
            None => MentionSequence::FIRST,
        };
        let identity =
            MentionIdentity::new(scope, entity_id, incoming_at, sequence, mention.subject);
        let spelling_payload = MentionPayload::named(mention.payload.spelling());
        let aad = MentionAad::stable(scope, entity_id, mention.subject, incoming_at, sequence);
        let sealed = keys.seal_mention(mention.subject, &aad, &spelling_payload.encode())?;
        EntityMentionRow::new(identity, sealed).with_sighting(sighting)
    };

    index_spelling(wtxn, keys, row, &mention.payload.spelling)?;
    let citation_key = (
        scope.namespace_id,
        scope.space_id_bytes,
        entity_id.to_bytes(),
        stable.first_seen_at(),
        stable.sequence().to_key_bytes(),
        mention.memory_id.to_be_bytes(),
    );
    let previous = wtxn
        .open_table(ENTITY_MENTION_CITATIONS_TABLE)?
        .get(&citation_key)?
        .map(|guard| guard.value());
    let mut resolved_from = mention.payload.resolved_from();
    let previous_attributes = if let Some(previous) = &previous {
        if previous.scope() != scope || previous.key() != citation_key {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let existing_payload = open_citation_payload(keys, &stable, previous)?;
        if previous.recorded_at_unix_nanos() > incoming_at {
            resolved_from = existing_payload.resolved_from();
        }
        existing_payload
            .into_parts(previous.recorded_at_unix_nanos())
            .1
    } else {
        None
    };
    let next_attributes = match mention.payload.attribute_intent() {
        AttributeIntent::Unchanged => previous_attributes,
        AttributeIntent::Set(incoming) => previous_attributes
            .filter(|(previous_at, _)| *previous_at > incoming_at)
            .or_else(|| Some((incoming_at, incoming.clone()))),
    };
    let citation_at = previous.as_ref().map_or(incoming_at, |old| {
        old.recorded_at_unix_nanos().max(incoming_at)
    });
    let mut attributes_payload = next_attributes.map_or_else(
        || MentionPayload::named(""),
        |(at, bytes)| MentionPayload::with_carried_attributes("", at, bytes),
    );
    if let Some(span) = resolved_from {
        attributes_payload = attributes_payload.with_resolved_from(span);
    }
    let citation_identity = MentionCitation::new(mention.memory_id, mention.session, citation_at);
    let mut citation = MentionCitationRow::new(
        &stable,
        citation_identity,
        keys.seal_mention(
            stable.subject(),
            &MentionAad::citation(
                MentionIdentity::new(
                    scope,
                    entity_id,
                    stable.first_seen_at(),
                    stable.sequence(),
                    stable.subject(),
                ),
                MentionCitation::new(mention.memory_id, mention.session, citation_at),
            ),
            &attributes_payload.encode(),
        )?,
    );
    let own = previous
        .as_ref()
        .map_or(sighting, |old| old.sighting().min(sighting));
    citation = citation.with_sighting(own);
    if previous.as_ref().is_some_and(|old| old.is_archived()) {
        citation = citation.with_archived(false);
    }
    let identity = super::wtxn_rows::mention_records_identity(wtxn, scope)?;
    put_mention_and_citation(wtxn, scope, identity, &stable, &citation)?;

    Ok(())
}

fn open_citation_payload(
    keys: &dyn EntityKeys,
    stable: &EntityMentionRow,
    citation: &MentionCitationRow,
) -> Result<MentionPayload, EntityOpError> {
    let aad = citation.aad(stable)?;
    let plain = keys.open_mention(stable.subject(), &aad, citation.sealed_attributes())?;
    let payload = MentionPayload::decode(&plain)?;
    if !payload.spelling().is_empty() {
        return Err(EntityOpError::MentionIndexCorrupt);
    }
    Ok(payload)
}

/// Refuses a tombstoned entity, and a merged one naming its survivor.
pub fn require_live(row: &EntityMetadata) -> Result<(), EntityOpError> {
    if row.is_tombstoned() {
        return Err(EntityOpError::Tombstoned(row.entity_id()));
    }
    if let Some(into) = row.merged_into() {
        return Err(EntityOpError::Merged {
            id: row.entity_id(),
            into,
        });
    }
    Ok(())
}

/// Add the resolver structures one spelling implies: an alias tag when
/// the spelling normalises away from the identity tag, plus its
/// trigrams.
fn index_spelling(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    row: &EntityMetadata,
    spelling: &str,
) -> Result<(), EntityOpError> {
    let scope = row.scope();
    // An open entity is found only through the key it waits under, and a
    // speaker's group only through its speaker and description: none of
    // their cited words names them.
    if !row.names_by_spelling() {
        return Ok(());
    }
    let tag = keys.name_tag(
        wtxn.tag_generation(scope)?,
        row.entity_type(),
        &normalize_name(spelling),
    )?;
    if tag != row.name_tag {
        put_alias_binding(
            wtxn,
            (
                scope.namespace_id,
                scope.space_id_bytes,
                row.entity_type_id,
                tag,
                row.entity_id_bytes,
            ),
        )?;
    }
    let trigrams = super::trigram::extract_trigrams(&normalize_name(spelling));
    super::trigram::index_entity_trigrams(
        wtxn,
        scope,
        row.entity_type(),
        row.entity_id(),
        &trigrams,
    )?;
    super::subject_names::index_subject_name(wtxn, keys, scope, row.entity_id(), spelling)?;
    Ok(())
}

/// Maximum mention row count for an entity. A subject may replace its own
/// mention of a spelling at the cap.
pub const MAX_ENTITY_MENTIONS: usize = 256;

/// Count the entity's stored spelling rows, archived ones included, without
/// opening their payloads. This is what [`MAX_ENTITY_MENTIONS`] bounds; it is
/// not the entity's mention count, which counts citing memories.
pub fn entity_spelling_count(
    rtxn: &ReadTransaction,
    entity_id: EntityId,
) -> Result<usize, EntityOpError> {
    let Some(entity) = entity_identity_get(rtxn, entity_id)? else {
        return Ok(0);
    };
    let table = rtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let (lo, hi) = mentions_of_entity_bounds(entity.scope(), entity_id);
    let mut count = 0;
    for entry in table.range(lo..=hi)? {
        entry?;
        count += 1;
    }
    Ok(count)
}

/// Check whether the spelling matches the entity's identity or an indexed alias.
pub fn entity_answers_to(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
    spelling: &str,
) -> Result<bool, EntityOpError> {
    let row = entity_identity_get(rtxn, entity_id)?.ok_or(EntityOpError::NotFound(entity_id))?;
    let tag = name_tag_of(
        keys,
        rtxn.tag_generation(row.scope())?,
        row.entity_type(),
        spelling,
    )?;
    if tag == row.name_tag {
        return Ok(true);
    }

    let scope = row.scope();
    let alias_key = (
        scope.namespace_id,
        scope.space_id_bytes,
        row.entity_type_id,
        tag,
        entity_id.to_bytes(),
    );
    let is_alias = {
        let table = rtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
        let found = table.get(&alias_key)?.is_some();
        found
    };
    Ok(is_alias)
}

/// Every mention row of one entity, in `recorded_at` order, archived
/// rows included.
pub fn entity_mentions(
    rtxn: &ReadTransaction,
    entity_id: EntityId,
) -> Result<Vec<EntityMentionRow>, EntityOpError> {
    let Some(entity) = entity_identity_get(rtxn, entity_id)? else {
        return Ok(Vec::new());
    };
    let t = rtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let (lo, hi) = mentions_of_entity_bounds(entity.scope(), entity_id);
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (_, v) = entry?;
        out.push(v.value());
    }
    Ok(out)
}

/// Wtxn-scoped twin of [`entity_mentions`].
pub fn entity_mentions_inside_wtxn(
    wtxn: &WriteTransaction,
    entity_id: EntityId,
) -> Result<Vec<EntityMentionRow>, EntityOpError> {
    let Some(entity) = read_entity_inside_wtxn(wtxn, entity_id)? else {
        return Ok(Vec::new());
    };
    let t = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let (lo, hi) = mentions_of_entity_bounds(entity.scope(), entity_id);
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (_, v) = entry?;
        out.push(v.value());
    }
    Ok(out)
}

/// Stable spelling plus bounded summaries of its independently stored citations.
#[derive(Debug, Clone)]
pub struct EntityMentionView {
    spelling: EntityMentionRow,
    live: MentionResidencySummary,
    recoverable: MentionResidencySummary,
    /// The memories that cite this spelling through a live citation and are
    /// themselves active memories of the entity's scope, in id order. A
    /// citation that names no memory, an archived citation and a forgotten
    /// memory are absent.
    citing_memories: Vec<MemoryId>,
}

/// Bounded aggregate for the citations admitted by one residency policy.
/// The attribute value is the newest surviving `Set`, including an empty
/// value which represents an explicit clear.
#[derive(Debug, Clone, Default)]
struct MentionResidencySummary {
    last_seen_at: Option<u64>,
    latest_attributes: Option<(u64, Vec<u8>)>,
    has_stated_spelling: bool,
}

impl MentionResidencySummary {
    fn include(&mut self, citation: &MentionCitationRow, payload: Option<MentionPayload>) {
        self.has_stated_spelling |= payload
            .as_ref()
            .is_some_and(|payload| payload.resolved_from().is_none());
        self.last_seen_at = Some(
            self.last_seen_at
                .map_or(citation.recorded_at_unix_nanos(), |current| {
                    current.max(citation.recorded_at_unix_nanos())
                }),
        );
        if let Some(candidate) =
            payload.and_then(|payload| payload.into_parts(citation.recorded_at_unix_nanos()).1)
        {
            if self
                .latest_attributes
                .as_ref()
                .is_none_or(|(at, _)| candidate.0 >= *at)
            {
                self.latest_attributes = Some(candidate);
            }
        }
    }
}

impl EntityMentionView {
    /// Stable spelling row.
    #[must_use]
    pub const fn spelling(&self) -> &EntityMentionRow {
        &self.spelling
    }

    /// Whether the spelling has any citation admitted by this residency.
    #[must_use]
    pub fn has_live_citation(&self) -> bool {
        self.live.last_seen_at.is_some()
    }

    /// Whether any live or archived citation supports this spelling.
    #[must_use]
    pub fn has_recoverable_citation(&self) -> bool {
        self.recoverable.last_seen_at.is_some()
    }

    fn new(spelling: EntityMentionRow) -> Self {
        Self {
            spelling,
            live: MentionResidencySummary::default(),
            recoverable: MentionResidencySummary::default(),
            citing_memories: Vec::new(),
        }
    }

    /// Fold one citation of this spelling into the view. `memory_active`
    /// says whether the citing memory is an active memory of the entity's
    /// scope.
    fn include(
        &mut self,
        citation: &MentionCitationRow,
        payload: Option<MentionPayload>,
        memory_active: bool,
    ) {
        self.recoverable.include(citation, payload.clone());
        if citation.is_archived() {
            return;
        }
        self.live.include(citation, payload);
        if memory_active {
            self.citing_memories.push(citation.memory_id());
        }
    }
}

/// Whether `memory` is an active memory of `scope`, which is what admits its
/// citations to an entity's mention count. The memory id a direct entity
/// write cites has no memory row and is never admitted.
fn is_active_memory_of<T>(
    memories: &T,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, EntityOpError>
where
    T: ReadableTable<[u8; 16], MemoryMetadata>,
{
    Ok(memories.get(&memory.to_be_bytes())?.is_some_and(|row| {
        let row = row.value();
        row.is_active()
            && row.namespace_id == scope.namespace_id
            && row.space_id_bytes == scope.space_id_bytes
    }))
}

/// Stream indexed citations into bounded per-spelling summaries for entity
/// reads and reindex decisions.
pub fn entity_mention_views(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
) -> Result<Vec<EntityMentionView>, EntityOpError> {
    let Some(entity) = entity_identity_get(rtxn, entity_id)? else {
        return Ok(Vec::new());
    };
    entity_mention_views_in_scope(rtxn, keys, entity.scope(), entity_id)
}

fn entity_mention_views_in_scope(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
) -> Result<Vec<EntityMentionView>, EntityOpError> {
    let spellings = entity_mentions(rtxn, entity_id)?;
    let citations = rtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let by_memory = rtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let by_session = rtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?;
    let by_subject = rtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    let mut views = Vec::with_capacity(spellings.len());
    for spelling in spellings {
        if spelling.scope() != scope {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        if by_subject.get(&spelling.by_subject_key())?.is_none() {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let (lo, hi) = citations_for_mention_bounds(spelling.key());
        let mut summary = EntityMentionView::new(spelling.clone());
        for entry in citations.range(lo..=hi)? {
            let (key, value) = entry?;
            let citation = value.value();
            if citation.key() != key.value()
                || citation.stable_key() != spelling.key()
                || citation.scope() != scope
            {
                return Err(EntityOpError::MentionIndexCorrupt);
            }
            if by_memory.get(&citation.by_memory_key())?.is_none()
                || by_session.get(&citation.by_session_key())?.is_none()
            {
                return Err(EntityOpError::MentionIndexCorrupt);
            }
            let payload = open_citation_payload(keys, &spelling, &citation).ok();
            let memory_active = !citation.is_archived()
                && is_active_memory_of(&memories, scope, citation.memory_id())?;
            summary.include(&citation, payload, memory_active);
        }
        views.push(summary);
    }
    Ok(views)
}

/// Session-specific live citations for an entity. Results include a stable
/// spelling only when that exact session has at least one live citing memory.
pub fn entity_mentions_for_session(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    session: SessionId,
) -> Result<Vec<EntityMentionView>, EntityOpError> {
    let Some(entity) = entity_identity_get(rtxn, entity_id)? else {
        return Ok(Vec::new());
    };
    if entity.scope() != scope {
        return Err(EntityOpError::MentionIndexCorrupt);
    }
    let index = rtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?;
    let citations = rtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let spellings = rtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let by_memory = rtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let by_subject = rtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let memories = rtxn.open_table(MEMORIES_TABLE)?;
    let (lo, hi) = mentions_of_session_bounds(scope, session);
    let mut grouped: BTreeMap<MentionKey, EntityMentionView> = BTreeMap::new();
    for entry in index.range(lo..=hi)? {
        let (key, _) = entry?;
        let citation_key = citation_key_of_by_session(key.value());
        if citation_key.2 != entity_id.to_bytes() {
            continue;
        }
        let citation = citations
            .get(&citation_key)?
            .map(|guard| guard.value())
            .ok_or(EntityOpError::MentionIndexCorrupt)?;
        if citation.key() != citation_key
            || citation.scope() != scope
            || citation.by_session_key() != key.value()
            || citation.session() != session
        {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        if by_memory.get(&citation.by_memory_key())?.is_none() {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        if citation.is_archived() {
            continue;
        }
        let stable_key = citation.stable_key();
        let spelling = spellings
            .get(&stable_key)?
            .map(|guard| guard.value())
            .ok_or(EntityOpError::MentionIndexCorrupt)?;
        if spelling.scope() != scope || spelling.key() != stable_key {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        if by_subject.get(&spelling.by_subject_key())?.is_none() {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let memory_active = is_active_memory_of(&memories, scope, citation.memory_id())?;
        let summary = grouped
            .entry(stable_key)
            .or_insert_with(|| EntityMentionView::new(spelling));
        let payload = open_citation_payload(keys, &summary.spelling, &citation).ok();
        summary.include(&citation, payload, memory_active);
    }
    Ok(grouped.into_values().collect())
}

struct WriteMentionCitations<'txn> {
    citations: Table<'txn, MentionCitationKey, MentionCitationRow>,
    by_memory: Table<'txn, MentionByMemoryKey, ()>,
    by_session: Table<'txn, MentionBySessionKey, ()>,
    by_subject: Table<'txn, MentionBySubjectKey, ()>,
}

impl<'txn> WriteMentionCitations<'txn> {
    fn open(wtxn: &'txn WriteTransaction) -> Result<Self, EntityOpError> {
        Ok(Self {
            citations: wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?,
            by_memory: wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?,
            by_session: wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?,
            by_subject: wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?,
        })
    }

    fn for_spelling(
        &self,
        scope: RowScope,
        spelling: &EntityMentionRow,
    ) -> Result<impl Iterator<Item = Result<MentionCitationRow, EntityOpError>> + '_, EntityOpError>
    {
        if spelling.scope() != scope || self.by_subject.get(&spelling.by_subject_key())?.is_none() {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let stable_key = spelling.key();
        let (lo, hi) = citations_for_mention_bounds(stable_key);
        Ok(self.citations.range(lo..=hi)?.map(move |entry| {
            let (key, value) = entry?;
            let citation = value.value();
            if citation.key() != key.value()
                || citation.stable_key() != stable_key
                || citation.scope() != scope
                || self.by_memory.get(&citation.by_memory_key())?.is_none()
                || self.by_session.get(&citation.by_session_key())?.is_none()
            {
                return Err(EntityOpError::MentionIndexCorrupt);
            }
            Ok(citation)
        }))
    }
}

pub fn entity_mention_views_inside_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
) -> Result<Vec<EntityMentionView>, EntityOpError> {
    let Some(entity) = read_entity_inside_wtxn(wtxn, entity_id)? else {
        return Ok(Vec::new());
    };
    let scope = entity.scope();
    let spellings = entity_mentions_inside_wtxn(wtxn, entity_id)?;
    let citations = WriteMentionCitations::open(wtxn)?;
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    let mut views = Vec::with_capacity(spellings.len());
    for spelling in spellings {
        let mut summary = EntityMentionView::new(spelling.clone());
        for citation in citations.for_spelling(scope, &spelling)? {
            let citation = citation?;
            let payload = open_citation_payload(keys, &spelling, &citation).ok();
            let memory_active = !citation.is_archived()
                && is_active_memory_of(&memories, scope, citation.memory_id())?;
            summary.include(&citation, payload, memory_active);
        }
        views.push(summary);
    }
    Ok(views)
}

/// Which mentions a render is allowed to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MentionResidency {
    /// Live mentions only. What a **read** sees: a `FORGET` of the last
    /// citing memory archives the mentions, and a read then returns the
    /// entity unnamed.
    Live,
    /// Live and archived. What **collection** tests: an archived mention
    /// is ciphertext under a live key and restorable, so its entity
    /// still has a name to restore and is not collected. Collection is
    /// on unrecoverability, never on residency.
    LiveOrArchived,
}

struct NameSpelling {
    stated: bool,
    sighting: MentionSighting,
    normalized: String,
    spelling: String,
    subject: Option<SubjectId>,
}

impl NameSpelling {
    fn read(keys: &dyn EntityKeys, stable: &EntityMentionRow, stated: bool) -> Option<Self> {
        let plain = keys
            .open_mention(stable.subject(), &stable.aad(), stable.sealed())
            .ok()?;
        let spelling = MentionPayload::decode(&plain).ok()?.spelling;
        Some(Self {
            stated,
            sighting: stable.sighting(),
            normalized: normalize_name(&spelling),
            spelling,
            subject: stable.subject(),
        })
    }

    /// Order by stated evidence, sighting, and stable spelling and subject identity.
    fn order_key(&self) -> (bool, MentionSighting, &str, &[u8], [u8; 16]) {
        (
            !self.stated,
            self.sighting,
            &self.normalized,
            self.spelling.as_bytes(),
            self.subject.unwrap_or(SubjectId::KNOWLEDGE_BASE).to_bytes(),
        )
    }
}

/// Render an entity's name and attributes from its readable mentions.
///
/// The earliest sighted readable stated spelling supplies the canonical name,
/// using resolved spellings when there is no readable stated spelling. A
/// spelling is sighted where the earliest write that gave it stands in write
/// order ([`MentionSighting`]); equal sightings are resolved by normalized
/// spelling, raw bytes, and subject id.
/// Every other distinct spelling becomes an alias. The latest readable
/// attribute write supplies the attributes, including an explicit clear.
/// The last recorded time is the latest sighting across readable citations.
///
/// The mention count is the number of distinct memories that cite the entity
/// through a live citation of a readable spelling, whatever the spelling or
/// the subject: three memories naming the entity count three, and one memory
/// citing it under two spellings counts one. A forgotten memory, an archived
/// citation and a direct entity write that cites no memory count nothing, so
/// a named entity can have a count of `0`. The count does not depend on
/// `residency`.
///
/// Returns `None` when no mention is readable: the entity is **unnamed**.
pub fn rendered_name_from(
    scope: RowScope,
    keys: &dyn EntityKeys,
    mentions: &[EntityMentionView],
    residency: MentionResidency,
) -> Option<RenderedName> {
    let mut out: Option<RenderedName> = None;
    let mut latest_attributes: Option<(u64, Vec<u8>)> = None;
    let mut seen_norm: HashSet<String> = HashSet::new();
    let mut citing_memories: Vec<MemoryId> = Vec::new();
    let mut render_order = Vec::with_capacity(mentions.len());
    for mention in mentions {
        let stable = mention.spelling();
        if stable.scope() != scope {
            return None;
        }
        let summary = match residency {
            MentionResidency::Live => &mention.live,
            MentionResidency::LiveOrArchived => &mention.recoverable,
        };
        let Some(last_seen_at) = summary.last_seen_at else {
            continue;
        };
        let Some(spelling) = NameSpelling::read(keys, stable, summary.has_stated_spelling) else {
            continue;
        };
        citing_memories.extend_from_slice(&mention.citing_memories);
        render_order.push((spelling, last_seen_at, summary.latest_attributes.clone()));
    }
    render_order.sort_by(|(left, ..), (right, ..)| left.order_key().cmp(&right.order_key()));
    for (name, last_seen_at, attributes) in render_order {
        let NameSpelling {
            sighting,
            normalized,
            spelling,
            subject,
            ..
        } = name;
        let first_seen = sighting.at_unix_nanos();
        if let Some((at, attributes)) = attributes {
            if latest_attributes
                .as_ref()
                .is_none_or(|(current, _)| at >= *current)
            {
                latest_attributes = Some((at, attributes));
            }
        }
        match out.as_mut() {
            None => {
                seen_norm.insert(normalized);
                out = Some(RenderedName {
                    canonical_name: spelling,
                    subject,
                    aliases: Vec::new(),
                    attributes: Vec::new(),
                    mention_count: 0,
                    first_recorded_at_unix_nanos: first_seen,
                    last_recorded_at_unix_nanos: last_seen_at,
                });
            }
            Some(n) => {
                n.last_recorded_at_unix_nanos = n.last_recorded_at_unix_nanos.max(last_seen_at);
                if seen_norm.insert(normalized) {
                    n.aliases.push(spelling);
                }
            }
        }
    }
    citing_memories.sort_unstable();
    citing_memories.dedup();
    let mention_count = u32::try_from(citing_memories.len()).unwrap_or(u32::MAX);
    out.map(|name| RenderedName {
        attributes: latest_attributes.map_or_else(Vec::new, |(_, attributes)| attributes),
        mention_count,
        ..name
    })
}

/// What a read renders this entity's name as: the earliest surviving
/// **live** mention. `None` means the entity is unnamed.
pub fn entity_rendered_name(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<RenderedName>, EntityOpError> {
    let Some(row) = entity_identity_get(rtxn, id)? else {
        return Ok(None);
    };
    let mentions = entity_mention_views(rtxn, keys, id)?;
    Ok(rendered_name_from(
        row.scope(),
        keys,
        &mentions,
        MentionResidency::Live,
    ))
}

/// [`entity_rendered_name`] as `wtxn` sees it, including its own writes.
pub fn entity_rendered_name_inside_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<RenderedName>, EntityOpError> {
    let Some(row) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(None);
    };
    let mentions = entity_mention_views_inside_wtxn(wtxn, keys, id)?;
    Ok(rendered_name_from(
        row.scope(),
        keys,
        &mentions,
        MentionResidency::Live,
    ))
}

/// Whether this entity still has a **recoverable** name — a readable
/// mention, live or archived.
///
/// This, not residency, is what collection tests. An archived mention is
/// ciphertext under a live key and restorable by id, so an entity whose
/// mentions are all archived is still named and is not collected.
pub fn entity_has_recoverable_name(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<bool, EntityOpError> {
    let Some(row) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(false);
    };
    let mentions = entity_mention_views_inside_wtxn(wtxn, keys, id)?;
    Ok(rendered_name_from(
        row.scope(),
        keys,
        &mentions,
        MentionResidency::LiveOrArchived,
    )
    .is_some())
}

/// The name an entity can be restored to, archived mentions included. `None`
/// means no mention of it is readable even from the archive.
///
/// Recoverability itself is tested inside a write transaction, by
/// [`entity_has_recoverable_name`], which is the form collection and the
/// forget cascade use. This form answers with the name rather than with a yes,
/// and reads it from committed state.
///
/// A rendered entity name is tenant payload. It must not reach a log, and no
/// operator-facing surface may report it: the admin restore path restores on
/// behalf of a tenant without being that tenant, so answering a restore with
/// the name the restore brought back would disclose one tenant's entity name
/// to another principal. That is why there is no production caller, and why
/// adding one means finding a site inside the owning tenant's own read.
pub fn entity_recoverable_name(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<RenderedName>, EntityOpError> {
    let Some(row) = entity_identity_get(rtxn, id)? else {
        return Ok(None);
    };
    let mentions = entity_mention_views(rtxn, keys, id)?;
    Ok(rendered_name_from(
        row.scope(),
        keys,
        &mentions,
        MentionResidency::LiveOrArchived,
    ))
}

// ---------------------------------------------------------------------------
// Read paths.
// ---------------------------------------------------------------------------

/// The identity row for `id`, with no name attached. Returns `None` if
/// the row doesn't exist.
///
/// The raw lookup: a merged entity is returned as-is (with
/// `merged_into = Some(survivor)`).
pub fn entity_identity_get(
    rtxn: &ReadTransaction,
    id: EntityId,
) -> Result<Option<EntityMetadata>, EntityOpError> {
    let t = rtxn.open_table(ENTITIES_TABLE)?;
    let row = t.get(&id.to_bytes())?.map(|g| g.value());
    Ok(row)
}

/// Fetch an entity by id, rendering its name and attributes from readable mentions.
/// Returns `None` if the row doesn't exist; returns an **unnamed**
/// entity if the row exists and no mention is readable.
///
/// This is the RAW lookup: a merged entity is returned as-is (with
/// `merged_into = Some(survivor)`). Callers that want reads to
/// transparently follow the merge redirect use
/// [`entity_get_resolved_with_chain`].
pub fn entity_get(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<Entity>, EntityOpError> {
    let Some(row) = entity_identity_get(rtxn, id)? else {
        return Ok(None);
    };
    let name = entity_rendered_name(rtxn, keys, id)?;
    Ok(Some(row.render(name.as_ref())))
}

/// Hop cap for [`entity_get_resolved`]'s merge-chain walk. A merge chain
/// (`A → B → C → …`) is bounded in practice by the number of merges, but
/// the walk defends against a malformed cycle by stopping here.
pub const MERGE_REDIRECT_MAX_HOPS: usize = 16;

/// Fetch an entity by id, transparently following the `merged_into`
/// redirect to the surviving entity.
///
/// # Errors
/// [`EntityOpError::MergeRedirectCycle`] if the chain exceeds
/// [`MERGE_REDIRECT_MAX_HOPS`].
pub fn entity_get_resolved(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<Entity>, EntityOpError> {
    Ok(entity_get_resolved_with_chain(rtxn, keys, id)?.map(|(entity, _chain)| entity))
}

/// Most entities a survivor's merged-from set may hold, counted across every
/// level. A merge that would exceed it is refused, so a read of the survivor
/// unions a bounded number of entities' mentions.
pub const MERGE_FAN_IN_MAX: usize = 64;

/// The entities merged into one survivor, directly or through a chain.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergedFrom {
    /// Every entity merged into the survivor, breadth first.
    pub entities: Vec<EntityId>,
    /// The longest redirect chain from one of them to the survivor, `0` when
    /// none was merged into it.
    pub depth: usize,
}

/// The entities merged into `survivor` in `scope`, read from
/// [`ENTITY_MERGED_FROM_TABLE`].
///
/// # Errors
/// [`EntityOpError::MergeRedirectCycle`] when the set exceeds
/// [`MERGE_FAN_IN_MAX`] entities or [`MERGE_REDIRECT_MAX_HOPS`] levels, which
/// no bounded merge produces.
pub fn entity_merged_from(
    rtxn: &ReadTransaction,
    scope: RowScope,
    survivor: EntityId,
) -> Result<MergedFrom, EntityOpError> {
    let t = rtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
    merged_from_in(&t, scope, survivor)
}

/// [`entity_merged_from`] on a write transaction, seeing its own writes.
pub fn entity_merged_from_inside_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    survivor: EntityId,
) -> Result<MergedFrom, EntityOpError> {
    let t = wtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
    merged_from_in(&t, scope, survivor)
}

fn merged_from_in<T>(
    table: &T,
    scope: RowScope,
    survivor: EntityId,
) -> Result<MergedFrom, EntityOpError>
where
    T: ReadableTable<MergedFromKey, u64>,
{
    let mut out = MergedFrom::default();
    let mut level = vec![survivor];
    while !level.is_empty() {
        let mut next = Vec::new();
        for parent in level {
            let (lo, hi) = merged_from_bounds(scope, parent);
            for entry in table.range(lo..=hi)? {
                let (key, _) = entry?;
                let merged = EntityId::from(key.value().3);
                if merged == survivor || out.entities.contains(&merged) {
                    return Err(EntityOpError::MergeRedirectCycle(survivor));
                }
                if out.entities.len() == MERGE_FAN_IN_MAX {
                    return Err(EntityOpError::MergeRedirectCycle(survivor));
                }
                out.entities.push(merged);
                next.push(merged);
            }
        }
        if next.is_empty() {
            break;
        }
        if out.depth == MERGE_REDIRECT_MAX_HOPS {
            return Err(EntityOpError::MergeRedirectCycle(survivor));
        }
        out.depth += 1;
        level = next;
    }
    Ok(out)
}

/// Fetch an entity by id, following the `merged_into` redirect to the
/// surviving entity, and additionally return the **chain of redirect
/// hops** traversed to get there.
///
/// The returned `Vec<EntityId>` lists the redirect ids walked through, in
/// order, **excluding** the final survivor:
///
/// - live id (no merge): `[]` — the row is returned directly.
/// - `A → B` (get A): `[A]`.
/// - `A → B → C` (get A): `[A, B]`.
///
/// The survivor supplies the canonical spelling. Readable mentions of every
/// entity merged into the survivor ([`entity_merged_from`]) contribute
/// alternate spellings, and the mention count is the number of distinct
/// memories citing the survivor or any of them, so one memory citing two of
/// them counts once. A read of the survivor and a read through any id merged
/// into it render the same entity.
///
/// # Errors
/// [`EntityOpError::MergeRedirectCycle`] if the chain exceeds
/// [`MERGE_REDIRECT_MAX_HOPS`].
pub fn entity_get_resolved_with_chain(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<(Entity, Vec<EntityId>)>, EntityOpError> {
    let Some(identity) = entity_identity_get(rtxn, id)? else {
        return Ok(None);
    };
    entity_get_scoped(
        rtxn,
        identity.scope(),
        keys,
        id,
        crate::RowVisibility::Retained,
    )
}

/// Follow the entity's retained redirects within its admitted scope.
pub fn entity_get_scoped(
    rtxn: &ReadTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    id: EntityId,
    visibility: crate::RowVisibility,
) -> Result<Option<(Entity, Vec<EntityId>)>, EntityOpError> {
    let versions = crate::VersionRead::open(rtxn, scope, None)?;
    let mut chain = Vec::new();
    let Some(row) = walk_merge_rows(
        id,
        |current| {
            let row = versions.read_entity(current, visibility)?;
            if let Some(target) = row.as_ref().and_then(EntityMetadata::merged_into) {
                let redirect = versions.admitted_header(
                    crate::VersionRow::EntityRedirect(current),
                    crate::RowVisibility::Visible,
                    brain_core::nodes::relation::ValidityFilter::Any,
                )?;
                if !redirect.is_some_and(|header| {
                    header.disposition()
                        == (crate::VersionDisposition::Superseded {
                            by: crate::VersionRow::Entity(target),
                        })
                }) {
                    return Err(
                        crate::VersionStoreError::Corrupt("entity and redirect disagree").into(),
                    );
                }
            }
            Ok(row)
        },
        |hop| chain.push(hop),
    )?
    else {
        return Ok(None);
    };
    let mut mentions = entity_mention_views(rtxn, keys, row.entity_id())?;
    let name = rendered_name_from(row.scope(), keys, &mentions, MentionResidency::Live);
    let Some(survivor_name) = name else {
        return Ok(Some((row.render(None), chain)));
    };
    let merged_from = entity_merged_from(rtxn, row.scope(), row.entity_id())?;
    if merged_from.entities.is_empty() {
        return Ok(Some((row.render(Some(&survivor_name)), chain)));
    }

    for merged in &merged_from.entities {
        mentions.extend(entity_mention_views(rtxn, keys, *merged)?);
    }
    let name = match rendered_name_from(row.scope(), keys, &mentions, MentionResidency::Live) {
        Some(mut combined) => {
            let canonical =
                std::mem::replace(&mut combined.canonical_name, survivor_name.canonical_name);
            let canonical_norm = normalize_name(&combined.canonical_name);
            combined
                .aliases
                .retain(|alias| normalize_name(alias) != canonical_norm);
            if normalize_name(&canonical) != canonical_norm {
                combined.aliases.insert(0, canonical);
            }
            combined
        }
        None => survivor_name,
    };
    Ok(Some((row.render(Some(&name)), chain)))
}

/// Return the terminal live id without rendering entity mentions.
pub fn resolve_survivor(
    rtxn: &ReadTransaction,
    _keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<EntityId, EntityOpError> {
    let row = walk_merge_redirect(rtxn, id, |_| {})?.ok_or(EntityOpError::NotFound(id))?;
    let survivor = row.entity_id();
    if row.is_tombstoned() {
        return Err(EntityOpError::Tombstoned(survivor));
    }
    Ok(survivor)
}

fn walk_merge_redirect(
    rtxn: &ReadTransaction,
    id: EntityId,
    visit: impl FnMut(EntityId),
) -> Result<Option<EntityMetadata>, EntityOpError> {
    walk_merge_rows(id, |id| entity_identity_get(rtxn, id), visit)
}

fn walk_merge_rows(
    id: EntityId,
    read: impl Fn(EntityId) -> Result<Option<EntityMetadata>, EntityOpError>,
    mut visit: impl FnMut(EntityId),
) -> Result<Option<EntityMetadata>, EntityOpError> {
    let mut current = id;
    for hops in 0..=MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = read(current)? else {
            return Ok(None);
        };
        let Some(next) = row.merged_into() else {
            return Ok(Some(row));
        };
        if hops == MERGE_REDIRECT_MAX_HOPS {
            break;
        }
        visit(current);
        current = next;
    }
    Err(EntityOpError::MergeRedirectCycle(id))
}

/// Tier-1 exact resolver lookup, over the name tag. Returns
/// `Some(EntityId)` if a row with the `(type, tag(normalize(candidate)))`
/// pair exists, else `None`. Normalizes and tags internally.
pub fn entity_lookup_by_name_tag(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
    candidate: &str,
) -> Result<Option<EntityId>, EntityOpError> {
    let tag = name_tag_of(keys, rtxn.tag_generation(scope)?, type_id, candidate)?;
    let t = rtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let bytes: Option<[u8; 16]> = t
        .get(&(scope.namespace_id, scope.space_id_bytes, type_id.raw(), tag))?
        .map(|g| g.value());
    let Some(id) = bytes.map(EntityId::from) else {
        return Ok(None);
    };
    let versions = crate::VersionRead::open(rtxn, scope, None)?;
    Ok(versions
        .admitted_header(
            crate::VersionRow::EntityName {
                entity_type: type_id,
                name_tag: tag,
                entity: id,
            },
            crate::RowVisibility::Visible,
            brain_core::nodes::relation::ValidityFilter::Any,
        )?
        .is_some()
        .then_some(id))
}

/// Resolve a free-text candidate to entities by exact tag match across
/// every declared entity type and the open-entity index. The tag index is keyed `(type_id,
/// tag)`, so a bare cue with no type hint needs one point lookup per
/// registered type — the registry is small (a few hundred entries at
/// most). Returns the distinct EntityIds that matched (0, 1, or more);
/// the caller decides how to treat ambiguity. No fuzzy / alias matching
/// — exact tag only, so this stays a high-precision resolver.
pub fn entity_resolve_canonical_all_types(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    candidate: &str,
) -> Result<Vec<EntityId>, EntityOpError> {
    let mut out: Vec<EntityId> = Vec::new();
    for tid in indexed_type_ids(rtxn)? {
        if let Some(id) =
            entity_lookup_by_name_tag(rtxn, keys, scope, EntityTypeId::from(tid), candidate)?
        {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

/// Resolve a free-text candidate to entities by exact **alias-tag**
/// match across every registered entity type — the alias counterpart to
/// [`entity_resolve_canonical_all_types`].
///
/// Exact, not fuzzy: an alias is a spelling some subject actually used,
/// so matching one is the same kind of statement as matching the
/// identity spelling. That is why this belongs on the no-hint path and
/// trigram scoring does not — a caller who knows a thing by one of its
/// recorded names should not have to know its type as well.
pub fn entity_resolve_alias_all_types(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    candidate: &str,
) -> Result<Vec<EntityId>, EntityOpError> {
    let mut out: Vec<EntityId> = Vec::new();
    for tid in indexed_type_ids(rtxn)? {
        for id in entity_lookup_by_alias(rtxn, keys, scope, EntityTypeId::from(tid), candidate)? {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

/// Alias lookup. Returns every EntityId carrying an alias tag equal to
/// `tag(normalize(candidate))` under `type_id`. Multi-value index: the
/// same alias may name entities of different types, and within one type
/// the ambiguity surfaces to the resolver.
pub fn entity_lookup_by_alias(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
    candidate: &str,
) -> Result<Vec<EntityId>, EntityOpError> {
    let tag = name_tag_of(keys, rtxn.tag_generation(scope)?, type_id, candidate)?;
    let t = rtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        tag,
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        tag,
        [0xFFu8; 16],
    );
    let versions = crate::VersionRead::open(rtxn, scope, None)?;
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        let (k_ns, k_space, k_type, k_tag, k_id) = k.value();
        // Defensive guard: range bounds carry the same scope+type+tag,
        // so any entry inside the range must match all. Skip otherwise to
        // be robust against future key-shape changes.
        let entity = EntityId::from(k_id);
        if k_ns == scope.namespace_id
            && k_space == scope.space_id_bytes
            && k_type == type_id.raw()
            && k_tag == tag
            && versions
                .admitted_header(
                    crate::VersionRow::Alias {
                        entity_type: type_id,
                        name_tag: tag,
                        entity,
                    },
                    crate::RowVisibility::Visible,
                    brain_core::nodes::relation::ValidityFilter::Any,
                )?
                .is_some()
        {
            out.push(entity);
        }
    }
    Ok(out)
}

/// Minimum trigram-Jaccard a fuzzy candidate must clear to be offered by
/// [`entity_resolve_scored`]. Read-path resolution feeds a grounded answer,
/// so a wrong subject yields a wrong fact — the floor is deliberately
/// conservative (well above noise, below the write-path auto-merge bar) and
/// the caller still decides whether the top score is decisive.
pub const READ_RESOLVE_TRIGRAM_FLOOR: f32 = 0.5;

/// Read-only, confidence-scored "resolve this surface to an EXISTING entity"
/// helper — the primitive the read path needs to anchor a structured answer.
///
/// Tiers (a given entity keeps only its best score):
///   1. exact identity-tag match → `1.0`
///   2. alias-tag match          → `0.95`
///   3. trigram-Jaccard ≥ [`READ_RESOLVE_TRIGRAM_FLOOR`] → the Jaccard
///      score itself
///   4. partial-name coref — the surface's tokens are a strict subset of
///      exactly one candidate's token set → `0.9`. An ambiguous partial
///      (matching more than one candidate) yields nothing.
///
/// Tiers 3 and 4 read the candidate's **rendered** name, so an entity
/// whose mentions are all unreadable scores on neither: an unnamed
/// entity is not fuzzy-resolvable, which is the same statement as "a
/// read returns it unnamed".
///
/// Results are sorted by confidence descending; ties keep insertion order.
/// Bounded by `max_candidates` to cap the per-call trigram scan.
pub fn entity_resolve_scored(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    surface: &str,
    max_candidates: usize,
) -> Result<Vec<(EntityId, f32)>, EntityOpError> {
    use crate::entity::trigram::{candidates_for_query, jaccard, trigrams_of_entity};
    use brain_core::resolution::trigrams::extract_trigrams;

    let normalized = normalize_name(surface);
    if normalized.is_empty() {
        return Ok(Vec::new());
    }

    let type_ids = indexed_type_ids(rtxn)?;

    let live_candidate = |id| match resolve_survivor(rtxn, keys, id) {
        Ok(survivor) => Ok(Some(survivor)),
        Err(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => Ok(None),
        Err(error) => Err(error),
    };

    // Best score per entity. A later, lower-tier hit never overwrites a
    // higher-tier one (we only raise).
    let mut best: std::collections::HashMap<EntityId, f32> = std::collections::HashMap::new();
    let raise = |id: EntityId, score: f32, best: &mut std::collections::HashMap<EntityId, f32>| {
        best.entry(id)
            .and_modify(|s| {
                if score > *s {
                    *s = score;
                }
            })
            .or_insert(score);
    };

    // Tier 1 + 2: exact identity tag (1.0) and alias tag (0.95) across
    // all types.
    for &tid in &type_ids {
        let type_id = EntityTypeId::from(tid);
        if let Some(id) = entity_lookup_by_name_tag(rtxn, keys, scope, type_id, surface)? {
            if let Some(survivor) = live_candidate(id)? {
                raise(survivor, 1.0, &mut best);
            }
        }
        for id in entity_lookup_by_alias(rtxn, keys, scope, type_id, surface)? {
            if let Some(survivor) = live_candidate(id)? {
                raise(survivor, 0.95, &mut best);
            }
        }
    }

    // Tier 3: trigram-Jaccard over the fuzzy candidate union. Score each
    // candidate against the query's trigrams; keep those clearing the floor.
    //
    // Tier 3.5 (same scan): partial-name coref. A short cue ("Niraj") is a
    // partial reference to an entity stored under its full name ("Niraj
    // Georgian"). Trigram-Jaccard scores that pair below the floor — the longer
    // name dilutes the shared trigrams — so without this tier the short cue
    // never reaches the full entity's facts. A surface whose tokens are a
    // STRICT subset of a candidate's tokens is a partial name of it; we offer
    // the full entity only when EXACTLY ONE candidate is such a superset, since
    // an ambiguous partial ("Jorr" ⊂ both "Jorr Smith" and "Jorr Doe") would
    // conflate distinct referents — decline rather than guess.
    const PARTIAL_NAME_SCORE: f32 = 0.9;
    let surface_tokens: HashSet<&str> = normalized
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .collect();
    let query_trigrams = extract_trigrams(&normalized);
    if !query_trigrams.is_empty() {
        let mut scanned: HashSet<EntityId> = HashSet::new();
        let mut partial_supersets = HashSet::new();
        for &tid in &type_ids {
            let type_id = EntityTypeId::from(tid);
            for cand in candidates_for_query(rtxn, scope, type_id, &normalized)? {
                if !scanned.insert(cand) {
                    continue;
                }
                let Some(entity) = entity_get(rtxn, keys, cand)? else {
                    continue;
                };
                // An unnamed entity has no spelling to score against.
                let Some(cand_name) = entity.canonical_name.as_deref() else {
                    continue;
                };
                let Some(survivor) = live_candidate(cand)? else {
                    continue;
                };
                let score = jaccard(&query_trigrams, &trigrams_of_entity(&entity));
                if score >= READ_RESOLVE_TRIGRAM_FLOOR {
                    raise(survivor, score, &mut best);
                }
                if !surface_tokens.is_empty() {
                    let cand_norm = normalize_name(cand_name);
                    let cand_tokens: HashSet<&str> = cand_norm
                        .split_whitespace()
                        .filter(|t| !t.is_empty())
                        .collect();
                    if surface_tokens.len() < cand_tokens.len()
                        && surface_tokens.iter().all(|t| cand_tokens.contains(t))
                    {
                        partial_supersets.insert(survivor);
                    }
                }
            }
        }
        if partial_supersets.len() == 1 {
            for survivor in partial_supersets {
                raise(survivor, PARTIAL_NAME_SCORE, &mut best);
            }
        }
    }

    let mut out: Vec<(EntityId, f32)> = best.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(max_candidates);
    Ok(out)
}

/// Wtxn-capable mirror of [`entity_resolve_canonical_all_types`]. Exact
/// tag match across every registered entity type, evaluated inside an
/// open write transaction. Used by the extractor's coined-subject path to
/// reuse an already-typed entity (any type) instead of minting a duplicate
/// generic node — the caller treats a *single* hit as the same referent and
/// leaves 0-or-many to the normal type-scoped mint.
pub fn entity_resolve_canonical_all_types_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    candidate: &str,
) -> Result<Vec<EntityId>, EntityOpError> {
    let normalized = normalize_name(candidate);
    if normalized.is_empty() {
        return Ok(Vec::new());
    }
    let type_ids: Vec<u32> = {
        let types_t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
        let mut v = vec![OPEN_ASSERTION_ENTITY_TYPE.raw()];
        for entry in types_t.iter()? {
            let (k, _) = entry?;
            v.push(k.value());
        }
        v
    };
    let generation = wtxn.tag_generation(scope)?;
    let tag_t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let mut out: Vec<EntityId> = Vec::new();
    for tid in type_ids {
        let tag = keys.name_tag(generation, EntityTypeId::from(tid), &normalized)?;
        if let Some(g) = tag_t.get(&(scope.namespace_id, scope.space_id_bytes, tid, tag))? {
            let id = EntityId::from(g.value());
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

fn indexed_type_ids(rtxn: &ReadTransaction) -> Result<Vec<u32>, EntityOpError> {
    let types_t = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    let mut v = vec![OPEN_ASSERTION_ENTITY_TYPE.raw()];
    for entry in types_t.iter()? {
        let (k, _) = entry?;
        v.push(k.value());
    }
    Ok(v)
}

/// List every entity of a given `(scope, type)`, in ascending EntityId
/// order, rendering each entity from its readable mentions.
///
/// Range-scans the [`ENTITY_BY_TYPE_TABLE`] index over the contiguous
/// `(namespace, space, type)` prefix and point-gets each primary row —
/// so the cost is proportional to this one tenant's entities of this
/// type, never the whole cross-tenant primary table. Tombstoned and
/// merged rows are included (they remain in the index); callers that
/// want them filtered do so themselves.
pub fn entity_list_by_type(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
) -> Result<Vec<Entity>, EntityOpError> {
    let page = entity_list_page(
        rtxn,
        keys,
        scope,
        Some(type_id),
        &EntityListFilter {
            include_tombstoned: true,
            include_merged: true,
            ..EntityListFilter::default()
        },
        None,
        usize::MAX,
    )?;
    Ok(page.rows)
}

/// Wire-filter predicates for a paginated `(scope, type)` listing,
/// applied INSIDE the index walk so a page costs one page — not the
/// whole `(scope, type)` bucket re-scanned per page.
#[derive(Debug, Clone, Default)]
pub struct EntityListFilter {
    /// Keep tombstoned rows when `true` (default: drop them).
    pub include_tombstoned: bool,
    /// Keep merged (redirect) rows when `true` (default: drop them).
    pub include_merged: bool,
    /// Drop rows cited by fewer distinct active memories than this floor.
    /// Reads the rendered mention count, so an unnamed entity, and one no
    /// active memory cites, counts zero.
    pub mention_count_min: u32,
    /// Already-normalized name prefix; `None` = no prefix filter. An
    /// unnamed entity never matches a prefix.
    pub name_prefix_norm: Option<String>,
    /// Open kind to keep; `None` = every kind. An entity without a kind
    /// never matches a kind.
    pub kind: Option<brain_core::EntityKind>,
}

/// The position of one row in a space's entity listing: its type, then its
/// id. A keyset page resumes strictly after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EntityListKey {
    pub type_id: EntityTypeId,
    pub id: [u8; 16],
}

/// One keyset page of a space's entity listing.
pub struct EntityListPage {
    /// The admitted rows, in ascending `(type, id)` order.
    pub rows: Vec<Entity>,
    /// `true` when at least one more admitted row exists past the last
    /// row on this page.
    pub has_more: bool,
    /// The key of the last emitted row — the resume point the caller
    /// folds into the next cursor. `None` on an empty page.
    pub last: Option<EntityListKey>,
}

/// Keyset (seek) page over the entities of `scope`: of one type when
/// `type_id` is `Some`, of every type when it is `None`.
///
/// Ascending `(type, id)` order matches the wire cursor's resume contract,
/// so every row is emitted on exactly one page with no overlap or gap while
/// the underlying rows are unchanged. The walk reads only `scope`'s rows.
pub fn entity_list_page(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: Option<EntityTypeId>,
    filter: &EntityListFilter,
    after: Option<EntityListKey>,
    limit: usize,
) -> Result<EntityListPage, EntityOpError> {
    let idx = rtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
    let versions = crate::VersionRead::open(rtxn, scope, None)?;
    let visibility = if filter.include_tombstoned {
        crate::RowVisibility::Retained
    } else {
        crate::RowVisibility::Visible
    };
    let (first_type, last_type) =
        type_id.map_or((0, u32::MAX), |type_id| (type_id.raw(), type_id.raw()));
    let lo: ByTypeKey = match after {
        Some(after) => (
            scope.namespace_id,
            scope.space_id_bytes,
            after.type_id.raw().max(first_type),
            after.id,
        ),
        None => (
            scope.namespace_id,
            scope.space_id_bytes,
            first_type,
            [0u8; 16],
        ),
    };
    let hi: ByTypeKey = (
        scope.namespace_id,
        scope.space_id_bytes,
        last_type,
        [0xFFu8; 16],
    );

    let mut rows = Vec::new();
    let mut has_more = false;
    let mut last = None;
    if lo > hi {
        return Ok(EntityListPage {
            rows,
            has_more,
            last,
        });
    }

    for entry in idx.range(lo..=hi)? {
        let (k, _) = entry?;
        let (k_ns, k_space, k_type, k_id) = k.value();
        if k_ns != scope.namespace_id || k_space != scope.space_id_bytes {
            continue;
        }
        let key = EntityListKey {
            type_id: EntityTypeId(k_type),
            id: k_id,
        };
        // Resume strictly after the cursor key (the inclusive range starts
        // AT it, so skip that exact row).
        if after.is_some_and(|after| key <= after) {
            continue;
        }
        let Some(m) = versions.read_entity(EntityId::from(k_id), visibility)? else {
            continue;
        };
        if !filter.include_merged && m.merged_into_bytes.is_some() {
            continue;
        }
        if filter
            .kind
            .as_ref()
            .is_some_and(|kind| m.kind().as_ref() != Some(kind))
        {
            continue;
        }
        let name = entity_rendered_name(rtxn, keys, EntityId::from(k_id))?;
        let readable = name.as_ref().map_or(0, |n| n.mention_count);
        if readable < filter.mention_count_min {
            continue;
        }
        if let Some(prefix) = &filter.name_prefix_norm {
            let matches = name
                .as_ref()
                .is_some_and(|n| normalize_name(&n.canonical_name).starts_with(prefix.as_str()));
            if !matches {
                continue;
            }
        }

        // Admitted. A full page plus this row proves a next page exists —
        // stop without emitting it.
        if rows.len() == limit {
            has_more = true;
            break;
        }
        last = Some(key);
        rows.push(m.render(name.as_ref()));
    }

    Ok(EntityListPage {
        rows,
        has_more,
        last,
    })
}

/// Scan every live (non-tombstoned) entity, returning
/// `(EntityId, rendered canonical name)`. An unnamed entity yields an
/// empty string rather than being skipped — the caller decides whether
/// a nameless row is useful to it.
///
/// O(N) over the primary table.
pub fn entity_iter_all_live(
    rtxn: &ReadTransaction,
    keys: &dyn crate::EntityKeySource,
) -> Result<Vec<(EntityId, String)>, EntityOpError> {
    Ok(entity_iter_all_live_with_vectors(rtxn, keys)?
        .into_iter()
        .map(|(id, name, _)| (id, name))
        .collect())
}

/// One live entity as the entity-GC sweeper needs it:
/// `(EntityId, owning scope, earliest surviving mention instant)`.
///
/// The third column replaces the row's old `created_at`: an identity row
/// carries no timestamp, so the grace window is measured from the
/// earliest mention that is still readable. `None` when no mention is
/// readable: the entity has no age to measure, and what that means for
/// eligibility is the sweeper's decision, not a number chosen here.
pub type EntityGcCandidate = (EntityId, RowScope, Option<u64>);

/// Scan every live (non-tombstoned) entity, yielding the columns the
/// entity-GC sweeper needs to test eligibility. O(N) over the primary
/// table; the sweeper runs daily and off by default, so the full scan
/// is acceptable.
pub fn entity_iter_live_for_gc(
    rtxn: &ReadTransaction,
    keys: &dyn crate::EntityKeySource,
) -> Result<Vec<EntityGcCandidate>, EntityOpError> {
    let t = rtxn.open_table(ENTITIES_TABLE)?;
    let mut ids = Vec::new();
    for entry in t.iter()? {
        let (_, v) = entry?;
        let m = v.value();
        if m.flags & flags::TOMBSTONED != 0 {
            continue;
        }
        ids.push((m.entity_id(), m.scope()));
    }
    let mut space_keys = ScopeKeys::new(keys);
    let mut out = Vec::with_capacity(ids.len());
    for (id, scope) in ids {
        let first = entity_rendered_name(rtxn, space_keys.get(scope)?, id)?
            .map(|n| n.first_recorded_at_unix_nanos);
        out.push((id, scope, first));
    }
    Ok(out)
}

/// Each space's entity keys, resolved once per scan.
///
/// Entity rows are keyed by entity id, not by space, so a whole-store scan
/// meets a space's rows in no particular order; every entity is read under
/// its own space's keys.
struct ScopeKeys<'s> {
    source: &'s dyn crate::EntityKeySource,
    held: std::collections::HashMap<RowScope, crate::SpaceEntityKeys>,
}

impl<'s> ScopeKeys<'s> {
    fn new(source: &'s dyn crate::EntityKeySource) -> Self {
        Self {
            source,
            held: std::collections::HashMap::new(),
        }
    }

    fn get(&mut self, scope: RowScope) -> Result<&dyn EntityKeys, EntityOpError> {
        let keys = match self.held.entry(scope) {
            std::collections::hash_map::Entry::Occupied(held) => held.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.source.space_keys(scope)?)
            }
        };
        Ok(&**keys)
    }
}

/// Count inbound references to `entity_id` within `scope`, returning as
/// soon as the running sum exceeds zero.
///
/// Inbound references are summed across three sources, in cheapest-first
/// order so the common case (a referenced entity) exits on the first
/// hit:
/// 1. active statements whose **subject** is the entity
///    (`STATEMENTS_BY_SUBJECT_TABLE` range for the scope + entity);
/// 2. relations **from** the entity (`relation_list_from`);
/// 3. relations **to** the entity (`relation_list_to`);
///
/// Anti-flap: this counts ANY present inbound row — active OR
/// tombstoned-but-not-yet-reclaimed. A reclaimed row is already
/// physically gone, so `== 0` means the entity is truly orphaned and safe
/// to tombstone; a row that is tombstoned-within-grace still counts,
/// because it may yet be reverted and pointing at a GC'd entity would
/// orphan it. The return value is therefore a lower bound on the true
/// reference count — exact only when it is `0`, which is all the caller
/// needs (eligibility is `== 0`).
///
/// The `scope` prefix bounds every range to one `(namespace, space)`, so
/// the count can never observe another tenant's rows.
pub fn entity_inbound_reference_count(
    rtxn: &ReadTransaction,
    scope: RowScope,
    entity_id: EntityId,
) -> Result<u64, crate::relation::ops::RelationOpError> {
    use crate::relation::ops::{relation_list_from, relation_list_to, RelationListFilter};
    use crate::tables::statement::STATEMENTS_BY_SUBJECT_TABLE;

    let ns = scope.namespace_id;
    let sp = scope.space_id_bytes;
    let eid = entity_id.to_bytes();

    // 1. Statements where subject == entity. The subject-anchored index
    // key is `(ns, space, subject, kind, predicate_id, is_current,
    // statement_id)`; range the whole `(kind, predicate, is_current,
    // statement)` suffix for this scope + subject and stop on the first
    // present row.
    {
        let t = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        let lo = (ns, sp, eid, 0u8, 0u32, 0u8, [0u8; 16]);
        let hi = (ns, sp, eid, u8::MAX, u32::MAX, 1u8, [0xffu8; 16]);
        if t.range(lo..=hi)?.next().is_some() {
            return Ok(1);
        }
    }

    // 2 + 3. Relations from / to the entity, via the unified edge table.
    // The default filter keeps `current_only = false`, so tombstoned-
    // within-grace relations still count (anti-flap).
    let filter = RelationListFilter::default();
    if !relation_list_from(rtxn, scope, entity_id, &filter)?.is_empty() {
        return Ok(1);
    }
    if !relation_list_to(rtxn, scope, entity_id, &filter)?.is_empty() {
        return Ok(1);
    }

    Ok(0)
}

/// Whether anything readable still cites `entity_id`, evaluated inside
/// an open write transaction.
///
/// A row is collected only when nothing readable cites it: a surviving
/// statement or relation row keeps the row, **unnamed**, rather than
/// leaving a citation pointing at nothing.
///
/// **Readable is the load-bearing word.** An index row is not a citation
/// on its own: the claim it points at must be one a read can still reach
/// ([`StatementMetadata::is_readable`], and for a relation its sidecar's
/// tombstone, which `relation_tombstone` sets without removing the edge
/// row). A voided or retracted claim is excluded from every read, so
/// counting it would keep an orphaned entity row — and with it §6b's name
/// tag, a keyed digest no data-key destruction reaches — alive
/// indefinitely, while §9a read the cited row as *completing* the scope and
/// reported no miss (**I4**).
///
/// Reads the statement subject and object indexes and the edge table
/// directly, because the collection pass runs inside the same
/// transaction that removes the row.
///
/// [`StatementMetadata::is_readable`]: crate::tables::statement::StatementMetadata::is_readable
pub fn entity_is_cited_inside_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity_id: EntityId,
) -> Result<bool, EntityOpError> {
    use crate::tables::edge::{range_bounds, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
    use crate::tables::relation::RELATION_METADATA_TABLE;
    use crate::tables::statement::{
        object_index_bounds, OpenStatementRows, StatementMetadata,
        STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE,
    };
    use brain_core::NodeRef;

    let ns = scope.namespace_id;
    let sp = scope.space_id_bytes;
    let eid = entity_id.to_bytes();

    let mut cited_statements: Vec<[u8; 16]> = Vec::new();
    {
        let t = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        let lo = (ns, sp, eid, [0u8; 16]);
        let hi = (ns, sp, eid, [0xffu8; 16]);
        for entry in t.range(lo..=hi)? {
            let (k, _) = entry?;
            cited_statements.push(k.value().3);
        }
    }
    {
        let t = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
        let (lo, hi) = object_index_bounds(scope, eid, None);
        for entry in t.range(lo..=hi)? {
            let (_, v) = entry?;
            cited_statements.push(v.value());
        }
    }
    {
        let t = wtxn.open_statement_rows()?;
        for id in cited_statements {
            let row: Option<StatementMetadata> = t.get(&id)?.map(|g| g.value());
            if row.is_some_and(|m| m.is_readable()) {
                return Ok(true);
            }
        }
    }

    let (lo, hi) = range_bounds(NodeRef::Entity(entity_id), None);
    let mut edge_relations: Vec<[u8; 16]> = Vec::new();
    for table in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
        let t = wtxn.open_table(table)?;
        for entry in t.range(lo.as_slice()..=hi.as_slice())? {
            let (k, _) = entry?;
            // The disambiguator is the relation id; a non-relation edge
            // carries the zero disambiguator and no sidecar, so it counts
            // as readable on its own.
            match EdgeKey::decode(k.value()) {
                Ok(key) => edge_relations.push(key.disambiguator),
                Err(_) => return Ok(true),
            }
        }
    }
    {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        for id in edge_relations {
            match t.get(&id)?.map(|g| g.value()) {
                Some(row) if row.is_tombstoned() => {}
                // No sidecar: the edge is not a relation's, so nothing
                // withdraws it and it keeps the entity.
                _ => return Ok(true),
            }
        }
    }
    Ok(false)
}

/// Little-endian byte image of an entity vector. Safe, no-unsafe
/// conversion (the arena's `bytemuck::Pod` cast lives in `brain-storage`,
/// the one crate that's allowed `unsafe`). Compile-time array sizing
/// keeps the dimensionality honest.
fn vector_to_bytes(vector: &[f32; VECTOR_DIM]) -> [u8; ENTITY_VECTOR_BYTES] {
    let mut out = [0u8; ENTITY_VECTOR_BYTES];
    for (i, v) in vector.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Inverse of [`vector_to_bytes`]. Reads `VECTOR_DIM` little-endian f32s
/// out of the byte image.
fn bytes_to_vector(bytes: &[u8; ENTITY_VECTOR_BYTES]) -> [f32; VECTOR_DIM] {
    let mut out = [0.0f32; VECTOR_DIM];
    for (i, slot) in out.iter_mut().enumerate() {
        let chunk: [u8; 4] = bytes[i * 4..(i + 1) * 4]
            .try_into()
            .expect("invariant: fixed slice");
        *slot = f32::from_le_bytes(chunk);
    }
    out
}

/// Persist an entity's embedding vector. Idempotent: upserts on the
/// EntityId key, so a re-resolved entity overwrites with the same vector.
///
/// A vector reconstructs its source text, so it is name-derived
/// structure at space scope, not payload: it is removed when the entity
/// loses its last readable mention and rebuilt from the mentions that
/// survive.
pub fn entity_vector_put(
    wtxn: &WriteTransaction,
    id: EntityId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), EntityOpError> {
    let bytes = vector_to_bytes(vector);
    let mut t = wtxn.open_table(ENTITY_VECTORS_TABLE)?;
    t.insert(&id.to_bytes(), &bytes)?;
    Ok(())
}

/// Drop an entity's persisted vector.
pub fn entity_vector_remove(wtxn: &WriteTransaction, id: EntityId) -> Result<(), EntityOpError> {
    let mut t = wtxn.open_table(ENTITY_VECTORS_TABLE)?;
    t.remove(&id.to_bytes())?;
    Ok(())
}

/// Read a persisted entity vector. Returns `Ok(None)` when no vector
/// has been written for the entity.
pub fn entity_vector_get(
    rtxn: &ReadTransaction,
    id: EntityId,
) -> Result<Option<[f32; VECTOR_DIM]>, EntityOpError> {
    let t = rtxn.open_table(ENTITY_VECTORS_TABLE)?;
    let row = t.get(&id.to_bytes())?;
    Ok(row.map(|g| bytes_to_vector(&g.value())))
}

/// One row yielded by [`entity_iter_all_live_with_vectors`]:
/// `(EntityId, rendered canonical name, Option<vector>)`. A `Some`
/// vector goes straight into the HNSW at restart; a `None` triggers
/// re-embed of the rendered name.
pub type EntityRebuildRow = (EntityId, String, Option<[f32; VECTOR_DIM]>);

/// Iterate every live entity, returning `(EntityId, rendered canonical
/// name, Option<vector>)`. The startup rebuild uses this to drive the
/// entity HNSW from durable vectors.
pub fn entity_iter_all_live_with_vectors(
    rtxn: &ReadTransaction,
    keys: &dyn crate::EntityKeySource,
) -> Result<Vec<EntityRebuildRow>, EntityOpError> {
    let mut ids: Vec<([u8; 16], RowScope)> = Vec::new();
    {
        let entities = rtxn.open_table(ENTITIES_TABLE)?;
        for entry in entities.iter()? {
            let (k, v) = entry?;
            let row = v.value();
            if row.flags & flags::TOMBSTONED != 0 {
                continue;
            }
            ids.push((k.value(), row.scope()));
        }
    }
    let vectors = rtxn.open_table(ENTITY_VECTORS_TABLE)?;
    let mut space_keys = ScopeKeys::new(keys);
    let mut out = Vec::with_capacity(ids.len());
    for (id_bytes, scope) in ids {
        let id = EntityId::from(id_bytes);
        let vector = vectors.get(&id_bytes)?.map(|g| bytes_to_vector(&g.value()));
        let name = entity_rendered_name(rtxn, space_keys.get(scope)?, id)?
            .map_or_else(String::new, |n| n.canonical_name);
        out.push((id, name, vector));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Write paths.
// ---------------------------------------------------------------------------

/// Insert a new entity and record its first mention.
///
/// An entity is created **by** a mention: the identity row carries the
/// name tag of `mention.payload.spelling`, and the spelling itself is
/// sealed onto the mention under the writing subject's data key. There
/// is no way to create a nameless entity, and no way to create one
/// without a contributing subject.
///
/// Writes the identity row, the uniqueness index row, the by-type
/// listing row, the mention and its two enumeration indexes, and the
/// trigrams the spelling implies.
///
/// Errors:
/// - [`EntityOpError::UnknownEntityType`] if `entity.entity_type` is
///   not present in `entity_types`.
/// - [`EntityOpError::DuplicateNameTag`] if the tag already names an
///   existing entity in this `(scope, type)` — two subjects naming the
///   same thing therefore produce **one** entity and one id.
/// - [`EntityOpError::Key`] if the space key or the subject's data key
///   is not loaded.
///
/// Does NOT write the HNSW embedding.
pub fn entity_put(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    entity_type: EntityTypeId,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    require_entity_type_exists(wtxn, entity_type)?;
    put_identity(wtxn, keys, scope, entity_id, entity_type, None, mention)
}

/// Graph rows use zero in the type index for assertion entities with open types.
pub const OPEN_ASSERTION_ENTITY_TYPE: EntityTypeId = EntityTypeId(0);

/// Create an assertion entity with the open `kind` its creating evidence
/// gives it, recorded as that memory's kind evidence; later memories add
/// theirs ([`entity_record_kind_evidence`]).
pub fn put_assertion_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    entity_type: EntityTypeId,
    kind: Option<&brain_core::EntityKind>,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    put_assertion_entity_ordered(
        wtxn,
        keys,
        scope,
        entity_id,
        entity_type,
        kind,
        mention,
        MentionOrder::Arrival,
    )
}

/// [`put_assertion_entity`], with the creating spelling and kind evidence
/// taking their place by `order`.
#[allow(clippy::too_many_arguments)]
pub fn put_assertion_entity_ordered(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    entity_type: EntityTypeId,
    kind: Option<&brain_core::EntityKind>,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    if entity_type != OPEN_ASSERTION_ENTITY_TYPE {
        require_entity_type_exists(wtxn, entity_type)?;
    }
    let tag = name_tag_of(
        keys,
        wtxn.tag_generation(scope)?,
        entity_type,
        &mention.payload.spelling,
    )?;
    put_tagged_identity(
        wtxn,
        keys,
        scope,
        TaggedIdentity {
            entity_id,
            entity_type,
            kind,
            tag,
            open: None,
            speaker: None,
        },
        mention,
        order,
    )
}

/// Create the assertion entity of a declared individual of `kind` whose
/// spelling an entity of another kind holds: its identity tag is the spelling
/// qualified by the kind ([`kind_qualified_tag`]), and the plain spelling is
/// its alias. The creating spelling and kind evidence take their place by
/// `order`.
#[allow(clippy::too_many_arguments)]
pub fn put_kind_qualified_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    entity_type: EntityTypeId,
    kind: &brain_core::EntityKind,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    if entity_type != OPEN_ASSERTION_ENTITY_TYPE {
        require_entity_type_exists(wtxn, entity_type)?;
    }
    let tag = kind_qualified_tag(
        keys,
        wtxn.tag_generation(scope)?,
        entity_type,
        &mention.payload.spelling,
        kind,
    )?;
    put_tagged_identity(
        wtxn,
        keys,
        scope,
        TaggedIdentity {
            entity_id,
            entity_type,
            kind: Some(kind),
            tag,
            open: None,
            speaker: None,
        },
        mention,
        order,
    )
}

/// Create the open entity `entity_id` of the open entity type for a
/// referring role no identity resolved ([`EntityStanding::Open`]), under the
/// key `identity` names, whose words are `key_words`, scoped to `anchor`: a
/// named one holds the name's tag as its identity tag, a described one the
/// description's own tag ([`described_tag`]) scoped to its anchor, never the
/// tag of a name. The mention's spelling is the role's cited words and is
/// the entity's display name; no spelling of an open entity is indexed as a
/// name. The identity words are kept sealed for re-keying
/// ([`super::key_words`]).
///
/// [`EntityStanding::Open`]: crate::tables::entity::EntityStanding::Open
#[allow(clippy::too_many_arguments)]
pub fn put_open_entity_ordered(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    identity: OpenIdentity,
    key_words: &str,
    anchor: Option<EntityId>,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    let shape = match identity {
        OpenIdentity::Named => IdentityShape::Named,
        OpenIdentity::Described => IdentityShape::Described,
    };
    let tag = keys.name_tag(
        wtxn.tag_generation(scope)?,
        OPEN_ASSERTION_ENTITY_TYPE,
        &super::key_words::identity_preimage(shape, key_words, anchor)?,
    )?;
    put_tagged_identity(
        wtxn,
        keys,
        scope,
        TaggedIdentity {
            entity_id,
            entity_type: OPEN_ASSERTION_ENTITY_TYPE,
            kind: None,
            tag,
            open: Some(identity),
            speaker: None,
        },
        mention,
        order,
    )?;
    keep_identity_words(
        wtxn,
        keys,
        scope,
        entity_id,
        tag,
        super::key_words::Words {
            text: key_words,
            anchor,
            shape: Some(shape),
        },
        mention,
    )
}

/// The identity tag of the group `speaker` speaks for, described by
/// `description` (`None` for "we" or "us" alone).
///
/// # Errors
/// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed.
pub fn speaker_group_tag(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    speaker: EntityId,
    description: Option<&str>,
) -> Result<NameTag, EntityOpError> {
    Ok(keys.name_tag(
        generation,
        OPEN_ASSERTION_ENTITY_TYPE,
        &super::key_words::identity_preimage(
            IdentityShape::SpeakerGroup,
            description.unwrap_or_default(),
            Some(speaker),
        )?,
    )?)
}

/// Create the group `speaker` speaks for ([`EntityRole::SpeakerGroup`]),
/// described by `description`, of `kind`: a confirmed entity of the open
/// type whose identity tag is its speaker and description
/// ([`speaker_group_tag`]). The mention's spelling is the memory's words for
/// the group and is its display name; no spelling of a group is indexed as a
/// name. A described group is also held under its description scoped to
/// its speaker, so "my team" by the same speaker binds it. The identity words
/// are kept sealed for re-keying ([`super::key_words`]).
///
/// [`EntityRole::SpeakerGroup`]: crate::tables::entity::EntityRole::SpeakerGroup
#[allow(clippy::too_many_arguments)]
pub fn put_speaker_group_ordered(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    speaker: EntityId,
    description: Option<&str>,
    kind: Option<&brain_core::EntityKind>,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    let tag = speaker_group_tag(keys, wtxn.tag_generation(scope)?, speaker, description)?;
    put_tagged_identity(
        wtxn,
        keys,
        scope,
        TaggedIdentity {
            entity_id,
            entity_type: OPEN_ASSERTION_ENTITY_TYPE,
            kind,
            tag,
            open: None,
            speaker: Some(speaker),
        },
        mention,
        order,
    )?;
    keep_identity_words(
        wtxn,
        keys,
        scope,
        entity_id,
        tag,
        super::key_words::Words {
            text: description.unwrap_or_default(),
            anchor: Some(speaker),
            shape: Some(IdentityShape::SpeakerGroup),
        },
        mention,
    )?;
    if let Some(description) = description {
        super::descriptions::describe_entity(
            wtxn,
            keys,
            scope,
            entity_id,
            description,
            Some(speaker),
            super::key_words::StatedBy {
                memory: mention.memory_id,
                subject: mention.subject,
            },
        )?;
    }
    Ok(())
}

/// Keeps the words the identity tag `tag` of `entity` is derived from,
/// stated by the memory and subject of `mention`.
fn keep_identity_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: EntityId,
    tag: NameTag,
    words: super::key_words::Words<'_>,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    super::key_words::keep_words(
        wtxn,
        keys,
        scope,
        entity,
        crate::tables::entity::KeyWordsUse::Identity,
        tag,
        words,
        super::key_words::StatedBy {
            memory: mention.memory_id,
            subject: mention.subject,
        },
    )?;
    Ok(())
}

/// Records that the live entity `entity` is an agent of a memory's source
/// ([`EntityRole::SourceAgent`]). Returns whether the row changed: a source
/// agent stays one and a speaker's group never becomes one.
///
/// # Errors
/// [`EntityOpError::NotFound`] for an absent entity, or the storage error
/// redb reports.
///
/// [`EntityRole::SourceAgent`]: crate::tables::entity::EntityRole::SourceAgent
pub fn entity_mark_source_agent(
    wtxn: &WriteTransaction,
    entity: EntityId,
) -> Result<bool, EntityOpError> {
    let mut row =
        entity_identity_get_inside_wtxn(wtxn, entity)?.ok_or(EntityOpError::NotFound(entity))?;
    if !row.mark_source_agent() {
        return Ok(false);
    }
    wtxn.open_table(ENTITIES_TABLE)?
        .put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    Ok(true)
}

/// The identity tag of an open entity created under the description
/// `words` scoped to `anchor`: the description qualified apart from every
/// name, so a described entity never holds the tag of a name spelled the
/// same way, and apart from the same description scoped to another anchor.
pub fn described_tag(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    entity_type: EntityTypeId,
    words: &str,
    anchor: Option<EntityId>,
) -> Result<NameTag, EntityOpError> {
    Ok(keys.name_tag(
        generation,
        entity_type,
        &super::key_words::identity_preimage(IdentityShape::Described, words, anchor)?,
    )?)
}

/// The preimage of a described identity tag: the normalised description and
/// a separator no normalised spelling holds.
#[must_use]
pub fn described_name(normalized: &str) -> String {
    format!("{normalized}\u{1e}")
}

/// The identity tag of a declared individual of `kind` spelled `spelling`
/// whose plain tag an entity of another kind holds: the spelling qualified by
/// the kind. Its plain spelling is an alias, so an untyped lookup of the
/// spelling sees both entities and a lookup of either kind picks its own.
pub fn kind_qualified_tag(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    entity_type: EntityTypeId,
    spelling: &str,
    kind: &brain_core::EntityKind,
) -> Result<NameTag, EntityOpError> {
    Ok(keys.name_tag(
        generation,
        entity_type,
        &kind_qualified_name(&normalize_name(spelling), kind.as_str()),
    )?)
}

/// The preimage of a kind-qualified identity tag: the normalised spelling
/// and the kind, joined by a separator no normalised spelling holds.
#[must_use]
pub fn kind_qualified_name(normalized: &str, kind: &str) -> String {
    format!("{normalized}\u{1f}{kind}")
}

fn put_identity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
    entity_type: EntityTypeId,
    kind: Option<&brain_core::EntityKind>,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    let tag = keys.name_tag(
        wtxn.tag_generation(scope)?,
        entity_type,
        &normalize_name(&mention.payload.spelling),
    )?;
    put_tagged_identity(
        wtxn,
        keys,
        scope,
        TaggedIdentity {
            entity_id,
            entity_type,
            kind,
            tag,
            open: None,
            speaker: None,
        },
        mention,
        MentionOrder::Arrival,
    )
}

/// The identity row a creation writes: the entity, its type, the kind its
/// creating evidence gives it, the name tag it holds, and for an open entity
/// the key it was created under.
struct TaggedIdentity<'a> {
    entity_id: EntityId,
    entity_type: EntityTypeId,
    kind: Option<&'a brain_core::EntityKind>,
    tag: NameTag,
    open: Option<OpenIdentity>,
    /// For a speaker's group, the speaker it speaks for.
    speaker: Option<EntityId>,
}

fn put_tagged_identity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    identity: TaggedIdentity<'_>,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<(), EntityOpError> {
    let TaggedIdentity {
        entity_id,
        entity_type,
        kind,
        tag,
        open,
        speaker,
    } = identity;
    let tag_key: ByNameTagKey = (
        scope.namespace_id,
        scope.space_id_bytes,
        entity_type.raw(),
        tag,
    );

    // The uniqueness constraint. The index is keyed single-value PER
    // SCOPE; the same tag under a different `(namespace, space)` is a
    // distinct entity, not a collision.
    {
        let t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        let existing = t.get(&tag_key)?.map(|g| g.value());
        if let Some(bytes) = existing {
            return Err(EntityOpError::DuplicateNameTag {
                type_id: entity_type,
                existing: EntityId::from(bytes),
            });
        }
    }

    let mut row = EntityMetadata::new_identity(entity_id, scope, entity_type, tag);
    if let Some(identity) = open {
        row = row.opened(identity);
    }
    if let Some(speaker) = speaker {
        row = row.speaking_for(speaker);
    }
    if let Some(kind) = kind {
        if row.record_kind_evidence(kind, order.origin()) {
            let vote = order.origin().map(|origin| (origin, mention.memory_id));
            record_kind_vote(wtxn, scope, entity_id, kind, vote)?;
        }
    }
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    }
    {
        let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        put_name_binding(wtxn, &mut t, tag_key, row.entity_id_bytes)?;
    }
    // By-(scope, type) listing index — the capped ENTITY_LIST walk
    // range-scans this instead of the cross-tenant primary table.
    {
        let mut t = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
        t.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                entity_type.raw(),
                row.entity_id_bytes,
            ),
            &(),
        )?;
    }

    entity_mention_record_ordered(wtxn, keys, entity_id, mention, order)?;
    Ok(())
}

/// Create an entity whose name and attributes come from one mention,
/// given as a [`brain_core::Entity`].
///
/// The convenience a caller holding a rendered entity wants: it reads the
/// id, the type, the spelling and the attribute blob off the entity and
/// files the rest as the mention. It exists because a `brain_core::Entity`
/// is a *rendered* view — a name plus the row it was rendered from — and a
/// create is the one place a caller supplies both halves at once.
///
/// `subject` is `None` for a tenant's own name, and always `None` for an
/// entity in the namespace's reserved knowledge space, where a subject is
/// refused.
///
/// # Errors
/// [`EntityOpError::Unnamed`] if `entity` has no `canonical_name`: an
/// unnamed entity has no spelling to file. Otherwise as [`entity_put`].
#[allow(clippy::too_many_arguments)]
pub fn entity_put_named(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: &Entity,
    subject: Option<SubjectId>,
    session: SessionId,
    memory_id: MemoryId,
    recorded_at_unix_nanos: u64,
) -> Result<(), EntityOpError> {
    let Some(spelling) = entity.canonical_name.clone() else {
        return Err(EntityOpError::Unnamed(entity.id));
    };
    let mention = MentionWrite {
        subject,
        session,
        memory_id,
        recorded_at_unix_nanos,
        payload: MentionPayload::new(
            spelling,
            AttributeIntent::Set(entity.attributes.as_bytes().to_vec()),
        ),
    };
    entity_put(wtxn, keys, scope, entity.id, entity.entity_type, &mention)
}

/// Entity evidence referenced by a checked assertion slot.
#[derive(Clone, Copy)]
pub enum AssertionEntityEvidence {
    Finding(SpanId),
    /// A name cited by its span in the memory text.
    Text(brain_core::time::Span),
}

/// How a spelling named the one live entity it resolved to, with the tag of
/// the spelling it was looked up by when the lookup read other entities'
/// names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamedBy {
    /// The entity's own name, and no other live entity holds the spelling.
    Name,
    /// An alias, or a name whose entity was merged into the one it names.
    Alias(NameTag),
    /// The one of the mention's kind among several the spelling names.
    Kind(NameTag),
}

pub enum AssertionEntityResolution<'a> {
    Existing(EntityId, NamedBy),
    Vacant {
        tag: NameTag,
        spelling: &'a str,
    },
    /// The spelling, of tag `0`, names several live entities, none alone of
    /// the mention's kind.
    Several(NameTag),
    /// A blank or over-long spelling (no tag), or a spelling of tag `0`
    /// naming a dead entity or more entities than a merge gathers.
    Unresolved(Option<NameTag>),
}

/// Resolve cited identity in the attempt's exact space and entity type. Vacant names
/// can be staged for creation by the owner when the assertion is admitted.
/// A source role's type comes from its active schema binding.
pub fn resolve_assertion_entity<'a>(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    input: &AdmissionInput<'a>,
    entity_type: EntityTypeId,
    evidence: AssertionEntityEvidence,
    kind: Option<&brain_core::EntityKind>,
) -> Result<AssertionEntityResolution<'a>, EntityOpError> {
    let spelling = match evidence {
        AssertionEntityEvidence::Finding(id) => input.findings().get(id).and_then(|finding| {
            let labels = input.schema().detection_labels();
            let label = labels.get(finding.label)?;
            (labels.kind(finding.label)
                == Some(brain_core::nodes::assertion_derivation::LabelGroupKind::Entity)
                && label
                    .entity_type
                    .is_none_or(|declared| declared == entity_type))
            .then(|| finding.span.slice(input.text()).ok())
            .flatten()
            .filter(|text| text.len() <= MAX_SLOT_SPAN_BYTES)
        }),
        AssertionEntityEvidence::Text(span) => span
            .slice(input.text())
            .ok()
            .filter(|text| text.len() <= MAX_SLOT_SPAN_BYTES),
    };
    let Some(spelling) = spelling.filter(|spelling| !spelling.trim().is_empty()) else {
        return Ok(AssertionEntityResolution::Unresolved(None));
    };
    let scope = RowScope::new(input.namespace(), input.identity().space());
    resolve_assertion_spelling(txn, keys, scope, entity_type, spelling, kind)
}

/// Resolve `spelling`, a mention of `kind`, against the names and aliases of
/// `entity_type` in `scope`: the one live entity it names, whatever its kind,
/// else the one of exactly `kind` among several; `Vacant` when it names none,
/// `Several` when it names several of other kinds, and `Unresolved` when it
/// names a dead one.
pub fn resolve_assertion_spelling<'a>(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_type: EntityTypeId,
    spelling: &'a str,
    kind: Option<&brain_core::EntityKind>,
) -> Result<AssertionEntityResolution<'a>, EntityOpError> {
    let tag = name_tag_of(keys, txn.tag_generation(scope)?, entity_type, spelling)?;
    let Some((named, own_name)) = named_by_tag(txn, scope, entity_type, tag)? else {
        return Ok(AssertionEntityResolution::Unresolved(Some(tag)));
    };
    Ok(match named.as_slice() {
        [] => AssertionEntityResolution::Vacant { tag, spelling },
        [(only, _)] if own_name == Some(*only) => {
            AssertionEntityResolution::Existing(*only, NamedBy::Name)
        }
        [(only, _)] => AssertionEntityResolution::Existing(*only, NamedBy::Alias(tag)),
        several => {
            let mut same = several.iter().filter(|(_, held)| {
                kind.is_some_and(|kind| held.as_deref() == Some(kind.as_str()))
            });
            match (same.next(), same.next()) {
                (Some((only, _)), None) => {
                    AssertionEntityResolution::Existing(*only, NamedBy::Kind(tag))
                }
                _ => AssertionEntityResolution::Several(tag),
            }
        }
    })
}

/// Live entities a spelling names, each with its kind.
type NamedSurvivors = Vec<(EntityId, Option<String>)>;

/// The live survivors `tag` names as a name or an alias, each with its kind,
/// and the entity holding `tag` as its own name when that entity is live and
/// unmerged; `None` when one is dead or they exceed the merge fan-in.
fn named_by_tag(
    txn: &WriteTransaction,
    scope: RowScope,
    entity_type: EntityTypeId,
    tag: NameTag,
) -> Result<Option<(NamedSurvivors, Option<EntityId>)>, EntityOpError> {
    let (namespace, space, type_raw) =
        (scope.namespace_id, scope.space_id_bytes, entity_type.raw());
    let names = txn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let canonical = names
        .get((namespace, space, type_raw, tag))?
        .map(|entry| entry.value());
    let aliases = txn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let alias_range =
        (namespace, space, type_raw, tag, [0; 16])..=(namespace, space, type_raw, tag, [255; 16]);
    let alias_ids = aliases
        .range(alias_range)?
        .map(|entry| entry.map(|(key, _)| key.value().4));
    let own = canonical.map(EntityId::from_bytes);
    let mut own_name = None;
    let mut named: NamedSurvivors = Vec::new();
    for (index, id) in canonical.into_iter().map(Ok).chain(alias_ids).enumerate() {
        let id = EntityId::from_bytes(id?);
        if index > MERGE_FAN_IN_MAX + 1 {
            return Ok(None);
        }
        let Some(survivor) = scoped_assertion_survivor(txn, scope, entity_type, id)? else {
            return Ok(None);
        };
        if index == 0 && own == Some(survivor) {
            own_name = own;
        }
        if named.iter().all(|(seen, _)| *seen != survivor) {
            let held = entity_identity_get_inside_wtxn(txn, survivor)?.and_then(|row| row.kind);
            named.push((survivor, held));
        }
    }
    Ok(Some((named, own_name)))
}

fn scoped_assertion_survivor(
    txn: &WriteTransaction,
    scope: RowScope,
    entity_type: EntityTypeId,
    id: EntityId,
) -> Result<Option<EntityId>, EntityOpError> {
    let mut current = id;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(txn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.entity_type() != entity_type || row.is_tombstoned() {
            return Ok(None);
        }
        let Some(next) = row.merged_into() else {
            return Ok(Some(current));
        };
        current = next;
    }
    Err(EntityOpError::MergeRedirectCycle(id))
}

/// Resolve `spelling` to an existing entity of `entity_type` or create
/// one, then record `mention` against it. Returns the entity's id.
///
/// This is the write path the extractor and the caller-facing create
/// both want: two subjects naming the same thing converge on one id
/// through the tag, and each still contributes its own mention.
///
/// # Errors
/// As [`entity_put`], minus `DuplicateNameTag` — a duplicate tag is the
/// resolution, not a failure.
pub fn entity_resolve_or_create(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    new_id: EntityId,
    entity_type: EntityTypeId,
    mention: &MentionWrite,
) -> Result<EntityId, EntityOpError> {
    require_entity_type_exists(wtxn, entity_type)?;
    let tag = keys.name_tag(
        wtxn.tag_generation(scope)?,
        entity_type,
        &normalize_name(&mention.payload.spelling),
    )?;
    let existing: Option<EntityId> = {
        let t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        let found = t
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                entity_type.raw(),
                tag,
            ))?
            .map(|g| EntityId::from(g.value()));
        found
    };
    match existing {
        Some(id) => {
            entity_mention_record(wtxn, keys, id, mention)?;
            Ok(id)
        }
        None => {
            entity_put(wtxn, keys, scope, new_id, entity_type, mention)?;
            Ok(new_id)
        }
    }
}

/// Move an entity to a different declared type.
///
/// Every secondary index keys on the type, so a type change re-buckets
/// the identity tag, every alias tag and every trigram. The tag itself
/// changes too — it is a digest of `(type, name)` — so none of them can
/// be re-keyed from the old key: each is recomputed from the spellings
/// the entity's mentions carry, which is why a type change needs the
/// keys that read them, and why a spelling that is not on a mention
/// cannot survive one.
///
/// # Errors
/// [`EntityOpError::DuplicateNameTag`] if the new type already has an
/// entity under this name.
pub fn entity_retype(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
    new_type: EntityTypeId,
) -> Result<(), EntityOpError> {
    let current = read_entity_inside_wtxn(wtxn, id)?.ok_or(EntityOpError::NotFound(id))?;
    require_live(&current)?;
    require_entity_type_exists(wtxn, new_type)?;
    if current.entity_type_id == new_type.raw() {
        return Ok(());
    }
    let scope = current.scope();
    let mentions = entity_mention_views_inside_wtxn(wtxn, keys, id)?;
    let name = rendered_name_from(scope, keys, &mentions, MentionResidency::LiveOrArchived);

    // Tear the old buckets down before computing the new ones, so a
    // self-collision cannot see its own row.
    teardown_resolver_indexes(wtxn, keys, &current)?;

    let new_tag = match name.as_ref() {
        Some(n) => keys.name_tag(
            wtxn.tag_generation(scope)?,
            new_type,
            &normalize_name(&n.canonical_name),
        )?,
        None => crate::tables::entity_mention::NO_NAME_TAG,
    };
    if new_tag != crate::tables::entity_mention::NO_NAME_TAG {
        let key: ByNameTagKey = (
            scope.namespace_id,
            scope.space_id_bytes,
            new_type.raw(),
            new_tag,
        );
        let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        let taken = t.get(&key)?.map(|g| g.value());
        if let Some(bytes) = taken {
            return Err(EntityOpError::DuplicateNameTag {
                type_id: new_type,
                existing: EntityId::from(bytes),
            });
        }
        put_name_binding(wtxn, &mut t, key, current.entity_id_bytes)?;
    }

    {
        let mut t = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
        t.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            current.entity_type_id,
            current.entity_id_bytes,
        ))?;
        t.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                new_type.raw(),
                current.entity_id_bytes,
            ),
            &(),
        )?;
    }

    let mut next = current;
    next.entity_type_id = new_type.raw();
    next.name_tag = new_tag;
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &next.entity_id_bytes, &next)?;
    }
    mark_retyped_memory_counts_dirty(wtxn, scope, id)?;
    // Re-index every surviving spelling under the new type.
    for m in &mentions {
        let spelling = m.spelling();
        let aad = spelling.aad();
        if let Ok(plain) = keys.open_mention(spelling.subject(), &aad, spelling.sealed()) {
            if let Ok(payload) = MentionPayload::decode(&plain) {
                index_spelling(wtxn, keys, &next, &payload.spelling)?;
            }
        }
    }
    Ok(())
}

fn mark_retyped_memory_counts_dirty(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<(), EntityOpError> {
    let Some(identity) = super::wtxn_rows::mention_records_identity(wtxn, scope)? else {
        return Ok(());
    };
    let merged = entity_merged_from_inside_wtxn(wtxn, scope, entity)?;
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    for entity in std::iter::once(entity).chain(merged.entities) {
        let (low, high) = citations_of_entity_bounds(scope, entity);
        for entry in citations.range(low..=high)? {
            let (key, _) = entry?;
            let memory = key.value().5;
            if memories.get(memory)?.is_some_and(|row| {
                let row = row.value();
                scope.owns(row.namespace_id, row.space_id_bytes)
            }) {
                crate::MemoryCounts::mark_dirty(
                    wtxn,
                    scope,
                    identity,
                    MemoryId::from_be_bytes(memory),
                )
                .map_err(MentionStorageError::from)?;
            }
        }
    }
    Ok(())
}

/// Promote a spelling to the entity's identity key.
///
/// A rename moves the **identity tag**, which is what resolution keys
/// on, and demotes the old tag to an alias tag so the old spelling still
/// resolves. It records a mention, because a rename is a subject saying
/// what this thing is called.
///
/// It does **not** change the displayed name. A read renders an entity
/// by its earliest surviving mention, so the name a caller sees changes
/// only when the mentions change — by erasure, by `FORGET`, or when the
/// renaming subject's mention is itself the earliest surviving one.
///
/// # Errors
/// [`EntityOpError::DuplicateNameTag`] if another entity of this type
/// already holds the new name's tag, or [`EntityOpError::MentionCap`] if
/// the subject cannot record a distinct mention at capacity.
pub fn entity_rename(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    let current = read_entity_inside_wtxn(wtxn, id)?.ok_or(EntityOpError::NotFound(id))?;
    require_live(&current)?;
    let scope = current.scope();
    let entity_type = current.entity_type();
    let new_tag = keys.name_tag(
        wtxn.tag_generation(scope)?,
        entity_type,
        &normalize_name(&mention.payload.spelling),
    )?;
    if new_tag == current.name_tag {
        return record_mention(wtxn, keys, &current, mention, MentionOrder::Arrival);
    }

    let key: ByNameTagKey = (
        scope.namespace_id,
        scope.space_id_bytes,
        entity_type.raw(),
        new_tag,
    );
    {
        let t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        let taken = t.get(&key)?.map(|g| g.value());
        if let Some(bytes) = taken {
            return Err(EntityOpError::DuplicateNameTag {
                type_id: entity_type,
                existing: EntityId::from(bytes),
            });
        }
    }

    let old_tag = current.name_tag;
    let had_name_tag = current.has_name_tag();
    let mut next = current;
    next.name_tag = new_tag;
    next.embedding_version = next.embedding_version.saturating_add(1);
    record_mention(wtxn, keys, &next, mention, MentionOrder::Arrival)?;

    {
        let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        remove_name_binding(
            wtxn,
            &mut t,
            (
                scope.namespace_id,
                scope.space_id_bytes,
                entity_type.raw(),
                old_tag,
            ),
        )?;
        put_name_binding(wtxn, &mut t, key, next.entity_id_bytes)?;
    }
    // The displaced spelling keeps resolving, as an alias.
    if had_name_tag {
        put_alias_binding(
            wtxn,
            (
                scope.namespace_id,
                scope.space_id_bytes,
                entity_type.raw(),
                old_tag,
                next.entity_id_bytes,
            ),
        )?;
    }

    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &next.entity_id_bytes, &next)?;
    }
    Ok(())
}

/// Point this entity at a knowledge-base entity — the canonical name for
/// this thing in this namespace.
///
/// Asserted, never inferred: a background resolver may only propose one.
/// `kb_ref` is a plaintext pointer into the KB, which is why the KB must
/// name nothing subject-identifying.
pub fn entity_set_kb_ref(
    wtxn: &WriteTransaction,
    id: EntityId,
    kb_ref: Option<EntityId>,
) -> Result<(), EntityOpError> {
    let mut row = read_entity_inside_wtxn(wtxn, id)?.ok_or(EntityOpError::NotFound(id))?;
    row.kb_ref_bytes = kb_ref.map(EntityId::to_bytes);
    let mut t = wtxn.open_table(ENTITIES_TABLE)?;
    t.put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    Ok(())
}

// There is no "add an alias" operation, and that is a consequence
// rather than an omission. An alias tag is a keyed digest of
// `(entity type, normalised spelling)`, so it cannot be re-keyed into
// another type bucket without the spelling — and the spelling lives on a
// mention. An alias planted in the index with no mention behind it would
// therefore be silently lost by a type change, and unrecoverable after
// an erasure that reached nothing. Every spelling arrives the one way it
// can survive: on a mention, through `entity_mention_record`.

/// Tombstone an entity. Tears down the resolver indexes so the resolver
/// never sees the row again, removes every merge proposal naming it on
/// either side, sets `flags::TOMBSTONED`, and keeps the primary row for
/// audit / unmerge. Returns how many proposals were removed.
///
/// The mentions are left alone: a tombstone is a statement about
/// resolution, not about storage, so an untombstone restores the name.
/// The proposals are not restored: a tombstoned entity is no duplicate
/// candidate, and duplicate detection proposes it again once it is live.
pub fn entity_tombstone(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<usize, EntityOpError> {
    let current = read_entity_inside_wtxn(wtxn, id)?.ok_or(EntityOpError::NotFound(id))?;
    teardown_resolver_indexes(wtxn, keys, &current)?;
    let proposals_removed = super::duplicates::merge_proposals_remove_entity(wtxn, id)?;

    // The by-(scope, type) listing index is deliberately NOT torn down:
    // the primary row persists for audit/unmerge, and ENTITY_LIST supports
    // `include_tombstoned`, so the row must remain range-scannable. The
    // tombstone flag on the primary row is what the listing filters on.
    let scope = current.scope();
    let mut next = current;
    next.flags |= flags::TOMBSTONED;
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.put_graph_row(wtxn, &next.entity_id_bytes, &next)?;
    }
    crate::tables::entity_mention::unrank_entity(wtxn, scope, id)?;
    Ok(proposals_removed)
}

/// Remove every resolver structure that names this entity: its identity
/// tag, every alias tag, every trigram and its vector.
///
/// Used by tombstone, by a type change, and by the structural pass that
/// follows an erasure — name-derived structure at space scope is
/// rebuilt away rather than shredded, because an index cannot be both
/// encrypted and searchable.
pub fn teardown_resolver_indexes(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    row: &EntityMetadata,
) -> Result<(), EntityOpError> {
    let scope = row.scope();
    if row.has_name_tag() {
        let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        remove_name_binding(
            wtxn,
            &mut t,
            (
                scope.namespace_id,
                scope.space_id_bytes,
                row.entity_type_id,
                row.name_tag,
            ),
        )?;
    }
    {
        let mut t = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
        let mut victims: Vec<AliasTagKey> = Vec::new();
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            row.entity_type_id,
            [0u8; 32],
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            row.entity_type_id,
            [0xFFu8; 32],
            [0xFFu8; 16],
        );
        for entry in t.range(lo..=hi)? {
            let (k, _) = entry?;
            let key = k.value();
            if key.4 == row.entity_id_bytes {
                victims.push(key);
            }
        }
        for v in victims {
            if t.remove(v)?.is_some() {
                track_alias_binding(wtxn, v, false)?;
            }
        }
    }
    super::subject_names::unindex_subject_names(wtxn, scope, row.entity_id())?;
    super::trigram::remove_all_entity_trigrams(wtxn, scope, row.entity_type(), row.entity_id())?;
    entity_vector_remove(wtxn, row.entity_id())?;
    let _ = keys;
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Read the current `EntityMetadata` row for `id` inside a write
/// transaction. Returns `None` if the row doesn't exist.
fn read_entity_inside_wtxn(
    wtxn: &WriteTransaction,
    id: EntityId,
) -> Result<Option<EntityMetadata>, EntityOpError> {
    let t = wtxn.open_table(ENTITIES_TABLE)?;
    let row: Option<EntityMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    Ok(row)
}

/// Records that the memory written at `origin` gave the live entity `id` the
/// kind `kind`: the entity takes the kind most memories gave it, the one the
/// earliest write gave on a tie ([`EntityMetadata::record_kind_evidence`]). A
/// missing or merged entity is left as it is.
/// - Chat: Jivara is first seen as the audience of Velk's turn, which
///   declares no kind for her; her own turn, by a person, gives `person`.
/// - Chat: the dog Rufo is labelled `thing` in three memories and `person` in
///   one; it stays one entity of kind `thing`, with both kinds recorded.
pub fn entity_record_kind_evidence(
    wtxn: &WriteTransaction,
    id: EntityId,
    kind: &brain_core::EntityKind,
    vote: Option<KindVote>,
) -> Result<(), EntityOpError> {
    let Some(mut row) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(());
    };
    if row.merged_into_bytes.is_some() {
        return Ok(());
    }
    if let Some((origin, memory)) = vote {
        let key = kind_vote_key(row.scope(), id, kind.as_str(), origin.lsn(), memory);
        if wtxn
            .open_table(ENTITY_KIND_VOTES_TABLE)?
            .get(&key)?
            .is_some()
        {
            return Ok(());
        }
    }
    if !row.record_kind_evidence(kind, vote.map(|(origin, _)| origin)) {
        return Ok(());
    }
    record_kind_vote(wtxn, row.scope(), id, kind, vote)?;
    let mut t = wtxn.open_table(ENTITIES_TABLE)?;
    t.put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    Ok(())
}

/// The derived memory that casts a kind vote, with the origin of the write
/// it came from.
pub type KindVote = (brain_core::derivation_order::OriginKey, MemoryId);

/// Records the vote a derived memory cast for `kind` on `entity`; evidence
/// with no derived memory casts no vote row.
fn record_kind_vote(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    kind: &brain_core::EntityKind,
    vote: Option<KindVote>,
) -> Result<(), EntityOpError> {
    if let Some((origin, memory)) = vote {
        wtxn.open_table(ENTITY_KIND_VOTES_TABLE)?.insert(
            &kind_vote_key(scope, entity, kind.as_str(), origin.lsn(), memory),
            &(),
        )?;
    }
    Ok(())
}

/// Withdraws every kind vote `memory`, derived from the write at `origin`,
/// cast on the live entity `id`, so its kind is the one the remaining
/// evidence gives it, as if the memory had never been written ([`EntityMetadata::withdraw_kind_evidence`]).
/// A missing or merged entity is left as it is. Returns whether the entity's
/// row changed.
pub fn entity_withdraw_kind_votes(
    wtxn: &WriteTransaction,
    id: EntityId,
    (origin, memory): KindVote,
) -> Result<bool, EntityOpError> {
    let Some(mut row) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(false);
    };
    if row.merged_into_bytes.is_some() {
        return Ok(false);
    }
    let scope = row.scope();
    let kinds: Vec<String> = row.kind_evidence().iter().map(|e| e.kind.clone()).collect();
    let mut changed = false;
    let mut votes = wtxn.open_table(ENTITY_KIND_VOTES_TABLE)?;
    for kind in kinds {
        let key = kind_vote_key(scope, id, &kind, origin.lsn(), memory);
        if votes.remove(&key)?.is_none() {
            continue;
        }
        let first_origin = votes
            .range(
                (key.0, key.1, key.2, key.3, 0, [0; 16])
                    ..=(key.0, key.1, key.2, key.3, u64::MAX, [0xFF; 16]),
            )?
            .next()
            .transpose()?
            .map_or(KindEvidence::NO_ORIGIN, |(vote, _)| vote.value().4);
        changed |= row.withdraw_kind_evidence(&kind, first_origin);
    }
    drop(votes);
    if changed {
        wtxn.open_table(ENTITIES_TABLE)?
            .put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    }
    Ok(changed)
}

/// The identity row for `id` inside a write transaction, with no name
/// attached.
pub fn entity_identity_get_inside_wtxn(
    wtxn: &WriteTransaction,
    id: EntityId,
) -> Result<Option<EntityMetadata>, EntityOpError> {
    read_entity_inside_wtxn(wtxn, id)
}

/// Read an entity inside a write transaction, rendered by its earliest
/// surviving mention. The wtxn-scoped counterpart to [`entity_get`] —
/// apply functions need this because they receive the wtxn but mustn't
/// open a separate read transaction.
pub fn entity_get_inside_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<Entity>, EntityOpError> {
    let Some(row) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(None);
    };
    let mentions = entity_mention_views_inside_wtxn(wtxn, keys, id)?;
    let name = rendered_name_from(row.scope(), keys, &mentions, MentionResidency::Live);
    Ok(Some(row.render(name.as_ref())))
}

/// The canonical name and normalized-distinct aliases visible in a write transaction.
pub struct EntitySpellings {
    canonical: String,
    aliases: Vec<String>,
}

impl EntitySpellings {
    #[must_use]
    pub fn into_parts(self) -> (String, Vec<String>) {
        (self.canonical, self.aliases)
    }
}

/// Read spellings supported by live citations inside this transaction.
pub fn entity_spellings_inside_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<EntitySpellings>, EntityOpError> {
    let Some(entity) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(None);
    };
    let scope = entity.scope();
    let citations = WriteMentionCitations::open(wtxn)?;
    let table = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let (lo, hi) = mentions_of_entity_bounds(scope, id);
    let mut spellings = Vec::new();
    for entry in table.range(lo..=hi)? {
        let (_, value) = entry?;
        let stable = value.value();
        let mut live = false;
        let mut stated = false;
        for citation in citations.for_spelling(scope, &stable)? {
            let citation = citation?;
            if citation.is_archived() {
                continue;
            }
            live = true;
            // The remaining citations still undergo index validation.
            stated = stated
                || open_citation_payload(keys, &stable, &citation)
                    .is_ok_and(|payload| payload.resolved_from().is_none());
        }
        if live {
            if let Some(spelling) = NameSpelling::read(keys, &stable, stated) {
                spellings.push(spelling);
            }
        }
    }
    spellings.sort_unstable_by(|left, right| left.order_key().cmp(&right.order_key()));
    let mut spellings = spellings.into_iter();
    let Some(first) = spellings.next() else {
        return Ok(None);
    };
    let mut seen = HashSet::from([first.normalized]);
    let aliases = spellings
        .filter_map(|name| seen.insert(name.normalized).then_some(name.spelling))
        .collect();
    Ok(Some(EntitySpellings {
        canonical: first.spelling,
        aliases,
    }))
}

/// Read the canonical name supported by live citations inside this transaction.
pub fn entity_canonical_name_inside_wtxn(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<String>, EntityOpError> {
    Ok(walk_canonical_name(wtxn, keys, id)?.name)
}

#[derive(Default)]
struct CanonicalNameRead {
    name: Option<String>,
    #[cfg(test)]
    citations_visited: usize,
}

fn walk_canonical_name(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<CanonicalNameRead, EntityOpError> {
    let mut read = CanonicalNameRead::default();
    let Some(entity) = read_entity_inside_wtxn(wtxn, id)? else {
        return Ok(read);
    };
    let scope = entity.scope();
    let spellings = entity_mentions_inside_wtxn(wtxn, id)?;
    let citations = WriteMentionCitations::open(wtxn)?;
    let mut best: Option<NameSpelling> = None;
    for stable in spellings {
        let mut live_stated = None;
        for citation in citations.for_spelling(scope, &stable)? {
            let citation = citation?;
            #[cfg(test)]
            {
                read.citations_visited += 1;
            }
            if citation.is_archived() {
                continue;
            }
            let stated = open_citation_payload(keys, &stable, &citation)
                .is_ok_and(|payload| payload.resolved_from().is_none());
            live_stated = Some(stated);
            if stated {
                break;
            }
        }
        let Some(stated) = live_stated else {
            continue;
        };
        let Some(candidate) = NameSpelling::read(keys, &stable, stated) else {
            continue;
        };
        if best
            .as_ref()
            .is_none_or(|held| candidate.order_key() < held.order_key())
        {
            best = Some(candidate);
        }
    }
    read.name = best.map(|name| name.spelling);
    Ok(read)
}

/// Verify `type_id` is present in the `entity_types` registry.
/// Returns `UnknownEntityType` if not.
fn require_entity_type_exists(
    wtxn: &WriteTransaction,
    type_id: EntityTypeId,
) -> Result<(), EntityOpError> {
    let t = wtxn.open_table(ENTITY_TYPES_TABLE)?;
    if t.get(&type_id.raw())?.is_none() {
        return Err(EntityOpError::UnknownEntityType(type_id));
    }
    Ok(())
}

/// A bounded page of citations contributed by one subject in one scope.
/// The cursor is the stable subject-index key and last citation key.
pub fn subject_mention_key_page(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    after: Option<(MentionBySubjectKey, MentionCitationKey)>,
) -> Result<SubjectMentionKeyPage, EntityOpError> {
    const PAGE_SIZE: usize = 128;
    let index = wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let mentions = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let by_memory = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let by_session = wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?;
    let (lo, hi) = mentions_of_subject_bounds(scope, subject);
    let mut out = Vec::new();
    let start = after.map_or(Bound::Included(lo), |cursor| Bound::Included(cursor.0));
    for entry in index.range((start, Bound::Included(hi)))? {
        let (k, _) = entry?;
        let subject_key = k.value();
        let stable_key = mention_key_of_by_subject(k.value());
        let Some(spelling) = mentions.get(&stable_key)?.map(|guard| guard.value()) else {
            return Err(EntityOpError::MentionIndexCorrupt);
        };
        if spelling.scope() != scope
            || spelling.subject() != Some(subject)
            || spelling.by_subject_key() != subject_key
        {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let (c_lo, c_hi) = citations_for_mention_bounds(stable_key);
        let citation_start = match after {
            Some((after_subject_key, after_citation_key)) if after_subject_key == subject_key => {
                Bound::Excluded(after_citation_key)
            }
            _ => Bound::Included(c_lo),
        };
        for cite_entry in citations.range((citation_start, Bound::Included(c_hi)))? {
            let (citation_key, value) = cite_entry?;
            let citation = value.value();
            if citation.key() != citation_key.value()
                || citation.scope() != scope
                || citation.stable_key() != stable_key
                || by_memory.get(&citation.by_memory_key())?.is_none()
                || by_session.get(&citation.by_session_key())?.is_none()
            {
                return Err(EntityOpError::MentionIndexCorrupt);
            }
            out.push((spelling.entity_id(), citation.key(), citation.memory_id()));
            if out.len() == PAGE_SIZE {
                return Ok((out, Some((subject_key, citation.key()))));
            }
        }
    }
    Ok((out, None))
}

/// A bounded subject citation page and its optional continuation cursor.
pub type SubjectMentionKeyPage = (
    Vec<(EntityId, MentionCitationKey, MemoryId)>,
    Option<(MentionBySubjectKey, MentionCitationKey)>,
);

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod canonical_name_tests;

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use crate::test_support::FixtureGraphWrite;
    use crate::MetadataDb;
    use brain_core::EntityType;
    use tempfile::TempDir;

    #[test]
    fn fold_name_removes_default_ignorable_characters() {
        assert_eq!(fold_name("\u{200B}\u{200D}"), "");
        assert_eq!(fold_name("Ne\u{200B}ria"), fold_name("Neria"));
        assert_eq!(fold_name("  \u{FEFF}Neria\u{2060}  "), "neria");
        assert_eq!(fold_name("Neri\u{200B}\u{301}a"), fold_name("Nería"));
    }

    pub const NOW: u64 = 1_700_000_000_000_000_000;

    pub fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    pub fn fresh_db(dir: &TempDir) -> MetadataDb {
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("open")
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
        let txn = db.write_txn().unwrap();
        crate::test_support::fixture_entity_type(&txn, test_scope().namespace_id, "Person");
        txn.commit().unwrap();
        db
    }

    pub fn mention(memory: u128, at: u64, spelling: &str) -> MentionWrite {
        MentionWrite::named(
            FIXTURE_SUBJECT,
            SessionId::NONE,
            MemoryId::from_raw(memory),
            at,
            spelling,
        )
    }

    fn put(db: &MetadataDb, spelling: &str) -> EntityId {
        let id = EntityId::new();
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), NOW);
        entity_put(
            &wtxn,
            &*db.entity_keys(test_scope()).unwrap(),
            test_scope(),
            id,
            EntityType::PERSON_ID,
            &mention(1, NOW, spelling),
        )
        .unwrap();
        wtxn.publish();
        id
    }

    fn merge_for_resolution(db: &MetadataDb, source: EntityId, survivor: EntityId) {
        use crate::entity::merge::{merge_entity, MergeActor};

        let wtxn = db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            survivor,
            source,
            0.99,
            "duplicate".into(),
            MergeActor::Space(test_scope().space_id_bytes),
            crate::entity::merge::MergeAuthority::Reviewer,
            60,
            NOW + 1,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn resolve_survivor_enforces_redirect_hop_limit() {
        for unrelated_count in [0, 32] {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            for index in 0..unrelated_count {
                put(&db, &format!("unrelated {index}"));
            }
            let ids: Vec<_> = (0..=MERGE_REDIRECT_MAX_HOPS + 1)
                .map(|index| put(&db, &format!("redirect {index}")))
                .collect();
            for pair in ids[1..].windows(2) {
                merge_for_resolution(&db, pair[0], pair[1]);
            }
            // A merge refuses a chain past the hop cap, so the over-long
            // chain a damaged store could hold is written directly.
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(ENTITIES_TABLE).unwrap();
                let mut row = t.get(&ids[0].to_bytes()).unwrap().unwrap().value();
                row.merged_into_bytes = Some(ids[1].to_bytes());
                row.flags |= flags::MERGED;
                t.insert(&ids[0].to_bytes(), &row).unwrap();
            }
            wtxn.commit().unwrap();

            let rtxn = db.read_txn().unwrap();
            let keys = db.entity_keys(test_scope()).unwrap();
            let keys = &*keys;
            assert_eq!(
                resolve_survivor(&rtxn, keys, ids[1]).unwrap(),
                ids[MERGE_REDIRECT_MAX_HOPS + 1]
            );
            assert!(matches!(
                resolve_survivor(&rtxn, keys, ids[0]),
                Err(EntityOpError::MergeRedirectCycle(id)) if id == ids[0]
            ));

            let mut hops = 0;
            assert!(matches!(
                walk_merge_redirect(&rtxn, ids[0], |_| hops += 1),
                Err(EntityOpError::MergeRedirectCycle(_))
            ));
            assert_eq!(hops, MERGE_REDIRECT_MAX_HOPS);
        }
    }

    #[test]
    fn scored_resolution_uses_the_live_survivor() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let source = put(&db, "Acme Corp");
        let survivor = put(&db, "Acme");
        merge_for_resolution(&db, source, survivor);

        let keys = db.entity_keys(test_scope()).unwrap();

        let keys = &*keys;
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_resolve_scored(&rtxn, keys, test_scope(), "Acme Corp", 5).unwrap(),
            vec![(survivor, 1.0)]
        );
        let missing = EntityId::new();
        assert!(matches!(
            resolve_survivor(&rtxn, keys, missing),
            Err(EntityOpError::NotFound(id)) if id == missing
        ));
    }

    fn put_with_attribute_update(
        db: &MetadataDb,
        keys: &dyn EntityKeys,
        update_subject: SubjectId,
        update_attributes: &[u8],
    ) -> EntityId {
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        let create = MentionWrite {
            subject: Some(FIXTURE_SUBJECT),
            session: SessionId::NONE,
            memory_id: MemoryId::from_raw(0),
            recorded_at_unix_nanos: NOW,
            payload: MentionPayload::new("Priya Patel", AttributeIntent::Set(b"A".to_vec())),
        };
        let update = MentionWrite {
            subject: Some(update_subject),
            recorded_at_unix_nanos: NOW + 1,
            payload: MentionPayload::new(
                "P. Patel",
                AttributeIntent::Set(update_attributes.to_vec()),
            ),
            ..create
        };
        entity_put(
            &wtxn,
            keys,
            test_scope(),
            id,
            EntityType::PERSON_ID,
            &create,
        )
        .unwrap();
        entity_mention_record(&wtxn, keys, id, &update).unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn latest_nonempty_attributes_keep_the_original_name() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        let id = put_with_attribute_update(&db, keys, FIXTURE_SUBJECT, b"B");

        let name = entity_rendered_name(&db.read_txn().unwrap(), keys, id)
            .unwrap()
            .unwrap();
        assert_eq!(name.canonical_name, "Priya Patel");
        assert_eq!(name.aliases, ["P. Patel"]);
        assert_eq!(name.attributes.as_slice(), b"B");
    }

    #[test]
    fn equal_timestamp_canonical_name_tie_uses_normalized_spelling() {
        let render = |spellings: [&str; 2]| {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let keys = db.entity_keys(test_scope()).unwrap();
            let keys = &*keys;
            let id = EntityId::new();
            let wtxn = db.write_txn().unwrap();
            entity_put(
                &wtxn,
                keys,
                test_scope(),
                id,
                EntityType::PERSON_ID,
                &mention(10, NOW, spellings[0]),
            )
            .unwrap();
            entity_mention_record(&wtxn, keys, id, &mention(11, NOW, spellings[1])).unwrap();
            wtxn.commit().unwrap();

            entity_rendered_name(&db.read_txn().unwrap(), keys, id)
                .unwrap()
                .unwrap()
                .canonical_name
        };

        assert_eq!(render(["Zulu", "Alpha"]), "Alpha");
        assert_eq!(render(["Alpha", "Zulu"]), "Alpha");
    }

    #[test]
    fn spelling_requires_explicit_attribute_intent() {
        let named = MentionPayload::named("Priya");
        let empty = MentionPayload::new("Priya", AttributeIntent::Set(Vec::new()));
        assert_eq!(MentionPayload::decode(&named.encode()).unwrap(), named);
        assert_eq!(MentionPayload::decode(&empty.encode()).unwrap(), empty);
        assert!(matches!(
            MentionPayload::decode(b"\x00\x00\x00\x05Priya"),
            Err(MentionKeyError::Unreadable)
        ));
        let mut truncated = MentionPayload::new("Priya", AttributeIntent::Set(vec![1])).encode();
        truncated.pop();
        assert!(matches!(
            MentionPayload::decode(&truncated),
            Err(MentionKeyError::Unreadable)
        ));
        let mut trailing = named.encode();
        trailing.push(0);
        assert!(matches!(
            MentionPayload::decode(&trailing),
            Err(MentionKeyError::Unreadable)
        ));
    }

    #[test]
    fn marked_carried_attributes_require_a_complete_timestamp() {
        let mut bytes = MentionPayload::with_carried_attributes("Priya", NOW, Vec::new()).encode();
        bytes.pop();
        assert_eq!(
            MentionPayload::decode(&bytes),
            Err(MentionKeyError::Unreadable)
        );
    }

    #[test]
    fn empty_attribute_set_clears_previous_attributes() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        let id = put_with_attribute_update(&db, keys, FIXTURE_SUBJECT, b"");

        let name = entity_rendered_name(&db.read_txn().unwrap(), keys, id)
            .unwrap()
            .unwrap();
        assert_eq!(name.attributes.as_slice(), b"");
    }

    #[test]
    fn erased_latest_attribute_carrier_falls_back_to_the_readable_carrier() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let mut keys = fixture_entity_keys();
        let update_subject = SubjectId::from_bytes([0xB2; 16]);
        keys.admit_subject(update_subject, [0x22; 32]);
        let id = put_with_attribute_update(&db, &keys, update_subject, b"B");
        let rtxn = db.read_txn().unwrap();
        let before = entity_rendered_name(&rtxn, &keys, id).unwrap().unwrap();
        assert_eq!(before.attributes.as_slice(), b"B");

        assert!(keys.destroy_subject(update_subject));

        let after = entity_rendered_name(&rtxn, &keys, id).unwrap().unwrap();
        assert_eq!(after.canonical_name, "Priya Patel");
        assert_eq!(after.attributes.as_slice(), b"A");
        assert!(after.aliases.is_empty());
    }

    #[cfg(target_os = "linux")]
    mod anatomy_counts {
        use super::*;
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        use crate::entity::{
            lifecycle::{
                entity_erase_subject_step, entity_forget_grace_expire, entity_forget_memory,
                try_collect, Collected,
            },
            wtxn_rows::{memory_mention_keys, remove_mention},
        };
        use crate::tables::{
            read_memory_counts, recount_memory_counts,
            space::{space_key, SpaceMetadata, SPACES_TABLE},
        };

        const MEMORY: MemoryId = MemoryId::from_raw(1);

        fn install_records(db: &MetadataDb) -> SpaceIdentity {
            let scope = test_scope();
            let namespace = [2; 16];
            let generation = [3; 16];
            let identity = SpaceIdentity::new(
                NamespaceUuid::from_bytes(namespace),
                scope.space(),
                uuid::Uuid::from_bytes(generation),
            )
            .unwrap();
            let mut owner = [4; 64];
            owner[..16].copy_from_slice(&namespace);
            owner[16..32].copy_from_slice(&scope.space_id_bytes);
            owner[32..48].copy_from_slice(&generation);
            let txn = db.write_txn().unwrap();
            txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
                .unwrap()
                .insert("generation", owner.as_slice())
                .unwrap();
            txn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    space_key(scope.namespace_id, scope.space_id_bytes),
                    SpaceMetadata::new(1, String::new(), None),
                )
                .unwrap();
            txn.commit().unwrap();
            seed_memory(db, 1);
            identity
        }

        fn assert_count(db: &MetadataDb, identity: SpaceIdentity, memory: MemoryId, expected: u64) {
            let txn = db.read_txn().unwrap();
            let stored = read_memory_counts(&txn, test_scope(), identity, identity, memory)
                .unwrap()
                .entities();
            assert_eq!(stored, expected);
            assert_eq!(
                stored,
                recount_memory_counts(&txn, test_scope(), memory)
                    .unwrap()
                    .entities()
            );
        }

        fn cite(db: &MetadataDb, id: EntityId, spelling: &str) {
            let txn = db.write_txn().unwrap();
            entity_mention_record(
                &txn,
                &*db.entity_keys(test_scope()).unwrap(),
                id,
                &mention(1, NOW + 2, spelling),
            )
            .unwrap();
            txn.commit().unwrap();
        }

        fn citations(db: &MetadataDb) -> Vec<(EntityId, MentionCitationKey)> {
            let txn = db.write_txn().unwrap();
            memory_mention_keys(&txn, test_scope(), MEMORY).unwrap()
        }

        fn remove(db: &MetadataDb, identity: SpaceIdentity, key: MentionCitationKey) -> bool {
            let txn = db.write_txn().unwrap();
            let removed = remove_mention(&txn, test_scope(), Some(identity), key).unwrap();
            txn.commit().unwrap();
            removed
        }

        #[test]
        fn memories_count_entities_first_last() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let id = put(&db, "Alice");
            assert_count(&db, identity, MEMORY, 1);
            cite(&db, id, "Alice");
            assert_count(&db, identity, MEMORY, 1);
            let key = citations(&db)[0].1;
            assert!(remove(&db, identity, key));
            assert_count(&db, identity, MEMORY, 0);
            assert!(!remove(&db, identity, key));
            assert_count(&db, identity, MEMORY, 0);
        }

        #[test]
        fn memories_count_entities_two_spellings() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let id = put(&db, "Alice Johnson");
            cite(&db, id, "A. Johnson");
            let keys = citations(&db);
            assert_eq!(keys.len(), 2);
            assert_count(&db, identity, MEMORY, 1);
            assert!(remove(&db, identity, keys[0].1));
            assert_count(&db, identity, MEMORY, 1);
            assert!(remove(&db, identity, keys[1].1));
            assert_count(&db, identity, MEMORY, 0);
        }

        #[test]
        fn memories_count_entities_delete() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let id = put(&db, "Alice");
            let other = put(&db, "Bob");
            let mut keys = fixture_entity_keys();
            let second_subject = SubjectId::from_bytes([0xC3; 16]);
            keys.admit_subject(second_subject, [0x33; 32]);
            let txn = db.write_txn().unwrap();
            entity_mention_record(
                &txn,
                &keys,
                other,
                &MentionWrite::named(second_subject, SessionId::NONE, MEMORY, NOW + 1, "Bobby"),
            )
            .unwrap();
            txn.commit().unwrap();
            assert_count(&db, identity, MEMORY, 2);

            assert!(keys.destroy_subject(FIXTURE_SUBJECT));
            let txn = db.write_txn().unwrap();
            assert!(matches!(
                try_collect(&txn, &keys, test_scope(), id).unwrap(),
                Collected::Yes
            ));
            txn.commit().unwrap();
            assert_count(&db, identity, MEMORY, 1);
            assert!(citations(&db).iter().all(|(entity, _)| *entity == other));
        }

        #[test]
        fn memories_count_entities_after_merge() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let source = put(&db, "A. Johnson");
            assert_count(&db, identity, MEMORY, 1);
            seed_memory(&db, 2);
            let survivor = EntityId::new();
            let txn = db.write_txn().unwrap();
            entity_put(
                &txn,
                &*db.entity_keys(test_scope()).unwrap(),
                test_scope(),
                survivor,
                EntityType::PERSON_ID,
                &mention(2, NOW, "Alice Johnson"),
            )
            .unwrap();
            txn.commit().unwrap();
            assert_count(&db, identity, MEMORY, 1);
            merge_for_resolution(&db, source, survivor);
            assert_count(&db, identity, MEMORY, 1);

            cite(&db, survivor, "Alice Johnson");
            let keys = citations(&db);
            assert_eq!(keys.len(), 2);
            assert_count(&db, identity, MEMORY, 1);
            let survivor_key = keys.iter().find(|(id, _)| *id == survivor).unwrap().1;
            assert!(remove(&db, identity, survivor_key));
            assert_count(&db, identity, MEMORY, 1);
        }

        #[test]
        fn memories_count_entities_forget_expire() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            put(&db, "Alice");
            assert_count(&db, identity, MEMORY, 1);

            let keys = db.entity_keys(test_scope()).unwrap();

            let keys = &*keys;
            let txn = db.write_txn().unwrap();
            entity_forget_memory(&txn, keys, test_scope(), MEMORY).unwrap();
            txn.commit().unwrap();
            assert_count(&db, identity, MEMORY, 1);

            let txn = db.write_txn().unwrap();
            let report = entity_forget_grace_expire(&txn, keys, test_scope(), MEMORY).unwrap();
            txn.commit().unwrap();
            assert_eq!(report.deleted_mentions, 1);
            assert_count(&db, identity, MEMORY, 0);
        }

        #[test]
        fn memories_count_entities_subject_erasure() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            put(&db, "Alice");

            let mut keys = fixture_entity_keys();
            let second_subject = SubjectId::from_bytes([0xC3; 16]);
            keys.admit_subject(second_subject, [0x33; 32]);
            let other = EntityId::new();
            let txn = db.write_txn().unwrap();
            entity_put(
                &txn,
                &keys,
                test_scope(),
                other,
                EntityType::PERSON_ID,
                &MentionWrite::named(second_subject, SessionId::NONE, MEMORY, NOW + 1, "Bob"),
            )
            .unwrap();
            txn.commit().unwrap();
            assert_count(&db, identity, MEMORY, 2);

            assert!(keys.destroy_subject(FIXTURE_SUBJECT));
            let txn = db.write_txn().unwrap();
            let step = entity_erase_subject_step(
                &txn,
                &keys,
                test_scope(),
                FIXTURE_SUBJECT,
                std::num::NonZeroUsize::MIN,
            )
            .unwrap();
            txn.commit().unwrap();
            assert_eq!(step.report().mentions_removed, 1);
            let remaining = citations(&db);
            assert_eq!(remaining.len(), 1);
            assert_eq!(remaining[0].0, other);
            assert_count(&db, identity, MEMORY, 1);
        }

        #[test]
        fn memories_count_entities_unscoped_memory() {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            let identity = install_records(&db);
            let id = put(&db, "Alice");
            assert_count(&db, identity, MEMORY, 1);

            let txn = db.write_txn().unwrap();
            entity_mention_record(
                &txn,
                &*db.entity_keys(test_scope()).unwrap(),
                id,
                &mention(2, NOW + 2, "Alice"),
            )
            .unwrap();
            txn.commit().unwrap();
            assert_count(&db, identity, MemoryId::from_raw(2), 0);
            assert_count(&db, identity, MEMORY, 1);
        }
    }

    #[test]
    fn candidate_spellings_follow_readable_live_mention_order() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = put(&db, "Meridian Observatory");
        let scope = test_scope();
        let mut keys = fixture_entity_keys();
        let other = SubjectId::from_bytes([0xC3; 16]);
        keys.admit_subject(other, [0x33; 32]);
        let wtxn = db.write_txn().unwrap();

        let mut resolved = mention(2, NOW - 1, "Hilltop Pavilion");
        resolved.payload = resolved
            .payload
            .with_resolved_from(brain_core::time::Span::new(0, 16).unwrap());
        entity_mention_record(&wtxn, &keys, id, &resolved).unwrap();
        entity_mention_record(&wtxn, &keys, id, &mention(3, NOW + 1, "Meridian Labs")).unwrap();
        for (memory, spelling) in [(4, "meridian labs"), (5, "Archive Annex")] {
            let duplicate = MentionWrite::named(
                other,
                SessionId::NONE,
                MemoryId::from_raw(memory),
                NOW + memory as u64,
                spelling,
            );
            entity_mention_record(&wtxn, &keys, id, &duplicate).unwrap();
        }

        let assert_projection = |keys: &dyn EntityKeys, canonical: &str, aliases: &[&str]| {
            let (name, spellings) = entity_spellings_inside_wtxn(&wtxn, keys, id)
                .unwrap()
                .unwrap()
                .into_parts();
            assert_eq!(
                name, canonical,
                "canonical name follows live stated precedence"
            );
            assert_eq!(spellings, aliases);
            let full = entity_get_inside_wtxn(&wtxn, keys, id).unwrap().unwrap();
            assert_eq!(full.canonical_name, Some(name));
            assert_eq!(full.aliases, spellings);
        };
        assert_projection(
            &keys,
            "Meridian Observatory",
            &["Meridian Labs", "Archive Annex", "Hilltop Pavilion"],
        );

        crate::entity::lifecycle::entity_forget_memory(&wtxn, &keys, scope, MemoryId::from_raw(5))
            .unwrap();
        assert_projection(
            &keys,
            "Meridian Observatory",
            &["Meridian Labs", "Hilltop Pavilion"],
        );

        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        assert_projection(&keys, "meridian labs", &[]);
        assert!(keys.destroy_subject(other));
        assert!(entity_spellings_inside_wtxn(&wtxn, &keys, id)
            .unwrap()
            .is_none());
        assert!(entity_spellings_inside_wtxn(&wtxn, &keys, EntityId::new())
            .unwrap()
            .is_none());
    }

    #[test]
    fn candidate_spellings_check_indexes_after_a_stated_citation() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = put(&db, "Meridian Observatory");
        let keys = fixture_entity_keys();
        let wtxn = db.write_txn().unwrap();
        entity_mention_record(
            &wtxn,
            &keys,
            id,
            &mention(2, NOW + 1, "Meridian Observatory"),
        )
        .unwrap();
        let missing = {
            let spellings = entity_mentions_inside_wtxn(&wtxn, id).unwrap();
            let citations = WriteMentionCitations::open(&wtxn).unwrap();
            let entries = citations
                .for_spelling(test_scope(), &spellings[0])
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(entries.len(), 2);
            entries[1].by_memory_key()
        };
        assert!(wtxn
            .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
            .unwrap()
            .remove(&missing)
            .unwrap()
            .is_some());
        assert!(matches!(
            entity_spellings_inside_wtxn(&wtxn, &keys, id),
            Err(EntityOpError::MentionIndexCorrupt)
        ));
        assert!(matches!(
            entity_get_inside_wtxn(&wtxn, &keys, id),
            Err(EntityOpError::MentionIndexCorrupt)
        ));
    }

    /// An active memory row for `memory` in the test scope.
    pub fn seed_memory(db: &MetadataDb, memory: u128) {
        let scope = test_scope();
        let id = MemoryId::from_raw(memory);
        let row = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::from(scope.namespace_id),
            brain_core::SpaceId::from(scope.space_id_bytes),
            SessionId::NONE,
            0,
            0,
            Some(crate::tables::memory::MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row)
            .unwrap();
        wtxn.commit().unwrap();
    }

    pub fn deactivate_memory(db: &MetadataDb, memory: u128) {
        let key = MemoryId::from_raw(memory).to_be_bytes();
        let wtxn = db.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(&key).unwrap().unwrap().value();
            row.set_flag(crate::tables::memory::flags::ACTIVE, false);
            memories.insert(&key, row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn rendered_count(db: &MetadataDb, keys: &dyn EntityKeys, id: EntityId) -> u32 {
        entity_rendered_name(&db.read_txn().unwrap(), keys, id)
            .unwrap()
            .expect("named")
            .mention_count
    }

    /// Three memories naming "A. Johnson" under different spellings and
    /// subjects count three; forgetting one counts two, whether the memory
    /// is deactivated or its citations are archived.
    #[test]
    fn mention_count_is_distinct_citing_memories() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let mut keys = fixture_entity_keys();
        let other = SubjectId::from_bytes([0xC3; 16]);
        keys.admit_subject(other, [0x33; 32]);
        for memory in 1..=3 {
            seed_memory(&db, memory);
        }
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            &keys,
            test_scope(),
            id,
            EntityType::PERSON_ID,
            &mention(1, NOW, "A. Johnson"),
        )
        .unwrap();
        entity_mention_record(&wtxn, &keys, id, &mention(2, NOW + 1, "Alice Johnson")).unwrap();
        let by_other = MentionWrite::named(
            other,
            SessionId(9),
            MemoryId::from_raw(3),
            NOW + 2,
            "a. johnson",
        );
        entity_mention_record(&wtxn, &keys, id, &by_other).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(rendered_count(&db, &keys, id), 3);

        deactivate_memory(&db, 2);
        assert_eq!(rendered_count(&db, &keys, id), 2);

        let wtxn = db.write_txn().unwrap();
        crate::entity::lifecycle::entity_forget_memory(
            &wtxn,
            &keys,
            test_scope(),
            MemoryId::from_raw(3),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(rendered_count(&db, &keys, id), 1);
    }

    /// One memory citing the entity twice, under the same spelling or a
    /// different one, counts once.
    #[test]
    fn mention_count_counts_a_repeating_memory_once() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        seed_memory(&db, 1);
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            keys,
            test_scope(),
            id,
            EntityType::PERSON_ID,
            &mention(1, NOW, "A. Johnson"),
        )
        .unwrap();
        entity_mention_record(&wtxn, keys, id, &mention(1, NOW + 1, "A. Johnson")).unwrap();
        entity_mention_record(&wtxn, keys, id, &mention(1, NOW + 2, "Alice Johnson")).unwrap();
        wtxn.commit().unwrap();
        let name = entity_rendered_name(&db.read_txn().unwrap(), keys, id)
            .unwrap()
            .unwrap();
        assert_eq!(name.aliases, ["Alice Johnson"]);
        assert_eq!(name.mention_count, 1);
    }

    /// A direct entity write cites no memory: the entity is named and its
    /// mention count is zero.
    #[test]
    fn mention_count_ignores_writes_that_cite_no_memory() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        let id = put_with_attribute_update(&db, keys, FIXTURE_SUBJECT, b"B");
        let name = entity_rendered_name(&db.read_txn().unwrap(), keys, id)
            .unwrap()
            .unwrap();
        assert_eq!(name.canonical_name, "Priya Patel");
        assert_eq!(name.mention_count, 0);
    }

    #[test]
    fn spelling_count_tracks_recorded_rows() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = EntityId::new();
        assert_eq!(
            entity_spelling_count(&db.read_txn().unwrap(), id).unwrap(),
            0
        );

        let keys = db.entity_keys(test_scope()).unwrap();

        let keys = &*keys;
        let id = put(&db, "Priya Patel");
        let wtxn = db.write_txn().unwrap();
        for offset in 1..=2 {
            let spelling = format!("alias {offset}");
            entity_mention_record(&wtxn, keys, id, &mention(1, NOW + offset, &spelling)).unwrap();
        }
        wtxn.commit().unwrap();
        assert_eq!(
            entity_spelling_count(&db.read_txn().unwrap(), id).unwrap(),
            3
        );
    }

    #[test]
    fn resolved_alias_respects_the_entity_spelling_cap() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        let id = put(&db, "Priya Patel");
        let txn = db.write_txn().unwrap();
        for offset in 1..MAX_ENTITY_MENTIONS {
            let spelling = format!("alias {offset}");
            entity_mention_record(&txn, keys, id, &mention(1, NOW + offset as u64, &spelling))
                .unwrap();
        }
        let mut resolved = mention(1, NOW, "P. Patel");
        resolved.payload = resolved
            .payload
            .with_resolved_from(brain_core::time::Span::new(0, 11).unwrap());
        assert!(!entity_record_resolved_alias(
            &txn,
            keys,
            id,
            AliasEvidence::Confirmed,
            &resolved,
            MentionOrder::Arrival
        )
        .unwrap());
        txn.commit().unwrap();

        let txn = db.read_txn().unwrap();
        assert_eq!(
            entity_spelling_count(&txn, id).unwrap(),
            MAX_ENTITY_MENTIONS
        );
        assert!(!entity_answers_to(&txn, keys, id, "P. Patel").unwrap());
    }

    #[test]
    fn entity_answers_to_identity_and_indexed_alias() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = db.entity_keys(test_scope()).unwrap();
        let keys = &*keys;
        let id = put(&db, "Priya Patel");
        let wtxn = db.write_txn().unwrap();
        entity_mention_record(&wtxn, keys, id, &mention(2, NOW + 1, "P. Patel")).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(entity_answers_to(&rtxn, keys, id, "priya patel").unwrap());
        assert!(entity_answers_to(&rtxn, keys, id, "P. Patel").unwrap());
        assert!(!entity_answers_to(&rtxn, keys, id, "Patel").unwrap());
        assert!(matches!(
            entity_answers_to(&rtxn, keys, EntityId::new(), "Priya Patel"),
            Err(EntityOpError::NotFound(_))
        ));
    }

    // -----------------------------------------------------------------
    // Normalisation — what decides that two spellings are one entity.
    // -----------------------------------------------------------------

    #[test]
    fn normalize_name_is_idempotent_and_preserves_complete_spelling() {
        for s in [
            "  Priya   Patel ",
            "PRIYA PATEL",
            "the Phoenix Project",
            "São Paulo",
        ] {
            let once = normalize_name(s);
            assert_eq!(normalize_name(&once), once, "not idempotent for {s:?}");
        }
        assert_eq!(normalize_name("  Priya   Patel "), "priya patel");
        assert_eq!(normalize_name("PRIYA PATEL"), "priya patel");
        assert_eq!(normalize_name("the Phoenix Project"), "the phoenix project");
        assert_eq!(
            normalize_name("S\u{e3}o Paulo"),
            normalize_name("Sa\u{303}o Paulo")
        );
        assert_eq!(normalize_name("  "), "");
    }

    #[test]
    fn a_tag_is_the_digest_of_the_normalised_name_not_the_spelling() {
        // Two spellings, one tag. This is the one property the
        // uniqueness constraint rests on.
        let keys = fixture_entity_keys();
        assert_eq!(
            name_tag_of(
                &keys,
                crate::TagGeneration::FIRST,
                EntityType::PERSON_ID,
                "  Priya   PATEL "
            )
            .unwrap(),
            name_tag_of(
                &keys,
                crate::TagGeneration::FIRST,
                EntityType::PERSON_ID,
                "priya patel"
            )
            .unwrap()
        );
        assert_ne!(
            name_tag_of(
                &keys,
                crate::TagGeneration::FIRST,
                EntityType::PERSON_ID,
                "priya patel"
            )
            .unwrap(),
            name_tag_of(
                &keys,
                crate::TagGeneration::FIRST,
                EntityType::PERSON_ID,
                "priya pate"
            )
            .unwrap()
        );
    }

    // -----------------------------------------------------------------
    // Resolution.
    // -----------------------------------------------------------------

    #[test]
    fn an_entity_resolves_by_its_tag_and_by_an_alias_tag() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let id = put(&db, "Priya Patel");
        {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), NOW);
            entity_mention_record(&wtxn, &keys, id, &mention(2, NOW + 1, "P. Patel")).unwrap();
            wtxn.publish();
        }

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(
                &rtxn,
                &keys,
                test_scope(),
                EntityType::PERSON_ID,
                "priya patel"
            )
            .unwrap(),
            Some(id),
            "the identity tag resolves regardless of the spelling's case"
        );
        assert_eq!(
            entity_lookup_by_alias(
                &rtxn,
                &keys,
                test_scope(),
                EntityType::PERSON_ID,
                "p. patel"
            )
            .unwrap(),
            vec![id]
        );
        assert_eq!(
            entity_resolve_canonical_all_types(&rtxn, &keys, test_scope(), "Priya Patel").unwrap(),
            vec![id],
            "the no-type-hint path walks the registry and finds the same row"
        );
    }

    #[test]
    fn a_tag_from_another_space_resolves_to_nothing() {
        // The index is scope-prefixed AND the tag is keyed, so a tenant
        // boundary is crossed by neither the key nor the keyspace.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let id = put(&db, "Priya Patel");
        let other = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xCD; 16]);

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &keys, other, EntityType::PERSON_ID, "Priya Patel")
                .unwrap(),
            None
        );
        assert_eq!(
            entity_lookup_by_name_tag(
                &rtxn,
                &keys,
                test_scope(),
                EntityType::PERSON_ID,
                "Priya Patel"
            )
            .unwrap(),
            Some(id)
        );
    }

    #[test]
    fn a_name_under_two_types_is_two_entities() {
        // The tag is a digest of (type, name), so the constraint is per
        // `(space, entity type)` and not per space.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let org = {
            let wtxn = db.write_txn().unwrap();
            let t = crate::entity::types::entity_type_intern(
                &wtxn,
                crate::tables::scope::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Org",
                Vec::new(),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            t
        };
        let person_id = put(&db, "Acme");
        let org_id = EntityId::new();
        {
            let wtxn = db.write_txn().unwrap();
            entity_put(
                &wtxn,
                &keys,
                test_scope(),
                org_id,
                org,
                &mention(2, NOW, "Acme"),
            )
            .expect("the same name under another type is another entity");
            wtxn.commit().unwrap();
        }
        assert_ne!(person_id, org_id);
    }

    // -----------------------------------------------------------------
    // Teardown.
    // -----------------------------------------------------------------

    #[test]
    fn a_tombstone_tears_down_every_resolver_structure_and_keeps_the_mentions() {
        // A tombstone is a statement about resolution, not about
        // storage: the name stops resolving and the mention stays, so an
        // untombstone would restore the name.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let id = put(&db, "Priya Patel");
        {
            let wtxn = db.write_txn().unwrap();
            entity_mention_record(&wtxn, &keys, id, &mention(2, NOW + 1, "P. Patel")).unwrap();
            entity_vector_put(&wtxn, id, &[0.5f32; VECTOR_DIM]).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            entity_tombstone(&wtxn, &keys, id).unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(
                &rtxn,
                &keys,
                test_scope(),
                EntityType::PERSON_ID,
                "Priya Patel"
            )
            .unwrap(),
            None
        );
        assert!(entity_lookup_by_alias(
            &rtxn,
            &keys,
            test_scope(),
            EntityType::PERSON_ID,
            "P. Patel"
        )
        .unwrap()
        .is_empty());
        assert!(
            entity_vector_get(&rtxn, id).unwrap().is_none(),
            "the vector goes too: it reconstructs the name it was built from"
        );
        let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
        assert!(row.is_tombstoned());
        assert_eq!(
            entity_mentions(&rtxn, id).unwrap().len(),
            2,
            "both mentions stay, so the name is still recoverable"
        );
    }

    #[test]
    fn a_tombstone_removes_every_merge_proposal_naming_the_entity() {
        use crate::entity::duplicates::{
            merge_proposal_counterparts, merge_proposal_put, merge_proposals_of, MergeProposal,
            ProposalRule,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let retired = put(&db, "Priya Patel");
        let kept = put(&db, "Priya Patil");
        let other = put(&db, "P. Patel");
        let proposal = |candidate| MergeProposal {
            candidate,
            score: 9_000,
            rule: ProposalRule::Extraction,
            at_unix_nanos: NOW,
        };
        {
            let wtxn = db.write_txn().unwrap();
            merge_proposal_put(&wtxn, retired, proposal(kept)).unwrap();
            merge_proposal_put(&wtxn, other, proposal(retired)).unwrap();
            merge_proposal_put(&wtxn, other, proposal(kept)).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                entity_tombstone(&wtxn, &keys, retired).unwrap(),
                2,
                "one proposal names it as proposed, one as candidate"
            );
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        assert!(merge_proposals_of(&rtxn, retired).unwrap().is_empty());
        let left: Vec<EntityId> = merge_proposals_of(&rtxn, other)
            .unwrap()
            .into_iter()
            .map(|p| p.candidate)
            .collect();
        assert_eq!(left, vec![kept], "a proposal not naming it stays");
        assert!(merge_proposal_counterparts(&rtxn, retired, 8)
            .unwrap()
            .is_empty());
        assert_eq!(
            merge_proposal_counterparts(&rtxn, kept, 8).unwrap(),
            vec![other],
            "the reverse index forgets the retired entity too"
        );
    }

    #[test]
    fn a_retype_moves_the_tag_the_alias_tags_and_the_trigrams() {
        // Every secondary index keys on the type, and the tag itself is
        // a digest of (type, name), so a type change re-keys all of
        // them or the entity stops resolving under its new type.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let id = put(&db, "Acme Corp");
        let org = {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), NOW);
            let t = crate::entity::types::entity_type_intern(
                &wtxn,
                crate::tables::scope::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Org",
                Vec::new(),
                NOW,
            )
            .unwrap();
            entity_mention_record(&wtxn, &keys, id, &mention(2, NOW + 1, "ACME")).unwrap();
            wtxn.publish();
            t
        };
        {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), NOW);
            entity_retype(&wtxn, &keys, id, org).unwrap();
            wtxn.publish();
        }

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_lookup_by_name_tag(
                &rtxn,
                &keys,
                test_scope(),
                EntityType::PERSON_ID,
                "Acme Corp"
            )
            .unwrap(),
            None,
            "the old type's tag row is gone"
        );
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, &keys, test_scope(), org, "Acme Corp").unwrap(),
            Some(id),
            "and the new type's is in place"
        );
        assert_eq!(
            entity_lookup_by_alias(&rtxn, &keys, test_scope(), org, "ACME").unwrap(),
            vec![id],
            "the alias tag moved type buckets with it"
        );
        assert_eq!(
            entity_resolve_scored(&rtxn, &keys, test_scope(), "Acme Corp", 8).unwrap()[0],
            (id, 1.0),
            "and the fuzzy path still scores it, from the mention it reads"
        );
    }

    #[test]
    fn an_unnamed_entity_is_not_fuzzy_resolvable() {
        // The fuzzy tiers read the candidate's RENDERED name, so an
        // entity nobody readable has named scores on none of them —
        // which is the same statement as "a read returns it unnamed".
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = put(&db, "Priya Patel");
        let blind = crate::tables::entity_mention::InMemoryEntityKeys::new([0x5A; 32]);

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_resolve_scored(&rtxn, &blind, test_scope(), "Priya Patl", 8)
                .unwrap()
                .is_empty(),
            "no subject key, no rendered name, no fuzzy candidate"
        );
        // The tag is still comparable without any subject's key, which
        // is exactly the residue the design accepts: an exact name is
        // still confirmable at space scope.
        assert_eq!(
            entity_lookup_by_name_tag(
                &rtxn,
                &blind,
                test_scope(),
                EntityType::PERSON_ID,
                "Priya Patel"
            )
            .unwrap(),
            Some(id)
        );
    }

    #[test]
    fn a_mention_is_idempotent_on_its_own_key() {
        // Keyed on (entity, instant, subject, memory), so a replay of
        // the same write overwrites rather than accumulating.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let id = put(&db, "Priya Patel");
        {
            let wtxn = db.write_txn().unwrap();
            entity_mention_record(&wtxn, &keys, id, &mention(1, NOW, "Priya Patel")).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        assert_eq!(entity_mentions(&rtxn, id).unwrap().len(), 1);
    }

    #[test]
    fn a_rename_onto_a_taken_tag_is_refused() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let keys = fixture_entity_keys();
        let held = put(&db, "Priya Patel");
        let other = put(&db, "Ravi Shah");

        let wtxn = db.write_txn().unwrap();
        let err =
            entity_rename(&wtxn, &keys, other, &mention(3, NOW + 1, "priya   patel")).unwrap_err();
        assert!(
            matches!(
                err,
                EntityOpError::DuplicateNameTag { existing, .. } if existing == held
            ),
            "{err}"
        );
    }
}
