//! Open references: a fact is never dropped because its referring role
//! cannot be resolved yet.
//!
//! The fact is stored against an **open entity**, and the open entity is
//! registered under the identity keys its referring role carried. When
//! identity arrives — a typed entity created, an alias or description bound,
//! two entities merged — the writer looks up only the open entities holding
//! the arriving key. There is no deadline, no polling and no rescan: a lookup
//! reads the rows of one key, and retiring an open entity reads the rows of
//! that entity.
//!
//! A key is a type-free keyed tag under the space key
//! ([`crate::entity::subject_names::subject_name_tag`]), so no text is stored
//! and an open entity matches an arriving identity of any type. A name key
//! never matches a description key: the kind is part of the key. A
//! description may be scoped to an anchor entity ("my boss" → the speaker):
//! the anchor is part of its tag, so it matches only the same description
//! scoped to the same anchor.
//!
//! An open entity proposed for review with the confirmed entities holding
//! its key keeps one pending-review row per proposal until review decides
//! it or the entity is resolved. It is one **ambiguous reference** of the
//! space exactly while it is waiting under a key and holds a pending-review
//! row: counted when its first row is recorded or when it waits again with
//! rows kept, settled when review decides its last row, it is resolved, or
//! it stops waiting. A discarded open entity keeps its rows, so a restore
//! that makes it wait again counts the same proposals ambiguous again.

use std::collections::BTreeSet;
use std::ops::RangeInclusive;

use brain_core::EntityId;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::entity::ops::{MAX_ENTITY_MENTIONS, MERGE_FAN_IN_MAX};
use crate::entity::subject_names::subject_name_tag;
use crate::tables::entity_mention::{
    MentionKeyError, NameTag, NameTagKey, TagGeneration, NAME_TAG_LEN,
};
use crate::tables::open_reference::{
    OpenReferenceAmbiguityRow, OpenReferenceByEntityRow, OpenReferenceKeyRow,
    OPEN_REFERENCE_AMBIGUITY_TABLE, OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE, OPEN_REFERENCE_KEYS_TABLE,
};
use crate::tables::scope::RowScope;

/// Most open entities one arriving key resolves in one write.
///
/// Every open entity resolved into a typed entity joins that entity's
/// merged-from set, and a survivor absorbs at most [`MERGE_FAN_IN_MAX`]
/// entities. A key held by more open entities than one survivor can absorb
/// is not a late identity for each of them; the writer sends the key to
/// review instead of merging any of them.
pub const MAX_LATE_RESOLUTIONS_PER_KEY: usize = MERGE_FAN_IN_MAX;

/// Most keys one open entity holds.
///
/// An open entity's keys are the spellings its mentions cite, at most one key
/// of each kind per spelling, and an entity holds at most
/// [`MAX_ENTITY_MENTIONS`] mentions.
pub const MAX_KEYS_PER_OPEN_ENTITY: usize = MAX_ENTITY_MENTIONS * ReferenceKeyKind::ALL.len();

/// What a referring role said about the thing it refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReferenceKeyKind {
    /// A name the referent is called by ("Dr. Okafor", "the Ridgeway clinic").
    Name,
    /// A description the referent is identified by ("the landlord", "my
    /// cardiologist").
    Description,
}

impl ReferenceKeyKind {
    /// Every kind, in stored order.
    pub const ALL: [Self; 2] = [Self::Name, Self::Description];

    const fn stored(self) -> u8 {
        match self {
            Self::Name => 1,
            Self::Description => 2,
        }
    }

    fn from_stored(byte: u8) -> Result<Self, OpenReferenceError> {
        match byte {
            1 => Ok(Self::Name),
            2 => Ok(Self::Description),
            other => Err(OpenReferenceError::UnknownKeyKind(other)),
        }
    }
}

/// One identity key: a kind and a keyed tag. Built only from text through
/// the space's tag key, so a stored key is never the text itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpenReferenceKey {
    kind: ReferenceKeyKind,
    tag: NameTag,
}

impl OpenReferenceKey {
    /// The name key of `spelling` under tag generation `generation`, or
    /// `None` when it folds to nothing.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed.
    pub fn name(
        keys: &(impl NameTagKey + ?Sized),
        generation: TagGeneration,
        spelling: &str,
    ) -> Result<Option<Self>, MentionKeyError> {
        Self::tagged(ReferenceKeyKind::Name, keys, generation, spelling)
    }

    /// The description key of `words`, or `None` when they fold to nothing.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed.
    pub fn description(
        keys: &(impl NameTagKey + ?Sized),
        generation: TagGeneration,
        words: &str,
    ) -> Result<Option<Self>, MentionKeyError> {
        Self::tagged(ReferenceKeyKind::Description, keys, generation, words)
    }

    /// The description key of `words` scoped to `anchor` (the entity whose
    /// boss, team or landlord the words describe), or `None` when the words
    /// fold to nothing. With no anchor it is [`Self::description`].
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed.
    pub fn anchored_description(
        keys: &(impl NameTagKey + ?Sized),
        generation: TagGeneration,
        words: &str,
        anchor: Option<EntityId>,
    ) -> Result<Option<Self>, MentionKeyError> {
        Ok(
            crate::entity::key_words::description_tag(keys, generation, words, anchor)?.map(
                |tag| Self {
                    kind: ReferenceKeyKind::Description,
                    tag,
                },
            ),
        )
    }

    /// The key of `kind` whose tag is `tag`, a type-free subject-name tag
    /// an index of this space already holds under the space key (an entity's
    /// indexed spelling or description).
    #[must_use]
    pub fn of_tag(kind: ReferenceKeyKind, tag: NameTag) -> Self {
        Self { kind, tag }
    }

    fn tagged(
        kind: ReferenceKeyKind,
        keys: &(impl NameTagKey + ?Sized),
        generation: TagGeneration,
        text: &str,
    ) -> Result<Option<Self>, MentionKeyError> {
        Ok(subject_name_tag(keys, generation, text)?.map(|tag| Self { kind, tag }))
    }

    #[must_use]
    pub fn kind(&self) -> ReferenceKeyKind {
        self.kind
    }

    #[must_use]
    pub fn tag(&self) -> NameTag {
        self.tag
    }

    fn forward_row(self, scope: RowScope, entity: [u8; 16]) -> OpenReferenceKeyRow {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            self.kind.stored(),
            self.tag,
            entity,
        )
    }

    fn reverse_row(self, scope: RowScope, entity: [u8; 16]) -> OpenReferenceByEntityRow {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            entity,
            self.kind.stored(),
            self.tag,
        )
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OpenReferenceError {
    #[error("open-reference table: {0}")]
    Table(#[from] redb::TableError),
    #[error("open-reference storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("open-reference row holds unknown key kind {0}")]
    UnknownKeyKind(u8),
    #[error("open entity would hold {held} keys; at most {max} are allowed", max = MAX_KEYS_PER_OPEN_ENTITY)]
    TooManyKeys { held: usize },
    #[error("open-reference version: {0}")]
    Version(#[from] crate::VersionStoreError),
}

/// What [`register`] changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Registered {
    /// Keys the open entity did not hold before.
    pub added: usize,
    /// Keys it already held; registering them again changed nothing.
    pub already_held: usize,
    /// Whether the entity held no key before and holds one now: its
    /// reference opened, and [`retire`] will report keys to close it.
    pub opened: bool,
}

/// What [`retire`] removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Retired {
    /// The entity held this many keys, and holds none now.
    Keys(usize),
    /// The entity held no key; nothing changed.
    NotRegistered,
}

/// The open entities holding one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LateMatches {
    entities: Vec<EntityId>,
    more: bool,
    rows_read: usize,
}

impl LateMatches {
    /// The holders found, in ascending entity id order, at most the bound.
    #[must_use]
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    /// Whether more entities hold the key than the bound let through. A
    /// writer seeing this resolves none of them and sends the key to review.
    #[must_use]
    pub fn more(&self) -> bool {
        self.more
    }

    /// Index rows the lookup read: the holders returned, plus one when it
    /// found more.
    #[must_use]
    pub fn rows_read(&self) -> usize {
        self.rows_read
    }
}

/// Register `entity` as open under `keys` in `scope`.
///
/// Registering a key the entity already holds changes nothing. A
/// registration that would take the entity past
/// [`MAX_KEYS_PER_OPEN_ENTITY`] is refused whole, before any row is written.
///
/// # Errors
/// [`OpenReferenceError::TooManyKeys`], or the storage error redb reports.
pub fn register(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    keys: &[OpenReferenceKey],
) -> Result<Registered, OpenReferenceError> {
    let entity = entity.to_bytes();
    let mut forward = wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?;
    let mut reverse = wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?;
    let held = reverse.range(entity_bounds(scope, entity))?.count();
    let mut fresh = Vec::new();
    let mut already_held = 0;
    for key in keys.iter().copied().collect::<BTreeSet<_>>() {
        if reverse.get(key.reverse_row(scope, entity))?.is_some() {
            already_held += 1;
        } else {
            fresh.push(key);
        }
    }
    let total = held + fresh.len();
    if total > MAX_KEYS_PER_OPEN_ENTITY {
        return Err(OpenReferenceError::TooManyKeys { held: total });
    }
    for key in &fresh {
        forward.insert(key.forward_row(scope, entity), ())?;
        reverse.insert(key.reverse_row(scope, entity), ())?;
    }
    drop((forward, reverse));
    for key in &fresh {
        track(wtxn, scope, *key, EntityId::from_bytes(entity))?;
    }
    Ok(Registered {
        added: fresh.len(),
        already_held,
        opened: held == 0 && !fresh.is_empty(),
    })
}

/// The open entities in `scope` holding `key`, at most
/// `min(bound, MAX_LATE_RESOLUTIONS_PER_KEY)` of them, read inside the
/// writer's transaction. The caller holds neither open-reference table open
/// in `wtxn` while calling this, [`keys_of`], [`register`] or [`retire`].
///
/// # Errors
/// The storage error redb reports.
pub fn matching(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: OpenReferenceKey,
    bound: usize,
) -> Result<LateMatches, OpenReferenceError> {
    lookup(
        &wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?,
        scope,
        key,
        bound,
    )
}

/// The keys `entity` holds in `scope`, read inside the writer's transaction.
///
/// # Errors
/// [`OpenReferenceError::UnknownKeyKind`] for a corrupt row, or the storage
/// error redb reports.
pub fn keys_of(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<Vec<OpenReferenceKey>, OpenReferenceError> {
    held_keys(
        &wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?,
        scope,
        entity,
    )
}

/// Remove `key` from the keys `entity` holds in `scope`. Returns whether the
/// entity held it.
///
/// # Errors
/// The storage error redb reports.
pub fn release(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    key: OpenReferenceKey,
) -> Result<bool, OpenReferenceError> {
    let bytes = entity.to_bytes();
    let held = wtxn
        .open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?
        .remove(key.reverse_row(scope, bytes))?
        .is_some();
    wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?
        .remove(key.forward_row(scope, bytes))?;
    if held {
        track(wtxn, scope, key, entity)?;
    }
    Ok(held)
}

/// Remove every key `entity` holds in `scope`: it was resolved into a typed
/// entity or deleted. An entity holding no key is reported, not refused, so
/// a merge or deletion never aborts on it.
///
/// # Errors
/// The storage error redb reports.
pub fn retire(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<Retired, OpenReferenceError> {
    let entity = entity.to_bytes();
    let mut forward = wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?;
    let mut reverse = wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?;
    let mut removed = Vec::new();
    for entry in reverse.extract_if(entity_bounds(scope, entity), |_, _| true)? {
        let (row, _) = entry?;
        let (_, _, _, kind, tag) = row.value();
        forward.remove((scope.namespace_id, scope.space_id_bytes, kind, tag, entity))?;
        removed.push(OpenReferenceKey {
            kind: ReferenceKeyKind::from_stored(kind)?,
            tag,
        });
    }
    drop((forward, reverse));
    for key in &removed {
        track(wtxn, scope, *key, EntityId::from_bytes(entity))?;
    }
    let removed = removed.len();
    Ok(if removed == 0 {
        Retired::NotRegistered
    } else {
        Retired::Keys(removed)
    })
}

/// Removes every key row of `scope` and returns each removed key with its
/// open entity, for a rotation that rebuilds them under new tags.
///
/// # Errors
/// [`OpenReferenceError::UnknownKeyKind`] for a corrupt row, or the storage
/// error redb reports.
pub fn take_scope(
    wtxn: &WriteTransaction,
    scope: RowScope,
) -> Result<Vec<(OpenReferenceKey, EntityId)>, OpenReferenceError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut taken = Vec::new();
    {
        let mut forward = wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?;
        let forward_bounds: RangeInclusive<OpenReferenceKeyRow> =
            (ns, space, 0, [0; NAME_TAG_LEN], [0; 16])
                ..=(ns, space, u8::MAX, [0xFF; NAME_TAG_LEN], [0xFF; 16]);
        for entry in forward.extract_if(forward_bounds, |_, _| true)? {
            let (row, _) = entry?;
            let (_, _, kind, tag, entity) = row.value();
            taken.push((
                OpenReferenceKey {
                    kind: ReferenceKeyKind::from_stored(kind)?,
                    tag,
                },
                EntityId::from_bytes(entity),
            ));
        }
        let mut reverse = wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?;
        let reverse_bounds: RangeInclusive<OpenReferenceByEntityRow> =
            (ns, space, [0; 16], 0, [0; NAME_TAG_LEN])
                ..=(ns, space, [0xFF; 16], u8::MAX, [0xFF; NAME_TAG_LEN]);
        for entry in reverse.extract_if(reverse_bounds, |_, _| true)? {
            entry?;
        }
    }
    for &(key, entity) in &taken {
        track(wtxn, scope, key, entity)?;
    }
    Ok(taken)
}

/// Records that the open entity `open` awaits review with the confirmed
/// entity `candidate`. Returns whether `open` became ambiguous: it is
/// waiting under a key and awaited review with no entity before.
///
/// # Errors
/// The storage error redb reports.
pub fn await_review(
    wtxn: &WriteTransaction,
    scope: RowScope,
    open: EntityId,
    candidate: EntityId,
) -> Result<bool, OpenReferenceError> {
    let was_ambiguous = awaits_review(wtxn, scope, open)?;
    wtxn.open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?
        .insert(ambiguity_row(scope, open, candidate), ())?;
    Ok(!was_ambiguous && is_waiting(wtxn, scope, open)?)
}

/// Records that review decided the proposal of `open` with `candidate`.
/// Returns whether that settled `open`'s ambiguity: it was the last pending
/// one and `open` is waiting under a key. A decision on a discarded open
/// entity settles nothing; its ambiguity was settled when it was discarded.
///
/// # Errors
/// The storage error redb reports.
pub fn review_decided(
    wtxn: &WriteTransaction,
    scope: RowScope,
    open: EntityId,
    candidate: EntityId,
) -> Result<bool, OpenReferenceError> {
    if wtxn
        .open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?
        .remove(ambiguity_row(scope, open, candidate))?
        .is_none()
    {
        return Ok(false);
    }
    Ok(!awaits_review(wtxn, scope, open)? && is_waiting(wtxn, scope, open)?)
}

/// Whether `open` holds a pending-review row, waiting or not.
///
/// # Errors
/// The storage error redb reports.
pub fn awaits_review(
    wtxn: &WriteTransaction,
    scope: RowScope,
    open: EntityId,
) -> Result<bool, OpenReferenceError> {
    Ok(wtxn
        .open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?
        .range(ambiguity_bounds(scope, open))?
        .next()
        .transpose()?
        .is_some())
}

/// Removes every pending-review row of `open`: it can no longer await
/// review. Returns the candidate of each row removed, in ascending id order.
///
/// # Errors
/// The storage error redb reports.
pub fn stop_awaiting_review(
    wtxn: &WriteTransaction,
    scope: RowScope,
    open: EntityId,
) -> Result<Vec<EntityId>, OpenReferenceError> {
    let mut table = wtxn.open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?;
    let mut candidates = Vec::new();
    for entry in table.extract_if(ambiguity_bounds(scope, open), |_, _| true)? {
        candidates.push(EntityId::from_bytes(entry?.0.value().3));
    }
    Ok(candidates)
}

/// Whether `entity` waits under at least one key in `scope`.
fn is_waiting(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<bool, OpenReferenceError> {
    Ok(wtxn
        .open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?
        .range(entity_bounds(scope, entity.to_bytes()))?
        .next()
        .transpose()?
        .is_some())
}

fn ambiguity_row(
    scope: RowScope,
    open: EntityId,
    candidate: EntityId,
) -> OpenReferenceAmbiguityRow {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        open.to_bytes(),
        candidate.to_bytes(),
    )
}

fn ambiguity_bounds(scope: RowScope, open: EntityId) -> RangeInclusive<OpenReferenceAmbiguityRow> {
    let (ns, space, open) = (scope.namespace_id, scope.space_id_bytes, open.to_bytes());
    (ns, space, open, [0; 16])..=(ns, space, open, [0xFF; 16])
}

/// Remove every open-reference row of `scope`, for a space purge. Returns the
/// rows removed from every table.
///
/// # Errors
/// The storage error redb reports.
pub fn purge_scope(wtxn: &WriteTransaction, scope: RowScope) -> Result<u64, OpenReferenceError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut removed = 0;
    let mut forward = wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?;
    let forward_bounds: RangeInclusive<OpenReferenceKeyRow> =
        (ns, space, 0, [0; NAME_TAG_LEN], [0; 16])
            ..=(ns, space, u8::MAX, [0xFF; NAME_TAG_LEN], [0xFF; 16]);
    for entry in forward.extract_if(forward_bounds, |_, _| true)? {
        entry?;
        removed += 1;
    }
    let mut reverse = wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?;
    let reverse_bounds: RangeInclusive<OpenReferenceByEntityRow> =
        (ns, space, [0; 16], 0, [0; NAME_TAG_LEN])
            ..=(ns, space, [0xFF; 16], u8::MAX, [0xFF; NAME_TAG_LEN]);
    for entry in reverse.extract_if(reverse_bounds, |_, _| true)? {
        entry?;
        removed += 1;
    }
    let mut ambiguity = wtxn.open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?;
    for entry in ambiguity.extract_if(
        (ns, space, [0; 16], [0; 16])..=(ns, space, [0xFF; 16], [0xFF; 16]),
        |_, _| true,
    )? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

/// Open-reference lookups on a read snapshot.
pub struct OpenReferences {
    forward: redb::ReadOnlyTable<OpenReferenceKeyRow, ()>,
    reverse: redb::ReadOnlyTable<OpenReferenceByEntityRow, ()>,
}

impl OpenReferences {
    /// # Errors
    /// The storage error redb reports.
    pub fn open(rtxn: &ReadTransaction) -> Result<Self, OpenReferenceError> {
        Ok(Self {
            forward: rtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?,
            reverse: rtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?,
        })
    }

    /// As [`matching`], on this snapshot.
    ///
    /// # Errors
    /// The storage error redb reports.
    pub fn matching(
        &self,
        scope: RowScope,
        key: OpenReferenceKey,
        bound: usize,
    ) -> Result<LateMatches, OpenReferenceError> {
        lookup(&self.forward, scope, key, bound)
    }

    /// As [`keys_of`], on this snapshot.
    ///
    /// # Errors
    /// [`OpenReferenceError::UnknownKeyKind`] for a corrupt row, or the
    /// storage error redb reports.
    pub fn keys_of(
        &self,
        scope: RowScope,
        entity: EntityId,
    ) -> Result<Vec<OpenReferenceKey>, OpenReferenceError> {
        held_keys(&self.reverse, scope, entity)
    }
}

fn lookup(
    table: &impl ReadableTable<OpenReferenceKeyRow, ()>,
    scope: RowScope,
    key: OpenReferenceKey,
    bound: usize,
) -> Result<LateMatches, OpenReferenceError> {
    let cap = bound.min(MAX_LATE_RESOLUTIONS_PER_KEY);
    let range = key.forward_row(scope, [0; 16])..=key.forward_row(scope, [0xFF; 16]);
    let mut matches = LateMatches {
        entities: Vec::with_capacity(cap),
        more: false,
        rows_read: 0,
    };
    for entry in table.range(range)? {
        let (row, _) = entry?;
        matches.rows_read += 1;
        if matches.entities.len() == cap {
            matches.more = true;
            break;
        }
        matches.entities.push(EntityId::from_bytes(row.value().4));
    }
    Ok(matches)
}

fn held_keys(
    table: &impl ReadableTable<OpenReferenceByEntityRow, ()>,
    scope: RowScope,
    entity: EntityId,
) -> Result<Vec<OpenReferenceKey>, OpenReferenceError> {
    let mut keys = Vec::new();
    for entry in table.range(entity_bounds(scope, entity.to_bytes()))? {
        let (row, _) = entry?;
        let (_, _, _, kind, tag) = row.value();
        keys.push(OpenReferenceKey {
            kind: ReferenceKeyKind::from_stored(kind)?,
            tag,
        });
    }
    Ok(keys)
}

/// Records that the open-reference row of `key` for `entity` changed, for
/// the space's graph versions.
fn track(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: OpenReferenceKey,
    entity: EntityId,
) -> Result<(), OpenReferenceError> {
    crate::snapshot::GraphVersionEdits::track(
        wtxn,
        scope,
        crate::VersionRow::OpenReference {
            kind: key.kind.stored(),
            name_tag: key.tag,
            entity,
        },
    )?;
    Ok(())
}

fn entity_bounds(scope: RowScope, entity: [u8; 16]) -> RangeInclusive<OpenReferenceByEntityRow> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (ns, space, entity, 0, [0; NAME_TAG_LEN])..=(ns, space, entity, u8::MAX, [0xFF; NAME_TAG_LEN])
}
