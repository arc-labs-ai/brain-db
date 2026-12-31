//! The words behind the keyed tags no mention re-derives.
//!
//! An entity's name tags are re-derived from its mentions when the space key
//! rotates. Some tags are derived from other words: the name or description
//! an open entity waits under, a description an entity is held under, and
//! the identity of an entity identified by words that are not its name (an
//! open entity, a speaker's group). Those words are kept here, sealed as a
//! mention's spelling is, so the rotation re-keys every such tag.
//!
//! Guarantees:
//!
//! - **Never text.** The words are sealed under the stating memory's subject
//!   data key, or the space payload key for a memory with no subject.
//! - **No stale keys.** A rotation rebuilds the description keys and the
//!   open-reference keys of the space from these words: a key whose words
//!   no key opens any more (its subject was erased) is removed, never kept
//!   under a tag nothing can compute.
//! - **Anchored keys.** A description may be scoped to an anchor entity
//!   ("my boss" → the speaker's boss): its tag is derived from the
//!   description and the anchor together, so it never matches the same
//!   description scoped to another anchor or to none.
//! - **Transfers.** A row copied to a merge survivor keeps the entity it was
//!   sealed for, which tells the survivor's own rows from the ones it
//!   received, so an unmerge returns them.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::{EntityId, MemoryId};
use redb::{ReadableTable, WriteTransaction};

use super::ops::{described_name, normalize_name, EntityOpError};
use super::rotation::TagSnapshot;
use super::subject_names::subject_name_tag_normalized;
use crate::open_reference::{OpenReferenceKey, ReferenceKeyKind};
use crate::tables::entity::{
    IdentityShape, KeyWords, KeyWordsKey, KeyWordsUse, ENTITY_DESCRIPTION_ANCHORS_TABLE,
    ENTITY_KEY_WORDS_TABLE,
};
use crate::tables::entity_mention::{
    EntityKeys, MentionKeyError, MentionSeal, NameTag, NameTagKey, RowAad, SubjectId, TagGeneration,
};
use crate::tables::scope::RowScope;

/// Who stated the words: the memory and the subject whose key seals them.
#[derive(Clone, Copy, Debug)]
pub struct StatedBy {
    pub memory: MemoryId,
    pub subject: Option<SubjectId>,
}

/// The words of one keyed tag, before they are sealed.
#[derive(Clone, Copy, Debug)]
pub struct Words<'a> {
    pub text: &'a str,
    pub anchor: Option<EntityId>,
    pub shape: Option<IdentityShape>,
}

/// The preimage of an anchored description key: the folded description and
/// the anchor, joined by a separator no folded spelling holds.
#[must_use]
pub fn anchored_preimage(folded: &str, anchor: EntityId) -> String {
    format!("{folded}\u{1e}{}", hex(&anchor.to_bytes()))
}

/// The preimage of the identity of the group `speaker` speaks for,
/// described by `folded` (empty for an undescribed group): a separator no
/// folded spelling holds, the speaker, and the description.
#[must_use]
pub fn speaker_group_preimage(speaker: EntityId, folded: &str) -> String {
    format!("\u{1d}{}\u{1d}{folded}", hex(&speaker.to_bytes()))
}

/// The preimage an identity tag of `shape` is derived from: a name's own
/// fold; a description's fold apart from every name, scoped to `anchor`; a
/// speaker group's speaker and description.
///
/// # Errors
/// [`EntityOpError::MentionIndexCorrupt`] for a speaker group with no
/// anchor.
pub fn identity_preimage(
    shape: IdentityShape,
    text: &str,
    anchor: Option<EntityId>,
) -> Result<String, EntityOpError> {
    let folded = normalize_name(text);
    Ok(match (shape, anchor) {
        (IdentityShape::Named, _) => folded,
        (IdentityShape::Described, None) => described_name(&folded),
        (IdentityShape::Described, Some(anchor)) => {
            described_name(&anchored_preimage(&folded, anchor))
        }
        (IdentityShape::SpeakerGroup, Some(speaker)) => speaker_group_preimage(speaker, &folded),
        (IdentityShape::SpeakerGroup, None) => return Err(EntityOpError::MentionIndexCorrupt),
    })
}

/// The type-free tag of a description `text` scoped to `anchor`; `None`
/// when the description folds to nothing.
///
/// # Errors
/// [`MentionKeyError::NoSpaceKey`] once the space key is destroyed.
pub fn description_tag(
    keys: &(impl NameTagKey + ?Sized),
    generation: TagGeneration,
    text: &str,
    anchor: Option<EntityId>,
) -> Result<Option<NameTag>, MentionKeyError> {
    let folded = normalize_name(text);
    if folded.is_empty() {
        return Ok(None);
    }
    match anchor {
        None => subject_name_tag_normalized(keys, generation, &folded),
        Some(anchor) => {
            subject_name_tag_normalized(keys, generation, &anchored_preimage(&folded, anchor))
        }
    }
}

/// Keeps `words`, stated by `stated`, as the words of the tag `tag` that
/// `entity` holds for `usage`. Words already kept for that tag stay as they
/// are. Returns whether a row was written.
///
/// # Errors
/// [`EntityOpError::Key`] when the sealing key is not loaded, or the storage
/// error redb reports.
#[allow(clippy::too_many_arguments)]
pub fn keep_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: EntityId,
    usage: KeyWordsUse,
    tag: NameTag,
    words: Words<'_>,
    stated: StatedBy,
) -> Result<bool, EntityOpError> {
    let key = row_key(scope, entity, usage, tag);
    let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    if table.get(key)?.is_some() {
        return Ok(false);
    }
    let aad = words_aad(scope, entity, stated.memory);
    let plain = words.text.as_bytes();
    let sealed = match stated.subject {
        Some(subject) => MentionSeal::Subject(keys.seal_subject_payload(subject, &aad, plain)?),
        None => MentionSeal::Space(keys.seal_space_payload(&aad, plain)?),
    };
    table.insert(
        key,
        KeyWords::sealed(
            entity,
            stated.memory,
            stated.subject,
            words.anchor,
            words.shape,
            sealed,
        ),
    )?;
    if usage == KeyWordsUse::DescriptionKey {
        note_anchor(wtxn, scope, words.anchor, entity)?;
    }
    Ok(true)
}

/// Records that `holder` keeps a description scoped to `anchor`, so a merge
/// of the anchor finds it without a scan.
fn note_anchor(
    wtxn: &WriteTransaction,
    scope: RowScope,
    anchor: Option<EntityId>,
    holder: EntityId,
) -> Result<(), EntityOpError> {
    if let Some(anchor) = anchor {
        wtxn.open_table(ENTITY_DESCRIPTION_ANCHORS_TABLE)?.insert(
            (
                scope.namespace_id,
                scope.space_id_bytes,
                anchor.to_bytes(),
                holder.to_bytes(),
            ),
            (),
        )?;
    }
    Ok(())
}

/// Removes and returns every entity recorded as keeping a description
/// scoped to `anchor` in `scope`.
///
/// # Errors
/// The storage error redb reports.
pub fn take_anchored_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    anchor: EntityId,
) -> Result<Vec<EntityId>, EntityOpError> {
    let (ns, space, id) = (scope.namespace_id, scope.space_id_bytes, anchor.to_bytes());
    let mut table = wtxn.open_table(ENTITY_DESCRIPTION_ANCHORS_TABLE)?;
    let mut holders = Vec::new();
    for entry in table.extract_if(
        (ns, space, id, [0; 16])..=(ns, space, id, [0xFF; 16]),
        |_, _| true,
    )? {
        let (key, _) = entry?;
        holders.push(EntityId::from_bytes(key.value().3));
    }
    Ok(holders)
}

/// The entities recorded as keeping a description scoped to `anchor` in
/// `scope`, left recorded.
///
/// # Errors
/// The storage error redb reports.
pub fn anchored_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    anchor: EntityId,
) -> Result<Vec<EntityId>, EntityOpError> {
    let (ns, space, id) = (scope.namespace_id, scope.space_id_bytes, anchor.to_bytes());
    let table = wtxn.open_table(ENTITY_DESCRIPTION_ANCHORS_TABLE)?;
    let mut holders = Vec::new();
    for entry in table.range((ns, space, id, [0; 16])..=(ns, space, id, [0xFF; 16]))? {
        holders.push(EntityId::from_bytes(entry?.0.value().3));
    }
    Ok(holders)
}

/// What moving one description row to another anchor did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MovedWords {
    /// The words are held under this tag, scoped to the new anchor.
    Moved(NameTag),
    /// The row stays where it was: the holder keeps the same words under the
    /// new anchor already, or no key opens the words any more (their subject
    /// was erased) and the next rotation removes the row.
    Kept,
}

/// Moves the description words `holder` keeps under `tag` to `anchor`, for
/// a merge of the anchor `row` is scoped to: the same sealed words under the
/// tag they derive scoped to `anchor`, recording the anchor they leave so an
/// unmerge returns them ([`return_words`]).
///
/// # Errors
/// [`EntityOpError::Key`] when the space key is gone, or the storage error
/// redb reports.
pub fn reanchor_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    holder: EntityId,
    tag: NameTag,
    row: &KeyWords,
    anchor: EntityId,
) -> Result<MovedWords, EntityOpError> {
    move_words(wtxn, keys, scope, holder, tag, row, row.reanchored(anchor))
}

/// Returns the description words `holder` keeps under `tag` to the anchor
/// the latest merge moved them from, for the unmerge of that anchor. Words
/// no merge moved stay.
///
/// # Errors
/// [`EntityOpError::Key`] when the space key is gone, or the storage error
/// redb reports.
pub fn return_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    holder: EntityId,
    tag: NameTag,
    row: &KeyWords,
) -> Result<MovedWords, EntityOpError> {
    match row.returned() {
        Some(moved) => move_words(wtxn, keys, scope, holder, tag, row, moved),
        None => Ok(MovedWords::Kept),
    }
}

fn move_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    holder: EntityId,
    tag: NameTag,
    row: &KeyWords,
    moved: KeyWords,
) -> Result<MovedWords, EntityOpError> {
    let usage = KeyWordsUse::DescriptionKey;
    let text = match open_words(keys, scope, row) {
        Ok(text) => text,
        Err(EntityOpError::Key(MentionKeyError::NoSubjectKey)) => {
            note_anchor(wtxn, scope, row.anchor(), holder)?;
            return Ok(MovedWords::Kept);
        }
        Err(error) => return Err(error),
    };
    let Some(now) = description_tag(keys, wtxn.tag_generation(scope)?, &text, moved.anchor())?
    else {
        note_anchor(wtxn, scope, row.anchor(), holder)?;
        return Ok(MovedWords::Kept);
    };
    let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    if table.get(row_key(scope, holder, usage, now))?.is_some() {
        drop(table);
        note_anchor(wtxn, scope, row.anchor(), holder)?;
        return Ok(MovedWords::Kept);
    }
    table.remove(row_key(scope, holder, usage, tag))?;
    let anchor = moved.anchor();
    table.insert(row_key(scope, holder, usage, now), moved)?;
    drop(table);
    note_anchor(wtxn, scope, anchor, holder)?;
    Ok(MovedWords::Moved(now))
}

/// The words rows `entity` holds for `usage` in `scope`, with their tags.
///
/// # Errors
/// The storage error redb reports.
pub fn words_of(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    usage: KeyWordsUse,
) -> Result<Vec<(NameTag, KeyWords)>, EntityOpError> {
    let table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    let (low, high) = (
        row_key(scope, entity, usage, [0; 32]),
        row_key(scope, entity, usage, [0xFF; 32]),
    );
    let mut rows = Vec::new();
    for entry in table.range(low..=high)? {
        let (key, value) = entry?;
        rows.push((key.value().4, value.value()));
    }
    Ok(rows)
}

/// The words a row keeps.
///
/// # Errors
/// [`EntityOpError::Key`] when its key is gone or the seal does not open;
/// [`EntityOpError::MentionIndexCorrupt`] when the seal's key and the row's
/// subject disagree or the words are not text.
pub fn open_words(
    keys: &dyn EntityKeys,
    scope: RowScope,
    row: &KeyWords,
) -> Result<String, EntityOpError> {
    let aad = words_aad(scope, row.sealed_for(), row.memory());
    let plain = match (row.subject(), row.sealed_words()) {
        (Some(subject), MentionSeal::Subject(sealed)) => {
            keys.open_subject_payload(subject, &aad, sealed)?
        }
        (None, MentionSeal::Space(sealed)) => keys.open_space_payload(&aad, sealed)?,
        (Some(_), MentionSeal::Space(_)) | (None, MentionSeal::Subject(_)) => {
            return Err(EntityOpError::MentionIndexCorrupt)
        }
    };
    String::from_utf8(plain.to_vec()).map_err(|_| EntityOpError::MentionIndexCorrupt)
}

/// Copies the words `from` keeps for `usage` under `tag` to `to`, unopened:
/// the copy keeps the entity the words were sealed for. Returns whether a
/// row was written; `from` keeping no such words, or `to` keeping them
/// already, writes none.
///
/// # Errors
/// The storage error redb reports.
pub fn transfer_words(
    wtxn: &WriteTransaction,
    scope: RowScope,
    from: EntityId,
    to: EntityId,
    usage: KeyWordsUse,
    tag: NameTag,
) -> Result<bool, EntityOpError> {
    let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    let Some(row) = table
        .get(row_key(scope, from, usage, tag))?
        .map(|row| row.value())
    else {
        return Ok(false);
    };
    let target = row_key(scope, to, usage, tag);
    if table.get(target)?.is_some() {
        return Ok(false);
    }
    let anchor = row.anchor();
    table.insert(target, row)?;
    drop(table);
    if usage == KeyWordsUse::DescriptionKey {
        note_anchor(wtxn, scope, anchor, to)?;
    }
    Ok(true)
}

/// Removes the words `holder` keeps for `usage` that were copied to it from
/// `from` ([`transfer_words`]). Returns the tags removed.
///
/// # Errors
/// The storage error redb reports.
pub fn take_transferred(
    wtxn: &WriteTransaction,
    scope: RowScope,
    holder: EntityId,
    from: EntityId,
    usage: KeyWordsUse,
) -> Result<Vec<NameTag>, EntityOpError> {
    let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    let (low, high) = (
        row_key(scope, holder, usage, [0; 32]),
        row_key(scope, holder, usage, [0xFF; 32]),
    );
    let mut taken = Vec::new();
    for entry in table.extract_if(low..=high, |_, row| row.sealed_for() == from)? {
        let (key, _) = entry?;
        taken.push(key.value().4);
    }
    Ok(taken)
}

/// Removes every words row of `scope`, for a space purge. Returns the rows
/// removed.
///
/// # Errors
/// The storage error redb reports.
pub fn purge_scope(wtxn: &WriteTransaction, scope: RowScope) -> Result<u64, EntityOpError> {
    let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
    let mut removed = 0;
    for entry in table.extract_if(scope_bounds(scope), |_, _| true)? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

/// The identity preimage of each entity whose identity tag a rotation
/// derives from kept words rather than from its earliest mention.
pub type KeptIdentities = BTreeMap<EntityId, String>;

/// Re-keys every keyed tag of `scope` derived from kept words under `keys`,
/// which hold the space's new tag key:
///
/// - the description keys and the open-reference keys of the space are
///   rebuilt: each row whose words are kept moves to the words' new tag,
///   and every other row is removed;
/// - each words row is stored again under its new tag; a row whose words no
///   key opens any more (its subject was erased) is removed;
/// - the identity preimage of each entity identified by kept words is
///   returned, for the reindex to derive its identity tag from.
///
/// # Errors
/// [`EntityOpError::MentionIndexCorrupt`] for a corrupt row, or the storage
/// or key error the store reports.
pub fn rekey_space_key_words(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
) -> Result<KeptIdentities, EntityOpError> {
    let held_descriptions: BTreeSet<(NameTag, EntityId)> =
        super::descriptions::take_scope(wtxn, scope)?
            .into_iter()
            .collect();
    let held_references: BTreeSet<(OpenReferenceKey, EntityId)> =
        crate::open_reference::take_scope(wtxn, scope)
            .map_err(EntityOpError::from)?
            .into_iter()
            .collect();
    let stored = {
        let mut table = wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?;
        let mut stored = Vec::new();
        for entry in table.extract_if(scope_bounds(scope), |_, _| true)? {
            let (key, value) = entry?;
            let (_, _, entity, usage, tag) = key.value();
            let usage =
                KeyWordsUse::from_stored(usage).ok_or(EntityOpError::MentionIndexCorrupt)?;
            stored.push((EntityId::from_bytes(entity), usage, tag, value.value()));
        }
        stored
    };
    let generation = wtxn.tag_generation(scope)?;
    let mut identities = KeptIdentities::new();
    for (entity, usage, old, row) in stored {
        let words = match open_words(keys, scope, &row) {
            Ok(words) => words,
            Err(EntityOpError::Key(
                MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey,
            )) => continue,
            Err(error) => return Err(error),
        };
        let new = match usage {
            KeyWordsUse::NameKey => {
                let tag = subject_name_tag_normalized(keys, generation, &normalize_name(&words))?
                    .ok_or(EntityOpError::MentionIndexCorrupt)?;
                let (was, now) = (
                    OpenReferenceKey::of_tag(ReferenceKeyKind::Name, old),
                    OpenReferenceKey::of_tag(ReferenceKeyKind::Name, tag),
                );
                if held_references.contains(&(was, entity)) {
                    crate::open_reference::register(wtxn, scope, entity, &[now])
                        .map_err(EntityOpError::from)?;
                }
                tag
            }
            KeyWordsUse::DescriptionKey => {
                let tag = description_tag(keys, generation, &words, row.anchor())?
                    .ok_or(EntityOpError::MentionIndexCorrupt)?;
                let (was, now) = (
                    OpenReferenceKey::of_tag(ReferenceKeyKind::Description, old),
                    OpenReferenceKey::of_tag(ReferenceKeyKind::Description, tag),
                );
                if held_descriptions.contains(&(old, entity)) {
                    let unanchored = match row.anchor() {
                        None => tag,
                        Some(_) => description_tag(keys, generation, &words, None)?
                            .ok_or(EntityOpError::MentionIndexCorrupt)?,
                    };
                    super::descriptions::hold_description(wtxn, scope, entity, now, unanchored)?;
                }
                if held_references.contains(&(was, entity)) {
                    crate::open_reference::register(wtxn, scope, entity, &[now])
                        .map_err(EntityOpError::from)?;
                }
                tag
            }
            KeyWordsUse::Identity => {
                let shape = row.shape().ok_or(EntityOpError::MentionIndexCorrupt)?;
                let preimage = identity_preimage(shape, &words, row.anchor())?;
                let tag = keys.name_tag(
                    generation,
                    crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
                    &preimage,
                )?;
                identities.insert(entity, preimage);
                tag
            }
        };
        wtxn.open_table(ENTITY_KEY_WORDS_TABLE)?
            .insert(row_key(scope, entity, usage, new), row)?;
    }
    Ok(identities)
}

fn row_key(scope: RowScope, entity: EntityId, usage: KeyWordsUse, tag: NameTag) -> KeyWordsKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        entity.to_bytes(),
        usage.stored(),
        tag,
    )
}

fn scope_bounds(scope: RowScope) -> std::ops::RangeInclusive<KeyWordsKey> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (ns, space, [0; 16], 0, [0; 32])..=(ns, space, [0xFF; 16], u8::MAX, [0xFF; 32])
}

/// The associated data kept words are sealed under: the scope, the entity
/// they were sealed for and the stating memory, none of which a key
/// rotation or a merge changes.
fn words_aad(scope: RowScope, entity: EntityId, memory: MemoryId) -> RowAad {
    let row = format!(
        "{}:{}:{}",
        hex(&scope.space_id_bytes),
        hex(&entity.to_bytes()),
        hex(&memory.to_be_bytes())
    );
    RowAad::new(
        scope.namespace_id.to_string(),
        row,
        "brain:entity-key-words",
    )
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
