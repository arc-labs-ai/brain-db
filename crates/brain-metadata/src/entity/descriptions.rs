//! Description keys: what kind of thing an entity is, or which role it
//! holds, as memories describe it ("the defendant", "the returned blender").
//!
//! Guarantees:
//!
//! - **Never text.** A description is held as a keyed, type-free tag under
//!   the space key ([`OpenReferenceKey::description`]), so a description of
//!   one entity type matches an entity of any type, and a description never
//!   matches a name: the kind is part of the key.
//! - **Single holder.** A description identifies an entity only while
//!   exactly one live confirmed entity holds it, counted by merge survivor
//!   ([`DescriptionHolder::One`]). Two holders make it ambiguous
//!   ([`DescriptionHolder::Several`]): it binds neither and the caller sends
//!   the reference to review. An open entity holding a description is no
//!   holder until it is confirmed or merged into a confirmed one.
//! - **Redirects.** A row is keyed by the entity that was described; a merge
//!   carries it to the survivor and an unmerge returns it.
//! - **Anchors.** A description scoped to an anchor entity ("my boss" → the
//!   speaker) is its own key ([`super::key_words::description_tag`]): its
//!   single holder is counted among the entities described that way for that
//!   anchor alone. A merge of the anchor re-anchors the description to the
//!   survivor ([`reanchor_descriptions`]), where its holder is counted among
//!   the survivor's own descriptions of that kind.
//! - **Rotation.** The words of every description key are kept sealed
//!   ([`super::key_words`]), so a space-key rotation re-keys the key.
//! - **Words across anchors.** Every held description is held again under
//!   its words scoped to no anchor ([`ENTITY_DESCRIPTION_WORDS_TABLE`]), in
//!   the same write that holds, re-keys or releases it, so recall reads the
//!   holders of "build server" whichever speaker each is scoped to. No
//!   binding reads it: two speakers' "our cell" stay two cells.
//!
//! Every lookup reads at most
//! [`MAX_REFERENCE_HOLDERS`](super::duplicates::MAX_REFERENCE_HOLDERS) rows of
//! one tag; a description more entities hold names none.

use std::collections::BTreeSet;

use brain_core::EntityId;
use redb::{ReadableTable, WriteTransaction};

use super::duplicates::holders_of;
use super::key_words::{
    anchored_holders, description_tag, keep_words, open_words, reanchor_words, return_words,
    take_anchored_holders, words_of, MovedWords, StatedBy, Words,
};
use super::ops::{entity_identity_get_inside_wtxn, EntityOpError};
use super::rotation::TagSnapshot;
use crate::open_reference::{OpenReferenceKey, ReferenceKeyKind};
use crate::tables::entity::{
    DescriptionWordsKey, EntityStanding, KeyWords, KeyWordsUse, ENTITY_DESCRIPTION_ANCHORS_TABLE,
    ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE, ENTITY_DESCRIPTION_KEYS_TABLE,
    ENTITY_DESCRIPTION_WORDS_TABLE,
};
use crate::tables::entity_mention::{EntityKeys, MentionKeyError, NameTag};
use crate::tables::scope::RowScope;

/// What a description identifies in a space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DescriptionHolder {
    /// No live confirmed entity holds the description.
    Absent,
    /// The one live confirmed entity holding it.
    One(EntityId),
    /// Several live confirmed entities hold it, in ascending id order; it
    /// binds none.
    Several(Vec<EntityId>),
    /// More than
    /// [`MAX_REFERENCE_HOLDERS`](super::duplicates::MAX_REFERENCE_HOLDERS) rows hold it; it binds none and
    /// names no holder.
    Crowded,
}

/// Holds `entity` under the description `key` in `scope`, and under its
/// words `words`: the tag of the description's words scoped to no anchor,
/// `key.tag()` itself for an unanchored description. Holding a description
/// the entity already holds changes nothing. Returns whether a row was
/// written.
///
/// # Errors
/// [`EntityOpError::MentionIndexCorrupt`] for a key that is not a
/// description, or the storage error redb reports.
pub fn hold_description(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    key: OpenReferenceKey,
    words: NameTag,
) -> Result<bool, EntityOpError> {
    if key.kind() != ReferenceKeyKind::Description {
        return Err(EntityOpError::MentionIndexCorrupt);
    }
    let (ns, space, tag) = (scope.namespace_id, scope.space_id_bytes, key.tag());
    let inserted = wtxn
        .open_table(ENTITY_DESCRIPTION_KEYS_TABLE)?
        .insert((ns, space, tag, entity.to_bytes()), ())?
        .is_none();
    if !inserted {
        return Ok(false);
    }
    wtxn.open_table(ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE)?
        .insert((ns, space, entity.to_bytes(), tag), words)?;
    wtxn.open_table(ENTITY_DESCRIPTION_WORDS_TABLE)?
        .insert((ns, space, words, entity.to_bytes(), tag), ())?;
    crate::snapshot::GraphVersionEdits::track(
        wtxn,
        scope,
        crate::VersionRow::DescriptionKey {
            name_tag: tag,
            entity,
        },
    )?;
    Ok(true)
}

/// Holds `entity` under the description `words`, scoped to `anchor`, as
/// `stated` gave it, keeping the words sealed for re-keying. Returns the
/// description's key and whether a row was written; `None` for words that
/// fold to nothing.
///
/// # Errors
/// [`EntityOpError::Key`] when the space key or the sealing key is not
/// loaded, or the storage error redb reports.
#[allow(clippy::too_many_arguments)]
pub fn describe_entity(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: EntityId,
    words: &str,
    anchor: Option<EntityId>,
    stated: StatedBy,
) -> Result<Option<(OpenReferenceKey, bool)>, EntityOpError> {
    let generation = wtxn.tag_generation(scope)?;
    let Some(tag) = description_tag(keys, generation, words, anchor)? else {
        return Ok(None);
    };
    keep_words(
        wtxn,
        keys,
        scope,
        entity,
        KeyWordsUse::DescriptionKey,
        tag,
        Words {
            text: words,
            anchor,
            shape: None,
        },
        stated,
    )?;
    let unanchored = match anchor {
        None => tag,
        Some(_) => description_tag(keys, generation, words, None)?
            .ok_or(EntityOpError::MentionIndexCorrupt)?,
    };
    let key = OpenReferenceKey::of_tag(ReferenceKeyKind::Description, tag);
    let held = hold_description(wtxn, scope, entity, key, unanchored)?;
    Ok(Some((key, held)))
}

/// Stops holding `entity` under the description `tag`, and under its
/// words. Returns the tag of the words it was held under, `None` when it
/// held no such description.
///
/// # Errors
/// The storage error redb reports.
pub fn release_description(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    tag: NameTag,
) -> Result<Option<NameTag>, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let removed = wtxn
        .open_table(ENTITY_DESCRIPTION_KEYS_TABLE)?
        .remove((ns, space, tag, entity.to_bytes()))?
        .is_some();
    let words = wtxn
        .open_table(ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE)?
        .remove((ns, space, entity.to_bytes(), tag))?
        .map(|words| words.value());
    if let Some(words) = words {
        wtxn.open_table(ENTITY_DESCRIPTION_WORDS_TABLE)?.remove((
            ns,
            space,
            words,
            entity.to_bytes(),
            tag,
        ))?;
    }
    if removed {
        crate::snapshot::GraphVersionEdits::track(
            wtxn,
            scope,
            crate::VersionRow::DescriptionKey {
                name_tag: tag,
                entity,
            },
        )?;
    }
    Ok(words.filter(|_| removed))
}

/// The tag of the description words `row` keeps under `tag`, scoped to no
/// anchor: `tag` itself for unanchored words. `None` when no key opens the
/// words any more (their subject was erased); such words are held by
/// nothing and the next rotation removes them.
///
/// # Errors
/// [`EntityOpError::Key`] when anchored words exist and the store has no
/// key source, or the error opening the words reports.
pub fn words_tag(
    wtxn: &crate::StatementWriteTransaction,
    scope: RowScope,
    tag: NameTag,
    row: &KeyWords,
) -> Result<Option<NameTag>, EntityOpError> {
    if row.anchor().is_none() {
        return Ok(Some(tag));
    }
    let keys = wtxn.entity_keys(scope)?;
    let text = match open_words(&*keys, scope, row) {
        Ok(text) => text,
        Err(EntityOpError::Key(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey)) => {
            return Ok(None)
        }
        Err(error) => return Err(error),
    };
    Ok(description_tag(
        &*keys,
        wtxn.tag_generation(scope)?,
        &text,
        None,
    )?)
}

/// Re-anchors every description scoped to `merged` to `survivor`, once
/// `merged` is merged into it: each holder of such a description is held
/// under the same words scoped to `survivor` instead, and an open entity
/// waiting under such a description waits under the survivor's. A holder
/// the survivor already holds the words for keeps its own row and is counted
/// once; two holders of the same description of the survivor make it
/// ambiguous ([`description_holder`]). Words whose subject was erased stay
/// for the next rotation to remove. Returns the keys now held or waited
/// under the survivor's anchor.
///
/// # Errors
/// [`EntityOpError::Key`] when a description to re-anchor exists and the
/// store has no key source, or the storage error redb reports.
pub fn reanchor_descriptions(
    wtxn: &crate::StatementWriteTransaction,
    scope: RowScope,
    merged: EntityId,
    survivor: EntityId,
) -> Result<Vec<OpenReferenceKey>, EntityOpError> {
    let holders = take_anchored_holders(wtxn, scope, merged)?;
    let mut moved = Vec::new();
    for holder in holders {
        for (tag, row) in words_of(wtxn, scope, holder, KeyWordsUse::DescriptionKey)? {
            if row.anchor() != Some(merged) {
                continue;
            }
            let keys = wtxn.entity_keys(scope)?;
            if let MovedWords::Moved(now) =
                reanchor_words(wtxn, &*keys, scope, holder, tag, &row, survivor)?
            {
                moved.push(rekey_holder(wtxn, scope, holder, tag, now)?);
            }
        }
    }
    Ok(moved)
}

/// Returns every description a merge of `merged` into `survivor`
/// re-anchored to `survivor` to `merged`, once `merged` is unmerged: each
/// holder is held, and each open entity waits, under the words scoped to
/// `merged` again. Returns the keys held or waited under `merged`'s anchor
/// again.
///
/// # Errors
/// [`EntityOpError::Key`] when a description to return exists and the store
/// has no key source, or the storage error redb reports.
pub fn return_descriptions(
    wtxn: &crate::StatementWriteTransaction,
    scope: RowScope,
    survivor: EntityId,
    merged: EntityId,
) -> Result<Vec<OpenReferenceKey>, EntityOpError> {
    let mut returned = Vec::new();
    for holder in anchored_holders(wtxn, scope, survivor)? {
        for (tag, row) in words_of(wtxn, scope, holder, KeyWordsUse::DescriptionKey)? {
            if row.anchor() != Some(survivor) || row.reanchored_from() != Some(merged) {
                continue;
            }
            let keys = wtxn.entity_keys(scope)?;
            if let MovedWords::Moved(now) = return_words(wtxn, &*keys, scope, holder, tag, &row)? {
                returned.push(rekey_holder(wtxn, scope, holder, tag, now)?);
            }
        }
    }
    Ok(returned)
}

/// Moves what `holder` holds under the description tag `was` to `now`: its
/// description key, and the open reference it waits under while open.
/// Returns the key under `now`.
fn rekey_holder(
    wtxn: &WriteTransaction,
    scope: RowScope,
    holder: EntityId,
    was: NameTag,
    now: NameTag,
) -> Result<OpenReferenceKey, EntityOpError> {
    let (was, now) = (
        OpenReferenceKey::of_tag(ReferenceKeyKind::Description, was),
        OpenReferenceKey::of_tag(ReferenceKeyKind::Description, now),
    );
    if let Some(words) = release_description(wtxn, scope, holder, was.tag())? {
        hold_description(wtxn, scope, holder, now, words)?;
    }
    if crate::open_reference::release(wtxn, scope, holder, was).map_err(EntityOpError::from)? {
        crate::open_reference::register(wtxn, scope, holder, &[now])
            .map_err(EntityOpError::from)?;
    }
    Ok(now)
}

/// Removes every description row of `scope` and returns each removed
/// `(tag, entity)`, for a rotation that rebuilds them under new tags.
///
/// # Errors
/// The storage error redb reports.
pub fn take_scope(
    wtxn: &WriteTransaction,
    scope: RowScope,
) -> Result<Vec<(NameTag, EntityId)>, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut taken = Vec::new();
    {
        let mut forward = wtxn.open_table(ENTITY_DESCRIPTION_KEYS_TABLE)?;
        for entry in forward.extract_if(
            (ns, space, [0; 32], [0; 16])..=(ns, space, [0xFF; 32], [0xFF; 16]),
            |_, _| true,
        )? {
            let (key, _) = entry?;
            let (_, _, tag, entity) = key.value();
            taken.push((tag, EntityId::from_bytes(entity)));
        }
        let mut reverse = wtxn.open_table(ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE)?;
        for entry in reverse.extract_if(
            (ns, space, [0; 16], [0; 32])..=(ns, space, [0xFF; 16], [0xFF; 32]),
            |_, _| true,
        )? {
            entry?;
        }
        let mut words = wtxn.open_table(ENTITY_DESCRIPTION_WORDS_TABLE)?;
        for entry in words.extract_if(words_bounds(scope), |_, _| true)? {
            entry?;
        }
    }
    for &(tag, entity) in &taken {
        crate::snapshot::GraphVersionEdits::track(
            wtxn,
            scope,
            crate::VersionRow::DescriptionKey {
                name_tag: tag,
                entity,
            },
        )?;
    }
    Ok(taken)
}

/// What the description `tag` identifies in `scope`. Never writes.
///
/// # Errors
/// The storage error redb reports.
pub fn description_holder(
    wtxn: &WriteTransaction,
    scope: RowScope,
    tag: NameTag,
) -> Result<DescriptionHolder, EntityOpError> {
    let Some(survivors) = holders_of(wtxn, ENTITY_DESCRIPTION_KEYS_TABLE, scope, tag)? else {
        return Ok(DescriptionHolder::Crowded);
    };
    let mut confirmed = BTreeSet::new();
    for survivor in survivors {
        if entity_identity_get_inside_wtxn(wtxn, survivor)?
            .is_some_and(|row| row.standing() == EntityStanding::Confirmed)
        {
            confirmed.insert(survivor);
        }
    }
    let confirmed: Vec<EntityId> = confirmed.into_iter().collect();
    Ok(match confirmed.as_slice() {
        [] => DescriptionHolder::Absent,
        [only] => DescriptionHolder::One(*only),
        _ => DescriptionHolder::Several(confirmed),
    })
}

/// The description keys `entity` itself holds in `scope`, not those of the
/// entities merged into it.
///
/// # Errors
/// The storage error redb reports.
pub fn descriptions_of(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<Vec<OpenReferenceKey>, EntityOpError> {
    let (ns, space, id) = (scope.namespace_id, scope.space_id_bytes, entity.to_bytes());
    let table = wtxn.open_table(ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE)?;
    let mut keys = Vec::new();
    for entry in table.range((ns, space, id, [0; 32])..=(ns, space, id, [0xFF; 32]))? {
        let (key, _) = entry?;
        keys.push(OpenReferenceKey::of_tag(
            ReferenceKeyKind::Description,
            key.value().3,
        ));
    }
    Ok(keys)
}

/// Removes every description row of `scope`, for a space purge. Returns the
/// rows removed from every description table.
///
/// # Errors
/// The storage error redb reports.
pub fn purge_scope(wtxn: &WriteTransaction, scope: RowScope) -> Result<u64, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut removed = 0;
    let mut anchors = wtxn.open_table(ENTITY_DESCRIPTION_ANCHORS_TABLE)?;
    for entry in anchors.extract_if(
        (ns, space, [0; 16], [0; 16])..=(ns, space, [0xFF; 16], [0xFF; 16]),
        |_, _| true,
    )? {
        entry?;
        removed += 1;
    }
    let mut forward = wtxn.open_table(ENTITY_DESCRIPTION_KEYS_TABLE)?;
    for entry in forward.extract_if(
        (ns, space, [0; 32], [0; 16])..=(ns, space, [0xFF; 32], [0xFF; 16]),
        |_, _| true,
    )? {
        entry?;
        removed += 1;
    }
    let mut reverse = wtxn.open_table(ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE)?;
    for entry in reverse.extract_if(
        (ns, space, [0; 16], [0; 32])..=(ns, space, [0xFF; 16], [0xFF; 32]),
        |_, _| true,
    )? {
        entry?;
        removed += 1;
    }
    let mut words = wtxn.open_table(ENTITY_DESCRIPTION_WORDS_TABLE)?;
    for entry in words.extract_if(words_bounds(scope), |_, _| true)? {
        entry?;
        removed += 1;
    }
    Ok(removed)
}

/// Every row of `scope` in [`ENTITY_DESCRIPTION_WORDS_TABLE`].
fn words_bounds(scope: RowScope) -> std::ops::RangeInclusive<DescriptionWordsKey> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (ns, space, [0; 32], [0; 16], [0; 32])..=(ns, space, [0xFF; 32], [0xFF; 16], [0xFF; 32])
}
