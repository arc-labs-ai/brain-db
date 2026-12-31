//! Spellings an entity holds on the composer's word alone.
//!
//! A memory that names an entity and, beside the name, words the composer
//! labels a proper name of it ("Lindgren Textiles, LT for short") states
//! another spelling of the entity. When no second source agrees the words
//! are a name — no detector finding at them — the spelling is **stated**
//! ([`AliasEvidence::Stated`]): it is kept in
//! [`ENTITY_STATED_ALIASES_TABLE`] with the memory that stated it, apart from
//! the confirmed names and aliases.
//!
//! Guarantees:
//!
//! - **Single holder.** A stated spelling binds a mention only when its
//!   entity is the one live entity of the space holding the spelling across
//!   every entity type: as a binding stated spelling of an active memory, a
//!   name or a confirmed alias. Held by several, it binds none
//!   ([`StatedHolder::Several`]), and the holders are proposed for review as
//!   [`super::duplicates`]' reference proposals; nothing is merged.
//! - **Corroboration.** A different memory stating the same spelling for the
//!   same entity promotes it to a confirmed alias, and a mention recorded
//!   under the spelling for that entity confirms it too: either removes the
//!   stated row. The same memory stating it again changes nothing.
//! - **Demotion.** A name or confirmed alias of the spelling landing on
//!   another entity demotes the stated row for good: it stays, naming the
//!   entity that demoted it, and never binds again.
//! - **Redirects.** A row is keyed by the entity the memory resolved; it
//!   binds that entity's merge survivor, so a merge carries it to the
//!   survivor and an unmerge returns it.
//! - **Evidence.** A stated spelling binds only while the memory that stated
//!   it is active: a forgotten memory's spellings name nothing.
//! - **Rotation.** The spelling is stored sealed under the stating memory's
//!   subject data key (the space payload key for a memory with no subject),
//!   as a mention's spelling is. A space-key rotation opens it and re-keys
//!   the row under the new tag, keeping its memory, instant and standing; a
//!   row whose subject was erased cannot be opened and is dropped.
//!
//! Every lookup reads at most [`MAX_REFERENCE_HOLDERS`] rows of one tag; a
//! spelling more entities state is recorded for none and binds none.

use std::collections::BTreeSet;

use brain_core::nodes::entity::AliasEvidence;
use brain_core::{EntityId, MemoryId};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use super::duplicates::{
    holders_of, live_survivor, park_reference_proposal, MAX_REFERENCE_HOLDERS,
};
use super::ops::{
    entity_identity_get_inside_wtxn, entity_record_resolved_alias, name_tag_of, require_live,
    EntityOpError, MentionOrder, MentionWrite,
};
use super::rotation::TagSnapshot;
use super::subject_names::{subject_name_tag, subject_name_tag_normalized, SUBJECT_NAMES_TABLE};
use crate::tables::entity::{StatedAlias, StatedAliasKey, ENTITY_STATED_ALIASES_TABLE};
use crate::tables::entity_mention::{
    EntityKeys, MentionKeyError, MentionSeal, NameTag, NameTagKey, RowAad,
};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;

/// What a spelling's stated rows bind in a space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StatedHolder {
    /// No binding stated spelling of an active memory holds the spelling.
    Absent,
    /// The one live entity holding the spelling, which a memory stated for
    /// it.
    One(EntityId),
    /// Several live entities hold the spelling, or more than
    /// [`MAX_REFERENCE_HOLDERS`] rows do: it binds none.
    Several,
}

/// One stored stated row: the entity it is keyed by and the row.
pub type StatedRow = (EntityId, StatedAlias);

/// The stated rows of `tag` in `scope`; `None` past
/// [`MAX_REFERENCE_HOLDERS`] rows.
fn rows_of(
    table: &impl ReadableTable<StatedAliasKey, StatedAlias>,
    scope: RowScope,
    tag: NameTag,
) -> Result<Option<Vec<StatedRow>>, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut rows = Vec::new();
    for (index, entry) in table
        .range((ns, space, tag, [0; 16])..=(ns, space, tag, [0xFF; 16]))?
        .enumerate()
    {
        if index == MAX_REFERENCE_HOLDERS {
            return Ok(None);
        }
        let (key, value) = entry?;
        rows.push((EntityId::from_bytes(key.value().3), value.value()));
    }
    Ok(Some(rows))
}

/// [`rows_of`] inside a write transaction.
fn rows_in_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    tag: NameTag,
) -> Result<Option<Vec<StatedRow>>, EntityOpError> {
    rows_of(&wtxn.open_table(ENTITY_STATED_ALIASES_TABLE)?, scope, tag)
}

/// The stated rows of `spelling` in `scope` as a read transaction sees them;
/// `None` past [`MAX_REFERENCE_HOLDERS`] rows. An absent table holds none.
pub fn stated_rows(
    rtxn: &ReadTransaction,
    keys: &(impl NameTagKey + ?Sized),
    scope: RowScope,
    folded: &str,
) -> Result<Option<Vec<StatedRow>>, EntityOpError> {
    let Some(tag) = subject_name_tag_normalized(keys, rtxn.tag_generation(scope)?, folded)? else {
        return Ok(Some(Vec::new()));
    };
    let table = match rtxn.open_table(ENTITY_STATED_ALIASES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Some(Vec::new())),
        Err(error) => return Err(error.into()),
    };
    rows_of(&table, scope, tag)
}

/// Whether `memory` is an active memory of `scope`.
pub fn memory_active_in(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    scope: RowScope,
    memory: MemoryId,
) -> Result<bool, EntityOpError> {
    Ok(memories
        .get(&memory.to_be_bytes())?
        .is_some_and(|row| is_active_memory_of(&row.value(), scope, memory)))
}

/// Whether `row` is the active memory `memory` of `scope`.
pub fn is_active_memory_of(row: &MemoryMetadata, scope: RowScope, memory: MemoryId) -> bool {
    row.memory_id_bytes == memory.to_be_bytes()
        && row.namespace_id == scope.namespace_id
        && row.space_id_bytes == scope.space_id_bytes
        && row.is_active()
}

/// The live survivors the binding rows among `rows` name, each stated by an
/// active memory of `scope`.
fn binding_survivors(
    wtxn: &WriteTransaction,
    scope: RowScope,
    rows: &[StatedRow],
) -> Result<BTreeSet<EntityId>, EntityOpError> {
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    let mut survivors = BTreeSet::new();
    for (entity, stated) in rows {
        if !stated.binds() || !memory_active_in(&memories, scope, stated.memory())? {
            continue;
        }
        if let Some(survivor) = live_survivor(wtxn, scope, *entity)? {
            survivors.insert(survivor);
        }
    }
    Ok(survivors)
}

/// Every live entity holding `tag` when a stated row of it binds: the
/// binding stated rows' survivors and the names' and confirmed aliases'
/// holders, with whether any stated row binds (an empty set when none does);
/// `None` when the tag is crowded.
fn holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    tag: NameTag,
) -> Result<Option<(BTreeSet<EntityId>, bool)>, EntityOpError> {
    let Some(rows) = rows_in_wtxn(wtxn, scope, tag)? else {
        return Ok(None);
    };
    if rows.is_empty() {
        return Ok(Some((BTreeSet::new(), false)));
    }
    let stated = binding_survivors(wtxn, scope, &rows)?;
    if stated.is_empty() {
        return Ok(Some((stated, false)));
    }
    let Some(confirmed) = holders_of(wtxn, SUBJECT_NAMES_TABLE, scope, tag)? else {
        return Ok(None);
    };
    let mut all = stated;
    all.extend(confirmed);
    Ok(Some((all, true)))
}

/// The entity `spelling` names through a stated spelling in `scope`, under
/// the single-holder rule. Never writes.
pub fn stated_holder(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    spelling: &str,
) -> Result<StatedHolder, EntityOpError> {
    let Some(tag) = subject_name_tag(keys, wtxn.tag_generation(scope)?, spelling)? else {
        return Ok(StatedHolder::Absent);
    };
    stated_holder_of_tag(wtxn, scope, tag)
}

/// [`stated_holder`] for the spelling whose type-free subject-name tag is
/// `tag`. Never writes.
pub fn stated_holder_of_tag(
    wtxn: &WriteTransaction,
    scope: RowScope,
    tag: NameTag,
) -> Result<StatedHolder, EntityOpError> {
    Ok(match holders(wtxn, scope, tag)? {
        None => StatedHolder::Several,
        Some((_, false)) => StatedHolder::Absent,
        Some((all, true)) => match all.into_iter().collect::<Vec<_>>().as_slice() {
            [only] => StatedHolder::One(*only),
            _ => StatedHolder::Several,
        },
    })
}

/// Records that `mention`'s memory stated its spelling for `entity`
/// ([`AliasEvidence::Stated`]).
///
/// - A spelling that is the entity's name, or already a confirmed spelling
///   of it, records nothing.
/// - A stated row of the same entity from a different active memory is
///   corroborated: the row is removed and the spelling recorded as a
///   confirmed alias, which refuses it with a merge proposal when another
///   live entity holds it. From the same memory, or demoted, nothing
///   changes; a row whose memory is no longer active corroborates nothing
///   and is replaced.
/// - Otherwise the row is stored binding, and when the spelling then has
///   several live holders each pair is proposed for review.
///
/// A crowded tag records nothing. Returns whether a mention row was written.
pub fn record_stated_alias(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity: EntityId,
    mention: &MentionWrite,
    order: MentionOrder,
) -> Result<bool, EntityOpError> {
    let row =
        entity_identity_get_inside_wtxn(txn, entity)?.ok_or(EntityOpError::NotFound(entity))?;
    require_live(&row)?;
    let spelling = mention.payload.spelling();
    let generation = txn.tag_generation(row.scope())?;
    if name_tag_of(keys, generation, row.entity_type(), spelling)? == row.name_tag {
        return Ok(false);
    }
    let Some(tag) = subject_name_tag(keys, generation, spelling)? else {
        return Ok(false);
    };
    let scope = row.scope();
    let Some(confirmed) = holders_of(txn, SUBJECT_NAMES_TABLE, scope, tag)? else {
        return Ok(false);
    };
    if confirmed.contains(&entity) {
        return Ok(false);
    }
    let Some(rows) = rows_in_wtxn(txn, scope, tag)? else {
        return Ok(false);
    };
    let mut own = Vec::new();
    {
        let memories = txn.open_table(MEMORIES_TABLE)?;
        for (holder, stated) in rows {
            if live_survivor(txn, scope, holder)? != Some(entity) {
                continue;
            }
            if !stated.binds() {
                return Ok(false);
            }
            if memory_active_in(&memories, scope, stated.memory())? {
                own.push((holder, stated));
            }
        }
    }
    if !own.is_empty() {
        if own
            .iter()
            .all(|(_, stated)| stated.memory() == mention.memory_id)
        {
            return Ok(false);
        }
        {
            let mut table = txn.open_table(ENTITY_STATED_ALIASES_TABLE)?;
            for (holder, _) in &own {
                table.remove((
                    scope.namespace_id,
                    scope.space_id_bytes,
                    tag,
                    holder.to_bytes(),
                ))?;
            }
        }
        return entity_record_resolved_alias(
            txn,
            keys,
            entity,
            AliasEvidence::Confirmed,
            mention,
            order,
        );
    }
    let sealed = seal_spelling(keys, scope, entity, mention)?;
    txn.open_table(ENTITY_STATED_ALIASES_TABLE)?.insert(
        (
            scope.namespace_id,
            scope.space_id_bytes,
            tag,
            entity.to_bytes(),
        ),
        StatedAlias::stated(
            mention.memory_id,
            mention.recorded_at_unix_nanos,
            mention.subject,
            sealed,
        ),
    )?;
    if let Some((all, _)) = holders(txn, scope, tag)? {
        let all: Vec<EntityId> = all.into_iter().collect();
        for (index, first) in all.iter().enumerate() {
            for second in &all[index + 1..] {
                park_reference_proposal(
                    txn,
                    scope,
                    *first,
                    *second,
                    mention.recorded_at_unix_nanos,
                )?;
            }
        }
    }
    Ok(false)
}

/// Applies a name or confirmed alias `tag` landing on `entity` to the stated
/// rows of `tag`: a row whose survivor is `entity`'s is confirmed and
/// removed; any other binding row is demoted by `entity`. Reads at most
/// [`MAX_REFERENCE_HOLDERS`] + 1 rows, every row a tag can hold when a
/// crowded tag records nothing more.
pub fn confirm_spelling(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    tag: NameTag,
) -> Result<(), EntityOpError> {
    let rows = {
        let table = wtxn.open_table(ENTITY_STATED_ALIASES_TABLE)?;
        let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
        let mut rows = Vec::new();
        for entry in table
            .range((ns, space, tag, [0; 16])..=(ns, space, tag, [0xFF; 16]))?
            .take(MAX_REFERENCE_HOLDERS + 1)
        {
            let (key, value) = entry?;
            rows.push((EntityId::from_bytes(key.value().3), value.value()));
        }
        rows
    };
    if rows.is_empty() {
        return Ok(());
    }
    let Some(confirmed) = live_survivor(wtxn, scope, entity)? else {
        return Ok(());
    };
    let mut table = wtxn.open_table(ENTITY_STATED_ALIASES_TABLE)?;
    for (holder, stated) in rows {
        let key = (
            scope.namespace_id,
            scope.space_id_bytes,
            tag,
            holder.to_bytes(),
        );
        if live_survivor(wtxn, scope, holder)? == Some(confirmed) {
            table.remove(key)?;
        } else if stated.binds() {
            table.insert(key, stated.demoted(confirmed))?;
        }
    }
    Ok(())
}

/// Re-keys every stated row of `scope` under `keys`, which hold the space's
/// new tag key: each row's sealed spelling is opened and the row is stored
/// again under the spelling's new tag, with its memory, instant, standing
/// and seal unchanged. A row whose spelling no key opens any more (its
/// subject was erased) is dropped. Returns the rows re-keyed.
pub fn rekey_space_stated_aliases(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
) -> Result<usize, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let generation = wtxn.tag_generation(scope)?;
    let mut stored = Vec::new();
    {
        let mut table = wtxn.open_table(ENTITY_STATED_ALIASES_TABLE)?;
        for entry in table.extract_if(
            (ns, space, [0; 32], [0; 16])..=(ns, space, [0xFF; 32], [0xFF; 16]),
            |_, _| true,
        )? {
            let (key, row) = entry?;
            stored.push((EntityId::from_bytes(key.value().3), row.value()));
        }
    }
    let mut table = wtxn.open_table(ENTITY_STATED_ALIASES_TABLE)?;
    let mut rekeyed = 0;
    for (entity, row) in stored {
        let spelling = match open_spelling(keys, scope, entity, &row) {
            Ok(spelling) => spelling,
            Err(EntityOpError::Key(
                MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey,
            )) => continue,
            Err(error) => return Err(error),
        };
        let Some(tag) = subject_name_tag(keys, generation, &spelling)? else {
            return Err(EntityOpError::MentionIndexCorrupt);
        };
        table.insert((ns, space, tag, entity.to_bytes()), row)?;
        rekeyed += 1;
    }
    Ok(rekeyed)
}

/// The associated data a stated spelling is sealed under: the scope, the
/// entity the memory resolved and the stating memory, none of which a key
/// rotation changes.
fn spelling_aad(scope: RowScope, entity: EntityId, memory: MemoryId) -> RowAad {
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let row = format!(
        "{}:{}:{}",
        hex(&scope.space_id_bytes),
        hex(&entity.to_bytes()),
        hex(&memory.to_be_bytes())
    );
    RowAad::new(
        scope.namespace_id.to_string(),
        row,
        "brain:entity-stated-alias",
    )
}

/// `mention`'s spelling sealed for its stated row on `entity`, under the
/// key its subject column names.
fn seal_spelling(
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: EntityId,
    mention: &MentionWrite,
) -> Result<MentionSeal, EntityOpError> {
    let aad = spelling_aad(scope, entity, mention.memory_id);
    let plain = mention.payload.spelling().as_bytes();
    Ok(match mention.subject {
        Some(subject) => MentionSeal::Subject(keys.seal_subject_payload(subject, &aad, plain)?),
        None => MentionSeal::Space(keys.seal_space_payload(&aad, plain)?),
    })
}

/// The spelling a stated row on `entity` holds.
///
/// # Errors
/// [`EntityOpError::Key`] when its key is gone or the seal does not open;
/// [`EntityOpError::MentionIndexCorrupt`] when the seal's key and the row's
/// subject disagree or the spelling is not text.
pub fn open_spelling(
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity: EntityId,
    row: &StatedAlias,
) -> Result<String, EntityOpError> {
    let aad = spelling_aad(scope, entity, row.memory());
    let plain = match (row.subject(), row.sealed_spelling()) {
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
