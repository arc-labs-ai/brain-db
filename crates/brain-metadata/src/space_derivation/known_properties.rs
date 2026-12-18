//! The single-valued properties a space records for the referents a memory
//! names, offered to the memory's composition so an update lands in the cell
//! of the fact it updates.
//!
//! A referent is named when a run of at most [`MAX_KNOWN_NAME_WORDS`] words of
//! the memory is the name or alias of a live entity of the space, the same
//! exact match admission binds known names by. Each such entity contributes the
//! current claims of its single-valued properties: the open, write-coined
//! stateful predicates a stated property is filed under.
//!
//! A word of the memory that is a whole word of exactly one entity name of
//! the space, and of no other, names that entity too ("P-7" names `Pump
//! P-7`): the entity name trigram index finds every name holding all of the
//! word's trigrams, and the one candidate's name is read to confirm the word.
//! A word whose trigrams are common to more names than the index reads, or
//! that more than one name holds, names nothing.
//!
//! - Chat "Our team standup is at 9:30" → `team standup · start time · T10:00`.
//! - Contract note "Acme Corp cut the price" → `Acme Corp · annual price · $48,000 per year`.
//! - Sensor log "Sensor T-12 now reads 36.1 C" → `Sensor T-12 · temperature reading · 37.5 C`.

use brain_core::nodes::{KnownProperties, KnownProperty, StatementObject, StatementValue};
use brain_core::{EntityId, EntityTypeId};
use redb::{ReadTransaction, ReadableTable};

use super::admission_bind::{word_spans, MAX_KNOWN_NAME_WORDS};
use crate::entity::ops::{
    entity_identity_get, entity_lookup_by_name_tag, entity_rendered_name, normalize_name,
    EntityOpError,
};
use crate::entity::trigram::{bounded_candidates, extract_trigrams, TrigramBounds, TrigramOpError};
use crate::statement::StatementOpError;
use crate::tables::entity_mention::EntityKeys;
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    statement_from_metadata, OpenStatementRows, STATEMENTS_BY_CELL_TABLE,
};

/// Words of a memory scanned for known names; later words are not scanned.
pub const MAX_KNOWN_SCAN_WORDS: usize = 4_096;

/// Distinct entities whose cells one memory is offered.
pub const MAX_KNOWN_HOLDERS: usize = 16;

/// Cell-index rows read per holder.
pub const MAX_KNOWN_ROWS_PER_HOLDER: usize = 64;

/// Distinct words of one memory probed as the distinctive word of a longer
/// name; later words are not probed.
pub const MAX_DISTINCT_WORD_PROBES: usize = 64;

/// Index rows read per trigram of a probed word: a trigram more names hold
/// leaves the word without a distinctive holder.
const DISTINCT_WORD_POSTINGS: usize = 32;

/// Longest redirect chain followed from a merged entity to its survivor.
const MAX_MERGE_HOPS: usize = 8;

#[derive(Debug, thiserror::Error)]
pub enum KnownPropertiesError {
    #[error(transparent)]
    Entity(#[from] EntityOpError),
    #[error(transparent)]
    Statement(#[from] StatementOpError),
    #[error(transparent)]
    Trigram(#[from] TrigramOpError),
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
}

/// The known properties of the space entities `text` names, in the order the
/// memory first names their holders, bounded by [`KnownProperties::MAX`].
/// `entity_types` are the types a name is looked up under.
///
/// # Errors
/// Storage and key errors from the snapshot.
pub fn known_properties(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
) -> Result<KnownProperties, KnownPropertiesError> {
    let holders = named_holders(txn, keys, scope, entity_types, text)?;
    if holders.is_empty() {
        return Ok(KnownProperties::default());
    }
    let by_cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let predicates = txn.open_table(PREDICATES_TABLE)?;
    let rows = txn.open_statement_rows()?;
    let mut known = Vec::new();
    for (holder, spelling) in holders {
        let subject = holder.to_bytes();
        let low = (
            scope.namespace_id,
            scope.space_id_bytes,
            subject,
            0,
            0,
            [0; 16],
        );
        let high = (
            scope.namespace_id,
            scope.space_id_bytes,
            subject,
            u32::MAX,
            u8::MAX,
            [0xff; 16],
        );
        for entry in by_cell.range(low..=high)?.take(MAX_KNOWN_ROWS_PER_HOLDER) {
            let (key, statement) = entry?;
            let (_, _, _, predicate, current, _) = key.value();
            if current == 0 {
                continue;
            }
            let Some(definition) = predicates.get(&predicate)?.map(|row| row.value()) else {
                continue;
            };
            if !definition.is_stateful || definition.origin().is_schema_declared() {
                continue;
            }
            let Some(row) = rows.get(&statement.value())?.map(|row| row.value()) else {
                continue;
            };
            if row.scope() != scope {
                continue;
            }
            let Some(statement) = statement_from_metadata(&row) else {
                continue;
            };
            let value = match &statement.object {
                StatementObject::Value(StatementValue::Text(text)) => Some(text.clone()),
                StatementObject::Value(StatementValue::Integer(value)) => Some(value.to_string()),
                StatementObject::Value(StatementValue::Float(value)) => Some(value.to_string()),
                StatementObject::Value(StatementValue::Time(time)) => Some(time.to_string()),
                _ => None,
            };
            if let Some(cell) =
                KnownProperty::new(&spelling, &definition.description, value.as_deref())
            {
                known.push(cell);
            }
        }
    }
    Ok(KnownProperties::new(known))
}

/// The live entities named by runs of `text`'s words, each with the spelling
/// that named it first, longest run first at each word.
fn named_holders(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
) -> Result<Vec<(EntityId, String)>, KnownPropertiesError> {
    let words = word_spans(text);
    let words = &words[..words.len().min(MAX_KNOWN_SCAN_WORDS)];
    let mut holders: Vec<(EntityId, String)> = Vec::new();
    let mut first = 0;
    while first < words.len() && holders.len() < MAX_KNOWN_HOLDERS {
        let longest = words.len().min(first + MAX_KNOWN_NAME_WORDS);
        let mut matched = None;
        for last in (first..longest).rev() {
            let spelling = &text[words[first].0..words[last].1];
            if let Some(entity) = live_entity_named(txn, keys, scope, entity_types, spelling)? {
                matched = Some((entity, spelling, last));
                break;
            }
        }
        match matched {
            Some((entity, spelling, last)) => {
                if !holders.iter().any(|(known, _)| *known == entity) {
                    holders.push((entity, spelling.to_owned()));
                }
                first = last + 1;
            }
            None => first += 1,
        }
    }
    let mut probed: Vec<String> = Vec::new();
    for word in text.split_whitespace().take(MAX_KNOWN_SCAN_WORDS) {
        if holders.len() >= MAX_KNOWN_HOLDERS || probed.len() >= MAX_DISTINCT_WORD_PROBES {
            break;
        }
        let word = normalize_name(word.trim_matches(|ch: char| !ch.is_alphanumeric()));
        if word.is_empty() || probed.contains(&word) {
            continue;
        }
        if let Some(found) = distinct_word_holder(txn, keys, scope, entity_types, &word)? {
            if !holders.iter().any(|(known, _)| *known == found.0) {
                holders.push(found);
            }
        }
        probed.push(word);
    }
    Ok(holders)
}

/// The one live entity whose longer name holds `word` (normalised) as a whole
/// word, with that name; `None` when no name or several names hold it, or
/// when a trigram of the word is too common to read every name holding it.
fn distinct_word_holder(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    word: &str,
) -> Result<Option<(EntityId, String)>, KnownPropertiesError> {
    let trigrams = extract_trigrams(word).len();
    if trigrams == 0 {
        return Ok(None);
    }
    let bounds = TrigramBounds::new(trigrams, DISTINCT_WORD_POSTINGS, 2);
    let mut found = None;
    for &entity_type in entity_types {
        let candidates = bounded_candidates(txn, scope, entity_type, word, bounds)?;
        if candidates.stop_trigrams() > 0 {
            return Ok(None);
        }
        for &(id, matched) in candidates.candidates() {
            if usize::from(matched) < trigrams {
                continue;
            }
            let Some(live) = survivor(txn, scope, id)? else {
                continue;
            };
            if found.is_some_and(|other| other != live) {
                return Ok(None);
            }
            found = Some(live);
        }
    }
    let Some(entity) = found else {
        return Ok(None);
    };
    let Some(name) = entity_rendered_name(txn, keys, entity)? else {
        return Ok(None);
    };
    let normalized = normalize_name(&name.canonical_name);
    let holds = normalized != word && normalized.split(' ').any(|part| part == word);
    Ok(holds.then_some((entity, name.canonical_name)))
}

/// The one live entity of `scope` that `spelling` names under any of
/// `entity_types`; `None` when none does or several do.
fn live_entity_named(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    spelling: &str,
) -> Result<Option<EntityId>, KnownPropertiesError> {
    let mut found = None;
    for &entity_type in entity_types {
        let Some(id) = entity_lookup_by_name_tag(txn, keys, scope, entity_type, spelling)? else {
            continue;
        };
        let Some(live) = survivor(txn, scope, id)? else {
            continue;
        };
        if found.is_some_and(|other| other != live) {
            return Ok(None);
        }
        found = Some(live);
    }
    Ok(found)
}

fn survivor(
    txn: &ReadTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<Option<EntityId>, KnownPropertiesError> {
    let mut current = id;
    for _ in 0..MAX_MERGE_HOPS {
        let Some(row) = entity_identity_get(txn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(next) => current = next,
            None => return Ok(Some(current)),
        }
    }
    Ok(None)
}
