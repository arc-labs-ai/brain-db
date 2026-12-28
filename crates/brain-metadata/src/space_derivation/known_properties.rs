//! The single-valued properties a space records for the referents a memory
//! names, offered to the memory's composition so an update lands in the cell
//! of the fact it updates.
//!
//! The memory's declared actors (its creator, audience and participants)
//! hold cells too, offered under the names the source declares for them.
//!
//! A referent is named when a run of at most [`MAX_KNOWN_NAME_WORDS`] words of
//! the memory is the name or alias of a live entity of the space, the same
//! exact match admission binds known names by. Each such entity contributes the
//! current claims of its single-valued properties: the open, write-coined
//! stateful predicates a stated property is filed under. A cell offers the
//! value its current affirming claim holds — a value's text, or an entity
//! value's recorded name and kind — and the name the space records for the
//! holder; a cell whose current claim only denies a value offers no value.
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
//! - Chat "Priya moved to Amsterdam" → `Priya (Priya Raman) · place of residence · Berlin (place)`.

use brain_core::nodes::{
    KnownEntities, KnownEntity, KnownProperties, KnownProperty, KnownRelation, KnownRelations,
    StatementObject, StatementValue,
};
use brain_core::{EntityId, EntityTypeId, MemoryId};
use redb::{ReadTransaction, ReadableTable};

use super::admission_bind::{word_spans, MAX_KNOWN_NAME_WORDS};
use super::name_fold::{folded_words, FoldedName};
use crate::entity::ops::{
    entity_get, entity_identity_get, entity_lookup_by_alias, entity_lookup_by_name_tag,
    entity_rendered_name, normalize_name, EntityOpError,
};
use crate::entity::trigram::{bounded_candidates, extract_trigrams, TrigramBounds, TrigramOpError};
use crate::statement::StatementOpError;
use crate::tables::entity_mention::{
    mentions_of_memory_bounds, EntityKeys, EntityMentionRanking, ENTITY_MENTIONS_BY_MEMORY_TABLE,
};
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

/// The known properties of the memory's declared actors (`actors`, their
/// names as the source declares them: the speaker of "my personal best is
/// 25:50" holds the cell though no word of the memory names them), then of
/// the space entities `text` names, in the order the memory first names their
/// holders, bounded by [`KnownProperties::MAX`]. `entity_types` are the types
/// a name is looked up under.
///
/// # Errors
/// Storage and key errors from the snapshot.
pub fn known_properties(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
    actors: &[&str],
) -> Result<KnownProperties, KnownPropertiesError> {
    let holders = memory_holders(txn, keys, scope, entity_types, text, actors)?;
    if holders.is_empty() {
        return Ok(KnownProperties::default());
    }
    let by_cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let predicates = txn.open_table(PREDICATES_TABLE)?;
    let rows = txn.open_statement_rows()?;
    let mut known: Vec<KnownProperty> = Vec::new();
    for (holder, spelling, word) in holders {
        let holder_name = entity_rendered_name(txn, keys, holder)?
            .map(|name| name.canonical_name)
            .unwrap_or_default();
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
        let mut denied: Vec<KnownProperty> = Vec::new();
        for entry in by_cell.range(low..=high)?.take(MAX_KNOWN_ROWS_PER_HOLDER) {
            if known.len() >= KnownProperties::MAX {
                break;
            }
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
            let Some(cell) = KnownProperty::new(&spelling, &definition.description, None) else {
                continue;
            };
            let cell = cell
                .with_holder_name(&holder_name)
                .with_holder_name(word.as_deref().unwrap_or_default());
            let offered = |cells: &[KnownProperty]| {
                cells.iter().any(|known| {
                    known.holder() == cell.holder() && known.property() == cell.property()
                })
            };
            if offered(&known) {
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
            if statement.polarity.is_denied() {
                if !offered(&denied) {
                    denied.push(cell);
                }
                continue;
            }
            known.push(held_value(txn, keys, scope, cell, &statement.object)?);
        }
        denied.retain(|cell| {
            !known
                .iter()
                .any(|held| held.holder() == cell.holder() && held.property() == cell.property())
        });
        known.append(&mut denied);
    }
    Ok(KnownProperties::new(known))
}

/// The memory's declared actors, then the space entities `text` names, in
/// the order the memory first names them, at most [`MAX_KNOWN_HOLDERS`].
fn memory_holders(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
    actors: &[&str],
) -> Result<Vec<NamedHolder>, KnownPropertiesError> {
    let mut holders: Vec<NamedHolder> = Vec::new();
    for &actor in actors {
        if holders.len() >= MAX_KNOWN_HOLDERS {
            break;
        }
        if let Some(entity) = live_entity_named(txn, keys, scope, entity_types, actor)? {
            if !holders.iter().any(|(known, _, _)| *known == entity) {
                holders.push((entity, actor.to_owned(), None));
            }
        }
    }
    for (entity, spelling, word) in named_holders(txn, keys, scope, entity_types, text)? {
        if holders.len() >= MAX_KNOWN_HOLDERS {
            break;
        }
        if !holders.iter().any(|(known, _, _)| *known == entity) {
            holders.push((entity, spelling, word));
        }
    }
    Ok(holders)
}

/// Cell-index rows read per holder for its relations.
pub const MAX_KNOWN_RELATION_ROWS_PER_HOLDER: usize = 2_048;

/// The open relations the space's claims already use with the memory's
/// declared actors or the entities `text` names as their subject, most used
/// first, bounded by [`KnownRelations::MAX`]: the senses an open assertion
/// was filed under, each offered by the base form its name records and the
/// definition its row records. Declared predicates, system predicates and
/// the predicates stated properties are filed under are not offered: the
/// schema and the known properties offer those.
///
/// - Chat, Leah has said "I'm allergic to most reptiles" → `allergy trigger ·
///   substance or animal that causes an allergic reaction`.
/// - Ticket log naming build 41, which "is blocked by the cert rotation" →
///   `block · prevent from proceeding`.
///
/// # Errors
/// Storage and key errors from the snapshot.
pub fn known_relations(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
    actors: &[&str],
) -> Result<KnownRelations, KnownPropertiesError> {
    let holders = memory_holders(txn, keys, scope, entity_types, text, actors)?;
    if holders.is_empty() {
        return Ok(KnownRelations::default());
    }
    let by_cell = txn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let predicates = txn.open_table(PREDICATES_TABLE)?;
    // (predicate, uses, first offer position): uses rank the offer; ties keep
    // the order the holders and their cells were read in.
    let mut uses: Vec<(u32, usize, usize)> = Vec::new();
    let mut at: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (holder, _, _) in holders {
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
        for entry in by_cell
            .range(low..=high)?
            .take(MAX_KNOWN_RELATION_ROWS_PER_HOLDER)
        {
            let (key, _) = entry?;
            let (_, _, _, predicate, _, _) = key.value();
            match at.get(&predicate) {
                Some(&index) => uses[index].1 += 1,
                None => {
                    at.insert(predicate, uses.len());
                    uses.push((predicate, 1, uses.len()));
                }
            }
        }
    }
    uses.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
    let mut offered: Vec<KnownRelation> = Vec::new();
    for (predicate, _, _) in uses {
        if offered.len() >= KnownRelations::MAX {
            break;
        }
        let Some(row) = predicates.get(&predicate)?.map(|row| row.value()) else {
            continue;
        };
        if row.is_stateful
            || row.origin().is_schema_declared()
            || row.namespace != crate::system_schema::SYSTEM_SCHEMA_NAMESPACE
        {
            continue;
        }
        let surface = crate::schema::predicate::predicate_surface(&row.name);
        if surface == row.name {
            continue;
        }
        if let Some(relation) = KnownRelation::new(&surface.replace('_', " "), &row.description) {
            offered.push(relation);
        }
    }
    Ok(KnownRelations::new(offered))
}

/// Entities read as trigram candidates of a memory's words and compared to
/// its words under the case and number fold; later candidates are not read.
pub const MAX_KNOWN_FOLD_CANDIDATES: usize = 64;

/// Mention-index rows read per earlier turn of the session.
pub const MAX_KNOWN_TURN_MENTIONS: usize = 64;

/// Rows of the space's mention ranking read to fill the offer with its most
/// mentioned entities; later rows are not read.
pub const MAX_KNOWN_RANKED: usize = 2 * KnownEntities::MAX;

/// The space entities offered to a memory's composition, bounded by
/// [`KnownEntities::MAX`]: first those `text` or its session's `preceding`
/// turns mention, in the order they are first mentioned, then those the
/// `earlier` memories of the session cite, the most-citing memories first and
/// then the most mentioned in the space, then the live entities most
/// mentioned across the space, from at most [`MAX_KNOWN_RANKED`] rows of its
/// mention ranking. Each is offered once, by its recorded name, its kind and
/// at most [`KnownEntity::MAX_ALSO_CALLED`] other recorded names; an entity
/// with no recorded name is not offered.
///
/// A text mentions an entity when a run of at most [`MAX_KNOWN_NAME_WORDS`] of
/// its words is the entity's name or an alias under the case fold, or when the
/// entity's name or an alias occurs among its words under the case and number
/// fold ([`FoldedName`]): "the turtles" mentions the `turtle` thing. Fold
/// candidates are the bounded trigram candidates of the texts' distinct
/// folded words of three or more characters.
///
/// - Chat "Jo said the turtles are fine" → `Joanna Reyes` (person, also `Jo`),
///   `turtle` (thing).
/// - Ops note "both failing builds are green" → `failing build` (thing).
///
/// # Errors
/// Storage and key errors from the snapshot.
pub fn known_entities(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
    preceding: &[&str],
    earlier: &[MemoryId],
) -> Result<KnownEntities, KnownPropertiesError> {
    let mut offered: Vec<EntityId> = Vec::new();
    let mut budget = MAX_KNOWN_SCAN_WORDS;
    let texts: Vec<&str> = std::iter::once(text)
        .chain(preceding.iter().copied())
        .collect();
    let mut folded_texts: Vec<Vec<String>> = Vec::with_capacity(texts.len());
    for &said in &texts {
        if budget == 0 {
            break;
        }
        let words = word_spans(said);
        let scanned = &words[..words.len().min(budget)];
        budget -= scanned.len();
        let end = scanned.last().map_or(0, |&(_, end)| end);
        folded_texts.push(folded_words(&said[..end]));
        let mut first = 0;
        while first < scanned.len() && offered.len() < KnownEntities::MAX {
            let longest = scanned.len().min(first + MAX_KNOWN_NAME_WORDS);
            let mut matched = None;
            for last in (first..longest).rev() {
                let spelling = &said[scanned[first].0..scanned[last].1];
                if let Some(entity) = live_entity_called(txn, keys, scope, entity_types, spelling)?
                {
                    matched = Some((entity, last));
                    break;
                }
            }
            match matched {
                Some((entity, last)) => {
                    if !offered.contains(&entity) {
                        offered.push(entity);
                    }
                    first = last + 1;
                }
                None => first += 1,
            }
        }
    }
    let mut probed: Vec<&str> = Vec::new();
    let mut read = 0;
    'probe: for word in folded_texts.iter().flatten() {
        if offered.len() >= KnownEntities::MAX || probed.len() >= MAX_DISTINCT_WORD_PROBES {
            break;
        }
        // A word shorter than a trigram window has no inflected form to fold.
        if word.chars().count() < 3 || probed.contains(&word.as_str()) {
            continue;
        }
        probed.push(word);
        let trigrams = extract_trigrams(word).len();
        if trigrams == 0 {
            continue;
        }
        let bounds = TrigramBounds::new(trigrams, DISTINCT_WORD_POSTINGS, 16);
        for &entity_type in entity_types {
            let candidates = bounded_candidates(txn, scope, entity_type, word, bounds)?;
            for &(id, _) in candidates.candidates() {
                if read >= MAX_KNOWN_FOLD_CANDIDATES {
                    break 'probe;
                }
                let Some(live) = survivor(txn, scope, id)? else {
                    continue;
                };
                if offered.contains(&live) {
                    continue;
                }
                read += 1;
                let Some(entity) = entity_get(txn, keys, live)? else {
                    continue;
                };
                let mentioned = entity
                    .canonical_name
                    .iter()
                    .chain(&entity.aliases)
                    .filter_map(|name| FoldedName::of(name))
                    .any(|name| folded_texts.iter().any(|words| name.occurs_in(words)));
                if mentioned {
                    offered.push(live);
                }
            }
        }
    }
    let mut known: Vec<KnownEntity> = Vec::with_capacity(KnownEntities::MAX);
    for &entity in &offered {
        if let Some(offer) = known_entity(txn, keys, entity)? {
            known.push(offer.0);
        }
    }
    if known.len() < KnownEntities::MAX {
        let mentions = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        // (entity, citing memories, first position)
        let mut cited: Vec<(EntityId, usize, usize)> = Vec::new();
        for &memory in earlier {
            let (low, high) = mentions_of_memory_bounds(scope, memory);
            let mut this_memory: Vec<EntityId> = Vec::new();
            for entry in mentions.range(low..=high)?.take(MAX_KNOWN_TURN_MENTIONS) {
                let Some(live) = survivor(txn, scope, EntityId::from_bytes(entry?.0.value().3))?
                else {
                    continue;
                };
                if offered.contains(&live) || this_memory.contains(&live) {
                    continue;
                }
                this_memory.push(live);
                match cited.iter_mut().find(|(known, _, _)| *known == live) {
                    Some(row) => row.1 += 1,
                    None => {
                        let at = cited.len();
                        cited.push((live, 1, at));
                    }
                }
            }
        }
        cited.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
        cited.truncate(KnownEntities::MAX - known.len());
        let mut fill: Vec<(KnownEntity, usize, u32, usize)> = Vec::with_capacity(cited.len());
        for (entity, citing, at) in cited {
            offered.push(entity);
            if let Some((offer, mentions)) = known_entity(txn, keys, entity)? {
                fill.push((offer, citing, mentions, at));
            }
        }
        fill.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.3.cmp(&b.3)));
        known.extend(fill.into_iter().map(|(offer, _, _, _)| offer));
    }
    if known.len() < KnownEntities::MAX {
        let ranking = EntityMentionRanking::open(txn, scope)?;
        for (id, _) in ranking.most_mentioned(MAX_KNOWN_RANKED)? {
            if known.len() >= KnownEntities::MAX {
                break;
            }
            let Some(live) = survivor(txn, scope, id)? else {
                continue;
            };
            if offered.contains(&live) {
                continue;
            }
            offered.push(live);
            if let Some((offer, _)) = known_entity(txn, keys, live)? {
                known.push(offer);
            }
        }
    }
    Ok(KnownEntities::new(known))
}

/// The offer of the live entity `id`: its recorded name, kind and other
/// names, with how many memories mention it; `None` for an unnamed entity.
fn known_entity(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<(KnownEntity, u32)>, KnownPropertiesError> {
    let Some(entity) = entity_get(txn, keys, id)? else {
        return Ok(None);
    };
    let Some(name) = entity.canonical_name else {
        return Ok(None);
    };
    let kind = entity
        .kind
        .as_ref()
        .map_or("", brain_core::EntityKind::as_str)
        .to_owned();
    let also_called = entity
        .aliases
        .into_iter()
        .take(KnownEntity::MAX_ALSO_CALLED * 2)
        .map(String::into_boxed_str)
        .collect();
    Ok(Some((
        KnownEntity::new(name, kind, also_called),
        entity.mention_count,
    )))
}

/// The one live entity of `scope` that `spelling` names, as its name or as an
/// alias, under any of `entity_types`; `None` when none does or several do.
fn live_entity_called(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    spelling: &str,
) -> Result<Option<EntityId>, KnownPropertiesError> {
    if let Some(entity) = live_entity_named(txn, keys, scope, entity_types, spelling)? {
        return Ok(Some(entity));
    }
    let mut found = None;
    for &entity_type in entity_types {
        for id in entity_lookup_by_alias(txn, keys, scope, entity_type, spelling)? {
            let Some(live) = survivor(txn, scope, id)? else {
                continue;
            };
            if found.is_some_and(|other| other != live) {
                return Ok(None);
            }
            found = Some(live);
        }
    }
    Ok(found)
}

/// `cell` with the value its current affirming claim states: a value's
/// text, or the recorded name and kind of an entity value. An entity value
/// that is merged follows its survivor; one with no live name, and any other
/// object, leaves the value unstated.
fn held_value(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    cell: KnownProperty,
    object: &StatementObject,
) -> Result<KnownProperty, KnownPropertiesError> {
    let text = match object {
        StatementObject::Value(StatementValue::Text(text)) => text.clone(),
        StatementObject::Value(StatementValue::Integer(value)) => value.to_string(),
        StatementObject::Value(StatementValue::Float(value)) => value.to_string(),
        StatementObject::Value(StatementValue::Time(time)) => time.to_string(),
        StatementObject::Entity(entity) => {
            let Some(live) = survivor(txn, scope, *entity)? else {
                return Ok(cell);
            };
            let Some(name) = entity_rendered_name(txn, keys, live)? else {
                return Ok(cell);
            };
            let kind = entity_identity_get(txn, live)?.and_then(|row| row.kind());
            return Ok(cell.with_entity_value(&name.canonical_name, kind));
        }
        _ => return Ok(cell),
    };
    Ok(cell.with_value(&text))
}

/// An entity whose cells a memory is offered: the spelling its cells are
/// offered under, and the memory's word that named it when that word is only
/// part of its name ("Priya" for `Priya Raman`).
type NamedHolder = (EntityId, String, Option<String>);

/// The live entities named by runs of `text`'s words, each with the spelling
/// that named it first, longest run first at each word.
fn named_holders(
    txn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_types: &[EntityTypeId],
    text: &str,
) -> Result<Vec<NamedHolder>, KnownPropertiesError> {
    let words = word_spans(text);
    let words = &words[..words.len().min(MAX_KNOWN_SCAN_WORDS)];
    let mut holders: Vec<NamedHolder> = Vec::new();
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
                if !holders.iter().any(|(known, _, _)| *known == entity) {
                    holders.push((entity, spelling.to_owned(), None));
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
        if let Some((entity, name)) = distinct_word_holder(txn, keys, scope, entity_types, &word)? {
            if !holders.iter().any(|(known, _, _)| *known == entity) {
                holders.push((entity, name, Some(word.clone())));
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
