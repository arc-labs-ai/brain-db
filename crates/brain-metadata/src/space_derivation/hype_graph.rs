//! The answered-question graph of one exact-space generation.
//!
//! Each stored question asks about the in-space entities its text names
//! (`question —asks_about→ entity`) and is answered by its source memory
//! (`question —answered_by→ memory`). The edges live in two tables: the
//! forward table, keyed by source so a source's edges are replaced and erased
//! with its questions, and the inverted index entity → (source, question) that
//! recall reads from a cue's entities. An entity indexes at most
//! [`MAX_QUESTIONS_PER_ENTITY`] questions; a question past that bound keeps its
//! documents and vector but is not reachable from that entity.
//!
//! The graph is internal: question nodes never appear in the public relation
//! or edge model, so graph reads and traversals answer only entities,
//! memories and their declared relations.

use brain_core::nodes::{Citation, Value};
use brain_core::{EntityId, MemoryId, StatementId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::{SpaceDerivationError, SpaceDerivationInvalid};
use crate::assertion_ports::PreparedAssertionSet;
use crate::space_assertion::fillers;
use crate::tables::scope::RowScope;

/// The most entities one question asks about.
pub const MAX_QUESTION_ENTITIES: usize = 8;
/// The most questions one entity indexes.
pub const MAX_QUESTIONS_PER_ENTITY: u32 = 1024;

/// `(namespace, space, source, question, entity)`.
type AsksAboutKey = (u32, [u8; 16], [u8; 16], [u8; 16], [u8; 16]);
/// `(namespace, space, entity, source, question)`.
type PostingKey = (u32, [u8; 16], [u8; 16], [u8; 16], [u8; 16]);
type CountKey = (u32, [u8; 16], [u8; 16]);

const ASKS_ABOUT: TableDefinition<AsksAboutKey, ()> =
    TableDefinition::new("__space_hype_question_entities");
const ENTITY_QUESTIONS: TableDefinition<PostingKey, ()> =
    TableDefinition::new("__space_hype_entity_questions");
const ENTITY_QUESTION_COUNTS: TableDefinition<CountKey, u32> =
    TableDefinition::new("__space_hype_entity_question_counts");

/// Checks a question's entities: at most [`MAX_QUESTION_ENTITIES`], distinct.
pub fn check_question_entities(entities: &[EntityId]) -> Result<(), SpaceDerivationInvalid> {
    if entities.len() > MAX_QUESTION_ENTITIES {
        return Err(SpaceDerivationInvalid::TooMany {
            what: "entities of an answered question",
            limit: MAX_QUESTION_ENTITIES,
        });
    }
    for (index, entity) in entities.iter().enumerate() {
        if entities[..index].contains(entity) {
            return Err(SpaceDerivationInvalid::DuplicateId);
        }
    }
    Ok(())
}

/// The entity mentions an assertion set cites in `text`, each with the entity
/// it resolved to, including entities the set itself creates.
pub fn cited_entity_names<'t>(
    set: &PreparedAssertionSet,
    text: &'t str,
) -> Vec<(&'t str, EntityId)> {
    let mut names = Vec::new();
    for row in set.rows().rows() {
        for (_, filler) in fillers(row.assertion()) {
            let (Value::Entity { id, .. }, Citation::Span(span)) = (&filler.value, filler.citation)
            else {
                continue;
            };
            if let Ok(name) = span.slice(text) {
                if !names.contains(&(name, *id)) {
                    names.push((name, *id));
                }
            }
        }
    }
    names
}

/// Links a stored question of `source` to the entities it asks about.
pub fn link_question(
    txn: &WriteTransaction,
    scope: RowScope,
    source: MemoryId,
    question: StatementId,
    entities: &[EntityId],
) -> Result<(), SpaceDerivationError> {
    if entities.is_empty() {
        return Ok(());
    }
    let mut asks_about = txn.open_table(ASKS_ABOUT)?;
    let mut postings = txn.open_table(ENTITY_QUESTIONS)?;
    let mut counts = txn.open_table(ENTITY_QUESTION_COUNTS)?;
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let (source, question) = (source.to_be_bytes(), question.to_bytes());
    for entity in entities {
        let entity = entity.to_bytes();
        let count = counts
            .get((ns, space, entity))?
            .map_or(0, |count| count.value());
        if count >= MAX_QUESTIONS_PER_ENTITY {
            continue;
        }
        if postings
            .insert((ns, space, entity, source, question), ())?
            .is_none()
        {
            counts.insert((ns, space, entity), count + 1)?;
        }
        asks_about.insert((ns, space, source, question, entity), ())?;
    }
    Ok(())
}

/// Removes every edge and posting of the source's questions.
pub fn unlink_source(
    txn: &WriteTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<(), SpaceDerivationError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let source = source.to_be_bytes();
    let mut asks_about = txn.open_table(ASKS_ABOUT)?;
    let mut postings = txn.open_table(ENTITY_QUESTIONS)?;
    let mut counts = txn.open_table(ENTITY_QUESTION_COUNTS)?;
    let range =
        (ns, space, source, [0; 16], [0; 16])..=(ns, space, source, [u8::MAX; 16], [u8::MAX; 16]);
    for edge in asks_about.extract_if(range, |_, _| true)? {
        let (_, _, _, question, entity) = edge?.0.value();
        if postings
            .remove((ns, space, entity, source, question))?
            .is_none()
        {
            continue;
        }
        let count = counts
            .get((ns, space, entity))?
            .map_or(0, |count| count.value());
        if count <= 1 {
            counts.remove((ns, space, entity))?;
        } else {
            counts.insert((ns, space, entity), count - 1)?;
        }
    }
    Ok(())
}

/// One question an entity is asked about in, and the memory that answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuestionPosting {
    pub source: MemoryId,
    pub question: StatementId,
}

/// At most `limit` questions that ask about `entity`, in key order.
pub fn entity_questions(
    txn: &ReadTransaction,
    scope: RowScope,
    entity: EntityId,
    limit: usize,
) -> Result<Vec<QuestionPosting>, SpaceDerivationError> {
    let postings = match txn.open_table(ENTITY_QUESTIONS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let (ns, space, entity) = (scope.namespace_id, scope.space_id_bytes, entity.to_bytes());
    let range =
        (ns, space, entity, [0; 16], [0; 16])..=(ns, space, entity, [u8::MAX; 16], [u8::MAX; 16]);
    let mut found = Vec::new();
    for posting in postings.range(range)?.take(limit) {
        let (_, _, _, source, question) = posting?.0.value();
        found.push(QuestionPosting {
            source: MemoryId::from_be_bytes(source),
            question: StatementId::from_bytes(question),
        });
    }
    Ok(found)
}

/// The entities each stored question of `source` asks about, by question.
pub fn source_question_entities(
    txn: &ReadTransaction,
    scope: RowScope,
    source: MemoryId,
) -> Result<Vec<(StatementId, EntityId)>, SpaceDerivationError> {
    let edges = match txn.open_table(ASKS_ABOUT) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let (ns, space, source) = (
        scope.namespace_id,
        scope.space_id_bytes,
        source.to_be_bytes(),
    );
    let range =
        (ns, space, source, [0; 16], [0; 16])..=(ns, space, source, [u8::MAX; 16], [u8::MAX; 16]);
    let mut found = Vec::new();
    for edge in edges.range(range)? {
        let (_, _, _, question, entity) = edge?.0.value();
        found.push((
            StatementId::from_bytes(question),
            EntityId::from_bytes(entity),
        ));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetadataDb;

    fn scope(space: u8) -> RowScope {
        RowScope::from_bytes(7, [space; 16])
    }

    fn question(byte: u8) -> StatementId {
        StatementId::from_bytes([byte; 16])
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn postings(db: &MetadataDb, scope: RowScope, entity: EntityId) -> Vec<QuestionPosting> {
        let txn = db.read_txn().unwrap();
        entity_questions(&txn, scope, entity, usize::MAX).unwrap()
    }

    #[test]
    fn an_entity_indexes_at_most_its_bound_and_unlinking_frees_room() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("generation.redb")).unwrap();
        let shared = entity(0xE1);
        let txn = db.write_txn().unwrap();
        for index in 0..=MAX_QUESTIONS_PER_ENTITY {
            let source = MemoryId::from_raw(u128::from(index) + 1);
            link_question(&txn, scope(1), source, question(1), &[shared]).unwrap();
        }
        txn.commit().unwrap();
        assert_eq!(
            postings(&db, scope(1), shared).len(),
            MAX_QUESTIONS_PER_ENTITY as usize
        );

        let first = MemoryId::from_raw(1);
        let txn = db.write_txn().unwrap();
        unlink_source(&txn, scope(1), first).unwrap();
        let late = MemoryId::from_raw(u128::from(MAX_QUESTIONS_PER_ENTITY) + 5);
        link_question(&txn, scope(1), late, question(2), &[shared]).unwrap();
        txn.commit().unwrap();
        let found = postings(&db, scope(1), shared);
        assert_eq!(found.len(), MAX_QUESTIONS_PER_ENTITY as usize);
        assert!(found.iter().all(|posting| posting.source != first));
        assert!(found.contains(&QuestionPosting {
            source: late,
            question: question(2),
        }));
    }

    #[test]
    fn unlinking_a_source_removes_its_edges_and_postings_only_in_its_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("generation.redb")).unwrap();
        let (source, other) = (MemoryId::from_raw(11), MemoryId::from_raw(12));
        let txn = db.write_txn().unwrap();
        link_question(&txn, scope(1), source, question(1), &[entity(1), entity(2)]).unwrap();
        link_question(&txn, scope(1), other, question(2), &[entity(1)]).unwrap();
        link_question(&txn, scope(2), source, question(1), &[entity(1)]).unwrap();
        unlink_source(&txn, scope(1), source).unwrap();
        txn.commit().unwrap();

        let txn = db.read_txn().unwrap();
        assert!(source_question_entities(&txn, scope(1), source)
            .unwrap()
            .is_empty());
        assert_eq!(
            source_question_entities(&txn, scope(2), source).unwrap(),
            vec![(question(1), entity(1))]
        );
        drop(txn);
        assert_eq!(
            postings(&db, scope(1), entity(1)),
            vec![QuestionPosting {
                source: other,
                question: question(2),
            }]
        );
        assert!(postings(&db, scope(1), entity(2)).is_empty());
        assert_eq!(postings(&db, scope(2), entity(1)).len(), 1);
    }

    #[test]
    fn a_question_asks_about_a_bounded_set_of_distinct_entities() {
        let many: Vec<_> = (0..=MAX_QUESTION_ENTITIES as u8).map(entity).collect();
        assert!(check_question_entities(&many).is_err());
        assert!(check_question_entities(&[entity(1), entity(1)]).is_err());
        assert!(check_question_entities(&many[..MAX_QUESTION_ENTITIES]).is_ok());
    }
}
