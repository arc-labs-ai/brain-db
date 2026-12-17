//! What a derived memory may say about the claims its sources made.
//!
//! A `Consolidated` memory restates the memories it derives from. Each claim
//! it projects is a restatement of one of its sources' claims or nothing:
//! - a statement whose subject, predicate, kind, polarity and value match a
//!   statement its sources projected becomes evidence for that statement,
//!   which keeps its own value, validity and standing in its cell;
//! - a statement that matches none is not projected, so a derived memory
//!   never supersedes or contests a value; supersession is decided among the
//!   source claims alone;
//! - a relation is projected only when a current relation its sources
//!   projected joins the same endpoints under the same type and
//!   qualification; it then joins that relation as one more contributor and
//!   holds over its validity. Any other relation is not projected.
//!
//! Two values match when they are equal, or when both are text whose
//! letters and digits read the same in the same order, whatever the
//! punctuation, symbols, spacing or letter case between them ("37.5 °C" and
//! "37.5 C", "$48,000 per year" and "48,000 per year").

use brain_core::{
    EdgeKind, EdgeKindRef, EntityId, MemoryId, MemoryKind, NodeRef, Relation, Statement,
    StatementId, StatementObject, StatementValue,
};
use redb::ReadableTable;

use super::SpaceDerivationError;
use crate::space_assertion::AssertionProjection;
use crate::space_link::MAX_CONSOLIDATION_SOURCES;
use crate::statement::StatementOpError;
use crate::tables::edge::{range_bounds, EdgeKey, EdgeOpError, EDGES_TABLE};
use crate::tables::memory::MemoryMetadata;
use crate::tables::relation::{relation_from_metadata, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{statement_from_metadata, OpenStatementRows};
use crate::StatementWriteTransaction;

/// The live statements and current relations a derived memory's sources
/// projected.
pub struct SourceClaims {
    statements: Vec<SourceStatement>,
    relations: Vec<Relation>,
}

struct SourceStatement {
    statement: Statement,
    current: bool,
    value: ValueKey,
}

impl SourceClaims {
    /// The claims of the memories `memory` derives from, or `None` when it
    /// is not a derived memory. Reads at most [`MAX_CONSOLIDATION_SOURCES`]
    /// sources, each bounded by its own assertion set.
    pub fn load(
        txn: &StatementWriteTransaction,
        scope: RowScope,
        memory: MemoryId,
        row: &MemoryMetadata,
    ) -> Result<Option<Self>, SpaceDerivationError> {
        if row.kind() != Ok(MemoryKind::Consolidated) {
            return Ok(None);
        }
        let mut claims = Self {
            statements: Vec::new(),
            relations: Vec::new(),
        };
        let statements = txn.open_statement_rows()?;
        let relations = txn.open_table(RELATION_METADATA_TABLE)?;
        for source in sources(txn, memory)? {
            for claim in AssertionProjection::claims_of(txn, source)? {
                match claim {
                    AssertionProjection::Statement(id) => {
                        let Some(row) = statements.get(&id.to_bytes())?.map(|row| row.value())
                        else {
                            continue;
                        };
                        if row.scope() != scope || row.is_tombstoned() {
                            continue;
                        }
                        let statement =
                            statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?;
                        if claims.statements.iter().any(|s| s.statement.id == id) {
                            continue;
                        }
                        claims.statements.push(SourceStatement {
                            value: ValueKey::of(&statement.object),
                            current: row.is_current(),
                            statement,
                        });
                    }
                    AssertionProjection::Relation(id) => {
                        let Some(row) = relations.get(&id.to_bytes())?.map(|row| row.value())
                        else {
                            continue;
                        };
                        if row.scope() != scope
                            || row.is_tombstoned()
                            || !row.is_current()
                            || claims.relations.iter().any(|r| r.id == id)
                        {
                            continue;
                        }
                        claims.relations.push(relation_from_metadata(id, &row));
                    }
                    AssertionProjection::Occurrence(_) | AssertionProjection::Document(_) => {}
                }
            }
        }
        Ok(Some(claims))
    }

    /// The entities the sources' statements and relations bind: every
    /// statement subject and entity object, every relation endpoint. A
    /// derived memory refers to these and to no other entity.
    pub fn entities(&self) -> std::collections::HashSet<EntityId> {
        let mut bound = std::collections::HashSet::new();
        for source in &self.statements {
            if let brain_core::SubjectRef::Entity(subject) = source.statement.subject {
                bound.insert(subject);
            }
            if let StatementObject::Entity(object) = source.statement.object {
                bound.insert(object);
            }
        }
        for relation in &self.relations {
            bound.insert(relation.from_entity);
            bound.insert(relation.to_entity);
        }
        bound
    }

    /// The source statement `statement` restates: the current one when one
    /// matches, else the one whose validity starts latest. `None` when it
    /// restates no source statement.
    pub fn restated(&self, statement: &Statement) -> Option<StatementId> {
        let value = ValueKey::of(&statement.object);
        self.statements
            .iter()
            .filter(|source| {
                let s = &source.statement;
                s.subject == statement.subject
                    && s.predicate == statement.predicate
                    && s.kind == statement.kind
                    && s.polarity == statement.polarity
                    && source.value == value
            })
            .max_by_key(|source| {
                (
                    source.current,
                    source.statement.valid_from_unix_nanos,
                    source.statement.id,
                )
            })
            .map(|source| source.statement.id)
    }

    /// Whether `relation` restates a current source relation.
    pub fn restates(&self, relation: &Relation) -> bool {
        self.relations.iter().any(|source| {
            source.relation_type == relation.relation_type
                && source.polarity == relation.polarity
                && source.modality == relation.modality
                && joins(source, relation.from_entity, relation.to_entity)
        })
    }
}

/// Whether `source` joins `from` to `to`, in either order when it is
/// symmetric.
fn joins(source: &Relation, from: EntityId, to: EntityId) -> bool {
    (source.from_entity, source.to_entity) == (from, to)
        || (source.is_symmetric && (source.from_entity, source.to_entity) == (to, from))
}

/// The memories `memory` derives from, by its `DerivedFrom` edges.
fn sources(
    txn: &StatementWriteTransaction,
    memory: MemoryId,
) -> Result<Vec<MemoryId>, SpaceDerivationError> {
    let anchor = NodeRef::Memory(memory);
    let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(EdgeKind::DerivedFrom)));
    let edges = txn.open_table(EDGES_TABLE)?;
    let mut sources = Vec::new();
    for entry in edges
        .range(lo.as_slice()..=hi.as_slice())?
        .take(MAX_CONSOLIDATION_SOURCES)
    {
        let (key, _) = entry?;
        let key = EdgeKey::decode(key.value()).map_err(EdgeOpError::from)?;
        if let (true, NodeRef::Memory(source)) = (key.from == anchor, key.to) {
            sources.push(source);
        }
    }
    Ok(sources)
}

/// The identity a value is matched by.
#[derive(PartialEq, Eq)]
enum ValueKey {
    /// A text value's letters and digits, lowercased, one space between runs.
    Words(String),
    Exact(StatementObject),
}

impl ValueKey {
    fn of(object: &StatementObject) -> Self {
        match object {
            StatementObject::Value(StatementValue::Text(text)) => Self::Words(words(text)),
            other => Self::Exact(other.clone()),
        }
    }
}

fn words(text: &str) -> String {
    let mut key = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            key.extend(ch.to_lowercase());
        } else if !key.is_empty() && !key.ends_with(' ') {
            key.push(' ');
        }
    }
    if key.ends_with(' ') {
        key.pop();
    }
    key
}

#[cfg(test)]
mod tests {
    use super::words;

    #[test]
    fn text_values_match_by_their_letters_and_digits_in_order() {
        for (a, b) in [
            ("37.5 °C", "37.5 C"),
            ("$48,000 per year", "48,000 per year"),
            ("150/95", "150 / 95"),
            ("Pune", "pune"),
            ("३७.५ डिग्री", "३७.५  डिग्री"),
        ] {
            assert_eq!(words(a), words(b), "{a} / {b}");
        }
        for (a, b) in [
            ("37.5 C", "375 C"),
            ("36.1 C", "37.5 C"),
            ("150/95", "130/85"),
        ] {
            assert_ne!(words(a), words(b), "{a} / {b}");
        }
    }
}
