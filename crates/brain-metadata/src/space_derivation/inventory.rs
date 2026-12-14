//! Exact recall vocabulary in a pinned generation.

use std::collections::BTreeSet;

use brain_core::{
    EntityId, EntityTypeId, MemoryId, PredicateId, RelationTypeId, SessionId, SubjectId,
};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, TableDefinition};

use crate::entity::ops::{fold_name, normalize_name, strip_leading_determiner, EntityOpError};
use crate::entity::subject_names::{subject_name_tag_normalized, SubjectNames};
use crate::space_schema::{read_space_schema, SpaceSchemaError};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::namespace::NAMESPACES_TABLE;
use crate::tables::predicate::{PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE};
use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
use crate::tables::scope::{RowScope, TypeScope, SPACE_BASE};

use super::{
    citations_for_mention_bounds, mentions_of_entity_bounds, EntityKeys, EntityMentionRow,
    MentionCitationKey, MentionCitationRow, MentionKeyError, MentionPayload, MentionStorageError,
    ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};

/// Shared allowance for bounded spans, row lookups, cursor steps, and candidates.
#[derive(Debug)]
pub struct InventoryBudget {
    max_span_bytes: usize,
    probes_left: usize,
    candidates_left: usize,
}

impl InventoryBudget {
    #[must_use]
    pub const fn new(max_span_bytes: usize, probes: usize, candidates: usize) -> Self {
        Self {
            max_span_bytes,
            probes_left: probes,
            candidates_left: candidates,
        }
    }

    #[must_use]
    pub const fn probes_left(&self) -> usize {
        self.probes_left
    }

    #[must_use]
    pub const fn candidates_left(&self) -> usize {
        self.candidates_left
    }

    fn probe(&mut self) -> Result<(), InventoryLookupError> {
        self.probes_left = self
            .probes_left
            .checked_sub(1)
            .ok_or(InventoryLookupError::Exhausted)?;
        Ok(())
    }

    fn next<I: Iterator>(&mut self, rows: &mut I) -> Result<Option<I::Item>, InventoryLookupError> {
        self.probe()?;
        Ok(rows.next())
    }

    fn admit<T: Ord>(&mut self, ids: &mut BTreeSet<T>, id: T) -> Result<(), InventoryLookupError> {
        if ids.contains(&id) {
            return Ok(());
        }
        self.candidates_left = self
            .candidates_left
            .checked_sub(1)
            .ok_or(InventoryLookupError::Exhausted)?;
        ids.insert(id);
        Ok(())
    }
}

/// Exhausted lookups supply no candidate that the planner could treat as unique.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InventoryMatch<T> {
    Unknown,
    Unique(T),
    Ambiguous(Vec<T>),
    Exhausted,
}

/// The registry identity of an exact schema answer label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AnswerTypeCandidate {
    EntityType(EntityTypeId),
    Hierarchy(RelationTypeId),
}

#[derive(Debug, thiserror::Error)]
pub enum InventoryLookupError {
    #[error("recall inventory allowance exhausted")]
    Exhausted,
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Entity(#[from] EntityOpError),
    #[error(transparent)]
    Key(#[from] MentionKeyError),
    #[error(transparent)]
    Mention(#[from] MentionStorageError),
    #[error(transparent)]
    Schema(#[from] SpaceSchemaError),
}

/// A recall inventory borrows the same snapshot, keys, and visibility as the caller.
pub struct ScopedRecallInventory<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    keys: &'a dyn EntityKeys,
    admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
}

impl<'a> ScopedRecallInventory<'a> {
    #[must_use]
    pub fn new(
        txn: &'a ReadTransaction,
        scope: RowScope,
        keys: &'a dyn EntityKeys,
        admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        admits_source: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            txn,
            scope,
            keys,
            admits_mention,
            admits_source,
        }
    }

    pub fn lookup_subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            budget.probe()?;
            let folded = fold_name(span);
            let Some(tag) = subject_name_tag_normalized(self.keys, &folded)? else {
                return Ok(());
            };
            let name = strip_leading_determiner(&folded);
            let names = SubjectNames::open(self.txn)?;
            let mut entries = names.entities(self.scope, tag)?;
            let entities = self.txn.open_table(ENTITIES_TABLE)?;
            let spellings = self.txn.open_table(ENTITY_MENTIONS_TABLE)?;
            let citations = self.txn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
            let memories = self.txn.open_table(MEMORIES_TABLE)?;
            while let Some(entry) = budget.next(&mut entries)? {
                let entity = entry?;
                budget.probe()?;
                let Some(row) = entities.get(entity.to_bytes())?.map(|row| row.value()) else {
                    continue;
                };
                if row.entity_id() != entity
                    || row.scope() != self.scope
                    || row.is_tombstoned()
                    || row.is_orphaned()
                    || row.merged_into().is_some()
                {
                    continue;
                }
                let (lo, hi) = mentions_of_entity_bounds(self.scope, entity);
                budget.probe()?;
                let mut rows = spellings.range(lo..=hi)?;
                while let Some(entry) = budget.next(&mut rows)? {
                    let (key, spelling) = entry?;
                    let spelling = spelling.value();
                    if spelling.key() == key.value()
                        && self.live_spelling(&citations, &memories, &spelling, name, budget)?
                    {
                        budget.admit(matches, entity)?;
                        break;
                    }
                }
            }
            Ok(())
        })
    }

    fn live_spelling(
        &self,
        citations: &ReadOnlyTable<MentionCitationKey, MentionCitationRow>,
        memories: &ReadOnlyTable<[u8; 16], MemoryMetadata>,
        spelling: &EntityMentionRow,
        name: &str,
        budget: &mut InventoryBudget,
    ) -> Result<bool, InventoryLookupError> {
        let (lo, hi) = citations_for_mention_bounds(spelling.key());
        budget.probe()?;
        let mut rows = citations.range(lo..=hi)?;
        while let Some(row) = budget.next(&mut rows)? {
            let (key, citation) = row?;
            let citation = citation.value();
            if citation.key() != key.value()
                || citation.is_archived()
                || !(self.admits_mention)(spelling.subject(), citation.session())
            {
                continue;
            }
            let source = citation.memory_id();
            // Directly authored spellings have no source memory.
            if source != MemoryId::from_raw(0) {
                if source.namespace() != self.scope.namespace() {
                    continue;
                }
                budget.probe()?;
                let Some(memory) = memories.get(source.to_be_bytes())?.map(|row| row.value())
                else {
                    continue;
                };
                if memory.memory_id() != source
                    || memory.namespace() != self.scope.namespace()
                    || memory.space_id() != self.scope.space()
                    || memory.subject() != spelling.subject()
                    || !memory.is_active()
                    || !(self.admits_source)(&memory)
                {
                    continue;
                }
            }
            budget.probe()?;
            let opened =
                self.keys
                    .open_mention(spelling.subject(), &spelling.aad(), spelling.sealed());
            let payload = match opened {
                Ok(payload) => MentionPayload::decode(&payload)?,
                Err(MentionKeyError::NoSubjectKey) => return Ok(false),
                Err(error) => return Err(error.into()),
            };
            if normalize_name(payload.spelling()) != name {
                return Ok(false);
            }
            budget.probe()?;
            let aad = citation.aad(spelling)?;
            match self
                .keys
                .open_mention(spelling.subject(), &aad, citation.sealed_attributes())
            {
                Ok(_) => return Ok(true),
                Err(MentionKeyError::NoSubjectKey) => return Ok(false),
                Err(error) => return Err(error.into()),
            }
        }
        Ok(false)
    }

    pub fn lookup_predicates(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            budget.probe()?;
            let active = read_space_schema(self.txn, self.scope)?;
            let predicates = self.txn.open_table(PREDICATES_TABLE)?;
            self.visit_labels(
                PREDICATES_BY_SCOPE_TABLE,
                span,
                budget,
                |qname, raw, budget| {
                    let system = qname
                        .split_once(':')
                        .is_some_and(|(ns, _)| ns == SYSTEM_SCHEMA_NAMESPACE);
                    let declared = active
                        .as_ref()
                        .is_some_and(|schema| schema.decls().predicate(qname).is_some());
                    if active.is_some() && !system && !declared {
                        return Ok(());
                    }
                    budget.probe()?;
                    if let Some(entry) = predicates.get(raw)? {
                        let row = entry.value();
                        let declared_label = row.origin().is_schema_declared()
                            && qname.split_once(':')
                                == Some((row.namespace.as_str(), row.name.as_str()));
                        if row.id().raw() == raw && (declared || declared_label) {
                            budget.admit(matches, row.id())?;
                        }
                    }
                    Ok(())
                },
            )
        })
    }

    pub fn lookup_answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        lookup(span, budget, |span, budget, matches| {
            budget.probe()?;
            self.lookup_entity_types(span, budget, matches)?;
            let hierarchies = self.txn.open_table(RELATION_TYPES_TABLE)?;
            self.visit_labels(
                RELATION_TYPES_BY_SCOPE_TABLE,
                span,
                budget,
                |qname, raw, budget| {
                    budget.probe()?;
                    if let Some(entry) = hierarchies.get(raw)? {
                        let row = entry.value();
                        if row.id().raw() == raw
                            && row.is_hierarchy()
                            && qname.split_once(':')
                                == Some((row.namespace.as_str(), row.name.as_str()))
                        {
                            budget.admit(matches, AnswerTypeCandidate::Hierarchy(row.id()))?;
                        }
                    }
                    Ok(())
                },
            )
        })
    }

    fn lookup_entity_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
        matches: &mut BTreeSet<AnswerTypeCandidate>,
    ) -> Result<(), InventoryLookupError> {
        let query = schema_label(span);
        let local = match query.split_once(':') {
            Some((ns, local)) if ns == SYSTEM_SCHEMA_NAMESPACE => local,
            Some((_, local)) => {
                budget.probe()?;
                let Some(schema) = read_space_schema(self.txn, self.scope)? else {
                    return Ok(());
                };
                let mut declarations = schema.decls().entity_types();
                loop {
                    let Some(decl) = budget.next(&mut declarations)? else {
                        return Ok(());
                    };
                    if schema_label(decl.as_str()) == query {
                        break local;
                    }
                }
            }
            None => &query,
        };
        let scope = TypeScope::space(self.scope.namespace_id, self.scope.space_id_bytes);
        let index = self.txn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        let types = self.txn.open_table(ENTITY_TYPES_TABLE)?;
        let mut shadowed = BTreeSet::new();
        for (ns, space) in scope.chain() {
            budget.probe()?;
            let mut entries = index.range((ns, space, "")..=(ns, space, "\u{10FFFF}"))?;
            while let Some(entry) = budget.next(&mut entries)? {
                let (key, id) = entry?;
                let (_, _, name) = key.value();
                if schema_label(name) != local || !shadowed.insert(name.to_owned()) {
                    continue;
                }
                budget.probe()?;
                if let Some(row) = types.get(id.value())?.map(|row| row.value()) {
                    if row.id().raw() == id.value() && row.namespace_id == ns && row.name == name {
                        budget.admit(matches, AnswerTypeCandidate::EntityType(row.id()))?;
                    }
                }
            }
        }
        Ok(())
    }

    fn visit_labels(
        &self,
        table: TableDefinition<'static, ([u8; 16], &'static str), u32>,
        span: &str,
        budget: &mut InventoryBudget,
        mut visit: impl FnMut(&str, u32, &mut InventoryBudget) -> Result<(), InventoryLookupError>,
    ) -> Result<(), InventoryLookupError> {
        let query = schema_label(span);
        let qualified = query.contains(':');
        let index = self.txn.open_table(table)?;
        budget.probe()?;
        let owner = self
            .txn
            .open_table(NAMESPACES_TABLE)?
            .get(self.scope.namespace_id)?
            .map(|row| row.value().name);
        let system = format!("{SYSTEM_SCHEMA_NAMESPACE}:");
        let owned = owner
            .as_deref()
            .filter(|name| *name != SYSTEM_SCHEMA_NAMESPACE)
            .map(|name| format!("{name}:"));
        let space = self.scope.space_id_bytes;
        let overlay = (space != SPACE_BASE).then_some((space, ""));
        let bases = std::iter::once(system.as_str())
            .chain(owned.as_deref())
            .map(|prefix| (SPACE_BASE, prefix));
        let mut shadowed = BTreeSet::new();
        for (rung, prefix) in overlay.into_iter().chain(bases) {
            let end = format!("{prefix}\u{10FFFF}");
            budget.probe()?;
            let mut entries = index.range((rung, prefix)..=(rung, end.as_str()))?;
            while let Some(entry) = budget.next(&mut entries)? {
                let (key, id) = entry?;
                let (_, qname) = key.value();
                let label = if qualified {
                    qname
                } else {
                    qname.split_once(':').map_or(qname, |(_, local)| local)
                };
                if schema_label(label) == query && shadowed.insert(qname.to_owned()) {
                    visit(qname, id.value(), budget)?;
                }
            }
        }
        Ok(())
    }
}

fn lookup<T: Ord>(
    span: &str,
    budget: &mut InventoryBudget,
    search: impl FnOnce(
        &str,
        &mut InventoryBudget,
        &mut BTreeSet<T>,
    ) -> Result<(), InventoryLookupError>,
) -> Result<InventoryMatch<T>, InventoryLookupError> {
    if span.len() > budget.max_span_bytes {
        return Ok(InventoryMatch::Exhausted);
    }
    let span = span.trim();
    if span.is_empty() {
        return Ok(InventoryMatch::Unknown);
    }
    let mut ids = BTreeSet::new();
    match search(span, budget, &mut ids) {
        Ok(()) => Ok(match ids.len() {
            0 => InventoryMatch::Unknown,
            1 => InventoryMatch::Unique(ids.into_iter().next().expect("one candidate")),
            _ => InventoryMatch::Ambiguous(ids.into_iter().collect()),
        }),
        Err(InventoryLookupError::Exhausted) => Ok(InventoryMatch::Exhausted),
        Err(error) => Err(error),
    }
}

fn schema_label(label: &str) -> String {
    fold_name(&label.replace(['_', '-'], " "))
}
