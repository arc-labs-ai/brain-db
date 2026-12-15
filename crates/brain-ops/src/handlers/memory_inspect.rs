//! `MEMORY_INSPECT` handler — return the durable write-artifact bundle for one
//! memory, so any memory can be inspected in a friendly per-stage view (not just
//! the one just written via the ENCODE trace).
//!
//! Read-only. It resolves the memory under the caller's `(namespace, space)`
//! scope, then returns the memory text plus the stored artifact bundle.
//!
//! An id that does not exist — or belongs to another `(namespace, space)`,
//! which is deliberately indistinguishable to this caller — is
//! `MemoryNotFound`, the same `NotFound` category every sibling read
//! answers with.
//!
//! The bundle is populated incrementally by the write path + async workers; a
//! memory whose bundle has not been written yet is still a success, with an
//! empty artifact. That is a different condition from the memory being
//! absent, and keeping the two apart is the point.
//!
//! The link view is capped per direction and reports exact totals when
//! the corresponding count bank is published and clean.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use brain_core::{EdgeKind, EdgeKindRef, EntityId, MemoryId, RelationId, RelationTypeId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::entity::{
    ops::{entity_identity_get, entity_rendered_name},
    types::EntityTypeQnames,
};
use brain_metadata::relation::{
    ops::{current_relations_for_memory, relation_before_image},
    qnames::RelationTypeQnames,
};
use brain_metadata::schema::qnames::PredicateQnames;
use brain_metadata::space_stats::{DerivedReadiness, RedbSpaceStats};
use brain_metadata::tables::edge::{
    edge_get, page_inspect_links, zero_disambiguator, EdgeData, MemoryLinkCursor,
    MemoryLinkDirection,
};
use brain_metadata::tables::entity_mention::{
    mentions_of_memory_bounds, ENTITY_MENTIONS_BY_MEMORY_TABLE,
};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::tables::memory_artifacts::{
    ArtifactQuestionSource, ArtifactSection, ArtifactSectionData, SourceSpan,
};
use brain_metadata::tables::relation::{
    relation_from_metadata, CURRENT_RELATIONS_BY_MEMORY, RELATION_METADATA_TABLE,
};
use brain_metadata::{
    ArtifactReader, EntityKeys, HistoryEntry, HistoryPosition, HistoryRetention, HistorySection,
    HistorySnapshot, HistoryStoreError, OccurrenceAssertion, OccurrenceKind, OccurrenceRole,
    PipelineStageState, RelatedCursor, RelatedGroup, Stage, TextReader, TimePrecision,
};
use brain_planner::executor::{ResidentSpaceRead, ResidentSpaceRecordsError};
use brain_protocol::envelope::response::EncodeStageArtifact;
use brain_protocol::ops::memory::{
    ExchangeMember, InspectEntityWire, InspectIndexNameWire, InspectIndexWire, InspectKeywordWire,
    InspectOccurrenceTimeWire, InspectOccurrenceWire, InspectQuestionWire,
    InspectRelationStateWire, InspectRelationWire, InspectStatementWire, InspectTextRangeWire,
    MatchedQuestionSourceWire, MemoryHistoryEntry, MemoryHistoryKind, MemoryHistoryRequest,
    MemoryHistoryResponse, MemoryPipelineWire, MemoryRelatedGroup, MemoryRelatedGroupKind,
    MemoryRelatedItem, MemoryRelatedRequest, MemoryRelatedResponse,
};
use brain_protocol::ops::space_state::{Known, UnknownReason};
use brain_protocol::ops::statement::StatementView;
use brain_protocol::shared::primitives::EdgeKindWire;
use brain_protocol::{
    EdgeDirectionWire, MemoryEdgeWire, MemoryInspectInclude, MemoryInspectRequest,
    MemoryInspectResponse, MemoryInspectSection, MemoryInspectSectionName,
};
use redb::ReadableTable;
use std::ops::Bound::{Excluded, Included};
use tantivy::tokenizer::TokenStream;

use crate::error::OpError;

use super::memory_detail::{memory_detail_in, visible_memory_in, MemoryDetailError};

const MAX_ENTITIES: usize = 200;
const MAX_RELATIONS: usize = 200;
const MAX_LINKS_PER_DIRECTION: NonZeroUsize = NonZeroUsize::new(256).unwrap();
const MAX_QUESTIONS: usize = 64;
const MAX_KEYWORD_TERMS: usize = 512;

pub fn inspect_resident(
    request: MemoryInspectRequest,
    resident: &ResidentSpaceRead,
    keys: &dyn EntityKeys,
    now: u64,
    grace: ForgetGrace,
    retention: HistoryRetention,
) -> Result<MemoryInspectResponse, OpError> {
    let limit = NonZeroUsize::new(request.section_limit.unwrap_or(50) as usize)
        .filter(|limit| limit.get() <= 200)
        .ok_or_else(|| {
            lifecycle_field("section_limit", "section_limit must be between 1 and 200")
        })?;
    resident.with_scoped_snapshot(lifecycle_storage, |txn, scope| {
        let memory = MemoryId::from_raw(request.memory_id);
        let snapshot = MemoryLifecycleRead::new(txn, scope, resident.identity(), keys, now, grace);
        let visible = visible_memory_in(txn, scope, memory, now, grace, keys)
            .map_err(|error| visibility_error(memory, error))?;
        let row = visible.row();
        let mut response = snapshot.inspect_requested(row, request.as_of, limit, retention)?;
        if request.include.contains(&MemoryInspectInclude::Vector) {
            let (vector, _) = resident.with_frame_reader(txn, 0, |reader| reader.read(row, keys));
            if let Some(vector) = vector.map_err(lifecycle_storage)? {
                response.artifact.vector = vector.to_vec();
            }
        }
        Ok(response)
    })
}

fn inspect_time(requested: Option<u64>, created: u64, now: u64) -> Result<u64, OpError> {
    match requested {
        Some(at) if (created..=now).contains(&at) => Ok(at),
        Some(_) => Err(lifecycle_field(
            "as_of",
            "as_of must be between the memory creation time and the request time",
        )),
        None => Ok(now),
    }
}

fn visibility_error(memory: MemoryId, error: MemoryDetailError) -> OpError {
    match error {
        MemoryDetailError::NotFound => OpError::NotFound {
            what: "memory",
            detail: format!("memory {} does not exist", memory.raw()),
        },
        error => lifecycle_storage(error),
    }
}

fn counted<T>(rows: Vec<T>, total: u64) -> MemoryInspectSection<T> {
    MemoryInspectSection {
        truncated: total > rows.len() as u64,
        rows,
        total: Some(total),
    }
}

fn capped<T>(mut rows: Vec<T>, limit: usize) -> MemoryInspectSection<T> {
    let total = rows.len() as u64;
    rows.truncate(limit);
    counted(rows, total)
}

fn keywords(text: &str, limit: usize) -> MemoryInspectSection<InspectKeywordWire> {
    use std::collections::hash_map::Entry;

    let limit = limit.min(MAX_KEYWORD_TERMS);
    let mut analyzer = brain_index::build_analyzer();
    let mut tokens = analyzer.token_stream(text);
    let mut terms = std::collections::HashMap::new();
    let mut rows = Vec::<InspectKeywordWire>::new();
    while tokens.advance() {
        let token = tokens.token();
        let index = match terms.entry(token.text.clone()) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let index = (rows.len() < limit).then_some(rows.len());
                if index.is_some() {
                    rows.push(InspectKeywordWire {
                        field: "memory_text".into(),
                        term: token.text.clone(),
                        ranges: Vec::new(),
                    });
                }
                *entry.insert(index)
            }
        };
        if let Some(index) = index {
            rows[index].ranges.push(InspectTextRangeWire {
                start: token.offset_from as u32,
                end: token.offset_to as u32,
            });
        }
    }
    counted(rows, terms.len() as u64)
}

type EdgeRow = (EdgeKind, MemoryId, brain_metadata::tables::edge::EdgeData);

fn edge_wire((kind, peer, data): EdgeRow, direction: EdgeDirectionWire) -> MemoryEdgeWire {
    MemoryEdgeWire {
        kind: edge_kind_to_wire(kind),
        direction,
        peer: peer.raw(),
        weight: data.weight,
        created_at_unix_nanos: data.created_at_unix_nanos,
        annotation: data.annotation,
    }
}

/// Total mapping, written out rather than cast from the discriminant so that
/// adding a kind to either enum fails this match instead of silently
/// renumbering every edge a client sees.
fn edge_kind_to_wire(kind: EdgeKind) -> EdgeKindWire {
    match kind {
        EdgeKind::Caused => EdgeKindWire::Caused,
        EdgeKind::FollowedBy => EdgeKindWire::FollowedBy,
        EdgeKind::DerivedFrom => EdgeKindWire::DerivedFrom,
        EdgeKind::SimilarTo => EdgeKindWire::SimilarTo,
        EdgeKind::Contradicts => EdgeKindWire::Contradicts,
        EdgeKind::Supports => EdgeKindWire::Supports,
        EdgeKind::References => EdgeKindWire::References,
        EdgeKind::PartOf => EdgeKindWire::PartOf,
    }
}

/// Lifecycle reads from one caller-admitted records snapshot.
pub struct MemoryLifecycleRead<'a> {
    txn: &'a redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    generation: brain_storage::SpaceIdentity,
    keys: &'a dyn brain_metadata::EntityKeys,
    now: u64,
    grace: brain_metadata::cascade::ForgetGrace,
    #[cfg(test)]
    link_visits: std::cell::Cell<usize>,
}

impl<'a> MemoryLifecycleRead<'a> {
    pub fn new(
        txn: &'a redb::ReadTransaction,
        scope: brain_metadata::RowScope,
        generation: brain_storage::SpaceIdentity,
        keys: &'a dyn brain_metadata::EntityKeys,
        now: u64,
        grace: brain_metadata::cascade::ForgetGrace,
    ) -> Self {
        Self {
            txn,
            scope,
            generation,
            keys,
            now,
            grace,
            #[cfg(test)]
            link_visits: std::cell::Cell::new(0),
        }
    }

    fn require_visible(&self, memory: MemoryId) -> Result<(), OpError> {
        visible_memory_in(
            self.txn, self.scope, memory, self.now, self.grace, self.keys,
        )
        .map(|_| ())
        .map_err(|error| visibility_error(memory, error))
    }

    fn inspect_requested(
        &self,
        row: &MemoryMetadata,
        requested_at: Option<u64>,
        limit: NonZeroUsize,
        retention: HistoryRetention,
    ) -> Result<MemoryInspectResponse, OpError> {
        let as_of = inspect_time(requested_at, row.created_at_unix_nanos, self.now)?;
        let history = if requested_at.is_some() {
            let history =
                HistorySnapshot::open(self.txn, retention, self.now).map_err(lifecycle_storage)?;
            history
                .require_as_of(row.memory_id(), as_of)
                .map_err(inspect_history_error)?;
            Some(history)
        } else {
            None
        };
        self.inspect(row, as_of, limit, history.as_ref())
    }

    fn inspect(
        &self,
        row: &MemoryMetadata,
        as_of: u64,
        limit: NonZeroUsize,
        history: Option<&HistorySnapshot>,
    ) -> Result<MemoryInspectResponse, OpError> {
        use MemoryInspectSectionName as Section;

        let memory = row.memory_id();
        let detail = memory_detail_in(
            self.txn,
            self.scope,
            self.generation,
            memory,
            self.now,
            self.grace,
            self.keys,
        )
        .map_err(|error| visibility_error(memory, error))?;
        let text = detail.memory.text;
        let readiness = RedbSpaceStats::new(self.txn, self.scope)
            .derived_readiness(self.generation.generation())
            .map_err(lifecycle_storage)?;
        let derived = readiness != DerivedReadiness::Unpublished;
        let extracting = match &detail.pipeline {
            Known::Exact { value } => value.stage(Stage::Extraction).map_or(
                matches!(
                    detail.memory.pipeline,
                    MemoryPipelineWire::Processing { .. }
                ),
                |stage| {
                    matches!(
                        stage.state(),
                        PipelineStageState::Queued
                            | PipelineStageState::Started
                            | PipelineStageState::Retrying
                    )
                },
            ),
            Known::Unknown { .. } => true,
        };

        let artifacts = ArtifactReader::open(self.txn, Some(self.keys), self.scope)
            .map_err(lifecycle_storage)?;
        let stored_record = artifacts
            .section(memory, ArtifactSection::Record, 1)
            .map_err(lifecycle_storage)?;
        let record = match stored_record.map(|page| page.data) {
            Some(ArtifactSectionData::Record(record)) => record,
            None => None,
            Some(_) => return Err(lifecycle_storage("invalid inspection record artifact")),
        };
        let graph = if derived {
            let page = artifacts
                .section(memory, ArtifactSection::Graph, limit.get())
                .map_err(lifecycle_storage)?;
            match page.map(|page| page.data) {
                Some(ArtifactSectionData::Graph(graph)) => graph,
                None => None,
                Some(_) => return Err(lifecycle_storage("invalid inspection graph artifact")),
            }
        } else {
            None
        };
        let (relations, links) =
            self.relations_and_links(memory, as_of, limit, readiness, history)?;
        let mut pending = Vec::new();
        if extracting {
            pending.extend([Section::Statements, Section::Questions]);
        }
        if extracting || !derived {
            pending.extend([Section::Entities, Section::Relations]);
        }
        if !derived {
            pending.extend([Section::Links, Section::Indexing]);
        }
        let limit = limit.get();
        let entities = if derived {
            Some(self.entities(memory, limit)?)
        } else {
            None
        };
        let questions = inspect_questions(&artifacts, memory, limit)?;
        let statements = self.statements(memory, &text, as_of, limit)?;
        let exchange = self.exchange(row, &text, detail.memory.speaker, limit)?;
        let indexing = inspect_indexing(&detail.pipeline, detail.memory.pipeline, limit);
        let keywords = keywords(&text, limit);

        Ok(MemoryInspectResponse {
            memory_id: memory.raw(),
            text,
            artifact: EncodeStageArtifact {
                record,
                graph,
                keyword_fields: if keywords.rows.is_empty() {
                    Vec::new()
                } else {
                    vec![
                        brain_protocol::envelope::response::EncodeStageKeywordField {
                            field: "memory_text".into(),
                            terms: keywords.rows.iter().map(|row| row.term.clone()).collect(),
                        },
                    ]
                },
                ..Default::default()
            },
            links,
            statements: Some(statements),
            entities,
            relations,
            questions: Some(questions),
            keywords: Some(keywords),
            indexing: Some(indexing),
            exchange: Some(exchange),
            pending,
        })
    }

    fn statements(
        &self,
        memory: MemoryId,
        text: &str,
        as_of: u64,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectStatementWire>, OpError> {
        let (statements, total) =
            brain_metadata::statement::evidence::read_statement_evidence_page(
                self.txn, self.scope, memory, as_of, limit,
            )
            .map_err(lifecycle_storage)?;
        let assertions = brain_metadata::memory_occurrence_assertions(
            self.txn,
            self.scope.namespace(),
            self.generation,
            memory,
            brain_metadata::MAX_OCCURRENCE_RECORDS,
            self.keys,
        )
        .map_err(|error| OpError::RecallRecords(ResidentSpaceRecordsError::Derivation(error)))?;
        let mut qnames = PredicateQnames::new();
        let rows = statements
            .into_iter()
            .map(|statement| {
                let was_current = statement
                    .record_invalidated_at_unix_nanos
                    .is_some_and(|at| at > as_of);
                let view = StatementView::from_statement(
                    &statement,
                    qnames.resolve(self.txn, statement.predicate),
                );
                let assertion = match assertions
                    .binary_search_by_key(&view.statement_id, |(id, _)| id.to_bytes())
                {
                    Ok(index) => Some(&assertions[index].1),
                    Err(_) => None,
                };
                InspectStatementWire {
                    id: view.statement_id,
                    subject: view.subject,
                    predicate: view.predicate,
                    object: view.object,
                    kind: view.kind,
                    confidence: view.confidence,
                    state: if was_current {
                        brain_protocol::shared::enums::ClaimStateWire::Current
                    } else {
                        view.state
                    },
                    valid_from: view.valid_from_unix_nanos,
                    valid_to: if was_current && statement.superseded_by.is_some() {
                        None
                    } else {
                        statement.valid_to_unix_nanos
                    },
                    superseded_by: statement
                        .superseded_by
                        .filter(|_| !was_current)
                        .map(|id| id.to_bytes()),
                    templated_questions: assertion
                        .map_or_else(Vec::new, |assertion| assertion.questions().to_vec()),
                    occurrence: assertion.map(|assertion| inspect_occurrence(assertion, text)),
                }
            })
            .collect();
        Ok(counted(rows, total))
    }

    fn entities(
        &self,
        memory: MemoryId,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectEntityWire>, OpError> {
        let limit = limit.min(MAX_ENTITIES);
        let (counts, dirty) = brain_metadata::read_memory_counts_with_dirty(
            self.txn,
            self.scope,
            self.generation,
            self.generation,
            memory,
        )
        .map_err(lifecycle_storage)?;
        let mut rows = Vec::new();
        let mut has_more = false;
        match self.txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE) {
            Ok(table) => {
                let (lo, hi) = mentions_of_memory_bounds(self.scope, memory);
                let mut lower = Included(lo);
                let mut qnames = EntityTypeQnames::new();
                while let Some((key, _)) = table
                    .range((lower, Included(hi)))
                    .map_err(lifecycle_storage)?
                    .next()
                    .transpose()
                    .map_err(lifecycle_storage)?
                {
                    if rows.len() == limit {
                        has_more = true;
                        break;
                    }
                    let mut key = key.value();
                    let id = EntityId::from_bytes(key.3);
                    let entity = entity_identity_get(self.txn, id)
                        .map_err(lifecycle_storage)?
                        .filter(|entity| entity.scope() == self.scope)
                        .ok_or_else(|| {
                            lifecycle_storage(
                                "cited inspection entity is outside the snapshot scope",
                            )
                        })?;
                    let name =
                        entity_rendered_name(self.txn, self.keys, id).map_err(lifecycle_storage)?;
                    let entity = entity.render(name.as_ref());
                    rows.push(InspectEntityWire {
                        id: id.to_bytes(),
                        name: entity.canonical_name,
                        type_qname: qnames.resolve(self.txn, entity.entity_type.raw()),
                        aliases: entity.aliases,
                    });
                    key.4 = u64::MAX;
                    key.5 = [u8::MAX; 16];
                    lower = Excluded(key);
                }
            }
            Err(redb::TableError::TableDoesNotExist(_)) => {}
            Err(error) => return Err(lifecycle_storage(error)),
        }
        let total = (!dirty).then_some(counts.entities());
        Ok(MemoryInspectSection {
            truncated: has_more || total.is_some_and(|total| total > rows.len() as u64),
            total,
            rows,
        })
    }

    /// Return relation and link records at the requested record time.
    fn relations_and_links(
        &self,
        memory: MemoryId,
        as_of: u64,
        limit: NonZeroUsize,
        readiness: DerivedReadiness,
        history: Option<&HistorySnapshot>,
    ) -> Result<InspectConnections, OpError> {
        if readiness == DerivedReadiness::Unpublished {
            return Ok((
                None,
                MemoryInspectSection {
                    rows: Vec::new(),
                    total: None,
                    truncated: false,
                },
            ));
        }
        if let Some(history) = history {
            let relations = self.historical_relations(history, memory, as_of, limit.get())?;
            let outgoing = self.historical_links(
                history,
                memory,
                as_of,
                limit,
                MemoryLinkDirection::Outgoing,
            )?;
            let incoming = self.historical_links(
                history,
                memory,
                as_of,
                limit,
                MemoryLinkDirection::Incoming,
            )?;
            return Ok((Some(relations), join_links(outgoing, incoming)));
        }
        let relation_limit = limit.get().min(MAX_RELATIONS);
        let (_, dirty) = brain_metadata::read_memory_counts_with_dirty(
            self.txn,
            self.scope,
            self.generation,
            self.generation,
            memory,
        )
        .map_err(lifecycle_storage)?;
        let page = current_relations_for_memory(
            self.txn,
            self.scope,
            self.generation,
            memory,
            relation_limit + 1,
        )
        .map_err(lifecycle_storage)?;
        let mut rows = Vec::new();
        if !page.ids().is_empty() {
            let table = self
                .txn
                .open_table(RELATION_METADATA_TABLE)
                .map_err(lifecycle_storage)?;
            let mut qnames = RelationTypeQnames::new();
            for id in page.ids().iter().take(relation_limit) {
                let stored = table
                    .get(id.to_bytes())
                    .map_err(lifecycle_storage)?
                    .ok_or_else(|| lifecycle_storage("inspection relation is missing"))?
                    .value();
                if stored.namespace_id != self.scope.namespace_id
                    || stored.space_id_bytes != self.scope.space_id_bytes
                {
                    return Err(lifecycle_storage(
                        "inspection relation scope differs from its index",
                    ));
                }
                let relation = relation_from_metadata(*id, &stored);
                rows.push(InspectRelationWire {
                    id: id.to_bytes(),
                    subject: relation.from_entity.to_bytes(),
                    predicate: qnames.resolve(self.txn, relation.relation_type),
                    object: relation.to_entity.to_bytes(),
                    valid_from: relation.valid_from_unix_nanos.unwrap_or_default(),
                    valid_to: relation.valid_to_unix_nanos,
                    state: InspectRelationStateWire::Active,
                });
            }
        }
        let relations = MemoryInspectSection {
            truncated: page.ids().len() > relation_limit
                || (!dirty && page.total() > rows.len() as u64),
            total: (!dirty).then_some(page.total()),
            rows,
        };
        Ok((
            Some(relations),
            join_links(
                self.current_links(memory, limit, MemoryLinkDirection::Outgoing)?,
                self.current_links(memory, limit, MemoryLinkDirection::Incoming)?,
            ),
        ))
    }

    fn current_links(
        &self,
        memory: MemoryId,
        limit: NonZeroUsize,
        direction: MemoryLinkDirection,
    ) -> Result<LinkPage, OpError> {
        let (rows, total, next) =
            self.inspect_link_page(memory, direction, None, limit.min(MAX_LINKS_PER_DIRECTION))?;
        Ok((rows, total, next.is_some()))
    }

    fn inspect_link_page(
        &self,
        memory: MemoryId,
        direction: MemoryLinkDirection,
        after: Option<MemoryLinkCursor>,
        limit: NonZeroUsize,
    ) -> Result<InspectLinkPostingPage, OpError> {
        let page = page_inspect_links(
            self.txn,
            self.scope,
            self.generation,
            memory,
            direction,
            after,
            limit,
        )
        .map_err(lifecycle_storage)?
        .into_parts();
        #[cfg(test)]
        self.link_visits
            .set(self.link_visits.get() + page.0.len() + usize::from(page.2.is_some()));
        Ok(page)
    }

    fn historical_relations(
        &self,
        history: &HistorySnapshot,
        memory: MemoryId,
        as_of: u64,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectRelationWire>, OpError> {
        let mut rewound = BTreeMap::new();
        for entry in history
            .section_changes_since(memory, HistorySection::Relations, as_of)
            .map_err(inspect_history_error)?
        {
            let entry = entry.map_err(lifecycle_storage)?;
            if let Some((id, before)) = entry.event.change.relation_before(memory) {
                rewound.insert(id, before);
            }
        }
        let mut total = 0;
        let mut rows = BTreeMap::new();
        for (&id, before) in &rewound {
            if let Some(before) = before {
                total += 1;
                retain_first(&mut rows, limit, id, Some(*before));
            }
        }
        match self.txn.open_table(CURRENT_RELATIONS_BY_MEMORY) {
            Ok(index) => {
                let key = |id| {
                    (
                        self.scope.namespace_id,
                        self.scope.space_id_bytes,
                        memory.to_be_bytes(),
                        id,
                    )
                };
                let (counts, dirty) = brain_metadata::read_memory_counts_with_dirty(
                    self.txn,
                    self.scope,
                    self.generation,
                    self.generation,
                    memory,
                )
                .map_err(lifecycle_storage)?;
                if !dirty {
                    let mut unchanged = counts.relations();
                    for &id in rewound.keys() {
                        if index.get(key(id)).map_err(lifecycle_storage)?.is_some() {
                            unchanged = unchanged.checked_sub(1).ok_or_else(|| {
                                lifecycle_storage(
                                    "inspection relation count disagrees with its index",
                                )
                            })?;
                        }
                    }
                    total += unchanged;
                }
                for entry in index
                    .range(key([0; 16])..=key([u8::MAX; 16]))
                    .map_err(lifecycle_storage)?
                {
                    let (key, _) = entry.map_err(lifecycle_storage)?;
                    let id = key.value().3;
                    if !dirty
                        && rows.len() == limit
                        && rows.last_key_value().is_some_and(|(last, _)| id >= *last)
                    {
                        break;
                    }
                    if !rewound.contains_key(&id) {
                        total += u64::from(dirty);
                        retain_first(&mut rows, limit, id, None);
                    }
                }
            }
            Err(redb::TableError::TableDoesNotExist(_)) => {}
            Err(error) => return Err(lifecycle_storage(error)),
        }
        let mut qnames = RelationTypeQnames::new();
        let table = self
            .txn
            .open_table(RELATION_METADATA_TABLE)
            .map_err(lifecycle_storage)?;
        let rows = rows
            .into_iter()
            .map(|(id, image)| {
                let image = match image {
                    Some(image) => image,
                    None => {
                        let stored = table
                            .get(id)
                            .map_err(lifecycle_storage)?
                            .ok_or_else(|| lifecycle_storage("inspection relation is missing"))?
                            .value();
                        if stored.namespace_id != self.scope.namespace_id
                            || stored.space_id_bytes != self.scope.space_id_bytes
                        {
                            return Err(lifecycle_storage(
                                "inspection relation scope differs from its index",
                            ));
                        }
                        relation_before_image(RelationId::from(id), &stored)
                            .map_err(lifecycle_storage)?
                    }
                };
                Ok(InspectRelationWire {
                    id,
                    subject: image.source.id_bytes(),
                    predicate: qnames
                        .resolve(self.txn, RelationTypeId::from(image.relation_type_id)),
                    object: image.target.id_bytes(),
                    valid_from: image.valid_from.unwrap_or_default(),
                    valid_to: image.valid_to,
                    state: InspectRelationStateWire::Active,
                })
            })
            .collect::<Result<_, OpError>>()?;
        Ok(counted(rows, total))
    }

    fn historical_links(
        &self,
        history: &HistorySnapshot,
        memory: MemoryId,
        as_of: u64,
        limit: NonZeroUsize,
        direction: MemoryLinkDirection,
    ) -> Result<LinkPage, OpError> {
        let section = match direction {
            MemoryLinkDirection::Outgoing => HistorySection::OutgoingLinks,
            MemoryLinkDirection::Incoming => HistorySection::IncomingLinks,
        };
        let limit = limit.min(MAX_LINKS_PER_DIRECTION);
        let mut rewound = BTreeMap::new();
        for entry in history
            .section_changes_since(memory, section, as_of)
            .map_err(inspect_history_error)?
        {
            let entry = entry.map_err(lifecycle_storage)?;
            #[cfg(test)]
            self.link_visits.set(self.link_visits.get() + 1);
            if let Some((link, before)) = entry.event.change.link_before() {
                if let (EdgeKindRef::Builtin(kind), Some(peer)) =
                    (link.kind, section.link_peer(memory, link))
                {
                    if includes_inspect_link(direction, kind) {
                        rewound.insert((kind, peer), before);
                    }
                }
            }
        }

        let initial = self.inspect_link_page(memory, direction, None, limit)?;
        let mut unchanged_total = initial.1;
        let mut restored_total = 0;
        let cap = limit.get() + usize::from(unchanged_total.is_none());
        let mut rows = BTreeMap::new();
        let has_current_links = unchanged_total.is_some_and(|count| count != 0);
        let mut historical_anchor = None;
        for (&key, before) in &rewound {
            let peer = key.1;
            let visible = if let Some(before) = before {
                let anchor = match historical_anchor {
                    Some(active) => active,
                    None => {
                        let active = self.link_endpoint_active_at(history, memory, as_of)?;
                        historical_anchor = Some(active);
                        active
                    }
                };
                if anchor
                    && (peer == memory || self.link_endpoint_active_at(history, peer, as_of)?)
                {
                    retain_first(
                        &mut rows,
                        cap,
                        key,
                        EdgeData::new(before.weight, before.origin as u8, 0, before.created_at),
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            };
            restored_total += u64::from(visible);
            if let Some(count) = &mut unchanged_total {
                let current =
                    has_current_links && self.current_link_exists(memory, direction, key)?;
                *count = count.checked_sub(u64::from(current)).ok_or_else(|| {
                    lifecycle_storage("inspection link count disagrees with its index")
                })?;
            }
        }

        let total = unchanged_total
            .map(|count| {
                count
                    .checked_add(restored_total)
                    .ok_or_else(|| lifecycle_storage("inspection link count overflow"))
            })
            .transpose()?;

        let mut unchanged = 0;
        let (mut page, _, mut next) = initial;
        'prefix: loop {
            for (kind, peer, data) in page {
                let key = (kind, peer);
                if rows.len() == cap && rows.last_key_value().is_some_and(|(last, _)| key >= *last)
                {
                    break 'prefix;
                }
                if !rewound.contains_key(&key) {
                    unchanged += 1;
                    retain_first(&mut rows, cap, key, data);
                }
            }
            let (Some(after), Some(remaining)) = (next, NonZeroUsize::new(cap - unchanged)) else {
                break;
            };
            (page, _, next) = self.inspect_link_page(memory, direction, Some(after), remaining)?;
        }
        let truncated = total.map_or(rows.len() > limit.get(), |count| count > limit.get() as u64);
        Ok((
            rows.into_iter()
                .take(limit.get())
                .map(|((kind, peer), data)| (kind, peer, data))
                .collect(),
            total,
            truncated,
        ))
    }

    fn current_link_exists(
        &self,
        memory: MemoryId,
        direction: MemoryLinkDirection,
        (kind, peer): (EdgeKind, MemoryId),
    ) -> Result<bool, OpError> {
        use brain_core::NodeRef;
        use brain_protocol::ops::memory::MemoryLifecycleWire;

        match visible_memory_in(self.txn, self.scope, peer, self.now, self.grace, self.keys) {
            Ok(peer) if !matches!(peer.lifecycle(), MemoryLifecycleWire::Forgotten { .. }) => {}
            Ok(_) | Err(MemoryDetailError::NotFound) => return Ok(false),
            Err(error) => return Err(lifecycle_storage(error)),
        }
        let (from, to) = match direction {
            MemoryLinkDirection::Outgoing => (memory, peer),
            MemoryLinkDirection::Incoming => (peer, memory),
        };
        edge_get(
            self.txn,
            NodeRef::Memory(from),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(to),
            zero_disambiguator(),
        )
        .map(|edge| edge.is_some())
        .map_err(lifecycle_storage)
    }

    fn link_endpoint_active_at(
        &self,
        history: &HistorySnapshot,
        memory: MemoryId,
        as_of: u64,
    ) -> Result<bool, OpError> {
        use brain_protocol::ops::memory::MemoryLifecycleWire;

        match visible_memory_in(
            self.txn, self.scope, memory, self.now, self.grace, self.keys,
        ) {
            Ok(endpoint) if endpoint.row().created_at_unix_nanos <= as_of => history
                .link_endpoint_active_as_of(
                    memory,
                    as_of,
                    !matches!(endpoint.lifecycle(), MemoryLifecycleWire::Forgotten { .. }),
                )
                .map_err(inspect_history_error),
            Ok(_) | Err(MemoryDetailError::NotFound) => Ok(false),
            Err(error) => Err(lifecycle_storage(error)),
        }
    }

    fn exchange(
        &self,
        row: &MemoryMetadata,
        text: &str,
        speaker: Option<String>,
        limit: usize,
    ) -> Result<MemoryInspectSection<ExchangeMember>, OpError> {
        use brain_protocol::ops::memory::{MemoryLifecycleWire, MAX_EXCHANGE_TEXT_BYTES};

        let mut remaining = MAX_EXCHANGE_TEXT_BYTES;
        let mut members = vec![exchange_member(row, text, speaker, true, &mut remaining)];
        let mut total = 1;
        let [before, after] = row.exchange_neighbours();
        for (preceding, peer) in [(true, before), (false, after)] {
            let Some(peer) = peer else { continue };
            let visible = match visible_memory_in(
                self.txn, self.scope, peer, self.now, self.grace, self.keys,
            ) {
                Ok(visible) if visible.lifecycle() == MemoryLifecycleWire::Current => visible,
                Ok(_) | Err(MemoryDetailError::NotFound) => continue,
                Err(error) => return Err(lifecycle_storage(error)),
            };
            let peer = visible.row();
            if peer.subject() != row.subject() || peer.session_id != row.session_id {
                continue;
            }
            total += 1;
            if members.len() >= limit {
                continue;
            }
            let peer_text = if remaining == 0 {
                String::new()
            } else {
                let text = TextReader::open(self.txn, Some(self.keys), self.scope)
                    .and_then(|reader| reader.get_string_of_row(peer))
                    .map_err(lifecycle_storage)?
                    .unwrap_or_default();
                if text.len() != peer.text_size as usize {
                    return Err(lifecycle_storage("inspection exchange text is incomplete"));
                }
                text
            };
            let speaker = peer
                .open_speaker(Some(self.keys))
                .map_err(lifecycle_storage)?;
            let member = exchange_member(peer, &peer_text, speaker, false, &mut remaining);
            if preceding {
                members.insert(0, member);
            } else {
                members.push(member);
            }
        }
        Ok(counted(members, total))
    }

    pub fn history(
        &self,
        request: MemoryHistoryRequest,
        retention: HistoryRetention,
    ) -> Result<MemoryHistoryResponse, OpError> {
        let memory = MemoryId::from_raw(request.memory_id);
        let limit = lifecycle_limit(request.limit)?;
        self.require_visible(memory)?;
        let cursor = LifecycleCursor::new(self.keys, self.scope, memory, None)?;
        let after = cursor.decode::<20>(&request.cursor)?.map(|bytes| {
            let (at, rest) = bytes.split_at(8);
            let (lsn, ordinal) = rest.split_at(8);
            HistoryPosition::new(
                u64::from_be_bytes(at.try_into().expect("eight byte timestamp")),
                u64::from_be_bytes(lsn.try_into().expect("eight byte position")),
                u32::from_be_bytes(ordinal.try_into().expect("four byte ordinal")),
            )
        });
        let page = HistorySnapshot::open(self.txn, retention, self.now)
            .and_then(|snapshot| snapshot.timeline_page(memory, after, limit))
            .map_err(lifecycle_storage)?;
        Ok(MemoryHistoryResponse {
            items: page
                .items
                .into_iter()
                .map(history_entry)
                .collect::<Result<_, _>>()?,
            next_cursor: page.next.map_or_else(Vec::new, |position| {
                let (at, lsn, ordinal) = position.parts();
                cursor.encode(
                    &[
                        at.to_be_bytes().as_slice(),
                        &lsn.to_be_bytes(),
                        &ordinal.to_be_bytes(),
                    ]
                    .concat(),
                )
            }),
            truncated_before: page.truncated_before.map(HistoryPosition::record_time),
        })
    }

    pub fn related(&self, request: MemoryRelatedRequest) -> Result<MemoryRelatedResponse, OpError> {
        let memory = MemoryId::from_raw(request.memory_id);
        let limit = lifecycle_limit(request.limit)?;
        self.require_visible(memory)?;
        let selected = request.group.map(related_group);
        if selected.is_none() && !request.cursor.is_empty() {
            return Err(lifecycle_field("cursor", "cursor requires a related group"));
        }
        let mut groups = Vec::new();
        for group in RelatedGroup::ALL
            .into_iter()
            .filter(|group| selected.is_none_or(|one| one == *group))
        {
            let cursor = LifecycleCursor::new(self.keys, self.scope, memory, Some(group))?;
            let after = cursor.decode::<36>(&request.cursor)?.map(|bytes| {
                let (strength, rest) = bytes.split_at(4);
                let (peer, via) = rest.split_at(16);
                RelatedCursor::new(
                    u32::from_be_bytes(strength.try_into().expect("four byte strength")),
                    MemoryId::from_raw(u128::from_be_bytes(
                        peer.try_into().expect("sixteen byte peer"),
                    )),
                    u128::from_be_bytes(via.try_into().expect("sixteen byte anchor")),
                )
            });
            let page = brain_metadata::related_page(
                self.txn,
                self.scope,
                memory,
                group,
                limit.get(),
                after,
            )
            .map_err(lifecycle_storage)?;
            // Divide the frame budget among the requested groups, including
            // map overhead and one continuation token per group.
            let group_count = if selected.is_some() {
                1
            } else {
                RelatedGroup::ALL.len()
            };
            let mut bytes_left = (brain_protocol::MAX_PAYLOAD_BYTES * 3 / 4) / group_count;
            let mut items = Vec::with_capacity(page.items.len());
            let mut next = page.next;
            for (index, item) in page.items.iter().enumerate() {
                let detail = memory_detail_in(
                    self.txn,
                    self.scope,
                    self.generation,
                    item.memory,
                    self.now,
                    self.grace,
                    self.keys,
                )
                .map_err(lifecycle_storage)?;
                let row_bytes = detail.memory.text.len()
                    + detail.memory.speaker.as_ref().map_or(0, String::len)
                    + 512;
                let Some(remaining) = bytes_left.checked_sub(row_bytes) else {
                    let previous = index
                        .checked_sub(1)
                        .and_then(|index| page.position(index))
                        .ok_or_else(|| {
                            lifecycle_storage("related row exceeds the group frame budget")
                        })?;
                    next = Some(previous);
                    break;
                };
                bytes_left = remaining;
                items.push(MemoryRelatedItem {
                    memory: detail.memory,
                    via: item.via.map(u128::to_be_bytes),
                });
            }
            groups.push(MemoryRelatedGroup {
                group: related_wire(group),
                count: page.count,
                items,
                next_cursor: next.map_or_else(Vec::new, |position| {
                    let (strength, peer, via) = position.parts();
                    cursor.encode(
                        &[
                            strength.to_be_bytes().as_slice(),
                            &peer.to_be_bytes(),
                            &via.to_be_bytes(),
                        ]
                        .concat(),
                    )
                }),
            });
        }
        Ok(MemoryRelatedResponse { groups })
    }
}

fn exchange_member(
    row: &MemoryMetadata,
    text: &str,
    speaker: Option<String>,
    matched: bool,
    remaining: &mut usize,
) -> ExchangeMember {
    let len = text.floor_char_boundary(text.len().min(*remaining));
    *remaining -= len;
    ExchangeMember {
        memory_id: row.memory_id().raw(),
        text: text[..len].to_owned(),
        occurred_at_unix_nanos: row.occurred_at_unix_nanos,
        created_at_unix_nanos: row.created_at_unix_nanos,
        speaker,
        matched,
    }
}

type InspectConnections = (
    Option<MemoryInspectSection<InspectRelationWire>>,
    MemoryInspectSection<MemoryEdgeWire>,
);
type LinkPage = (Vec<EdgeRow>, Option<u64>, bool);
type InspectLinkPostingPage = (Vec<EdgeRow>, Option<u64>, Option<MemoryLinkCursor>);

// Symmetric links appear only in the outgoing part of inspect.
fn includes_inspect_link(direction: MemoryLinkDirection, kind: EdgeKind) -> bool {
    direction == MemoryLinkDirection::Outgoing || !kind.is_symmetric()
}

fn join_links(outgoing: LinkPage, incoming: LinkPage) -> MemoryInspectSection<MemoryEdgeWire> {
    let (outgoing, outgoing_total, more_outgoing) = outgoing;
    let (incoming, incoming_total, more_incoming) = incoming;
    MemoryInspectSection {
        truncated: more_outgoing
            || more_incoming
            || outgoing_total.is_some_and(|total| total > outgoing.len() as u64)
            || incoming_total.is_some_and(|total| total > incoming.len() as u64),
        total: outgoing_total
            .zip(incoming_total)
            .map(|(out, inc)| out.saturating_add(inc)),
        rows: outgoing
            .into_iter()
            .map(|row| edge_wire(row, EdgeDirectionWire::Outgoing))
            .chain(
                incoming
                    .into_iter()
                    .map(|row| edge_wire(row, EdgeDirectionWire::Incoming)),
            )
            .collect(),
    }
}

fn inspect_text_range(span: SourceSpan) -> InspectTextRangeWire {
    let range = span.byte_range();
    InspectTextRangeWire {
        start: range.start,
        end: range.end,
    }
}

fn inspect_occurrence(assertion: &OccurrenceAssertion, text: &str) -> InspectOccurrenceWire {
    let mut occurrence = InspectOccurrenceWire {
        kind: match assertion.kind() {
            OccurrenceKind::Occurrence => "occurrence",
            OccurrenceKind::State => "state",
            OccurrenceKind::Preference => "preference",
            OccurrenceKind::Plan => "plan",
            OccurrenceKind::Attribute => "attribute",
        }
        .into(),
        actor: None,
        object: None,
        place: None,
        reporter: assertion
            .reporter()
            .and_then(|span| span.text(text))
            .map(str::to_owned),
        time: assertion.time().map(|time| InspectOccurrenceTimeWire {
            value: time.start_unix_nanos,
            precision: match time.precision {
                TimePrecision::Year => "year",
                TimePrecision::Month => "month",
                TimePrecision::Day => "day",
                TimePrecision::Instant => "instant",
                TimePrecision::Relative => "relative",
            }
            .into(),
            raw: Some(time.raw.clone()),
        }),
        role_ranges: BTreeMap::new(),
    };
    for &(role, span) in assertion.roles() {
        let (name, primary) = match role {
            OccurrenceRole::Actor => ("actor", Some(&mut occurrence.actor)),
            OccurrenceRole::Patient => ("patient", Some(&mut occurrence.object)),
            OccurrenceRole::Theme => ("theme", Some(&mut occurrence.object)),
            OccurrenceRole::Place => ("place", Some(&mut occurrence.place)),
            OccurrenceRole::Participant => ("participant", None),
            OccurrenceRole::Experiencer => ("experiencer", None),
            OccurrenceRole::Recipient => ("recipient", None),
            OccurrenceRole::Origin => ("origin", None),
            OccurrenceRole::Destination => ("destination", None),
            OccurrenceRole::Beneficiary => ("beneficiary", None),
            OccurrenceRole::Instrument => ("instrument", None),
            OccurrenceRole::Occasion => ("occasion", None),
        };
        if let Some(field) = primary {
            if field.is_none() {
                *field = assertion.role_name(text, span).map(str::to_owned);
            }
        }
        occurrence
            .role_ranges
            .entry(name.into())
            .or_default()
            .push(inspect_text_range(span));
    }
    occurrence
}

fn inspect_questions(
    reader: &ArtifactReader<'_>,
    memory: MemoryId,
    limit: usize,
) -> Result<MemoryInspectSection<InspectQuestionWire>, OpError> {
    let mut questions = Vec::new();
    let mut total = 0;
    if let Some(page) = reader
        .section(memory, ArtifactSection::Questions, MAX_QUESTIONS)
        .map_err(lifecycle_storage)?
    {
        let ArtifactSectionData::Questions(items) = page.data else {
            return Err(lifecycle_storage("invalid inspection questions artifact"));
        };
        total = page.total - items.len();
        for item in items {
            let source = match item.source {
                ArtifactQuestionSource::Hyde => MatchedQuestionSourceWire::Hyde,
                ArtifactQuestionSource::Turn => MatchedQuestionSourceWire::Turn,
                ArtifactQuestionSource::Templated => continue,
            };
            total += 1;
            if questions.len() < limit.min(MAX_QUESTIONS) {
                questions.push(InspectQuestionWire {
                    ordinal: item.ordinal,
                    text: item.text,
                    source,
                    answer_range: item.answer.map(|answer| inspect_text_range(answer.span())),
                });
            }
        }
    }
    Ok(counted(questions, total as u64))
}

fn inspect_indexing(
    pipeline: &Known<brain_metadata::MemoryPipeline>,
    summary: MemoryPipelineWire,
    limit: usize,
) -> MemoryInspectSection<InspectIndexWire> {
    use brain_protocol::ops::memory::{
        MemoryPipelineCauseWire as Cause, MemoryPipelineStageWire as WireStage,
    };
    use InspectIndexNameWire as Index;

    let indexes = [
        (
            Index::Text,
            Stage::LexicalPublication,
            WireStage::LexicalPublication,
        ),
        (
            Index::Meaning,
            Stage::StatementVectors,
            WireStage::StatementVectors,
        ),
        (
            Index::Question,
            Stage::StatementIndexing,
            WireStage::StatementIndexing,
        ),
        (Index::Graph, Stage::Extraction, WireStage::Extraction),
        (
            Index::RelationshipSearch,
            Stage::AutoEdges,
            WireStage::AutoEdges,
        ),
    ];
    let rows = indexes
        .into_iter()
        .map(|(index, stage, wire_stage)| {
            let (state, at) = match pipeline {
                Known::Exact { value } => match value.stage(stage) {
                    Some(entry) => {
                        let state = match entry.state() {
                            PipelineStageState::Completed | PipelineStageState::Skipped => {
                                MemoryPipelineWire::Settled
                            }
                            PipelineStageState::Queued
                            | PipelineStageState::Started
                            | PipelineStageState::Retrying => MemoryPipelineWire::Processing {
                                stage: Some(wire_stage),
                            },
                            PipelineStageState::Failed(cause) => MemoryPipelineWire::Failed {
                                stage: wire_stage,
                                cause: match cause {
                                    brain_metadata::FailureCause::PermanentProviderFailure => {
                                        Cause::PermanentProviderFailure
                                    }
                                    brain_metadata::FailureCause::RetryExhausted => {
                                        Cause::RetryExhausted
                                    }
                                    brain_metadata::FailureCause::PublicationFailed => {
                                        Cause::PublicationFailed
                                    }
                                    brain_metadata::FailureCause::InvalidData => Cause::InvalidData,
                                },
                            },
                        };
                        (state, entry.at_unix_nanos())
                    }
                    None => (
                        if matches!(summary, MemoryPipelineWire::Processing { .. }) {
                            MemoryPipelineWire::Processing {
                                stage: Some(wire_stage),
                            }
                        } else {
                            MemoryPipelineWire::Unknown {
                                reason: UnknownReason::Unavailable,
                            }
                        },
                        None,
                    ),
                },
                Known::Unknown { reason } => {
                    (MemoryPipelineWire::Unknown { reason: *reason }, None)
                }
            };
            InspectIndexWire { index, state, at }
        })
        .collect();
    capped(rows, limit)
}

fn retain_first<K: Ord, V>(rows: &mut BTreeMap<K, V>, limit: usize, key: K, row: V) {
    if rows.len() < limit || rows.last_key_value().is_some_and(|(last, _)| key < *last) {
        rows.insert(key, row);
        if rows.len() > limit {
            rows.pop_last();
        }
    }
}

fn inspect_history_error(error: HistoryStoreError) -> OpError {
    match error {
        HistoryStoreError::Trimmed(_) => {
            lifecycle_field("as_of", "as_of predates retained history")
        }
        error => lifecycle_storage(error),
    }
}

fn lifecycle_storage(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

fn lifecycle_field(field: &str, reason: &str) -> OpError {
    OpError::InvalidField {
        field: field.into(),
        expected: None,
        actual: None,
        reason: reason.into(),
    }
}

fn lifecycle_limit(limit: u32) -> Result<NonZeroUsize, OpError> {
    NonZeroUsize::new(limit as usize)
        .filter(|limit| limit.get() <= 100)
        .ok_or_else(|| lifecycle_field("limit", "limit must be between 1 and 100"))
}

/// The operation, related group, owner and scope are part of the integrity tag.
struct LifecycleCursor(blake3::Hasher);

impl LifecycleCursor {
    fn new(
        keys: &dyn brain_metadata::NameTagKey,
        scope: brain_metadata::RowScope,
        memory: MemoryId,
        group: Option<RelatedGroup>,
    ) -> Result<Self, OpError> {
        let key = keys
            .name_tag(
                brain_core::EntityTypeId::from(0),
                "brain:memory-lifecycle-cursor",
            )
            .map_err(lifecycle_storage)?;
        let mut hash = blake3::Hasher::new_keyed(&key);
        hash.update(&scope.namespace_id.to_be_bytes());
        hash.update(&scope.space_id_bytes);
        hash.update(&memory.to_be_bytes());
        hash.update(&[group.map_or(u8::MAX, |group| group as u8)]);
        Ok(Self(hash))
    }

    fn encode(&self, position: &[u8]) -> Vec<u8> {
        let mut cursor = Vec::with_capacity(position.len() + blake3::OUT_LEN);
        cursor.extend_from_slice(position);
        cursor.extend_from_slice(self.tag(position).as_bytes());
        cursor
    }

    fn decode<const N: usize>(&self, cursor: &[u8]) -> Result<Option<[u8; N]>, OpError> {
        if cursor.is_empty() {
            return Ok(None);
        }
        let invalid =
            || lifecycle_field("cursor", "cursor is invalid for this memory and operation");
        let (position, tag) = cursor.split_at_checked(N).ok_or_else(invalid)?;
        let tag = blake3::Hash::from_bytes(tag.try_into().map_err(|_| invalid())?);
        if self.tag(position) != tag {
            return Err(invalid());
        }
        Ok(Some(position.try_into().map_err(|_| invalid())?))
    }

    fn tag(&self, position: &[u8]) -> blake3::Hash {
        self.0.clone().update(position).finalize()
    }
}

fn history_entry(entry: HistoryEntry) -> Result<MemoryHistoryEntry, OpError> {
    use brain_metadata::HistoryChange::*;
    use MemoryHistoryKind as Wire;

    let (change, object_id) = match entry.event.change {
        Stored => (Wire::Stored, None),
        FactAdded(id) => (Wire::FactAdded, Some(id)),
        FactSuperseded(id) => (Wire::FactSuperseded, Some(id)),
        FactRetracted(before) => (Wire::FactRetracted, Some(before.id)),
        RelationAdded(id) => (Wire::RelationAdded, Some(id)),
        RelationSuperseded(before) => (Wire::RelationSuperseded, Some(before.id)),
        EvidenceDropped(_)
        | EvidenceReadded(_)
        | RelationTombstoned(_)
        | RelationUntombstoned(_)
        | RelationArchived(_)
        | RelationRestored(_)
        | LinkVisibility { .. } => {
            return Err(lifecycle_storage(
                "reconstruction delta indexed as a timeline event",
            ));
        }
        Linked { .. } => (Wire::Linked, None),
        Unlinked { .. } => (Wire::Unlinked, None),
        Superseded => (Wire::Superseded, None),
        Forgotten(_) => (Wire::Forgotten, None),
        Restored => (Wire::Restored, None),
        Reextracted => (Wire::Reextracted, None),
    };
    Ok(MemoryHistoryEntry {
        at: entry.position.record_time(),
        change,
        object_id,
        by_memory: entry.event.by_memory.map(MemoryId::raw),
        actor: entry.event.actor,
    })
}

fn related_group(group: MemoryRelatedGroupKind) -> RelatedGroup {
    match group {
        MemoryRelatedGroupKind::SharedEntity => RelatedGroup::SharedEntity,
        MemoryRelatedGroupKind::SharedRelation => RelatedGroup::SharedRelation,
        MemoryRelatedGroupKind::Contradicts => RelatedGroup::Contradicts,
        MemoryRelatedGroupKind::Supersedes => RelatedGroup::Supersedes,
        MemoryRelatedGroupKind::SupersededBy => RelatedGroup::SupersededBy,
        MemoryRelatedGroupKind::SameExchange => RelatedGroup::SameExchange,
    }
}

fn related_wire(group: RelatedGroup) -> MemoryRelatedGroupKind {
    match group {
        RelatedGroup::SharedEntity => MemoryRelatedGroupKind::SharedEntity,
        RelatedGroup::SharedRelation => MemoryRelatedGroupKind::SharedRelation,
        RelatedGroup::Contradicts => MemoryRelatedGroupKind::Contradicts,
        RelatedGroup::Supersedes => MemoryRelatedGroupKind::Supersedes,
        RelatedGroup::SupersededBy => MemoryRelatedGroupKind::SupersededBy,
        RelatedGroup::SameExchange => MemoryRelatedGroupKind::SameExchange,
    }
}

#[cfg(test)]
mod tests {
    use brain_metadata::tables::edge::MemoryEdgePage;

    const MAX_EDGES_PER_DIRECTION: usize = MAX_LINKS_PER_DIRECTION.get();

    fn bounded_edges(
        outgoing: MemoryEdgePage,
        incoming: MemoryEdgePage,
    ) -> MemoryInspectSection<MemoryEdgeWire> {
        join_links(
            (
                outgoing.rows,
                Some(outgoing.total),
                outgoing.total > MAX_EDGES_PER_DIRECTION as u64,
            ),
            (
                incoming.rows,
                Some(incoming.total),
                incoming.total > MAX_EDGES_PER_DIRECTION as u64,
            ),
        )
    }

    use super::*;

    #[test]
    fn memories_inspect_derived_sections_unpublished() {
        use brain_core::{MemoryKind, SessionId, TrustTier};
        use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
        use brain_metadata::{InMemoryEntityKeys, RowScope};
        use brain_storage::SpaceIdentity;
        use redb::{Database, ReadableDatabase};
        use std::time::Duration;

        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [7; 16]);
        let generation = SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let keys = InMemoryEntityKeys::new([8; 32]);
        let txn = db.begin_write().unwrap();
        brain_metadata::tables::materialize_all_tables(&txn).unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(generation.namespace().as_bytes());
        owner[16..32].copy_from_slice(generation.space().0.as_bytes());
        owner[32..48].copy_from_slice(generation.generation().as_bytes());
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        let text = "Cedar maple cedar";
        let mut first = None;
        for slot in 1..=10 {
            let row = MemoryMetadata::new_active(
                MemoryId::pack(7, slot, 1),
                scope.namespace(),
                scope.space(),
                SessionId(1),
                slot,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                text.len() as u32,
                11,
            );
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            put_text_keyed(&txn, Some(&keys), &keying, row.memory_id(), text.as_bytes()).unwrap();
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(row.memory_id_bytes, &row)
                .unwrap();
            if slot == 1 {
                first = Some(row);
            }
        }
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let snapshot = MemoryLifecycleRead::new(
            &txn,
            scope,
            generation,
            &keys,
            20,
            ForgetGrace::new(Duration::from_nanos(10)).unwrap(),
        );
        let response = snapshot
            .inspect(&first.unwrap(), 20, NonZeroUsize::MIN, None)
            .unwrap();
        assert_eq!(response.text, text);
        assert_eq!(response.keywords.unwrap().total, Some(2));
        assert_eq!(response.exchange.unwrap().total, Some(1));
        assert_eq!(response.statements.unwrap().total, Some(0));
        assert!(response.entities.is_none());
        assert!(response.relations.is_none());
        assert_eq!(response.links.total, None);
        assert!(response.pending.contains(&MemoryInspectSectionName::Links));
        assert!(response
            .pending
            .contains(&MemoryInspectSectionName::Indexing));
        assert_eq!(
            response.indexing.unwrap().rows[0].state,
            MemoryPipelineWire::Unknown {
                reason: UnknownReason::Rebuilding
            },
        );
    }

    #[test]
    fn memories_inspect_statement_details() {
        use brain_core::{ExtractorId, MemoryKind, SessionId, StatementId, TrustTier};
        use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
        use brain_metadata::space_stats::initialize_empty_derived_stats;
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        use brain_metadata::tables::memory_artifacts::{ArtifactQuestion, ArtifactQuestionAnswer};
        use brain_metadata::tables::memory_payload::{
            put_artifact_questions, put_text_keyed, MemoryKeying,
        };
        use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
        use brain_metadata::{
            commit_space_derivation, DerivationOrigin, DerivationSettlement, DerivedGraph,
            DerivedStatement, InMemoryEntityKeys, OccurrenceCandidate, OccurrenceModality,
            OccurrencePolarity, OccurrenceProjection, OccurrenceTime, RowScope, SpaceDerivation,
            SpaceDerivationCorruption, SpaceDerivationError, StatementWriteTransaction,
            TemporalKind,
        };
        use brain_storage::{wal::Lsn, SpaceIdentity};
        use redb::{Database, ReadableDatabase, TableDefinition};
        use std::time::Duration;

        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [7; 16]);
        let generation = SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let keys = InMemoryEntityKeys::new([8; 32]);
        let text = "Zoe reports Alice catalogued gems in Lyon yesterday.";
        let span = |quote| SourceSpan::locate(text, quote).unwrap();
        let memory = MemoryId::pack(7, 1, 1);
        let session = SessionId(1);
        let statement = StatementId::from_bytes([3; 16]);
        let local_id = 1;
        let row = MemoryMetadata::new_active(
            memory,
            scope.namespace(),
            scope.space(),
            session,
            1,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            text.len() as u32,
            11,
        );
        let txn = db.begin_write().unwrap();
        brain_metadata::tables::materialize_all_tables(&txn).unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(generation.namespace().as_bytes());
        owner[16..32].copy_from_slice(generation.space().0.as_bytes());
        owner[32..48].copy_from_slice(generation.generation().as_bytes());
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                &SpaceMetadata::new(11, String::new(), None),
            )
            .unwrap();
        initialize_empty_derived_stats(&txn, scope, generation).unwrap();
        let keying = MemoryKeying::of_row(scope, &row).unwrap();
        put_text_keyed(&txn, Some(&keys), &keying, memory, text.as_bytes()).unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(row.memory_id_bytes, &row)
            .unwrap();
        txn.commit().unwrap();

        let question = "Where did Alice catalogue gems?";
        let assertion = OccurrenceAssertion::cite(
            OccurrenceCandidate {
                local_id,
                kind: OccurrenceKind::Occurrence,
                predicate: "archive:catalogued".into(),
                modality: OccurrenceModality::Asserted,
                polarity: OccurrencePolarity::Affirmed,
                reporter: Some("Zoe".into()),
                evidence: text.into(),
                time: Some(OccurrenceTime {
                    kind: TemporalKind::Point,
                    precision: TimePrecision::Day,
                    raw: "yesterday".into(),
                    reference_turn: None,
                    reference_unix_nanos: None,
                    start_unix_nanos: Some(10),
                    end_unix_nanos: None,
                }),
                numbers: Vec::new(),
                questions: vec![question.into()],
                plan_status: None,
            },
            text,
            vec![
                (OccurrenceRole::Actor, span("Alice")),
                (OccurrenceRole::Theme, span("gems")),
                (OccurrenceRole::Place, span("Lyon")),
            ],
        )
        .unwrap();
        let older = StatementId::from_bytes([2; 16]);
        let older_assertion = OccurrenceAssertion::cite(
            OccurrenceCandidate {
                local_id: local_id + 1,
                kind: OccurrenceKind::Occurrence,
                predicate: "archive:reported".into(),
                modality: OccurrenceModality::Asserted,
                polarity: OccurrencePolarity::Affirmed,
                reporter: None,
                evidence: text.into(),
                time: None,
                numbers: Vec::new(),
                questions: Vec::new(),
                plan_status: None,
            },
            text,
            vec![(OccurrenceRole::Actor, span("Zoe"))],
        )
        .unwrap();
        let documents = [(statement, &assertion), (older, &older_assertion)]
            .into_iter()
            .map(|(id, assertion)| {
                DerivedStatement::occurrence_document(id, assertion, text, ExtractorId::default())
                    .unwrap()
            })
            .collect();
        let graph = DerivedGraph::new(vec![], documents, vec![])
            .unwrap()
            .with_occurrences(vec![
                OccurrenceProjection::new(statement, assertion, text, |_| None),
                OccurrenceProjection::new(older, older_assertion, text, |_| None),
            ])
            .unwrap();
        let derivation = SpaceDerivation::new(
            generation,
            scope.namespace(),
            DerivationOrigin::Extraction { memory_id: memory },
            None,
            session,
            15,
            DerivationSettlement::Graph(graph),
        )
        .unwrap();
        commit_space_derivation(
            StatementWriteTransaction::begin(&db, None).unwrap(),
            &derivation,
            &keys,
            Lsn(2),
        )
        .unwrap();

        let txn = db.begin_write().unwrap();
        put_artifact_questions(
            &txn,
            Some(&keys),
            &keying,
            Lsn(2),
            vec![ArtifactQuestion {
                ordinal: 0,
                text: "In which city?".into(),
                source: ArtifactQuestionSource::Turn,
                answer: Some(ArtifactQuestionAnswer::new(span("Lyon"), statement)),
            }],
        )
        .unwrap();
        txn.commit().unwrap();

        let inspect = |scope| {
            let txn = db.begin_read().unwrap();
            let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
            let snapshot = MemoryLifecycleRead::new(&txn, scope, generation, &keys, 20, grace);
            let visible = visible_memory_in(&txn, scope, memory, 20, grace, &keys)
                .map_err(|error| visibility_error(memory, error))?;
            snapshot.inspect_requested(
                visible.row(),
                None,
                NonZeroUsize::MIN,
                HistoryRetention::default(),
            )
        };
        assert!(matches!(
            inspect(RowScope::from_bytes(scope.namespace_id, [8; 16])),
            Err(OpError::NotFound { what: "memory", .. })
        ));
        let response = inspect(scope).unwrap();
        let statements = response.statements.unwrap();
        assert_eq!(statements.total, Some(2));
        assert_eq!(statements.rows.len(), 1);
        let fact = &statements.rows[0];
        assert_eq!(fact.id, statement.to_bytes());
        assert!(older.to_bytes() < fact.id);
        assert_eq!(fact.templated_questions, [question]);
        assert_eq!(
            fact.occurrence.as_ref().unwrap(),
            &InspectOccurrenceWire {
                kind: "occurrence".into(),
                actor: Some("Alice".into()),
                object: Some("gems".into()),
                place: Some("Lyon".into()),
                reporter: Some("Zoe".into()),
                time: Some(InspectOccurrenceTimeWire {
                    value: Some(10),
                    precision: "day".into(),
                    raw: Some("yesterday".into()),
                }),
                role_ranges: BTreeMap::from([
                    (
                        "actor".into(),
                        vec![InspectTextRangeWire { start: 12, end: 17 }]
                    ),
                    (
                        "theme".into(),
                        vec![InspectTextRangeWire { start: 29, end: 33 }]
                    ),
                    (
                        "place".into(),
                        vec![InspectTextRangeWire { start: 37, end: 41 }]
                    ),
                ]),
            }
        );
        let questions = response.questions.unwrap();
        assert_eq!(questions.rows.len(), 1);
        assert_eq!(questions.rows[0].text, "In which city?");
        assert!(matches!(
            questions.rows[0].source,
            MatchedQuestionSourceWire::Turn
        ));
        assert_eq!(
            questions.rows[0].answer_range,
            Some(InspectTextRangeWire { start: 37, end: 41 }),
        );

        let txn = db.begin_write().unwrap();
        let assertions: TableDefinition<([u8; 16], u16), &[u8]> =
            TableDefinition::new("occurrence_assertions");
        assert!(txn
            .open_table(assertions)
            .unwrap()
            .insert((memory.to_be_bytes(), local_id), b"invalid".as_slice())
            .unwrap()
            .is_some());
        txn.commit().unwrap();
        assert!(matches!(
            inspect(scope),
            Err(OpError::RecallRecords(ResidentSpaceRecordsError::Derivation(
                SpaceDerivationError::Corruption(SpaceDerivationCorruption::OccurrenceStatement(id))
            ))) if id == statement
        ));
    }

    #[test]
    fn memories_inspect_as_of_sections() {
        assert_as_of_sections(EdgeKind::Supports);
    }

    #[test]
    fn memories_inspect_asof_symmetric_links_once() {
        assert_as_of_sections(EdgeKind::Contradicts);
    }

    fn inspect_fixture() -> (
        redb::Database,
        brain_metadata::RowScope,
        brain_storage::SpaceIdentity,
        brain_metadata::InMemoryEntityKeys,
    ) {
        use brain_core::{MemoryKind, SessionId, TrustTier};
        use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
        use brain_metadata::space_stats::initialize_empty_derived_stats;
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
        use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
        use brain_metadata::{InMemoryEntityKeys, RowScope};
        use brain_storage::SpaceIdentity;
        use redb::Database;

        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let scope = RowScope::from_bytes(7, [7; 16]);
        let generation = SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let keys = InMemoryEntityKeys::new([8; 32]);
        let txn = db.begin_write().unwrap();
        brain_metadata::tables::materialize_all_tables(&txn).unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(generation.namespace().as_bytes());
        owner[16..32].copy_from_slice(generation.space().0.as_bytes());
        owner[32..48].copy_from_slice(generation.generation().as_bytes());
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                &SpaceMetadata::new(11, String::new(), None),
            )
            .unwrap();
        initialize_empty_derived_stats(&txn, scope, generation).unwrap();
        let text = "Cedar maple cedar";

        for slot in 1..=10 {
            let row = MemoryMetadata::new_active(
                MemoryId::pack(7, slot, 1),
                scope.namespace(),
                scope.space(),
                SessionId(1),
                slot,
                1,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                text.len() as u32,
                11,
            );
            let keying = MemoryKeying::of_row(scope, &row).unwrap();
            put_text_keyed(&txn, Some(&keys), &keying, row.memory_id(), text.as_bytes()).unwrap();
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(row.memory_id_bytes, &row)
                .unwrap();
        }
        txn.commit().unwrap();
        (db, scope, generation, keys)
    }

    #[test]
    fn memories_inspect_current_symmetric_links_once() {
        use brain_core::NodeRef;
        use brain_metadata::tables::edge::{zero_disambiguator, ScopedEdgeWriter};
        use redb::ReadableDatabase;
        use std::num::{NonZeroU32, NonZeroU64};
        use std::time::Duration;

        let (db, scope, generation, keys) = inspect_fixture();
        let anchor = MemoryId::pack(7, 1, 1);
        let peers = [2, 3, 4].map(|slot| MemoryId::pack(7, slot, 1));
        let directed = MemoryId::pack(7, 5, 1);
        let txn = db.begin_write().unwrap();
        let writer = ScopedEdgeWriter::new(&txn, scope, generation).unwrap();
        let link = |source, kind, target| {
            writer
                .link(
                    NodeRef::Memory(source),
                    EdgeKindRef::Builtin(kind),
                    NodeRef::Memory(target),
                    zero_disambiguator(),
                    &EdgeData::new(0.75, brain_core::EdgeOrigin::Explicit as u8, 0, 20),
                )
                .unwrap();
        };
        link(anchor, EdgeKind::Contradicts, peers[0]);
        link(peers[1], EdgeKind::Contradicts, anchor);
        link(anchor, EdgeKind::Contradicts, peers[2]);
        link(directed, EdgeKind::Supports, anchor);
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let now = 41;
        let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
        let snapshot = MemoryLifecycleRead::new(&txn, scope, generation, &keys, now, grace);
        let visible = visible_memory_in(&txn, scope, anchor, now, grace, &keys).unwrap();
        let retention =
            HistoryRetention::new(NonZeroU32::new(16).unwrap(), NonZeroU64::new(25).unwrap());

        // Symmetric mirrors do not consume the incoming cap.
        for symmetric_limit in [2, 3] {
            let links = snapshot
                .inspect_requested(
                    visible.row(),
                    None,
                    NonZeroUsize::new(symmetric_limit).unwrap(),
                    retention,
                )
                .unwrap()
                .links;
            assert_eq!(links.total, Some(4));
            assert_eq!(links.truncated, symmetric_limit < peers.len());
            let expected: Vec<_> = peers[..symmetric_limit]
                .iter()
                .map(|peer| (peer.raw(), EdgeDirectionWire::Outgoing))
                .chain([(directed.raw(), EdgeDirectionWire::Incoming)])
                .collect();
            let actual: Vec<_> = links
                .rows
                .iter()
                .map(|edge| (edge.peer, edge.direction))
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn memories_inspect_link_visits_follow_cap_and_retained_deltas() {
        use brain_core::{EdgeOrigin, NodeRef};
        use brain_metadata::tables::edge::ScopedEdgeWriter;
        use brain_metadata::tables::memory::{flags, MEMORIES_TABLE};
        use brain_metadata::{
            append_history, HistoryChange, HistoryEvent, HistoryLinkKey, HistoryLinkState,
        };
        use redb::ReadableDatabase;
        use std::num::{NonZeroU32, NonZeroU64};
        use std::time::Duration;

        let memory = |slot| MemoryId::pack(7, slot, 1);
        let anchor = memory(1);
        let changed = memory(2);
        let peer = memory(3);
        let now = 40;
        let retention =
            HistoryRetention::new(NonZeroU32::new(16).unwrap(), NonZeroU64::new(40).unwrap());
        let grace = ForgetGrace::new(Duration::from_nanos(20)).unwrap();
        let before = HistoryLinkState {
            weight: 0.25,
            origin: EdgeOrigin::Explicit,
            created_at: 20,
            valid_from: None,
            valid_to: None,
        };
        let symmetric = HistoryLinkKey {
            source: peer,
            target: anchor,
            kind: EdgeKindRef::Builtin(EdgeKind::Contradicts),
        };
        let directed = HistoryLinkKey {
            source: anchor,
            target: changed,
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
        };
        let event = |change| HistoryEvent {
            change,
            actor: None,
            by_memory: None,
        };
        let mut work_by_size = Vec::new();

        for last_slot in [6, 10] {
            let (db, scope, generation, keys) = inspect_fixture();
            let txn = db.begin_write().unwrap();
            let write_link = |txn: &redb::WriteTransaction, link: HistoryLinkKey, weight| {
                ScopedEdgeWriter::new(txn, scope, generation)
                    .unwrap()
                    .link(
                        NodeRef::Memory(link.source),
                        link.kind,
                        NodeRef::Memory(link.target),
                        zero_disambiguator(),
                        &EdgeData::new(weight, EdgeOrigin::Explicit as u8, 0, 20),
                    )
                    .unwrap();
            };
            write_link(&txn, symmetric, before.weight);
            write_link(&txn, directed, before.weight);
            write_link(
                &txn,
                HistoryLinkKey {
                    source: memory(4),
                    target: anchor,
                    kind: EdgeKindRef::Builtin(EdgeKind::Supports),
                },
                0.5,
            );
            for slot in 5..=last_slot {
                write_link(
                    &txn,
                    HistoryLinkKey {
                        target: memory(slot),
                        ..directed
                    },
                    0.5,
                );
            }
            txn.commit().unwrap();

            let transition_peer = |active, at, lsn| {
                let txn = db.begin_write().unwrap();
                {
                    let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                    let id = peer.to_be_bytes();
                    let mut row = memories.get(id).unwrap().unwrap().value();
                    row.set_flag(flags::ACTIVE, active);
                    row.tombstoned_at_unix_nanos = (!active).then_some(at);
                    memories.insert(id, row).unwrap();
                }
                ScopedEdgeWriter::new(&txn, scope, generation)
                    .unwrap()
                    .refresh_memory_link_visibility(peer)
                    .unwrap();
                append_history(
                    &txn,
                    peer,
                    at,
                    lsn,
                    &[event(if active {
                        HistoryChange::Restored
                    } else {
                        HistoryChange::Forgotten(brain_metadata::HistoryForgetMode::Soft)
                    })],
                    retention,
                )
                .unwrap();
                append_history(
                    &txn,
                    anchor,
                    at,
                    lsn,
                    &[event(HistoryChange::LinkVisibility {
                        link: symmetric,
                        before: (!active).then_some(before),
                    })],
                    retention,
                )
                .unwrap();
                txn.commit().unwrap();
            };
            let inspect = |at, limit| {
                let txn = db.begin_read().unwrap();
                let snapshot = MemoryLifecycleRead::new(&txn, scope, generation, &keys, now, grace);
                let anchor = visible_memory_in(&txn, scope, anchor, now, grace, &keys).unwrap();
                let page = snapshot
                    .inspect_requested(
                        anchor.row(),
                        at,
                        NonZeroUsize::new(limit).unwrap(),
                        retention,
                    )
                    .unwrap()
                    .links;
                (page, snapshot.link_visits.get())
            };

            transition_peer(false, 25, 1);
            let (hidden, hidden_work) = inspect(None, 1);
            assert_eq!(hidden.total, Some(last_slot - 2));
            assert!(hidden.truncated);
            let (past, forgotten_work) = inspect(Some(20), 1);
            assert_eq!(past.total, Some(last_slot - 1));
            assert_eq!(past.rows[0].peer, changed.raw());
            assert_eq!(past.rows[1].direction, EdgeDirectionWire::Incoming);
            assert!(past.truncated);
            let (past_full, _) = inspect(Some(20), 10);
            assert!(past_full.rows.iter().any(|edge| edge.peer == peer.raw()));
            assert!(!past_full.truncated);

            transition_peer(true, 30, 2);
            let txn = db.begin_write().unwrap();
            write_link(&txn, directed, 0.75);
            append_history(
                &txn,
                anchor,
                35,
                3,
                &[event(HistoryChange::Linked {
                    link: directed,
                    before: Some(before),
                })],
                retention,
            )
            .unwrap();
            txn.commit().unwrap();

            let (current, current_work) = inspect(None, 1);
            assert_eq!(current.total, Some(last_slot - 1));
            assert_eq!(current.rows[0].weight, 0.75);
            let (during_forget, restored_work) = inspect(Some(25), 1);
            assert_eq!(during_forget.total, hidden.total);
            assert_eq!(during_forget.rows[0].weight, before.weight);
            let (before_forget, rewind_work) = inspect(Some(20), 1);
            assert_eq!(before_forget.total, current.total);
            assert_eq!(before_forget.rows[0].weight, before.weight);
            assert_eq!(current_work, 3);
            assert_eq!(hidden_work, 3);
            assert!(forgotten_work <= 5);
            assert!(restored_work <= 8);
            assert!(rewind_work <= 9);
            let txn = db.begin_write().unwrap();
            brain_metadata::apply_memory_count_delta(
                &txn,
                scope,
                generation,
                anchor,
                brain_metadata::MemoryCountDelta::new(-1, 0, 0, 0, 0),
            )
            .unwrap();
            txn.commit().unwrap();
            let (dirty, dirty_work) = inspect(Some(25), 1);
            assert_eq!(dirty.total, None);
            assert!(dirty.truncated);
            assert_eq!(dirty.rows[0].weight, before.weight);
            assert!(dirty_work <= 9);
            work_by_size.push([
                current_work,
                hidden_work,
                forgotten_work,
                restored_work,
                rewind_work,
                dirty_work,
            ]);
        }
        assert_eq!(work_by_size[0], work_by_size[1]);
    }

    fn assert_as_of_sections(kind: EdgeKind) {
        use brain_core::{EdgeOrigin, NodeRef};
        use brain_metadata::{
            append_history, HistoryChange, HistoryEvent, HistoryLinkKey, HistoryLinkState,
            HistoryRelation,
        };
        use redb::ReadableDatabase;
        use std::num::{NonZeroU32, NonZeroU64};
        use std::time::Duration;

        let (db, scope, generation, keys) = inspect_fixture();
        let txn = db.begin_write().unwrap();
        let anchor = MemoryId::pack(7, 1, 1);
        let peers = [MemoryId::pack(7, 2, 1), MemoryId::pack(7, 3, 1)];
        let retention =
            HistoryRetention::new(NonZeroU32::new(16).unwrap(), NonZeroU64::new(25).unwrap());
        let event = |change| HistoryEvent {
            change,
            actor: None,
            by_memory: None,
        };
        let append = |at, position, events: &[HistoryEvent]| {
            append_history(&txn, anchor, at, position, events, retention).unwrap();
        };
        append(11, 1, &[event(HistoryChange::Stored)]);
        append(15, 2, &[event(HistoryChange::Reextracted)]);
        let links = peers.map(|target| HistoryLinkKey {
            source: anchor,
            target,
            kind: EdgeKindRef::Builtin(kind),
        });
        let relations = [[1; 16], [2; 16]].map(|id| HistoryRelation {
            id,
            source: NodeRef::Entity(EntityId::from_bytes([3; 16])),
            target: NodeRef::Entity(EntityId::from_bytes([4; 16])),
            relation_type_id: 5,
            valid_from: Some(18),
            valid_to: None,
            superseded_by: None,
        });
        let mut added = links
            .map(|link| event(HistoryChange::Linked { link, before: None }))
            .to_vec();
        added.extend(relations.map(|relation| event(HistoryChange::RelationAdded(relation.id))));
        append(20, 3, &added);
        let mut removed = links
            .map(|link| {
                event(HistoryChange::Unlinked {
                    link,
                    before: HistoryLinkState {
                        weight: 0.75,
                        origin: EdgeOrigin::Explicit,
                        created_at: 20,
                        valid_from: None,
                        valid_to: None,
                    },
                })
            })
            .to_vec();
        removed
            .extend(relations.map(|relation| event(HistoryChange::RelationTombstoned(relation))));
        append(30, 4, &removed);
        txn.commit().unwrap();

        let txn = db.begin_read().unwrap();
        let now = 41;
        let grace = ForgetGrace::new(Duration::from_nanos(10)).unwrap();
        let snapshot = MemoryLifecycleRead::new(&txn, scope, generation, &keys, now, grace);
        let visible = visible_memory_in(&txn, scope, anchor, now, grace, &keys).unwrap();
        let inspect =
            |at| snapshot.inspect_requested(visible.row(), Some(at), NonZeroUsize::MIN, retention);

        for at in [10, 42, 14] {
            assert!(
                matches!(inspect(at), Err(OpError::InvalidField { field, .. }) if field == "as_of")
            );
        }
        for at in [15, 19, 30, now] {
            let response = inspect(at).unwrap();
            assert_eq!(response.links.total, Some(0));
            assert_eq!(response.relations.unwrap().total, Some(0));
        }
        let response = inspect(20).unwrap();
        assert_eq!(response.links.total, Some(2));
        assert!(response.links.truncated);
        assert_eq!(response.links.rows.len(), 1);
        assert_eq!(response.links.rows[0].peer, peers[0].raw());
        assert_eq!(response.links.rows[0].weight, 0.75);
        assert_eq!(response.links.rows[0].created_at_unix_nanos, 20);
        let full = snapshot
            .inspect_requested(
                visible.row(),
                Some(20),
                NonZeroUsize::new(peers.len()).unwrap(),
                retention,
            )
            .unwrap()
            .links;
        assert_eq!(full.total, Some(2));
        assert!(!full.truncated);
        assert_eq!(full.rows.len(), peers.len());
        for (edge, peer) in full.rows.iter().zip(peers) {
            assert_eq!(edge.peer, peer.raw());
            assert_eq!(edge.direction, EdgeDirectionWire::Outgoing);
        }
        let relations = response.relations.unwrap();
        assert_eq!(relations.total, Some(2));
        assert!(relations.truncated);
        assert_eq!(relations.rows.len(), 1);
        assert_eq!(relations.rows[0].id, [1; 16]);
        assert_eq!(relations.rows[0].valid_from, 18);
    }

    /// `edge_kind_to_wire` must agree with the two enums' discriminants.
    ///
    /// The mapping is written out by hand so that adding a kind fails to
    /// compile rather than shifting numbers silently. This asserts the hand
    /// mapping is also *correct*: a transposed arm would compile fine and
    /// quietly relabel every edge a client reads — a `contradicts` edge
    /// arriving as `supports` inverts its meaning.
    #[test]
    fn edge_kind_mapping_preserves_the_discriminant() {
        let all = [
            EdgeKind::Caused,
            EdgeKind::FollowedBy,
            EdgeKind::DerivedFrom,
            EdgeKind::SimilarTo,
            EdgeKind::Contradicts,
            EdgeKind::Supports,
            EdgeKind::References,
            EdgeKind::PartOf,
        ];
        for kind in all {
            let wire = edge_kind_to_wire(kind);
            assert_eq!(
                kind as u8, wire as u8,
                "{kind:?} mapped to {wire:?}, which has a different discriminant",
            );
        }
        // And the arms are distinct — a duplicated arm would pass the check
        // above for one kind while losing another.
        let mapped: Vec<u8> = all.iter().map(|k| edge_kind_to_wire(*k) as u8).collect();
        let mut sorted = mapped.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            all.len(),
            "mapping is not injective: {mapped:?}"
        );
    }

    fn edge_row(slot: u128) -> (EdgeKind, MemoryId, EdgeData) {
        (
            EdgeKind::Caused,
            MemoryId::from_raw(slot),
            EdgeData::new(0.5, 1, 2, slot as u64),
        )
    }

    /// A complete page: every admitted edge fit, so `total` matches `rows`.
    fn edge_page(rows: Vec<(EdgeKind, MemoryId, EdgeData)>) -> MemoryEdgePage {
        let total = rows.len() as u64;
        MemoryEdgePage { rows, total }
    }

    /// The page a capped read returns when `admitted` edges were anchored at
    /// the memory: the first [`MAX_EDGES_PER_DIRECTION`] rows, and a `total`
    /// that still counts the ones the read declined to materialise.
    fn capped_page(admitted: Vec<(EdgeKind, MemoryId, EdgeData)>) -> MemoryEdgePage {
        let total = admitted.len() as u64;
        let rows = admitted
            .into_iter()
            .take(MAX_EDGES_PER_DIRECTION)
            .collect::<Vec<_>>();
        MemoryEdgePage { rows, total }
    }

    #[test]
    fn an_edge_set_within_the_cap_is_returned_whole() {
        let outgoing = [edge_row(1), edge_row(2), edge_row(3)];
        let incoming = [edge_row(4), edge_row(5)];

        let MemoryInspectSection {
            rows: edges,
            total,
            truncated,
        } = bounded_edges(edge_page(outgoing.to_vec()), edge_page(incoming.to_vec()));

        assert_eq!(edges.len(), 5);
        assert!(edges[..3]
            .iter()
            .all(|edge| edge.direction == EdgeDirectionWire::Outgoing));
        assert!(edges[3..]
            .iter()
            .all(|edge| edge.direction == EdgeDirectionWire::Incoming));
        assert_eq!(total, Some(5));
        assert!(!truncated);
    }

    /// A flooded direction cannot starve the other, because a reader who sees
    /// no incoming edges concludes the memory has none.
    #[test]
    fn each_direction_is_capped_independently() {
        let outgoing: Vec<_> = (0..(MAX_EDGES_PER_DIRECTION + 44))
            .map(|slot| edge_row(slot as u128))
            .collect();
        let incoming: Vec<_> = (1000..1005).map(edge_row).collect();

        let MemoryInspectSection {
            rows: edges,
            truncated,
            ..
        } = bounded_edges(capped_page(outgoing), capped_page(incoming));

        assert_eq!(
            edges
                .iter()
                .filter(|edge| edge.direction == EdgeDirectionWire::Outgoing)
                .count(),
            MAX_EDGES_PER_DIRECTION
        );
        assert_eq!(
            edges
                .iter()
                .filter(|edge| edge.direction == EdgeDirectionWire::Incoming)
                .count(),
            5
        );
        assert!(truncated);
    }

    /// The caller can always tell a partial view from a complete one.
    #[test]
    fn the_total_count_reports_the_edges_left_out() {
        let outgoing: Vec<_> = (0..(MAX_EDGES_PER_DIRECTION + 1))
            .map(|slot| edge_row(slot as u128))
            .collect();
        let incoming: Vec<_> = (1000..(1000 + MAX_EDGES_PER_DIRECTION + 2))
            .map(|slot| edge_row(slot as u128))
            .collect();

        let MemoryInspectSection {
            rows: edges,
            total,
            truncated,
        } = bounded_edges(capped_page(outgoing), capped_page(incoming));

        assert_eq!(edges.len(), 2 * MAX_EDGES_PER_DIRECTION);
        assert_eq!(total, Some((2 * MAX_EDGES_PER_DIRECTION + 3) as u64));
        assert!(truncated);
    }

    #[test]
    fn an_edge_wire_carries_every_field_of_its_row() {
        let mut row = edge_row(42);
        row.0 = EdgeKind::Supports;
        row.2.weight = 0.9375;
        row.2.created_at_unix_nanos = 987654321;
        row.2.annotation = Some("diagnostic edge".to_owned());

        let MemoryInspectSection {
            rows: edges,
            total,
            truncated,
        } = bounded_edges(edge_page(vec![row]), edge_page(Vec::new()));
        let edge = &edges[0];

        assert_eq!(edge.kind, EdgeKindWire::Supports);
        assert_eq!(edge.direction, EdgeDirectionWire::Outgoing);
        assert_eq!(edge.peer, 42);
        assert_eq!(edge.weight, 0.9375);
        assert_eq!(edge.created_at_unix_nanos, 987654321);
        assert_eq!(edge.annotation.as_deref(), Some("diagnostic edge"));
        assert_eq!(total, Some(1));
        assert!(!truncated);
    }
}
