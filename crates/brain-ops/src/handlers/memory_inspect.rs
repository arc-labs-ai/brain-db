//! `MEMORY_INSPECT` handler — return the durable write-artifact bundle for one
//! memory, so any memory can be inspected in a friendly per-stage view (not just
//! the one just written via the ENCODE trace).
//!
//! Read-only. It resolves the memory under the caller's `(namespace, space)`
//! scope, then returns the memory text plus the stored artifact bundle.
//!
//! An id that does not exist, is forgotten (soft or hard) — or belongs to
//! another `(namespace, space)`, which is deliberately indistinguishable to
//! this caller — is `MemoryNotFound`, the same `NotFound` category every sibling read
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

use brain_core::nodes::relation::ValidityFilter;
use brain_core::{EdgeKind, EdgeKindRef, EntityId, MemoryId, RelationId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::entity::{
    ops::{entity_identity_get, entity_rendered_name},
    types::EntityTypeQnames,
};
use brain_metadata::query_access::{MemoryRead, ReadAdmission, ScopedRead, ScopedReadError};
use brain_metadata::relation::{
    ops::{current_relations_for_memory, relation_contributor_admitted},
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
use brain_metadata::tables::memory_artifacts::{ArtifactSection, ArtifactSectionData, SourceSpan};
use brain_metadata::tables::relation::{
    relation_from_metadata, RelationMetadata, CURRENT_RELATIONS_BY_MEMORY,
};
use brain_metadata::{
    ArtifactReader, GenerationReadKeys, HistoryEntry, HistoryPosition, HistoryRetention,
    HistorySection, HistorySnapshot, HistoryStoreError, PipelineStageState, RelatedCursor,
    RelatedGroup, RelatedReadError, RowVisibility, Stage, TextReader, VersionRead,
    VersionStoreError,
};
use brain_planner::executor::ResidentSpaceRead;
use brain_protocol::envelope::response::EncodeStageArtifact;
use brain_protocol::ops::memory::InspectDerivationTiming;
use brain_protocol::ops::memory::{
    ExchangeMember, InspectEntityWire, InspectIndexHoldsWire, InspectIndexNameWire,
    InspectIndexWire, InspectKeywordWire, InspectQuestionWire, InspectRelationStateWire,
    InspectRelationWire, InspectStatementWire, InspectTextRangeWire, MatchedQuestionSourceWire,
    MemoryHistoryEntry, MemoryHistoryKind, MemoryHistoryRequest, MemoryHistoryResponse,
    MemoryLifecycleWire, MemoryPipelineWire, MemoryRelatedGroup, MemoryRelatedGroupKind,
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
use crate::memory_artifact::{
    InspectArtifactProjection, InspectArtifactSource, InspectPageRequest,
};

use super::memory_detail::{memory_detail_in, visible_memory_in, MemoryDetailError};

const MAX_ENTITIES: usize = 200;
const MAX_RELATIONS: usize = 200;
const MAX_LINKS_PER_DIRECTION: NonZeroUsize = NonZeroUsize::new(256).unwrap();
const MAX_KEYWORD_TERMS: usize = 512;

/// What an inspection reads beside the request: the clock and restore window
/// the lifecycle is judged at, the history retention, and the traced page of
/// assertion and receipt rows when the caller asked for one.
pub struct InspectContext<'a> {
    pub now: u64,
    pub grace: ForgetGrace,
    pub retention: HistoryRetention,
    pub page: Option<InspectPageRequest>,
    pub lexical: Option<&'a dyn brain_index::LexicalRetriever>,
}

/// Project an inspection through one read permit on the caller's generation:
/// the memory's sections, and on traced reads its source context, one page of
/// assertion and receipt rows, and the diagnostic sections.
pub fn inspect_resident(
    request: MemoryInspectRequest,
    resident: &ResidentSpaceRead,
    keys: &GenerationReadKeys,
    context: InspectContext<'_>,
    derivation_timing: impl FnOnce(u64) -> Option<InspectDerivationTiming>,
) -> Result<MemoryInspectResponse, OpError> {
    let InspectContext {
        now,
        grace,
        retention,
        page,
        lexical,
    } = context;
    let limit = NonZeroUsize::new(request.section_limit.unwrap_or(50) as usize)
        .filter(|limit| limit.get() <= 200)
        .ok_or_else(|| {
            lifecycle_field("section_limit", "section_limit must be between 1 and 200")
        })?;
    resident.with_scoped_snapshot(lifecycle_storage, |txn, scope| {
        let memory = MemoryId::from_raw(request.memory_id);
        let snapshot = MemoryLifecycleRead::new(txn, scope, resident.identity(), keys, now, grace);
        let visible = visible_memory_in(txn, scope, memory, now, grace, keys)
            .and_then(|visible| match visible.lifecycle() {
                MemoryLifecycleWire::Forgotten { .. } => Err(MemoryDetailError::NotFound),
                _ => Ok(visible),
            })
            .map_err(|error| visibility_error(memory, error))?;
        let row = visible.row();
        let mut response = snapshot.inspect_requested(row, request.as_of, limit, retention)?;
        if request.include.contains(&MemoryInspectInclude::Vector) {
            let (vector, _) = resident.with_frame_reader(txn, 0, |reader| reader.read(row, keys));
            if let Some(vector) = vector.map_err(lifecycle_storage)? {
                response.artifact.vector = vector.to_vec();
            }
        }
        if let Some(page) = page {
            let InspectArtifactProjection {
                source_context,
                assertion_inspect,
                mut diagnostics,
            } = InspectArtifactSource::new(
                txn,
                scope,
                resident.identity(),
                keys,
                row,
                &response.text,
            )
            .project(&mut response.artifact, lexical, page)?;
            diagnostics.derivation_timing = derivation_timing(row.encoded_at_lsn);
            response.source_context = source_context.as_ref().map(Into::into);
            response.assertion_inspect = assertion_inspect;
            response.diagnostics = Some(diagnostics);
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
        EdgeKind::Supersedes => EdgeKindWire::Supersedes,
        EdgeKind::ContinuedBy => EdgeKindWire::ContinuedBy,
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

    /// The tag generation this read's snapshot keys the space under.
    fn tag_generation(&self) -> Result<brain_metadata::TagGeneration, OpError> {
        use brain_metadata::entity::rotation::TagSnapshot as _;
        self.txn
            .tag_generation(self.scope)
            .map_err(lifecycle_storage)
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
        let as_of = inspect_time(requested_at, row.ingested_at, self.now)?;
        let history = if requested_at.is_some() {
            let history =
                HistorySnapshot::open(self.txn, retention, self.now).map_err(lifecycle_storage)?;
            history
                .versions_at(self.scope, row.memory_id(), as_of)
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
        history: Option<&HistorySnapshot<'_>>,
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
        let questions = self.questions(row, limit)?;
        let statements = self.statements(memory, history.map(|_| as_of), limit)?;
        let exchange = self.exchange(row, &text, limit)?;
        let keywords = keywords(&text, limit);
        let counts = IndexCounts {
            terms: keywords.total,
            questions: questions.total,
            entities: entities.as_ref().and_then(|section| section.total),
            relations: relations.as_ref().and_then(|section| section.total),
            links: links.total,
        };
        let indexing = inspect_indexing(&detail.pipeline, detail.memory.pipeline, counts, limit);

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
            source_context: None,
            assertion_inspect: None,
            diagnostics: None,
        })
    }

    /// The questions the memory answers, from the generation's HyPE store.
    fn questions(
        &self,
        row: &MemoryMetadata,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectQuestionWire>, OpError> {
        let documents = brain_metadata::source_hype_questions(
            self.txn,
            self.generation,
            self.scope,
            row.memory_id(),
            row.subject(),
            self.keys,
        )
        .map_err(lifecycle_storage)?;
        let total = documents.len() as u64;
        let questions = documents
            .into_iter()
            .take(limit)
            .zip(0u32..)
            .map(|(document, ordinal)| InspectQuestionWire {
                ordinal,
                text: document.text().to_owned(),
                source: MatchedQuestionSourceWire::Hyde,
                answer_range: Some(inspect_text_range(document.span())),
            })
            .collect();
        Ok(counted(questions, total))
    }

    /// Every readable statement the memory evidences, recorded by `as_of`,
    /// each with its state at `as_of`; the total equals the list count.
    fn statements(
        &self,
        memory: MemoryId,
        cutoff: Option<u64>,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectStatementWire>, OpError> {
        let admission = ReadAdmission::for_payloads(self.keys, &|_, _| true, &|_| true);
        let read = ScopedRead::open(self.txn, self.scope, cutoff, None, admission)
            .map_err(scoped_history_error)?;
        let (statements, total) = read
            .statements_for_source(memory, limit)
            .map_err(scoped_history_error)?;
        let mut qnames = PredicateQnames::new();
        let rows = statements
            .into_iter()
            .map(|statement| {
                let view = StatementView::from_statement(
                    &statement,
                    qnames.resolve(self.txn, statement.predicate),
                );
                Ok(InspectStatementWire {
                    id: view.statement_id,
                    subject: view.subject,
                    predicate: view.predicate,
                    object: view.object,
                    polarity: view.polarity,
                    kind: view.kind,
                    confidence: view.confidence,
                    state: view.state,
                    valid_from: view.valid_from_unix_nanos,
                    valid_to: statement.valid_to_unix_nanos,
                    assertion_times: super::relation::cited_assertion_times(
                        self.txn,
                        brain_metadata::AssertionProjection::Statement(statement.id),
                        [memory],
                        brain_core::INLINE_EVIDENCE_CAP,
                    )?,
                    superseded_by: statement.superseded_by.map(|id| id.to_bytes()),
                    templated_questions: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>, OpError>>()?;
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
                        kind: entity.kind.map(String::from),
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
        history: Option<&HistorySnapshot<'_>>,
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
            let versions = history
                .versions_at(self.scope, memory, as_of)
                .map_err(inspect_history_error)?;
            let sources = MemoryRead::open(self.txn, self.scope, Some(as_of))
                .map_err(scoped_history_error)?;
            let relations =
                self.historical_relations(&versions, history, memory, as_of, limit.get())?;
            let outgoing = self.historical_links(
                history,
                &sources,
                memory,
                as_of,
                limit,
                MemoryLinkDirection::Outgoing,
            )?;
            let incoming = self.historical_links(
                history,
                &sources,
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
            let versions =
                VersionRead::open(self.txn, self.scope, None).map_err(lifecycle_storage)?;
            let mut qnames = RelationTypeQnames::new();
            for &id in page.ids().iter().take(relation_limit) {
                if let Some(row) = self.inspection_relation(&versions, id)? {
                    rows.push(self.inspection_relation_wire(id, &row, &mut qnames, memory)?);
                }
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

    fn inspection_relation(
        &self,
        versions: &VersionRead<'_>,
        id: RelationId,
    ) -> Result<Option<RelationMetadata>, OpError> {
        Ok(versions
            .read_relation(id, RowVisibility::Current, ValidityFilter::Any)
            .map_err(lifecycle_storage)?
            .filter(|row| relation_contributor_admitted(row, self.keys)))
    }

    fn inspection_relation_wire(
        &self,
        id: RelationId,
        row: &RelationMetadata,
        qnames: &mut RelationTypeQnames,
        memory: MemoryId,
    ) -> Result<InspectRelationWire, OpError> {
        let relation = relation_from_metadata(id, row);
        Ok(InspectRelationWire {
            id: id.to_bytes(),
            subject: relation.from_entity.to_bytes(),
            predicate: qnames.resolve(self.txn, relation.relation_type),
            object: relation.to_entity.to_bytes(),
            valid_from: relation.valid_from_unix_nanos,
            valid_to: relation.valid_to_unix_nanos,
            assertion_times: super::relation::cited_assertion_times(
                self.txn,
                brain_metadata::AssertionProjection::Relation(id),
                [memory],
                brain_protocol::ops::relation::MAX_RELATION_EVIDENCE_SOURCES,
            )?,
            state: InspectRelationStateWire::Active,
            polarity: brain_protocol::ops::relation::relation_polarity(relation.polarity),
        })
    }

    fn historical_relations(
        &self,
        versions: &VersionRead<'_>,
        history: &HistorySnapshot<'_>,
        memory: MemoryId,
        as_of: u64,
        limit: usize,
    ) -> Result<MemoryInspectSection<InspectRelationWire>, OpError> {
        let mut changed = BTreeMap::new();
        for entry in history
            .section_changes_since(memory, HistorySection::Relations, as_of)
            .map_err(inspect_history_error)?
        {
            let entry = entry.map_err(lifecycle_storage)?;
            if let Some((id, before)) = entry.event.change.relation_before(memory) {
                changed.insert(id, before.is_some());
            }
        }

        let mut total = 0;
        let mut rows = BTreeMap::new();
        let mut consider = |id| {
            if let Some(row) = self.inspection_relation(versions, RelationId::from(id))? {
                total += 1;
                retain_first(&mut rows, limit, id, row);
            }
            Ok::<_, OpError>(())
        };
        for (&id, &was_member) in &changed {
            if was_member {
                consider(id)?;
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
                for entry in index
                    .range(key([0; 16])..=key([u8::MAX; 16]))
                    .map_err(lifecycle_storage)?
                {
                    let (key, _) = entry.map_err(lifecycle_storage)?;
                    let id = key.value().3;
                    if !changed.contains_key(&id) {
                        consider(id)?;
                    }
                }
            }
            Err(redb::TableError::TableDoesNotExist(_)) => {}
            Err(error) => return Err(lifecycle_storage(error)),
        }
        let mut qnames = RelationTypeQnames::new();
        let rows = rows
            .into_iter()
            .map(|(id, row)| {
                self.inspection_relation_wire(RelationId::from(id), &row, &mut qnames, memory)
            })
            .collect::<Result<Vec<_>, OpError>>()?;
        Ok(counted(rows, total))
    }

    fn historical_links(
        &self,
        history: &HistorySnapshot<'_>,
        sources: &MemoryRead<'_>,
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
                        let active = self.link_endpoint_active_at(sources, memory)?;
                        historical_anchor = Some(active);
                        active
                    }
                };
                if anchor && (peer == memory || self.link_endpoint_active_at(sources, peer)?) {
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

        if !self.listed_peer(peer)? {
            return Ok(false);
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

    /// A peer that links and related groups list: visible in the caller's
    /// space and not forgotten. A peer that is gone, past its restore window,
    /// erased with its subject or forgotten is not listed; only a storage
    /// fault is an error.
    fn listed_peer(&self, peer: MemoryId) -> Result<bool, OpError> {
        match visible_memory_in(self.txn, self.scope, peer, self.now, self.grace, self.keys) {
            Ok(peer) => Ok(!matches!(
                peer.lifecycle(),
                MemoryLifecycleWire::Forgotten { .. }
            )),
            Err(MemoryDetailError::NotFound) => Ok(false),
            Err(error) => Err(lifecycle_storage(error)),
        }
    }

    fn link_endpoint_active_at(
        &self,
        sources: &MemoryRead<'_>,
        memory: MemoryId,
    ) -> Result<bool, OpError> {
        Ok(sources
            .source(memory, false)
            .map_err(scoped_history_error)?
            .is_some_and(|row| {
                row.subject()
                    .is_none_or(|subject| self.keys.holds_subject(subject))
            }))
    }

    fn exchange(
        &self,
        row: &MemoryMetadata,
        text: &str,
        limit: usize,
    ) -> Result<MemoryInspectSection<ExchangeMember>, OpError> {
        use brain_protocol::ops::memory::{MemoryLifecycleWire, MAX_EXCHANGE_TEXT_BYTES};

        let mut remaining = MAX_EXCHANGE_TEXT_BYTES;
        let source = row
            .open_source_context(Some(self.keys), text)
            .map_err(lifecycle_storage)?;
        let mut members = vec![exchange_member(
            row,
            text,
            source.as_ref(),
            true,
            &mut remaining,
        )];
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
            let peer_text = TextReader::open(self.txn, Some(self.keys), self.scope)
                .and_then(|reader| reader.get_string_of_row(peer))
                .map_err(lifecycle_storage)?
                .unwrap_or_default();
            if peer_text.len() != peer.text_size as usize {
                return Err(lifecycle_storage("inspection exchange text is incomplete"));
            }
            let source = peer
                .open_source_context(Some(self.keys), &peer_text)
                .map_err(lifecycle_storage)?;
            let member = exchange_member(peer, &peer_text, source.as_ref(), false, &mut remaining);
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
        let cursor =
            LifecycleCursor::new(self.keys, self.tag_generation()?, self.scope, memory, None)?;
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
            let cursor = LifecycleCursor::new(
                self.keys,
                self.tag_generation()?,
                self.scope,
                memory,
                Some(group),
            )?;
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
                |peer| self.listed_peer(peer),
            )
            .map_err(|error| match error {
                RelatedReadError::Index(cause) => lifecycle_storage(cause),
                RelatedReadError::Peer(error) => error,
            })?;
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
                // A listed peer whose text its subject's key no longer opens
                // is absent, like any memory that is not found.
                let detail = match memory_detail_in(
                    self.txn,
                    self.scope,
                    self.generation,
                    item.memory,
                    self.now,
                    self.grace,
                    self.keys,
                ) {
                    Ok(detail) => detail,
                    Err(MemoryDetailError::NotFound) => continue,
                    Err(error) => return Err(lifecycle_storage(error)),
                };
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
                    via: item.via.iter().map(|via| via.to_be_bytes()).collect(),
                });
            }
            groups.push(MemoryRelatedGroup {
                group: related_wire(group),
                count: page.count,
                count_exact: page.count_exact,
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

/// One turn of an inspected exchange: its text within the exchange's
/// remaining allowance, and its speaker, creation time and attachments from
/// its source context.
fn exchange_member(
    row: &MemoryMetadata,
    text: &str,
    source: Option<&brain_core::nodes::SourceContext>,
    matched: bool,
    remaining: &mut usize,
) -> ExchangeMember {
    let len = text.floor_char_boundary(text.len().min(*remaining));
    *remaining -= len;
    ExchangeMember {
        memory_id: row.memory_id().raw(),
        text: text[..len].to_owned(),
        created_at: source
            .and_then(brain_core::nodes::SourceContext::created_at)
            .map(Into::into),
        promoted_assertion: None,
        ingested_at: row.ingested_at,
        speaker: source
            .and_then(brain_core::nodes::SourceContext::creator)
            .map(|creator| creator.name().to_owned()),
        attachments: source
            .map(|source| source.attachments().iter().map(Into::into).collect())
            .unwrap_or_default(),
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

/// Section totals one inspection read, which say what each index holds.
struct IndexCounts {
    terms: Option<u64>,
    questions: Option<u64>,
    entities: Option<u64>,
    relations: Option<u64>,
    links: Option<u64>,
}

impl IndexCounts {
    /// What `index` holds for the memory; `None` when a count it needs was
    /// not read.
    fn holds(&self, index: InspectIndexNameWire) -> Option<InspectIndexHoldsWire> {
        Some(match index {
            InspectIndexNameWire::Text => InspectIndexHoldsWire::Text {
                terms: self.terms?,
                fields: u32::from(self.terms? != 0),
            },
            InspectIndexNameWire::Meaning => InspectIndexHoldsWire::Meaning {
                dims: u32::try_from(brain_core::VECTOR_DIM).ok()?,
            },
            InspectIndexNameWire::Question => InspectIndexHoldsWire::Question {
                questions: self.questions?,
            },
            InspectIndexNameWire::Graph => InspectIndexHoldsWire::Graph {
                entities: self.entities?,
                relations: self.relations?,
            },
            InspectIndexNameWire::RelationshipSearch => {
                InspectIndexHoldsWire::RelationshipSearch { links: self.links? }
            }
        })
    }
}

fn inspect_indexing(
    pipeline: &Known<brain_metadata::MemoryPipeline>,
    summary: MemoryPipelineWire,
    counts: IndexCounts,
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
            let holds = matches!(state, MemoryPipelineWire::Settled)
                .then(|| counts.holds(index))
                .flatten();
            InspectIndexWire {
                index,
                state,
                at,
                holds,
            }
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
        HistoryStoreError::Trimmed(_)
        | HistoryStoreError::Version(VersionStoreError::BeforeFloor { .. }) => {
            lifecycle_field("as_of", "as_of predates retained history")
        }
        error => lifecycle_storage(error),
    }
}

fn scoped_history_error(error: ScopedReadError) -> OpError {
    match error {
        ScopedReadError::Version(error) => inspect_history_error(HistoryStoreError::Version(error)),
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
///
/// The tag is keyed under the space key, in the tag generation of the
/// snapshot that issued the cursor. A cursor issued before a space-key
/// rotation is applied fails integrity afterwards and is refused as invalid,
/// never followed from a position it no longer proves: the caller restarts
/// the listing from its first page.
struct LifecycleCursor(blake3::Hasher);

impl LifecycleCursor {
    fn new(
        keys: &dyn brain_metadata::NameTagKey,
        generation: brain_metadata::TagGeneration,
        scope: brain_metadata::RowScope,
        memory: MemoryId,
        group: Option<RelatedGroup>,
    ) -> Result<Self, OpError> {
        let key = keys
            .name_tag(
                generation,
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
    use brain_metadata::HistoryActor;
    use brain_metadata::HistoryChange::*;
    use brain_protocol::ops::memory::MemoryHistoryActorKind;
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
        actor: match entry.event.actor {
            Some(HistoryActor::Subject(subject)) => Some(subject),
            Some(HistoryActor::Extraction) | None => None,
        },
        actor_kind: entry.event.actor.map(|actor| match actor {
            HistoryActor::Extraction => MemoryHistoryActorKind::Extraction,
            HistoryActor::Subject(_) => MemoryHistoryActorKind::Subject,
        }),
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

    use brain_metadata::test_support::FixtureGraphWrite;

    use super::*;

    #[test]
    fn memories_inspect_derived_sections_unpublished() {
        use brain_core::{MemoryKind, SessionId, TrustTier};
        use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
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
        txn.commit().unwrap();
        let text = "Cedar maple cedar";
        let txn = FixtureGraphWrite::begin_bare(&db, &keys, scope, 11);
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
            txn.write_memory_head(&row);
            if slot == 1 {
                first = Some(row);
            }
        }
        txn.publish();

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
        txn.commit().unwrap();
        let text = "Cedar maple cedar";
        let txn = FixtureGraphWrite::begin_bare(&db, &keys, scope, 11);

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
            txn.write_memory_head(&row);
        }
        txn.publish();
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
                let txn = FixtureGraphWrite::begin_bare(&db, &keys, scope, at);
                let mut row = txn
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(peer.to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                row.set_flag(flags::ACTIVE, active);
                row.tombstoned_at_unix_nanos = (!active).then_some(at);
                txn.write_memory_head(&row);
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
                txn.publish();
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
        use brain_core::{EdgeOrigin, ExtractorId, NodeRef, Relation, RelationTypeId};
        use brain_metadata::tables::relation::{metadata_from_relation, RelationAttribution};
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
            polarity: brain_core::nodes::assertion::Polarity::Affirmed,
            valid_from: Some(18),
            valid_to: None,
            superseded_by: None,
        });
        let mut added = links
            .map(|link| event(HistoryChange::Linked { link, before: None }))
            .to_vec();
        added.extend(relations.map(|relation| event(HistoryChange::RelationAdded(relation.id))));
        append(20, 3, &added);
        // The memory's relations are published at their recorded times: as
        // values when added and as tombstones when removed.
        let publish_relations = |at, tombstoned| {
            let write = FixtureGraphWrite::begin_bare(&db, &keys, scope, at);
            for relation in &relations {
                let id = RelationId::from(relation.id);
                let mut stored = Relation::new_root(
                    id,
                    RelationTypeId(relation.relation_type_id),
                    EntityId::from_bytes([3; 16]),
                    EntityId::from_bytes([4; 16]),
                    0.75,
                    vec![anchor],
                    ExtractorId::default(),
                    20,
                    false,
                );
                stored.polarity = relation.polarity;
                stored.valid_from_unix_nanos = relation.valid_from;
                stored.tombstoned = tombstoned;
                stored.tombstoned_at_unix_nanos = tombstoned.then_some(at);
                let row =
                    metadata_from_relation(&stored, scope, &RelationAttribution::Unattributed)
                        .unwrap();
                write.write_relation_head(id, &row);
            }
            write.publish();
        };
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
        publish_relations(20, false);
        publish_relations(30, true);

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
        assert_eq!(relations.rows[0].valid_from, Some(18));
    }

    /// `edge_kind_to_wire` must agree with the two enums' discriminants.
    ///
    /// The mapping is written out by hand so that adding a kind fails to
    /// compile rather than shifting numbers silently. This asserts the hand
    /// mapping is also *correct*: a transposed arm would compile fine and
    /// quietly relabel every edge a client reads — a `contradicts` edge
    /// arriving as `supports` inverts its meaning.
    #[test]
    fn each_index_holds_what_its_section_counted() {
        let counts = IndexCounts {
            terms: Some(9),
            questions: Some(2),
            entities: Some(3),
            relations: Some(1),
            links: Some(4),
        };
        assert_eq!(
            counts.holds(InspectIndexNameWire::Text),
            Some(InspectIndexHoldsWire::Text {
                terms: 9,
                fields: 1
            })
        );
        assert_eq!(
            counts.holds(InspectIndexNameWire::Meaning),
            Some(InspectIndexHoldsWire::Meaning {
                dims: brain_core::VECTOR_DIM as u32
            })
        );
        assert_eq!(
            counts.holds(InspectIndexNameWire::Question),
            Some(InspectIndexHoldsWire::Question { questions: 2 })
        );
        assert_eq!(
            counts.holds(InspectIndexNameWire::Graph),
            Some(InspectIndexHoldsWire::Graph {
                entities: 3,
                relations: 1
            })
        );
        assert_eq!(
            counts.holds(InspectIndexNameWire::RelationshipSearch),
            Some(InspectIndexHoldsWire::RelationshipSearch { links: 4 })
        );
        let unread = IndexCounts {
            terms: Some(0),
            questions: None,
            entities: Some(3),
            relations: None,
            links: None,
        };
        assert_eq!(
            unread.holds(InspectIndexNameWire::Text),
            Some(InspectIndexHoldsWire::Text {
                terms: 0,
                fields: 0
            }),
            "a memory with no terms has no field in the text index"
        );
        assert_eq!(unread.holds(InspectIndexNameWire::Question), None);
        assert_eq!(unread.holds(InspectIndexNameWire::Graph), None);
        assert_eq!(unread.holds(InspectIndexNameWire::RelationshipSearch), None);
    }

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
            EdgeKind::Supersedes,
            EdgeKind::ContinuedBy,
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
