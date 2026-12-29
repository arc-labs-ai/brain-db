//! `MEMORY_LIST` handler — paginated enumeration of the caller's memories.
//!
//! A stable keyset page over the caller's `(namespace, space)` creation
//! timeline, or over a bounded set of memory point reads.

use brain_core::nodes::{CreatedAt, SourceContext};
use brain_core::{EntityId, MemoryId};
use brain_index::tantivy_shard::{normalize_speaker_name, tokenizer::lexical_query_terms};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::space_stats::{
    read_lifecycle_count, walk_lifecycle_timeline, DerivedReadiness, DerivedReadinessError,
    LifecycleTimelinePosition, MemoryLifecycleState, RedbSpaceStats, StatsAnswer, StatsDimension,
    StatsProvider,
};
use brain_metadata::tables::lexical_postings::{MemoryCandidateQueryError, MemoryCandidateReader};
use brain_metadata::tables::memory::{
    space_timeline_created_at, space_timeline_key, space_timeline_memory_id,
    space_timeline_prefix_space, walk_memory_timeline, MemoryMetadata, MemoryTimelineEnd,
    SPACE_TIMELINE_KEY_LEN,
};
use brain_metadata::tables::memory_source::{get_memory_source, MemorySourceError};
use brain_metadata::{read_memory_counts, MemoryCountError};
use brain_metadata::{
    read_pipeline, FailureCause, MemoryPipeline, PipelineSummary, ReportedStage, RowScope,
    SettlementError, SpaceDerivationError, SubjectDataKeys, WriteKey,
};
use brain_planner::executor::{HitRowSource, QueryExecutionError, ResidentSpaceRecordsError};
use brain_protocol::ops::memory::{
    MemoryLifecycleWire, MemoryListPipelineWire, MemoryPipelineCauseWire, MemoryPipelineStageWire,
    MemoryPipelineWire, MemoryRowCounts, MemorySourceWire,
};
use brain_protocol::ops::space_state::{Known, UnknownReason};
use brain_protocol::{
    MemoryListDirWire, MemoryListItem, MemoryListRequest, MemoryListResponseFrame,
    MemoryListStateWire, MemoryListTotalWire,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::SpaceIdentity;
use std::{cell::OnceCell, num::NonZeroUsize, ops::ControlFlow};

use crate::error::OpError;
use crate::handlers::cursor::PageBudget;
use crate::handlers::limits::{check_entry_count, MEMORY_LIST_KINDS_MAX_ENTRIES};
use crate::handlers::memory_detail::{visible_memory, MemoryDetailError};
use crate::index::text_indexer::memory::memory_candidate_query;

/// Bytes of the cursor the integrity tag covers:
/// `[sort(1)][dir(1)][filter_sig(8)][timeline_key(52)]`.
/// The timeline key begins with the owning `(namespace, space)`.
const CURSOR_BODY_LEN: usize = 1 + 1 + 8 + SPACE_TIMELINE_KEY_LEN;

/// Length of the integrity tag that closes the cursor.
const CURSOR_TAG_LEN: usize = 16;

/// `[body(62)][tag(16)]`.
const CURSOR_LEN: usize = CURSOR_BODY_LEN + CURSOR_TAG_LEN;

/// BLAKE3 derive-key context of the cursor integrity tag.
const CURSOR_TAG_CONTEXT: &str = "brain-ops MEMORY_LIST cursor tag";

/// Offset of the timeline key inside the cursor.
const CURSOR_KEY_OFFSET: usize = 1 + 1 + 8;

const MAX_LIMIT: u32 = 100;

// CBOR allowance: 512 bytes for the full-width row map except text and speaker
// contents, plus the maximum speaker bytes.
const ITEM_OVERHEAD_BYTES: usize = 512 + brain_index::tantivy_shard::MAX_SPEAKER_BYTES;

/// Startup limits for exact-space list reads.
#[derive(Clone, Copy, Debug)]
pub struct MemoryListSettings {
    visits: NonZeroUsize,
    grace: ForgetGrace,
}

impl Default for MemoryListSettings {
    fn default() -> Self {
        Self::new(
            NonZeroUsize::new(4096).expect("positive default"),
            ForgetGrace::DEFAULT,
        )
    }
}

impl MemoryListSettings {
    pub fn new(visits: NonZeroUsize, grace: ForgetGrace) -> Self {
        Self { visits, grace }
    }
}

pub fn memory_list_in(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    generation: SpaceIdentity,
    keys: &dyn SubjectDataKeys,
    req: MemoryListRequest,
    text_of: impl FnMut(&MemoryMetadata) -> Result<Option<String>, OpError>,
) -> Result<MemoryListResponseFrame, OpError> {
    memory_list_with_settings(
        rtxn,
        scope,
        generation,
        keys,
        req,
        MemoryListSettings::default(),
        text_of,
    )
}

pub fn memory_list_with_settings(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    generation: SpaceIdentity,
    keys: &dyn SubjectDataKeys,
    mut req: MemoryListRequest,
    settings: MemoryListSettings,
    mut text_of: impl FnMut(&MemoryMetadata) -> Result<Option<String>, OpError>,
) -> Result<MemoryListResponseFrame, OpError> {
    if req.limit == 0 || req.limit > MAX_LIMIT {
        return Err(OpError::InvalidRequest(format!(
            "limit must be in 1..={MAX_LIMIT}"
        )));
    }
    if matches!((req.ingested_from, req.ingested_to), (Some(from), Some(to)) if from > to) {
        return Err(OpError::InvalidRequest(
            "ingested_from must be <= ingested_to".into(),
        ));
    }
    check_entry_count("ids", req.ids.len(), 100)?;
    check_entry_count("kinds", req.kinds.len(), MEMORY_LIST_KINDS_MAX_ENTRIES)?;
    req.ids.sort_unstable();
    req.ids.dedup();
    req.kinds.sort_unstable_by_key(|kind| *kind as u8);
    req.kinds.dedup();

    let descending = req.dir == MemoryListDirWire::Desc;
    let query = memory_candidate_query(
        req.q.as_deref(),
        req.speaker.as_deref(),
        req.entity.map(EntityId::from_bytes),
    )
    .map_err(|error| {
        invalid_filter(
            match error {
                MemoryCandidateQueryError::InvalidSpeaker => "speaker",
                _ => "q",
            },
            error.to_string(),
        )
    })?;
    let filter_sig = filter_signature(&req);
    let after_key = if req.cursor.is_empty() {
        None
    } else {
        Some(decode_cursor(&req.cursor, scope, &req, &filter_sig)?)
    };

    let now = crate::clock::now_unix_nanos();
    let read = brain_metadata::query_access::MemoryRead::open(txn, scope, None)
        .map_err(list_read_error)?;
    let lifecycle_state = match req.state {
        MemoryListStateWire::Current => None,
        MemoryListStateWire::Superseded => Some(MemoryLifecycleState::Superseded),
        MemoryListStateWire::Forgotten => Some(MemoryLifecycleState::Forgotten),
    };
    let projector = MemoryRowProjector::new(generation);
    let readiness = projector.readiness(txn, scope).map_err(list_read_error)?;
    require_indexed_filters(&req, readiness)?;
    let total = list_total(
        txn,
        scope,
        &req,
        readiness,
        lifecycle_state,
        now,
        settings.grace,
    )?;
    let candidates = if req.q.is_some() || req.entity.is_some() || req.speaker.is_some() {
        Some(
            MemoryCandidateReader::open(txn, generation, scope, Some(keys), &query)
                .map_err(list_read_error)?,
        )
    } else {
        None
    };

    let mut items = Vec::with_capacity(req.limit as usize);
    let mut fill = PageBudget::for_response(req.limit as usize).start();
    let mut emit = |row: &MemoryMetadata, lifecycle| -> Result<ControlFlow<()>, OpError> {
        let state = match lifecycle {
            MemoryLifecycleWire::Current => MemoryListStateWire::Current,
            MemoryLifecycleWire::Superseded { .. } => MemoryListStateWire::Superseded,
            MemoryLifecycleWire::Forgotten { .. } => MemoryListStateWire::Forgotten,
        };
        if state != req.state
            || (!req.kinds.is_empty() && !req.kinds.iter().any(|kind| *kind as u8 == row.kind))
            || req.session.is_some_and(|session| session != row.session_id)
            || req.ingested_from.is_some_and(|from| row.ingested_at < from)
            || req.ingested_to.is_some_and(|to| row.ingested_at > to)
        {
            return Ok(ControlFlow::Continue(()));
        }
        if let Some(reader) = &candidates {
            if !reader.matches(row.memory_id()).map_err(list_read_error)? {
                return Ok(ControlFlow::Continue(()));
            }
        }
        let pipeline = if let Some(expected) = req.pipeline {
            let actual = read_row_pipeline(txn, row.memory_id()).map_err(list_read_error)?;
            if !matches!(
                (expected, actual.summary()),
                (MemoryListPipelineWire::Settled, MemoryPipelineWire::Settled)
                    | (
                        MemoryListPipelineWire::Processing,
                        MemoryPipelineWire::Processing { .. }
                    )
                    | (
                        MemoryListPipelineWire::Failed,
                        MemoryPipelineWire::Failed { .. }
                    )
            ) {
                return Ok(ControlFlow::Continue(()));
            }
            Some(actual)
        } else {
            None
        };
        let memory = row.memory_id();
        let source =
            MemoryRowProjector::read_source(txn, scope, memory, keys).map_err(|error| {
                OpError::NamespaceStorageUnavailable {
                    detail: format!("memory {}: memory source: {error}", memory.raw()),
                }
            })?;
        // CBOR field names, map and value headers, and the optional 16-byte key ID.
        let source_bytes = source.as_ref().map_or(0, |source| {
            7 + 1
                + source
                    .client_request_id
                    .as_ref()
                    .map_or(0, |id| 18 + 2 + id.as_str().len())
                + source.key_id.as_ref().map_or(0, |_| 7 + 1 + 16)
        });
        if !fill.admit(row.text_size as usize + ITEM_OVERHEAD_BYTES + source_bytes) {
            return Ok(ControlFlow::Break(()));
        }
        let mut projection = projector
            .project_with_pipeline(txn, scope, memory, pipeline)
            .map_err(list_read_error)?;
        projection.source = source;
        let text = text_of(row)?.unwrap_or_default();
        let source = row_source(row, keys, &text).map_err(list_read_error)?;
        items.push(projection.build_item(row, text, source, lifecycle).0);
        Ok(ControlFlow::Continue(()))
    };

    let (resume, scanned_through) = if let Some(state) =
        lifecycle_state.filter(|_| req.ids.is_empty())
    {
        let after = after_key.as_ref().map(|key| {
            LifecycleTimelinePosition::new(
                scope,
                state,
                space_timeline_created_at(key),
                MemoryId::from_be_bytes(space_timeline_memory_id(key)),
            )
        });
        let mut failure = None;
        let page = walk_lifecycle_timeline(
            txn,
            scope,
            state,
            descending,
            after,
            settings.visits,
            |position, _| {
                let result =
                    match visible_memory(&read, position.memory_id(), now, settings.grace, keys) {
                        Ok(memory) => emit(memory.row(), memory.lifecycle()),
                        Err(MemoryDetailError::NotFound) => Ok(ControlFlow::Continue(())),
                        Err(error) => Err(list_read_error(error)),
                    };
                match result {
                    Ok(flow) => Ok(flow),
                    Err(error) => {
                        failure = Some(error);
                        Ok(ControlFlow::Break(()))
                    }
                }
            },
        )
        .map_err(list_read_error)?;
        if let Some(error) = failure {
            return Err(error);
        }
        let resume = page.last_processed().map(|position| {
            space_timeline_key(
                scope.namespace_id,
                scope.space_id_bytes,
                position.created_at(),
                0,
                position.memory_id().to_be_bytes(),
            )
        });
        match page.end() {
            MemoryTimelineEnd::Exhausted => (None, None),
            MemoryTimelineEnd::VisitBudget => (resume, page.last_visited().map(|p| p.created_at())),
            MemoryTimelineEnd::VisitorStopped => (resume, None),
        }
    } else if req.ids.is_empty() {
        let mut failure = None;
        let page = walk_memory_timeline(
            txn,
            scope,
            descending,
            after_key.as_ref(),
            settings.visits,
            |_, row| {
                let row = match read.recheck(row.memory_id(), &row, false) {
                    Ok(Some(row))
                        if row.subject().is_none_or(|subject| {
                            keys.subject_key_state(subject)
                                != brain_metadata::SubjectKeyState::Erased
                        }) =>
                    {
                        row
                    }
                    Ok(_) => return Ok(ControlFlow::Continue(())),
                    Err(error) => {
                        failure = Some(list_read_error(error));
                        return Ok(ControlFlow::Break(()));
                    }
                };
                let lifecycle =
                    row.superseded_by()
                        .map_or(MemoryLifecycleWire::Current, |replacement| {
                            MemoryLifecycleWire::Superseded {
                                superseded_by: replacement.raw(),
                            }
                        });
                match emit(&row, lifecycle) {
                    Ok(flow) => Ok(flow),
                    Err(error) => {
                        failure = Some(error);
                        Ok(ControlFlow::Break(()))
                    }
                }
            },
        )
        .map_err(list_read_error)?;
        if let Some(error) = failure {
            return Err(error);
        }
        match page.end() {
            MemoryTimelineEnd::Exhausted => (None, None),
            MemoryTimelineEnd::VisitBudget => {
                (page.last_processed_key().copied(), page.scanned_through())
            }
            MemoryTimelineEnd::VisitorStopped => (page.last_processed_key().copied(), None),
        }
    } else {
        let mut rows = Vec::with_capacity(req.ids.len());
        for &id in &req.ids {
            match visible_memory(&read, MemoryId::from_raw(id), now, settings.grace, keys) {
                Ok(memory) => {
                    let key = space_timeline_key(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory.row().ingested_at,
                        0,
                        memory.row().memory_id_bytes,
                    );
                    if after_key
                        .is_none_or(|after| if descending { key < after } else { key > after })
                    {
                        rows.push((key, memory));
                    }
                }
                Err(MemoryDetailError::NotFound) => {}
                Err(error) => return Err(list_read_error(error)),
            }
        }
        rows.sort_unstable_by_key(|(key, _)| *key);
        if descending {
            rows.reverse();
        }
        let mut resume = None;
        for (visited, (key, memory)) in rows.iter().enumerate() {
            if visited == settings.visits.get() {
                return Ok(MemoryListResponseFrame {
                    items,
                    next_cursor: encode_cursor(&req, &filter_sig, &rows[visited - 1].0),
                    total,
                    scanned_through: Some(rows[visited - 1].1.row().ingested_at),
                });
            }
            if emit(memory.row(), memory.lifecycle())?.is_break() {
                break;
            }
            resume = Some(*key);
        }
        if resume == rows.last().map(|(key, _)| *key) {
            (None, None)
        } else {
            (resume, None)
        }
    };
    Ok(MemoryListResponseFrame {
        items,
        next_cursor: resume
            .map(|key| encode_cursor(&req, &filter_sig, &key))
            .unwrap_or_default(),
        total,
        scanned_through,
    })
}

fn invalid_filter(field: &str, reason: String) -> OpError {
    OpError::InvalidField {
        field: field.into(),
        expected: None,
        actual: None,
        reason,
    }
}

fn list_read_error(error: impl std::fmt::Display) -> OpError {
    OpError::Internal(format!("memory list: {error}"))
}

fn require_indexed_filters(
    req: &MemoryListRequest,
    readiness: DerivedReadiness,
) -> Result<(), OpError> {
    if req.pipeline.is_some() && readiness == DerivedReadiness::Unpublished {
        return Err(invalid_filter(
            "pipeline",
            "pipeline filter is unindexed".into(),
        ));
    }
    Ok(())
}

fn list_total(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    req: &MemoryListRequest,
    readiness: DerivedReadiness,
    lifecycle_state: Option<MemoryLifecycleState>,
    now: u64,
    grace: ForgetGrace,
) -> Result<MemoryListTotalWire, OpError> {
    use MemoryListTotalWire::{Estimate, Exact, Unknown};

    let narrowed = req.q.is_some()
        || req.speaker.is_some()
        || req.entity.is_some()
        || req.session.is_some()
        || req.pipeline.is_some()
        || !req.ids.is_empty()
        || req.ingested_from.is_some()
        || req.ingested_to.is_some();
    let stats = RedbSpaceStats::new(txn, scope);
    let state_only = !narrowed && req.kinds.is_empty();
    if lifecycle_state == Some(MemoryLifecycleState::Forgotten) {
        let StatsAnswer::Exact(count) = stats
            .restorable_forgotten(now, grace.as_nanos())
            .map_err(list_read_error)?
        else {
            return Ok(Unknown);
        };
        return Ok(lifecycle_total(req, state_only, count));
    }
    if lifecycle_state == Some(MemoryLifecycleState::Superseded) {
        if !narrowed && !req.kinds.is_empty() {
            let mut value = 0_u64;
            for kind in &req.kinds {
                let count =
                    MemoryLifecycleState::read_superseded_kind_count(txn, scope, (*kind).into())
                        .map_err(list_read_error)?;
                value = value
                    .checked_add(count)
                    .ok_or_else(|| list_read_error("superseded kind total overflow"))?;
            }
            return Ok(Exact { value });
        }
        let count = read_lifecycle_count(txn, scope, MemoryLifecycleState::Superseded)
            .map_err(list_read_error)?;
        return Ok(lifecycle_total(req, state_only, count));
    }
    if state_only {
        let superseded = read_lifecycle_count(txn, scope, MemoryLifecycleState::Superseded)
            .map_err(list_read_error)?;
        let live = stats.counts().map_err(list_read_error)?.live;
        let value = live
            .checked_sub(superseded)
            .ok_or_else(|| list_read_error("superseded count exceeds live count"))?;
        return Ok(Exact { value });
    }
    if readiness == DerivedReadiness::Unpublished {
        return Ok(Unknown);
    }

    let mut bound = None;
    if !req.kinds.is_empty() {
        let mut sum = 0_u64;
        for kind in &req.kinds {
            let StatsAnswer::Exact(count) = stats
                .cardinality(StatsDimension::Kind(*kind as u8))
                .map_err(list_read_error)?
            else {
                return Ok(Unknown);
            };
            if narrowed {
                sum = sum.saturating_add(count);
            } else {
                let superseded =
                    MemoryLifecycleState::read_superseded_kind_count(txn, scope, (*kind).into())
                        .map_err(list_read_error)?;
                let current = count.checked_sub(superseded).ok_or_else(|| {
                    list_read_error("superseded kind count exceeds active kind count")
                })?;
                sum = sum
                    .checked_add(current)
                    .ok_or_else(|| list_read_error("current kind total overflow"))?;
            }
        }
        if !narrowed {
            return Ok(Exact { value: sum });
        }
        bound = Some(sum);
    }
    for dimension in [
        req.session.map(StatsDimension::Session),
        match (req.ingested_from, req.ingested_to) {
            (Some(from), Some(to))
                if StatsDimension::day_of(from) == StatsDimension::day_of(to) =>
            {
                Some(StatsDimension::day_of(from))
            }
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        let StatsAnswer::Exact(count) = stats.cardinality(dimension).map_err(list_read_error)?
        else {
            return Ok(Unknown);
        };
        bound = Some(bound.map_or(count, |previous| previous.min(count)));
    }
    if !req.ids.is_empty() {
        let count = req.ids.len() as u64;
        bound = Some(bound.map_or(count, |previous| previous.min(count)));
    }
    Ok(bound.map_or(Unknown, |value| Estimate { value }))
}

fn lifecycle_total(req: &MemoryListRequest, state_only: bool, count: u64) -> MemoryListTotalWire {
    if state_only {
        MemoryListTotalWire::Exact { value: count }
    } else {
        let value = if req.ids.is_empty() {
            count
        } else {
            count.min(req.ids.len() as u64)
        };
        MemoryListTotalWire::Estimate { value }
    }
}

/// Projects derived fields from one exact-generation snapshot.
pub struct MemoryRowProjector {
    generation: SpaceIdentity,
    readiness: OnceCell<DerivedReadiness>,
}

impl MemoryRowProjector {
    pub fn new(generation: SpaceIdentity) -> Self {
        Self {
            generation,
            readiness: OnceCell::new(),
        }
    }

    pub fn project(
        &self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        memory: MemoryId,
        source: HitRowSource,
    ) -> Result<MemoryRowProjection, QueryExecutionError> {
        if source.is_pending() {
            return Ok(MemoryRowProjection::unknown(UnknownReason::Unavailable));
        }
        self.project_with_pipeline(txn, scope, memory, None)
    }

    pub fn read_source(
        txn: &redb::ReadTransaction,
        scope: RowScope,
        memory: MemoryId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Option<MemorySourceWire>, MemorySourceError> {
        get_memory_source(txn, Some(keys), scope, memory)
    }

    pub fn project_detail(
        &self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        memory: MemoryId,
        source: Option<MemorySourceWire>,
    ) -> Result<MemoryRowProjection, QueryExecutionError> {
        let mut projection = self.project_with_pipeline(txn, scope, memory, None)?;
        projection.source = source;
        if matches!(
            projection.settlement.pipeline,
            Known::Unknown {
                reason: UnknownReason::Rebuilding
            }
        ) {
            projection.settlement.write = read_row_write_key(txn, memory)?;
        }
        Ok(projection)
    }

    fn readiness(
        &self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
    ) -> Result<DerivedReadiness, QueryExecutionError> {
        Ok(match self.readiness.get() {
            Some(readiness) => *readiness,
            None => {
                #[cfg(test)]
                count_row_point_read();
                let readiness = RedbSpaceStats::new(txn, scope)
                    .derived_readiness(self.generation.generation())
                    .map_err(|error| {
                        let cause = match error {
                            DerivedReadinessError::Stats(error) => error.into(),
                            other => MetadataSinkError::Corruption(other.to_string()),
                        };
                        ResidentSpaceRecordsError::StatsReadiness(cause)
                    })?;
                *self.readiness.get_or_init(|| readiness)
            }
        })
    }

    fn project_with_pipeline(
        &self,
        txn: &redb::ReadTransaction,
        scope: RowScope,
        memory: MemoryId,
        settlement: Option<RowSettlement>,
    ) -> Result<MemoryRowProjection, QueryExecutionError> {
        if self.readiness(txn, scope)? == DerivedReadiness::Unpublished {
            return Ok(MemoryRowProjection::unknown(UnknownReason::Rebuilding));
        }

        #[cfg(test)]
        count_row_point_read();
        let counts = read_memory_counts(txn, scope, self.generation, self.generation, memory)
            .map_err(|error| match error {
                MemoryCountError::Table(error) => ResidentSpaceRecordsError::from(error).into(),
                MemoryCountError::Storage(error) => ResidentSpaceRecordsError::from(error).into(),
                MemoryCountError::ForeignGeneration => QueryExecutionError::ScopeMismatch,
                other => ResidentSpaceRecordsError::StatsReadiness(MetadataSinkError::Corruption(
                    other.to_string(),
                ))
                .into(),
            })?;
        let settlement = match settlement {
            Some(settlement) => settlement,
            None => read_row_pipeline(txn, memory)?,
        };

        Ok(MemoryRowProjection {
            counts: Known::Exact {
                value: MemoryRowCounts {
                    statements: counts.statements(),
                    entities: counts.entities(),
                    people: counts.people(),
                    relations: counts.relations(),
                    links_in: counts.links_in(),
                    links_out: counts.links_out(),
                },
            },
            settlement,
            source: None,
        })
    }
}

fn settlement_error(error: SettlementError) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::from(SpaceDerivationError::Settlement(error))
}

fn read_row_write_key(
    txn: &redb::ReadTransaction,
    memory: MemoryId,
) -> Result<Option<WriteKey>, QueryExecutionError> {
    #[cfg(test)]
    count_row_point_read();
    Ok(WriteKey::for_memory(txn, memory).map_err(settlement_error)?)
}

fn read_row_pipeline(
    txn: &redb::ReadTransaction,
    memory: MemoryId,
) -> Result<RowSettlement, QueryExecutionError> {
    let write = read_row_write_key(txn, memory)?;
    let pipeline = match write {
        Some(key) => {
            #[cfg(test)]
            count_row_point_read();
            read_pipeline(txn, key).map_err(settlement_error)?
        }
        None => None,
    };
    Ok(RowSettlement {
        write,
        pipeline: pipeline.map_or(
            Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            |value| Known::Exact { value },
        ),
    })
}

struct RowSettlement {
    write: Option<WriteKey>,
    pipeline: Known<MemoryPipeline>,
}

impl RowSettlement {
    fn summary(&self) -> MemoryPipelineWire {
        let pipeline = match &self.pipeline {
            Known::Exact { value } => value,
            Known::Unknown { reason } => return MemoryPipelineWire::Unknown { reason: *reason },
        };
        match pipeline.summary() {
            PipelineSummary::Settled => MemoryPipelineWire::Settled,
            PipelineSummary::Processing => MemoryPipelineWire::Processing {
                stage: pipeline.processing_stage().map(wire_stage),
            },
            PipelineSummary::Failed(failure) | PipelineSummary::Halted(failure) => {
                MemoryPipelineWire::Failed {
                    stage: wire_stage(failure.stage()),
                    cause: match failure.cause() {
                        FailureCause::PermanentProviderFailure => {
                            MemoryPipelineCauseWire::PermanentProviderFailure
                        }
                        FailureCause::RetryExhausted => MemoryPipelineCauseWire::RetryExhausted,
                        FailureCause::PublicationFailed => {
                            MemoryPipelineCauseWire::PublicationFailed
                        }
                        FailureCause::InvalidData => MemoryPipelineCauseWire::InvalidData,
                    },
                }
            }
        }
    }
}

pub struct MemoryRowProjection {
    counts: Known<MemoryRowCounts>,
    settlement: RowSettlement,
    source: Option<MemorySourceWire>,
}

impl MemoryRowProjection {
    fn unknown(reason: UnknownReason) -> Self {
        Self {
            counts: Known::Unknown { reason },
            settlement: RowSettlement {
                write: None,
                pipeline: Known::Unknown { reason },
            },
            source: None,
        }
    }

    pub fn into_fields(
        self,
    ) -> (
        MemoryLifecycleWire,
        Known<MemoryRowCounts>,
        MemoryPipelineWire,
    ) {
        (
            MemoryLifecycleWire::Current,
            self.counts,
            self.settlement.summary(),
        )
    }

    pub fn build_item(
        self,
        row: &MemoryMetadata,
        text: String,
        (speaker, created_at): (Option<String>, Option<CreatedAt>),
        lifecycle: MemoryLifecycleWire,
    ) -> (MemoryListItem, Option<WriteKey>, Known<MemoryPipeline>) {
        let item = MemoryListItem {
            memory_id: u128::from_be_bytes(row.memory_id_bytes),
            space_id: row.space_id_bytes,
            session_id: row.session_id,
            session_ordinal: row.session_ordinal(),
            speaker,
            text,
            kind: row.kind,
            lifecycle,
            ingested_at: row.ingested_at,
            created_at: created_at.as_ref().map(Into::into),
            salience_now: row.salience,
            salience_initial: row.salience_initial,
            counts: self.counts,
            pipeline: self.settlement.summary(),
            source: self.source,
        };
        (item, self.settlement.write, self.settlement.pipeline)
    }
}

/// The creator name and source creation time a row's sealed source context
/// carries, opened against its utterance.
pub fn row_source(
    row: &MemoryMetadata,
    keys: &dyn brain_metadata::SubjectDataKeys,
    text: &str,
) -> Result<RowSource, brain_metadata::MemoryPayloadError> {
    let source = row.open_source_context(Some(keys), text)?;
    Ok((
        source
            .as_ref()
            .and_then(SourceContext::creator)
            .map(|creator| creator.name().to_owned()),
        source.as_ref().and_then(SourceContext::created_at).cloned(),
    ))
}

/// A row's creator name and source creation time.
pub type RowSource = (Option<String>, Option<CreatedAt>);

/// The row's text with its creator name and source creation time.
pub fn row_text_source(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn brain_metadata::SubjectDataKeys,
    row: &MemoryMetadata,
) -> Result<(String, RowSource), brain_metadata::MemoryPayloadError> {
    let text = brain_metadata::TextReader::open(txn, Some(keys), scope)?
        .get_string_of_row(row)?
        .unwrap_or_default();
    if text.len() != row.text_size as usize {
        return Err(brain_metadata::MemoryPayloadError::Unreadable);
    }
    let source = row_source(row, keys, &text)?;
    Ok((text, source))
}

#[cfg(test)]
thread_local! {
    static ROW_POINT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_row_point_read() {
    ROW_POINT_READS.set(ROW_POINT_READS.get() + 1);
}

#[cfg(test)]
pub fn take_row_point_reads() -> usize {
    ROW_POINT_READS.replace(0)
}

fn wire_stage(stage: ReportedStage) -> MemoryPipelineStageWire {
    match stage {
        ReportedStage::Embedding => MemoryPipelineStageWire::Embedding,
        ReportedStage::Extraction => MemoryPipelineStageWire::Extraction,
        ReportedStage::EntityResolution => MemoryPipelineStageWire::EntityResolution,
        ReportedStage::StatementIndexing => MemoryPipelineStageWire::StatementIndexing,
        ReportedStage::LexicalPublication => MemoryPipelineStageWire::LexicalPublication,
        ReportedStage::StatementVectors => MemoryPipelineStageWire::StatementVectors,
        ReportedStage::AutoEdges => MemoryPipelineStageWire::AutoEdges,
        ReportedStage::TemporalEdges => MemoryPipelineStageWire::TemporalEdges,
    }
}

/// BLAKE3 over the filter-defining fields (everything but `limit`,
/// `cursor`, and `act_as`). Two requests that would enumerate the same
/// ordered result set produce the same signature; any filter change
/// flips it, invalidating an in-flight cursor.
fn filter_signature(req: &MemoryListRequest) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(&[req.sort as u8, req.dir as u8, req.state as u8]);
    h.update(&(req.kinds.len() as u32).to_le_bytes());
    for kind in &req.kinds {
        h.update(&[*kind as u8]);
    }
    let speaker = req.speaker.as_deref().map(normalize_speaker_name);
    let literal = req.q.as_deref().map(normalize_speaker_name);
    let mut terms = req.q.as_deref().map_or_else(Vec::new, lexical_query_terms);
    terms.sort_unstable();
    terms.dedup();
    h.update(&(terms.len() as u32).to_le_bytes());
    for term in terms {
        h.update(&(term.len() as u32).to_le_bytes());
        h.update(term.as_bytes());
    }
    for field in [
        literal.as_deref().map(str::as_bytes),
        speaker.as_deref().map(str::as_bytes),
        req.entity.as_ref().map(|id| id.as_slice()),
        req.pipeline
            .map(|pipeline| [pipeline as u8])
            .as_ref()
            .map(|tag| tag.as_slice()),
        req.session
            .map(u64::to_le_bytes)
            .as_ref()
            .map(|id| id.as_slice()),
        req.ingested_from
            .map(u64::to_le_bytes)
            .as_ref()
            .map(|time| time.as_slice()),
        req.ingested_to
            .map(u64::to_le_bytes)
            .as_ref()
            .map(|time| time.as_slice()),
    ] {
        h.update(&[u8::from(field.is_some())]);
        if let Some(bytes) = field {
            h.update(&(bytes.len() as u32).to_le_bytes());
            h.update(bytes);
        }
    }
    h.update(&(req.ids.len() as u32).to_le_bytes());
    for id in &req.ids {
        h.update(&id.to_le_bytes());
    }
    let full = h.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&full.as_bytes()[..8]);
    out
}

/// Mint the opaque resume cursor for the page that ended on `key`.
///
/// Every byte, including the resume position and the owning scope inside
/// `key`, is covered by the integrity tag.
fn encode_cursor(
    req: &MemoryListRequest,
    sig: &[u8; 8],
    key: &[u8; SPACE_TIMELINE_KEY_LEN],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(CURSOR_LEN);
    out.push(req.sort as u8);
    out.push(req.dir as u8);
    out.extend_from_slice(sig);
    out.extend_from_slice(key);
    let tag = cursor_tag(&out);
    out.extend_from_slice(&tag);
    out
}

/// The integrity tag over a cursor body.
fn cursor_tag(body: &[u8]) -> [u8; CURSOR_TAG_LEN] {
    let mut hasher = blake3::Hasher::new_derive_key(CURSOR_TAG_CONTEXT);
    hasher.update(body);
    let mut tag = [0u8; CURSOR_TAG_LEN];
    tag.copy_from_slice(&hasher.finalize().as_bytes()[..CURSOR_TAG_LEN]);
    tag
}

/// Open a cursor minted by [`encode_cursor`] and return the timeline key to
/// resume strictly after.
///
/// # Errors
/// `InvalidRequest`:
/// - `malformed cursor` for a wrong length or any byte
///   that does not match its tag;
/// - `cursor does not belong to the caller's tenant` for a cursor minted in
///   another `(namespace, space)`;
/// - `stale_cursor` for a cursor minted under another sort, direction or
///   filter set.
fn decode_cursor(
    cursor: &[u8],
    scope: RowScope,
    req: &MemoryListRequest,
    sig: &[u8; 8],
) -> Result<[u8; SPACE_TIMELINE_KEY_LEN], OpError> {
    if cursor.len() != CURSOR_LEN {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let (body, tag) = cursor.split_at(CURSOR_BODY_LEN);
    let mut expected = [0; blake3::OUT_LEN];
    expected[..CURSOR_TAG_LEN].copy_from_slice(&cursor_tag(body));
    let mut supplied = [0; blake3::OUT_LEN];
    supplied[..CURSOR_TAG_LEN].copy_from_slice(tag);
    if blake3::Hash::from_bytes(expected) != blake3::Hash::from_bytes(supplied) {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let mut key = [0u8; SPACE_TIMELINE_KEY_LEN];
    key.copy_from_slice(&body[CURSOR_KEY_OFFSET..]);
    let owner = space_timeline_prefix_space(scope.namespace_id, scope.space_id_bytes);
    if key[..owner.len()] != owner {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    if body[0] != req.sort as u8 || body[1] != req.dir as u8 || body[2..CURSOR_KEY_OFFSET] != *sig {
        return Err(invalid_filter(
            "cursor",
            "stale_cursor: filters changed between pages".into(),
        ));
    }
    Ok(key)
}

#[cfg(test)]
mod tests;
