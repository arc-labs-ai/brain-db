//! Post-fusion filter chain.
//!
//! Reads metadata from redb to evaluate per-filter predicates against
//! each fused item, drops items that don't pass, applies the final
//! limit, and reports per-step survivor counts for EXPLAIN/TRACE.
//!
//! Filter order (binding):
//!
//! 1. Type — kind_filter (statement) + predicate_filter.
//! 2. Temporal — time_filter against source creation (memory) or the
//!    resolved interval of the assertion that produced the fact.
//! 3. Confidence — `confidence ≥ threshold` on Statement +
//!    Relation; `salience ≥ threshold` on Memory (the
//!    substrate's analog, documented inline).
//! 4. Tombstone — drop tombstoned rows unless
//!    `include_tombstoned = true`. Exempt: a row tombstoned only
//!    after an as-of anchor `t` (`record_invalidated_at > t`) is
//!    retained so the as-of step can select it.
//! 5. Supersession — drop superseded statements / relations
//!    unless `include_superseded = true`. Same as-of exemption as
//!    tombstone: a row superseded only after `t` survives to the
//!    as-of step.
//! 6. As-of — bi-temporal time-travel. When
//!    `as_of_record_time_unix_nanos = Some(t)`, keep only
//!    statements the substrate believed at `t`:
//!    `extracted_at <= t AND
//!     (record_invalidated_at IS NULL OR record_invalidated_at > t)`.
//!    Memories must have been ingested by `t`, and entities have a stored
//!    mention recorded by `t`. Missing rows or entities with no recorded
//!    mention are excluded. Their current tombstone filters still apply.
//!    An as-of request with relation candidates is refused before filtering:
//!    neither relation extraction time nor edge creation time is a reliable
//!    record timestamp, since both can carry client-supplied validity time.
//!
//! Limit applied after all six.

use std::cmp::Ordering;

use brain_core::nodes::{AssertionTimeBound, AssertionTimeBounds, CreatedAt, SourceContext, Zone};
use brain_core::time::{
    resolve_absolute, Bound, EventTime, Span, TimeExpression, TimeInterval, TimePoint,
};
use brain_core::PredicateId;
use brain_core::{Statement, StatementKind};
use brain_index::RankedItemId;
use brain_metadata::entity::ops::entity_mention_views;
use brain_metadata::statement::statement_get;
use brain_metadata::tables::memory::{flags as memory_flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::tables::relation::RELATION_METADATA_TABLE;
use brain_metadata::{
    AssertionProjection, EventPostingTime, MetadataDb, RowScope, SubjectDataKeys, TextReader,
};
use redb::ReadTransaction;
use redb::ReadableTable;

use crate::retrieval::fusion::FusedItem;
use crate::retrieval::router::TimeRange;

/// Per-filter configuration. All fields default to "pass
/// through"; an empty kind filter, `None` time range,
/// `None` confidence threshold etc. mean the corresponding
/// filter is a no-op.
#[derive(Debug, Clone, Default)]
pub struct FilterChain {
    /// Statement-kind filter (Fact / Preference / Event).
    /// Empty = pass all.
    pub kind_filter: Vec<StatementKind>,
    /// Statement predicate filter. Empty = pass all.
    pub predicate_filter: Vec<PredicateId>,
    pub time_filter: Option<TimeRange>,
    /// Min confidence (statement / relation) / min salience
    /// (memory).
    pub confidence_min: Option<f32>,
    /// `true` = keep tombstoned rows.
    pub include_tombstoned: bool,
    /// `true` = keep superseded rows.
    pub include_superseded: bool,
    /// Bi-temporal time-travel filter. When `Some(t)`, only return
    /// statements the substrate believed at record-time `t`:
    /// `extracted_at <= t AND
    ///  (record_invalidated_at IS NULL OR record_invalidated_at > t)`.
    /// Memories use Brain's `ingested_at`, and entities use their earliest
    /// stored mention's `recorded_at`, both <= t.
    /// Event times and validity windows never establish record-time existence.
    /// These two kinds retain their current tombstone rules. Relation
    /// candidates make the request invalid: no reliable record time is stored.
    /// `None` is the current-state default (every item passes this step).
    /// Tombstoned-as-of-`t` statements pass the as-of step even
    /// when `include_tombstoned = false` — the tombstone filter runs
    /// against current state, while the as-of filter runs against
    /// historical state, and the historical answer must win when the
    /// caller asked for it. Callers may pair this with
    /// `include_tombstoned = true` if they want today-tombstoned rows
    /// that were alive at `t`.
    pub as_of_record_time_unix_nanos: Option<u64>,
}

/// Per-step survivor counts. Surfaces in EXPLAIN/TRACE.
///
/// The `dropped_by_*` fields are the per-item complement of the
/// `after_*` counts: exactly which ids that step removed, not just how
/// many survived. They are populated only when `apply_filter_chain` is
/// called with `trace_detail = true` (the opt-in full-detail trace
/// mode) — on the default fast path they stay empty `Vec`s and no item
/// id is ever collected, so the common case pays no extra allocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilterChainStats {
    pub before: u32,
    pub after_type: u32,
    pub after_temporal: u32,
    pub after_confidence: u32,
    pub after_tombstone: u32,
    pub after_supersession: u32,
    pub after_as_of: u32,
    pub after_limit: u32,
    /// Ids the type filter (kind / predicate) dropped.
    /// Full-detail trace only; empty otherwise.
    pub dropped_by_type: Vec<RankedItemId>,
    /// Ids the temporal filter dropped. Full-detail trace only.
    pub dropped_by_temporal: Vec<RankedItemId>,
    /// Ids the confidence/salience filter dropped. Full-detail trace only.
    pub dropped_by_confidence: Vec<RankedItemId>,
    /// Ids the tombstone filter dropped. Full-detail trace only.
    pub dropped_by_tombstone: Vec<RankedItemId>,
    /// Ids the supersession filter dropped. Full-detail trace only.
    pub dropped_by_supersession: Vec<RankedItemId>,
    /// Ids the as-of (bi-temporal time-travel) filter dropped.
    /// Full-detail trace only.
    pub dropped_by_as_of: Vec<RankedItemId>,
    /// Ids the final limit truncation dropped. Full-detail trace only.
    pub dropped_by_limit: Vec<RankedItemId>,
}

#[derive(Debug, thiserror::Error)]
pub enum FilterError {
    #[error("invalid request: {field}: {message}")]
    InvalidRequest {
        field: &'static str,
        message: &'static str,
    },
    #[error("metadata: {0}")]
    Metadata(String),
    #[error("source context read: {0}")]
    SourceContext(#[from] MemoryPayloadError),
}

/// Apply the filter chain in order, then truncate to
/// `limit`. `limit == 0` means "no limit".
///
/// `trace_detail` gates the per-item `dropped_by_*` fields on the
/// returned `FilterChainStats`: `false` (the default/fast path) skips
/// collecting dropped ids entirely — each step's dropped `Vec` stays
/// empty and never allocates. `true` (the opt-in full-detail trace)
/// records exactly which id each step removed, on top of the survivor
/// counts that are always computed.
pub fn apply_filter_chain(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    metadata: &MetadataDb,
    limit: u32,
    trace_detail: bool,
) -> Result<(Vec<FusedItem>, FilterChainStats), FilterError> {
    // Refuse unsupported historical relation reads even if another filter
    // would remove the relation before the as-of step or the final limit.
    if chain.as_of_record_time_unix_nanos.is_some()
        && items
            .iter()
            .any(|item| matches!(item.id, RankedItemId::Relation(_)))
    {
        return Err(unsupported_relation_record_time());
    }
    let mut stats = FilterChainStats {
        before: items.len() as u32,
        ..Default::default()
    };

    let rtxn = metadata
        .read_txn()
        .map_err(|e| FilterError::Metadata(format!("read_txn: {e}")))?;

    let (items, dropped) = filter_type(items, chain, &rtxn, trace_detail)?;
    stats.after_type = items.len() as u32;
    stats.dropped_by_type = dropped;

    let (items, dropped) =
        filter_temporal(items, chain, &rtxn, metadata.subject_keys(), trace_detail)?;
    stats.after_temporal = items.len() as u32;
    stats.dropped_by_temporal = dropped;

    let (items, dropped) = filter_confidence(items, chain, &rtxn, trace_detail)?;
    stats.after_confidence = items.len() as u32;
    stats.dropped_by_confidence = dropped;

    let (items, dropped) = filter_tombstone(items, chain, &rtxn, trace_detail)?;
    stats.after_tombstone = items.len() as u32;
    stats.dropped_by_tombstone = dropped;

    let (items, dropped) = filter_supersession(items, chain, &rtxn, trace_detail)?;
    stats.after_supersession = items.len() as u32;
    stats.dropped_by_supersession = dropped;

    let (mut items, dropped) = filter_as_of(items, chain, &rtxn, metadata, trace_detail)?;
    stats.after_as_of = items.len() as u32;
    stats.dropped_by_as_of = dropped;

    if limit > 0 && items.len() > limit as usize {
        if trace_detail {
            stats.dropped_by_limit = items[limit as usize..].iter().map(|i| i.id).collect();
        }
        items.truncate(limit as usize);
    }
    stats.after_limit = items.len() as u32;

    Ok((items, stats))
}

// ---------------------------------------------------------------------------
// Per-filter helpers.
// ---------------------------------------------------------------------------

/// Result of one filter step: survivors plus (only when `trace_detail`
/// is set) the ids that step dropped.
type FilterStepResult = Result<(Vec<FusedItem>, Vec<RankedItemId>), FilterError>;

fn filter_type(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    trace_detail: bool,
) -> FilterStepResult {
    if chain.kind_filter.is_empty() && chain.predicate_filter.is_empty() {
        return Ok((items, Vec::new()));
    }
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Statement(id) => {
                let Some(stmt) = statement_get(rtxn, id)
                    .map_err(|e| FilterError::Metadata(format!("statement_get: {e}")))?
                else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                let kind_ok =
                    chain.kind_filter.is_empty() || chain.kind_filter.contains(&stmt.kind);
                let pred_ok = chain.predicate_filter.is_empty()
                    || chain.predicate_filter.contains(&stmt.predicate);
                kind_ok && pred_ok
            }
            // Kind and predicate are statement axes; a memory, an entity
            // and a relation carry neither and pass this step untouched.
            RankedItemId::Memory(_) | RankedItemId::Entity(_) | RankedItemId::Relation(_) => true,
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn filter_temporal(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    trace_detail: bool,
) -> FilterStepResult {
    let Some(range) = chain.time_filter else {
        return Ok((items, Vec::new()));
    };
    let from = range
        .from_unix_ms
        .map(|ms| TimePoint::Instant(i128::from(ms) * 1_000_000));
    let through = range
        .to_unix_ms
        .map(|ms| TimePoint::Instant((i128::from(ms) + 1) * 1_000_000 - 1));
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Memory(id) => {
                let created_at = match open_memory_row(rtxn, id)? {
                    Some(row) => read_created_at(rtxn, &row, keys)?,
                    None => None,
                };
                source_time_matches(created_at.as_ref(), from, through)
            }
            RankedItemId::Statement(id) => AssertionProjection::Statement(id)
                .any_live_time(rtxn, |bounds| assertion_time_matches(bounds, from, through))
                .map_err(|e| FilterError::Metadata(format!("statement assertion time: {e}")))?,
            RankedItemId::Relation(id) => AssertionProjection::Relation(id)
                .any_live_time(rtxn, |bounds| assertion_time_matches(bounds, from, through))
                .map_err(|e| FilterError::Metadata(format!("relation assertion time: {e}")))?,
            RankedItemId::Entity(_) => true,
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn filter_confidence(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    trace_detail: bool,
) -> FilterStepResult {
    let Some(min) = chain.confidence_min else {
        return Ok((items, Vec::new()));
    };
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Memory(id) => {
                // Memory hits are filtered by salience by design — a strong but
                // decayed memory should drop out of a "give me what still
                // matters" recall. Cosine similarity has its own gate (the
                // surfaced `confidence` / similarity_score), and raw relevance
                // has `salience_floor`; this filter is the importance cut. Do
                // not "correct" this to similarity to match older spec text.
                let Some(salience) = memory_salience(rtxn, id)? else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                salience >= min
            }
            RankedItemId::Statement(id) => {
                let Some(stmt) = statement_get(rtxn, id)
                    .map_err(|e| FilterError::Metadata(format!("statement_get: {e}")))?
                else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                stmt.confidence >= min
            }
            RankedItemId::Relation(id) => {
                let Some(conf) = relation_confidence(rtxn, id)? else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                conf >= min
            }
            RankedItemId::Entity(_) => true,
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn filter_tombstone(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    trace_detail: bool,
) -> FilterStepResult {
    if chain.include_tombstoned {
        return Ok((items, Vec::new()));
    }
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Memory(id) => memory_active(rtxn, id)?.unwrap_or(false),
            RankedItemId::Statement(id) => {
                let Some(stmt) = statement_get(rtxn, id)
                    .map_err(|e| FilterError::Metadata(format!("statement_get: {e}")))?
                else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                // A row tombstoned *today* must still survive this
                // current-state filter when an as-of record-time anchor
                // asks for a moment at which the row was alive; the final
                // interval selection is left to `filter_as_of`.
                !stmt.tombstoned
                    || as_of_retains_after_drop(chain, stmt.record_invalidated_at_unix_nanos)
            }
            RankedItemId::Relation(id) => relation_tombstoned(rtxn, id)?.is_some_and(|t| !t),
            RankedItemId::Entity(_) => true,
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn filter_supersession(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    trace_detail: bool,
) -> FilterStepResult {
    if chain.include_superseded {
        return Ok((items, Vec::new()));
    }
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Statement(id) => {
                let Some(stmt) = statement_get(rtxn, id)
                    .map_err(|e| FilterError::Metadata(format!("statement_get: {e}")))?
                else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                // As with tombstones: a row superseded *today* must still
                // survive when an as-of anchor asks for a moment at which
                // it was the current belief. `filter_as_of` then selects
                // the exact record-window interval.
                stmt.superseded_by.is_none()
                    || as_of_retains_after_drop(chain, stmt.record_invalidated_at_unix_nanos)
            }
            RankedItemId::Relation(id) => relation_superseded(rtxn, id)?.is_some_and(|x| !x),
            // Memory / Entity have no supersession concept.
            RankedItemId::Memory(_) | RankedItemId::Entity(_) => true,
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn filter_as_of(
    items: Vec<FusedItem>,
    chain: &FilterChain,
    rtxn: &ReadTransaction,
    db: &MetadataDb,
    trace_detail: bool,
) -> FilterStepResult {
    let Some(record_time) = chain.as_of_record_time_unix_nanos else {
        return Ok((items, Vec::new()));
    };
    let mut out = Vec::with_capacity(items.len());
    let mut dropped = Vec::new();
    for item in items {
        let keep = match item.id {
            RankedItemId::Statement(id) => {
                let Some(stmt) = statement_get(rtxn, id)
                    .map_err(|e| FilterError::Metadata(format!("statement_get: {e}")))?
                else {
                    if trace_detail {
                        dropped.push(item.id);
                    }
                    continue;
                };
                as_of_matches(&stmt, record_time)
            }
            RankedItemId::Memory(id) => {
                open_memory_row(rtxn, id)?.is_some_and(|row| row.ingested_at <= record_time)
            }
            RankedItemId::Entity(id) => {
                let keys = db
                    .entity_keys()
                    .map_err(|e| FilterError::Metadata(format!("entity keys: {e}")))?;
                entity_recorded_by(rtxn, keys, id, record_time)?
            }
            RankedItemId::Relation(_) => return Err(unsupported_relation_record_time()),
        };
        if keep {
            out.push(item);
        } else if trace_detail {
            dropped.push(item.id);
        }
    }
    Ok((out, dropped))
}

fn unsupported_relation_record_time() -> FilterError {
    FilterError::InvalidRequest {
        field: "as_of_record_time_unix_nanos",
        message: "record-time relation retrieval is unsupported: \
                  relations have no reliable record timestamp",
    }
}

/// Whether a statement that is tombstoned or superseded in current state
/// must nonetheless survive the current-state tombstone / supersession
/// filters because an as-of record-time anchor is asking for a moment at
/// which the row was still the substrate's belief.
///
/// Returns `true` only when an anchor `t` is set *and* the row's record
/// window closed strictly after `t` (`record_invalidated_at > t`) — i.e.
/// the row was current at `t`. With no anchor, or a row whose record
/// window has no close instant, this returns `false` and the caller drops
/// the row exactly as it would in normal current-state retrieval. The
/// final `[extracted_at, record_invalidated_at)` interval selection is
/// left to [`filter_as_of`].
fn as_of_retains_after_drop(chain: &FilterChain, record_invalidated_at: Option<u64>) -> bool {
    match (chain.as_of_record_time_unix_nanos, record_invalidated_at) {
        (Some(t), Some(inv)) => inv > t,
        _ => false,
    }
}

/// `true` if the substrate believed `stmt` at record-time `record_time`.
/// A statement was active at `t` iff it had been extracted by `t` and
/// either still active today, or only invalidated after `t`.
#[must_use]
pub fn as_of_matches(stmt: &Statement, record_time_unix_nanos: u64) -> bool {
    if stmt.extracted_at_unix_nanos > record_time_unix_nanos {
        return false;
    }
    match stmt.record_invalidated_at_unix_nanos {
        None => true,
        Some(t) => t > record_time_unix_nanos,
    }
}

// ---------------------------------------------------------------------------
// Redb readers.
// ---------------------------------------------------------------------------

/// Entity identity has no timestamp. Its stored mentions carry the record
/// axis; an entity with no mention recorded by the anchor has no evidence of
/// record-time existence and is excluded. Event times on source memories do
/// not establish when the entity was learned.
fn entity_recorded_by(
    rtxn: &ReadTransaction,
    keys: &(dyn brain_metadata::EntityKeys + Send + Sync),
    id: brain_core::EntityId,
    record_time: u64,
) -> Result<bool, FilterError> {
    let mentions = entity_mention_views(rtxn, keys, id)
        .map_err(|e| FilterError::Metadata(format!("entity mention views: {e}")))?;
    Ok(mentions.iter().any(|mention| {
        mention.has_live_citation() && mention.spelling().first_seen_at() <= record_time
    }))
}

pub fn read_created_at(
    txn: &ReadTransaction,
    row: &MemoryMetadata,
    keys: Option<&dyn SubjectDataKeys>,
) -> Result<Option<CreatedAt>, MemoryPayloadError> {
    Ok(read_source_context(txn, row, keys)?.and_then(|context| context.created_at().cloned()))
}

/// The row's source context, opened with its stored text; `None` when the row
/// declares none.
pub fn read_source_context(
    txn: &ReadTransaction,
    row: &MemoryMetadata,
    keys: Option<&dyn SubjectDataKeys>,
) -> Result<Option<SourceContext>, MemoryPayloadError> {
    if row.sealed_source_context().is_empty() {
        return Ok(None);
    }
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let text = TextReader::open(txn, keys, scope)?
        .get_string_of_row(row)?
        .unwrap_or_default();
    row.open_source_context(keys, &text)
}

fn memory_salience(
    rtxn: &ReadTransaction,
    id: brain_core::MemoryId,
) -> Result<Option<f32>, FilterError> {
    let row = open_memory_row(rtxn, id)?;
    Ok(row.map(|m| m.salience))
}

fn memory_active(
    rtxn: &ReadTransaction,
    id: brain_core::MemoryId,
) -> Result<Option<bool>, FilterError> {
    let row = open_memory_row(rtxn, id)?;
    Ok(row.map(|m| (m.flags & memory_flags::ACTIVE) != 0))
}

fn open_memory_row(
    rtxn: &ReadTransaction,
    id: brain_core::MemoryId,
) -> Result<Option<brain_metadata::tables::memory::MemoryMetadata>, FilterError> {
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| FilterError::Metadata(format!("open MEMORIES_TABLE: {e}")))?;
    let key = id.raw().to_be_bytes();
    let row = table
        .get(&key)
        .map_err(|e| FilterError::Metadata(format!("memory get: {e}")))?
        .map(|g| g.value());
    Ok(row)
}

fn relation_confidence(
    rtxn: &ReadTransaction,
    id: brain_core::RelationId,
) -> Result<Option<f32>, FilterError> {
    let row = open_relation_row(rtxn, id)?;
    Ok(row.map(|r| r.confidence))
}

fn relation_tombstoned(
    rtxn: &ReadTransaction,
    id: brain_core::RelationId,
) -> Result<Option<bool>, FilterError> {
    let row = open_relation_row(rtxn, id)?;
    // `RelationMetadata.tombstoned` is u8-encoded on disk;
    // brain-core's `Relation.tombstoned` is bool. The
    // filter checks the metadata row directly (no Relation
    // projection needed), so we map non-zero → true here.
    Ok(row.map(|r| r.tombstoned != 0))
}

fn relation_superseded(
    rtxn: &ReadTransaction,
    id: brain_core::RelationId,
) -> Result<Option<bool>, FilterError> {
    let row = open_relation_row(rtxn, id)?;
    Ok(row.map(|r| r.superseded_by_bytes.is_some()))
}

fn open_relation_row(
    rtxn: &ReadTransaction,
    id: brain_core::RelationId,
) -> Result<Option<brain_metadata::tables::relation::RelationMetadata>, FilterError> {
    let table = rtxn
        .open_table(RELATION_METADATA_TABLE)
        .map_err(|e| FilterError::Metadata(format!("open RELATION_METADATA_TABLE: {e}")))?;
    let key = id.to_bytes();
    let row = table
        .get(&key)
        .map_err(|e| FilterError::Metadata(format!("relation get: {e}")))?
        .map(|g| g.value());
    Ok(row)
}

// ---------------------------------------------------------------------------
// Range helpers.
// ---------------------------------------------------------------------------

/// A source-time window matches on the source clock at its stated precision.
pub fn source_time_matches(
    created_at: Option<&CreatedAt>,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> bool {
    created_at
        .and_then(source_time_interval)
        .is_some_and(|interval| time_interval_matches(interval, from, through))
}

pub fn source_time_interval(source: &CreatedAt) -> Option<TimeInterval> {
    let (point, zone_nanos) = match (source.value(), source.zone()) {
        (TimePoint::Instant(nanos), Some(Zone::Offset(offset))) => {
            let offset = i128::from(offset.seconds_east()) * 1_000_000_000;
            (TimePoint::Instant(nanos.checked_add(offset)?), offset)
        }
        (point, _) => (point, 0),
    };
    let expression = TimeExpression::absolute(point, source.precision(), Span::new(0, 1).ok()?);
    let EventTime::Resolved { interval, .. } = resolve_absolute(&expression) else {
        return None;
    };
    if zone_nanos == 0 {
        return Some(interval);
    }
    let to_instant = |bound: Bound| match bound.point()? {
        TimePoint::Instant(nanos) => Some(Bound::Closed(TimePoint::Instant(
            nanos.checked_sub(zone_nanos)?,
        ))),
        TimePoint::Civil(_) => None,
    };
    TimeInterval::new(to_instant(interval.start())?, to_instant(interval.end())?).ok()
}

fn time_interval_matches(
    interval: TimeInterval,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> bool {
    let start = interval.start().point();
    let end = interval.end().point();
    let basis = start.or(end).expect("a time interval has a finite bound");
    if let (Some(from), Some(through)) = (from, through) {
        if !matches!(
            compare_time(from, through),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            return false;
        }
    }
    from.is_none_or(|from| {
        compare_time(from, basis).is_some()
            && end.is_none_or(|end| compare_time(from, end) == Some(Ordering::Less))
    }) && through.is_none_or(|through| {
        compare_time(through, basis).is_some()
            && start.is_none_or(|start| {
                matches!(
                    compare_time(start, through),
                    Some(Ordering::Less | Ordering::Equal)
                )
            })
    })
}

/// Only known and explicitly open bounds establish overlap with a fact-time window.
pub fn assertion_time_matches(
    bounds: AssertionTimeBounds,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> bool {
    let bound = |bound| match bound {
        AssertionTimeBound::Known(point) => Some(Bound::Closed(point)),
        AssertionTimeBound::Open => Some(Bound::Open),
        AssertionTimeBound::Uncertain(_)
        | AssertionTimeBound::Unknown
        | AssertionTimeBound::Unresolved => None,
    };
    let (Some(start), Some(end)) = (bound(bounds.start()), bound(bounds.end())) else {
        return false;
    };
    TimeInterval::new(start, end)
        .is_ok_and(|interval| time_interval_matches(interval, from, through))
}

pub fn posted_time_matches(
    time: Option<EventPostingTime>,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> Result<bool, FilterError> {
    let Some(time) = time else {
        return Ok(false);
    };
    Ok(time
        .event_time()
        .map_err(|e| FilterError::Metadata(format!("assertion posting time: {e}")))?
        .is_some_and(|time| assertion_time_matches(time.bounds, from, through)))
}

fn compare_time(left: TimePoint, right: TimePoint) -> Option<Ordering> {
    match (left, right) {
        (TimePoint::Civil(left), TimePoint::Civil(right)) => Some(left.cmp(&right)),
        (TimePoint::Instant(left), TimePoint::Instant(right)) => Some(left.cmp(&right)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(all(test, not(miri)))]
mod record_time_tests {
    use super::*;
    use brain_core::nodes::{SourceContext, SourceContextParts};
    use brain_core::time::TimePrecision;
    use brain_core::{
        EntityId, ExtractorId, MemoryId, MemoryKind, NamespaceId, Relation, RelationId,
        RelationTypeId, SessionId, SpaceId, TrustTier,
    };
    use brain_metadata::entity::ops::{entity_put, MentionWrite};
    use brain_metadata::entity::types::entity_type_intern;
    use brain_metadata::recovery::memory::seal_encode_source_context;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::tables::memory::MemorySubject;
    use brain_metadata::tables::relation::{metadata_from_relation, RelationAttribution};
    use brain_metadata::{RowScope, TypeScope};

    const ANCHOR: u64 = 1_500;

    fn fused(id: RankedItemId) -> FusedItem {
        FusedItem {
            id,
            fused_score: 0.5,
            contributing: Vec::new(),
            rerank_score: None,
        }
    }

    /// Record each kind with source times on the opposite side of the anchor.
    fn record_items(db: &MetadataDb, at: u64, slot: u64) -> [RankedItemId; 2] {
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16]);
        let memory = MemoryId::from_raw(u128::from(slot));
        let entity = EntityId::new();
        let created_at = if at <= ANCHOR { ANCHOR + 100 } else { 0 };
        let source = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(
                        TimePoint::Instant(i128::from(created_at)),
                        TimePrecision::Nanos,
                        None,
                    )
                    .expect("source time"),
                ),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            "",
        )
        .expect("source context");
        let subject = MemorySubject::new(FIXTURE_SUBJECT).expect("fixture subject");
        let sealed = seal_encode_source_context(
            db.subject_keys(),
            scope,
            memory,
            Some(subject),
            Some(&source),
        )
        .expect("seal source context");
        let row = MemoryMetadata::new_active(
            memory,
            NamespaceId::SYSTEM,
            SpaceId::from([0xA1; 16]),
            SessionId::DEFAULT,
            memory.slot(),
            memory.version(),
            Some(subject),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            at,
        )
        .with_sealed_source_context(sealed);
        let wtxn = db.write_txn().expect("write txn");
        let type_id = entity_type_intern(
            &wtxn,
            TypeScope::base(NamespaceId::SYSTEM.raw()),
            "fixture:Person",
            Vec::new(),
            0,
        )
        .expect("entity type");
        entity_put(
            &wtxn,
            db.entity_keys().expect("entity keys"),
            scope,
            entity,
            type_id,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                memory,
                at,
                format!("Entity {slot}"),
            ),
        )
        .expect("entity with recorded mention");
        wtxn.open_table(MEMORIES_TABLE)
            .expect("memories")
            .insert(&memory.raw().to_be_bytes(), &row)
            .expect("insert memory");
        wtxn.commit().expect("commit");
        [RankedItemId::Memory(memory), RankedItemId::Entity(entity)]
    }

    #[test]
    fn as_of_excludes_memories_and_entities_recorded_later_and_preserves_default_reads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("metadata")
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
        let times = [0, ANCHOR - 1, ANCHOR, ANCHOR + 1, u64::MAX];
        let ids: Vec<_> = times
            .into_iter()
            .enumerate()
            .flat_map(|(slot, at)| record_items(&db, at, slot as u64 + 1))
            .collect();
        let items: Vec<_> = ids.iter().copied().map(fused).collect();
        let (current, _) = apply_filter_chain(items.clone(), &FilterChain::default(), &db, 0, true)
            .expect("current read");
        assert_eq!(current.iter().map(|item| item.id).collect::<Vec<_>>(), ids);

        for trace_detail in [false, true] {
            let chain = FilterChain {
                as_of_record_time_unix_nanos: Some(ANCHOR),
                ..Default::default()
            };
            let (past, stats) = apply_filter_chain(items.clone(), &chain, &db, 0, trace_detail)
                .expect("record-time read");
            assert_eq!(
                past.iter().map(|item| item.id).collect::<Vec<_>>(),
                ids[..6],
            );
            assert_eq!(stats.after_as_of, 6);
            assert_eq!(stats.after_limit, 6);
            let expected_drops = if trace_detail { &ids[6..] } else { &[] };
            assert_eq!(stats.dropped_by_as_of, expected_drops);
        }

        let chain = FilterChain {
            as_of_record_time_unix_nanos: Some(0),
            ..Default::default()
        };
        let (at_epoch, _) = apply_filter_chain(items, &chain, &db, 0, false).expect("epoch read");
        assert_eq!(
            at_epoch.iter().map(|item| item.id).collect::<Vec<_>>(),
            ids[..2],
        );
    }

    #[test]
    fn as_of_excludes_missing_rows_and_entities_without_live_evidence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("metadata")
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
        let ids = record_items(&db, ANCHOR, 1);
        assert!(
            matches!(ids[1], RankedItemId::Entity(_)),
            "fixture must create an entity",
        );
        let wtxn = db.write_txn().expect("write txn");
        brain_metadata::entity::lifecycle::entity_forget_memory(
            &wtxn,
            db.entity_keys().expect("entity keys"),
            RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16]),
            MemoryId::from_raw(1),
        )
        .expect("archive its only live mention citation");
        wtxn.commit().expect("commit");
        let ids = vec![
            ids[1],
            RankedItemId::Memory(MemoryId::from_raw(99)),
            RankedItemId::Entity(EntityId::new()),
        ];
        let chain = FilterChain {
            include_tombstoned: true,
            include_superseded: true,
            as_of_record_time_unix_nanos: Some(ANCHOR),
            ..Default::default()
        };
        let items: Vec<_> = ids.iter().copied().map(fused).collect();
        let (past, stats) = apply_filter_chain(items.clone(), &chain, &db, 0, true)
            .expect("record-time read without rows");
        assert!(past.is_empty());
        assert_eq!(stats.dropped_by_as_of, ids);

        let chain = FilterChain {
            as_of_record_time_unix_nanos: None,
            ..chain
        };
        let (current, _) = apply_filter_chain(items, &chain, &db, 0, false)
            .expect("current read preserves unfiltered kinds");
        assert_eq!(current.len(), ids.len());
    }

    #[test]
    fn as_of_refuses_relations_before_other_filters_or_limits_can_hide_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .expect("metadata")
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
        let ids = record_items(&db, ANCHOR, 1);
        let entity = EntityId::new();
        let mut edge = Relation::new_root(
            RelationId::new(),
            RelationTypeId::from(1),
            entity,
            entity,
            0.9,
            Vec::new(),
            ExtractorId::from(0),
            0,
            false,
        );
        // Direct relation writes can copy client validity into extraction time.
        // A timestamp before the anchor is not proof of record-time existence.
        edge.valid_from_unix_nanos = Some(0);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16]);
        let row = metadata_from_relation(&edge, scope, &RelationAttribution::Unattributed)
            .expect("relation metadata");
        let wtxn = db.write_txn().expect("write txn");
        wtxn.open_table(RELATION_METADATA_TABLE)
            .expect("relations")
            .insert(&edge.id.to_bytes(), &row)
            .expect("insert relation");
        wtxn.commit().expect("commit");

        let items = vec![fused(ids[0]), fused(RankedItemId::Relation(edge.id))];
        let (current, _) =
            apply_filter_chain(items.clone(), &FilterChain::default(), &db, 0, false)
                .expect("current relation retrieval");
        assert_eq!(current.len(), 2);

        for at in [0, ANCHOR, u64::MAX] {
            let chain = FilterChain {
                as_of_record_time_unix_nanos: Some(at),
                // This would remove the relation before the as-of step.
                confidence_min: Some(1.0),
                ..Default::default()
            };
            let err = apply_filter_chain(items.clone(), &chain, &db, 1, false)
                .expect_err("an unsupported kind must invalidate the whole request");
            assert!(matches!(
                err,
                FilterError::InvalidRequest { field, message }
                    if field == "as_of_record_time_unix_nanos"
                        && message.contains("relation")
                        && message.contains("unsupported")
            ));
        }
    }
}
