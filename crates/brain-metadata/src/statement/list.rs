//! Listing, history walk, the contested-cell surface.
//!
//! Anchors a supersession chain from any member; answers a contested cell
//! with the claims that contest it; dispatches to the narrowest index for
//! each query shape.

use crate::{RowVisibility, VersionRead, VersionRow};
use brain_core::nodes::relation::{ValidityFilter, ValidityInterval};
use brain_core::Statement;
use brain_core::{EntityId, MemoryId, PredicateId, SessionId, StatementId, StatementKind};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable};

use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::memory::MemoryMetadata;
#[cfg(test)]
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::statement::{
    cell_index_bounds, statement_from_metadata, OpenStatementRows, StatementMetadata,
    STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
    STATEMENTS_BY_SESSION_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
    STATEMENT_CHAIN_TABLE,
};

use super::StatementOpError;
use crate::tables::scope::RowScope;

/// Scan threshold above which `statements_citing_memory` logs a
/// `tracing::warn`. A full-scan of more than ~50K statements is the
/// signal that we should be standing up a `STATEMENT_EVIDENCE_INDEX`
/// secondary table instead.
const STATEMENTS_CITING_MEMORY_SLOW_SCAN_THRESHOLD: usize = 50_000;

// ---------------------------------------------------------------------------
// Filter struct.
// ---------------------------------------------------------------------------

/// Filter passed to [`statement_list`]. Empty fields mean "any".
#[derive(Clone, Debug, Default)]
pub struct StatementListFilter {
    pub subject: Option<EntityId>,
    pub predicate: Option<PredicateId>,
    pub kind: Option<StatementKind>,
    /// Keep only claims the substrate still believes: stored state
    /// `Current`, not tombstoned, not superseded.
    ///
    /// A **pre-filter and not an answer.** Time eligibility is never stored
    /// (**I7**), so a lapsed lease and a future plan both survive this flag;
    /// `Statement::is_current(now)` is the authority and this filter carries
    /// no `now` to consult. A caller resolving a declared cell asks
    /// [`statement_cell_read`] and applies
    /// [`CellReadout::current`] instead.
    pub current_only: bool,
    pub min_confidence: Option<f32>,
    /// Hard cap on returned rows. `0` defaults to [`DEFAULT_LIST_LIMIT`].
    pub limit: usize,
}

/// Default cap when [`StatementListFilter::limit`] is `0`. Cursor
/// pagination may replace this later.
pub const DEFAULT_LIST_LIMIT: usize = 1_000;

// ---------------------------------------------------------------------------
// Read paths.
// ---------------------------------------------------------------------------

type StatementChainKey = (u32, [u8; 16], [u8; 16], u32);

/// An id anchors a chain if the scoped index contains any entry keyed by that id.
fn is_chain_root(
    chain_table: &ReadOnlyTable<StatementChainKey, [u8; 16]>,
    scope: RowScope,
    anchor: [u8; 16],
) -> Result<bool, StatementOpError> {
    let lo = (scope.namespace_id, scope.space_id_bytes, anchor, 0u32);
    let hi = (scope.namespace_id, scope.space_id_bytes, anchor, u32::MAX);
    Ok(chain_table.range(lo..=hi)?.next().transpose()?.is_some())
}

/// Walk a supersession chain in version ascending order. Anchor may
/// be the chain root id or any member of the chain.
///
/// No production call site: the wire handler pages the chain with
/// [`statement_history_page`].
pub fn statement_history(
    rtxn: &ReadTransaction,
    scope: RowScope,
    anchor: StatementId,
) -> Result<Vec<Statement>, StatementOpError> {
    let chain_table = rtxn.open_table(STATEMENT_CHAIN_TABLE)?;
    let anchor_bytes = anchor.to_bytes();
    let chain_root_bytes = if is_chain_root(&chain_table, scope, anchor_bytes)? {
        anchor_bytes
    } else {
        // Load anchor and follow `chain_root`.
        let s_table = rtxn.open_statement_rows()?;
        let row: Option<StatementMetadata> = s_table.get(&anchor_bytes)?.map(|g| g.value());
        let Some(m) = row else {
            return Err(StatementOpError::NotFound(anchor));
        };
        m.chain_root_bytes
    };

    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        chain_root_bytes,
        0u32,
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        chain_root_bytes,
        u32::MAX,
    );
    let s_table = rtxn.open_statement_rows()?;
    let mut out = Vec::new();
    for entry in chain_table.range(lo..=hi)? {
        let (_, v) = entry?;
        let sid_bytes = v.value();
        let m_row: Option<StatementMetadata> = s_table.get(&sid_bytes)?.map(|g| g.value());
        if let Some(m) = m_row {
            // A PRESENT chain row that fails to decode is corruption, not
            // absence (genuine absence is the `None` from the get above). Fail-
            // stop rather than silently drop it from the history (invariant #7).
            let s = statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?;
            out.push(s);
        }
    }
    Ok(out)
}

/// One page of a supersession-chain history walk.
#[derive(Debug)]
pub struct StatementHistoryPage {
    /// This page's matching chain entries, `version` ascending.
    pub rows: Vec<Statement>,
    /// True iff a further matching entry exists past this page — exact, so a
    /// short page never hides a full next one.
    pub has_more: bool,
    /// The statement id of the last row on this page.
    /// `None` when the page is empty.
    pub last_statement_id: Option<StatementId>,
    /// The full chain length (count of present entries across every version),
    /// independent of the page window.
    pub total: u32,
    /// The resolved chain root — lets the caller mint a cursor bound to this
    /// chain and reject one replayed against a different anchor.
    pub chain_root: [u8; 16],
}

/// Paginated variant of [`statement_history`] in ascending chain order.
/// A cursor resumes after its statement’s chain entry, including an entry
/// whose statement row has been reclaimed.
/// A present page row that fails to decode is corruption (invariant #7).
pub fn statement_history_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    anchor: StatementId,
    after_statement_id: Option<StatementId>,
    limit: usize,
) -> Result<StatementHistoryPage, StatementOpError> {
    StatementHistoryPage::read(rtxn, scope, anchor, after_statement_id, limit, true)
}

impl StatementHistoryPage {
    /// Page a scoped chain, applying tombstone visibility before the page limit.
    /// The total includes every present chain row.
    pub fn read(
        rtxn: &ReadTransaction,
        scope: RowScope,
        anchor: StatementId,
        after_statement_id: Option<StatementId>,
        limit: usize,
        include_tombstoned: bool,
    ) -> Result<Self, StatementOpError> {
        let versions = VersionRead::open(rtxn, scope, None)?;
        let visibility = list_visibility(false, include_tombstoned);
        let chain_table = rtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        let anchor_bytes = anchor.to_bytes();
        let s_table = rtxn.open_statement_rows()?;
        let chain_root_bytes = if let Some(row) = s_table.get(&anchor_bytes)? {
            let row = row.value();
            if versions
                .admitted_header(
                    VersionRow::Statement(anchor),
                    RowVisibility::Retained,
                    ValidityFilter::Any,
                )?
                .is_none()
                || row.scope() != scope
            {
                return Err(StatementOpError::NotFound(anchor));
            }
            row.chain_root_bytes
        } else if is_chain_root(&chain_table, scope, anchor_bytes)? {
            anchor_bytes
        } else {
            return Err(StatementOpError::NotFound(anchor));
        };

        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            chain_root_bytes,
            0u32,
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            chain_root_bytes,
            u32::MAX,
        );

        let mut total: u32 = 0;
        let mut rows = Vec::new();
        let mut last_statement_id = None;
        let mut pending = after_statement_id.map(StatementId::to_bytes);
        let mut has_more = false;
        for entry in chain_table.range(lo..=hi)? {
            let (_, v) = entry?;
            let id = v.value();
            let after_cursor = pending.is_none();
            if pending == Some(id) {
                pending = None;
            }
            let Some(row) = s_table.get(&id)? else {
                continue;
            };
            let id = StatementId::from_bytes(id);
            let Some(header) = versions.admitted_header(
                VersionRow::Statement(id),
                RowVisibility::Retained,
                ValidityFilter::Any,
            )?
            else {
                continue;
            };
            if row.value().scope() != scope {
                continue;
            }
            total = total.saturating_add(1);
            if !after_cursor {
                continue;
            }
            if has_more {
                continue;
            }
            let row = row.value();
            if !visibility.admits_header(header, ValidityFilter::Any) {
                continue;
            }
            if rows.len() == limit {
                has_more = true;
                continue;
            }
            rows.push(statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?);
            last_statement_id = Some(id);
        }

        Ok(Self {
            rows,
            has_more,
            last_statement_id,
            total,
            chain_root: chain_root_bytes,
        })
    }
}

/// The claims contesting `(subject, predicate)`, or an empty vector when the
/// cell is not contested.
///
/// A contested cell has no current claim: the ladder voided every contesting
/// row's currency, so the cell index can no longer enumerate them under its
/// current prefix. The contest index names them, which is what lets a read
/// return "these disagree" in the ordinary result shape instead of
/// confidently reporting whichever ranked higher.
///
/// The contest row is addressed under the caller's scope, so a cell
/// contested in another space is not this cell and answers nothing here.
pub fn statements_contesting(
    rtxn: &ReadTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> Result<Vec<Statement>, StatementOpError> {
    let ids = {
        let t = rtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
        let Some(row) = t
            .get(&contest_index_key(scope, subject, predicate))?
            .map(|g| g.value())
        else {
            return Ok(Vec::new());
        };
        if row.outcome != contradiction_outcome::PENDING {
            return Ok(Vec::new());
        }
        row.contradicting_statement_ids
    };
    let st = rtxn.open_statement_rows()?;
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(m): Option<StatementMetadata> = st.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        out.push(statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?);
    }
    Ok(out)
}

/// Which index served a listing, and how many of its rows the range walked.
///
/// Published so a caller can prove the shape of the read it got rather than
/// infer it from the answer: the same rows come back from a cell lookup and
/// from a per-subject walk, and the difference between them is the whole cost
/// argument of §5b.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListAccess {
    pub index: ListIndex,
    /// Index rows the range visited, before any row-level filter. For
    /// [`ListIndex::Cell`] this is the cell's own membership and nothing
    /// else.
    pub index_rows_visited: usize,
}

/// The index a listing was anchored on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListIndex {
    /// `statements_by_cell` — exactly one `(subject, predicate)` cell. A
    /// declared cell lands here whether or not the caller named a kind.
    Cell,
    /// `statements_by_subject` — one subject's whole prefix, every predicate.
    Subject,
    /// `statements_by_predicate` — one predicate across every subject.
    Predicate,
    /// No anchoring column: the primary table, scope-filtered on the row.
    PrimaryScan,
}

/// List statements matching `filter`. Dispatches to the narrowest
/// applicable index.
pub fn statement_list(
    rtxn: &ReadTransaction,
    scope: RowScope,
    filter: &StatementListFilter,
) -> Result<Vec<Statement>, StatementOpError> {
    statement_list_accessed(rtxn, scope, filter).map(|(rows, _)| rows)
}

/// [`statement_list`], reporting which index served it and how deep the range
/// went.
///
/// A `(subject, predicate)` filter is served by the cell index — a bounded
/// range over one cell — **with or without a kind**. The kinds are not
/// enumerable (`StatementKind::Custom` is open), so a kind above the
/// predicate in a key would make the commonest read of all, a caller naming
/// the subject and the predicate it is asking about, a walk over that
/// subject's every other predicate.
pub fn statement_list_accessed(
    rtxn: &ReadTransaction,
    scope: RowScope,
    filter: &StatementListFilter,
) -> Result<(Vec<Statement>, ListAccess), StatementOpError> {
    let cap = if filter.limit == 0 {
        DEFAULT_LIST_LIMIT
    } else {
        filter.limit.min(DEFAULT_LIST_LIMIT)
    };
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;

    let mut visited = 0usize;
    let mut index = ListIndex::PrimaryScan;

    let versions = VersionRead::open(rtxn, scope, None)?;
    let visibility = list_visibility(filter.current_only, false);
    let primary = rtxn.open_statement_rows()?;
    let mut out = Vec::new();
    let mut push = |row: StatementMetadata| {
        if row.scope() == scope
            && filter
                .subject
                .is_none_or(|id| row.subject_entity_bytes == id.to_bytes())
            && filter
                .predicate
                .is_none_or(|id| row.predicate_id == id.raw())
            && filter.kind.is_none_or(|kind| row.kind == kind.as_u8())
            && filter
                .min_confidence
                .is_none_or(|min| row.confidence >= min)
            && head_admitted(&versions, &row, visibility, filter.current_only)?
        {
            out.push(statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?);
        }
        Ok::<_, StatementOpError>(out.len() == cap)
    };
    match (filter.subject, filter.predicate) {
        (Some(subject), Some(predicate)) => {
            index = ListIndex::Cell;
            let by_cell = rtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
            let (lo, hi) = cell_index_bounds(scope, subject.to_bytes(), predicate.raw());
            for entry in by_cell.range(lo..=hi)? {
                let (_, value) = entry?;
                visited += 1;
                if let Some(row) = primary.get(value.value())? {
                    if push(row.value())? {
                        break;
                    }
                }
            }
        }
        (Some(subject), None) => {
            index = ListIndex::Subject;
            let by_subject = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
            let lo = (ns, ag, subject.to_bytes(), 0u8, 0u32, 0u8, [0u8; 16]);
            let hi = (
                ns,
                ag,
                subject.to_bytes(),
                u8::MAX,
                u32::MAX,
                u8::MAX,
                [0xffu8; 16],
            );
            for entry in by_subject.range(lo..=hi)? {
                let (_, value) = entry?;
                visited += 1;
                if let Some(row) = primary.get(value.value())? {
                    if push(row.value())? {
                        break;
                    }
                }
            }
        }
        (None, Some(predicate)) => {
            index = ListIndex::Predicate;
            let by_predicate = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
            let lo = (ns, ag, predicate.raw(), 0u8, 0u8, [0u8; 16]);
            let hi = (ns, ag, predicate.raw(), u8::MAX, u8::MAX, [0xffu8; 16]);
            for entry in by_predicate.range(lo..=hi)? {
                let (_, value) = entry?;
                visited += 1;
                if let Some(row) = primary.get(value.value())? {
                    if push(row.value())? {
                        break;
                    }
                }
            }
        }
        (None, None) => {
            for entry in primary.iter()? {
                let (_, value) = entry?;
                visited += 1;
                if push(value.value())? {
                    break;
                }
            }
        }
    }
    Ok((
        out,
        ListAccess {
            index,
            index_rows_visited: visited,
        },
    ))
}

/// Every claim one `(subject, predicate)` cell holds, read out of the cell
/// index.
///
/// This is §5b's resolution step. The cell's membership is a bounded range
/// over one index prefix — the write-time ladder (§6c) already decided which
/// of its claims is current, so nothing here scans, ranks or intersects with
/// a candidate set.
///
/// Returns **every** row in the cell, current and displaced alike, because
/// the two are the only things that tell a cell which was emptied apart from
/// a cell that never existed. [`CellReadout::exists`] answers the first
/// question and [`CellReadout::current`] the second — the latter against
/// `Statement::is_current(now)`, which folds the validity window the stored
/// bit cannot carry (**I7**).
pub struct CellReadout {
    /// Every claim the cell holds, current and displaced.
    pub claims: Vec<Statement>,
    /// Cell-index rows the range visited. Equal to the cell's membership:
    /// the read touches no other predicate of the subject.
    pub index_rows_visited: usize,
    /// `true` when the read hit `limit` and the cell may hold more.
    pub truncated: bool,
}

impl CellReadout {
    /// Whether the index holds this cell at all.
    ///
    /// A cell holding only displaced claims **exists** — it was emptied, and
    /// §5b answers `EMPTY` naming the state that emptied it. A cell holding
    /// nothing does not exist, and §5b answers `EMPTY` naming no state. The
    /// two are different answers and this is what distinguishes them.
    #[must_use]
    pub fn exists(&self) -> bool {
        !self.claims.is_empty()
    }

    /// The claims a read may report a value from at `now`.
    ///
    /// `Statement::is_current(now)` is the authority: it conjoins the stored
    /// state with `[valid_from, valid_to)`, so a lapsed lease and a future
    /// plan are both excluded here although both are stored `Current` and
    /// both carry the index's `is_current` bit set.
    pub fn current(&self, now_unix_nanos: u64) -> impl Iterator<Item = &Statement> {
        self.claims
            .iter()
            .filter(move |s| s.is_current(now_unix_nanos))
    }
}

/// Read one cell out of the cell index.
///
/// `limit` of `0` means [`DEFAULT_LIST_LIMIT`].
pub fn statement_cell_read(
    rtxn: &ReadTransaction,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    limit: usize,
) -> Result<CellReadout, StatementOpError> {
    let cap = if limit == 0 {
        DEFAULT_LIST_LIMIT
    } else {
        limit.min(DEFAULT_LIST_LIMIT)
    };
    let (lo, hi) = cell_index_bounds(scope, subject.to_bytes(), predicate.raw());
    let mut ids: Vec<[u8; 16]> = Vec::new();
    let mut visited = 0usize;
    {
        let by_cell = rtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
        for entry in by_cell.range(lo..=hi)? {
            let (_, v) = entry?;
            visited += 1;
            ids.push(v.value());
            if ids.len() >= cap {
                break;
            }
        }
    }
    let truncated = ids.len() >= cap;

    let versions = VersionRead::open(rtxn, scope, None)?;
    let s_table = rtxn.open_statement_rows()?;
    let mut claims = Vec::with_capacity(ids.len());
    for sid in ids {
        let Some(m): Option<StatementMetadata> = s_table.get(&sid)?.map(|g| g.value()) else {
            continue;
        };
        // Unconditional scope wall, as on every index path.
        if m.namespace_id != scope.namespace_id || m.space_id_bytes != scope.space_id_bytes {
            continue;
        }
        // The cell is addressed by subject and predicate, so a row whose own
        // columns name a different pair is an index row the write that moved
        // it failed to carry along. It is not this cell's claim and is not
        // reported as one.
        if m.subject_entity_bytes != subject.to_bytes() || m.predicate_id != predicate.raw() {
            continue;
        }
        if !head_admitted(&versions, &m, RowVisibility::Retained, false)? {
            continue;
        }
        claims.push(statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?);
    }
    Ok(CellReadout {
        claims,
        index_rows_visited: visited,
        truncated,
    })
}

/// List the statements extracted within one session, narrowed by
/// `filter`'s row predicates and `extra`.
///
/// `session` names exactly one session. [`SessionId::NONE`] selects the
/// statements carrying no session and nothing else; every other value
/// selects that session and nothing else. No value means "every session" —
/// a caller wanting the whole space calls [`statement_list`] instead.
///
/// Anchored on [`STATEMENTS_BY_SESSION_TABLE`], so the walk visits one
/// session's rows rather than the space's. `filter.subject` is a row
/// predicate here, not an index anchor: a caller holding a subject more
/// selective than the session should anchor on the subject via
/// [`statement_list`] and narrow by session itself.
pub fn statement_list_in_session(
    rtxn: &ReadTransaction,
    scope: RowScope,
    session: SessionId,
    filter: &StatementListFilter,
    extra: &StatementPageExtra,
) -> Result<Vec<Statement>, StatementOpError> {
    let cap = if filter.limit == 0 {
        DEFAULT_LIST_LIMIT
    } else {
        filter.limit.min(DEFAULT_LIST_LIMIT)
    };
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;
    let want = session.raw();
    let by_session = rtxn.open_table(STATEMENTS_BY_SESSION_TABLE)?;
    let s_table = rtxn.open_statement_rows()?;
    let versions = VersionRead::open(rtxn, scope, None)?;
    let memories = crate::query_access::MemoryRead::open(rtxn, scope, None)?;
    let lo = (ns, ag, want, [0u8; 16]);
    let hi = (ns, ag, want, [0xffu8; 16]);
    let mut out = Vec::new();
    for entry in by_session.range(lo..=hi)? {
        let (k, _) = entry?;
        let (_, _, _, id) = k.value();
        let Some(m) = s_table.get(&id)?.map(|g| g.value()) else {
            continue;
        };
        if m.session_id != want
            || !statement_row_admits(&m, scope, &versions, filter, extra, &memories)?
        {
            continue;
        }
        out.push(statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?);
        if out.len() >= cap {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Keyset (seek) pagination.
// ---------------------------------------------------------------------------

/// The resume point for keyset pagination: the immutable statement id of
/// the last emitted row.
///
/// Every anchored page walk (subject, predicate, or unanchored) orders by
/// the statement id — a UUIDv7 that never changes for the life of the row.
/// Seeking strictly past this id can therefore neither gap a row that was
/// superseded / retracted / had its confidence recomputed between two page
/// fetches (its ordering position does not move) nor re-emit one. Mutable
/// attributes (`is_current`, `confidence`, `kind`, `predicate`, tombstone,
/// time) are applied as in-walk filters against the primary row, never as
/// cursor key columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementListCursor {
    pub id: [u8; 16],
}

impl StatementListCursor {
    fn from_row(m: &StatementMetadata) -> Self {
        Self {
            id: m.statement_id_bytes,
        }
    }
}

/// One page of a keyset-paginated statement listing.
pub struct StatementPage {
    /// Rows on this page, in the selected index's scan order.
    pub rows: Vec<Statement>,
    /// `true` when at least one more wire-visible row exists past the
    /// last row on this page.
    pub has_more: bool,
    /// Position of the last emitted row — the opaque resume point for the
    /// next page. `None` on an empty page.
    pub last: Option<StatementListCursor>,
}

/// Wire-visible predicates applied *inside* the page walk (they are not
/// index columns, so they must be evaluated per row before a row counts
/// toward `limit` — otherwise a page could come back short while a full
/// next page still exists).
#[derive(Clone, Copy, Debug, Default)]
pub struct StatementPageExtra {
    /// When `false`, tombstoned rows are excluded (matches the wire
    /// `include_tombstoned = false` default).
    pub include_tombstoned: bool,
    /// Optional object-time window `(lo, hi)` inclusive. Events match on
    /// `event_at`; other kinds when they are in force at some instant of it,
    /// over their half-open `[valid_from, valid_to)` window (an unset
    /// `valid_from` defaults to `extracted_at`, an unset `valid_to` is
    /// open-ended, and a window whose end is its start matches no range).
    pub time_range: Option<(u64, u64)>,
}

fn statement_time_admits(m: &StatementMetadata, lo: u64, hi: u64) -> bool {
    if m.kind == StatementKind::Event.as_u8() {
        m.event_at_unix_nanos
            .map(|t| t >= lo && t <= hi)
            .unwrap_or(false)
    } else {
        let from = m.valid_from_unix_nanos.unwrap_or(m.extracted_at_unix_nanos);
        ValidityInterval::stored(Some(from), m.valid_to_unix_nanos)
            .holds_during(Some(lo), hi.checked_add(1))
    }
}

/// A row is visible while one checked citation names a live memory in scope,
/// whether its subject is an entity or literal words.
pub fn statement_has_live_citation(
    m: &StatementMetadata,
    scope: RowScope,
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
) -> Result<bool, StatementOpError> {
    if m.scope() != scope {
        return Ok(false);
    }
    for citation in m.listed_citations() {
        let id = citation.memory_id().to_be_bytes();
        if memories.get(id)?.is_some_and(|source| {
            let source = source.value();
            source.memory_id_bytes == id
                && super::row_write::memory_in_scope(&source, scope)
                && source.is_active()
                && citation.end() <= source.text_size
        }) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn list_visibility(current_only: bool, include_tombstoned: bool) -> RowVisibility {
    match (current_only, include_tombstoned) {
        (true, _) => RowVisibility::Current,
        (false, true) => RowVisibility::Retained,
        (false, false) => RowVisibility::Visible,
    }
}

fn head_admitted(
    versions: &VersionRead<'_>,
    row: &StatementMetadata,
    visibility: RowVisibility,
    current_only: bool,
) -> Result<bool, StatementOpError> {
    Ok(versions
        .admitted_header(
            VersionRow::Statement(row.statement_id()),
            visibility,
            ValidityFilter::Any,
        )?
        .is_some()
        && (!current_only || row.currency == super::resolve::currency_byte::CURRENT))
}

fn statement_row_admits(
    m: &StatementMetadata,
    scope: RowScope,
    versions: &VersionRead<'_>,
    filter: &StatementListFilter,
    extra: &StatementPageExtra,
    memories: &crate::query_access::MemoryRead<'_>,
) -> Result<bool, StatementOpError> {
    if m.scope() != scope {
        return Ok(false);
    }
    if !head_admitted(
        versions,
        m,
        list_visibility(filter.current_only, extra.include_tombstoned),
        filter.current_only,
    )? {
        return Ok(false);
    }
    if let Some(subject) = filter.subject {
        if m.subject_entity_bytes != subject.to_bytes() {
            return Ok(false);
        }
    }
    if let Some(min) = filter.min_confidence {
        if m.confidence < min {
            return Ok(false);
        }
    }
    if let Some(want_kind) = filter.kind {
        if m.kind != want_kind.as_u8() {
            return Ok(false);
        }
    }
    // Predicate is no longer a resume-key column on the paged walk (it
    // pages by immutable id), so narrow on the row here.
    if let Some(want_pred) = filter.predicate {
        if m.predicate_id != want_pred.raw() {
            return Ok(false);
        }
    }
    if let Some((lo, hi)) = extra.time_range {
        if !statement_time_admits(m, lo, hi) {
            return Ok(false);
        }
    }
    for citation in m.listed_citations() {
        if memories
            .source(citation.memory_id(), false)?
            .is_some_and(|source| citation.end() <= source.text_size)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Keyset (seek) page over the statements matching `filter`, resuming
/// strictly past `after` when present.
///
/// Pages directly from the store over an **immutable** id-ordered index
/// (subject → [`STATEMENTS_BY_SUBJECT_ID_TABLE`], predicate →
/// [`STATEMENTS_BY_PREDICATE_ID_TABLE`], unanchored → the id-keyed primary
/// table), seeking strictly past the cursor's statement id instead of
/// materializing a fixed window and slicing it in memory. So rows beyond
/// the old 1000-row ceiling are reachable and each page costs one page's
/// worth of scan, not (pages × window).
///
/// Because the resume ordering is the statement id — which never changes
/// for the life of a row — a row that is superseded, retracted, or has its
/// confidence recomputed *between* two page fetches keeps its ordering
/// position: it can neither be gapped (relocated behind the cursor) nor
/// re-emitted. Every mutable, wire-visible predicate (`is_current`,
/// confidence, kind, predicate, tombstone, time) is applied in-walk
/// against the primary row via `statement_row_admits`, so `has_more`
/// and the returned `last` are exact.
pub fn statement_list_page(
    rtxn: &ReadTransaction,
    scope: RowScope,
    filter: &StatementListFilter,
    extra: &StatementPageExtra,
    after: Option<StatementListCursor>,
    limit: usize,
) -> Result<StatementPage, StatementOpError> {
    use std::ops::Bound;

    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;

    let mut rows: Vec<Statement> = Vec::new();
    let mut has_more = false;
    let mut last: Option<StatementListCursor> = None;

    // A page is limit=0 → nothing to return (callers validate limit >= 1,
    // but be defensive so an empty walk doesn't loop).
    if limit == 0 {
        return Ok(StatementPage {
            rows,
            has_more: false,
            last: None,
        });
    }

    let s_table = rtxn.open_statement_rows()?;
    let versions = VersionRead::open(rtxn, scope, None)?;
    let memories = crate::query_access::MemoryRead::open(rtxn, scope, None)?;

    // Push one admitted row; evaluates to `Ok(true)` when the page is now
    // full and a further admitted row was seen (so the caller should stop).
    //
    // Every `$m` handed here is a PRESENT primary row (the id-index entry it
    // came from was already resolved through `s_table.get`; a genuinely
    // absent row is skipped at that call site before reaching this macro). A
    // present row that fails to decode is corruption, not absence — so we
    // fail-stop with `DecodeFailed` rather than silently skipping it and
    // advancing the cursor past it, which would hide the corruption and drop
    // the row from every future page (invariant #7: no silent corruption).
    macro_rules! try_push {
        ($m:expr) => {{
            let m: StatementMetadata = $m;
            if statement_row_admits(&m, scope, &versions, filter, extra, &memories)? {
                let s = statement_from_metadata(&m).ok_or(StatementOpError::DecodeFailed)?;
                if rows.len() == limit {
                    has_more = true;
                    Ok::<bool, StatementOpError>(true)
                } else {
                    last = Some(StatementListCursor::from_row(&m));
                    rows.push(s);
                    Ok::<bool, StatementOpError>(false)
                }
            } else {
                Ok::<bool, StatementOpError>(false)
            }
        }};
    }

    match (filter.subject, filter.predicate) {
        (Some(subject), _) => {
            // Subject-anchored immutable index: (ns, ag, subject, id).
            // Its only varying column is the immutable statement id, so a
            // supersession / confidence recompute between pages cannot
            // relocate a row out from under the cursor. Resume strictly
            // past the cursor id; every discriminant (kind / predicate /
            // is_current / tombstone / confidence / time) is an in-walk
            // filter on the primary row via `statement_row_admits`.
            let by_subject_id = rtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
            let subj = subject.to_bytes();
            let lo_key = (ns, ag, subj, [0u8; 16]);
            let hi_key = (ns, ag, subj, [0xffu8; 16]);
            let lo_bound = match after {
                Some(c) => Bound::Excluded((ns, ag, subj, c.id)),
                None => Bound::Included(lo_key),
            };
            for entry in by_subject_id.range((lo_bound, Bound::Included(hi_key)))? {
                let (k, _) = entry?;
                let (_, _, _, id) = k.value();
                let Some(m) = s_table.get(&id)?.map(|g| g.value()) else {
                    continue;
                };
                if try_push!(m)? {
                    break;
                }
            }
        }
        (None, Some(predicate)) => {
            // Predicate-anchored immutable index: (ns, ag, pred, id). Same
            // id-ordered resume discipline as the subject path — the
            // mutable confidence bucket is a per-row filter, not a key
            // column, so a recompute between pages never gaps or dups.
            let by_predicate_id = rtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
            let pred = predicate.raw();
            let lo_key = (ns, ag, pred, [0u8; 16]);
            let hi_key = (ns, ag, pred, [0xffu8; 16]);
            let lo_bound = match after {
                Some(c) => Bound::Excluded((ns, ag, pred, c.id)),
                None => Bound::Included(lo_key),
            };
            for entry in by_predicate_id.range((lo_bound, Bound::Included(hi_key)))? {
                let (k, _) = entry?;
                let (_, _, _, id) = k.value();
                let Some(m) = s_table.get(&id)?.map(|g| g.value()) else {
                    continue;
                };
                if try_push!(m)? {
                    break;
                }
            }
        }
        (None, None) => {
            // No anchoring index — page the primary table, which is keyed
            // by statement id, seeking strictly past the cursor id.
            let lo_bound: Bound<[u8; 16]> = match after {
                Some(c) => Bound::Excluded(c.id),
                None => Bound::Unbounded,
            };
            for entry in s_table.range((lo_bound, Bound::Unbounded))? {
                let (_, v) = entry?;
                if try_push!(v.value())? {
                    break;
                }
            }
        }
    }

    Ok(StatementPage {
        rows,
        has_more,
        last,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers.
// ---------------------------------------------------------------------------

/// Find every active statement that cites `memory_id` in its
/// `evidence_inline` list.
///
/// Statements whose `evidence_inline` is empty (or which never carried
/// inline evidence) are skipped — they have nothing to cascade off.
/// Overflow-only evidence is skipped too, so the result is not the full
/// set of dependents.
///
/// Full table scan. Above
/// `STATEMENTS_CITING_MEMORY_SLOW_SCAN_THRESHOLD` rows the call emits a
/// `tracing::warn`.
///
/// No production call site: the FORGET cascade scans and mutates in one
/// pass via `cascade_forget_to_statements`, driven off
/// `STATEMENTS_BY_EVIDENCE_TABLE`.
pub fn statements_citing_memory(
    rtxn: &ReadTransaction,
    memory_id: MemoryId,
) -> Result<Vec<StatementId>, StatementOpError> {
    let memory_bytes = memory_id.to_be_bytes();
    let table = rtxn.open_statement_rows()?;
    let mut out = Vec::new();
    let mut scanned: usize = 0;
    for entry in table.iter()? {
        let (_, v) = entry?;
        let row: StatementMetadata = v.value();
        scanned += 1;
        if row.is_tombstoned() {
            continue;
        }
        if row
            .evidence_inline
            .iter()
            .any(|e| e.memory_id_bytes == memory_bytes)
        {
            out.push(row.statement_id());
        }
    }
    if scanned > STATEMENTS_CITING_MEMORY_SLOW_SCAN_THRESHOLD {
        tracing::warn!(
            target: "brain_metadata::statement",
            scanned,
            matched = out.len(),
            ?memory_id,
            "statements_citing_memory full-scanned above {threshold} rows — consider a STATEMENT_EVIDENCE_INDEX",
            threshold = STATEMENTS_CITING_MEMORY_SLOW_SCAN_THRESHOLD,
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests — keyset pagination under mid-page mutation.
//
// These exercise the exact defect the immutable-id resume closes: a row
// that changes a formerly-key column (is_current on the by-subject index,
// confidence bucket on the by-predicate index) between two page fetches.
// Under the old mutable-column cursor such a row was silently gapped or
// duplicated; under id-order resume it appears exactly once.
// ---------------------------------------------------------------------------
#[cfg(all(test, not(miri)))]
mod tests {
    use super::super::crud::rekey_predicate_index;
    use super::super::supersede::statement_supersede;
    use super::*;
    use crate::schema::predicate::predicate_intern;
    use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use crate::tables::memory::{flags, MemorySubject};
    use crate::tables::memory_payload::put_text_self_scoped;
    use crate::tables::statement::{metadata_from_statement, OpenStatementRows};
    use crate::test_support::FixtureGraphWrite;
    use brain_core::nodes::statement::EvidenceSpan;
    use brain_core::{
        Entity, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, LiteralId, LiteralSubject,
        MemoryKind, NamespaceId, SessionId, SourceGroup, SpaceId, StatementObject, SubjectRef,
        TrustTier,
    };

    const T0: u64 = 1_700_000_000_000_000_000;
    const SOURCE_TEXT: &str = "supporting text";

    fn test_scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn source_id() -> MemoryId {
        MemoryId::pack(test_scope().namespace_id, 1, 1)
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        open_db_with_source(test_scope(), source_id(), SOURCE_TEXT)
    }

    fn open_db_with_source(
        scope: RowScope,
        source: MemoryId,
        text: &str,
    ) -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db =
            crate::test_support::open_fixture_store(dir.path().join("md.redb"), scope.namespace_id);
        let wtxn = FixtureGraphWrite::begin(&db, scope, T0);
        let row = MemoryMetadata::new_active(
            source,
            scope.namespace(),
            scope.space(),
            SessionId::NONE,
            source.slot(),
            source.version(),
            Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            text.len().try_into().unwrap(),
            T0,
        );
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(source.to_be_bytes(), row)
            .unwrap();
        put_text_self_scoped(&wtxn, Some(&fixture_entity_keys()), source, text.as_bytes()).unwrap();
        wtxn.track_memory(source);
        wtxn.publish();
        (dir, db)
    }

    fn make_entity(db: &crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let normalized = crate::entity::ops::normalize_name(name);
        let e = Entity::new_active(id, EntityType::PERSON_ID, name.to_string(), normalized, T0);
        let wtxn = db.write_txn().unwrap();
        crate::entity::ops::entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Fact / Entity-object predicate. `is_stateful=false` keeps it
    /// cumulative, so many rows for one (subject, predicate) stay current.
    fn intern_cumulative_pred(db: &crate::MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            /* object: Entity */ 1,
            /* schema_version */ 1,
            "",
            /* is_stateful */ false,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fact(
        subject: EntityId,
        predicate: PredicateId,
        object: EntityId,
        confidence: f32,
    ) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            confidence,
            EvidenceRef::inline_from_slice(&[EvidenceEntry {
                memory_id: source_id(),
                source_group: SourceGroup::from_group_id(1),
                confidence_milli: 0,
                timestamp_unix_nanos: T0,
                extractor_id: ExtractorId::default(),
            }]),
            ExtractorId::from(0),
            T0,
            1,
        )
    }

    fn literal_statement_row() -> StatementMetadata {
        let mut statement = fact(EntityId::new(), PredicateId(1), EntityId::new(), 1.0);
        statement.subject = SubjectRef::Literal(LiteralId::from_bytes([1; 16]));
        statement.literal_subject = LiteralSubject::new("the source", None);
        let mut row = metadata_from_statement(&statement, test_scope());
        row.extend_canonical_citations(&[EvidenceSpan::whole(source_id(), SOURCE_TEXT).unwrap()]);
        row
    }

    fn publish_literal_source(
        write: &redb::WriteTransaction,
        memory: &MemoryMetadata,
        claim: &StatementMetadata,
        at: u64,
    ) {
        let mut versions = crate::VersionWriter::open(write, test_scope()).unwrap();
        let stamp = crate::RecordStamp::new(at, at, 0);
        crate::tables::memory::MemoryVersion::publish(&mut versions, stamp, memory).unwrap();
        crate::tables::statement::StatementVersion::publish(
            write,
            &mut versions,
            stamp,
            claim.clone(),
            &fixture_entity_keys(),
        )
        .unwrap();
    }

    fn literal_source_is_listed(forgotten: bool) -> bool {
        let (_dir, db) = open_db();
        let claim = literal_statement_row();
        let write = db.write_txn().unwrap();
        let mut memory = write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(source_id().to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        memory.set_flag(flags::ACTIVE, !forgotten);
        publish_literal_source(&write, &memory, &claim, T0);
        write
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(source_id().to_be_bytes(), &memory)
            .unwrap();
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let versions = VersionRead::open(&read, test_scope(), None).unwrap();
        let memories = crate::query_access::MemoryRead::open(&read, test_scope(), None).unwrap();
        statement_row_admits(
            &claim,
            test_scope(),
            &versions,
            &StatementListFilter::default(),
            &StatementPageExtra::default(),
            &memories,
        )
        .unwrap()
    }

    #[test]
    fn a_literal_subject_statement_is_listed_while_its_source_is_live() {
        assert!(literal_source_is_listed(false));
    }

    #[test]
    fn a_literal_subject_statement_is_hidden_once_its_source_is_forgotten() {
        assert!(!literal_source_is_listed(true));
    }

    #[test]
    fn a_filed_literal_statement_carries_its_source_span() {
        use brain_core::derivation_order::{DerivationStamp, OriginKey};
        use brain_core::nodes::assertion_derivation::{
            AssertionCandidate, AssertionCandidateParts, CandidateCitation, CandidateOutcome,
            CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
            ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
            DerivationKey, DetectedSpans,
        };
        use brain_core::nodes::{
            AssertionKind, AssertionPredicate, IngestedAt, Modality, Polarity, PredicateResolution,
            Recurrence, StructuralSlot,
        };
        use brain_core::time::Span;
        use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
        use std::sync::Arc;

        use crate::assertion_ports::AdmissionInput;
        use crate::schema::declared::DeclaredSchemaIds;
        use crate::space_schema::SchemaSnapshotLimits;
        use crate::tables::statement::StatementCitation;
        use crate::{
            commit_space_derivation, DerivationOrigin, DerivationSettlement, SpaceDerivation,
        };

        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let scope = RowScope::new(NamespaceId(7), identity.space());
        let source = MemoryId::pack(scope.namespace_id, 1, 1);
        let text = "Intake note. The patient's daughter called the ward.";
        let quote = "The patient's daughter called the ward.";
        let span = |part: &str| {
            let start = text.find(part).unwrap();
            Span::new(
                start.try_into().unwrap(),
                (start + part.len()).try_into().unwrap(),
            )
            .unwrap()
        };
        let fact_span = span(quote);
        let expected = EvidenceSpan::new(source, text, fact_span.start(), fact_span.end()).unwrap();
        let (_dir, db) = open_db_with_source(scope, source, text);
        let keys = fixture_entity_keys();
        let txn = db.statement_write_txn().unwrap();
        let revision = OriginKey::new(1).unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let id = source.to_be_bytes();
            let memory = memories.get(id).unwrap().unwrap().value();
            memories
                .insert(id, memory.with_encoded_at_lsn(revision.lsn()))
                .unwrap();
        }
        crate::extraction_queue_enqueue(&txn, source, T0).unwrap();

        let vocabulary = crate::system_schema::system_declarations()
            .unwrap()
            .baseline()
            .initial(identity)
            .unwrap()
            .compile_vocabulary(
                &DeclaredSchemaIds::default(),
                SchemaSnapshotLimits::EMBEDDED.view,
            )
            .unwrap();
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(source, DerivationGeneration::new(1).unwrap()).unwrap(),
            revision.lsn(),
            None,
            IngestedAt::from_commit_clock(T0),
            Arc::clone(vocabulary.schema()),
        )
        .unwrap();
        let literal_role = |slot, words: &str| CandidateRole::Slot {
            slot,
            value: CandidateSlot::Literal {
                text: words.into(),
                citation: CandidateCitation::Quote(CitationRef::Text(span(words))),
            },
        };
        let predicate_span = span("called");
        let roles = vec![
            literal_role(StructuralSlot::Subject, "The patient's daughter"),
            literal_role(StructuralSlot::Object, "the ward"),
        ];
        let limits = ComposeLimits {
            max_candidates: 1,
            max_roles: roles.len(),
        };
        let candidate = AssertionCandidate::new(AssertionCandidateParts {
            id: 1,
            text: quote.into(),
            span: CitationRef::Text(fact_span),
            kind: AssertionKind::Event,
            predicate: Some(CandidatePredicate {
                sense: AssertionPredicate::new(
                    "call".into(),
                    "contact by phone".into(),
                    Some("called".into()),
                    Some(predicate_span),
                    "en".into(),
                    PredicateResolution::Open,
                    text,
                )
                .unwrap(),
                citation: Some(CitationRef::Text(predicate_span)),
            }),
            roles,
            circumstances: Vec::new(),
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            recurrence: Recurrence::Single,
            property: None,
            attribution: Vec::new(),
            links: Vec::new(),
            nested: false,
            schema_generation: vocabulary.schema().schema_generation_id(),
        })
        .unwrap();
        let composed = ComposedAssertions::new(
            vec![ComposedCandidate {
                ordinal: 1,
                outcome: CandidateOutcome::Decoded(candidate),
            }],
            limits,
        )
        .unwrap();
        let findings =
            DetectedSpans::new(Vec::new(), vocabulary.detection_labels(), text, 0).unwrap();
        let input =
            AdmissionInput::new(identity, scope, &attempt, text, &findings, &composed).unwrap();
        let prepared =
            SpaceDerivation::prepare_assertions(&txn, &keys, &vocabulary, input, &|_| None)
                .unwrap();
        let derivation = SpaceDerivation::new(
            identity,
            scope.namespace(),
            DerivationOrigin::Extraction { memory_id: source },
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            DerivationStamp::new(revision, T0).unwrap(),
            DerivationSettlement::Assertions(prepared),
        )
        .unwrap();
        let applied = commit_space_derivation(txn, &derivation, &keys, Lsn(2)).unwrap();
        let documents = applied.into_documents();
        let [document] = documents.as_slice() else {
            panic!("expected one literal statement document: {documents:?}");
        };
        let rtxn = db.read_txn().unwrap();
        let rows = rtxn.open_statement_rows().unwrap();
        let row = rows.get(document.id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(
            row.literal_subject().unwrap().words(),
            "The patient's daughter"
        );
        assert!(row
            .listed_citations()
            .copied()
            .eq([StatementCitation::from(expected)]));
        assert!(row.canonical_citations().next().is_none());
    }

    fn create(db: &crate::MetadataDb, s: &Statement) -> StatementId {
        create_in_session(db, SessionId::NONE, s)
    }

    fn create_in_session(db: &crate::MetadataDb, session: SessionId, s: &Statement) -> StatementId {
        let wtxn = FixtureGraphWrite::begin(db, test_scope(), T0);
        let id = wtxn
            .create_authored_fact(test_scope(), session, s, &fixture_entity_keys(), T0)
            .unwrap()
            .stored_id(s.id);
        wtxn.publish();
        id
    }

    fn history_filter(
        subject: Option<EntityId>,
        predicate: Option<PredicateId>,
    ) -> StatementListFilter {
        StatementListFilter {
            subject,
            predicate,
            kind: None,
            current_only: false,
            min_confidence: None,
            limit: 0,
        }
    }

    /// Walk every remaining page from `after`, appending each row id.
    fn drain_pages(
        db: &crate::MetadataDb,
        filter: &StatementListFilter,
        mut after: Option<StatementListCursor>,
        page_size: usize,
        out: &mut Vec<[u8; 16]>,
    ) {
        let extra = StatementPageExtra::default();
        loop {
            let rtxn = db.read_txn().unwrap();
            let page =
                statement_list_page(&rtxn, test_scope(), filter, &extra, after, page_size).unwrap();
            for s in &page.rows {
                out.push(s.id.to_bytes());
            }
            if !page.has_more {
                break;
            }
            after = page.last;
        }
    }

    fn assert_each_once(seen: &[[u8; 16]], expected: &[[u8; 16]]) {
        use std::collections::BTreeSet;
        let unique: BTreeSet<[u8; 16]> = seen.iter().copied().collect();
        assert_eq!(
            unique.len(),
            seen.len(),
            "a row appeared on two pages (dup)"
        );
        let want: BTreeSet<[u8; 16]> = expected.iter().copied().collect();
        assert_eq!(&unique, &want, "pages did not tile the full set (gap)");
    }

    /// by_subject path: superseding an *uncollected* still-current
    /// cumulative row between pages flips its `is_current` 1→0. On the old
    /// cursor (which resumed including `is_current`) that relocated the row
    /// behind the cursor and it was silently gapped. Id-order resume keeps
    /// it in place.
    #[test]
    fn statement_history_page_tiles_the_chain_exactly() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "subject");
        let pred = intern_cumulative_pred(&db, "role");

        // A 5-version supersession chain (one chain_root, versions 1..=5).
        let root = create(&db, &fact(subj, pred, make_entity(&db, "obj0"), 0.9));
        let mut latest = root;
        for i in 1..5u64 {
            let next = fact(subj, pred, make_entity(&db, &format!("obj{i}")), 0.9);
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), T0 + i);
            latest =
                statement_supersede(&wtxn, test_scope(), SessionId::NONE, latest, &next, T0 + i)
                    .unwrap();
            wtxn.publish();
        }

        // Page at limit 2, following the last statement id to exhaustion.
        let mut versions: Vec<u32> = Vec::new();
        let mut ids: Vec<[u8; 16]> = Vec::new();
        let mut after = None;
        let mut pages = 0;
        loop {
            let rtxn = db.read_txn().unwrap();
            let page = statement_history_page(&rtxn, test_scope(), root, after, 2).unwrap();
            assert_eq!(
                page.total, 5,
                "total is the full chain length on every page"
            );
            assert_eq!(page.chain_root, root.to_bytes());
            for s in &page.rows {
                versions.push(s.version);
                ids.push(s.id.to_bytes());
            }
            pages += 1;
            assert!(pages <= 10, "cursor must terminate");
            match (page.has_more, page.last_statement_id) {
                (true, Some(v)) => after = Some(v),
                _ => break,
            }
        }

        // Exhaustive tiling: versions 1..=5, ascending, each exactly once.
        assert_eq!(versions, vec![1, 2, 3, 4, 5]);
        let uniq: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(uniq.len(), ids.len(), "no duplicate across pages");
        assert_eq!(pages, 3, "5 rows at limit 2 → 3 pages (2,2,1)");
    }

    #[test]
    fn statement_history_page_resume_past_exhaustion_is_empty_not_error() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "s");
        let pred = intern_cumulative_pred(&db, "p");
        let root = create(&db, &fact(subj, pred, make_entity(&db, "o"), 0.9));
        // Resuming after the final statement yields an empty page.
        let rtxn = db.read_txn().unwrap();
        let page = statement_history_page(&rtxn, test_scope(), root, Some(root), 10).unwrap();
        assert!(page.rows.is_empty());
        assert!(!page.has_more);
        assert_eq!(page.last_statement_id, None);
        assert_eq!(page.total, 1);
    }

    #[test]
    fn subject_history_page_survives_mid_page_supersession() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "subject");
        let pred = intern_cumulative_pred(&db, "knows");

        // Five cumulative (distinct-object) Facts, all current.
        let mut created: Vec<StatementId> = Vec::new();
        for i in 0..5 {
            let obj = make_entity(&db, &format!("obj{i}"));
            created.push(create(&db, &fact(subj, pred, obj, 0.9)));
        }

        let filter = history_filter(Some(subj), None);
        let mut seen: Vec<[u8; 16]> = Vec::new();

        // Page 1 (limit 2).
        let page1 = {
            let rtxn = db.read_txn().unwrap();
            statement_list_page(
                &rtxn,
                test_scope(),
                &filter,
                &StatementPageExtra::default(),
                None,
                2,
            )
            .unwrap()
        };
        assert_eq!(page1.rows.len(), 2);
        assert!(page1.has_more);
        for s in &page1.rows {
            seen.push(s.id.to_bytes());
        }
        let collected: std::collections::BTreeSet<[u8; 16]> =
            page1.rows.iter().map(|s| s.id.to_bytes()).collect();

        // Supersede an uncollected, still-current row.
        let victim = *created
            .iter()
            .find(|id| !collected.contains(&id.to_bytes()))
            .expect("an uncollected row exists");
        let replacement_obj = make_entity(&db, "replacement");
        let replacement = fact(subj, pred, replacement_obj, 0.9);
        let replacement_id = {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), T0 + 1);
            let id = statement_supersede(
                &wtxn,
                test_scope(),
                SessionId::NONE,
                victim,
                &replacement,
                T0,
            )
            .unwrap();
            let id_bytes = id.to_bytes();
            {
                let mut rows = wtxn.open_statement_rows_mut().unwrap();
                let mut row = rows.get(id_bytes).unwrap().unwrap().value();
                row.extend_canonical_citations(&[
                    EvidenceSpan::whole(source_id(), SOURCE_TEXT).unwrap()
                ]);
                rows.put_graph_row(&id_bytes, &row).unwrap();
            }
            wtxn.publish();
            id
        };

        // Continue paging from page 1's cursor.
        drain_pages(&db, &filter, page1.last, 2, &mut seen);

        // Every original row (the superseded one included, as history) plus
        // the replacement must appear exactly once.
        let mut expected: Vec<[u8; 16]> = created.iter().map(|id| id.to_bytes()).collect();
        expected.push(replacement_id.to_bytes());
        assert_each_once(&seen, &expected);
        assert!(
            seen.contains(&victim.to_bytes()),
            "superseded uncollected row was gapped"
        );
    }

    /// by_predicate path: recomputing an already-collected row's confidence
    /// upward between pages moved it across a bucket boundary. On the old
    /// cursor (which resumed including `confidence_bucket`) that relocated
    /// the row ahead of the cursor and it was emitted a second time. Id-order
    /// resume keeps it in place.
    #[test]
    fn predicate_history_page_survives_mid_page_confidence_recompute() {
        let (_dir, db) = open_db();
        let pred = intern_cumulative_pred(&db, "linked");

        // Five rows sharing the predicate, distinct subjects (so all stay
        // current), across distinct confidence buckets.
        let confidences = [0.1_f32, 0.3, 0.5, 0.7, 0.9];
        let mut created: Vec<StatementId> = Vec::new();
        for (i, c) in confidences.iter().enumerate() {
            let subj = make_entity(&db, &format!("s{i}"));
            let obj = make_entity(&db, &format!("o{i}"));
            created.push(create(&db, &fact(subj, pred, obj, *c)));
        }

        let filter = history_filter(None, Some(pred));
        let mut seen: Vec<[u8; 16]> = Vec::new();

        // Page 1 (limit 2) — id order, so the two earliest-created rows.
        let page1 = {
            let rtxn = db.read_txn().unwrap();
            statement_list_page(
                &rtxn,
                test_scope(),
                &filter,
                &StatementPageExtra::default(),
                None,
                2,
            )
            .unwrap()
        };
        assert_eq!(page1.rows.len(), 2);
        assert!(page1.has_more);
        for s in &page1.rows {
            seen.push(s.id.to_bytes());
        }

        // Recompute a page-1 row's confidence into a higher bucket, exactly
        // as the confidence sweep does (primary row + predicate index).
        let victim = page1.rows[0].id;
        {
            let wtxn = FixtureGraphWrite::begin(&db, test_scope(), T0 + 1);
            let old_conf = {
                let mut t = wtxn.open_statement_rows_mut().unwrap();
                let mut m = t.get(victim.to_bytes()).unwrap().unwrap().value();
                let old = m.confidence;
                m.confidence = 0.99;
                t.put_graph_row(&victim.to_bytes(), &m).unwrap();
                old
            };
            rekey_predicate_index(
                &wtxn,
                test_scope(),
                pred.raw(),
                StatementKind::Fact.as_u8(),
                old_conf,
                0.99,
                &victim.to_bytes(),
            )
            .unwrap();
            wtxn.publish();
        }

        drain_pages(&db, &filter, page1.last, 2, &mut seen);

        let expected: Vec<[u8; 16]> = created.iter().map(|id| id.to_bytes()).collect();
        assert_each_once(&seen, &expected);
    }

    /// Leave `victim`'s primary row present with object bytes that do not
    /// decode, as corruption in storage would. The statement row writer
    /// refuses to store such a row, so the bytes are written to the
    /// statements table directly, below every write path: no index or set is
    /// touched.
    fn corrupt_object_in_storage(db: &crate::MetadataDb, victim: StatementId) {
        const STORED_STATEMENTS: redb::TableDefinition<'static, [u8; 16], StatementMetadata> =
            redb::TableDefinition::new("statements");
        let undecodable = vec![0xFF, 0xFF, 0xFF, 0xFF];
        {
            let wtxn = db.statement_write_txn().unwrap();
            let mut rows = wtxn.open_statement_rows_mut().unwrap();
            let mut row = rows.get(victim.to_bytes()).unwrap().unwrap().value();
            row.object_blob = undecodable.clone();
            assert!(
                rows.put_graph_row(&victim.to_bytes(), &row).is_err(),
                "the statement row writer refuses an object that does not decode"
            );
        }
        let wtxn = db.write_txn().unwrap();
        {
            let mut rows = wtxn.open_table(STORED_STATEMENTS).unwrap();
            let mut row = rows.get(victim.to_bytes()).unwrap().unwrap().value();
            row.object_blob = undecodable;
            rows.insert(&victim.to_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// A PRESENT primary row whose object blob no longer decodes is
    /// corruption, not absence. Pagination must fail-stop (invariant #7:
    /// no silent corruption) rather than silently skip the row and advance
    /// the cursor past it — which would hide the corruption and drop the
    /// row from every future page.
    #[test]
    fn paginate_fails_stop_on_undecodable_present_row() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "subject");
        let pred = intern_cumulative_pred(&db, "knows");

        let mut created: Vec<StatementId> = Vec::new();
        for i in 0..3 {
            let obj = make_entity(&db, &format!("obj{i}"));
            created.push(create(&db, &fact(subj, pred, obj, 0.9)));
        }

        corrupt_object_in_storage(&db, created[1]);

        let filter = history_filter(Some(subj), None);
        let rtxn = db.read_txn().unwrap();
        let result = statement_list_page(
            &rtxn,
            test_scope(),
            &filter,
            &StatementPageExtra::default(),
            None,
            10,
        );
        match result {
            Err(StatementOpError::DecodeFailed) => {}
            Err(other) => panic!("expected DecodeFailed, got {other:?}"),
            Ok(_) => panic!("undecodable present row must fail-stop, not skip"),
        }
    }

    /// A genuinely ABSENT primary row (an id-index entry that outlived its
    /// primary row — the legitimately-swept / removed shape) is a benign
    /// skip: pagination returns the remaining rows with no error and never
    /// surfaces the absent one.
    #[test]
    fn paginate_skips_genuinely_absent_row() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "subject");
        let pred = intern_cumulative_pred(&db, "knows");

        let mut created: Vec<StatementId> = Vec::new();
        for i in 0..3 {
            let obj = make_entity(&db, &format!("obj{i}"));
            created.push(create(&db, &fact(subj, pred, obj, 0.9)));
        }

        // Remove one primary row, leaving its id-index entries dangling.
        let absent = created[1];
        {
            let wtxn = db.statement_write_txn().unwrap();
            {
                let mut t = wtxn.open_statement_rows_mut().unwrap();
                t.remove_graph_row(&absent.to_bytes()).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let filter = history_filter(Some(subj), None);
        let mut seen: Vec<[u8; 16]> = Vec::new();
        drain_pages(&db, &filter, None, 2, &mut seen);

        let expected: Vec<[u8; 16]> = created
            .iter()
            .filter(|id| **id != absent)
            .map(|id| id.to_bytes())
            .collect();
        assert_each_once(&seen, &expected);
        assert!(
            !seen.contains(&absent.to_bytes()),
            "genuinely absent row must be skipped"
        );
    }

    /// Non-paged live path (`statement_list`, the one graph/grounded RECALL
    /// walks). A PRESENT primary row whose object blob no longer decodes is
    /// corruption, not absence: `statement_list` must fail-stop with
    /// `DecodeFailed` (invariant #7) rather than silently omit the row — the
    /// same discipline the paged walk already enforces.
    #[test]
    fn statement_list_fails_stop_on_undecodable_present_row() {
        let (_dir, db) = open_db();
        let subj = make_entity(&db, "subject");
        let pred = intern_cumulative_pred(&db, "knows");

        let mut created: Vec<StatementId> = Vec::new();
        for i in 0..3 {
            let obj = make_entity(&db, &format!("obj{i}"));
            created.push(create(&db, &fact(subj, pred, obj, 0.9)));
        }

        corrupt_object_in_storage(&db, created[1]);

        let filter = history_filter(Some(subj), None);
        let rtxn = db.read_txn().unwrap();
        match statement_list(&rtxn, test_scope(), &filter) {
            Err(StatementOpError::DecodeFailed) => {}
            Err(other) => panic!("expected DecodeFailed, got {other:?}"),
            Ok(_) => panic!("undecodable present row must fail-stop, not skip"),
        }
    }

    #[test]
    fn statement_session_round_trips_with_and_without_a_session() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "session-round-trip-subject");
        let predicate = intern_cumulative_pred(&db, "session-round-trip-predicate");
        let session_id = create_in_session(
            &db,
            SessionId(7),
            &fact(
                subject,
                predicate,
                make_entity(&db, "session-seven-object"),
                0.9,
            ),
        );
        let default_id = create_in_session(
            &db,
            SessionId::NONE,
            &fact(
                subject,
                predicate,
                make_entity(&db, "session-default-object"),
                0.9,
            ),
        );
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_statement_rows().unwrap();
        assert_eq!(
            table
                .get(&session_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .session_id,
            7
        );
        assert_eq!(
            table
                .get(&default_id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .session_id,
            0
        );
    }

    #[test]
    fn statement_session_filter_excludes_other_sessions_and_sessionless_rows() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "session-filter-subject");
        let predicate = intern_cumulative_pred(&db, "session-filter-predicate");
        let seven = create_in_session(
            &db,
            SessionId(7),
            &fact(subject, predicate, make_entity(&db, "seven"), 0.9),
        );
        let _nine = create_in_session(
            &db,
            SessionId(9),
            &fact(subject, predicate, make_entity(&db, "nine"), 0.9),
        );
        let _none = create_in_session(
            &db,
            SessionId::NONE,
            &fact(subject, predicate, make_entity(&db, "none"), 0.9),
        );
        let rtxn = db.read_txn().unwrap();
        let rows = statement_list_in_session(
            &rtxn,
            test_scope(),
            SessionId(7),
            &history_filter(None, None),
            &StatementPageExtra::default(),
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|s| s.id.to_bytes()).collect::<Vec<_>>(),
            vec![seven.to_bytes()]
        );
    }

    #[test]
    fn statement_sessionless_filter_excludes_session_tagged_rows() {
        let (_dir, db) = open_db();
        let subject = make_entity(&db, "sessionless-filter-subject");
        let predicate = intern_cumulative_pred(&db, "sessionless-filter-predicate");
        let _seven = create_in_session(
            &db,
            SessionId(7),
            &fact(subject, predicate, make_entity(&db, "tagged"), 0.9),
        );
        let none = create_in_session(
            &db,
            SessionId::NONE,
            &fact(subject, predicate, make_entity(&db, "untagged"), 0.9),
        );
        let rtxn = db.read_txn().unwrap();
        let rows = statement_list_in_session(
            &rtxn,
            test_scope(),
            SessionId::NONE,
            &history_filter(None, None),
            &StatementPageExtra::default(),
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|s| s.id.to_bytes()).collect::<Vec<_>>(),
            vec![none.to_bytes()]
        );
    }

    // -----------------------------------------------------------------
    // Entity fixtures.
    //
    // An entity is created BY a mention: the identity row carries only
    // the name tag, and the spelling is sealed under the writing
    // subject's data key. A fixture needs a key source and a
    // contributing subject even when all it wants is for an entity to
    // exist.
}
