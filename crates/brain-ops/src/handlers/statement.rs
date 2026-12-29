//! Exact-space claim reads and statement-create request validation.

use std::cell::Cell;

use crate::error::OpError;
use crate::handlers::entity::EntityCaptions;
use crate::handlers::limits::{check_byte_len, QNAME_MAX_BYTES, STATEMENT_VALUE_MAX_BYTES};
use crate::metrics::read_degrade::{global as read_degrade_metrics, ReadDegradeReason};
use brain_core::nodes::relation::ValidityFilter;
use brain_core::{EntityId, Statement, StatementId, StatementKind, SubjectRef};
use brain_metadata::query_access::MemoryRead;
use brain_metadata::schema::predicate::predicate_lookup_by_qname;
use brain_metadata::schema::qnames::PredicateQnames;
use brain_metadata::schema::store::schema_active;
use brain_metadata::statement::{
    evidence_overflow_load, statement_get_scoped, statement_list_page, StatementHistoryPage,
    StatementListCursor, StatementListFilter, StatementOpError, StatementPageExtra,
};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::{DeclScope, RowVisibility, VersionRead};
use brain_protocol::{
    EntityCaptionWire, StatementCreateRequest, StatementGetRequest, StatementGetResponse,
    StatementHistoryRequest, StatementHistoryResponseFrame, StatementListRequest,
    StatementListResponseFrame, StatementView,
};

/// How long a retracted claim stays on record before it is reclaimed: 30
/// days, answered as STATEMENT_RETRACT's `will_zero_at_unix_nanos`.
pub const RETRACT_GRACE_NANOS: u64 = 30 * 24 * 60 * 60 * 1_000_000_000;
const LIST_LIMIT_MAX: u32 = 1000;

/// STATEMENT_GET answered from `rtxn` for a caller in `scope`. A statement
/// of another `(namespace, space)` reads as NotFound.
///
/// # Errors
/// `NotFound` for an absent or foreign statement; a storage or chain fault.
pub fn statement_get_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: StatementGetRequest,
) -> Result<StatementGetResponse, OpError> {
    let id = StatementId::from(req.statement_id);

    let versions = VersionRead::open(rtxn, scope, None).map_err(StatementOpError::from)?;
    let read = |id| {
        statement_get_scoped(
            &versions,
            id,
            keys,
            RowVisibility::Retained,
            ValidityFilter::Any,
        )
        .map_err(|error| OpError::Internal(format!("statement version: {error}")))
    };
    let current = read(id)?.ok_or_else(|| OpError::NotFound {
        what: "statement",
        detail: format!("{id:?}"),
    })?;
    let (current, returned_via_supersession) = if req.follow_supersession {
        resolve_supersession_head(read, id, current)?
    } else {
        (current, false)
    };

    let view = project_view(
        rtxn,
        scope,
        &mut PredicateQnames::new(),
        &mut EntityCaptions::new(keys, scope),
        &current,
    )?;
    Ok(StatementGetResponse {
        statement: view,
        returned_via_supersession,
    })
}

/// STATEMENT_HISTORY answered from `rtxn` for a caller in `scope`: one page
/// of the anchor's supersession chain. A foreign anchor reads as NotFound.
///
/// # Errors
/// `InvalidRequest` for a limit outside `1..=1000` or a cursor of another
/// tenant, toggle or chain; `NotFound` for an absent or foreign anchor.
pub fn statement_history_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: StatementHistoryRequest,
) -> Result<StatementHistoryResponseFrame, OpError> {
    if req.limit == 0 || req.limit > LIST_LIMIT_MAX {
        return Err(OpError::InvalidRequest("limit must be in 1..=1000".into()));
    }
    let anchor = StatementId::from(req.anchor_id);
    // Decode the resume point. The cursor binds the `include_tombstoned` toggle,
    // so echoing one back with a different toggle is rejected (`stale_cursor`).
    let resume = decode_history_cursor(&req.cursor, scope, req.include_tombstoned)?;
    let first_page = resume.is_none();
    let after_statement_id = resume.map(|(_, id)| id);

    let (items_storage, chain_root, total, next_cursor) = {
        let page = StatementHistoryPage::read(
            rtxn,
            scope,
            anchor,
            after_statement_id,
            req.limit as usize,
            req.include_tombstoned,
        )
        .map_err(OpError::from)?;

        // A resumed cursor must name the same chain the anchor resolves to — a
        // cursor minted for one anchor cannot be replayed against another chain.
        if let Some((cursor_root, _)) = resume {
            if cursor_root != page.chain_root {
                return Err(OpError::InvalidRequest(
                    "stale_cursor: anchor changed between pages".into(),
                ));
            }
        }

        // First-page-only absence: an anchor that resolves but whose whole chain
        // has no present rows is NotFound. A
        // resumed page past exhaustion is a valid empty final page, not an error.
        if first_page && page.total == 0 {
            return Err(OpError::NotFound {
                what: "statement",
                detail: format!("{anchor:?}"),
            });
        }

        let mut qnames = PredicateQnames::new();
        let mut captions = EntityCaptions::new(keys, scope);
        let mut items = Vec::with_capacity(page.rows.len());
        for s in &page.rows {
            items.push(project_view(rtxn, scope, &mut qnames, &mut captions, s)?);
        }
        let next = match (page.has_more, page.last_statement_id) {
            (true, Some(id)) => {
                encode_history_cursor(scope, req.include_tombstoned, page.chain_root, id)
            }
            _ => Vec::new(),
        };
        (items, page.chain_root, page.total, next)
    };

    Ok(StatementHistoryResponseFrame {
        total_versions: total,
        items: items_storage,
        chain_root,
        next_cursor,
        is_final: true,
    })
}

// History pagination cursor: `[ns(4) | space(16) | include_tombstoned(1) |
// chain_root(16) | last_statement_id(16)]`.
// The cursor is bound to the caller's scope and tombstone filter.
const HISTORY_CURSOR_LEN: usize = 4 + 16 + 1 + 16 + 16;

fn encode_history_cursor(
    scope: brain_metadata::RowScope,
    include_tombstoned: bool,
    chain_root: [u8; 16],
    last_statement_id: StatementId,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HISTORY_CURSOR_LEN);
    out.extend_from_slice(&scope.namespace_id.to_le_bytes());
    out.extend_from_slice(&scope.space_id_bytes);
    out.push(u8::from(include_tombstoned));
    out.extend_from_slice(&chain_root);
    out.extend_from_slice(&last_statement_id.to_bytes());
    out
}

/// Decode a history cursor to `(chain_root, last_statement_id)`. Empty ⇒ first page
/// (`None`). Verifies tenant scope and the `include_tombstoned` toggle.
fn decode_history_cursor(
    cursor: &[u8],
    scope: brain_metadata::RowScope,
    include_tombstoned: bool,
) -> Result<Option<([u8; 16], StatementId)>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    if cursor.len() != HISTORY_CURSOR_LEN {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let mut ns = [0u8; 4];
    ns.copy_from_slice(&cursor[..4]);
    if u32::from_le_bytes(ns) != scope.namespace_id || cursor[4..20] != scope.space_id_bytes {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    if cursor[20] != u8::from(include_tombstoned) {
        return Err(OpError::InvalidRequest(
            "stale_cursor: include_tombstoned changed between pages".into(),
        ));
    }
    let mut root = [0u8; 16];
    root.copy_from_slice(&cursor[21..37]);
    let mut id = [0u8; 16];
    id.copy_from_slice(&cursor[37..]);
    Ok(Some((root, StatementId::from_bytes(id))))
}

/// the scope's statements matching the request's filters.
///
/// # Errors
/// `InvalidRequest` for a limit outside `1..=1000`, a malformed predicate or a
/// cursor of another tenant or filter set; `PredicateNotInSchema` for an
/// unknown predicate under an active schema.
pub fn statement_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: StatementListRequest,
) -> Result<StatementListResponseFrame, OpError> {
    if req.limit == 0 || req.limit > LIST_LIMIT_MAX {
        return Err(OpError::InvalidRequest("limit must be in 1..=1000".into()));
    }
    let filter_sig = statement_list_filter_signature(&req);
    let resume_after = decode_statement_cursor(&req.cursor, scope, &filter_sig)?;
    // The predicate filter resolves in the scope the caller reads in.
    let caller_space = scope.space_id_bytes;
    // Wire filter byte: `0` = no filter; any non-zero byte is the
    // `brain_core` kind byte + 1 (so `1=Fact … 6=Directive`, `7+ = Custom`).
    let kind = match req.kind {
        0 => None,
        b => Some(StatementKind::from_u8(b - 1)),
    };
    let subject = if req.subject == [0u8; 16] {
        None
    } else {
        Some(EntityId::from(req.subject))
    };

    let (items_storage, next_cursor) = {
        // Resolve optional predicate qname → PredicateId.
        //
        // Schemaless mode: an unknown qname must not be an error —
        // it just yields an empty result set. Schema-strict mode:
        // it must be a `PredicateNotInSchema` so clients can tell
        // their vocabulary from a typo.
        let predicate = if req.predicate.is_empty() {
            None
        } else {
            validate_predicate_qname(&req.predicate)?;
            let (ns, name) = split_qname(&req.predicate)?;
            let active_version = schema_active(rtxn, DeclScope::space(ns, caller_space))
                .map_err(|e| OpError::Internal(format!("schema_active: {e}")))?;
            match predicate_lookup_by_qname(rtxn, DeclScope::space(ns, caller_space), name)
                .map_err(OpError::from)?
            {
                Some(p) => Some(p.id),
                None => {
                    if let Some(version) = active_version {
                        return Err(OpError::PredicateNotInSchema {
                            predicate: req.predicate.clone(),
                            namespace: ns.to_string(),
                            version,
                        });
                    }
                    // Schemaless: no rows could match, so short-circuit.
                    return Ok(StatementListResponseFrame::from_page(
                        Vec::new(),
                        Vec::new(),
                    ));
                }
            }
        };

        let filter = StatementListFilter {
            subject,
            predicate,
            kind,
            current_only: req.only_current,
            min_confidence: if req.min_confidence > 0.0 {
                Some(req.min_confidence)
            } else {
                None
            },
            // `statement_list_page` takes its page size as an explicit
            // argument; the struct field is unused on this path.
            limit: 0,
        };
        // Tombstone and time-range are not index columns; push them into
        // the page walk so a page is exactly the wire-visible rows and
        // `has_more` is exact (never a short page hiding a full next one).
        let time_range =
            if req.time_range_start_unix_nanos != 0 || req.time_range_end_unix_nanos != 0 {
                let lo = req.time_range_start_unix_nanos;
                let hi = if req.time_range_end_unix_nanos == 0 {
                    u64::MAX
                } else {
                    req.time_range_end_unix_nanos
                };
                Some((lo, hi))
            } else {
                None
            };
        let extra = StatementPageExtra {
            include_tombstoned: req.include_tombstoned,
            time_range,
        };

        // A caller naming BOTH a subject and a predicate has declared a
        // `(subject, predicate)` CELL, which is addressed rather than scanned:
        // the read visits one cell-index row per claim in that cell and
        // touches no other predicate of the subject.
        //
        // `only_current` means something stricter on this path, and that is
        // the point. Currency is computed at the read instant, so a claim
        // whose validity window has lapsed or has not opened is not current
        // although its stored state reads `Current` (**I7**: time eligibility
        // is never stored). A live contest voids the cell's currency, so a
        // contested cell lists the contesting claims and not the row the cell
        // index still shows as current.
        let (page_rows, has_more, last) = match crate::resolution::declared_cell(subject, predicate)
        {
            Some(cell) => {
                let versions =
                    VersionRead::open(rtxn, scope, None).map_err(StatementOpError::from)?;
                let memories =
                    MemoryRead::open(rtxn, scope, None).map_err(StatementOpError::from)?;
                let visibility = if req.include_tombstoned && !req.only_current {
                    RowVisibility::Retained
                } else {
                    RowVisibility::Visible
                };
                let citation_error = Cell::new(None);
                let admits = |st: &Statement| -> bool {
                    if st.subject != SubjectRef::Entity(cell.subject)
                        || st.predicate != cell.predicate
                    {
                        return false;
                    }
                    if req.min_confidence > 0.0 && st.confidence < req.min_confidence {
                        return false;
                    }
                    if let Some(want_kind) = kind {
                        if st.kind != want_kind {
                            return false;
                        }
                    }
                    if time_range
                        .is_some_and(|(lo, hi)| !crate::resolution::time_admits(st, lo, hi))
                    {
                        return false;
                    }
                    let canonical = || -> Result<bool, StatementOpError> {
                        let Some(version) = versions.read_statement(
                            st.id,
                            visibility,
                            ValidityFilter::Any,
                            keys,
                        )?
                        else {
                            return Ok(false);
                        };
                        for citation in version.row().listed_citations() {
                            if memories
                                .source(citation.memory_id(), false)?
                                .is_some_and(|source| {
                                    citation.end() <= source.text_size
                                        && source.subject().is_none_or(|id| keys.holds_subject(id))
                                })
                            {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    };
                    match canonical() {
                        Ok(admitted) => admitted,
                        Err(error) => {
                            citation_error.set(Some(error));
                            false
                        }
                    }
                };
                let cell_page = crate::resolution::cell_page(
                    rtxn,
                    scope,
                    cell,
                    req.only_current,
                    crate::clock::now_unix_nanos(),
                    crate::resolution::PageWindow {
                        after: resume_after.map(|c| c.id),
                        limit: req.limit as usize,
                    },
                    &admits,
                )?;
                if let Some(error) = citation_error.into_inner() {
                    return Err(error.into());
                }
                // A cell holding more claims than one read returns is
                // pathological (77.7% of cells hold exactly one), and the
                // rows past the cap are not reachable by paging: every page
                // resumes inside the same capped read. There is no wire field
                // to say so, so it is said here rather than dropped.
                if cell_page.truncated {
                    tracing::warn!(
                        subject = ?cell.subject,
                        predicate = cell.predicate.raw(),
                        returned = cell_page.rows.len(),
                        "cell read hit its row cap; claims past it are not listed"
                    );
                }
                (
                    cell_page.rows,
                    cell_page.has_more,
                    cell_page.last.map(|id| StatementListCursor { id }),
                )
            }
            // No cell declared: a subject-only, predicate-only or unanchored
            // listing pages from the store, seeking strictly past the cursor
            // and applying every predicate in the walk.
            None => {
                let page = statement_list_page(
                    rtxn,
                    scope,
                    &filter,
                    &extra,
                    resume_after,
                    req.limit as usize,
                )
                .map_err(OpError::from)?;
                (page.rows, page.has_more, page.last)
            }
        };

        let mut qnames = PredicateQnames::new();
        let mut captions = EntityCaptions::new(keys, scope);
        let mut out = Vec::with_capacity(page_rows.len());
        for s in &page_rows {
            out.push(project_view(rtxn, scope, &mut qnames, &mut captions, s)?);
        }
        let next_cursor = match (has_more, last) {
            (true, Some(c)) => encode_statement_cursor(scope, &filter_sig, &c),
            _ => Vec::new(),
        };
        (out, next_cursor)
    };

    Ok(StatementListResponseFrame::from_page(
        items_storage,
        next_cursor,
    ))
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Hop cap for the `STATEMENT_GET` supersession walk.
///
/// A supersession chain grows by one row each time the same claim is
/// corrected, so it is legitimately far longer than a merge redirect —
/// nothing in the substrate caps it, the chain's `version` column is a
/// `u32`, and `statement_history` pages a chain rather than truncating
/// it. The cap therefore sits far above any chain a correcting writer
/// could plausibly build, while still turning a corrupt cycle into a
/// bounded sequence of point reads inside one read transaction instead
/// of a loop that never ends.
const STATEMENT_SUPERSESSION_MAX_HOPS: usize = 1024;

/// Walk `superseded_by` from `start` to the head of its supersession
/// chain, returning the head row and whether any hop was taken.
///
/// Returns [`OpError::SupersessionChainCycle`] if the chain is longer
/// than [`STATEMENT_SUPERSESSION_MAX_HOPS`] — a cycle, which no write
/// path can create and which would otherwise spin forever inside a read
/// that never yields to the executor.
fn resolve_supersession_head(
    read: impl Fn(StatementId) -> Result<Option<Statement>, OpError>,
    anchor: StatementId,
    start: Statement,
) -> Result<(Statement, bool), OpError> {
    let mut current = start;
    let mut followed = false;
    for _ in 0..=STATEMENT_SUPERSESSION_MAX_HOPS {
        let Some(succ) = current.superseded_by else {
            return Ok((current, followed));
        };
        followed = true;
        current = read(succ)?.ok_or_else(|| {
            OpError::PermanentFault(format!("chain dangling at {succ:?} from {anchor:?}"))
        })?;
    }
    Err(OpError::SupersessionChainCycle {
        what: "statement",
        detail: format!("{anchor:?}"),
    })
}

fn validate_predicate_qname(q: &str) -> Result<(), OpError> {
    if q.is_empty() {
        return Err(OpError::InvalidRequest(
            "predicate must be non-empty".into(),
        ));
    }
    check_byte_len("predicate qname", q.len(), QNAME_MAX_BYTES)?;
    if !q.contains(':') {
        return Err(OpError::InvalidRequest(
            "predicate must use \"namespace:name\" form".into(),
        ));
    }
    Ok(())
}

/// The request checks every STATEMENT_CREATE passes: a
/// `namespace:name` predicate within `QNAME_MAX_BYTES`, a confidence in `[0, 1]`, and a text or
/// blob value within `STATEMENT_VALUE_MAX_BYTES`.
///
/// # Errors
/// `InvalidRequest` naming the first check the request fails.
pub fn validate_statement_create_request(req: &StatementCreateRequest) -> Result<(), OpError> {
    validate_predicate_qname(&req.predicate)?;
    if req.confidence.is_nan() || !(0.0..=1.0).contains(&req.confidence) {
        return Err(OpError::InvalidRequest(
            "confidence must be in [0, 1] and not NaN".into(),
        ));
    }
    if let brain_protocol::StatementObjectWire::Value(value) = &req.object {
        let (field, len) = match value {
            brain_protocol::StatementValueWire::Text(text) => ("statement text value", text.len()),
            brain_protocol::StatementValueWire::Blob(blob) => ("statement blob value", blob.len()),
            _ => return Ok(()),
        };
        check_byte_len(field, len, STATEMENT_VALUE_MAX_BYTES)?;
    }
    Ok(())
}

fn split_qname(q: &str) -> Result<(&str, &str), OpError> {
    let (ns, name) = q
        .split_once(':')
        .ok_or_else(|| OpError::InvalidRequest("predicate missing ':' separator".into()))?;
    Ok((ns, name))
}

// ---------------------------------------------------------------------------
// STATEMENT_LIST keyset-pagination cursor.
//
// The cursor is opaque bytes on the wire (a `bytes` field — the manifest
// is unchanged and no SDK parses it). It carries the owning scope so a
// token minted for one tenant is rejected against another, a signature of
// the query filters so a mid-pagination filter change fails closed rather
// than mis-resuming, and the last row's exact index position so the next
// page seeks strictly past it in-store (no in-memory window, rows past
// 1000 reachable).
// ---------------------------------------------------------------------------

/// `namespace_id(4) + space_id(16) + filter_sig(8) + id(16)`.
const STATEMENT_CURSOR_LEN: usize = 4 + 16 + 8 + 16;

fn statement_list_filter_signature(req: &StatementListRequest) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(&req.subject);
    h.update(&(req.predicate.len() as u32).to_le_bytes());
    h.update(req.predicate.as_bytes());
    h.update(&[
        req.kind,
        u8::from(req.only_current),
        u8::from(req.include_tombstoned),
    ]);
    h.update(&req.min_confidence.to_le_bytes());
    h.update(&req.time_range_start_unix_nanos.to_le_bytes());
    h.update(&req.time_range_end_unix_nanos.to_le_bytes());
    let full = h.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&full.as_bytes()[..8]);
    out
}

fn encode_statement_cursor(
    scope: brain_metadata::RowScope,
    sig: &[u8; 8],
    c: &StatementListCursor,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(STATEMENT_CURSOR_LEN);
    out.extend_from_slice(&scope.namespace_id.to_le_bytes());
    out.extend_from_slice(&scope.space_id_bytes);
    out.extend_from_slice(sig);
    out.extend_from_slice(&c.id);
    out
}

fn decode_statement_cursor(
    cursor: &[u8],
    scope: brain_metadata::RowScope,
    sig: &[u8; 8],
) -> Result<Option<StatementListCursor>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    if cursor.len() != STATEMENT_CURSOR_LEN {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let mut ns = [0u8; 4];
    ns.copy_from_slice(&cursor[..4]);
    if u32::from_le_bytes(ns) != scope.namespace_id || cursor[4..20] != scope.space_id_bytes {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    if cursor[20..28] != *sig {
        return Err(OpError::InvalidRequest(
            "stale_cursor: filters changed between pages".into(),
        ));
    }
    let mut id = [0u8; 16];
    id.copy_from_slice(&cursor[28..44]);
    Ok(Some(StatementListCursor { id }))
}

/// Project a storage `Statement` to a wire `StatementView` by
/// resolving the `PredicateId` to its `"namespace:name"` canonical
/// string. Inline-evidence overflow is resolved to inline form when
/// possible (single-shot read).
///
/// `qnames` is the caller's resolver, shared across a page. It memoises
/// the registry, so a projection loop costs one lookup per DISTINCT
/// predicate rather than one per row, and it names an unresolvable
/// predicate with the empty sentinel instead of failing. One row whose
/// predicate row has gone would otherwise deny the caller every healthy
/// row beside it.
///
/// An overflow row the store no longer has degrades the same way: the
/// statement projects with an empty evidence list. That empty list is
/// indistinguishable from a statement that genuinely cites nothing, because
/// `StatementView` has no field for "evidence incomplete" and adding one
/// would change the protocol. Both degrades are counted into the degraded-row
/// family, so the condition has a rate an operator can alert on even where
/// the projected value looks healthy.
fn project_view(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    qnames: &mut PredicateQnames,
    captions: &mut EntityCaptions<'_>,
    s: &Statement,
) -> Result<StatementView, OpError> {
    let qname = qnames.resolve(rtxn, s.predicate);
    // The resolver blanks a predicate it cannot name and memoises the
    // answer, so the row-level count lives here: an operator needs the rate
    // of claims reaching clients unnamed, not the number of registry
    // entries that went missing.
    if qname.is_empty() {
        read_degrade_metrics().inc(ReadDegradeReason::PredicateQnameMissing);
    }

    // If evidence is overflow, resolve to inline form so consumers
    // don't need a second op to read the memory ids. A future
    // STATEMENT_ADD_EVIDENCE will let callers fetch the per-entry
    // metadata separately if needed.
    let mut s = s.clone();
    if let brain_core::EvidenceRef::Overflow(id) = s.evidence {
        let entries = evidence_overflow_load(rtxn, scope, id)
            .map_err(OpError::from)?
            .unwrap_or_else(|| {
                // A live statement pointing at an overflow row the store no
                // longer has is an inconsistency inside one read transaction,
                // not a client error. The claim, its subject, its predicate,
                // and its history are still true and worth returning, so
                // project the row without its citations rather than denying
                // every healthy row on the same page.
                tracing::warn!(
                    statement_id = ?s.id,
                    overflow_id = ?id,
                    "statement references an evidence-overflow row that is gone; projecting with no evidence"
                );
                read_degrade_metrics().inc(ReadDegradeReason::EvidenceOverflowMissing);
                Vec::new()
            });
        let mut sv = smallvec::SmallVec::<
            [brain_core::EvidenceEntry; brain_core::INLINE_EVIDENCE_CAP],
        >::new();
        for e in entries.into_iter().take(brain_core::INLINE_EVIDENCE_CAP) {
            sv.push(e);
        }
        s.evidence = brain_core::EvidenceRef::inline(sv);
    }

    let subject = match s.subject {
        SubjectRef::Entity(id) => captions.caption(rtxn, id)?,
        SubjectRef::Literal(_) => EntityCaptionWire {
            name: s
                .literal_subject
                .as_ref()
                .map(|literal| literal.words().to_owned()),
            kind: None,
        },
        SubjectRef::Pending(_) | SubjectRef::Memory(_) => EntityCaptionWire::default(),
    };
    let object = match s.object {
        brain_core::StatementObject::Entity(id) => captions.caption(rtxn, id)?,
        _ => EntityCaptionWire::default(),
    };
    let mut view = StatementView::from_statement(&s, qname).with_captions(subject, object);
    if let brain_core::EvidenceRef::Inline(entries) = &s.evidence {
        view.assertion_times = crate::handlers::relation::cited_assertion_times(
            rtxn,
            brain_metadata::AssertionProjection::Statement(s.id),
            entries.iter().map(|entry| entry.memory_id),
            brain_core::INLINE_EVIDENCE_CAP,
        )?;
    }
    if !view.assertion_times.is_empty() {
        view.event_at_unix_nanos = None;
    }
    Ok(view)
}

#[cfg(test)]
mod cursor_tests {
    use super::{
        decode_history_cursor, decode_statement_cursor, encode_history_cursor,
        encode_statement_cursor, StatementId, StatementListCursor,
    };
    use brain_metadata::RowScope;

    fn scope() -> RowScope {
        RowScope::from_bytes(1, [7u8; 16])
    }

    #[test]
    fn statement_list_cursor_rejects_a_truncated_id() {
        let sig = [2; 8];
        let cursor = encode_statement_cursor(scope(), &sig, &StatementListCursor { id: [1; 16] });
        assert!(decode_statement_cursor(&cursor[..cursor.len() - 1], scope(), &sig).is_err());
    }

    #[test]
    fn round_trips_chain_root_and_statement_id() {
        let root = [0xAB; 16];
        let id = StatementId::from_bytes([0xCD; 16]);
        let c = encode_history_cursor(scope(), false, root, id);
        let got = decode_history_cursor(&c, scope(), false).unwrap();
        assert_eq!(got, Some((root, id)));
    }

    #[test]
    fn empty_cursor_is_first_page() {
        assert_eq!(decode_history_cursor(&[], scope(), false).unwrap(), None);
    }

    #[test]
    fn toggled_include_tombstoned_is_stale() {
        let c = encode_history_cursor(scope(), false, [1; 16], StatementId::from_bytes([3; 16]));
        assert!(decode_history_cursor(&c, scope(), true).is_err());
    }

    #[test]
    fn foreign_tenant_cursor_rejected() {
        let c = encode_history_cursor(scope(), false, [1; 16], StatementId::from_bytes([3; 16]));
        let other = RowScope::from_bytes(2, [7u8; 16]);
        assert!(decode_history_cursor(&c, other, false).is_err());
        let other_space = RowScope::from_bytes(1, [9u8; 16]);
        assert!(decode_history_cursor(&c, other_space, false).is_err());
    }

    #[test]
    fn malformed_cursor_rejected() {
        assert!(decode_history_cursor(&[1, 2, 3], scope(), false).is_err());
        let c = encode_history_cursor(scope(), false, [1; 16], StatementId::from_bytes([3; 16]));
        assert!(decode_history_cursor(&c[..c.len() - 1], scope(), false).is_err());
    }
}

#[cfg(test)]
mod validate_statement_tests {
    use super::validate_statement_create_request;
    use brain_protocol::{
        EvidenceRefWire, StatementCreateRequest, StatementKindWire, StatementObjectWire,
        StatementValueWire,
    };

    fn req(kind: StatementKindWire) -> StatementCreateRequest {
        StatementCreateRequest {
            kind,
            subject: [0u8; 16],
            predicate: "test:role".into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("x".into())),
            confidence: 0.9,
            evidence: EvidenceRefWire::Inline(Vec::new()),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        }
    }

    #[test]
    fn oversize_value_is_invalid_request() {
        let mut r = req(StatementKindWire::Fact);
        r.object = StatementObjectWire::Value(StatementValueWire::Text(
            "x".repeat(super::STATEMENT_VALUE_MAX_BYTES + 1),
        ));
        let err =
            validate_statement_create_request(&r).expect_err("over-cap value must be refused");
        let crate::error::OpError::InvalidField { field, .. } = err else {
            panic!("an over-cap value must name the offending field");
        };
        assert_eq!(field, "statement text value");
    }

    #[test]
    fn oversize_blob_is_invalid_and_values_at_the_cap_pass() {
        let cap = super::STATEMENT_VALUE_MAX_BYTES;
        let mut r = req(StatementKindWire::Fact);
        r.object = StatementObjectWire::Value(StatementValueWire::Blob(vec![0; cap + 1]));
        let err = validate_statement_create_request(&r).expect_err("over-cap blob must be refused");
        let crate::error::OpError::InvalidField { field, .. } = err else {
            panic!("an over-cap blob must name the offending field");
        };
        assert_eq!(field, "statement blob value");

        r.object = StatementObjectWire::Value(StatementValueWire::Blob(vec![0; cap]));
        validate_statement_create_request(&r).expect("a blob at the cap is accepted");
        r.object = StatementObjectWire::Value(StatementValueWire::Text("x".repeat(cap)));
        validate_statement_create_request(&r).expect("text at the cap is accepted");
    }
}

#[cfg(all(test, not(miri)))]
mod project_view_tests {
    use super::project_view;
    use crate::handlers::entity::EntityCaptions;
    use crate::metrics::read_degrade::{global as read_degrade_metrics, ReadDegradeReason};
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceOverflowId, EvidenceRef, ExtractorId, MemoryId,
        PredicateId, Statement, StatementId, StatementKind, StatementObject, SubjectRef,
    };
    use brain_metadata::schema::predicate::{predicate_intern, ObjectConstraint};
    use brain_metadata::schema::qnames::PredicateQnames;
    use brain_metadata::statement::allocate_evidence_overflow;
    use brain_metadata::tables::entity_mention::fixture_entity_keys;
    use brain_metadata::{DeclScope, MetadataDb};
    use brain_protocol::ops::statement::EvidenceRefWire;

    /// The degraded-row counters are process-wide, so a test reading them as a
    /// delta has to be the only one projecting while it does.
    static DEGRADE_COUNTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn scope() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(7, [8; 16])
    }

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// `MetadataDb::open` seeds the system schema, so every catalog table
    /// the projection reads already exists.
    fn fresh_db(dir: &tempfile::TempDir) -> MetadataDb {
        brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
    }

    fn intern(db: &MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().expect("write txn");
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("acme"),
            name,
            None,
            ObjectConstraint::ANY,
            1,
            "",
            false,
            NOW,
        )
        .expect("intern predicate");
        wtxn.commit().expect("commit");
        id
    }

    fn statement(predicate: PredicateId) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            predicate,
            StatementObject::Entity(EntityId::new()),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            1.0,
            EvidenceRef::default(),
            ExtractorId::from(0u32),
            NOW,
            1,
        )
    }

    fn statement_with_evidence(predicate: PredicateId, evidence: EvidenceRef) -> Statement {
        let mut s = statement(predicate);
        s.evidence = evidence;
        s
    }

    /// A claim names its entity subject and entity object as the read's
    /// snapshot holds them; an endpoint with no row is unnamed, and a value
    /// object carries no caption.
    #[test]
    fn a_claim_names_its_entity_endpoints_from_its_own_snapshot() {
        use brain_core::{EntityTypeId, SessionId};
        use brain_metadata::entity::ops::{put_assertion_entity, MentionWrite};
        use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        use brain_protocol::EntityCaptionWire;

        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let keys = fixture_entity_keys();
        let (acme, neria) = (EntityId::new(), EntityId::new());
        crate::test_support::publish_graph_fixture(&db, scope(), 1, |txn| {
            for (id, name) in [(acme, "Acme Corp"), (neria, "Neria Chen")] {
                let mention = MentionWrite::named(
                    FIXTURE_SUBJECT,
                    SessionId::NONE,
                    MemoryId::from_raw(1),
                    1,
                    name,
                );
                put_assertion_entity(txn, &keys, scope(), id, EntityTypeId(0), None, &mention)
                    .expect("put entity");
            }
        });
        let rtxn = db.read_txn().expect("read txn");
        let mut captions = EntityCaptions::new(&keys, scope());
        let named = |s: &Statement, captions: &mut EntityCaptions<'_>| {
            project_view(&rtxn, scope(), &mut PredicateQnames::new(), captions, s)
                .expect("row projects")
        };

        let mut employs = statement(p);
        employs.subject = SubjectRef::Entity(acme);
        employs.object = StatementObject::Entity(neria);
        let view = named(&employs, &mut captions);
        assert_eq!(view.subject_caption.name.as_deref(), Some("Acme Corp"));
        assert_eq!(view.object_caption.name.as_deref(), Some("Neria Chen"));

        let dangling = statement(p);
        let view = named(&dangling, &mut captions);
        assert_eq!(view.subject_caption, EntityCaptionWire::default());
        assert_eq!(view.object_caption, EntityCaptionWire::default());

        let mut valued = statement(p);
        valued.subject = SubjectRef::Entity(acme);
        valued.object = StatementObject::Value(brain_core::StatementValue::Text("x".into()));
        let view = named(&valued, &mut captions);
        assert_eq!(view.subject_caption.name.as_deref(), Some("Acme Corp"));
        assert_eq!(view.object_caption, EntityCaptionWire::default());
    }

    /// The healthy case, which the degraded one must leave alone.
    #[test]
    fn a_live_predicate_reaches_the_view_as_its_qname() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let rtxn = db.read_txn().expect("read txn");
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &statement(p),
        )
        .expect("healthy row projects");
        assert_eq!(view.predicate, "acme:employs");
    }

    /// A degraded row has to leave a trace an operator can alert on, because
    /// the projected row itself looks ordinary.
    #[test]
    fn a_statement_whose_predicate_row_is_gone_counts_a_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::PredicateQnameMissing);
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &statement(PredicateId::from(4242)),
        )
        .expect("an orphaned predicate must not fail the projection");
        assert_eq!(view.predicate, "");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::PredicateQnameMissing);
        assert!(
            after > before,
            "an unnamed predicate must raise the degraded-row count"
        );
    }

    /// A healthy row must not raise the alert, or the signal is worthless.
    #[test]
    fn a_live_predicate_counts_no_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::PredicateQnameMissing);
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &statement(p),
        )
        .expect("healthy row projects");
        assert_eq!(view.predicate, "acme:employs");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::PredicateQnameMissing);
        assert_eq!(
            after, before,
            "a nameable predicate must not raise the degraded-row count"
        );
    }

    /// A statement pointing at a predicate the registry has no row for is a
    /// broken row, not a broken request. It projects with the empty qname so
    /// the caller sees the statement and can act on it.
    #[test]
    fn a_statement_whose_predicate_row_is_gone_still_projects() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let rtxn = db.read_txn().expect("read txn");
        let orphan = statement(PredicateId::from(4242));
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &orphan,
        )
        .expect("an orphaned predicate must not fail the projection");
        assert_eq!(view.predicate, "");
        assert_eq!(view.statement_id, orphan.id.to_bytes());
    }

    /// What STATEMENT_LIST and STATEMENT_HISTORY do: one resolver over a
    /// page. A row whose predicate row is missing projects with an empty
    /// qname, so a single orphan does not deny the caller the healthy rows
    /// beside it.
    #[test]
    fn one_orphan_does_not_deny_the_rest_of_the_page() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let page = [
            statement(p),
            statement(PredicateId::from(4242)),
            statement(p),
        ];
        let rtxn = db.read_txn().expect("read txn");
        let mut qnames = PredicateQnames::new();
        let names: Vec<String> = page
            .iter()
            .map(|s| {
                project_view(
                    &rtxn,
                    scope(),
                    &mut qnames,
                    &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
                    s,
                )
                .expect("no row may fail the page")
                .predicate
            })
            .collect();
        assert_eq!(names, vec!["acme:employs", "", "acme:employs"]);
    }

    /// A broken overflow row is a broken row, not a broken request. The
    /// statement still projects with an empty evidence list.
    #[test]
    fn a_statement_whose_evidence_overflow_row_is_gone_still_projects() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let orphan = statement_with_evidence(p, EvidenceRef::Overflow(EvidenceOverflowId::new()));
        let rtxn = db.read_txn().expect("read txn");
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &orphan,
        )
        .expect("a missing overflow row must not fail the projection");
        assert_eq!(view.statement_id, orphan.id.to_bytes());
        assert_eq!(view.predicate, "acme:employs");
        assert!(matches!(
            view.evidence,
            EvidenceRefWire::Inline(ref entries) if entries.is_empty()
        ));
    }

    /// An unreachable citation list is counted under its own reason: the
    /// remedy is evidence storage, not the schema catalog.
    #[test]
    fn a_statement_whose_evidence_overflow_row_is_gone_counts_a_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let orphan = statement_with_evidence(p, EvidenceRef::Overflow(EvidenceOverflowId::new()));
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::EvidenceOverflowMissing);
        project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &orphan,
        )
        .expect("a missing overflow row must not fail the projection");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::EvidenceOverflowMissing);
        assert!(
            after > before,
            "an unreachable overflow row must raise the degraded-row count"
        );
    }

    /// An empty evidence list is an ordinary healthy value, so a statement
    /// that genuinely cites nothing must not look like corruption.
    #[test]
    fn a_statement_citing_nothing_counts_no_degraded_row() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let rtxn = db.read_txn().expect("read txn");
        let before = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::EvidenceOverflowMissing);
        project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &statement(p),
        )
        .expect("healthy row projects");
        let after = read_degrade_metrics()
            .snapshot()
            .rows(ReadDegradeReason::EvidenceOverflowMissing);
        assert_eq!(
            after, before,
            "a statement with no citations is healthy and must not be counted"
        );
    }

    /// The page shape STATEMENT_LIST and STATEMENT_HISTORY produce: one
    /// statement whose citations are unreachable costs the caller that row's
    /// evidence and nothing else — the rows beside it keep theirs.
    #[test]
    fn one_orphan_overflow_does_not_deny_the_rest_of_the_page() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let first_id = MemoryId::pack(1, 10, 1);
        let third_id = MemoryId::pack(1, 11, 1);
        let page = [
            statement_with_evidence(
                p,
                EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                    first_id,
                    brain_core::SourceGroup::from_group_id(1),
                    1.0,
                    NOW,
                    ExtractorId::from(0),
                )]),
            ),
            statement_with_evidence(p, EvidenceRef::Overflow(EvidenceOverflowId::new())),
            statement_with_evidence(
                p,
                EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                    third_id,
                    brain_core::SourceGroup::from_group_id(1),
                    1.0,
                    NOW,
                    ExtractorId::from(0),
                )]),
            ),
        ];
        let rtxn = db.read_txn().expect("read txn");
        let mut qnames = PredicateQnames::new();
        let views: Vec<_> = page
            .iter()
            .map(|s| {
                project_view(
                    &rtxn,
                    scope(),
                    &mut qnames,
                    &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
                    s,
                )
                .expect("no row may fail the page")
            })
            .collect();
        assert_eq!(views.len(), 3);
        assert!(matches!(
            views[0].evidence,
            EvidenceRefWire::Inline(ref entries) if entries == &vec![first_id.to_be_bytes()]
        ));
        assert!(matches!(
            views[1].evidence,
            EvidenceRefWire::Inline(ref entries) if entries.is_empty()
        ));
        assert!(matches!(
            views[2].evidence,
            EvidenceRefWire::Inline(ref entries) if entries == &vec![third_id.to_be_bytes()]
        ));
    }

    /// The healthy case, which the degraded one must leave alone: a reachable
    /// overflow row is flattened into the inline form the caller reads without
    /// a second op.
    #[test]
    fn a_live_overflow_row_reaches_the_view_inline() {
        let _counts = DEGRADE_COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let db = fresh_db(&dir);
        let p = intern(&db, "employs");
        let entries = vec![
            EvidenceEntry::from_parts(
                MemoryId::pack(1, 20, 1),
                brain_core::SourceGroup::from_group_id(1),
                1.0,
                NOW,
                ExtractorId::from(0),
            ),
            EvidenceEntry::from_parts(
                MemoryId::pack(1, 21, 1),
                brain_core::SourceGroup::from_group_id(1),
                0.8,
                NOW,
                ExtractorId::from(1),
            ),
        ];
        let overflow_id = {
            let wtxn = db.write_txn().expect("write txn");
            let id = allocate_evidence_overflow(&wtxn, scope(), &entries, NOW)
                .expect("allocate overflow");
            wtxn.commit().expect("commit overflow");
            id
        };
        let s = statement_with_evidence(p, EvidenceRef::Overflow(overflow_id));
        let rtxn = db.read_txn().expect("read txn");
        let view = project_view(
            &rtxn,
            scope(),
            &mut PredicateQnames::new(),
            &mut EntityCaptions::new(&fixture_entity_keys(), scope()),
            &s,
        )
        .expect("a live overflow row must project");
        assert!(matches!(
            view.evidence,
            EvidenceRefWire::Inline(ref ids)
                if ids == &vec![
                    MemoryId::pack(1, 20, 1).to_be_bytes(),
                    MemoryId::pack(1, 21, 1).to_be_bytes(),
                ]
        ));
    }
}

#[cfg(all(test, not(miri)))]
mod supersession_walk_tests {
    use super::{resolve_supersession_head, STATEMENT_SUPERSESSION_MAX_HOPS};
    use crate::error::OpError;
    use brain_core::{
        EntityId, EvidenceRef, ExtractorId, PredicateId, Statement, StatementId, StatementKind,
        StatementObject, SubjectRef,
    };
    use brain_metadata::statement::statement_get;
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::statement::metadata_from_statement;
    use brain_metadata::MetadataDb;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn statement() -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(1),
            StatementObject::Entity(EntityId::new()),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            1.0,
            EvidenceRef::default(),
            ExtractorId::from(0u32),
            NOW,
            1,
        )
    }

    fn insert_rows(db: &MetadataDb, rows: &[(Statement, Option<StatementId>)]) {
        let scope = RowScope::from_bytes(0, [0u8; 16]);
        let wtxn = db.statement_write_txn().expect("write txn");
        {
            let mut table = wtxn.open_statement_rows_mut().expect("statements table");
            for (s, next) in rows {
                let mut metadata = metadata_from_statement(s, scope);
                metadata.superseded_by_bytes = next.map(|id| id.to_bytes());
                table
                    .put_graph_row(&s.id.to_bytes(), &metadata)
                    .expect("insert statement row");
            }
        }
        wtxn.commit().expect("commit statement rows");
    }

    /// A malformed cycle terminates with a typed substrate error instead of
    /// monopolising the shard in a read loop that never yields.
    #[test]
    fn a_cyclic_chain_stops_instead_of_spinning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let first = statement();
        let second = statement();
        insert_rows(
            &db,
            &[
                (first.clone(), Some(second.id)),
                (second.clone(), Some(first.id)),
            ],
        );

        let rtxn = db.read_txn().expect("read txn");
        let start = statement_get(&rtxn, first.id)
            .expect("statement lookup")
            .expect("starting row");
        let err = resolve_supersession_head(
            |id| statement_get(&rtxn, id).map_err(OpError::from),
            first.id,
            start,
        )
        .expect_err("a cyclic chain must stop with an error");
        assert!(matches!(
            err,
            OpError::SupersessionChainCycle {
                what: "statement",
                ..
            }
        ));
    }

    /// A long valid correction history reaches its terminal row at the hop
    /// cap, while an independent current row remains a zero-hop resolution.
    #[test]
    fn a_long_but_legal_chain_still_resolves() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let rows: Vec<Statement> = (0..=STATEMENT_SUPERSESSION_MAX_HOPS)
            .map(|_| statement())
            .collect();
        let links: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), rows.get(i + 1).map(|next| next.id)))
            .collect();
        insert_rows(&db, &links);
        let standalone = statement();
        insert_rows(&db, &[(standalone.clone(), None)]);

        let rtxn = db.read_txn().expect("read txn");
        let start = statement_get(&rtxn, rows[0].id)
            .expect("statement lookup")
            .expect("starting row");
        let (head, followed) = resolve_supersession_head(
            |id| statement_get(&rtxn, id).map_err(OpError::from),
            rows[0].id,
            start,
        )
        .expect("legal chain resolves");
        assert_eq!(head.id, rows[STATEMENT_SUPERSESSION_MAX_HOPS].id);
        assert!(followed);

        let current = statement_get(&rtxn, standalone.id)
            .expect("statement lookup")
            .expect("standalone row");
        let (same, followed) = resolve_supersession_head(
            |id| statement_get(&rtxn, id).map_err(OpError::from),
            standalone.id,
            current,
        )
        .expect("current row resolves");
        assert_eq!(same.id, standalone.id);
        assert!(!followed);
    }
}

#[cfg(test)]
mod auto_supersede_question_bridge_tests {
    use crate::write::{EvidenceRefPhase, Phase, PhaseAck, Write, WriteId};
    use crate::writer::RealWriterHandle;
    use brain_core::{
        Entity, EntityId, EntityType, ExtractorId, PredicateId, SessionId, Slot, SpaceId,
        Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
    };
    use brain_embed::VECTOR_DIM;
    use brain_index::statement_question_hnsw::{
        statement_question_default_params, StatementQuestionHnswIndex,
    };
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::{DeclScope, RowScope};
    use brain_planner::SharedMetadataDb;
    use parking_lot::RwLock;
    use std::sync::Arc;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    struct Fixture {
        _dir: TempDir,
        writer: RealWriterHandle,
        bridge: Arc<RwLock<StatementQuestionHnswIndex>>,
        metadata: SharedMetadataDb,
        space: SpaceId,
    }

    fn scope_for(space: SpaceId) -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), space.into())
    }

    /// Writer wired to a live question-bridge pool, with the pool and the
    /// metadata handle returned so a test can insert points, read committed
    /// rows back, and run real searches.
    fn fixture() -> Fixture {
        let dir = TempDir::new().unwrap();
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("meta.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        );
        let metadata: SharedMetadataDb = Arc::new(db);
        let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
        let mut writer = RealWriterHandle::for_tests(Arc::clone(&metadata), hnsw_writer);
        let bridge = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        writer.set_statement_question_index(Arc::clone(&bridge));
        // The store the writer's submits land in, which is the namespace's own
        // database and not the shard store this fixture opened. Seeding the
        // shard store leaves every entity and predicate in a file the write
        // path never reads, and `statement_create` then refuses for want of a
        // registered subject.
        let metadata = writer
            .store_for_tests(brain_core::NamespaceId::SYSTEM)
            .expect("caller namespace store must open");
        let _ = &metadata;
        Fixture {
            _dir: dir,
            writer,
            bridge,
            metadata,
            space: SpaceId::new(),
        }
    }

    /// A Person entity in the fixture's scope. An Attribute's subject must be
    /// an existing entity or `statement_create` refuses the write.
    fn make_entity(fx: &Fixture, name: &str) -> EntityId {
        let id = EntityId::new();
        let normalized = brain_metadata::entity::ops::normalize_name(name);
        let e = Entity::new_active(id, EntityType::PERSON_ID, name.to_string(), normalized, NOW);
        let wtxn = self_write_txn(fx);
        brain_metadata::test_support::fixture_entity_types(&wtxn, scope_for(fx.space).namespace_id);
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope_for(fx.space),
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn self_write_txn(fx: &Fixture) -> redb::WriteTransaction {
        fx.metadata.write_txn().unwrap()
    }

    /// An Attribute-declaring, value-object predicate. `is_stateful: false`, so
    /// the supersession under test is driven by the KIND, not the flag.
    fn intern_attribute_pred(fx: &Fixture, name: &str) -> PredicateId {
        let wtxn = self_write_txn(fx);
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            name,
            Some(StatementKind::Attribute),
            2,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Submit one Attribute statement through the unified write path and return
    /// the id the writer acked.
    /// `valid_from` is required rather than defaulted, because the
    /// resolution ladder's world-time rung reads it: two equal-tier claims
    /// from one channel with the SAME `valid_from` carry no ordering and
    /// contest (§6c rung 3), so a fixture that wants a supersession has to
    /// say when each claim became true.
    async fn write_attribute(
        fx: &Fixture,
        subject: EntityId,
        predicate: PredicateId,
        value: &str,
        valid_from: u64,
    ) -> StatementId {
        let s = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            brain_core::EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        let s = Statement {
            valid_from_unix_nanos: Some(valid_from),
            ..s
        };
        let phase = Phase::UpsertStatement {
            id: s.id,
            kind: s.kind,
            session: SessionId::NONE,
            subject: s.subject,
            predicate: s.predicate,
            object: s.object.clone(),
            polarity: brain_core::Polarity::Affirmed,
            tier: brain_core::TrustTier::Asserted,
            writer: brain_core::WriterChannel::first_party(1),
            asserted_by: None,
            confidence: s.confidence,
            evidence: EvidenceRefPhase::Inline(Vec::new()),
            valid_from_unix_nanos: s.valid_from_unix_nanos,
            valid_to_unix_nanos: s.valid_to_unix_nanos,
            extractor: s.extractor_id,
            extracted_at_unix_nanos: s.extracted_at_unix_nanos,
            schema_version: s.schema_version,
            predicate_intern_hint: None,
        };
        let ack = fx
            .writer
            .submit(Write::single(WriteId::new(), fx.space, phase))
            .await
            .expect("attribute write must succeed");
        match ack.single_phase() {
            PhaseAck::UpsertedStatement(id, _) => *id,
            other => panic!("expected statement upsert ack, got {other:?}"),
        }
    }

    /// The committed row's `supersedes` field — exactly what the handler reads
    /// to learn the auto-superseded id.
    fn supersedes_of(fx: &Fixture, id: StatementId) -> Option<StatementId> {
        let rtxn = fx.metadata.read_txn().unwrap();
        brain_metadata::statement::statement_get(&rtxn, id)
            .unwrap()
            .expect("committed statement row must exist")
            .supersedes
    }

    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    #[tokio::test]
    async fn a_fresh_attribute_write_supersedes_nothing() {
        let fx = fixture();
        let subject = make_entity(&fx, "arun");
        let predicate = intern_attribute_pred(&fx, "team");
        let only = write_attribute(&fx, subject, predicate, "platform", NOW).await;
        assert_eq!(
            supersedes_of(&fx, only),
            None,
            "a first Attribute for a (subject, predicate) supersedes nothing, \
             so the handler retires nothing"
        );
        let object = one_hot(0);
        let subject_vector = one_hot(1);
        {
            let mut index = fx.bridge.write();
            index.insert(only, Slot::Object, &object);
            index.insert(only, Slot::Subject, &subject_vector);
        }
        assert!(
            fx.bridge
                .read()
                .search(&object, 8)
                .unwrap()
                .iter()
                .any(|(id, _, _)| *id == only),
            "the sole statement must stay probeable"
        );
        assert!(
            fx.bridge
                .read()
                .search(&subject_vector, 8)
                .unwrap()
                .iter()
                .any(|(id, _, _)| *id == only),
            "the sole statement's subject point must stay probeable"
        );
    }
}
