//! `MEMORY_LIST` handler — paginated enumeration of the caller's memories.
//!
//! This is not RECALL. There is no cue, no ranking, no relevance
//! suppression: it walks the caller's `(namespace, space)` timeline in a
//! stable order and returns one keyset page plus an opaque resume cursor.
//!
//! Tombstone note: the timeline index drops a memory's row when it is
//! tombstoned (so a dead memory never surfaces as a temporal
//! predecessor), so v1 enumerates only active memories. `include_tombstoned`
//! is honored at the row level, but no tombstoned rows are in the index to
//! surface — resurfacing them is a follow-up needing a tombstone-retaining
//! secondary index. The exclude path is exact.
//!
//! v1 ships the `created_at` sort axis with real keyset pagination over
//! [`brain_metadata::tables::memory::MEMORIES_BY_SPACE_TIMELINE_TABLE`].
//! The other sort axes (salience / occurred / last_accessed) and the
//! `text_contains` filter have no tenant-scoped index yet and are
//! rejected with a precise `InvalidRequest` rather than served by an
//! O(N) full scan.

use brain_metadata::tables::memory::{
    memory_timeline_page, space_timeline_prefix_space, MemoryMetadata, MemoryTimelineFilter,
    SPACE_TIMELINE_KEY_LEN,
};
use brain_metadata::RowScope;
use brain_metadata::TextReader;
use brain_protocol::{
    MemoryListDirWire, MemoryListItem, MemoryListRequest, MemoryListResponseFrame,
    MemoryListSortWire, MemoryListTimeAxisWire,
};
use redb::ReadableTable;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::cursor::PageBudget;
use crate::handlers::limits::{check_entry_count, MEMORY_LIST_KINDS_MAX_ENTRIES};

/// Cursor wire format version. Any other value is a malformed cursor.
const CURSOR_VERSION: u8 = 2;

/// Bytes of the cursor the integrity tag covers:
/// `[version(1)][sort(1)][dir(1)][filter_sig(8)][timeline_key(52)]`.
/// The timeline key begins with the owning `(namespace, space)`.
const CURSOR_BODY_LEN: usize = 1 + 1 + 1 + 8 + SPACE_TIMELINE_KEY_LEN;

/// Length of the integrity tag that closes the cursor.
const CURSOR_TAG_LEN: usize = 16;

/// `[body(63)][tag(16)]`.
const CURSOR_LEN: usize = CURSOR_BODY_LEN + CURSOR_TAG_LEN;

/// BLAKE3 derive-key context of the cursor integrity tag.
const CURSOR_TAG_CONTEXT: &str = "brain-ops MEMORY_LIST cursor tag v2";

/// Offset of the timeline key inside the cursor.
const CURSOR_KEY_OFFSET: usize = 1 + 1 + 1 + 8;

const MAX_LIMIT: u32 = 100;

// CBOR allowance for the item map and its field names (205 bytes),
// fixed values (up to 118 bytes), and the text length prefix (up to 9 bytes).
const ITEM_OVERHEAD_BYTES: usize = 205 + 118 + 9;

pub async fn handle_memory_list(
    req: MemoryListRequest,
    ctx: &OpsContext,
) -> Result<MemoryListResponseFrame, OpError> {
    let scope = RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let store = ctx.executor.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    let texts = TextReader::open(&rtxn, store.subject_keys(), scope)
        .map_err(|e| OpError::Internal(format!("open texts: {e}")))?;
    memory_list_in(&rtxn, scope, req, |row| {
        texts
            .get_string(row.memory_id())
            .map_err(|e| OpError::Internal(format!("text read: {e}")))
    })
}

/// MEMORY_LIST answered from `rtxn` for a caller in `scope`: one keyset page
/// of the scope's memory timeline. `text_of` opens one listed row's text.
///
/// # Errors
/// `InvalidRequest` or `InvalidField` for a limit, sort, axis, filter or
/// cursor the listing does not serve; the refusal of `text_of` for a text
/// that does not open; `Internal` on a storage failure.
pub fn memory_list_in(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    req: MemoryListRequest,
    mut text_of: impl FnMut(&MemoryMetadata) -> Result<Option<String>, OpError>,
) -> Result<MemoryListResponseFrame, OpError> {
    if req.limit == 0 || req.limit > MAX_LIMIT {
        return Err(OpError::InvalidRequest(format!(
            "limit must be in 1..={MAX_LIMIT}"
        )));
    }
    // v1 offers only the created_at axis, because it is the one backed by
    // a tenant-scoped index. Serving the others would mean an unbounded
    // re-sort of the whole pile — exactly what enumeration must not do.
    if req.sort != MemoryListSortWire::Created {
        return Err(OpError::InvalidRequest(
            "sort not yet supported; use created".into(),
        ));
    }
    // occurred_at has no memory index; a range on it would be a full scan.
    if req.time_axis == MemoryListTimeAxisWire::Occurred {
        return Err(OpError::InvalidRequest(
            "occurred_at time axis not yet supported; use created".into(),
        ));
    }
    if !req.text_contains.is_empty() {
        return Err(OpError::InvalidRequest(
            "text filter not yet supported".into(),
        ));
    }
    for (field, value) in [
        ("salience_min", req.salience_min),
        ("salience_max", req.salience_max),
    ] {
        if !value.is_finite() {
            return Err(OpError::InvalidField {
                field: field.into(),
                expected: Some("finite number".into()),
                actual: Some(value.to_string()),
                reason: format!("{field} must be finite"),
            });
        }
    }
    if req.salience_min > req.salience_max {
        return Err(OpError::InvalidRequest(
            "salience_min must be <= salience_max".into(),
        ));
    }
    if req.from_unix_nanos != 0 && req.to_unix_nanos != 0 && req.from_unix_nanos > req.to_unix_nanos
    {
        return Err(OpError::InvalidRequest(
            "from_unix_nanos must be <= to_unix_nanos".into(),
        ));
    }

    check_entry_count("kinds", req.kinds.len(), MEMORY_LIST_KINDS_MAX_ENTRIES)?;

    let descending = matches!(req.dir, MemoryListDirWire::Desc);
    let filter = build_filter(&req);
    let filter_sig = filter_signature(&req);

    // A non-empty cursor must match the current sort/dir/filters exactly,
    // or the resumed page would silently belong to a different result set.
    let after_key: Option<[u8; SPACE_TIMELINE_KEY_LEN]> = if req.cursor.is_empty() {
        None
    } else {
        Some(decode_cursor(&req.cursor, scope, &req, &filter_sig)?)
    };

    let page = memory_timeline_page(
        rtxn,
        scope,
        descending,
        after_key.as_ref().map(|k| k.as_slice()),
        req.limit as usize,
        &filter,
    )
    .map_err(|e| OpError::Internal(format!("memory timeline scan: {e}")))?;

    let mut items: Vec<MemoryListItem> = Vec::with_capacity(page.rows.len());
    let mut fill = PageBudget::for_response(req.limit as usize).start();
    let mut has_more = page.has_more;
    for (_, row) in &page.rows {
        if !fill.admit(row.text_size as usize + ITEM_OVERHEAD_BYTES) {
            has_more = true;
            break;
        }
        // An unreadable text refuses the page. A listing that rendered an
        // erased subject's memory with an empty body would report the row as
        // present and contentless, which is not what a destroyed key means.
        let text = text_of(row)?.unwrap_or_default();
        let (statement_count, entity_count, relation_count) =
            graph_counts(rtxn, scope, row.memory_id_bytes);
        let mut item = row_to_item(row, text);
        item.statement_count = statement_count;
        item.entity_count = entity_count;
        item.relation_count = relation_count;
        items.push(item);
    }

    // The scan resumes exclusively after the last emitted timeline key.
    let next_cursor = if has_more {
        items
            .len()
            .checked_sub(1)
            .map(|last| encode_cursor(&req, &filter_sig, &page.rows[last].0))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let cumulative_count = items.len() as u32;
    Ok(MemoryListResponseFrame {
        items,
        next_cursor,
        cumulative_count,
        is_final: true,
    })
}

/// Per-memory typed-graph provenance counts — the "graph handles" a client
/// uses to link a memory row into the graph explorer: how many statements
/// and relations this memory produced, and how many entities it mentions.
///
/// Cheap reverse-index scans only (statements/relations `*_BY_EVIDENCE`, plus
/// `Mentions` edges) — no full-row fetches. Counts include not-yet-reclaimed
/// evidence rows for tombstoned artifacts; the timeline page is small
/// (`limit <= 100`), so the per-row cost is bounded.
fn graph_counts(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    memory_id_bytes: [u8; 16],
) -> (u32, u32, u32) {
    use brain_core::{EdgeKindRef, MemoryId, NodeRef};
    use brain_metadata::tables::edge::walk_outgoing;
    use brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;

    let memory_id = MemoryId::from_be_bytes(memory_id_bytes);

    // Statements sourced by this memory (evidence reverse index).
    let statements = rtxn
        .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
        .ok()
        .and_then(|t| {
            let lo = (
                scope.namespace_id,
                scope.space_id_bytes,
                memory_id_bytes,
                [0u8; 16],
            );
            let hi = (
                scope.namespace_id,
                scope.space_id_bytes,
                memory_id_bytes,
                [0xFFu8; 16],
            );
            t.range(lo..=hi).ok().map(Iterator::count)
        })
        .unwrap_or(0);

    // Entities this memory mentions (Mentions edges out of the memory node).
    let entities = walk_outgoing(
        rtxn,
        NodeRef::Memory(memory_id),
        Some(EdgeKindRef::Mentions),
    )
    .map(|v| v.len())
    .unwrap_or(0);

    // Relations sourced by this memory (evidence reverse index).
    let relations = brain_metadata::relations_with_evidence(rtxn, scope, memory_id)
        .map(|v| v.len())
        .unwrap_or(0);

    (
        u32::try_from(statements).unwrap_or(u32::MAX),
        u32::try_from(entities).unwrap_or(u32::MAX),
        u32::try_from(relations).unwrap_or(u32::MAX),
    )
}

fn build_filter(req: &MemoryListRequest) -> MemoryTimelineFilter {
    MemoryTimelineFilter {
        // `MemoryKindWire` is `#[repr(u8)]` with the same discriminants
        // the metadata layer stores, so the cast is the identity map.
        kinds: req.kinds.iter().map(|k| *k as u8).collect(),
        include_tombstoned: req.include_tombstoned,
        created_from: (req.from_unix_nanos != 0).then_some(req.from_unix_nanos),
        created_to: (req.to_unix_nanos != 0).then_some(req.to_unix_nanos),
        salience_min: req.salience_min,
        salience_max: req.salience_max,
    }
}

fn row_to_item(row: &MemoryMetadata, text: String) -> MemoryListItem {
    MemoryListItem {
        memory_id: u128::from_be_bytes(row.memory_id_bytes),
        space_id: row.space_id_bytes,
        session_id: row.session_id,
        text,
        kind: row.kind,
        state: u8::from(!row.is_active()),
        created_at_unix_nanos: row.created_at_unix_nanos,
        occurred_at_unix_nanos: row.occurred_at_unix_nanos.unwrap_or(0),
        last_accessed_at_unix_nanos: row.last_accessed_at_unix_nanos,
        salience: row.salience,
        access_count: row.access_count,
        // v1: memory rows don't persist the originating request id, so
        // there is no cheap way to surface it here.
        source_request_id: [0u8; 16],
        // The page loop fills these from the evidence indexes once the row's
        // text is in hand.
        statement_count: 0,
        entity_count: 0,
        relation_count: 0,
    }
}

/// BLAKE3 over the filter-defining fields (everything but `limit`,
/// `cursor`, and `act_as`). Two requests that would enumerate the same
/// ordered result set produce the same signature; any filter change
/// flips it, invalidating an in-flight cursor.
fn filter_signature(req: &MemoryListRequest) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(&[req.sort as u8, req.dir as u8, req.time_axis as u8]);
    h.update(&[u8::from(req.include_tombstoned)]);
    for k in &req.kinds {
        h.update(&[*k as u8]);
    }
    // Length-delimit the kinds list so `[0,1]` and `[1]`+something can't
    // collide.
    h.update(&(req.kinds.len() as u32).to_le_bytes());
    h.update(&req.from_unix_nanos.to_le_bytes());
    h.update(&req.to_unix_nanos.to_le_bytes());
    h.update(&req.salience_min.to_le_bytes());
    h.update(&req.salience_max.to_le_bytes());
    h.update(req.text_contains.as_bytes());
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
    out.push(CURSOR_VERSION);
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
/// - `malformed cursor` for a wrong length, an unknown version or any byte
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
    if cursor.len() != CURSOR_LEN || cursor[0] != CURSOR_VERSION {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let (body, tag) = cursor.split_at(CURSOR_BODY_LEN);
    if cursor_tag(body).as_slice() != tag {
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
    if body[1] != req.sort as u8 || body[2] != req.dir as u8 || body[3..CURSOR_KEY_OFFSET] != *sig {
        return Err(OpError::InvalidRequest(
            "stale_cursor: filters changed between pages".into(),
        ));
    }
    Ok(key)
}

#[cfg(test)]
mod tests;
