//! Evidence packing, reading, and overflow reclamation.
//!
//! Statements carry their evidence as an [`EvidenceRef`]: up to
//! [`INLINE_EVIDENCE_CAP`] (8) entries stored inline on the
//! `StatementMetadata` row, and the rest spilled to a row in
//! [`EVIDENCE_OVERFLOW_TABLE`] keyed by the owning statement's scope and an
//! [`EvidenceOverflowId`].
//!
//! This module exposes three operations callers compose against either
//! a `ReadTransaction` or `WriteTransaction`:
//!
//! - [`pack_evidence_ids`] / [`pack_evidence_entries`] — write helper.
//!   Hand it the full evidence list; it returns an inline `EvidenceRef`
//!   when it fits and allocates an overflow row when it doesn't.
//! - [`read_evidence_ids`] / [`read_evidence_ids_w`] — read helper.
//!   Transparently resolves inline and overflow into a flat
//!   `Vec<MemoryId>`.
//! - [`reclaim_evidence_overflow`] — cleanup hook. Drops the overflow
//!   row when an `EvidenceRef::Overflow` is no longer referenced
//!   (statement tombstoned + reclaimed, or evidence list shrunk back
//!   inside the inline cap).
//!
//! ## Inline-vs-overflow exclusivity
//!
//! When the chosen representation is overflow, the inline list on the
//! storage row is empty and the overflow row carries the full list.
//! `metadata_from_statement` / `statement_from_metadata` enforce this
//! by construction. Mixed encodings (some entries inline + some in
//! overflow) are not supported — callers either own one or the other.
//!
//! ## Re-spill behaviour
//!
//! [`pack_evidence_entries`] always allocates a fresh
//! [`EvidenceOverflowId`] when it spills. A caller extending an
//! existing overflow reads the prior list with
//! [`read_evidence_ids_w`], appends, reclaims the old row with
//! [`reclaim_evidence_overflow`], then calls
//! [`pack_evidence_entries`] again with the merged list.
//!
//! ## Which id an overflow row is written under
//!
//! [`evidence_overflow_put`] is the only place an overflow row is
//! inserted, and it takes the id from its caller. The two callers want
//! opposite things from it, and the difference is what decides whether a
//! restore keeps a statement's citations:
//!
//! - **A row the write RE-DERIVES mints its own id.**
//!   [`pack_evidence_entries`] spills inside `statement_create` — on the
//!   re-assertion fold, which replay re-executes — so the row and the only
//!   reference to it are written in the same transaction. The id differs
//!   between the live write and a replay of it, and that is correct: an
//!   `EvidenceOverflowId` crosses no tenant surface, so nothing outside the
//!   engine holds one to pass back.
//!
//! - **A row the write PINS is written under the pinned id.** A caller that
//!   allocates an overflow row *before* the statement that cites it
//!   ([`crate::statement::allocate_evidence_overflow`]) puts that id in the
//!   statement row, which is what the WAL record carries. Replay must write
//!   the row under that same id or the statement comes back citing nothing.

use std::collections::HashSet;

use brain_core::{
    EvidenceEntry, EvidenceOverflowId, EvidenceRef, ExtractorId, MemoryId, SourceGroup,
    StatementId, INLINE_EVIDENCE_CAP,
};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use smallvec::SmallVec;

use crate::evidence_reclaim::{read_statement_evidence_entries_w, rescore_after_evidence_removal};
use crate::tables::entity_mention::{
    mentions_of_memory_bounds, MentionByMemoryKey, ENTITY_MENTIONS_BY_MEMORY_TABLE,
};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    evidence_overflow_key, EvidenceOverflow, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
};
use crate::StatementWriteTransaction;

use super::StatementOpError;

type SourceEvidenceKey = (u32, [u8; 16], [u8; 16], [u8; 16]);
const SOFT_FORGOTTEN_EVIDENCE: TableDefinition<SourceEvidenceKey, EvidenceOverflow> =
    TableDefinition::new("soft_forgotten_fact_evidence");

pub struct SourceEvidence;

impl SourceEvidence {
    /// Keep checked coordinates for a soft restore and erase them on hard FORGET.
    pub fn withdraw(
        txn: &StatementWriteTransaction,
        scope: RowScope,
        source: MemoryId,
        hard: bool,
        at: u64,
    ) -> Result<(), StatementOpError> {
        let prefix = (
            scope.namespace_id,
            scope.space_id_bytes,
            source.to_be_bytes(),
        );
        let first = (prefix.0, prefix.1, prefix.2, [0; 16]);
        let last = (prefix.0, prefix.1, prefix.2, [u8::MAX; 16]);
        let mut facts = {
            let index = txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
            let postings = index.range(first..=last)?;
            postings
                .map(|item| item.map(|(key, _)| StatementId::from_bytes(key.value().3)))
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut undo = txn.open_table(SOFT_FORGOTTEN_EVIDENCE)?;
        let mut previously_soft = HashSet::new();
        if hard {
            for item in undo.extract_if(first..=last, |_, _| true)? {
                let id = item?.0.value().3;
                previously_soft.insert(id);
                facts.push(StatementId::from_bytes(id));
            }
            facts.sort_unstable_by_key(|id| id.to_bytes());
            facts.dedup();
        }

        let mut rows = txn.open_statement_rows_mut()?;
        for id in facts {
            let id_bytes = id.to_bytes();
            let Some(mut row) = rows.get(id_bytes)?.map(|row| row.value()) else {
                continue;
            };
            if row.scope() != scope {
                continue;
            }
            let cites_source = row
                .canonical_citations()
                .any(|citation| citation.memory_id() == source);
            if !cites_source && !previously_soft.contains(&id_bytes) {
                continue;
            }
            if hard {
                row.remove_canonical_citations(source);
                rows.put_graph_row(&id_bytes, &row)?;
            } else if row.is_readable() {
                let mut entries = read_statement_evidence_entries_w(txn, &row)?;
                entries.retain(|entry| entry.memory_id == source);
                if !entries.is_empty() {
                    let archived = EvidenceOverflow::from_entries(
                        EvidenceOverflowId::from(id_bytes),
                        &entries,
                        at,
                    );
                    undo.insert((prefix.0, prefix.1, prefix.2, id_bytes), &archived)?;
                }
            }
        }
        Ok(())
    }

    /// Restore the source's independent contributors after the statement undo is applied.
    pub fn restore(
        txn: &StatementWriteTransaction,
        scope: RowScope,
        source: MemoryId,
        at: u64,
    ) -> Result<(), StatementOpError> {
        let memory = txn
            .open_table(MEMORIES_TABLE)?
            .get(source.to_be_bytes())?
            .map(|row| row.value());
        if !memory.is_some_and(|row| {
            row.memory_id_bytes == source.to_be_bytes()
                && row.is_active()
                && super::row_write::memory_in_scope(&row, scope)
        }) {
            return Ok(());
        }
        let prefix = (
            scope.namespace_id,
            scope.space_id_bytes,
            source.to_be_bytes(),
        );
        let first = (prefix.0, prefix.1, prefix.2, [0; 16]);
        let last = (prefix.0, prefix.1, prefix.2, [u8::MAX; 16]);
        let mut undo = txn.open_table(SOFT_FORGOTTEN_EVIDENCE)?;
        for item in undo.extract_if(first..=last, |_, _| true)? {
            let (key, evidence) = item?;
            let id = StatementId::from_bytes(key.value().3);
            restore_contributors(txn, scope, id, source, evidence.value(), at)?;
        }
        Ok(())
    }
}

fn restore_contributors(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    source: MemoryId,
    archived: EvidenceOverflow,
    at: u64,
) -> Result<(), StatementOpError> {
    let id_bytes = id.to_bytes();
    let mut rows = txn.open_statement_rows_mut()?;
    let Some(mut row) = rows.get(id_bytes)?.map(|row| row.value()) else {
        return Ok(());
    };
    if row.scope() != scope {
        return Ok(());
    }
    if super::withdrawn_by_operation(row.currency) && row.is_tombstoned() {
        super::tombstone::withdraw_reverse_coverage(txn, &mut row)?;
        row.remove_canonical_citations(source);
        rows.put_graph_row(&id_bytes, &row)?;
        return Ok(());
    }
    if !row.is_readable()
        || !row
            .canonical_citations()
            .any(|citation| citation.memory_id() == source)
    {
        return Ok(());
    }
    let prior = match row.evidence_overflow_id_bytes {
        Some(bytes) => EvidenceRef::Overflow(EvidenceOverflowId::from(bytes)),
        None => EvidenceRef::default(),
    };
    let mut entries = read_statement_evidence_entries_w(txn, &row)?;
    if !entries.iter().any(|entry| entry.memory_id == source) {
        return Ok(());
    }
    let before = entries.len();
    let mut seen: HashSet<_> = entries.iter().map(EvidenceEntry::key).collect();
    for entry in archived.to_entries() {
        if seen.insert(entry.key()) {
            entries.push(entry);
        }
    }
    if entries.len() == before {
        return Ok(());
    }
    let effects = rescore_after_evidence_removal(&mut row, &entries, at, 0.0);
    super::cell::restore_evidence(txn, &mut row, entries, &prior, at)?;
    rows.put_graph_row(&id_bytes, &row)?;
    drop(rows);
    effects.finish(txn)?;
    Ok(())
}

/// Resolve the capped evidence index page against primary rows in the same scope.
pub fn read_statement_evidence_page(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    as_of: u64,
    limit: usize,
) -> Result<(Vec<brain_core::Statement>, u64), StatementOpError> {
    use crate::tables::statement::{
        memory_statements_as_of, statement_from_metadata, OpenStatementRows,
    };

    let page = memory_statements_as_of(txn, scope, memory, as_of, limit.min(200))?;
    let statements = txn.open_statement_rows()?;
    let mut rows = Vec::with_capacity(page.ids().len());
    for id in page.ids() {
        let row = statements
            .get(id.to_bytes())?
            .ok_or(StatementOpError::DecodeFailed)?
            .value();
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(StatementOpError::DecodeFailed);
        }
        rows.push(statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?);
    }
    Ok((rows, page.total()))
}

/// The statements a memory evidences that a read can still return, recorded
/// by `as_of`, newest record first, with their exact count.
///
/// Every readable lifecycle state is included — current, superseded,
/// contested, stale and unsupported — so a caller reports each row with its
/// state rather than hiding displaced claims. Tombstoned, voided and
/// retracted claims are excluded, as from every read. At the request time the
/// count equals the memory's anatomy `statements` count.
pub fn read_memory_statements_page(
    txn: &ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    as_of: u64,
    limit: usize,
) -> Result<(Vec<brain_core::Statement>, u64), StatementOpError> {
    use crate::tables::statement::{
        statement_from_metadata, OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE,
    };

    let index = match txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok((Vec::new(), 0)),
        Err(error) => return Err(error.into()),
    };
    let statements = txn.open_statement_rows()?;
    let key = |id| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            id,
        )
    };
    let mut recorded = Vec::new();
    for entry in index.range(key([0; 16])..=key([u8::MAX; 16]))? {
        let (posting, _) = entry?;
        let id = posting.value().3;
        let row = statements
            .get(id)?
            .ok_or(StatementOpError::DecodeFailed)?
            .value();
        if row.scope() != scope {
            return Err(StatementOpError::DecodeFailed);
        }
        if row.is_readable() && row.extracted_at_unix_nanos <= as_of {
            recorded.push((row.extracted_at_unix_nanos, id));
        }
    }
    let total = recorded.len() as u64;
    recorded.sort_unstable_by(|left, right| right.cmp(left));
    recorded.truncate(limit.min(200));
    let mut rows = Vec::with_capacity(recorded.len());
    for (_, id) in recorded {
        let row = statements
            .get(id)?
            .ok_or(StatementOpError::DecodeFailed)?
            .value();
        rows.push(statement_from_metadata(&row).ok_or(StatementOpError::DecodeFailed)?);
    }
    Ok((rows, total))
}

// ---------------------------------------------------------------------------
// Write helpers.
//
// Callers supply the owning statement's scope for every overflow access.
// ---------------------------------------------------------------------------

/// Pack the supplied memory ids into an [`EvidenceRef`], spilling to
/// [`EVIDENCE_OVERFLOW_TABLE`] when the list exceeds
/// [`INLINE_EVIDENCE_CAP`].
///
/// `source_group`, `confidence`, `now_unix_nanos`, and `extractor_id` populate
/// every resulting [`EvidenceEntry`] — the call site is responsible for
/// per-entry metadata when entries truly differ (use
/// [`pack_evidence_entries`] in that case).
///
/// `source_group` is the credential citing these memories, without its delegated
/// subject. Every citation on one write belongs to this group.
///
/// Returns the prepared [`EvidenceRef`]; the caller stamps it onto a
/// [`brain_core::Statement`] before passing the statement to
/// [`crate::statement::statement_create`].
pub fn pack_evidence_ids(
    wtxn: &WriteTransaction,
    scope: RowScope,
    ids: Vec<MemoryId>,
    source_group: SourceGroup,
    confidence: f32,
    now_unix_nanos: u64,
    extractor_id: ExtractorId,
) -> Result<EvidenceRef, StatementOpError> {
    let entries: Vec<EvidenceEntry> = ids
        .into_iter()
        .map(|m| {
            EvidenceEntry::from_parts(m, source_group, confidence, now_unix_nanos, extractor_id)
        })
        .collect();
    pack_evidence_entries(wtxn, scope, entries, now_unix_nanos)
}

/// Pack the supplied evidence entries into an [`EvidenceRef`], spilling
/// to [`EVIDENCE_OVERFLOW_TABLE`] when the list exceeds
/// [`INLINE_EVIDENCE_CAP`].
///
/// Empty input returns [`EvidenceRef::default`] (an empty inline list).
/// Lists at-or-below the inline cap land as
/// [`EvidenceRef::Inline`]; longer lists allocate a fresh overflow row
/// and the returned ref carries its id. Inline-vs-overflow is exclusive
/// — when overflow is chosen, the inline buffer stays empty and the
/// overflow row carries every entry.
pub fn pack_evidence_entries(
    wtxn: &WriteTransaction,
    scope: RowScope,
    mut entries: Vec<EvidenceEntry>,
    now_unix_nanos: u64,
) -> Result<EvidenceRef, StatementOpError> {
    if entries.len() > 1 {
        let mut seen = HashSet::with_capacity(entries.len());
        entries.retain(|entry| seen.insert(entry.key()));
    }
    if entries.len() <= INLINE_EVIDENCE_CAP {
        let mut sv: SmallVec<[EvidenceEntry; INLINE_EVIDENCE_CAP]> = SmallVec::new();
        for e in entries {
            sv.push(e);
        }
        return Ok(EvidenceRef::inline(sv));
    }

    let overflow_id = EvidenceOverflowId::new();
    evidence_overflow_put(wtxn, scope, overflow_id, &entries, now_unix_nanos)?;
    Ok(EvidenceRef::Overflow(overflow_id))
}

/// Write the overflow row `id` names, carrying `entries`.
///
/// The id comes from the caller, never from here. A statement row cites an
/// overflow row by id, so a write that allocates the row before the
/// statement has already fixed which id the statement will carry, and
/// replay of that statement must land the row under it.
///
/// Writing the same id twice overwrites rather than duplicating, so
/// replaying one record twice is indistinguishable from replaying it once.
///
/// # Errors
///
/// [`StatementOpError::InvalidArgument`] when `entries` is empty: an
/// overflow row with no entries is a reference a reader resolves to no
/// citations, which is the state an absent row already means.
pub fn evidence_overflow_put(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: EvidenceOverflowId,
    entries: &[EvidenceEntry],
    created_at_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    if entries.is_empty() {
        return Err(StatementOpError::InvalidArgument(
            "evidence overflow must have at least one entry",
        ));
    }
    let row = EvidenceOverflow::from_entries(id, entries, created_at_unix_nanos);
    let mut t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    t.insert(&evidence_overflow_key(scope, row.overflow_id_bytes), &row)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Read helpers.
// ---------------------------------------------------------------------------

/// Read the full evidence id list backing a statement in its caller-held scope.
///
/// Returns the inline ids verbatim when `reference` is
/// [`EvidenceRef::Inline`]; loads the overflow row and projects its
/// `memory_ids` when it is [`EvidenceRef::Overflow`].
///
/// Returns [`StatementOpError::DecodeFailed`] when an overflow ref
/// dangles — the overflow id has no backing row. That means a prior
/// reclamation ran before the statement row was updated; the caller
/// surfaces this as storage corruption.
pub fn read_evidence_ids(
    rtxn: &ReadTransaction,
    scope: RowScope,
    reference: &EvidenceRef,
) -> Result<Vec<MemoryId>, StatementOpError> {
    read_evidence_ids_with(reference, |id| {
        let t = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
        let row: Option<EvidenceOverflow> = t
            .get(&evidence_overflow_key(scope, id.to_bytes()))?
            .map(|g| g.value());
        Ok(row)
    })
}

/// Write-txn-side variant of [`read_evidence_ids`], for a caller that
/// already holds a `WriteTransaction`; redb does not let one
/// transaction nest inside another.
///
/// No production call site.
pub fn read_evidence_ids_w(
    wtxn: &WriteTransaction,
    scope: RowScope,
    reference: &EvidenceRef,
) -> Result<Vec<MemoryId>, StatementOpError> {
    read_evidence_ids_with(reference, |id| {
        let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
        let row: Option<EvidenceOverflow> = t
            .get(&evidence_overflow_key(scope, id.to_bytes()))?
            .map(|g| g.value());
        Ok(row)
    })
}

/// Shared projection for [`read_evidence_ids`] / [`read_evidence_ids_w`].
/// `load_overflow` is the only txn-specific part (redb forbids nesting a
/// read txn inside a write txn, so each caller opens the table on its own
/// transaction); the inline path and the overflow→`MemoryId` projection
/// live here once.
fn read_evidence_ids_with(
    reference: &EvidenceRef,
    load_overflow: impl FnOnce(
        &brain_core::EvidenceOverflowId,
    ) -> Result<Option<EvidenceOverflow>, StatementOpError>,
) -> Result<Vec<MemoryId>, StatementOpError> {
    match reference {
        EvidenceRef::Inline(entries) => Ok(entries.iter().map(|e| e.memory_id).collect()),
        EvidenceRef::Overflow(id) => {
            let over = load_overflow(id)?.ok_or(StatementOpError::DecodeFailed)?;
            Ok(over
                .memory_ids
                .iter()
                .map(|b| MemoryId::from_be_bytes(*b))
                .collect())
        }
    }
}

/// Read the full [`EvidenceEntry`] list (memory id + per-entry
/// confidence / timestamp / extractor) backing a statement.
///
/// The inline path clones the inline buffer; the overflow path
/// projects the four parallel vectors back into entries. Returns
/// [`StatementOpError::DecodeFailed`] when an overflow ref dangles.
pub fn read_evidence_entries_w(
    wtxn: &WriteTransaction,
    scope: RowScope,
    reference: &EvidenceRef,
) -> Result<Vec<EvidenceEntry>, StatementOpError> {
    match reference {
        EvidenceRef::Inline(entries) => Ok(entries.to_vec()),
        EvidenceRef::Overflow(id) => {
            let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let row: Option<EvidenceOverflow> = t
                .get(&evidence_overflow_key(scope, id.to_bytes()))?
                .map(|g| g.value());
            let over = row.ok_or(StatementOpError::DecodeFailed)?;
            Ok(over.to_entries())
        }
    }
}

/// Projects statement evidence to distinct memories at their strongest citation.
pub fn related_evidence_strengths(
    txn: &WriteTransaction,
    scope: RowScope,
    reference: &EvidenceRef,
) -> Result<std::collections::BTreeMap<MemoryId, u32>, StatementOpError> {
    let mut strengths = std::collections::BTreeMap::<MemoryId, u32>::new();
    for entry in read_evidence_entries_w(txn, scope, reference)? {
        let strength = u32::from(entry.confidence_milli);
        strengths
            .entry(entry.memory_id)
            .and_modify(|existing| *existing = (*existing).max(strength))
            .or_insert(strength);
    }
    Ok(strengths)
}

/// A snapshot probe for evidence citing one entity.
pub struct EntityEvidenceReader {
    table: redb::ReadOnlyTable<MentionByMemoryKey, ()>,
    scope: RowScope,
    entity: [u8; 16],
}

impl EntityEvidenceReader {
    pub fn open(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: brain_core::EntityId,
    ) -> Result<Self, StatementOpError> {
        Ok(Self {
            table: txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?,
            scope,
            entity: entity.to_bytes(),
        })
    }

    /// Seek to the first citation under the exact (scope, memory, entity) prefix.
    pub fn contains(&self, memory: MemoryId) -> Result<bool, StatementOpError> {
        let (mut first, mut last) = mentions_of_memory_bounds(self.scope, memory);
        first.3 = self.entity;
        last.3 = self.entity;
        Ok(self
            .table
            .range(first..=last)?
            .next()
            .transpose()?
            .is_some())
    }
}

// ---------------------------------------------------------------------------
// Cleanup.
// ---------------------------------------------------------------------------

/// Drop the overflow row referenced by `reference` when it is
/// [`EvidenceRef::Overflow`]. Inline references are a no-op.
///
/// Returns `Ok(true)` when an overflow row was removed, `Ok(false)`
/// otherwise. Calling this on an inline ref, or on an overflow ref
/// whose row was already reclaimed, is harmless — the operation is
/// idempotent.
///
/// Hook this on every path that removes the owning statement: the
/// FORGET cascade tombstone branch, statement-supersede chain
/// reclamation, and the future statement GC worker. Forgetting to call
/// it leaks an `EvidenceOverflow` row.
pub fn reclaim_evidence_overflow(
    wtxn: &WriteTransaction,
    scope: RowScope,
    reference: &EvidenceRef,
) -> Result<bool, StatementOpError> {
    let id = match reference {
        EvidenceRef::Inline(_) => return Ok(false),
        EvidenceRef::Overflow(id) => *id,
    };
    let mut t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let removed = t
        .remove(&evidence_overflow_key(scope, id.to_bytes()))?
        .is_some();
    Ok(removed)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::SessionId;
    use redb::ReadableDatabase;

    /// The credential group shared by these entries survives packing and reading.
    const W: SourceGroup = SourceGroup::from_group_id(1);

    fn fresh_db() -> (tempfile::TempDir, redb::Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("ev.redb")).unwrap();
        (dir, db)
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(7, [8; 16])
    }

    fn ids(n: usize) -> Vec<MemoryId> {
        (0..n)
            .map(|i| MemoryId::pack((i as u16).into(), SessionId::DEFAULT.into(), 0))
            .collect()
    }

    #[test]
    fn pack_eight_or_fewer_stays_inline() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            ids(8),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();
        match r {
            EvidenceRef::Inline(entries) => assert_eq!(entries.len(), 8),
            EvidenceRef::Overflow(_) => panic!("eight entries must stay inline"),
        }
    }

    #[test]
    fn pack_nine_spills_to_overflow() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            ids(9),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let overflow_id = match r {
            EvidenceRef::Overflow(id) => id,
            EvidenceRef::Inline(_) => panic!("nine entries must spill"),
        };

        // The overflow row is persisted.
        let rtxn = db.begin_read().unwrap();
        let back = read_evidence_ids(&rtxn, scope(), &EvidenceRef::Overflow(overflow_id)).unwrap();
        assert_eq!(back.len(), 9);
    }

    #[test]
    fn pack_empty_stays_inline_empty() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            Vec::new(),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();
        match r {
            EvidenceRef::Inline(entries) => assert!(entries.is_empty()),
            EvidenceRef::Overflow(_) => panic!("empty must stay inline"),
        }
    }

    #[test]
    fn read_inline_round_trip() {
        let (_dir, db) = fresh_db();
        let want = ids(5);
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            want.clone(),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = read_evidence_ids(&rtxn, scope(), &r).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn read_overflow_round_trip_one_hundred() {
        let (_dir, db) = fresh_db();
        let want = ids(100);
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            want.clone(),
            W,
            0.75,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = read_evidence_ids(&rtxn, scope(), &r).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn reclaim_drops_overflow_row() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            ids(20),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let removed = reclaim_evidence_overflow(&wtxn, scope(), &r).unwrap();
        wtxn.commit().unwrap();
        assert!(removed);

        // The overflow row is gone; subsequent reads dangle.
        let rtxn = db.begin_read().unwrap();
        let err = read_evidence_ids(&rtxn, scope(), &r).unwrap_err();
        assert!(matches!(err, StatementOpError::DecodeFailed));
    }

    /// A row written under a caller-supplied id is readable under exactly
    /// that id. This is what lets replay land the row a statement row
    /// already cites, instead of minting an id the record disagrees with.
    #[test]
    fn put_writes_the_row_under_the_id_the_caller_pinned() {
        let (_dir, db) = fresh_db();
        let pinned = EvidenceOverflowId::new();
        let want = ids(9);
        let entries: Vec<EvidenceEntry> = want
            .iter()
            .map(|m| EvidenceEntry::from_parts(*m, W, 0.9, 1_700_000_000, ExtractorId::from(1)))
            .collect();

        let wtxn = db.begin_write().unwrap();
        evidence_overflow_put(&wtxn, scope(), pinned, &entries, 1_700_000_000).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = read_evidence_ids(&rtxn, scope(), &EvidenceRef::Overflow(pinned)).unwrap();
        assert_eq!(got, want);
    }

    /// Writing the same id twice overwrites rather than duplicating, which
    /// is what makes replaying one record twice indistinguishable from
    /// replaying it once.
    #[test]
    fn put_under_the_same_id_twice_leaves_one_row() {
        let (_dir, db) = fresh_db();
        let pinned = EvidenceOverflowId::new();
        let entries: Vec<EvidenceEntry> = ids(12)
            .into_iter()
            .map(|m| EvidenceEntry::from_parts(m, W, 0.9, 1_700_000_000, ExtractorId::from(1)))
            .collect();

        for _ in 0..2 {
            let wtxn = db.begin_write().unwrap();
            evidence_overflow_put(&wtxn, scope(), pinned, &entries, 1_700_000_000).unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
        assert_eq!(t.iter().unwrap().count(), 1);
        assert_eq!(
            read_evidence_ids(&rtxn, scope(), &EvidenceRef::Overflow(pinned))
                .unwrap()
                .len(),
            12
        );
    }

    /// An empty entry list is refused: a row with no entries resolves to no
    /// citations, which is what an absent row already means, so writing one
    /// would hide a dangling reference behind a present row.
    #[test]
    fn put_refuses_an_empty_entry_list() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let err = evidence_overflow_put(
            &wtxn,
            scope(),
            EvidenceOverflowId::new(),
            &[],
            1_700_000_000,
        )
        .unwrap_err();
        assert!(matches!(err, StatementOpError::InvalidArgument(_)));
    }

    #[test]
    fn another_scope_cannot_resolve_or_reclaim_the_overflow() {
        let (_dir, db) = fresh_db();
        let pinned = EvidenceOverflowId::new();
        let reference = EvidenceRef::Overflow(pinned);
        let entries: Vec<_> = ids(9)
            .into_iter()
            .map(|memory| EvidenceEntry::from_parts(memory, W, 0.9, 123, ExtractorId::from(1)))
            .collect();
        let sibling = RowScope::from_bytes(scope().namespace_id, [9; 16]);
        let wtxn = db.begin_write().unwrap();
        evidence_overflow_put(&wtxn, scope(), pinned, &entries, 123).unwrap();
        assert!(matches!(
            read_evidence_entries_w(&wtxn, sibling, &reference),
            Err(StatementOpError::DecodeFailed)
        ));
        assert!(!reclaim_evidence_overflow(&wtxn, sibling, &reference).unwrap());
        assert_eq!(
            read_evidence_entries_w(&wtxn, scope(), &reference).unwrap(),
            entries
        );
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(matches!(
            read_evidence_ids(&rtxn, sibling, &reference),
            Err(StatementOpError::DecodeFailed)
        ));
        assert_eq!(
            read_evidence_ids(&rtxn, scope(), &reference).unwrap(),
            ids(9)
        );
    }

    #[test]
    fn reclaim_inline_is_noop() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            ids(3),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        let removed = reclaim_evidence_overflow(&wtxn, scope(), &r).unwrap();
        wtxn.commit().unwrap();
        assert!(!removed);
    }

    #[test]
    fn reclaim_already_gone_is_idempotent() {
        let (_dir, db) = fresh_db();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            ids(20),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        assert!(reclaim_evidence_overflow(&wtxn, scope(), &r).unwrap());
        wtxn.commit().unwrap();

        // Second reclaim — overflow already gone; idempotent.
        let wtxn = db.begin_write().unwrap();
        assert!(!reclaim_evidence_overflow(&wtxn, scope(), &r).unwrap());
        wtxn.commit().unwrap();
    }

    #[test]
    fn read_w_matches_read() {
        let (_dir, db) = fresh_db();
        let want = ids(15);
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_ids(
            &wtxn,
            scope(),
            want.clone(),
            W,
            0.9,
            1_700_000_000,
            ExtractorId::from(0),
        )
        .unwrap();
        let got = read_evidence_ids_w(&wtxn, scope(), &r).unwrap();
        assert_eq!(got, want);
        wtxn.commit().unwrap();
    }

    #[test]
    fn pack_entries_preserves_per_entry_metadata() {
        let (_dir, db) = fresh_db();
        let entries: Vec<EvidenceEntry> = (0..12)
            .map(|i| {
                EvidenceEntry::from_parts(
                    MemoryId::pack(i, SessionId::DEFAULT.into(), 0),
                    SourceGroup::from_group_id(u64::from(i) + 100),
                    0.5 + (i as f32) * 0.01,
                    1_700_000_000 + i as u64,
                    ExtractorId::from(i),
                )
            })
            .collect();
        let wtxn = db.begin_write().unwrap();
        let r = pack_evidence_entries(&wtxn, scope(), entries.clone(), 1_700_000_000).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let back = read_evidence_entries_w(&wtxn, scope(), &r).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(back, entries);
    }
}
