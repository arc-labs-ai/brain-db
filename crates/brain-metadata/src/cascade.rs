//! FORGET cascade operations — cascading effects of FORGET.
//!
//! When a memory is forgotten, statements / relations whose
//! evidence list referenced it must be updated:
//!
//! 1. Drop `memory_id` from the statement's evidence — inline buffer
//!    on the row when small, the overflow row when the list spilled.
//! 2. Recompute `confidence` over the surviving evidence by noisy-OR,
//!    `1 - prod(1 - c_i * decay(age_i, kind))`. When only metadata-free
//!    evidence survives, freeze the prior evidence aggregate at the forget
//!    instant. If the prior evidence also lacked per-entry confidence, keep
//!    the stored confidence.
//! 3. A statement stands while it holds at least one evidence entry. When
//!    the list becomes empty its confidence is `0.0`, the row is tombstoned
//!    with reason `SourceMemoryForgotten` and the orphaned overflow row is
//!    reclaimed.
//!
//! ## Scope notes
//!
//! - Overflow evidence lists are walked alongside inline. A statement
//!   whose forgotten memory lives only in the overflow row gets the
//!   entry dropped + the row rewritten (or reclaimed if the rewrite
//!   leaves it empty). When the entry rewrite would bring the list
//!   back inside [`INLINE_EVIDENCE_CAP`] the row also collapses back
//!   onto the inline buffer.
//! - Relations are scanned through `RELATION_BY_EVIDENCE_TABLE`; if
//!   the forgotten memory was the sole evidence, the relation is
//!   tombstoned.
//!
//! ## Audit
//!
//! The cascade writes no audit rows and emits no events. The only
//! record of what it did is the mutated statement/relation rows
//! themselves and, for a soft FORGET, the undo log.

use crate::space_stats::GraphRowTable;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::StatementWriteTransaction;
use brain_core::{EdgeKindRef, MemoryId, NodeRef, RelationId, RelationTypeId};
use brain_core::{EvidenceEntry, EvidenceOverflowId, INLINE_EVIDENCE_CAP};
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, WriteTransaction};

use crate::evidence_reclaim::{rescore_after_removal, rescore_restored_evidence};
use crate::relation::ops::{relation_before_image, relation_tombstone, RelationOpError};
use crate::space_history::{HistoryChange, HistoryEvent, HistoryEvidence, HistoryStatement};
use crate::statement::resolve::settle_contest_after_withdrawal;
use crate::statement::{
    add_to_predicate_index, flip_by_subject_to_current, rekey_predicate_index, StatementOpError,
};
use crate::tables::edge::{
    self, derived_by, origin, EdgeData, EdgeKey, ScopedEdgeWriter, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use crate::tables::forget_undo::{
    forget_undo_key, forget_undo_memory_bounds, outcome as undo_outcome,
    record_kind as undo_record_kind, ForgetUndoRecord, FORGET_UNDO_LOG_TABLE,
};
use crate::tables::relation::{
    relation_flags, RelationMetadata, RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE,
};
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    evidence_overflow_key, occurred_index_key_of, tombstone_reason as stmt_tombstone_reason,
    EvidenceEntryRow, EvidenceOverflow, OpenStatementRows, StatementMetadata,
    EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OCCURRED_TABLE,
};

mod restore;

/// How long a soft FORGET stays reversible, in Unix timestamp nanoseconds.
/// A restore within this window brings back the memory and reverses its cascade.
/// Slot reclamation and undo-row reaping begin after the window expires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForgetGrace(u64);

impl ForgetGrace {
    /// Seven days: the default for `[memory] forget_grace`, and the grace
    /// namespace control stores keep.
    ///
    /// Space stores and the shard store carry the configured
    /// `[memory] forget_grace`; the forget cascade and admin restore use it.
    pub const DEFAULT: Self = Self(7 * 24 * 3600 * 1_000_000_000);

    /// Refuses a grace period whose nanoseconds exceed `u64`.
    pub fn new(duration: std::time::Duration) -> Result<Self, ForgetGraceOverflow> {
        u64::try_from(duration.as_nanos())
            .map(Self)
            .map_err(|_| ForgetGraceOverflow)
    }

    #[must_use]
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn duration(self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.0)
    }
}

/// The grace period exceeds the Unix timestamp nanosecond range.
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("forget grace exceeds the Unix timestamp nanosecond range")]
pub struct ForgetGraceOverflow;

/// Instructs the forward cascade to journal an undo record per mutated
/// dependent row so the FORGET can be reversed within the grace window.
///
/// Passed as `Some` only for a **soft** FORGET (reversible during grace);
/// a hard FORGET passes `None` and writes no undo log, because a hard
/// FORGET is the irreversible privacy escape hatch.
#[derive(Debug, Clone, Copy)]
pub struct UndoWriteCtx {
    /// Wall-clock (unix nanos) after which the undo rows this cascade
    /// writes are no longer valid — the source memory's tombstone-grace
    /// expiry. Stamped onto every [`ForgetUndoRecord`] so slot
    /// reclamation can reap expired undo rows.
    pub grace_expiry_unix_nanos: u64,
}

/// Per-statement outcome vocabulary for cascading one FORGET.
///
/// No production call site: nothing constructs or matches these
/// variants. The cascade reports only the aggregate
/// [`CascadeSummary`].
#[derive(Debug, Clone, PartialEq)]
pub enum CascadeOutcome {
    /// Evidence list shrank; statement kept.
    EvidenceDropped { new_confidence: f32 },
    /// Tombstoned with reason `SourceMemoryForgotten`.
    Tombstoned,
    /// The statement did not reference this memory.
    Untouched,
}

/// Cascade events grouped by the memory whose graph view changed.
pub type CascadeHistory = BTreeMap<MemoryId, Vec<HistoryEvent>>;

pub fn record_cascade_change(
    history: &mut CascadeHistory,
    source: MemoryId,
    recipients: impl IntoIterator<Item = MemoryId>,
    change: HistoryChange,
) {
    let event = HistoryEvent {
        change,
        by_memory: Some(source),
        actor: None,
    };
    let mut recipients: BTreeSet<_> = recipients.into_iter().collect();
    recipients.insert(source);
    for memory in recipients {
        history.entry(memory).or_default().push(event.clone());
    }
}

/// Per-cascade aggregate summary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CascadeSummary {
    pub history_events: CascadeHistory,
    pub scanned: u64,
    /// The statements that lost the forgotten evidence and kept other
    /// evidence, in the order the cascade changed them. Each stays current
    /// with a shorter source list.
    pub evidence_dropped: Vec<brain_core::StatementId>,
    /// The statements this cascade tombstoned, in the order it tombstoned them.
    /// A tombstoned statement stops being current, so a caller holding
    /// per-statement index state — the question-bridge pool — retires exactly
    /// these ids. A statement whose evidence only shrank stays current and is
    /// absent from this list.
    pub tombstoned_statement_ids: Vec<brain_core::StatementId>,
}

/// Apply the cascade for `memory_id` against every active
/// statement. Returns counts.
///
/// `batch_cap` bounds the scan in a single txn so heavily-referenced
/// memories don't produce an unbounded wtxn. Statements past the cap
/// are left untouched: the scan stops and nothing resumes it.
///
/// A statement whose evidence list empties is tombstoned with reason
/// `SourceMemoryForgotten`; one that keeps any evidence stays current.
pub fn cascade_forget_to_statements(
    wtxn: &StatementWriteTransaction,
    memory_id: MemoryId,
    batch_cap: usize,
    now_unix_nanos: u64,
    undo: Option<UndoWriteCtx>,
) -> Result<CascadeSummary, StatementOpError> {
    let mut summary = CascadeSummary::default();
    let memory_bytes = memory_id.to_be_bytes();

    // Snapshot phase. We collect every row that references the
    // forgotten memory along with the surviving evidence list (with
    // the forgotten entry removed) so the mutate phase has a single
    // source of truth per statement. Reading inline + overflow in
    // the same pass avoids re-scanning the statements table.
    let mut affected: Vec<AffectedStatement> = Vec::new();
    {
        let table = wtxn.open_statement_rows()?;
        for entry in table.iter()? {
            let (_, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            if let Some(statement) = affected_statement(wtxn, row, memory_bytes)? {
                affected.push(statement);
                if affected.len() >= batch_cap {
                    break;
                }
            }
        }
    }
    cascade_affected_statements(
        wtxn,
        affected,
        memory_bytes,
        now_unix_nanos,
        undo,
        &mut summary,
    )?;
    Ok(summary)
}

/// Apply the cascade for `memory_id` to the live statements of `scope` that
/// cite it, found through the evidence index rather than a table scan.
///
/// Every citing statement is handled: the work is proportional to the
/// statements that cite the memory. `scanned` counts the index rows read.
/// The outcomes per statement are those of [`cascade_forget_to_statements`].
pub fn cascade_forget_to_cited_statements(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    now_unix_nanos: u64,
    undo: Option<UndoWriteCtx>,
) -> Result<CascadeSummary, StatementOpError> {
    let mut summary = CascadeSummary::default();
    let memory_bytes = memory_id.to_be_bytes();
    let mut citing: Vec<[u8; 16]> = Vec::new();
    {
        let index = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            memory_bytes,
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            memory_bytes,
            [0xFFu8; 16],
        );
        for entry in index.range(lo..=hi)? {
            let (key, _) = entry?;
            summary.scanned += 1;
            citing.push(key.value().3);
        }
    }
    let mut affected: Vec<AffectedStatement> = Vec::with_capacity(citing.len());
    {
        let table = wtxn.open_statement_rows()?;
        for statement_id in citing {
            let Some(row) = table.get(&statement_id)?.map(|guard| guard.value()) else {
                continue;
            };
            if row.scope() != scope {
                continue;
            }
            if let Some(statement) = affected_statement(wtxn, row, memory_bytes)? {
                affected.push(statement);
            }
        }
    }
    cascade_affected_statements(
        wtxn,
        affected,
        memory_bytes,
        now_unix_nanos,
        undo,
        &mut summary,
    )?;
    Ok(summary)
}

/// The snapshot of one live statement that cites `memory_bytes`, or `None`
/// when the statement is tombstoned or does not cite it.
fn affected_statement(
    wtxn: &WriteTransaction,
    row: StatementMetadata,
    memory_bytes: [u8; 16],
) -> Result<Option<AffectedStatement>, StatementOpError> {
    if row.is_tombstoned() {
        return Ok(None);
    }
    let inline_hit = row
        .evidence_inline
        .iter()
        .any(|e| e.memory_id_bytes == memory_bytes);

    let overflow_id = row.evidence_overflow_id_bytes.map(EvidenceOverflowId::from);

    // The overflow row needs probing too — the inline list is
    // empty when the row owns evidence-overflow form, so a
    // pure inline check would silently miss those statements.
    let (overflow_hit, overflow_entries) = if let Some(oid) = overflow_id {
        load_overflow_entries(wtxn, row.scope(), oid)?
            .map(|entries| {
                let hit = entries.iter().any(|e| e.memory_id_bytes == memory_bytes);
                (hit, Some(entries))
            })
            .unwrap_or((false, None))
    } else {
        (false, None)
    };

    if !inline_hit && !overflow_hit {
        return Ok(None);
    }

    // Build the surviving entries from whichever side holds
    // the row's evidence. By construction these are mutually
    // exclusive (see `metadata_from_statement`), so it's safe
    // to source from inline OR overflow exclusively.
    let source_entries: Vec<EvidenceEntryRow> = if let Some(over) = overflow_entries {
        over
    } else {
        row.evidence_inline.clone()
    };
    // The entry the cascade is about to strip — captured so a soft
    // FORGET can journal it for revert.
    let before = HistoryStatement::from_row(&row, &source_entries);
    let (dropped, remaining) = source_entries
        .into_iter()
        .partition(|e| e.memory_id_bytes == memory_bytes);

    Ok(Some(AffectedStatement {
        row,
        before,
        remaining,
        prior_overflow_id: overflow_id,
        dropped,
    }))
}

/// The mutate phase shared by both statement cascades: strip the forgotten
/// entry, re-score, journal the undo record of a soft FORGET, and tombstone
/// every statement whose evidence is gone.
fn cascade_affected_statements(
    wtxn: &StatementWriteTransaction,
    affected: Vec<AffectedStatement>,
    memory_bytes: [u8; 16],
    now_unix_nanos: u64,
    undo: Option<UndoWriteCtx>,
    summary: &mut CascadeSummary,
) -> Result<(), StatementOpError> {
    // Statement and overflow write handles drop before deferred index re-keys
    // and tombstones reopen their tables in this transaction.
    let mut evidence_effects = Vec::new();
    let mut overflow_reclaim: Vec<(RowScope, EvidenceOverflowId)> = Vec::new();
    {
        let mut table = wtxn.open_statement_rows_mut()?;
        for AffectedStatement {
            mut row,
            before,
            remaining,
            prior_overflow_id,
            dropped,
        } in affected
        {
            let scope = row.scope();
            if undo.is_none() {
                row.remove_canonical_citations(MemoryId::from_be_bytes(memory_bytes));
            }
            // Snapshot the pre-mutation state for the undo record. These
            // fields describe the row as it was *before* this cascade
            // touched it, so the revert executor can restore them.
            let prior_confidence = row.confidence;
            let prior_is_current = row.is_current;
            let prior_tombstone_reason = row.tombstone_reason;
            wtxn.set_statement_evidence(&row, memory_bytes, false)?;
            let entries: Vec<EvidenceEntry> =
                remaining.iter().map(EvidenceEntryRow::to_entry).collect();
            let effects =
                rescore_after_removal(&mut row, &entries, &before.evidence, now_unix_nanos);
            let will_tombstone = effects.will_tombstone();
            let source = MemoryId::from_be_bytes(memory_bytes);
            if will_tombstone {
                record_cascade_change(
                    &mut summary.history_events,
                    source,
                    [],
                    HistoryChange::FactRetracted(Arc::new(before)),
                );
            } else {
                for entry in &dropped {
                    record_cascade_change(
                        &mut summary.history_events,
                        source,
                        entries.iter().map(|entry| entry.memory_id),
                        HistoryChange::EvidenceDropped(HistoryEvidence::Statement {
                            before: before.clone(),
                            evidence: entry.to_entry(),
                        }),
                    );
                }
            }
            evidence_effects.push(effects);
            // A previously-overflowed statement that drops back to ≤
            // INLINE_EVIDENCE_CAP entries collapses onto the inline
            // buffer; the now-orphaned overflow row gets reclaimed.
            // Statements that stay overflowed retain their overflow id.
            if remaining.is_empty() {
                row.evidence_inline.clear();
                row.evidence_overflow_id_bytes = None;
                table.put_graph_row(&row.statement_id_bytes, &row)?;
                if let Some(oid) = prior_overflow_id {
                    overflow_reclaim.push((scope, oid));
                }
                write_statement_undo(
                    wtxn,
                    undo,
                    memory_bytes,
                    &row,
                    dropped.first(),
                    prior_confidence,
                    prior_is_current,
                    prior_tombstone_reason,
                    prior_overflow_id,
                    if will_tombstone {
                        undo_outcome::TOMBSTONED
                    } else {
                        undo_outcome::KEPT_STALE
                    },
                )?;
                continue;
            }

            if remaining.len() <= INLINE_EVIDENCE_CAP {
                row.evidence_inline = remaining;
                row.evidence_overflow_id_bytes = None;
                if let Some(oid) = prior_overflow_id {
                    overflow_reclaim.push((scope, oid));
                }
            } else {
                let oid = prior_overflow_id.ok_or(StatementOpError::DecodeFailed)?;
                let overflow_row = EvidenceOverflow::from_entries(oid, &entries, now_unix_nanos);
                wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?
                    .insert(&evidence_overflow_key(scope, oid.to_bytes()), &overflow_row)?;
                row.evidence_inline.clear();
                row.evidence_overflow_id_bytes = Some(oid.to_bytes());
            }

            table.put_graph_row(&row.statement_id_bytes, &row)?;
            write_statement_undo(
                wtxn,
                undo,
                memory_bytes,
                &row,
                dropped.first(),
                prior_confidence,
                prior_is_current,
                prior_tombstone_reason,
                prior_overflow_id,
                undo_outcome::EVIDENCE_DROPPED,
            )?;
            summary
                .evidence_dropped
                .push(brain_core::StatementId::from_bytes(row.statement_id_bytes));
        }
    } // table handles dropped before tombstone / overflow-reclaim re-open.

    // Reclaim orphaned overflow rows. Safe to do regardless of
    // tombstone outcome — once the statement no longer references the
    // id, the row is dead weight.
    {
        let mut overflow_table = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
        for (scope, oid) in overflow_reclaim {
            overflow_table.remove(&evidence_overflow_key(scope, oid.to_bytes()))?;
        }
    }

    for effects in evidence_effects {
        if let Some(id) = effects.finish(wtxn)? {
            summary.tombstoned_statement_ids.push(id);
        }
    }

    Ok(())
}

/// Helper used by the snapshot phase. Pulls the overflow row's
/// entries into a `Vec<EvidenceEntryRow>` so callers can apply the
/// same `retain`-style filter they use for inline entries.
fn load_overflow_entries(
    wtxn: &WriteTransaction,
    scope: RowScope,
    overflow_id: EvidenceOverflowId,
) -> Result<Option<Vec<EvidenceEntryRow>>, StatementOpError> {
    let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let row: Option<EvidenceOverflow> = t
        .get(&evidence_overflow_key(scope, overflow_id.to_bytes()))?
        .map(|g| g.value());
    let Some(over) = row else {
        return Ok(None);
    };
    let n = over
        .memory_ids
        .len()
        .min(over.source_group_ids.len())
        .min(over.extractor_ids.len())
        .min(over.confidences_milli.len())
        .min(over.timestamps_unix_nanos.len());
    let entries = (0..n)
        .map(|i| EvidenceEntryRow {
            memory_id_bytes: over.memory_ids[i],
            source_group_id: over.source_group_ids[i],
            confidence_milli: over.confidences_milli[i],
            timestamp_unix_nanos: over.timestamps_unix_nanos[i],
            extractor_id: over.extractor_ids[i],
        })
        .collect();
    Ok(Some(entries))
}

/// One snapshot-phase entry: the existing row, the surviving evidence
/// list (forgotten memory already filtered out), and the prior
/// overflow id (if any) so the mutate phase can rewrite or reclaim
/// it. The overflow id stays separate from the row because the row's
/// `evidence_overflow_id_bytes` may be cleared mid-flow when the
/// remaining list collapses back inline.
struct AffectedStatement {
    row: StatementMetadata,
    before: HistoryStatement,
    remaining: Vec<EvidenceEntryRow>,
    prior_overflow_id: Option<EvidenceOverflowId>,
    /// The evidence entry the cascade strips — `Some` whenever the row
    /// actually cited the forgotten memory (always, by construction of the
    /// snapshot filter). Journaled into the undo log for a soft FORGET.
    dropped: Vec<EvidenceEntryRow>,
}

/// Journal one statement-cascade undo record — a no-op unless this is a
/// soft FORGET (`undo` is `Some`) and the dropped entry was captured.
///
/// Opens `FORGET_UNDO_LOG_TABLE` fresh per call so the caller's already-
/// open `STATEMENTS_TABLE` / overflow / by-evidence handles don't have to
/// carry it; the handle drops at return so redb never sees two concurrent
/// opens of the undo table.
#[allow(clippy::too_many_arguments)]
fn write_statement_undo(
    wtxn: &WriteTransaction,
    undo: Option<UndoWriteCtx>,
    memory_bytes: [u8; 16],
    row: &StatementMetadata,
    dropped: Option<&EvidenceEntryRow>,
    prior_confidence: f32,
    prior_is_current: u8,
    prior_tombstone_reason: u8,
    prior_overflow_id: Option<EvidenceOverflowId>,
    outcome: u8,
) -> Result<(), StatementOpError> {
    let (Some(ctx), Some(entry)) = (undo, dropped) else {
        return Ok(());
    };
    let rec = ForgetUndoRecord {
        record_kind: undo_record_kind::STATEMENT,
        dropped_memory_id_bytes: entry.memory_id_bytes,
        dropped_source_group_id: entry.source_group_id,
        dropped_confidence_milli: entry.confidence_milli,
        dropped_timestamp_unix_nanos: entry.timestamp_unix_nanos,
        dropped_extractor_id: entry.extractor_id,
        prior_confidence,
        prior_is_current,
        prior_tombstone_reason,
        prior_overflow_id_bytes: prior_overflow_id.map(|o| o.to_bytes()),
        outcome,
        grace_expiry_unix_nanos: ctx.grace_expiry_unix_nanos,
    };
    let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    t.insert(
        &forget_undo_key(row.scope(), memory_bytes, row.statement_id_bytes),
        &rec,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Edge + relation cascade.
// ---------------------------------------------------------------------------

/// Per-cascade summary for the unified-edge sweep.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdgeCascadeSummary {
    pub history_events: CascadeHistory,
    /// Substrate / mention edges removed from `EDGES_TABLE` +
    /// `EDGES_REVERSE_TABLE` (paired rows).
    pub substrate_unlinked: u64,
    /// Typed relations the forgotten memory was the SOLE evidence
    /// for, retired with their forward and reverse postings.
    pub relations_tombstoned: u64,
    /// Typed relations with OTHER evidence — the
    /// `(memory_id, relation_id)` row was dropped from
    /// `RELATION_BY_EVIDENCE_TABLE` and the sidecar's
    /// `evidence_inline` shrank.
    pub relations_evidence_dropped: u64,
}

/// Cascade unified-edge cleanup for a forgotten memory.
///
/// Steps (all inside `wtxn`):
/// 1. Walk `EDGES_TABLE[(NodeRef::Memory(memory_id), *, *)]` —
///    every outgoing substrate/mention/typed edge anchored at the
///    forgotten memory. Typed edges are deferred to step 3.
///    Builtin + Mentions edges are unlinked (forward + reverse, with
///    symmetric Builtin auto-mirror).
/// 2. Walk `EDGES_REVERSE_TABLE[(NodeRef::Memory(memory_id), *, *)]`
///    — every incoming substrate/mention edge. Same treatment.
/// 3. Walk `RELATION_BY_EVIDENCE_TABLE[(memory_bytes, *)]` — every
///    typed relation citing this memory. For each:
///    - Drop the `(memory_id, relation_id)` evidence row.
///    - Remove the memory citation from the relation.
///    - Retire a relation's direction postings when it loses its last citation.
pub fn cascade_forget_to_edges(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    now_unix_nanos: u64,
    undo: Option<UndoWriteCtx>,
) -> Result<EdgeCascadeSummary, EdgeCascadeError> {
    let mut summary = EdgeCascadeSummary::default();
    let anchor = NodeRef::Memory(memory_id);

    // Snapshot phase: collect every non-Typed edge row keyed at this
    // memory in either direction. We separate read and mutate so the
    // edge::unlink helper can re-open both tables in its own scope.
    let mut substrate_keys: Vec<EdgeKey> = Vec::new();
    {
        let out_t = wtxn.open_table(EDGES_TABLE)?;
        let prefix = EdgeKey::from_prefix(anchor).to_vec();
        let mut hi = prefix.clone();
        hi.extend_from_slice(&[0xFFu8; EdgeKindRef::MAX_BYTES + NodeRef::BYTES + 16]);
        for entry in out_t.range(prefix.as_slice()..=hi.as_slice())? {
            let (k, _) = entry?;
            let key = EdgeKey::decode(k.value())?;
            if key.from != anchor {
                continue;
            }
            if matches!(key.kind, EdgeKindRef::Typed(_)) {
                // Typed postings follow their relation's evidence.
                continue;
            }
            substrate_keys.push(key);
        }
    }
    {
        let rev_t = wtxn.open_table(EDGES_REVERSE_TABLE)?;
        let prefix = EdgeKey::from_prefix(anchor).to_vec();
        let mut hi = prefix.clone();
        hi.extend_from_slice(&[0xFFu8; EdgeKindRef::MAX_BYTES + NodeRef::BYTES + 16]);
        for entry in rev_t.range(prefix.as_slice()..=hi.as_slice())? {
            let (k, _) = entry?;
            let key = EdgeKey::decode(k.value())?;
            if key.from != anchor {
                continue;
            }
            if matches!(key.kind, EdgeKindRef::Typed(_)) {
                continue;
            }
            // The reverse-table key is `(to, kind, from)` from the
            // forward perspective. Flip back so unlink's canonical
            // shape matches. We dedup against `substrate_keys` to
            // avoid removing a row twice (the forward sweep already
            // captured edges where this memory is the source).
            let canonical = EdgeKey {
                from: key.to,
                kind: key.kind,
                to: key.from,
                disambiguator: key.disambiguator,
            };
            if !substrate_keys.contains(&canonical) {
                substrate_keys.push(canonical);
            }
        }
    }

    // Mutate phase: substrate / mention unlinks.
    if !substrate_keys.is_empty() {
        if let Some(identity) = edge_cascade_records_identity(wtxn)? {
            let writer = ScopedEdgeWriter::new(wtxn, scope, identity)?;
            for key in substrate_keys {
                if writer.unlink(key.from, key.kind, key.to, key.disambiguator)? {
                    summary.substrate_unlinked += 1;
                }
            }
        } else {
            let mut out_t = wtxn.open_table(EDGES_TABLE)?;
            let mut rev_t = wtxn.open_table(EDGES_REVERSE_TABLE)?;
            for key in substrate_keys {
                if edge::unlink(
                    &mut out_t,
                    &mut rev_t,
                    key.from,
                    key.kind,
                    key.to,
                    key.disambiguator,
                )? {
                    summary.substrate_unlinked += 1;
                }
            }
        }
    }

    let relations = cascade_forget_to_relations(wtxn, scope, memory_id, now_unix_nanos, undo)?;
    summary.relations_tombstoned = relations.relations_tombstoned;
    summary.relations_evidence_dropped = relations.relations_evidence_dropped;
    summary.history_events = relations.history_events;
    Ok(summary)
}

/// Shared metadata stores have no generation-local anatomy counts.
#[cfg(target_os = "linux")]
fn edge_cascade_records_identity(
    txn: &WriteTransaction,
) -> Result<Option<SpaceIdentity>, EdgeCascadeError> {
    use crate::{MetadataDbError, PublishedSpaceRecords, SpaceRecordsError};

    PublishedSpaceRecords::read_records_owner(txn).map_err(|error| match error {
        SpaceRecordsError::Metadata(MetadataDbError::Storage(error)) => error.into(),
        SpaceRecordsError::Metadata(MetadataDbError::Table(error)) => error.into(),
        SpaceRecordsError::MissingOwnerRecord | SpaceRecordsError::OwnerRecordFormat(_) => {
            EdgeCascadeError::InvalidRecordsOwner
        }
        other => redb::StorageError::Io(std::io::Error::other(other)).into(),
    })
}

#[cfg(not(target_os = "linux"))]
fn edge_cascade_records_identity(
    _txn: &WriteTransaction,
) -> Result<Option<SpaceIdentity>, EdgeCascadeError> {
    Ok(None)
}

/// The typed-relation half of [`cascade_forget_to_edges`]: every relation of
/// `scope` that cites `memory_id` through `RELATION_BY_EVIDENCE_TABLE` loses
/// that evidence. A relation left with none is tombstoned and its direction
/// postings are removed. Substrate and mention edges are untouched.
pub fn cascade_forget_to_relations(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    now_unix_nanos: u64,
    undo: Option<UndoWriteCtx>,
) -> Result<EdgeCascadeSummary, EdgeCascadeError> {
    let mut summary = EdgeCascadeSummary::default();
    // Snapshot phase: typed relations citing this memory.
    let mut relation_ids: Vec<RelationId> = Vec::new();
    {
        let by_ev = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        let mem_bytes = memory_id.to_be_bytes();
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            mem_bytes,
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            mem_bytes,
            [0xFFu8; 16],
        );
        for entry in by_ev.range(lo..=hi)? {
            let (k, _) = entry?;
            let (k_ns, k_space, k_mem, k_rel) = k.value();
            if k_ns != scope.namespace_id || k_space != scope.space_id_bytes || k_mem != mem_bytes {
                continue;
            }
            relation_ids.push(RelationId::from(k_rel));
        }
    }

    let mut to_tombstone = Vec::new();
    // Deferred relation undo records — collected during the mutate pass and
    // written after the sidecar handle drops (soft FORGET only).
    let mut relation_undo: Vec<RelationUndo> = Vec::new();
    {
        let mut by_ev = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        let mut sidecar = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let mem_bytes = memory_id.to_be_bytes();
        for rel_id in &relation_ids {
            let rel_bytes = rel_id.to_bytes();
            by_ev.remove(&(
                scope.namespace_id,
                scope.space_id_bytes,
                mem_bytes,
                rel_bytes,
            ))?;
            let Some(mut meta) = sidecar.get(&rel_bytes)?.map(|g| g.value()) else {
                continue;
            };
            if meta.scope() != scope {
                continue;
            }
            let prior_confidence = meta.confidence;
            let prior_is_current = meta.is_current;
            if !meta.evidence_inline.contains(&mem_bytes) {
                continue;
            }
            let before = relation_before_image(*rel_id, &meta)?;
            meta.evidence_inline.retain(|e| *e != mem_bytes);
            let outcome = if meta.evidence_inline.is_empty() && !meta.is_tombstoned() {
                let mut edges = wtxn.open_table(EDGES_TABLE)?;
                let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
                for key in relation_postings(&meta, rel_bytes) {
                    edge::unlink(
                        &mut edges,
                        &mut reverse,
                        key.from,
                        key.kind,
                        key.to,
                        rel_bytes,
                    )?;
                }
                to_tombstone.push((*rel_id, before));
                undo_outcome::TOMBSTONED
            } else {
                if !meta.evidence_inline.is_empty() && !meta.is_tombstoned() {
                    meta.flags &= !relation_flags::ARCHIVED;
                }
                record_cascade_change(
                    &mut summary.history_events,
                    memory_id,
                    meta.evidence_inline
                        .iter()
                        .copied()
                        .map(MemoryId::from_be_bytes),
                    HistoryChange::EvidenceDropped(HistoryEvidence::Relation {
                        before,
                        evidence: memory_id,
                    }),
                );
                summary.relations_evidence_dropped += 1;
                undo_outcome::EVIDENCE_DROPPED
            };
            sidecar.put_graph_row(wtxn, &rel_bytes, &meta)?;
            if undo.is_some() {
                relation_undo.push(RelationUndo {
                    rel_bytes,
                    prior_confidence,
                    prior_is_current,
                    outcome,
                });
            }
        }
    }

    // Journal relation-cascade undo records — soft FORGET only. Written
    // after the sidecar handle drops so the undo-table open never races a
    // held handle; the forward mutation and its undo commit in one wtxn.
    if let Some(ctx) = undo {
        let mem_bytes = memory_id.to_be_bytes();
        let mut undo_t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
        for RelationUndo {
            rel_bytes,
            prior_confidence,
            prior_is_current,
            outcome,
        } in &relation_undo
        {
            let rec = ForgetUndoRecord {
                record_kind: undo_record_kind::RELATION,
                dropped_memory_id_bytes: mem_bytes,
                // Relation evidence is a bare memory id list: it carries no
                // per-entry source group, so there is none to journal.
                dropped_source_group_id: 0,
                dropped_confidence_milli: 0,
                dropped_timestamp_unix_nanos: 0,
                dropped_extractor_id: 0,
                prior_confidence: *prior_confidence,
                prior_is_current: *prior_is_current,
                prior_tombstone_reason: 0,
                prior_overflow_id_bytes: None,
                outcome: *outcome,
                grace_expiry_unix_nanos: ctx.grace_expiry_unix_nanos,
            };
            undo_t.insert(&forget_undo_key(scope, mem_bytes, *rel_bytes), &rec)?;
        }
    }

    for (rel_id, before) in to_tombstone {
        relation_tombstone(wtxn, rel_id, now_unix_nanos)?;
        summary.relations_tombstoned += 1;
        record_cascade_change(
            &mut summary.history_events,
            memory_id,
            [],
            HistoryChange::RelationTombstoned(before),
        );
    }

    Ok(summary)
}

fn relation_postings(
    row: &RelationMetadata,
    disambiguator: [u8; 16],
) -> impl Iterator<Item = EdgeKey> {
    let kind = EdgeKindRef::Typed(RelationTypeId::from(row.relation_type_id));
    let symmetric = row.is_symmetric();
    row.entity_endpoints()
        .into_iter()
        .flat_map(move |(from, to)| {
            let forward = EdgeKey {
                from: NodeRef::Entity(from),
                kind,
                to: NodeRef::Entity(to),
                disambiguator,
            };
            let mirror = (symmetric && from != to).then_some(EdgeKey {
                from: forward.to,
                to: forward.from,
                ..forward
            });
            std::iter::once(forward).chain(mirror)
        })
}

/// One deferred relation-cascade undo entry, collected while the sidecar
/// handle is held and drained into the undo log after it drops.
struct RelationUndo {
    rel_bytes: [u8; 16],
    prior_confidence: f32,
    prior_is_current: u8,
    outcome: u8,
}

// ---------------------------------------------------------------------------
// Revert — replay the undo log to reverse a soft FORGET cascade.
// ---------------------------------------------------------------------------

/// Per-revert aggregate summary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RevertSummary {
    pub history_events: CascadeHistory,
    /// Undo rows scanned for this memory.
    pub scanned: u64,
    /// Statement rows whose evidence + confidence were restored.
    pub statements_reverted: u64,
    /// Of those, statements whose `SourceMemoryForgotten` tombstone was
    /// cleared.
    pub statements_untombstoned: u64,
    /// Relation rows whose evidence was restored.
    pub relations_reverted: u64,
    /// Of those, relations whose FORGET-driven tombstone was cleared.
    pub relations_untombstoned: u64,
    /// Undo rows whose dependent row had vanished (nothing to restore) or
    /// whose `record_kind` was unrecognized.
    pub skipped: u64,
}

/// Errors from [`cascade_revert_forget`].
#[derive(thiserror::Error, Debug)]
pub enum CascadeRevertError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("statement op error: {0}")]
    Statement(#[from] StatementOpError),

    #[error("edge op error: {0}")]
    Edge(#[from] edge::EdgeOpError),
    #[error(transparent)]
    Relation(#[from] RelationOpError),
}

/// Reverse a soft FORGET cascade for `memory_id` in the caller-held scope by replaying its undo
/// log ([`FORGET_UNDO_LOG_TABLE`]).
///
/// For each journaled dependent row, in this one wtxn:
/// 1. Re-attach the dropped evidence entry (idempotent: skipped if the
///    row already cites the memory).
/// 2. Re-add the `STATEMENTS_BY_EVIDENCE` / `RELATION_BY_EVIDENCE`
///    reverse-index row.
/// 3. Recompute statement confidence by noisy-OR over the restored
///    evidence and re-key its predicate bucket. If restored citations carry
///    no per-entry confidence, keep the live confidence or recover it from
///    the undo record when the claim had no live evidence.
/// 4. Clear source-forget tombstones and re-index statements according to
///    their restored currency. A restored contestant rejoins its pending
///    contest, or becomes current when it is the sole live member.
///    Relations can return when they have not been superseded elsewhere.
/// 5. Delete the consumed undo row, so a second revert run over the same
///    memory is a structural no-op (idempotent crash-safe replay).
///
/// `batch_cap` bounds the undo rows consumed per call; a heavily-
/// referenced memory drains across successive worker cycles, and because
/// each consumed row is deleted in-txn, a re-run resumes cleanly.
pub fn cascade_revert_forget(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    now_unix_nanos: u64,
    batch_cap: usize,
) -> Result<RevertSummary, CascadeRevertError> {
    let mut summary = RevertSummary::default();
    if batch_cap == 0 {
        return Ok(summary);
    }
    let memory_bytes = memory_id.to_be_bytes();

    // Snapshot phase: collect this memory's undo rows, bounded by cap.
    let mut records: Vec<([u8; 16], ForgetUndoRecord)> = Vec::new();
    {
        let t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
        let (lo, hi) = forget_undo_memory_bounds(scope, memory_bytes);
        for entry in t.range(lo..=hi)? {
            let (k, v) = entry?;
            let (_, _, _, k_dep) = k.value();
            records.push((k_dep, v.value()));
            if records.len() >= batch_cap {
                break;
            }
        }
    }
    summary.scanned = records.len() as u64;

    for (dep_bytes, rec) in records {
        match rec.record_kind {
            undo_record_kind::STATEMENT => {
                revert_statement(wtxn, dep_bytes, &rec, now_unix_nanos, &mut summary)?;
            }
            undo_record_kind::RELATION => {
                revert_relation(wtxn, scope, memory_bytes, dep_bytes, &rec, &mut summary)?;
            }
            _ => {
                summary.skipped += 1;
            }
        }
        // Delete the consumed undo row in the same wtxn — makes a re-run
        // over the same memory a structural no-op.
        let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
        t.remove(&forget_undo_key(scope, memory_bytes, dep_bytes))?;
    }

    Ok(summary)
}

/// Restore one statement from an undo record. See
/// [`cascade_revert_forget`] for the step-by-step contract.
fn revert_statement(
    wtxn: &StatementWriteTransaction,
    dep_bytes: [u8; 16],
    rec: &ForgetUndoRecord,
    now_unix_nanos: u64,
    summary: &mut RevertSummary,
) -> Result<(), CascadeRevertError> {
    let row_opt = {
        let t = wtxn.open_statement_rows()?;
        let guard = t.get(&dep_bytes)?;
        guard.map(|g| g.value())
    };
    let Some(mut row) = row_opt else {
        // Dependent row gone (hard-reclaimed, or a later retract).
        // Nothing to restore.
        summary.skipped += 1;
        return Ok(());
    };
    let scope = row.scope();
    let was_tombstoned = row.is_tombstoned();
    let restoration = if was_tombstoned
        && row.tombstone_reason == stmt_tombstone_reason::SOURCE_MEMORY_FORGOTTEN
    {
        Some(restore::restored_currency(
            wtxn,
            &row,
            rec.prior_is_current != 0,
        )?)
    } else {
        None
    };

    // 1. Reconstruct the evidence list = current surviving evidence + the
    //    dropped entry (idempotent: skip the add if already present).
    let current_overflow = row.evidence_overflow_id_bytes.map(EvidenceOverflowId::from);
    let mut entries: Vec<EvidenceEntryRow> = if let Some(oid) = current_overflow {
        load_overflow_entries(wtxn, row.scope(), oid)?.unwrap_or_default()
    } else {
        row.evidence_inline.clone()
    };
    let had_no_evidence = entries.is_empty();
    // Restore once per `(source_group, memory_id)`: another credential's
    // citation of the same memory does not replace the dropped entry.
    let evidence_missing = !entries.iter().any(|e| {
        e.memory_id_bytes == rec.dropped_memory_id_bytes
            && e.source_group_id == rec.dropped_source_group_id
    });
    if evidence_missing {
        let entry = EvidenceEntryRow {
            memory_id_bytes: rec.dropped_memory_id_bytes,
            source_group_id: rec.dropped_source_group_id,
            confidence_milli: rec.dropped_confidence_milli,
            timestamp_unix_nanos: rec.dropped_timestamp_unix_nanos,
            extractor_id: rec.dropped_extractor_id,
        };
        record_cascade_change(
            &mut summary.history_events,
            MemoryId::from_be_bytes(rec.dropped_memory_id_bytes),
            entries
                .iter()
                .map(|entry| MemoryId::from_be_bytes(entry.memory_id_bytes)),
            HistoryChange::EvidenceReadded(HistoryEvidence::Statement {
                before: HistoryStatement::from_row(&row, &entries),
                evidence: entry.to_entry(),
            }),
        );
        entries.push(entry);
    }

    // 2. Restore the posting before applying the statement's readability change.
    wtxn.set_statement_evidence(&row, rec.dropped_memory_id_bytes, true)?;

    // 3. Recompute confidence over the restored evidence.
    let core_entries: Vec<EvidenceEntry> = entries.iter().map(EvidenceEntryRow::to_entry).collect();
    let old_conf = row.confidence;
    let unscored_confidence = if had_no_evidence {
        rec.prior_confidence
    } else {
        old_conf
    };
    let new_conf =
        rescore_restored_evidence(&row, &core_entries, unscored_confidence, now_unix_nanos);
    row.confidence = new_conf;

    // Store the evidence back onto the row — inline when it fits, else an
    // overflow row (reusing the current / prior overflow id, or a fresh
    // one).
    if entries.len() <= INLINE_EVIDENCE_CAP {
        row.evidence_inline = entries;
        row.evidence_overflow_id_bytes = None;
        if let Some(oid) = current_overflow {
            let mut ot = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            ot.remove(&evidence_overflow_key(scope, oid.to_bytes()))?;
        }
    } else {
        let oid = current_overflow
            .or_else(|| rec.prior_overflow_id_bytes.map(EvidenceOverflowId::from))
            .unwrap_or_else(EvidenceOverflowId::new);
        let overflow_row = EvidenceOverflow::from_entries(oid, &core_entries, now_unix_nanos);
        let mut ot = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
        ot.insert(&evidence_overflow_key(scope, oid.to_bytes()), &overflow_row)?;
        row.evidence_inline.clear();
        row.evidence_overflow_id_bytes = Some(oid.to_bytes());
    }

    // 4. Only source-forget tombstones are reversible through evidence restore.
    let untomb = restoration.is_some();
    let mut rejoined_contest = false;
    if let Some(restoration) = restoration {
        let currency = restoration.apply(&mut row);
        row.tombstoned = 0;
        row.tombstoned_at_unix_nanos = None;
        row.tombstone_reason = stmt_tombstone_reason::NOT_TOMBSTONED;
        if currency != brain_core::Currency::Superseded {
            row.record_invalidated_at_unix_nanos = None;
        }
        row.is_current = u8::from(currency == brain_core::Currency::Current);
        row.currency = crate::statement::currency_to_byte(currency);
        row.state_since_unix_nanos = now_unix_nanos;
        rejoined_contest = currency == brain_core::Currency::Contested;
    }

    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&dep_bytes, &row)?;
    }

    if untomb {
        // Re-activate the indexes `statement_tombstone` tore down.
        if row.is_current != 0 {
            flip_by_subject_to_current(
                wtxn,
                scope,
                row.subject_entity_bytes,
                row.kind,
                row.predicate_id,
                &dep_bytes,
            )?;
            add_to_predicate_index(
                wtxn,
                scope,
                row.predicate_id,
                row.kind,
                new_conf,
                &dep_bytes,
            )?;
        } else if rejoined_contest {
            settle_contest_after_withdrawal(wtxn, &row, now_unix_nanos)?;
        }
        if let Some(key) = occurred_index_key_of(&row) {
            wtxn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?
                .insert(key, ())?;
        }
        summary.statements_untombstoned += 1;
    } else if !was_tombstoned {
        // Row stayed live through the FORGET (evidence-dropped / kept-
        // stale): its predicate-bucket entry sits at the post-FORGET
        // confidence; move it to the restored confidence.
        rekey_predicate_index(
            wtxn,
            scope,
            row.predicate_id,
            row.kind,
            old_conf,
            new_conf,
            &dep_bytes,
        )?;
    }
    // else: tombstoned for a different reason — evidence restored, row left
    // tombstoned and out of the live indexes.

    summary.statements_reverted += 1;
    Ok(())
}

/// Restore evidence and the direction postings retired by a reversible forget.
fn revert_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_bytes: [u8; 16],
    dep_bytes: [u8; 16],
    rec: &ForgetUndoRecord,
    summary: &mut RevertSummary,
) -> Result<(), CascadeRevertError> {
    let meta_opt = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let guard = t.get(&dep_bytes)?;
        guard.map(|g| g.value())
    };
    let Some(mut meta) = meta_opt.filter(|row| row.scope() == scope) else {
        summary.skipped += 1;
        return Ok(());
    };

    let memory = MemoryId::from_be_bytes(memory_bytes);
    let id = RelationId::from(dep_bytes);
    let evidence_missing = !meta.evidence_inline.contains(&memory_bytes);
    let untomb = meta.is_tombstoned()
        && meta.superseded_by_bytes.is_none()
        && restore_relation_postings(wtxn, &meta, dep_bytes, rec)?;
    if evidence_missing || untomb {
        let before = relation_before_image(id, &meta)?;
        let recipients = || {
            meta.evidence_inline
                .iter()
                .copied()
                .map(MemoryId::from_be_bytes)
        };
        if evidence_missing {
            record_cascade_change(
                &mut summary.history_events,
                memory,
                recipients(),
                HistoryChange::EvidenceReadded(HistoryEvidence::Relation {
                    before,
                    evidence: memory,
                }),
            );
        }
        if untomb {
            record_cascade_change(
                &mut summary.history_events,
                memory,
                recipients(),
                HistoryChange::RelationUntombstoned(before),
            );
        }
    }
    if evidence_missing {
        meta.evidence_inline.push(memory_bytes);
    }

    // 2. Re-add the reverse-index row (idempotent).
    {
        let mut t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        t.insert(
            &(
                meta.namespace_id,
                meta.space_id_bytes,
                memory_bytes,
                dep_bytes,
            ),
            &(),
        )?;
    }

    if untomb {
        meta.tombstoned = 0;
        meta.tombstoned_at_unix_nanos = None;
        meta.is_current = rec.prior_is_current;
        summary.relations_untombstoned += 1;
    }

    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.put_graph_row(wtxn, &dep_bytes, &meta)?;
    }

    summary.relations_reverted += 1;
    Ok(())
}

fn restore_relation_postings(
    wtxn: &WriteTransaction,
    row: &RelationMetadata,
    relation_id: [u8; 16],
    undo: &ForgetUndoRecord,
) -> Result<bool, CascadeRevertError> {
    let mut postings = relation_postings(row, relation_id);
    let Some(forward) = postings.next() else {
        return Ok(false);
    };
    let mut edges = wtxn.open_table(EDGES_TABLE)?;
    // Restoring any earlier citation revives a relation retired by loss of its last
    // citation. Explicit tombstones keep their postings.
    if undo.outcome != undo_outcome::TOMBSTONED
        && (undo.prior_is_current == 0 || edges.get(forward.encode().as_slice())?.is_some())
    {
        return Ok(false);
    }
    let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    let data = EdgeData::new(
        1.0,
        origin::AUTO_DERIVED,
        derived_by::CLIENT,
        row.extracted_at_unix_nanos,
    );
    for key in std::iter::once(forward).chain(postings) {
        edge::link(
            &mut edges,
            &mut reverse,
            key.from,
            key.kind,
            key.to,
            relation_id,
            &data,
        )?;
    }
    Ok(true)
}

#[derive(thiserror::Error, Debug)]
pub enum EdgeCascadeError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("edge op error: {0}")]
    EdgeOp(#[from] crate::tables::edge::EdgeOpError),

    #[error(transparent)]
    ScopedEdge(#[from] edge::ScopedEdgeError),

    #[error("space records owner row is missing or malformed")]
    InvalidRecordsOwner,

    #[error("edge key decode error: {0}")]
    EdgeKey(#[from] crate::tables::edge::EdgeKeyError),

    #[error("relation op error: {0}")]
    Relation(#[from] RelationOpError),
}

#[cfg(all(test, not(miri)))]
mod edge_cascade_tests {
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::relation::ops::relation_create;
    use crate::relation::types::relation_type_intern;
    use crate::tables::edge::{
        self, derived_by, origin, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };
    use crate::tables::relation::RelationAttribution;
    use crate::MetadataDb;
    use brain_core::nodes::assertion::{Modality, Polarity};
    use brain_core::{Cardinality, EntityId, ExtractorId, RelationId, RelationTypeId};
    use brain_core::{Entity, EntityType, Relation};

    const NOW: u64 = 1_700_000_000_000_000_000;
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            test_scope().namespace_id,
        );
        (dir, db)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_cascade_owner_refuses() {
        use crate::db::SPACE_RECORDS_OWNER_TABLE;

        let (_dir, db) = open_db();
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("unrelated", [0u8; 0].as_slice())
            .unwrap();
        assert!(matches!(
            edge_cascade_records_identity(&wtxn),
            Err(EdgeCascadeError::InvalidRecordsOwner)
        ));

        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", [0; 63].as_slice())
            .unwrap();
        assert!(matches!(
            edge_cascade_records_identity(&wtxn),
            Err(EdgeCascadeError::InvalidRecordsOwner)
        ));
    }

    fn make_entity(db: &mut MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_type(db: &mut MetadataDb, name: &str) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let id = relation_type_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn seed_substrate_edge(db: &mut MetadataDb, from: MemoryId, to: MemoryId) {
        let wtxn = db.write_txn().unwrap();
        let mut out = wtxn.open_table(EDGES_TABLE).unwrap();
        let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        let data = EdgeData::new(0.5, origin::EXPLICIT, derived_by::CLIENT, NOW);
        edge::link(
            &mut out,
            &mut rev,
            NodeRef::Memory(from),
            EdgeKindRef::Builtin(brain_core::EdgeKind::Caused),
            NodeRef::Memory(to),
            edge::zero_disambiguator(),
            &data,
        )
        .unwrap();
        drop(out);
        drop(rev);
        wtxn.commit().unwrap();
    }

    #[test]
    fn cascade_unlinks_substrate_edges_anchored_at_forgotten_memory() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(1, 10, 1);
        let m_other = MemoryId::pack(1, 11, 1);
        // forgotten → other (m is source)
        seed_substrate_edge(&mut db, m, m_other);
        // other → forgotten (m is target)
        seed_substrate_edge(&mut db, m_other, m);

        let wtxn = db.write_txn().unwrap();
        let summary = cascade_forget_to_edges(&wtxn, test_scope(), m, NOW, None).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(summary.substrate_unlinked, 2);

        // Both edge rows + their reverse rows are gone.
        let rtxn = db.read_txn().unwrap();
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        let rev = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        // The two seeded forward rows are removed.
        assert_eq!(edges.iter().unwrap().count(), 0);
        // Both reverse rows are removed too.
        assert_eq!(rev.iter().unwrap().count(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_cascade() {
        use crate::tables::read_memory_counts;

        let (_dir, db) = open_db();
        let scope = test_scope();
        let memories: [MemoryId; 10] = std::array::from_fn(|i| MemoryId::pack(1, i as u64 + 10, 1));
        let [forgotten, peers @ ..] = memories;
        let identity = SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            scope.space_id_bytes.into(),
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let owner = [[1; 16], scope.space_id_bytes, [2; 16], [3; 16]].concat();
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        let writer = ScopedEdgeWriter::new(&wtxn, scope, identity).unwrap();
        let link = |from, kind, to| {
            writer
                .link(
                    NodeRef::Memory(from),
                    EdgeKindRef::Builtin(kind),
                    NodeRef::Memory(to),
                    edge::zero_disambiguator(),
                    &EdgeData::new(0.5, origin::EXPLICIT, derived_by::CLIENT, NOW),
                )
                .unwrap();
        };
        for peer in peers {
            link(forgotten, brain_core::EdgeKind::SimilarTo, peer);
        }
        link(peers[0], brain_core::EdgeKind::Caused, peers[1]);
        wtxn.commit().unwrap();

        let counts = |db: &MetadataDb, memory| {
            let txn = db.read_txn().unwrap();
            let row = read_memory_counts(&txn, scope, identity, identity, memory).unwrap();
            (row.links_in(), row.links_out())
        };
        assert_eq!(counts(&db, forgotten), (9, 9));
        assert_eq!(counts(&db, peers[0]), (1, 2));
        assert_eq!(counts(&db, peers[1]), (2, 1));

        // The mirror is already gone when the cascade reaches its second key.
        // A retry also finds no incident links.
        for expected_unlinked in [9, 0] {
            let wtxn = db.write_txn().unwrap();
            let summary = cascade_forget_to_edges(&wtxn, scope, forgotten, NOW, None).unwrap();
            assert_eq!(summary.substrate_unlinked, expected_unlinked);
            wtxn.commit().unwrap();

            assert_eq!(counts(&db, forgotten), (0, 0));
            assert_eq!(counts(&db, peers[0]), (0, 1));
            assert_eq!(counts(&db, peers[1]), (1, 0));
            for peer in &peers[2..] {
                assert_eq!(counts(&db, *peer), (0, 0));
            }
        }
    }

    #[test]
    fn cascade_tombstones_relation_when_memory_is_sole_evidence() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-sole");
        let b = make_entity(&mut db, "b-sole");
        let t = intern_type(&mut db, "knows_sole");
        let mem = MemoryId::pack(1, 20, 1);

        let mut r = Relation::new_root(
            RelationId::new(),
            t,
            a,
            b,
            0.8,
            vec![mem],
            ExtractorId::from(0),
            NOW,
            false,
        );
        // Defensive: writer normally enforces is_symmetric from the
        // relation type; this is a manual seed.
        r.is_symmetric = false;
        let rid = r.id;

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        let summary = cascade_forget_to_edges(&wtxn, test_scope(), mem, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(summary.relations_tombstoned, 1);
        assert_eq!(summary.relations_evidence_dropped, 0);

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let meta = sidecar.get(&rid.to_bytes()).unwrap().unwrap().value();
        assert_eq!(meta.tombstoned, 1);
        assert_eq!(meta.is_current, 0);
    }

    #[test]
    fn cascade_drops_evidence_entry_when_relation_has_other_evidence() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-multi");
        let b = make_entity(&mut db, "b-multi");
        let t = intern_type(&mut db, "knows_multi");
        let m1 = MemoryId::pack(1, 30, 1);
        let m2 = MemoryId::pack(1, 31, 1);

        let mut r = Relation::new_root(
            RelationId::new(),
            t,
            a,
            b,
            0.8,
            vec![m1, m2],
            ExtractorId::from(0),
            NOW,
            false,
        );
        r.is_symmetric = false;
        let rid = r.id;

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Forget m1 only.
        let wtxn = db.write_txn().unwrap();
        let summary = cascade_forget_to_edges(&wtxn, test_scope(), m1, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(summary.relations_tombstoned, 0);
        assert_eq!(summary.relations_evidence_dropped, 1);

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let meta = sidecar.get(&rid.to_bytes()).unwrap().unwrap().value();
        // Relation kept; m2 still in evidence; m1 dropped.
        assert_eq!(meta.is_current, 1);
        assert_eq!(meta.tombstoned, 0);
        assert_eq!(meta.evidence_inline.len(), 1);
        assert_eq!(meta.evidence_inline[0], m2.to_be_bytes());

        let by_ev = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        let sc = test_scope();
        // m1 row dropped; m2 row stays.
        assert!(by_ev
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                m1.to_be_bytes(),
                rid.to_bytes()
            ))
            .unwrap()
            .is_none());
        assert!(by_ev
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                m2.to_be_bytes(),
                rid.to_bytes()
            ))
            .unwrap()
            .is_some());
    }

    #[test]
    fn cascade_retires_both_direction_postings_with_the_relation() {
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-keep");
        let b = make_entity(&mut db, "b-keep");
        let t = intern_type(&mut db, "knows_keep");
        let mem = MemoryId::pack(1, 40, 1);

        let r = Relation::new_root(
            RelationId::new(),
            t,
            a,
            b,
            0.8,
            vec![mem],
            ExtractorId::from(0),
            NOW,
            false,
        );

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        cascade_forget_to_edges(&wtxn, test_scope(), mem, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let kind = Some(EdgeKindRef::Typed(t));
        assert!(edge::walk_outgoing(&rtxn, NodeRef::Entity(a), kind)
            .unwrap()
            .is_empty());
        assert!(edge::walk_incoming(&rtxn, NodeRef::Entity(b), kind)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn revert_restores_relation_evidence_and_untombstones() {
        // Soft-FORGET a relation's sole evidence → tombstoned + undo
        // journaled; revert re-attaches the evidence, re-adds the
        // reverse-index row, and clears the tombstone.
        let (_dir, mut db) = open_db();
        let a = make_entity(&mut db, "a-rev");
        let b = make_entity(&mut db, "b-rev");
        let t = intern_type(&mut db, "knows_rev");
        let mem = MemoryId::pack(1, 60, 1);

        let r = Relation {
            polarity: Polarity::Denied,
            modality: Modality::Actual,
            ..Relation::new_root(
                RelationId::new(),
                t,
                a,
                b,
                0.8,
                vec![mem],
                ExtractorId::from(0),
                NOW,
                false,
            )
        };
        let rid = r.id;

        let wtxn = db.write_txn().unwrap();
        relation_create(
            &wtxn,
            test_scope(),
            &RelationAttribution::Unattributed,
            brain_core::SessionId::NONE,
            &r,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Soft FORGET (undo journaled).
        let wtxn = db.write_txn().unwrap();
        let summary = cascade_forget_to_edges(
            &wtxn,
            test_scope(),
            mem,
            NOW + 1,
            Some(UndoWriteCtx {
                grace_expiry_unix_nanos: NOW + 3_600_000_000_000,
            }),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.relations_tombstoned, 1);

        // Revert.
        let wtxn = db.statement_write_txn().unwrap();
        let rsummary = cascade_revert_forget(&wtxn, test_scope(), mem, NOW + 2, 256).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(rsummary.relations_reverted, 1);
        assert_eq!(rsummary.relations_untombstoned, 1);

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let meta = sidecar.get(&rid.to_bytes()).unwrap().unwrap().value();
        assert_eq!(meta.tombstoned, 0);
        assert_eq!(meta.is_current, 1);
        assert_eq!(meta.evidence_inline, vec![mem.to_be_bytes()]);
        assert_eq!(meta.polarity(), Polarity::Denied);
        assert_eq!(meta.modality(), Modality::Actual);
        let kind = Some(EdgeKindRef::Typed(t));
        let outgoing = edge::walk_outgoing(&rtxn, NodeRef::Entity(a), kind).unwrap();
        let incoming = edge::walk_incoming(&rtxn, NodeRef::Entity(b), kind).unwrap();
        assert!(
            matches!(outgoing.as_slice(), [(_, NodeRef::Entity(to), id, _)] if (*to, *id) == (b, rid.to_bytes()))
        );
        assert!(
            matches!(incoming.as_slice(), [(_, NodeRef::Entity(from), id, _)] if (*from, *id) == (a, rid.to_bytes()))
        );
        // Reverse-index row restored.
        let by_ev = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        let sc = test_scope();
        assert!(by_ev
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                mem.to_be_bytes(),
                rid.to_bytes()
            ))
            .unwrap()
            .is_some());
    }
}

#[cfg(all(test, not(miri)))]
pub mod statement_cascade_overflow_tests {
    use super::*;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::evidence::{pack_evidence_ids, read_evidence_ids};
    use crate::statement::statement_create;
    use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use crate::tables::statement::{
        OpenStatementRows, StatementMetadata, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
    };
    use crate::MetadataDb;
    use brain_core::{
        Entity, EntityType, EvidenceRef, ExtractorId, PredicateId, SessionId, Statement,
        StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason,
    };

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            test_scope().namespace_id,
        );
        (dir, db)
    }

    fn make_subject(db: &mut MetadataDb, name: &str) -> brain_core::EntityId {
        let id = brain_core::EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_pred(db: &mut MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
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

    fn pack_ids_for_test(db: &mut MetadataDb, ids: Vec<MemoryId>) -> EvidenceRef {
        let wtxn = db.write_txn().unwrap();
        let scope = test_scope();
        for memory in &ids {
            let row = MemoryMetadata::new_active(
                *memory,
                scope.namespace(),
                scope.space(),
                SessionId::NONE,
                memory.slot(),
                memory.version(),
                None,
                brain_core::TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                NOW,
            );
            {
                let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
                memories.insert(&memory.to_be_bytes(), &row).unwrap();
            }
            memory_scope_index_put(
                &wtxn,
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
            )
            .unwrap();
        }
        let r = pack_evidence_ids(
            &wtxn,
            test_scope(),
            ids,
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            NOW,
            ExtractorId::from(0),
        )
        .unwrap();
        wtxn.commit().unwrap();
        r
    }

    fn make_statement(
        db: &mut MetadataDb,
        subject: brain_core::EntityId,
        predicate: PredicateId,
        evidence: EvidenceRef,
    ) -> StatementId {
        let id = StatementId::new();
        let s = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("placeholder".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            NOW,
            1,
        );
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &s, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn ids(n: usize) -> Vec<MemoryId> {
        (0..n)
            .map(|i| MemoryId::pack((i as u16 + 1).into(), SessionId::NONE.into(), 0))
            .collect()
    }

    pub fn statement_row(db: &MetadataDb, id: StatementId) -> StatementMetadata {
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        let guard = t.get(&id.to_bytes()).unwrap().unwrap();
        guard.value()
    }

    fn records_identity(db: &MetadataDb) -> brain_storage::SpaceIdentity {
        use crate::db::SPACE_RECORDS_OWNER_TABLE;
        use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
        let scope = test_scope();
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([2; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(identity.namespace().as_bytes());
        owner[16..32].copy_from_slice(&scope.space_id_bytes);
        owner[32..48].copy_from_slice(identity.generation().as_bytes());
        let txn = db.write_txn().unwrap();
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();
        txn.commit().unwrap();
        identity
    }

    pub fn count_fixture(
        n: usize,
    ) -> (
        tempfile::TempDir,
        MetadataDb,
        brain_storage::SpaceIdentity,
        Vec<MemoryId>,
        StatementId,
    ) {
        let (_dir, mut db) = open_db();
        let subject = make_subject(&mut db, "count-subject");
        let predicate = intern_pred(&mut db, "count_predicate");
        let identity = records_identity(&db);
        let memories = ids(12);
        let evidence = pack_ids_for_test(&mut db, memories[..n].to_vec());
        if n < memories.len() {
            pack_ids_for_test(&mut db, memories[n..].to_vec());
        }
        let id = make_statement(&mut db, subject, predicate, EvidenceRef::default());
        let mut incoming =
            crate::tables::statement::statement_from_metadata(&statement_row(&db, id)).unwrap();
        incoming.id = StatementId::new();
        incoming.chain_root = incoming.id;
        incoming.evidence = evidence;
        let txn = db.statement_write_txn().unwrap();
        assert_eq!(
            statement_create(&txn, test_scope(), SessionId::NONE, &incoming, NOW).unwrap(),
            id,
        );
        txn.commit().unwrap();
        (_dir, db, identity, memories, id)
    }

    pub fn assert_statement_counts(
        db: &MetadataDb,
        identity: brain_storage::SpaceIdentity,
        memories: &[MemoryId],
        expected: impl Fn(usize) -> u64,
    ) {
        use crate::tables::{read_memory_counts, recount_memory_counts};
        let txn = db.read_txn().unwrap();
        for (index, &memory) in memories.iter().enumerate() {
            let stored =
                read_memory_counts(&txn, test_scope(), identity, identity, memory).unwrap();
            let recount = recount_memory_counts(&txn, test_scope(), memory).unwrap();
            assert_eq!(
                stored.statements(),
                recount.statements(),
                "memory {memory:?}"
            );
            assert_eq!(stored.statements(), expected(index), "memory {memory:?}");
        }
    }

    #[test]
    fn memories_count_statements_add() {
        let (_dir, db, identity, memories, _) = count_fixture(2);
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));
    }

    #[test]
    fn memories_count_statements_row_before_postings() {
        let (_dir, db, identity, memories, id) = count_fixture(2);
        let mut row = statement_row(&db, id);
        let txn = db.statement_write_txn().unwrap();
        for memory in &memories[..2] {
            txn.set_statement_evidence(&row, memory.to_be_bytes(), false)
                .unwrap();
        }
        txn.open_statement_rows_mut()
            .unwrap()
            .remove_graph_row(&id.to_bytes())
            .unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 0);

        let txn = db.statement_write_txn().unwrap();
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&id.to_bytes(), &row)
            .unwrap();
        for memory in &memories[..2] {
            txn.set_statement_evidence(&row, memory.to_be_bytes(), true)
                .unwrap();
        }
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));

        let txn = db.statement_write_txn().unwrap();
        txn.set_statement_evidence(&row, memories[1].to_be_bytes(), false)
            .unwrap();
        row.tombstoned = 1;
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&id.to_bytes(), &row)
            .unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 0);

        let txn = db.statement_write_txn().unwrap();
        row.tombstoned = 0;
        txn.open_statement_rows_mut()
            .unwrap()
            .put_graph_row(&id.to_bytes(), &row)
            .unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i == 0));
    }

    /// A memory's inspected statements are the same set its anatomy count
    /// covers: displaced claims (superseded, contested, stale, unsupported)
    /// are listed with their state, withdrawn claims are not.
    #[test]
    fn inspected_statements_match_the_memory_count_in_every_lifecycle_state() {
        use crate::statement::evidence::read_memory_statements_page;
        use crate::statement::resolve::currency_byte;
        use crate::tables::read_memory_counts;

        let (_dir, db, identity, memories, current) = count_fixture(2);
        let memory = memories[0];
        let base = statement_row(&db, current);
        let recorded_at = base.extracted_at_unix_nanos;
        let variant = |currency: u8, tombstoned: u8, invalidated: Option<u64>| {
            let mut row = base.clone();
            row.statement_id_bytes = StatementId::new().to_bytes();
            row.currency = currency;
            row.tombstoned = tombstoned;
            row.record_invalidated_at_unix_nanos = invalidated;
            row
        };
        let displaced_at = Some(recorded_at + 1);
        let mut superseded = variant(currency_byte::SUPERSEDED, 0, displaced_at);
        superseded.superseded_by_bytes = Some(current.to_bytes());
        let listed = [
            superseded,
            variant(currency_byte::CONTESTED, 0, displaced_at),
            variant(currency_byte::STALE, 0, None),
            variant(currency_byte::UNSUPPORTED, 0, None),
        ];
        let withdrawn = [
            variant(currency_byte::RETRACTED, 0, displaced_at),
            variant(currency_byte::VOIDED, 0, displaced_at),
            variant(currency_byte::CURRENT, 1, None),
        ];
        let txn = db.statement_write_txn().unwrap();
        for row in listed.iter().chain(&withdrawn) {
            txn.open_statement_rows_mut()
                .unwrap()
                .put_graph_row(&row.statement_id_bytes, row)
                .unwrap();
            txn.set_statement_evidence(row, memory.to_be_bytes(), true)
                .unwrap();
        }
        txn.commit().unwrap();

        let txn = db.read_txn().unwrap();
        let counted = read_memory_counts(&txn, test_scope(), identity, identity, memory)
            .unwrap()
            .statements();
        let (rows, total) =
            read_memory_statements_page(&txn, test_scope(), memory, u64::MAX, 200).unwrap();
        assert_eq!(total, 1 + listed.len() as u64);
        assert_eq!(total, counted, "inspect total equals the list count");
        let ids: std::collections::HashSet<_> = rows.iter().map(|row| row.id.to_bytes()).collect();
        assert!(ids.contains(&current.to_bytes()));
        for row in &listed {
            assert!(
                ids.contains(&row.statement_id_bytes),
                "displaced claim listed"
            );
        }
        for row in &withdrawn {
            assert!(
                !ids.contains(&row.statement_id_bytes),
                "withdrawn claim hidden"
            );
        }

        let (page, paged_total) =
            read_memory_statements_page(&txn, test_scope(), memory, u64::MAX, 2).unwrap();
        assert_eq!((page.len(), paged_total), (2, total));
        let (before, none) =
            read_memory_statements_page(&txn, test_scope(), memory, recorded_at - 1, 200).unwrap();
        assert!(before.is_empty());
        assert_eq!(none, 0, "nothing was recorded before the extraction");
    }

    #[test]
    fn memories_count_statements_remove() {
        use crate::tables::{read_memory_counts, recount_memory_counts, MemoryCountError};

        let (_dir, db, identity, memories, id) = count_fixture(2);
        let mut row = statement_row(&db, id);
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));
        let txn = db.statement_write_txn().unwrap();
        txn.open_statement_rows_mut()
            .unwrap()
            .remove_graph_row(&id.to_bytes())
            .unwrap();
        txn.commit().unwrap();
        {
            let txn = db.read_txn().unwrap();
            for &memory in &memories[..2] {
                let recount = recount_memory_counts(&txn, test_scope(), memory);
                assert!(
                    matches!(
                        recount,
                        Err(MemoryCountError::DanglingEvidence {
                            kind: "statement",
                            ..
                        })
                    ),
                    "memory {memory:?}: {recount:?}"
                );
                let stored =
                    read_memory_counts(&txn, test_scope(), identity, identity, memory).unwrap();
                assert_eq!(stored.statements(), 0, "memory {memory:?}");
            }
        }

        let txn = db.statement_write_txn().unwrap();
        row.tombstoned = 1;
        for memory in &memories[..2] {
            txn.set_statement_evidence(&row, memory.to_be_bytes(), false)
                .unwrap();
        }
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 0);
    }

    #[test]
    fn memories_count_statements_supersede() {
        let (_dir, db, identity, memories, id) = count_fixture(2);
        let mut replacement =
            crate::tables::statement::statement_from_metadata(&statement_row(&db, id)).unwrap();
        replacement.id = StatementId::new();
        replacement.evidence = EvidenceRef::default();
        let txn = db.statement_write_txn().unwrap();
        crate::statement::statement_supersede(
            &txn,
            test_scope(),
            SessionId::NONE,
            id,
            &replacement,
            NOW + 1,
        )
        .unwrap();
        txn.commit().unwrap();
        assert!(!statement_row(&db, id).is_current());
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));
    }

    #[test]
    fn memories_count_statements_retract() {
        let (_dir, db, identity, memories, id) = count_fixture(2);
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));
        let txn = db.statement_write_txn().unwrap();
        crate::statement::statement_retract(&txn, id, TombstoneReason::Retract, NOW + 1).unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 0);
    }

    #[test]
    fn memories_count_statements_evidence_overflow() {
        let (_dir, db, identity, memories, id) = count_fixture(12);
        let overflow = statement_row(&db, id).evidence_overflow_id_bytes.unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 1);
        let txn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&txn, memories[3], 100, NOW + 1, None).unwrap();
        assert_eq!(
            txn.open_statement_rows()
                .unwrap()
                .get(id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .evidence_overflow_id_bytes,
            Some(overflow),
        );
        crate::statement::statement_retract(&txn, id, TombstoneReason::Retract, NOW + 2).unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |_| 0);
    }

    #[test]
    fn memories_count_statements_cascade() {
        let (_dir, db, identity, memories, id) = count_fixture(1);
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i == 0));
        let txn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&txn, memories[0], 100, NOW + 1, soft_undo()).unwrap();
        txn.commit().unwrap();
        assert!(statement_row(&db, id).is_tombstoned());
        assert_statement_counts(&db, identity, &memories, |_| 0);

        let txn = db.statement_write_txn().unwrap();
        cascade_revert_forget(&txn, test_scope(), memories[0], NOW + 2, 256).unwrap();
        txn.commit().unwrap();
        assert!(statement_row(&db, id).is_readable());
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i == 0));
    }

    #[test]
    fn memories_count_statements_cascade_kept() {
        let (_dir, db, identity, memories, id) = count_fixture(2);
        let txn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&txn, memories[0], 100, NOW + 1, soft_undo()).unwrap();
        txn.commit().unwrap();
        assert_eq!(summary.evidence_dropped.len(), 1);
        assert!(statement_row(&db, id).is_readable());
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i == 1));

        let txn = db.statement_write_txn().unwrap();
        cascade_revert_forget(&txn, test_scope(), memories[0], NOW + 2, 256).unwrap();
        txn.commit().unwrap();
        assert!(statement_row(&db, id).is_readable());
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 2));
    }

    #[test]
    fn cascade_drops_forgotten_memory_from_overflow_and_collapses_back_inline() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada");
        let pred = intern_pred(&mut db, "knows_collapse");

        // 9 evidence ids — guaranteed overflow.
        let memory_ids = ids(9);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        assert!(matches!(ev, EvidenceRef::Overflow(_)));
        let stmt = make_statement(&mut db, subj, pred, ev);

        // Forget the first memory — leaves 8 surviving, fits inline.
        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.evidence_dropped.len(), 1);
        assert_eq!(summary.tombstoned_statement_ids.len(), 0);

        let row = statement_row(&db, stmt);
        assert_eq!(row.evidence_inline.len(), 8);
        assert!(row.evidence_overflow_id_bytes.is_none());
    }

    #[test]
    fn cascade_drops_forgotten_memory_keeping_overflow_form() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-keep");
        let pred = intern_pred(&mut db, "knows_keep");

        // 12 ids — stays overflow after forgetting one (11 > 8).
        let memory_ids = ids(12);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);

        let wtxn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&wtxn, memory_ids[3], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();

        let row = statement_row(&db, stmt);
        assert!(row.evidence_overflow_id_bytes.is_some());
        assert!(row.evidence_inline.is_empty());

        // The overflow row now holds 11 ids.
        let oid = EvidenceOverflowId::from(row.evidence_overflow_id_bytes.unwrap());
        let reference = EvidenceRef::Overflow(oid);
        let rtxn = db.read_txn().unwrap();
        let back = read_evidence_ids(&rtxn, test_scope(), &reference).unwrap();
        assert_eq!(back.len(), 11);
        assert!(!back.contains(&memory_ids[3]));
    }

    #[test]
    fn cascade_tombstones_statement_and_reclaims_overflow_when_evidence_empty() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-tomb");
        let pred = intern_pred(&mut db, "knows_tomb");

        // 9 ids — overflow. After forgetting all but one, then forgetting
        // the last, the row should tombstone + reclaim.
        let memory_ids = ids(9);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);

        // Forget all 9 in sequence; the last call should tombstone.
        for mid in &memory_ids {
            let wtxn = db.statement_write_txn().unwrap();
            cascade_forget_to_statements(&wtxn, *mid, 100, NOW + 1, None).unwrap();
            wtxn.commit().unwrap();
        }

        let row = statement_row(&db, stmt);
        assert!(row.is_tombstoned());
        assert!(row.evidence_inline.is_empty());
        assert!(row.evidence_overflow_id_bytes.is_none());

        // The overflow row is reclaimed.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
        assert_eq!(t.iter().unwrap().count(), 0);
    }

    /// A `FORGET` of the last memory that evidenced a claim leaves it in an
    /// **evidence** state, which a read can tell from a retraction: the claim
    /// was not withdrawn by anyone naming it, it lost its grounds (**I7**).
    /// Stamping `Retracted` here conflates the two, and conflating them is
    /// what let a generated claim keep answering after a `FORGET`.
    #[test]
    fn a_forgotten_source_leaves_its_claim_unsupported_not_retracted() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-unsupported");
        let pred = intern_pred(&mut db, "knows_unsupported");

        let memory_ids = ids(1);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);

        let other_pred = intern_pred(&mut db, "knows_retracted");
        let other_ev = pack_ids_for_test(&mut db, ids(3)[2..].to_vec());
        let retracted = make_statement(&mut db, subj, other_pred, other_ev);
        {
            let wtxn = db.statement_write_txn().unwrap();
            crate::statement::statement_retract(
                &wtxn,
                retracted,
                TombstoneReason::UserRequest,
                NOW + 1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let wtxn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 2, None).unwrap();
        wtxn.commit().unwrap();

        let row = statement_row(&db, stmt);
        let state = crate::statement::resolve::currency_from_byte(row.currency).unwrap();
        assert_eq!(
            state,
            brain_core::Currency::Unsupported,
            "a claim whose evidence is all gone is unsupported, not withdrawn"
        );
        assert!(state.is_evidence_state());
        assert_eq!(row.state_since_unix_nanos, NOW + 2);

        let withdrawn = statement_row(&db, retracted);
        let withdrawn_state =
            crate::statement::resolve::currency_from_byte(withdrawn.currency).unwrap();
        assert_eq!(withdrawn_state, brain_core::Currency::Retracted);
        assert!(
            !withdrawn_state.is_evidence_state(),
            "the two states must stay distinguishable: both rows are tombstoned"
        );
        assert!(row.is_tombstoned() && withdrawn.is_tombstoned());
    }

    #[test]
    fn restore_returns_an_unsupported_displaced_claim_to_superseded() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-precedence");
        let pred = intern_pred(&mut db, "knows_precedence");

        let memory_ids = ids(1);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);
        {
            // Displace it the way the write path does, so the state under
            // test is one the substrate actually wrote.
            let replacement = Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(subj),
                pred,
                StatementObject::Value(StatementValue::Text("replacement".into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Observed,
                brain_core::WriterChannel::first_party(1),
                0.9,
                pack_ids_for_test(&mut db, ids(3)[1..].to_vec()),
                ExtractorId::from(0),
                NOW,
                1,
            );
            let wtxn = db.statement_write_txn().unwrap();
            crate::statement::statement_supersede(
                &wtxn,
                test_scope(),
                SessionId::NONE,
                stmt,
                &replacement,
                NOW + 1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let wtxn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 2, soft_undo()).unwrap();
        wtxn.commit().unwrap();

        let row = statement_row(&db, stmt);
        assert_eq!(
            crate::statement::currency_from_byte(row.currency).unwrap(),
            brain_core::Currency::Unsupported,
        );
        assert_eq!(row.state_since_unix_nanos, NOW + 2);
        assert!(row.is_tombstoned());
        let superseded_by = row.superseded_by_bytes.expect("superseding claim");

        let wtxn = db.statement_write_txn().unwrap();
        cascade_revert_forget(&wtxn, test_scope(), memory_ids[0], NOW + 3, 100).unwrap();
        wtxn.commit().unwrap();

        let row = statement_row(&db, stmt);
        assert_eq!(
            crate::statement::currency_from_byte(row.currency).unwrap(),
            brain_core::Currency::Superseded,
        );
        assert_eq!(row.state_since_unix_nanos, NOW + 3);
        assert_eq!(row.superseded_by_bytes, Some(superseded_by));
        assert_eq!(row.is_current, 0);
        assert!(!row.is_tombstoned());
    }

    fn evidence_row_present(db: &MetadataDb, mem: MemoryId, stmt: StatementId) -> bool {
        let sc = test_scope();
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        let hit = t
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                mem.to_be_bytes(),
                stmt.to_bytes(),
            ))
            .unwrap();
        hit.is_some()
    }

    #[test]
    fn cascade_strips_evidence_row_when_statement_kept() {
        // Regression: the STATEMENTS_BY_EVIDENCE reverse index must lose
        // the (forgotten_memory, statement) row the instant FORGET
        // commits — mirroring RELATION_BY_EVIDENCE — so graph enrichment
        // stops counting the statement as sourced-by the forgotten
        // memory during the tombstone-grace window.
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-strip-kept");
        let pred = intern_pred(&mut db, "knows_strip_kept");

        // Two inline evidence ids; forget one → statement survives.
        let memory_ids = ids(2);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        assert!(matches!(ev, EvidenceRef::Inline(_)));
        let stmt = make_statement(&mut db, subj, pred, ev);

        // Both reverse-index rows present before the cascade.
        assert!(evidence_row_present(&db, memory_ids[0], stmt));
        assert!(evidence_row_present(&db, memory_ids[1], stmt));

        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.evidence_dropped.len(), 1);
        assert_eq!(summary.tombstoned_statement_ids.len(), 0);

        // Forgotten memory's row is gone; the survivor's row stays.
        assert!(!evidence_row_present(&db, memory_ids[0], stmt));
        assert!(evidence_row_present(&db, memory_ids[1], stmt));
    }

    #[test]
    fn cascade_strips_evidence_row_when_statement_tombstoned() {
        // Sole-evidence case: the statement tombstones, and its lone
        // reverse-index row must also be removed.
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-strip-tomb");
        let pred = intern_pred(&mut db, "knows_strip_tomb");

        let memory_ids = ids(1);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);
        assert!(evidence_row_present(&db, memory_ids[0], stmt));

        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.tombstoned_statement_ids.len(), 1);

        assert!(!evidence_row_present(&db, memory_ids[0], stmt));
    }

    #[test]
    fn cascade_strips_evidence_row_from_overflow_form() {
        // Overflow-backed evidence: forgetting one id must still strip
        // that id's reverse-index row while the survivors remain.
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-strip-over");
        let pred = intern_pred(&mut db, "knows_strip_over");

        let memory_ids = ids(9);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        assert!(matches!(ev, EvidenceRef::Overflow(_)));
        let stmt = make_statement(&mut db, subj, pred, ev);
        for mid in &memory_ids {
            assert!(evidence_row_present(&db, *mid, stmt));
        }

        let wtxn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&wtxn, memory_ids[4], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();

        assert!(!evidence_row_present(&db, memory_ids[4], stmt));
        for (i, mid) in memory_ids.iter().enumerate() {
            if i != 4 {
                assert!(evidence_row_present(&db, *mid, stmt));
            }
        }
    }

    #[test]
    fn cascade_recomputes_confidence_over_overflow_evidence() {
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-conf");
        let pred = intern_pred(&mut db, "knows_conf");

        // 50 ids — overflow. Recompute is observable: the per-entry
        // confidence_milli (0 from pack_evidence_ids — actually 900 since
        // we pass 0.9 → milli) yields a noisy-OR aggregate the cascade
        // can re-derive after dropping one.
        let memory_ids = ids(50);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);
        let before = statement_row(&db, stmt).confidence;

        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&wtxn, memory_ids[7], 100, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.evidence_dropped.len(), 1);

        let after_row = statement_row(&db, stmt);
        let after = after_row.confidence;
        // 49 surviving entries still aggregate well above the floor.
        assert!(after > 0.0);
        // Confidence either stays equal or shrinks — never grows when an
        // entry is removed.
        assert!(after <= before + 1e-6);
        assert!(after_row.evidence_overflow_id_bytes.is_some());

        // Cross-check the overflow row holds 49 ids.
        let oid = EvidenceOverflowId::from(after_row.evidence_overflow_id_bytes.unwrap());
        let rtxn = db.read_txn().unwrap();
        let back = read_evidence_ids(&rtxn, test_scope(), &EvidenceRef::Overflow(oid)).unwrap();
        assert_eq!(back.len(), 49);
    }

    fn soft_undo() -> Option<UndoWriteCtx> {
        Some(UndoWriteCtx {
            grace_expiry_unix_nanos: NOW + 3_600_000_000_000,
        })
    }

    #[test]
    fn revert_re_adds_evidence_row_and_recomputes_confidence() {
        // Two-evidence statement, soft-FORGET one → evidence dropped (row
        // kept). Revert re-attaches it and recomputes confidence back up.
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-rev-drop");
        let pred = intern_pred(&mut db, "knows_rev_drop");
        let memory_ids = ids(2);
        let ev = pack_ids_for_test(&mut db, memory_ids.clone());
        let stmt = make_statement(&mut db, subj, pred, ev);

        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            cascade_forget_to_statements(&wtxn, memory_ids[0], 100, NOW + 1, soft_undo()).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.evidence_dropped.len(), 1);
        assert!(!evidence_row_present(&db, memory_ids[0], stmt));
        assert_eq!(statement_row(&db, stmt).evidence_inline.len(), 1);

        let wtxn = db.statement_write_txn().unwrap();
        let rsummary =
            cascade_revert_forget(&wtxn, test_scope(), memory_ids[0], NOW + 2, 256).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(rsummary.statements_reverted, 1);
        assert_eq!(rsummary.statements_untombstoned, 0);

        let row = statement_row(&db, stmt);
        assert_eq!(row.evidence_inline.len(), 2);
        assert!(!row.is_tombstoned());
        assert!(evidence_row_present(&db, memory_ids[0], stmt));
    }

    #[test]
    fn revert_guard_leaves_row_tombstoned_for_other_reason() {
        // A row whose current tombstone reason is NOT SourceMemoryForgotten
        // must never be un-tombstoned, even when an undo record with
        // outcome=Tombstoned exists for it.
        let (_dir, mut db) = open_db();
        let subj = make_subject(&mut db, "ada-guard");
        let pred = intern_pred(&mut db, "knows_guard");
        let m = ids(1)[0];
        let ev = pack_ids_for_test(&mut db, vec![m]);
        let stmt = make_statement(&mut db, subj, pred, ev);

        // Soft FORGET tombstones it with SourceMemoryForgotten + undo.
        let wtxn = db.statement_write_txn().unwrap();
        cascade_forget_to_statements(&wtxn, m, 100, NOW + 1, soft_undo()).unwrap();
        wtxn.commit().unwrap();

        // Rewrite the reason to UserRequest — simulating a row the operator
        // deleted for a different reason after the FORGET.
        {
            let wtxn = db.statement_write_txn().unwrap();
            {
                let mut t = wtxn.open_statement_rows_mut().unwrap();
                let mut row = t.get(stmt.to_bytes()).unwrap().unwrap().value();
                row.tombstone_reason = stmt_tombstone_reason::USER_REQUEST;
                t.put_graph_row(&stmt.to_bytes(), &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let wtxn = db.statement_write_txn().unwrap();
        let rsummary = cascade_revert_forget(&wtxn, test_scope(), m, NOW + 2, 256).unwrap();
        wtxn.commit().unwrap();
        // Evidence restored, but the tombstone is respected.
        assert_eq!(rsummary.statements_reverted, 1);
        assert_eq!(rsummary.statements_untombstoned, 0);
        let row = statement_row(&db, stmt);
        assert!(row.is_tombstoned());
        assert_eq!(row.tombstone_reason, stmt_tombstone_reason::USER_REQUEST);
    }

    #[test]
    fn revert_partial_batch_then_replay_completes() {
        // Crash-safety: a bounded batch reverts some rows and deletes their
        // undo entries; a re-run resumes from the survivors and finishes.
        let (_dir, mut db) = open_db();
        let pred = intern_pred(&mut db, "knows_partial");
        let m = ids(1)[0];
        // Three statements, distinct subjects, all citing the same memory.
        let s1 = {
            let subj = make_subject(&mut db, "p-a");
            let ev = pack_ids_for_test(&mut db, vec![m]);
            make_statement(&mut db, subj, pred, ev)
        };
        let s2 = {
            let subj = make_subject(&mut db, "p-b");
            let ev = pack_ids_for_test(&mut db, vec![m]);
            make_statement(&mut db, subj, pred, ev)
        };
        let s3 = {
            let subj = make_subject(&mut db, "p-c");
            let ev = pack_ids_for_test(&mut db, vec![m]);
            make_statement(&mut db, subj, pred, ev)
        };

        let wtxn = db.statement_write_txn().unwrap();
        let fsummary = cascade_forget_to_statements(&wtxn, m, 100, NOW + 1, soft_undo()).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(fsummary.tombstoned_statement_ids.len(), 3);

        // Revert only two per batch.
        let wtxn = db.statement_write_txn().unwrap();
        let first = cascade_revert_forget(&wtxn, test_scope(), m, NOW + 2, 2).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(first.scanned, 2);
        assert_eq!(first.statements_untombstoned, 2);

        // Replay drains the remaining one.
        let wtxn = db.statement_write_txn().unwrap();
        let second = cascade_revert_forget(&wtxn, test_scope(), m, NOW + 3, 2).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(second.scanned, 1);
        assert_eq!(second.statements_untombstoned, 1);

        // A third run is a structural no-op.
        let wtxn = db.statement_write_txn().unwrap();
        let third = cascade_revert_forget(&wtxn, test_scope(), m, NOW + 4, 2).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(third.scanned, 0);

        for s in [s1, s2, s3] {
            assert!(!statement_row(&db, s).is_tombstoned());
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::predicate::predicate_intern;
    use crate::space_stats::{record_transition, StatsBudget, StatsImage};
    use crate::statement::{pack_evidence_ids, read_evidence_ids, statement_create};
    use crate::tables::memory::{flags, memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use crate::tables::statement::{confidence_bucket, STATEMENTS_BY_PREDICATE_TABLE};
    use crate::{DeclScope, MetadataDb};
    use brain_core::{
        aggregate_confidence, ConfidenceConfig, ExtractorId, MemoryKind, NamespaceId, Polarity,
        PredicateId, SessionId, SourceGroup, Statement, StatementId, StatementKind,
        StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_storage::wal::payload::ReclaimPayload;

    const NOW: u64 = 1_700_000_000_000_000_000;

    struct ForgottenContest {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        scope: RowScope,
        subject: brain_core::EntityId,
        predicate: PredicateId,
        forgotten: StatementId,
        other: StatementId,
        memory: MemoryId,
        other_memory: MemoryId,
    }

    impl ForgottenContest {
        fn new() -> Self {
            use super::statement_cascade_overflow_tests::count_fixture;
            use crate::statement::{contest_names, currency_from_byte, statement_get};

            let (_dir, db, _, memories, forgotten) = count_fixture(1);
            let scope = statement_row(&db, forgotten).scope();
            let existing = statement_get(&db.read_txn().unwrap(), forgotten)
                .unwrap()
                .unwrap();
            let SubjectRef::Entity(subject) = existing.subject else {
                panic!("expected an entity claim");
            };
            let predicate = existing.predicate;
            let wtxn = db.statement_write_txn().unwrap();
            let other = Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                existing.subject,
                predicate,
                existing.object,
                Polarity::Denied,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                0.9,
                pack_evidence_ids(
                    &wtxn,
                    scope,
                    vec![memories[1]],
                    SourceGroup::from_group_id(2),
                    0.9,
                    NOW,
                    ExtractorId::from(0),
                )
                .unwrap(),
                ExtractorId::from(0),
                NOW,
                1,
            );
            assert_eq!(
                statement_create(&wtxn, scope, SessionId::NONE, &other, NOW).unwrap(),
                other.id,
            );
            assert!(contest_names(&wtxn, scope, subject, predicate, forgotten).unwrap());
            let memory = memories[0];
            cascade_forget_to_statements(
                &wtxn,
                memory,
                100,
                NOW + 1,
                Some(UndoWriteCtx {
                    grace_expiry_unix_nanos: NOW + 100,
                }),
            )
            .unwrap();
            assert!(contest_names(&wtxn, scope, subject, predicate, forgotten).unwrap());
            wtxn.commit().unwrap();

            let row = statement_row(&db, forgotten);
            assert!(row.is_tombstoned());
            assert_eq!(
                currency_from_byte(row.currency),
                Some(brain_core::Currency::Unsupported)
            );
            assert_eq!(
                currency_from_byte(statement_row(&db, other.id).currency),
                Some(brain_core::Currency::Contested),
            );
            Self {
                _dir,
                db,
                scope,
                subject,
                predicate,
                forgotten,
                other: other.id,
                memory,
                other_memory: memories[1],
            }
        }

        fn forget_other(&self) {
            let wtxn = self.db.statement_write_txn().unwrap();
            cascade_forget_to_statements(
                &wtxn,
                self.other_memory,
                100,
                NOW + 2,
                Some(UndoWriteCtx {
                    grace_expiry_unix_nanos: NOW + 100,
                }),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        fn restore(&self, currency: brain_core::Currency, current: &[StatementId]) {
            let wtxn = self.db.statement_write_txn().unwrap();
            cascade_revert_forget(&wtxn, self.scope, self.memory, NOW + 3, 100).unwrap();
            wtxn.commit().unwrap();
            self.assert_restored(self.forgotten, currency, current, NOW + 4);
        }

        fn assert_restored(
            &self,
            id: StatementId,
            currency: brain_core::Currency,
            current: &[StatementId],
            now: u64,
        ) {
            use crate::statement::{currency_from_byte, statement_cell_read};
            let row = statement_row(&self.db, id);
            assert!(!row.is_tombstoned());
            assert_eq!(currency_from_byte(row.currency), Some(currency));
            assert_eq!(row.is_current != 0, current.contains(&id));
            let rtxn = self.db.read_txn().unwrap();
            let read =
                statement_cell_read(&rtxn, self.scope, self.subject, self.predicate, 0).unwrap();
            assert_eq!(
                read.current(now).map(|claim| claim.id).collect::<Vec<_>>(),
                current
            );
        }
    }

    #[test]
    fn restored_contestant_settles_pending_contest_when_it_is_the_only_live_member() {
        use crate::statement::{contest_names, currency_from_byte};
        use brain_core::Currency;

        let contest = ForgottenContest::new();
        contest.forget_other();
        for id in [contest.forgotten, contest.other] {
            let row = statement_row(&contest.db, id);
            assert!(row.is_tombstoned());
            assert_eq!(
                currency_from_byte(row.currency),
                Some(Currency::Unsupported)
            );
        }

        let wtxn = contest.db.statement_write_txn().unwrap();
        assert!(contest_names(
            &wtxn,
            contest.scope,
            contest.subject,
            contest.predicate,
            contest.forgotten
        )
        .unwrap());
        drop(wtxn);

        contest.restore(Currency::Current, &[contest.forgotten]);
        let wtxn = contest.db.statement_write_txn().unwrap();
        assert!(!contest_names(
            &wtxn,
            contest.scope,
            contest.subject,
            contest.predicate,
            contest.forgotten
        )
        .unwrap());
        cascade_revert_forget(&wtxn, contest.scope, contest.other_memory, NOW + 4, 100).unwrap();
        wtxn.commit().unwrap();
        contest.assert_restored(
            contest.other,
            Currency::Superseded,
            &[contest.forgotten],
            NOW + 5,
        );
        let winner = statement_row(&contest.db, contest.forgotten);
        let loser = statement_row(&contest.db, contest.other);
        assert_eq!(
            loser.superseded_by_bytes,
            Some(contest.forgotten.to_bytes())
        );
        assert_eq!(
            loser.valid_to_unix_nanos,
            Some(
                winner
                    .valid_from_unix_nanos
                    .unwrap_or(winner.extracted_at_unix_nanos)
            )
        );
    }

    #[test]
    fn restored_contestant_rejoins_a_pending_contest() {
        use crate::statement::{contest_claims, contest_names};
        let contest = ForgottenContest::new();
        contest.restore(brain_core::Currency::Contested, &[]);
        let wtxn = contest.db.statement_write_txn().unwrap();
        assert!(contest_names(
            &wtxn,
            contest.scope,
            contest.subject,
            contest.predicate,
            contest.forgotten
        )
        .unwrap());
        let claims =
            contest_claims(&wtxn, contest.scope, contest.subject, contest.predicate).unwrap();
        assert_eq!(claims.len(), 2);
    }

    #[test]
    fn restored_contestant_becomes_current_after_the_other_is_withdrawn() {
        use crate::statement::{contest_names, statement_tombstone};
        let contest = ForgottenContest::new();
        let wtxn = contest.db.statement_write_txn().unwrap();
        statement_tombstone(
            &wtxn,
            contest.other,
            brain_core::TombstoneReason::Retract,
            NOW + 2,
        )
        .unwrap();
        assert!(!contest_names(
            &wtxn,
            contest.scope,
            contest.subject,
            contest.predicate,
            contest.forgotten
        )
        .unwrap());
        wtxn.commit().unwrap();
        contest.restore(brain_core::Currency::Current, &[contest.forgotten]);
    }

    #[test]
    fn restored_contestant_stays_non_current_after_the_other_wins() {
        let contest = ForgottenContest::new();
        let wtxn = contest.db.statement_write_txn().unwrap();
        crate::statement::contest_resolve(
            &wtxn,
            contest.scope,
            contest.subject,
            contest.predicate,
            contest.other,
            NOW + 2,
        )
        .unwrap();
        wtxn.commit().unwrap();
        contest.restore(brain_core::Currency::Superseded, &[contest.other]);
    }

    fn create_event(
        wtxn: &StatementWriteTransaction,
        scope: RowScope,
        predicate: PredicateId,
        memories: &[MemoryId],
        label: &str,
    ) -> StatementId {
        let evidence = pack_evidence_ids(
            wtxn,
            scope,
            memories.to_vec(),
            SourceGroup::from_group_id(1),
            0.1,
            NOW,
            ExtractorId::from(0),
        )
        .unwrap();
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Memory(memories[0]),
            predicate,
            StatementObject::Value(StatementValue::Text(label.into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            ExtractorId::from(0),
            NOW,
            1,
        );
        assert_eq!(
            statement_create(wtxn, scope, SessionId::NONE, &statement, NOW).unwrap(),
            statement.id,
        );
        statement.id
    }

    #[must_use]
    fn statement_row(db: &MetadataDb, id: StatementId) -> StatementMetadata {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_statement_rows().unwrap();
        let guard = table.get(&id.to_bytes()).unwrap().unwrap();
        guard.value()
    }

    #[must_use]
    fn indexed_dependents(db: &MetadataDb, scope: RowScope, memory: MemoryId) -> Vec<StatementId> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            [0; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            memory.to_be_bytes(),
            [0xFF; 16],
        );
        table
            .range(lo..=hi)
            .unwrap()
            .map(|entry| StatementId::from(entry.unwrap().0.value().3))
            .collect()
    }

    #[test]
    fn reclaim_and_forget_leave_inline_and_overflow_statements_order_independent() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            NamespaceId::SYSTEM.raw(),
        );
        let space_a = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16]);
        let space_b = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xB2; 16]);
        let memories: Vec<_> = (1..=9)
            .map(|slot| MemoryId::pack(NamespaceId::SYSTEM.raw(), slot, 1))
            .collect();
        let forgotten = memories[0];
        let other_memory = MemoryId::pack(NamespaceId::SYSTEM.raw(), 10, 1);
        let wtxn = db.statement_write_txn().unwrap();
        for (scope, memory) in memories
            .iter()
            .copied()
            .map(|memory| (space_a, memory))
            .chain(std::iter::once((space_b, other_memory)))
        {
            let row = MemoryMetadata::new_active(
                memory,
                scope.namespace(),
                scope.space(),
                SessionId::NONE,
                memory.slot(),
                memory.version(),
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                NOW,
            );
            {
                let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
                table.insert(&memory.to_be_bytes(), &row).unwrap();
            }
            record_transition(
                &wtxn,
                &StatsBudget::PER_SPACE,
                None,
                Some(StatsImage::of(&row)),
            )
            .unwrap();
            memory_scope_index_put(
                &wtxn,
                scope.namespace_id,
                scope.space_id_bytes,
                memory.to_be_bytes(),
            )
            .unwrap();
        }
        let predicate = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            "observed_forget_reclaim",
            Some(StatementKind::Event),
            2,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        let inline = create_event(&wtxn, space_a, predicate, &[forgotten], "inline");
        let overflow = create_event(&wtxn, space_a, predicate, &memories, "overflow");
        let other_statements = [
            create_event(&wtxn, space_b, predicate, &[other_memory], "other first"),
            create_event(&wtxn, space_b, predicate, &[other_memory], "other second"),
        ];
        {
            let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = table
                .get(&forgotten.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let before = StatsImage::of(&row);
            row.set_flag(flags::ACTIVE, false);
            row.forgot_at_unix_nanos = Some(NOW);
            row.tombstoned_at_unix_nanos = Some(NOW);
            table.insert(&forgotten.to_be_bytes(), &row).unwrap();
            drop(table);
            record_transition(
                &wtxn,
                &StatsBudget::PER_SPACE,
                Some(before),
                Some(StatsImage::of(&row)),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let indexed = indexed_dependents(&db, space_a, forgotten);
        assert_eq!(indexed.len(), 2);
        assert!(indexed.contains(&inline));
        assert!(indexed.contains(&overflow));
        let inline_before = statement_row(&db, inline);
        let overflow_before = statement_row(&db, overflow);
        assert_eq!(
            inline_before.evidence_inline[0].memory_id_bytes,
            forgotten.to_be_bytes(),
        );
        let overflow_id =
            EvidenceOverflowId::from(overflow_before.evidence_overflow_id_bytes.unwrap());
        assert!(overflow_before.evidence_inline.is_empty());
        let other_before = other_statements.map(|id| statement_row(&db, id));
        let other_before_bytes = other_before
            .each_ref()
            .map(<StatementMetadata as redb::Value>::as_bytes);

        // An uncommitted cascade leaves the pending dependents available for reclamation.
        let (before_reclaim, cascade_rows) = {
            let wtxn = db.statement_write_txn().unwrap();
            let summary = cascade_forget_to_statements(&wtxn, forgotten, 256, NOW, None).unwrap();
            let table = wtxn.open_statement_rows().unwrap();
            let rows =
                [inline, overflow].map(|id| table.get(&id.to_bytes()).unwrap().unwrap().value());
            (summary, rows)
        };
        assert_eq!(before_reclaim.scanned, 4);
        assert_eq!(before_reclaim.tombstoned_statement_ids, vec![inline]);
        assert_eq!(before_reclaim.evidence_dropped.len(), 1);

        db.apply_reclaim(
            1,
            &ReclaimPayload {
                memory_id: forgotten,
                slot_id: forgotten.slot(),
                old_version: forgotten.version(),
                new_version: forgotten.version().checked_add(1).unwrap(),
                at_unix_nanos: NOW,
            },
        )
        .unwrap();

        assert!(indexed_dependents(&db, space_a, forgotten).is_empty());
        let inline_after = statement_row(&db, inline);
        assert!(inline_after.is_tombstoned());
        assert_eq!(inline_after.is_current, 0);
        assert_eq!(
            inline_after.tombstone_reason,
            brain_core::TombstoneReason::SourceMemoryForgotten.as_u8(),
        );
        assert_eq!(inline_after.tombstoned_at_unix_nanos, Some(NOW));
        assert_eq!(inline_after.evidence_overflow_id_bytes, None);
        assert_eq!(inline_after.confidence, 0.0);
        assert!(inline_after.evidence_inline.is_empty());
        let overflow_after = statement_row(&db, overflow);
        assert!(!overflow_after.is_tombstoned());
        assert_eq!(overflow_after.evidence_overflow_id_bytes, None);
        assert_eq!(
            overflow_after
                .evidence_inline
                .iter()
                .map(|entry| entry.memory_id_bytes)
                .collect::<Vec<_>>(),
            memories[1..]
                .iter()
                .map(|memory| memory.to_be_bytes())
                .collect::<Vec<_>>(),
        );
        let surviving: Vec<_> = overflow_after
            .evidence_inline
            .iter()
            .map(EvidenceEntryRow::to_entry)
            .collect();
        assert_eq!(
            overflow_after.confidence,
            aggregate_confidence(
                &surviving,
                NOW,
                StatementKind::Event,
                &ConfidenceConfig::standard(),
            ),
        );
        assert!(overflow_after.confidence < overflow_before.confidence);
        assert_ne!(
            confidence_bucket(overflow_after.confidence),
            confidence_bucket(overflow_before.confidence),
        );
        assert_eq!([inline_after.clone(), overflow_after.clone()], cascade_rows);
        {
            let rtxn = db.read_txn().unwrap();
            assert!(rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&forgotten.to_be_bytes())
                .unwrap()
                .is_none());
            assert!(rtxn
                .open_table(EVIDENCE_OVERFLOW_TABLE)
                .unwrap()
                .get(&evidence_overflow_key(space_a, overflow_id.to_bytes()))
                .unwrap()
                .is_none());
            let predicate_index = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
            let indexed: Vec<_> = predicate_index
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .filter(|key| key.0 == space_a.namespace_id && key.1 == space_a.space_id_bytes)
                .collect();
            assert_eq!(
                indexed,
                vec![(
                    space_a.namespace_id,
                    space_a.space_id_bytes,
                    overflow_after.predicate_id,
                    overflow_after.kind,
                    confidence_bucket(overflow_after.confidence),
                    overflow.to_bytes(),
                )],
            );
            for row in [inline_after.clone(), overflow_after.clone()]
                .into_iter()
                .chain(other_before.iter().cloned())
            {
                let claim = crate::tables::statement::statement_from_metadata(&row).unwrap();
                assert!(!read_evidence_ids(&rtxn, row.scope(), &claim.evidence)
                    .unwrap()
                    .contains(&forgotten));
            }
        }
        assert_eq!(
            other_statements
                .map(|id| statement_row(&db, id))
                .each_ref()
                .map(<StatementMetadata as redb::Value>::as_bytes),
            other_before_bytes,
        );

        let wtxn = db.statement_write_txn().unwrap();
        let after_reclaim =
            cascade_forget_to_statements(&wtxn, forgotten, 256, NOW + 1, None).unwrap();
        wtxn.commit().unwrap();
        assert!(after_reclaim.evidence_dropped.is_empty());
        assert!(after_reclaim.tombstoned_statement_ids.is_empty());
        assert_eq!(statement_row(&db, inline), inline_after);
        assert_eq!(statement_row(&db, overflow), overflow_after);
        assert!(indexed_dependents(&db, space_a, forgotten).is_empty());
        assert_eq!(
            other_statements.map(|id| statement_row(&db, id)),
            other_before
        );
        assert_eq!(
            other_statements
                .map(|id| statement_row(&db, id))
                .each_ref()
                .map(<StatementMetadata as redb::Value>::as_bytes),
            other_before_bytes,
        );
    }
}
