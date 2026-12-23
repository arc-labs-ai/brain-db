//! Shared sweeper-side primitives — common discipline (dry-run, batch
//! cap, SweepSummary).
//!
//! Individual sweepers live in `brain-workers::workers::*` and
//! call into this module for the metadata-side scan-and-delete.

#[cfg(all(test, not(miri)))]
use crate::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
use crate::StatementWriteTransaction;
use redb::{ReadableTable, WriteTransaction};

use brain_core::{StatementId, StatementKind, StatementObject, TombstoneReason};

use crate::statement::evidence::reclaim_evidence_overflow;
use crate::statement::remove_from_session_index;
use crate::statement::statement_tombstone;
use crate::statement::StatementOpError;
use crate::tables::audit::{
    ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
    EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    confidence_bucket, object_index_key_of, statement_from_metadata, tombstone_reason,
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_EVENT_TIME_TABLE,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_PREDICATE_ID_TABLE,
    STATEMENTS_BY_PREDICATE_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
    STATEMENT_CHAIN_TABLE,
};

/// Shared summary returned by every sweeper.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SweepSummary {
    pub scanned: u64,
    pub deleted: u64,
    pub dry_run_would_delete: u64,
    pub skipped: u64,
}

// ---------------------------------------------------------------------------
// Supersession sweeper.
// ---------------------------------------------------------------------------

/// Hard-delete superseded statements past `retention_seconds`.
///
/// `retention_seconds == 0` means "disabled" — the caller is
/// expected to short-circuit before invoking, but we double-check.
pub fn sweep_superseded_statements(
    wtxn: &StatementWriteTransaction,
    retention_seconds: u64,
    now_unix_nanos: u64,
    batch_cap: usize,
    dry_run: bool,
) -> Result<SweepSummary, StatementOpError> {
    let mut summary = SweepSummary::default();
    if retention_seconds == 0 {
        return Ok(summary);
    }
    let cutoff_ns = now_unix_nanos.saturating_sub(retention_seconds * 1_000_000_000);

    // Collect victim ids first (statements with `superseded_by` set
    // AND retired earlier than cutoff). Two-phase scan keeps the
    // scan-side immutable.
    //
    // Retired-at proxy: `valid_to_unix_nanos`. `statement_supersede`
    // sets `valid_to_unix_nanos = Some(new.extracted_at_unix_nanos)` on
    // the old row when its existing valid_to was None — which is
    // the universal case for supersession-driven retirement. Events
    // cannot be superseded, so their None valid_to here is correct:
    // the loop skips them via the `superseded_by_bytes.is_none()`
    // guard before this check.
    //
    // Operators who explicitly set a Statement's `valid_to` in the
    // future and THEN supersede it will see this preserved
    // valid_to drive the sweeper's cutoff — i.e. the sweeper waits
    // until the operator-declared end-of-validity. That matches
    // the user's intent (the row is "valid until X"; sweep when
    // retention past X expires).
    let victims: Vec<[u8; 16]> = {
        let table = wtxn.open_statement_rows()?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            if row.superseded_by_bytes.is_none() {
                continue;
            }
            let Some(retired_at) = row.valid_to_unix_nanos else {
                continue;
            };
            if retired_at > cutoff_ns {
                continue;
            }
            out.push(row.statement_id_bytes);
            if out.len() == batch_cap {
                break;
            }
        }
        out
    };

    if dry_run {
        summary.dry_run_would_delete = victims.len() as u64;
        return Ok(summary);
    }

    // Phase 2: re-read each victim under the same write txn and tear it
    // down through `reclaim_one`, which strips EVERY secondary index
    // (by_subject both bits + the id-ordered twin, by_predicate + its
    // id-ordered twin, by_session, by_object_entity, by_evidence,
    // evidence_overflow)
    // and honours the dense-chain invariant. A superseded victim always
    // carries `superseded_by_bytes`, so it is mid-chain by definition and
    // `reclaim_one` correctly KEEPS its chain entry (removing it would
    // punch a hole in the dense 1..=N range). A bare primary `remove`
    // here would orphan all of those secondary rows.
    for key in &victims {
        let row = {
            let t = wtxn.open_statement_rows()?;
            let guard = t.get(key)?;
            guard.map(|g| g.value())
        };
        let Some(row) = row else {
            // Vanished between scan and now (another writer / replay).
            summary.skipped += 1;
            continue;
        };
        reclaim_one(wtxn, &row)?;
        summary.deleted += 1;
    }
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Retract reclamation sweeper.
// ---------------------------------------------------------------------------

/// Physically reclaim retracted statement rows past the grace period.
///
/// Eligibility for a row is three conjuncts:
/// 1. it is tombstoned, and
/// 2. its `tombstone_reason` is [`tombstone_reason::RETRACT`] — the
///    durable marker the retract path stamps, distinguishing a hard
///    retract from a soft tombstone (kept for audit) and from a
///    superseded row (kept forever for chain history), and
/// 3. `now - tombstoned_at >= grace_nanos`.
///
/// On reclaim the row is removed from every table it touches:
/// `STATEMENTS_TABLE`, both `STATEMENTS_BY_SUBJECT_TABLE` current-bit
/// keys, `STATEMENTS_BY_PREDICATE_TABLE`, `STATEMENTS_BY_OBJECT_ENTITY_TABLE`
/// (object-Entity only), `STATEMENTS_BY_SESSION_TABLE`,
/// `STATEMENTS_BY_EVENT_TIME_TABLE` (Event only),
/// `STATEMENTS_BY_EVIDENCE_TABLE` (every evidence memory), and the
/// `EVIDENCE_OVERFLOW_TABLE` row when evidence overflowed inline, and the
/// statement question-vector table.
///
/// **Chain invariant.** `STATEMENT_CHAIN_TABLE` requires a dense
/// `1..=N` version range with no gaps. Removing a *mid-chain* row
/// (one with `superseded_by` set, i.e. not the chain tail) would punch
/// a hole, so its chain entry is **kept** as a tombstone and only the
/// non-chain rows are reclaimed. A chain-tail or standalone row
/// (`superseded_by.is_none()`) is the highest version, so removing its
/// chain entry keeps `1..=N-1` dense — that entry is removed.
///
/// Two-phase to stay TOCTOU-safe: collect candidate ids under an
/// immutable scan (bounded by `batch_cap`), then re-check each id under
/// the same write txn before deleting — a row that stopped qualifying
/// between scan and delete (e.g. grace clock skew) is skipped.
///
/// `grace_nanos == 0` is treated as "disabled" and returns an empty
/// summary; the caller is expected to short-circuit but this
/// double-checks. `dry_run` computes `dry_run_would_delete` without any
/// mutation.
///
/// **No audit row at reclamation.** The retract event is already durably
/// recorded at retract time (the WAL `StatementTombstone` record carries
/// the id, the `Retract` reason, and the timestamp, and a
/// `StatementTombstoned` graph event is emitted). Reclamation is the
/// idempotent physical cleanup of an already-audited decision, so it
/// writes no separate row — do not re-add one against
/// `entity_resolution_audit` (that table is the entity-resolution log and
/// has no statement-lifecycle discriminator).
pub fn reclaim_retracted_statements(
    wtxn: &StatementWriteTransaction,
    grace_nanos: u64,
    now_unix_nanos: u64,
    batch_cap: usize,
    dry_run: bool,
) -> Result<SweepSummary, StatementOpError> {
    let mut summary = SweepSummary::default();
    if grace_nanos == 0 {
        return Ok(summary);
    }
    let cutoff_ns = now_unix_nanos.saturating_sub(grace_nanos);

    // Phase 1: collect victim ids under an immutable scan.
    let victims: Vec<[u8; 16]> = {
        let table = wtxn.open_statement_rows()?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            if !is_reclaimable(&row, cutoff_ns) {
                continue;
            }
            out.push(row.statement_id_bytes);
            if out.len() == batch_cap {
                break;
            }
        }
        out
    };

    if dry_run {
        summary.dry_run_would_delete = victims.len() as u64;
        return Ok(summary);
    }

    // Phase 2: re-check + delete each id in the same write txn.
    for key in &victims {
        let row = {
            let t = wtxn.open_statement_rows()?;
            let guard = t.get(key)?;
            guard.map(|g| g.value())
        };
        let Some(row) = row else {
            // Vanished between scan and now (another writer / replay).
            summary.skipped += 1;
            continue;
        };
        if !is_reclaimable(&row, cutoff_ns) {
            summary.skipped += 1;
            continue;
        }
        reclaim_one(wtxn, &row)?;
        summary.deleted += 1;
    }
    Ok(summary)
}

/// True iff a row is a retract past its grace cutoff.
/// Time anchor a retention TTL is measured from, per kind: `event_at` for
/// Events, `valid_from` for Facts/Preferences, falling back to the always-present
/// arrival timestamp (`extracted_at`) when the kind-specific anchor is unset.
fn retention_anchor(row: &StatementMetadata) -> u64 {
    let by_kind = match StatementKind::from_u8(row.kind) {
        StatementKind::Event => row.event_at_unix_nanos,
        _ => row.valid_from_unix_nanos,
    };
    by_kind.unwrap_or(row.extracted_at_unix_nanos)
}

/// Soft-tombstone current statements that have outlived their predicate's
/// declared `retention` TTL (reason [`TombstoneReason::RetentionExpired`]), so
/// the standard grace→reclaim flow ([`reclaim_retracted_statements`]) then
/// physically removes them. Two-phase like the reclaim: collect victim ids under
/// an immutable bounded scan (`batch_cap`), then re-check + tombstone each in the
/// same write txn. Per-predicate retention is cached so a hot predicate costs one
/// lookup. A predicate with `retention_seconds == 0` (the default) is skipped —
/// so this is a no-op until a schema declares `retention`. `dry_run` counts
/// without mutating.
pub fn sweep_expired_by_retention(
    wtxn: &StatementWriteTransaction,
    now_unix_nanos: u64,
    batch_cap: usize,
    dry_run: bool,
) -> Result<SweepSummary, StatementOpError> {
    use std::collections::HashMap;
    let mut summary = SweepSummary::default();

    let victims: Vec<[u8; 16]> = {
        let stmts = wtxn.open_statement_rows()?;
        let preds = wtxn.open_table(PREDICATES_TABLE)?;
        let mut retention_cache: HashMap<u32, u64> = HashMap::new();
        let mut out = Vec::new();
        for entry in stmts.iter()? {
            let (_, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            // Only the live set — current (not superseded), not already tombstoned.
            if row.is_tombstoned() || row.is_current != 1 {
                continue;
            }
            let ttl_secs = match retention_cache.get(&row.predicate_id) {
                Some(&t) => t,
                None => {
                    let t = preds
                        .get(&row.predicate_id)?
                        .map_or(0, |g| g.value().retention_seconds);
                    retention_cache.insert(row.predicate_id, t);
                    t
                }
            };
            if ttl_secs == 0 {
                continue;
            }
            let ttl_ns = ttl_secs.saturating_mul(1_000_000_000);
            let age_ns = now_unix_nanos.saturating_sub(retention_anchor(&row));
            if age_ns <= ttl_ns {
                continue;
            }
            out.push(row.statement_id_bytes);
            if out.len() == batch_cap {
                break;
            }
        }
        out
    };

    if dry_run {
        summary.dry_run_would_delete = victims.len() as u64;
        return Ok(summary);
    }

    for key in &victims {
        // `statement_tombstone` re-reads the row and handles all index/audit
        // bookkeeping; a row that vanished or was tombstoned between scan and now
        // is a benign skip (idempotent under replay / concurrent writers).
        match statement_tombstone(
            wtxn,
            StatementId::from_bytes(*key),
            TombstoneReason::RetentionExpired,
            now_unix_nanos,
        ) {
            Ok(()) => summary.deleted += 1,
            Err(StatementOpError::NotFound(_)) => summary.skipped += 1,
            Err(e) => return Err(e),
        }
    }
    Ok(summary)
}

fn is_reclaimable(row: &StatementMetadata, cutoff_ns: u64) -> bool {
    if !row.is_tombstoned() {
        return false;
    }
    // Rows the operator/policy asked to REMOVE (vs. plain tombstones and
    // superseded rows, which are kept for audit): explicit retract, or expiry
    // past a declared retention TTL.
    if row.tombstone_reason != tombstone_reason::RETRACT
        && row.tombstone_reason != tombstone_reason::RETENTION_EXPIRED
    {
        return false;
    }
    match row.tombstoned_at_unix_nanos {
        Some(at) => at <= cutoff_ns,
        // A retract row with no tombstoned_at is malformed; leave it
        // for inspection rather than reclaiming on a zero timestamp.
        None => false,
    }
}

/// Remove one retracted row from `STATEMENTS_TABLE`, its secondary indexes,
/// including the session index, evidence tables, and the statement
/// question-vector table, honouring the dense-chain invariant for mid-chain rows.
fn reclaim_one(
    wtxn: &StatementWriteTransaction,
    row: &StatementMetadata,
) -> Result<(), StatementOpError> {
    let id_bytes = row.statement_id_bytes;
    // Strip the SAME scoped index keys the row was written under.
    let ns = row.namespace_id;
    let ag = row.space_id_bytes;

    // 1. Primary row.
    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.remove_graph_row(&id_bytes)?;
    }

    // 2. by_subject — only for resolved-entity subjects. Tombstoning
    // flips the row to is_current=0, but defensively remove both
    // current-bit keys so a row reclaimed before the flip committed
    // still leaves no orphan.
    // Mirror the insert in crud.rs: entity AND memory subjects are
    // by-subject-indexed (skip only pending), so remove for both.
    if row.subject_kind != 1 {
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        t.remove(&(
            ns,
            ag,
            row.subject_entity_bytes,
            row.kind,
            row.predicate_id,
            0u8,
            id_bytes,
        ))?;
        t.remove(&(
            ns,
            ag,
            row.subject_entity_bytes,
            row.kind,
            row.predicate_id,
            1u8,
            id_bytes,
        ))?;
        // Immutable id-ordered pagination twin.
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        t.remove(&(ns, ag, row.subject_entity_bytes, id_bytes))?;
        // The cell index. A reclaimed claim leaves its `(subject,
        // predicate)` cell; a cell naming a statement with no primary row
        // reads as a cell that exists and holds nothing, which is a
        // different answer from the cell it should have become.
        crate::statement::crud::cell_index_remove(
            wtxn,
            crate::tables::scope::RowScope::from_bytes(ns, ag),
            row.subject_entity_bytes,
            row.predicate_id,
            &id_bytes,
        )?;
    }

    // 3. by_predicate.
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
        t.remove(&(
            ns,
            ag,
            row.predicate_id,
            row.kind,
            confidence_bucket(row.confidence),
            id_bytes,
        ))?;
        // Immutable id-ordered pagination twin.
        let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
        t.remove(&(ns, ag, row.predicate_id, id_bytes))?;
    }

    // 3b. by_session — every statement carries an entry, session 0 included.
    remove_from_session_index(
        wtxn,
        RowScope::from_bytes(ns, ag),
        row.session_id,
        &id_bytes,
    )?;

    // 4. the object index — only when the object is an Entity.
    // 6. by_evidence — one row per evidence memory (inline + overflow).
    // 8. evidence_overflow row.
    // All three need the decoded brain-core view of the row.
    if let Some(stmt) = statement_from_metadata(row) {
        if let StatementObject::Entity(eid) = &stmt.object {
            let mut t = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
            t.remove(&object_index_key_of(row, eid.to_bytes()))?;
        }

        // Collect every evidence memory id (inline entries directly,
        // overflow entries resolved from the overflow row) so the
        // reverse-evidence index is fully stripped.
        let evidence_memory_ids: Vec<[u8; 16]> = match &stmt.evidence {
            brain_core::EvidenceRef::Inline(entries) => {
                entries.iter().map(|e| e.memory_id.to_be_bytes()).collect()
            }
            brain_core::EvidenceRef::Overflow(_) => {
                overflow_memory_ids(wtxn, row.scope(), &stmt.evidence)?
            }
        };
        if !evidence_memory_ids.is_empty() {
            let mut removed = row.clone();
            removed.tombstoned = 1;
            for mid in evidence_memory_ids {
                wtxn.set_statement_evidence(&removed, mid, false)?;
            }
        }

        reclaim_evidence_overflow(wtxn, row.scope(), &stmt.evidence)?;
    }

    // 5. by_event_time — only for Events.
    if row.kind == StatementKind::Event.as_u8() {
        if let Some(event_at) = row.event_at_unix_nanos {
            let mut t = wtxn.open_table(STATEMENTS_BY_EVENT_TIME_TABLE)?;
            t.remove(&(ns, ag, event_at, row.subject_entity_bytes, id_bytes))?;
        }
    }

    // 7. chain — keep the entry for a mid-chain row (its version sits
    // inside a dense 1..=N range; removing it punches a hole). A chain
    // tail / standalone row has nothing superseding it, so its version
    // is the highest — removing it keeps 1..=N-1 dense.
    let is_mid_chain = row.superseded_by_bytes.is_some();
    if !is_mid_chain {
        let mut t = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        t.remove(&(ns, ag, row.chain_root_bytes, row.version))?;
    }

    // 9. Statement question vectors are NOT reclaimed here, and cannot be:
    // they are rows in `aids.cache` (`crate::aids`) and this transaction is
    // the row store's. Physical reclamation therefore leaves an aid row whose
    // statement row is gone — which the boot rebuild drops rather than
    // inserting as a probe target, and which a read filters out against the
    // absent statement row. An orphan in a cache is an eviction candidate,
    // not a residue: the vectors are plaintext, so the copy a purge must
    // reach is reached by `AidsCache::clear`, which `space_purge` calls.

    Ok(())
}

/// Resolve the evidence-memory ids backing an `EvidenceRef::Overflow`.
/// Returns an empty vec for inline refs or a missing overflow row.
fn overflow_memory_ids(
    wtxn: &WriteTransaction,
    scope: RowScope,
    reference: &brain_core::EvidenceRef,
) -> Result<Vec<[u8; 16]>, StatementOpError> {
    use crate::tables::statement::{
        evidence_overflow_key, EvidenceOverflow, EVIDENCE_OVERFLOW_TABLE,
    };
    let brain_core::EvidenceRef::Overflow(id) = reference else {
        return Ok(Vec::new());
    };
    let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let row: Option<EvidenceOverflow> = t
        .get(&evidence_overflow_key(scope, id.to_bytes()))?
        .map(|g| g.value());
    Ok(row.map(|o| o.memory_ids).unwrap_or_default())
}

// ---------------------------------------------------------------------------
// Audit log sweeper.
// ---------------------------------------------------------------------------

/// Hard-delete historical audit rows older than `retention_seconds` from
/// both audit logs — `EXTRACTOR_AUDIT_TABLE` (per-call extraction audit)
/// and `ENTITY_RESOLUTION_AUDIT_TABLE` (entity-resolution audit) — with a
/// 90 d default. `MERGE_LOG_TABLE` is kept forever and never touched here.
///
/// For each expired extraction-audit row the primary row AND its three
/// secondary index entries (`by_memory` / `by_extractor` / `by_time`) are
/// removed together in the same txn, so a sweep never leaves a dangling
/// index row pointing at a deleted primary. `batch_cap` bounds the number
/// of primary rows deleted per invocation *per table* (index deletes ride
/// along and don't count against the cap).
pub fn sweep_audit_log(
    wtxn: &WriteTransaction,
    retention_seconds: u64,
    now_unix_nanos: u64,
    batch_cap: usize,
    dry_run: bool,
) -> Result<SweepSummary, redb::Error> {
    let mut summary = SweepSummary::default();
    if retention_seconds == 0 {
        return Ok(summary);
    }
    let cutoff_ns = now_unix_nanos.saturating_sub(retention_seconds * 1_000_000_000);

    // Phase 1 — collect expired extraction-audit victims. Capture the index
    // coordinates (memory_id, extractor_id, started_at) alongside the primary
    // key so phase 2 can strip every index entry without re-reading the row.
    struct ExtractionVictim {
        audit_id: [u8; 16],
        memory_id: [u8; 16],
        extractor_id: u32,
        started_at: u64,
    }
    let extraction_victims: Vec<ExtractionVictim> = {
        let table = wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (k, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            if row.started_at_unix_nanos > cutoff_ns {
                continue;
            }
            out.push(ExtractionVictim {
                audit_id: k.value(),
                memory_id: row.memory_id_bytes,
                extractor_id: row.extractor_id,
                started_at: row.started_at_unix_nanos,
            });
            if out.len() == batch_cap {
                break;
            }
        }
        out
    };

    // Phase 1b — collect expired resolution-audit victims from the
    // scope-addressable primary table.
    let resolution_victims: Vec<(u32, [u8; 16], [u8; 16])> = {
        let table = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (k, v) = entry?;
            let row = v.value();
            summary.scanned += 1;
            if row.created_at_unix_nanos > cutoff_ns {
                continue;
            }
            out.push(k.value());
            if out.len() == batch_cap {
                break;
            }
        }
        out
    };

    if dry_run {
        summary.dry_run_would_delete = (extraction_victims.len() + resolution_victims.len()) as u64;
        return Ok(summary);
    }

    // Phase 2 — delete each extraction-audit primary row together with its
    // three index entries, all in this txn.
    {
        let mut primary = wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?;
        let mut by_memory = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)?;
        let mut by_extractor = wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)?;
        let mut by_time = wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE)?;
        for victim in &extraction_victims {
            primary.remove(&victim.audit_id)?;
            by_memory.remove(&(victim.memory_id, victim.audit_id))?;
            by_extractor.remove(&(victim.extractor_id, victim.audit_id))?;
            by_time.remove(&(victim.started_at, victim.audit_id))?;
            summary.deleted += 1;
        }
    }

    // Phase 2b — delete expired resolution-audit rows (no secondary indexes).
    {
        let mut t = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE)?;
        for key in &resolution_victims {
            t.remove(key)?;
            summary.deleted += 1;
        }
    }

    Ok(summary)
}

// ---------------------------------------------------------------------------
// Stale extraction detector.
// ---------------------------------------------------------------------------

/// Count statements whose `schema_version` is behind the current value.
///
/// Staleness is derived, not stored: there is no stale flag on
/// `StatementMetadata`, so this sweeper only enumerates and counts.
/// It writes nothing, and a reader that wants the same answer compares
/// `schema_version` on the row itself.
pub fn scan_stale_statements(
    rtxn: &redb::ReadTransaction,
    current_schema_version: u32,
    batch_cap: usize,
) -> Result<SweepSummary, StatementOpError> {
    let mut summary = SweepSummary::default();
    let table = rtxn.open_statement_rows()?;
    for entry in table.iter()? {
        let (_, v) = entry?;
        let row = v.value();
        summary.scanned += 1;
        if row.tombstoned != 0 {
            continue;
        }
        if row.schema_version < current_schema_version {
            // Count under `dry_run_would_delete` to reuse the field.
            // A future schema bump adds STATEMENT_FLAG_STALE_EXTRACTION
            // and converts this to a real mutation.
            summary.dry_run_would_delete += 1;
        }
        if summary.scanned >= batch_cap as u64 {
            break;
        }
    }
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Tests — retract reclamation.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod reclaim_tests {
    use super::*;
    use crate::aids::question::statement_question_put;
    use crate::aids::tables::STATEMENT_QUESTION_VECTORS_TABLE;
    use crate::aids::AidsCache;
    use crate::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
    use crate::schema::predicate::{predicate_intern, predicate_set_retention};
    use crate::statement::crud::{statement_create, statement_get};
    use crate::statement::tombstone::{statement_retract, statement_tombstone};
    use crate::tables::entity_mention::{AttributeIntent, MentionPayload};
    use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, PredicateId, Slot, Statement,
        StatementObject, SubjectRef, TombstoneReason, INLINE_EVIDENCE_CAP,
    };
    use smallvec::SmallVec;

    const T0: u64 = 1_700_000_000_000_000_000;
    const GRACE: u64 = 30 * 24 * 60 * 60 * 1_000_000_000;
    use crate::tables::scope::RowScope;
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    /// Evidence memories reside in the statement's namespace and space.
    fn seed_evidence_memory(wtxn: &WriteTransaction, id: MemoryId) -> MemoryId {
        let scope = test_scope();
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            brain_core::SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            16,
            T0,
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        id
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let mention = MentionWrite {
            subject: Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            session: brain_core::SessionId::DEFAULT,
            memory_id: brain_core::MemoryId::from_raw(1),
            recorded_at_unix_nanos: 0,
            payload: MentionPayload::new(name, AttributeIntent::Set(Vec::new())),
        };
        let wtxn = db.write_txn().unwrap();
        put_assertion_entity(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            id,
            OPEN_ASSERTION_ENTITY_TYPE,
            brain_core::EntityKind::new("person").as_ref(),
            &mention,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_fact(db: &mut crate::MetadataDb, name: &str, stateful: bool) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            1, // object: Entity
            1,
            "",
            stateful,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fresh_fact(subject: EntityId, predicate: PredicateId, object: EntityId) -> Statement {
        Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        )
    }

    /// Create a Fact and retract it at `T0`, returning its id.
    fn create_and_retract(db: &mut crate::MetadataDb, pred: &str) -> brain_core::StatementId {
        let subj = make_entity(db, &format!("subj-{pred}"));
        let obj = make_entity(db, &format!("obj-{pred}"));
        let p = intern_fact(db, pred, false);
        let s = fresh_fact(subj, p, obj);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_retract(&wtxn, s.id, TombstoneReason::Retract, T0).unwrap();
        wtxn.commit().unwrap();
        s.id
    }

    fn question_rows(aids: &AidsCache, id: brain_core::StatementId) -> usize {
        let rtxn = aids.read_txn().unwrap();
        let table = rtxn
            .inner()
            .open_table(STATEMENT_QUESTION_VECTORS_TABLE)
            .unwrap();
        let prefix = id.to_bytes();
        table
            .iter()
            .unwrap()
            .filter(|entry| {
                let (key, _) = entry.as_ref().unwrap();
                key.value()[..16] == prefix
            })
            .count()
    }

    #[test]
    fn grace_not_elapsed_is_skipped() {
        let (_d, mut db) = open_db();
        let id = create_and_retract(&mut db, "p_grace");
        // now is exactly at the cutoff boundary minus 1ns → not elapsed.
        let now = T0 + GRACE - 1;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_some());
    }

    #[test]
    fn grace_elapsed_is_deleted() {
        let (_d, mut db) = open_db();
        let id = create_and_retract(&mut db, "p_elapsed");
        let now = T0 + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 1);
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_none());
    }

    /// Physical reclamation does NOT reach the question vectors, and that is
    /// structural rather than an omission: they are rows in `aids.cache`, a
    /// separate file, and this sweep holds the row store's transaction only.
    ///
    /// What makes the surviving row harmless is named in the two places that
    /// must hold it: a bridge hit is validated against the statement row
    /// before it reaches a reader, and the boot rebuild drops a row whose
    /// statement is gone instead of inserting it as a probe target. Pinning
    /// the absence here is what stops the next reader "fixing" the sweep by
    /// reaching into a file it cannot see.
    #[test]
    fn reclamation_leaves_the_aid_cache_alone_because_it_is_another_file() {
        let (dir, mut db) = open_db();
        let aids = AidsCache::open(dir.path().join(crate::AIDS_CACHE_FILE)).unwrap();
        let id = create_and_retract(&mut db, "p_question_backstop");
        let wtxn = aids.write_txn().unwrap();
        statement_question_put(&wtxn, id, 0, Slot::Object, &[0.0; brain_core::VECTOR_DIM]).unwrap();
        statement_question_put(&wtxn, id, 1, Slot::Subject, &[0.0; brain_core::VECTOR_DIM])
            .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, T0 + GRACE, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 1, "the statement row is physically gone");
        assert_eq!(
            question_rows(&aids, id),
            2,
            "the row store's sweep cannot reach the aid cache, and does not pretend to",
        );
    }

    const TEN_DAYS_SECS: u64 = 10 * 24 * 60 * 60;
    const DAY_NS: u64 = 24 * 60 * 60 * 1_000_000_000;

    /// Intern a Fact predicate and stamp a retention TTL on it.
    fn intern_fact_with_retention(
        db: &mut crate::MetadataDb,
        name: &str,
        ttl_secs: u64,
    ) -> PredicateId {
        let p = intern_fact(db, name, false);
        let wtxn = db.write_txn().unwrap();
        predicate_set_retention(&wtxn, p, ttl_secs).unwrap();
        wtxn.commit().unwrap();
        p
    }

    /// Create one live Fact at `T0` under a retention-bearing predicate.
    fn live_fact(db: &mut crate::MetadataDb, tag: &str, ttl_secs: u64) -> brain_core::StatementId {
        let subj = make_entity(db, &format!("subj-{tag}"));
        let obj = make_entity(db, &format!("obj-{tag}"));
        let p = intern_fact_with_retention(db, tag, ttl_secs);
        let s = fresh_fact(subj, p, obj);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, T0).unwrap();
        wtxn.commit().unwrap();
        s.id
    }

    #[test]
    fn retention_ttl_not_elapsed_is_kept() {
        let (_d, mut db) = open_db();
        let id = live_fact(&mut db, "ret_keep", TEN_DAYS_SECS);
        // 5 days < 10-day TTL → not expired.
        let now = T0 + 5 * DAY_NS;
        let wtxn = db.statement_write_txn().unwrap();
        let s = sweep_expired_by_retention(&wtxn, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(s.deleted, 0, "within TTL, nothing is tombstoned");
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_some());
    }

    #[test]
    fn memories_count_statements_sweep() {
        use crate::cascade::statement_cascade_overflow_tests::{
            assert_statement_counts, count_fixture, statement_row,
        };
        use crate::tables::MemoryCounts;
        use brain_core::SessionId;

        let (_dir, db, identity, memories, id) = count_fixture(10);
        let row = statement_row(&db, id);
        let scope = row.scope();
        let mut replacement = statement_from_metadata(&row).unwrap();
        replacement.id = StatementId::new();
        replacement.evidence = EvidenceRef::default();
        let txn = db.statement_write_txn().unwrap();
        crate::statement::statement_supersede(
            &txn,
            scope,
            SessionId::DEFAULT,
            id,
            &replacement,
            T0 + 1,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_statement_counts(&db, identity, &memories, |i| u64::from(i < 10));
        assert!(
            MemoryCounts::dirty_memories(&db.read_txn().unwrap(), scope, 1)
                .unwrap()
                .is_empty()
        );

        let txn = db.statement_write_txn().unwrap();
        let summary = sweep_superseded_statements(&txn, 1, T0 + 2_000_000_000, 10, false).unwrap();
        txn.commit().unwrap();
        assert_eq!(summary.deleted, 1);
        assert_statement_counts(&db, identity, &memories, |_| 0);
        let txn = db.read_txn().unwrap();
        assert!(MemoryCounts::dirty_memories(&txn, scope, 1)
            .unwrap()
            .is_empty());
        let evidence = txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        for memory in &memories[..10] {
            assert!(evidence
                .get(crate::tables::statement::statement_evidence_key(
                    &row,
                    memory.to_be_bytes()
                ))
                .unwrap()
                .is_none());
        }
    }

    #[test]
    fn retention_ttl_expired_soft_tombstones_then_reclaims_past_grace() {
        let (_d, mut db) = open_db();
        let id = live_fact(&mut db, "ret_exp", TEN_DAYS_SECS);
        // 11 days > 10-day TTL → expired: the sweep soft-tombstones it.
        let expire_at = T0 + 11 * DAY_NS;
        let wtxn = db.statement_write_txn().unwrap();
        let s = sweep_expired_by_retention(&wtxn, expire_at, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(s.deleted, 1, "past TTL, the live statement is tombstoned");

        // A second sweep is idempotent — the row is already tombstoned.
        let wtxn = db.statement_write_txn().unwrap();
        let again = sweep_expired_by_retention(&wtxn, expire_at, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(again.deleted, 0, "already-tombstoned rows are not re-swept");

        // The retention tombstone rides the standard grace → hard-reclaim path.
        let reclaim_at = expire_at + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        let r = reclaim_retracted_statements(&wtxn, GRACE, reclaim_at, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(r.deleted, 1, "RetentionExpired row is reclaimed past grace");
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_none());
    }

    #[test]
    fn no_retention_declared_is_a_noop() {
        let (_d, mut db) = open_db();
        // TTL 0 = no policy (the default).
        let id = live_fact(&mut db, "ret_none", 0);
        let now = T0 + 100 * DAY_NS;
        let wtxn = db.statement_write_txn().unwrap();
        let s = sweep_expired_by_retention(&wtxn, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(s.deleted, 0, "a predicate without retention is never swept");
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_some());
    }

    #[test]
    fn plain_tombstone_is_not_reclaimed() {
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-tomb");
        let obj = make_entity(&mut db, "obj-tomb");
        let p = intern_fact(&mut db, "p_tomb", false);
        let s = fresh_fact(subj, p, obj);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(&wtxn, s.id, TombstoneReason::UserRequest, T0).unwrap();
        wtxn.commit().unwrap();

        let now = T0 + GRACE * 10;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, s.id).unwrap().is_some());
    }

    #[test]
    fn superseded_not_retracted_is_not_reclaimed() {
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-sup");
        let o1 = make_entity(&mut db, "o1-sup");
        let o2 = make_entity(&mut db, "o2-sup");
        let p = intern_fact(&mut db, "p_sup", true);
        let f1 = fresh_fact(subj, p, o1);
        let f2 = fresh_fact(subj, p, o2);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        wtxn.commit().unwrap();
        // f2 auto-supersedes f1 (stateful predicate).
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f2, T0).unwrap();
        wtxn.commit().unwrap();

        let now = T0 + GRACE * 10;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        // f1 is superseded (not retracted) → kept forever.
        assert!(statement_get(&rtxn, f1.id).unwrap().is_some());
        assert!(statement_get(&rtxn, f2.id).unwrap().is_some());
    }

    #[test]
    fn dry_run_counts_without_mutating() {
        let (_d, mut db) = open_db();
        let id = create_and_retract(&mut db, "p_dry");
        let now = T0 + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, true).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.dry_run_would_delete, 1);
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(
            statement_get(&rtxn, id).unwrap().is_some(),
            "dry run must not delete"
        );
    }

    #[test]
    fn batch_cap_is_honored() {
        let (_d, mut db) = open_db();
        create_and_retract(&mut db, "p_cap_a");
        create_and_retract(&mut db, "p_cap_b");
        create_and_retract(&mut db, "p_cap_c");
        let now = T0 + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 2, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 2, "batch cap of 2 limits the delete count");
    }

    #[test]
    fn all_applicable_tables_cleaned() {
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-tables");
        let obj = make_entity(&mut db, "obj-tables");
        let p = intern_fact(&mut db, "p_tables", false);
        let wtxn = db.statement_write_txn().unwrap();
        let mem = seed_evidence_memory(
            &wtxn,
            MemoryId::pack(7, brain_core::SessionId::DEFAULT.into(), 0),
        );
        let mut s = fresh_fact(subj, p, obj);
        let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
        sv.push(EvidenceEntry::from_parts(
            mem,
            brain_core::SourceGroup::from_group_id(1),
            0.8,
            T0,
            ExtractorId::from(0),
        ));
        s.evidence = EvidenceRef::Inline(Box::new(sv));

        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_retract(&wtxn, s.id, TombstoneReason::Retract, T0).unwrap();
        wtxn.commit().unwrap();

        let now = T0 + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let sc = test_scope();
        // Primary gone.
        let prim = rtxn.open_statement_rows().unwrap();
        assert!(prim.get(&s.id.to_bytes()).unwrap().is_none());
        // by_subject (both bits) gone — range over each prefix is empty.
        let bys = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        for bit in [0u8, 1u8] {
            let lo = (
                sc.namespace_id,
                sc.space_id_bytes,
                subj.to_bytes(),
                StatementKind::Fact.as_u8(),
                p.raw(),
                bit,
                [0u8; 16],
            );
            let hi = (
                sc.namespace_id,
                sc.space_id_bytes,
                subj.to_bytes(),
                StatementKind::Fact.as_u8(),
                p.raw(),
                bit,
                [0xffu8; 16],
            );
            assert!(bys.range(lo..=hi).unwrap().next().is_none());
        }
        // by_object_entity gone.
        let byo = rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE).unwrap();
        assert!(byo
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                obj.to_bytes(),
                p.raw(),
                StatementKind::Fact.as_u8(),
                s.id.to_bytes(),
            ))
            .unwrap()
            .is_none());
        // by_evidence gone.
        let bye = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        assert!(bye
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                mem.to_be_bytes(),
                s.id.to_bytes(),
            ))
            .unwrap()
            .is_none());
        // chain gone (standalone → tail).
        let chain = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
        assert!(chain
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                s.chain_root.to_bytes(),
                1u32,
            ))
            .unwrap()
            .is_none());
    }

    #[test]
    fn mid_chain_retract_keeps_chain_entry_tail_removes_it() {
        // Build a 2-version chain (f1 → f2 via stateful supersession),
        // retract the mid-chain row f1 and the tail f2, reclaim, and
        // assert: f1's chain entry (version 1) survives as a tombstone
        // while f2's chain entry (version 2, the tail) is removed.
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-chain");
        let o1 = make_entity(&mut db, "o1-chain");
        let o2 = make_entity(&mut db, "o2-chain");
        let p = intern_fact(&mut db, "p_chain", true);
        // One writer channel declaring when each value became true, which is
        // rung 3's channel-identity trigger: f2 supersedes f1, leaving f1
        // mid-chain and f2 the tail. A kind or a `stateful` flag no longer
        // supersedes on its own.
        let mut f1 = fresh_fact(subj, p, o1);
        f1.valid_from_unix_nanos = Some(T0);
        let mut f2 = fresh_fact(subj, p, o2);
        f2.valid_from_unix_nanos = Some(T0 + 1);
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &f2,
            T0 + 1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Confirm chain shape before retract.
        let chain_root = {
            let rtxn = db.read_txn().unwrap();
            statement_get(&rtxn, f2.id).unwrap().unwrap().chain_root
        };

        // Retract both members.
        let wtxn = db.statement_write_txn().unwrap();
        statement_retract(&wtxn, f1.id, TombstoneReason::Retract, T0).unwrap();
        statement_retract(&wtxn, f2.id, TombstoneReason::Retract, T0).unwrap();
        wtxn.commit().unwrap();

        let now = T0 + GRACE;
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, GRACE, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 2);

        let rtxn = db.read_txn().unwrap();
        // Both primary rows gone.
        assert!(statement_get(&rtxn, f1.id).unwrap().is_none());
        assert!(statement_get(&rtxn, f2.id).unwrap().is_none());
        let chain = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
        let sc = test_scope();
        // Mid-chain version 1 entry KEPT (tombstone) to preserve dense
        // 1..=N; tail version 2 entry REMOVED.
        assert!(
            chain
                .get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    chain_root.to_bytes(),
                    1u32
                ))
                .unwrap()
                .is_some(),
            "mid-chain entry must survive as a tombstone"
        );
        assert!(
            chain
                .get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    chain_root.to_bytes(),
                    2u32
                ))
                .unwrap()
                .is_none(),
            "chain-tail entry must be removed"
        );
    }

    #[test]
    fn disabled_grace_is_noop() {
        let (_d, mut db) = open_db();
        let id = create_and_retract(&mut db, "p_disabled");
        let wtxn = db.statement_write_txn().unwrap();
        let summary = reclaim_retracted_statements(&wtxn, 0, T0 + GRACE * 100, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        assert_eq!(summary.scanned, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, id).unwrap().is_some());
    }
}

// ---------------------------------------------------------------------------
// Tests — superseded-statement retention sweep.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod supersession_sweep_tests {
    use super::*;
    use crate::entity::ops::{put_assertion_entity, MentionWrite, OPEN_ASSERTION_ENTITY_TYPE};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::{statement_create, statement_get};
    use crate::tables::entity_mention::{AttributeIntent, MentionPayload};
    use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use crate::tables::scope::RowScope;
    use crate::tables::statement::STATEMENTS_BY_SESSION_TABLE;
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, PredicateId, Statement,
        StatementObject, SubjectRef, INLINE_EVIDENCE_CAP,
    };
    use smallvec::SmallVec;

    const T0: u64 = 1_700_000_000_000_000_000;
    const RETENTION_NS: u64 = 30 * 24 * 60 * 60 * 1_000_000_000;
    const RETENTION_SECONDS: u64 = 30 * 24 * 60 * 60;

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    /// Evidence memories reside in the statement's namespace and space.
    fn seed_evidence_memory(wtxn: &WriteTransaction, id: MemoryId) -> MemoryId {
        let scope = test_scope();
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            brain_core::SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            16,
            T0,
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        id
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let mention = MentionWrite {
            subject: Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            session: brain_core::SessionId::DEFAULT,
            memory_id: brain_core::MemoryId::from_raw(1),
            recorded_at_unix_nanos: 0,
            payload: MentionPayload::new(name, AttributeIntent::Set(Vec::new())),
        };
        let wtxn = db.write_txn().unwrap();
        put_assertion_entity(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            id,
            OPEN_ASSERTION_ENTITY_TYPE,
            brain_core::EntityKind::new("person").as_ref(),
            &mention,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_stateful_fact(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            1, // object: Entity
            1,
            "",
            true, // stateful → auto-supersedes prior fact
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fact_with_evidence(
        subject: EntityId,
        predicate: PredicateId,
        object: EntityId,
        mem: MemoryId,
    ) -> Statement {
        let mut s = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        );
        let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
        sv.push(EvidenceEntry::from_parts(
            mem,
            brain_core::SourceGroup::from_group_id(1),
            0.8,
            T0,
            ExtractorId::from(0),
        ));
        s.evidence = EvidenceRef::Inline(Box::new(sv));
        s
    }

    /// A superseded statement sweep strips every secondary index, including
    /// the session index, while preserving the surviving statement's entries.
    #[test]
    fn sweep_strips_all_secondary_indexes_no_orphans() {
        const SESSION: brain_core::SessionId = brain_core::SessionId(4242);
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-sweep");
        let o1 = make_entity(&mut db, "o1-sweep");
        let o2 = make_entity(&mut db, "o2-sweep");
        let p = intern_stateful_fact(&mut db, "p_sweep");
        let wtxn = db.statement_write_txn().unwrap();
        let mem = seed_evidence_memory(
            &wtxn,
            MemoryId::pack(7, brain_core::SessionId::DEFAULT.into(), 0),
        );
        // One writer channel declaring world time on both claims is rung 3's
        // channel-identity trigger, so f2 supersedes f1: f1 gets
        // superseded_by set and valid_to = f2's valid_from (T0).
        let mut f1 = fact_with_evidence(subj, p, o1, mem);
        f1.valid_from_unix_nanos = Some(T0 - 1);
        let mut f2 = fact_with_evidence(subj, p, o2, mem);
        f2.valid_from_unix_nanos = Some(T0);

        statement_create(&wtxn, test_scope(), SESSION, &f1, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), SESSION, &f2, T0).unwrap();
        wtxn.commit().unwrap();

        // Sweep past retention: cutoff = now - retention = T0, so f1's
        // valid_to (T0) qualifies.
        let now = T0 + RETENTION_NS;
        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            sweep_superseded_statements(&wtxn, RETENTION_SECONDS, now, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 1, "only the superseded f1 is swept");

        let rtxn = db.read_txn().unwrap();
        let sc = test_scope();
        let f1_id = f1.id.to_bytes();

        // Primary row gone; f2 (the live tail) survives.
        assert!(statement_get(&rtxn, f1.id).unwrap().is_none());
        assert!(statement_get(&rtxn, f2.id).unwrap().is_some());

        // by_subject: no orphan for f1 under either current-bit.
        let bys = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        for bit in [0u8, 1u8] {
            assert!(
                bys.get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    subj.to_bytes(),
                    StatementKind::Fact.as_u8(),
                    p.raw(),
                    bit,
                    f1_id,
                ))
                .unwrap()
                .is_none(),
                "by_subject bit={bit} orphan for swept id"
            );
        }
        // by_subject id-ordered twin.
        let bys_id = rtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE).unwrap();
        assert!(
            bys_id
                .get(&(sc.namespace_id, sc.space_id_bytes, subj.to_bytes(), f1_id))
                .unwrap()
                .is_none(),
            "by_subject_id twin orphan for swept id"
        );
        // by_predicate id-ordered twin.
        let byp_id = rtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE).unwrap();
        assert!(
            byp_id
                .get(&(sc.namespace_id, sc.space_id_bytes, p.raw(), f1_id))
                .unwrap()
                .is_none(),
            "by_predicate_id twin orphan for swept id"
        );
        // by_object_entity.
        let byo = rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE).unwrap();
        assert!(
            byo.get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                o1.to_bytes(),
                p.raw(),
                StatementKind::Fact.as_u8(),
                f1_id,
            ))
            .unwrap()
            .is_none(),
            "by_object_entity orphan for swept id"
        );
        // by_evidence.
        let bye = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        assert!(
            bye.get(&(sc.namespace_id, sc.space_id_bytes, mem.to_be_bytes(), f1_id,))
                .unwrap()
                .is_none(),
            "by_evidence orphan for swept id"
        );
        // by_session: the swept statement has no orphan, and the live tail remains listed.
        let by_session = rtxn.open_table(STATEMENTS_BY_SESSION_TABLE).unwrap();
        assert!(
            by_session
                .get(&(sc.namespace_id, sc.space_id_bytes, SESSION.raw(), f1_id))
                .unwrap()
                .is_none(),
            "by_session orphan for swept id"
        );
        assert!(
            by_session
                .get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    SESSION.raw(),
                    f2.id.to_bytes(),
                ))
                .unwrap()
                .is_some(),
            "by_session entry missing for surviving id"
        );
        // Dense-chain invariant: f1 is mid-chain (superseded), so its
        // chain entry (version 1) is KEPT as a tombstone.
        let chain = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
        assert!(
            chain
                .get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    f1.chain_root.to_bytes(),
                    1u32,
                ))
                .unwrap()
                .is_some(),
            "mid-chain entry must survive the sweep to keep 1..=N dense"
        );
    }

    /// `retention_seconds == 0` disables the sweep entirely.
    #[test]
    fn sweep_disabled_is_noop() {
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-noop");
        let o1 = make_entity(&mut db, "o1-noop");
        let o2 = make_entity(&mut db, "o2-noop");
        let p = intern_stateful_fact(&mut db, "p_noop");
        let wtxn = db.statement_write_txn().unwrap();
        let mem = seed_evidence_memory(
            &wtxn,
            MemoryId::pack(9, brain_core::SessionId::DEFAULT.into(), 0),
        );
        let f1 = fact_with_evidence(subj, p, o1, mem);
        let f2 = fact_with_evidence(subj, p, o2, mem);
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f2, T0).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            sweep_superseded_statements(&wtxn, 0, T0 + RETENTION_NS * 100, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        assert_eq!(summary.scanned, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, f1.id).unwrap().is_some());
    }

    /// A dry run counts victims without mutating any table.
    #[test]
    fn sweep_dry_run_counts_without_mutating() {
        let (_d, mut db) = open_db();
        let subj = make_entity(&mut db, "subj-dry");
        let o1 = make_entity(&mut db, "o1-dry");
        let o2 = make_entity(&mut db, "o2-dry");
        let p = intern_stateful_fact(&mut db, "p_dry");
        let wtxn = db.statement_write_txn().unwrap();
        let mem = seed_evidence_memory(
            &wtxn,
            MemoryId::pack(11, brain_core::SessionId::DEFAULT.into(), 0),
        );
        // World time on one channel, so f2 supersedes f1 and leaves a victim
        // for the sweep to count.
        let mut f1 = fact_with_evidence(subj, p, o1, mem);
        f1.valid_from_unix_nanos = Some(T0 - 1);
        let mut f2 = fact_with_evidence(subj, p, o2, mem);
        f2.valid_from_unix_nanos = Some(T0);
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        wtxn.commit().unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f2, T0).unwrap();
        wtxn.commit().unwrap();

        let now = T0 + RETENTION_NS;
        let wtxn = db.statement_write_txn().unwrap();
        let summary =
            sweep_superseded_statements(&wtxn, RETENTION_SECONDS, now, 256, true).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.dry_run_would_delete, 1);
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        assert!(
            statement_get(&rtxn, f1.id).unwrap().is_some(),
            "dry run must not delete"
        );
    }
}

// ---------------------------------------------------------------------------
// Tests — audit-log retention sweep.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod audit_sweep_tests {
    use super::*;
    use crate::audit::ops::{audit_write, resolution_audit_write};
    use crate::tables::audit::{
        output_kind, resolution_outcome, ExtractionAudit, OutputRef, ResolutionAudit,
    };
    use brain_core::{AuditId, EntityId, MemoryId};

    const RETENTION_90D_SECONDS: u64 = 90 * 24 * 60 * 60;
    const DAY_NANOS: u64 = 24 * 60 * 60 * 1_000_000_000;
    /// A "now" far enough from the epoch that "100 days ago" doesn't underflow.
    const NOW: u64 = 1_000 * DAY_NANOS;

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn extraction_row(memory: MemoryId, extractor_id: u32, started_at: u64) -> ExtractionAudit {
        ExtractionAudit::success(
            AuditId::new(),
            memory,
            extractor_id,
            1,
            started_at,
            started_at + 100,
            vec![OutputRef {
                kind: output_kind::ENTITY,
                id: [1u8; 16],
            }],
            [0u8; 32],
        )
    }

    /// An extraction-audit row older than 90 d is swept along with all three
    /// of its index entries; a fresh row (and its index entries) survive.
    #[test]
    fn sweep_removes_expired_extraction_rows_and_all_index_entries() {
        let (_d, db) = open_db();
        let mem_old = MemoryId::pack(0, 1, 1);
        let mem_fresh = MemoryId::pack(0, 2, 1);
        let old = extraction_row(mem_old, 7, NOW - 100 * DAY_NANOS);
        let fresh = extraction_row(mem_fresh, 8, NOW - DAY_NANOS);
        let old_id = old.audit_id_bytes;
        let fresh_id = fresh.audit_id_bytes;

        {
            let wtxn = db.write_txn().unwrap();
            audit_write(&wtxn, &old).unwrap();
            audit_write(&wtxn, &fresh).unwrap();
            wtxn.commit().unwrap();
        }

        {
            let wtxn = db.write_txn().unwrap();
            let summary = sweep_audit_log(&wtxn, RETENTION_90D_SECONDS, NOW, 256, false).unwrap();
            wtxn.commit().unwrap();
            assert_eq!(summary.deleted, 1, "only the >90d extraction row is swept");
        }

        let rtxn = db.read_txn().unwrap();
        // Primary: old gone, fresh survives.
        let primary = rtxn.open_table(EXTRACTOR_AUDIT_TABLE).unwrap();
        assert!(primary.get(&old_id).unwrap().is_none());
        assert!(primary.get(&fresh_id).unwrap().is_some());
        // by_memory: no dangling entry for the old row; fresh entry present.
        let by_mem = rtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE).unwrap();
        assert!(by_mem
            .get(&(mem_old.to_be_bytes(), old_id))
            .unwrap()
            .is_none());
        assert!(by_mem
            .get(&(mem_fresh.to_be_bytes(), fresh_id))
            .unwrap()
            .is_some());
        // by_extractor: old (extractor 7) gone; fresh (extractor 8) present.
        let by_ext = rtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE).unwrap();
        assert!(by_ext.get(&(7u32, old_id)).unwrap().is_none());
        assert!(by_ext.get(&(8u32, fresh_id)).unwrap().is_some());
        // by_time: old started_at key gone; fresh present.
        let by_time = rtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE).unwrap();
        assert!(by_time
            .get(&(NOW - 100 * DAY_NANOS, old_id))
            .unwrap()
            .is_none());
        assert!(by_time.get(&(NOW - DAY_NANOS, fresh_id)).unwrap().is_some());
    }

    /// The resolution-audit table is swept on the same 90 d cutoff.
    #[test]
    fn sweep_removes_expired_resolution_rows() {
        let (_d, db) = open_db();
        let mut old = ResolutionAudit::new(
            AuditId::new(),
            1,
            resolution_outcome::TIER_2_FUZZY,
            0.8,
            NOW - 100 * DAY_NANOS,
        );
        old.resolved_entity_bytes = Some(EntityId::new().to_bytes());
        let fresh = ResolutionAudit::new(
            AuditId::new(),
            1,
            resolution_outcome::TIER_1_EXACT,
            1.0,
            NOW - DAY_NANOS,
        );
        let old_id = old.audit_id_bytes;
        let fresh_id = fresh.audit_id_bytes;

        {
            let wtxn = db.write_txn().unwrap();
            resolution_audit_write(
                &wtxn,
                crate::tables::scope::RowScope::from_bytes(0, [0u8; 16]),
                &old,
            )
            .unwrap();
            resolution_audit_write(
                &wtxn,
                crate::tables::scope::RowScope::from_bytes(0, [0u8; 16]),
                &fresh,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            let summary = sweep_audit_log(&wtxn, RETENTION_90D_SECONDS, NOW, 256, false).unwrap();
            wtxn.commit().unwrap();
            assert_eq!(summary.deleted, 1, "only the >90d resolution row is swept");
        }

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE).unwrap();
        assert!(t.get(&(0u32, [0u8; 16], old_id)).unwrap().is_none());
        assert!(t.get(&(0u32, [0u8; 16], fresh_id)).unwrap().is_some());
    }

    /// A dry run counts victims across both tables without mutating either.
    #[test]
    fn sweep_dry_run_counts_without_deleting() {
        let (_d, db) = open_db();
        let old_ext = extraction_row(MemoryId::pack(0, 3, 1), 9, NOW - 100 * DAY_NANOS);
        let old_res = ResolutionAudit::new(
            AuditId::new(),
            1,
            resolution_outcome::TIER_1_EXACT,
            1.0,
            NOW - 100 * DAY_NANOS,
        );
        let ext_id = old_ext.audit_id_bytes;
        {
            let wtxn = db.write_txn().unwrap();
            audit_write(&wtxn, &old_ext).unwrap();
            resolution_audit_write(
                &wtxn,
                crate::tables::scope::RowScope::from_bytes(0, [0u8; 16]),
                &old_res,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = db.write_txn().unwrap();
        let summary = sweep_audit_log(&wtxn, RETENTION_90D_SECONDS, NOW, 256, true).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.dry_run_would_delete, 2);
        assert_eq!(summary.deleted, 0);
        let rtxn = db.read_txn().unwrap();
        let primary = rtxn.open_table(EXTRACTOR_AUDIT_TABLE).unwrap();
        assert!(
            primary.get(&ext_id).unwrap().is_some(),
            "dry run keeps rows"
        );
    }

    /// `retention_seconds == 0` disables the sweep entirely.
    #[test]
    fn sweep_disabled_is_noop() {
        let (_d, db) = open_db();
        let row = extraction_row(MemoryId::pack(0, 4, 1), 1, NOW - 100 * DAY_NANOS);
        let id = row.audit_id_bytes;
        {
            let wtxn = db.write_txn().unwrap();
            audit_write(&wtxn, &row).unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = db.write_txn().unwrap();
        let summary = sweep_audit_log(&wtxn, 0, NOW, 256, false).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(summary.deleted, 0);
        assert_eq!(summary.scanned, 0);
        let rtxn = db.read_txn().unwrap();
        let primary = rtxn.open_table(EXTRACTOR_AUDIT_TABLE).unwrap();
        assert!(primary.get(&id).unwrap().is_some());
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
