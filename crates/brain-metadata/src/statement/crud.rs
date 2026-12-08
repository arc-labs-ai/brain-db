//! Statement creation + primary-row read + shared invariant helpers.
//!
//! Handles per-op index write paths plus evidence handling: the inline
//! cap, overflow spill, and reverse-index population.

use brain_core::{
    EntityId, EntityTypeId, EvidenceOverflowId, PredicateId, StatementId, StatementKind,
};
use brain_core::{EvidenceEntry, EvidenceRef, Predicate, Statement, StatementObject, SubjectRef};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::statement::{
    cell_index_key, confidence_bucket, evidence_overflow_key, metadata_from_statement,
    statement_from_metadata, tombstone_reason, EvidenceOverflow, StatementMetadata,
    EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVENT_TIME_TABLE,
    STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE, STATEMENTS_BY_SESSION_TABLE,
    STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE, STATEMENTS_TABLE,
    STATEMENT_CHAIN_TABLE, STATEMENT_EMBED_QUEUE_TABLE,
};

use super::resolve::CellEnding;
use super::StatementOpError;
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Read paths.
// ---------------------------------------------------------------------------

/// Fetch a statement by id. Returns `None` if the row doesn't exist.
pub fn statement_get(
    rtxn: &ReadTransaction,
    id: StatementId,
) -> Result<Option<Statement>, StatementOpError> {
    let t = rtxn.open_table(STATEMENTS_TABLE)?;
    let row: Option<StatementMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    let Some(m) = row else {
        return Ok(None);
    };
    statement_from_metadata(&m)
        .ok_or(StatementOpError::DecodeFailed)
        .map(Some)
}

/// Load an evidence-overflow row. Caller passes the id from
/// [`EvidenceRef::Overflow`] and the owning statement's scope.
pub fn evidence_overflow_load(
    rtxn: &ReadTransaction,
    scope: RowScope,
    id: EvidenceOverflowId,
) -> Result<Option<Vec<EvidenceEntry>>, StatementOpError> {
    let t = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let row: Option<EvidenceOverflow> = t
        .get(&evidence_overflow_key(scope, id.to_bytes()))?
        .map(|g| g.value());
    Ok(row.as_ref().map(EvidenceOverflow::to_entries))
}

// ---------------------------------------------------------------------------
// Write paths.
// ---------------------------------------------------------------------------

/// Allocate an `EvidenceOverflow` row from the given entries and return
/// its id. Caller assembles the resulting `EvidenceRef::Overflow(id)`
/// onto the statement passed to [`statement_create`].
///
/// The id is minted here and is therefore not reproducible. A caller that
/// journals the resulting statement must journal `entries` with it: the
/// statement row pins the id, and a replay that has the id but not the
/// entries cannot write the row the statement cites.
pub fn allocate_evidence_overflow(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entries: &[EvidenceEntry],
    now_unix_nanos: u64,
) -> Result<EvidenceOverflowId, StatementOpError> {
    let id = EvidenceOverflowId::new();
    super::evidence::evidence_overflow_put(wtxn, scope, id, entries, now_unix_nanos)?;
    Ok(id)
}

/// Create a new statement.
///
/// Returns the id a caller should treat as the write's result — the incoming
/// claim's own id, or, when the write folded, the id of the claim it was
/// folded into. [`statement_create_resolved`] is the same write and reports
/// how it ended.
pub fn statement_create(
    wtxn: &WriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
    now_unix_nanos: u64,
) -> Result<StatementId, StatementOpError> {
    statement_create_resolved(wtxn, scope, session, s, now_unix_nanos)
        .map(|ending| ending.stored_id(s.id))
}

/// Create a new statement and report how it ended in its cell.
///
/// The claim is resolved against the current claims in its
/// `(subject, predicate)` cell by [`crate::statement::resolve`], which runs
/// the truth ladder over every pair and applies its verdict: the incoming
/// claim becomes current ([`CellEnding::Admitted`], [`CellEnding::Won`]),
/// lands already superseded ([`CellEnding::Lost`]), folds into the claim it
/// re-asserts ([`CellEnding::Folded`]), or joins a contest that leaves no
/// claim in the contested scope current ([`CellEnding::Contested`]). Nothing
/// is refused for conflicting, and nothing is deleted.
///
/// An `Event` is append-only by kind: it carries a point in time rather than a
/// cell value, so it is inserted without resolution and is `Admitted`, or
/// `Folded` into the event already on record for the same occurrence.
///
/// Every memory subject and evidence memory must reside in `scope`, including
/// evidence stored in overflow. Missing and non-resident memories both return
/// [`StatementOpError::UnknownEvidenceMemory`]. Soft-forgotten resident memories
/// remain eligible as subjects and evidence. Object references must also
/// reside in `scope` and may name rows written in the same transaction.
pub fn statement_create_resolved(
    wtxn: &WriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
    now_unix_nanos: u64,
) -> Result<CellEnding, StatementOpError> {
    validate_statement_shape(s)?;

    // Entity subjects must reside in scope. Memory subjects are checked with
    // evidence below; they bypass the entity resolution ladder. Pending
    // subjects are not supported.
    let subject_entity: Option<EntityId> = match s.subject {
        SubjectRef::Entity(e) => Some(e),
        SubjectRef::Memory(_) => None,
        SubjectRef::Pending(_) => {
            return Err(StatementOpError::InvalidArgument(
                "pending subjects are not supported as statement subjects",
            ));
        }
    };
    if let Some(e) = subject_entity {
        if entity_type_in_scope(wtxn, scope, e)?.is_none() {
            return Err(StatementOpError::UnknownSubject(e));
        }
    }

    // Resolution may fold evidence into an existing claim without inserting
    // the incoming statement. Its memory subject and every citation must
    // belong to this space before the cell can change.
    require_resident_memories(wtxn, scope, s)?;

    // Predicate must be registered. Validate against its constraints.
    let pred = predicate_get_via(wtxn, s.predicate)?
        .ok_or(StatementOpError::UnknownPredicate(s.predicate.raw()))?;
    validate_against_predicate(wtxn, scope, s, &pred)?;

    // ID uniqueness.
    {
        let t = wtxn.open_table(STATEMENTS_TABLE)?;
        if t.get(&s.id.to_bytes())?.is_some() {
            return Err(StatementOpError::AlreadyExists(s.id));
        }
    }

    // Confidence aggregation hookup. Recompute the statement's
    // confidence via noisy-OR iff inline evidence carries per-entry
    // metadata. Wire callers send EvidenceRef::Inline with
    // `confidence_milli = 0` (per-evidence metadata dropped on the
    // wire); in-process callers (extractors / unit tests) populate the
    // field.
    //
    // No predicate-bucket re-key here: this is a fresh insert, and
    // `insert_new_statement` below indexes it under the just-aggregated
    // confidence. Re-keying applies only to *later* confidence changes
    // on a live row (the confidence sweep and the FORGET cascade), which
    // call `rekey_predicate_index`.
    let mut to_insert = s.clone();
    recompute_confidence_from_evidence(wtxn, scope, &mut to_insert, now_unix_nanos)?;

    if s.kind == StatementKind::Event {
        // An Event is append-only and carries its own occurrence time, which
        // the resolution ladder never reads: two events are two occurrences
        // even when they name one object, so they do not resolve against each
        // other and an Event enters no cell. Idempotency is therefore decided
        // here. A transient extractor failure re-runs the whole pipeline and
        // re-applies rows already committed, so an Event already on record
        // for the same object at the same occurrence time is that retry and
        // the create is a no-op returning the row already stored. A different
        // object, or the same object at a different time, is a new
        // occurrence.
        if let Some(subject) = subject_entity {
            if let Some(existing) = current_event_for_occurrence(wtxn, scope, subject, &to_insert)?
            {
                return Ok(CellEnding::Folded { into: existing });
            }
        }
        to_insert.currency = brain_core::Currency::Current;
        to_insert.state_since_unix_nanos = now_unix_nanos;
        insert_new_statement(wtxn, scope, session, &to_insert)?;
        return Ok(CellEnding::Admitted);
    }

    let kind_single = crate::schema::kind::kind_supersedes_w(wtxn, s.kind)?;
    super::resolve::resolve_cell(
        wtxn,
        scope,
        session,
        &to_insert,
        &pred,
        kind_single,
        now_unix_nanos,
    )
}

/// The schema version a new statement stores: a request that names none (0)
/// gets version 1, and any other value is stored as requested.
#[must_use]
pub const fn statement_schema_version(requested: u32) -> u32 {
    if requested == 0 {
        1
    } else {
        requested
    }
}

// ---------------------------------------------------------------------------
// Internal helpers (shared with sibling modules via `pub(super)`).
// ---------------------------------------------------------------------------

/// Half-open validity interval `[from, to)` for a claim. An unset
/// `valid_from` defaults to `extracted_at` (the claim became true no later
/// than when it was ingested); an unset `valid_to` is open-ended.
pub(super) fn fact_validity_interval(s: &Statement) -> (u64, u64) {
    let from = s.valid_from_unix_nanos.unwrap_or(s.extracted_at_unix_nanos);
    let to = s.valid_to_unix_nanos.unwrap_or(u64::MAX);
    (from, to)
}

/// Whether two claims' validity intervals overlap. Uses half-open
/// `[from, to)` semantics, so sequential claims (`old.valid_to ==
/// new.valid_from`, or `old.valid_to < new.valid_from`) do not overlap, while
/// a still-open `valid_to = None` claim overlaps any later one.
///
/// This decides which pairs the ladder is asked about, never the outcome of a
/// pair: two claims over disjoint intervals are not two values of one cell at
/// one time.
pub(super) fn fact_intervals_overlap(a: &Statement, b: &Statement) -> bool {
    let (a_from, a_to) = fact_validity_interval(a);
    let (b_from, b_to) = fact_validity_interval(b);
    a_from < b_to && b_from < a_to
}

/// Per-kind invariants validated before any storage access.
/// The current Event already recording `s`'s occurrence — the same object at
/// the same `event_at` — in `s`'s `(subject, predicate)` cell, if one exists.
///
/// Matching on object and occurrence time together is what keeps legitimate
/// accumulation: two events at different times, and two different objects at
/// one time, are distinct occurrences and never collapse.
fn current_event_for_occurrence(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: EntityId,
    s: &Statement,
) -> Result<Option<StatementId>, StatementOpError> {
    let cell = super::resolve::load_current_cell(wtxn, scope, subject, s.predicate, s.kind)?;
    Ok(cell
        .into_iter()
        .find(|c| {
            c.id != s.id && c.object == s.object && c.event_at_unix_nanos == s.event_at_unix_nanos
        })
        .map(|c| c.id))
}

pub(super) fn validate_statement_shape(s: &Statement) -> Result<(), StatementOpError> {
    if !(0.0..=1.0).contains(&s.confidence) || s.confidence.is_nan() {
        return Err(StatementOpError::InvalidArgument(
            "confidence must be in [0, 1] and not NaN",
        ));
    }
    match s.kind {
        // An Event MAY carry no distinct event_at: a dateless or same-day action
        // (whose only resolved date equals the memory's own message anchor) still
        // IS an event — it happened at a time we simply couldn't pin to a distinct
        // calendar date. Storing it as an Event with `event_at = None` keeps the
        // temporal role available so the read answers "when" from the evidence
        // memory's own `occurred_at`, instead of losing the fact by demoting it to
        // a timeless Fact. Only a NON-Event is forbidden a time.
        StatementKind::Event => {
            // Events are point-in-time, not validity ranges: they carry
            // event_at (or nothing), never valid_from / valid_to.
            if s.valid_from_unix_nanos.is_some() || s.valid_to_unix_nanos.is_some() {
                return Err(StatementOpError::InvalidArgument(
                    "Event may not set valid_from_unix_nanos / valid_to_unix_nanos",
                ));
            }
        }
        _ => {
            if s.event_at_unix_nanos.is_some() {
                return Err(StatementOpError::InvalidArgument(
                    "only Event may set event_at_unix_nanos",
                ));
            }
        }
    }
    if let (Some(from), Some(to)) = (s.valid_from_unix_nanos, s.valid_to_unix_nanos) {
        if from > to {
            return Err(StatementOpError::InvalidArgument(
                "valid_from must be <= valid_to",
            ));
        }
    }
    Ok(())
}

/// Enforce predicate constraints and object reference residence.
fn validate_against_predicate(
    wtxn: &WriteTransaction,
    scope: RowScope,
    s: &Statement,
    p: &Predicate,
) -> Result<(), StatementOpError> {
    if let Some(want_kind) = p.kind_constraint {
        if want_kind != s.kind {
            return Err(StatementOpError::InvalidArgument(
                "statement kind violates predicate kind_constraint",
            ));
        }
    }
    // object_type_constraint_byte: 0 = any; else 1=Entity / 2=Value
    // / 3=Memory / 4=Statement (matches StatementObject::discriminant()
    // offset by 1).
    if p.object_type_constraint_byte != 0 {
        let want = p.object_type_constraint_byte;
        let got = s.object.discriminant() + 1;
        if want != got {
            return Err(StatementOpError::InvalidArgument(
                "statement object variant violates predicate object_type_constraint",
            ));
        }
    }
    // A declared `subject: Entity<Type>` domain pins which kind of thing
    // may carry this predicate. `0` = undeclared, which is every schema
    // written before the field existed, so this check is inert unless a
    // schema opts in.
    //
    // Only an Entity subject is checked. A `Memory` or `Pending` subject
    // has no entity type to compare, and rejecting those would break the
    // extractor's normal two-phase write (pending subject now, resolved
    // entity later) for every predicate that declares a domain.
    if p.subject_entity_type_id != 0 {
        if let SubjectRef::Entity(eid) = s.subject {
            let actual = entity_type_in_scope(wtxn, scope, eid)?
                .ok_or(StatementOpError::UnknownSubject(eid))?;
            if actual.raw() != p.subject_entity_type_id {
                return Err(StatementOpError::SubjectEntityTypeMismatch {
                    entity: eid,
                    expected: EntityTypeId::from(p.subject_entity_type_id),
                    actual,
                });
            }
        }
    }
    match s.object {
        StatementObject::Entity(id) => {
            let actual = entity_type_in_scope(wtxn, scope, id)?
                .ok_or(StatementOpError::UnknownObjectEntity(id))?;
            if p.object_entity_type_id != 0 && actual.raw() != p.object_entity_type_id {
                return Err(StatementOpError::ObjectEntityTypeMismatch {
                    entity: id,
                    expected: EntityTypeId::from(p.object_entity_type_id),
                    actual,
                });
            }
        }
        StatementObject::Memory(id) => {
            let memories = wtxn.open_table(MEMORIES_TABLE)?;
            let row = memories.get(&id.to_be_bytes())?;
            if !row.is_some_and(|row| memory_in_scope(&row.value(), scope)) {
                return Err(StatementOpError::InvalidArgument("object memory not found"));
            }
        }
        StatementObject::Statement(id) => {
            let statements = wtxn.open_table(STATEMENTS_TABLE)?;
            let row = statements.get(&id.to_bytes())?;
            if !row.is_some_and(|row| row.value().scope() == scope) {
                return Err(StatementOpError::NotFound(id));
            }
        }
        StatementObject::Value(_) => {}
    }
    Ok(())
}

/// Insert a fresh statement row + every secondary index in one call.
/// Used by both `statement_create` (root path) and `statement_supersede`
/// (new-statement path).
pub(super) fn insert_new_statement(
    wtxn: &WriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
) -> Result<(), StatementOpError> {
    // Explicit supersession also inserts through this path. No statement or
    // subject or reverse-evidence index entry may name a foreign memory.
    require_resident_memories(wtxn, scope, s)?;
    write_statement_rows(wtxn, scope, session, s)
}

/// Write a new statement's primary row and every secondary index: subject,
/// subject-id, cell, predicate, predicate-id, session, object entity, event
/// time, evidence, chain and the embed queue. The caller has already proved
/// that every memory the statement names resides in `scope`.
pub fn write_statement_rows(
    wtxn: &WriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
) -> Result<(), StatementOpError> {
    let mut m = metadata_from_statement(s, scope);
    // Stamp the real per-utterance session onto the row (the brain-core
    // `Statement` has no session slot, so `metadata_from_statement`
    // defaulted it to 0). Session is a grouping column, never a key.
    m.session_id = session.raw();
    let ns = scope.namespace_id;
    let ag = scope.space_id_bytes;

    // 1. Primary row.
    {
        let mut t = wtxn.open_table(STATEMENTS_TABLE)?;
        t.insert(&m.statement_id_bytes, &m)?;
    }

    // 2. by_subject — for resolved-entity AND memory subjects (skip only
    // pending). Memory subjects must be indexed so "statements about
    // memory M" (e.g. the forget cascade) can find them; entity and
    // memory ids occupy disjoint byte spaces so they share the key.
    if m.subject_kind != 1 {
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        t.insert(
            &(
                ns,
                ag,
                m.subject_entity_bytes,
                m.kind,
                m.predicate_id,
                m.is_current,
                m.statement_id_bytes,
            ),
            &m.statement_id_bytes,
        )?;
        // Immutable id-ordered twin used for keyset pagination resume. Its
        // key carries no mutable column, so a later supersession /
        // confidence recompute never relocates the row out from under a
        // paging cursor.
        let mut t = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        t.insert(&(ns, ag, m.subject_entity_bytes, m.statement_id_bytes), &())?;
        // The cell index. A claim joins its `(subject, predicate)` cell on
        // the same write that creates it, because a cell the index does not
        // hold reads as a cell that does not exist.
        cell_index_insert(
            wtxn,
            scope,
            m.subject_entity_bytes,
            m.predicate_id,
            m.is_current,
            &m.statement_id_bytes,
        )?;
    }

    // 3. by_predicate — the bucket index holds current rows only, so a claim
    // inserted already superseded or contested never enters it.
    {
        if m.is_current != 0 {
            let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
            t.insert(
                &(
                    ns,
                    ag,
                    m.predicate_id,
                    m.kind,
                    confidence_bucket(m.confidence),
                    m.statement_id_bytes,
                ),
                &m.statement_id_bytes,
            )?;
        }
        // Immutable id-ordered twin (see the by_subject_id note above). Every
        // row is reachable here whatever its state, because a paging cursor
        // over ids must not skip a row that changed state mid-walk.
        let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
        t.insert(&(ns, ag, m.predicate_id, m.statement_id_bytes), &())?;
    }

    // 4. by_session — every statement, session 0 included. A row with no
    // session is indexed under 0 so a scan for one session can never reach it.
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_SESSION_TABLE)?;
        t.insert(&(ns, ag, m.session_id, m.statement_id_bytes), &())?;
    }

    // 5. by_object_entity — only if object is Entity.
    if let StatementObject::Entity(eid) = &s.object {
        let mut t = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
        t.insert(
            &(ns, ag, eid.to_bytes(), m.kind, m.statement_id_bytes),
            &m.statement_id_bytes,
        )?;
    }

    // 6. by_event_time — only for Events.
    if s.kind == StatementKind::Event {
        if let Some(event_at) = s.event_at_unix_nanos {
            let mut t = wtxn.open_table(STATEMENTS_BY_EVENT_TIME_TABLE)?;
            t.insert(
                &(
                    ns,
                    ag,
                    event_at,
                    m.subject_entity_bytes,
                    m.statement_id_bytes,
                ),
                &m.statement_id_bytes,
            )?;
        }
    }

    // 7. by_evidence (one per memory).
    {
        let mut t = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
        match &s.evidence {
            EvidenceRef::Inline(entries) => {
                for e in entries.iter() {
                    t.insert(
                        &(ns, ag, e.memory_id.to_be_bytes(), m.statement_id_bytes),
                        &(),
                    )?;
                }
            }
            EvidenceRef::Overflow(id) => {
                // Walk the overflow row to populate the reverse index.
                let ot = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
                let row: Option<EvidenceOverflow> = ot
                    .get(&evidence_overflow_key(scope, id.to_bytes()))?
                    .map(|g| g.value());
                let Some(over) = row else {
                    return Err(StatementOpError::InvalidArgument(
                        "evidence overflow id references missing row",
                    ));
                };
                for mid in &over.memory_ids {
                    t.insert(&(ns, ag, *mid, m.statement_id_bytes), &())?;
                }
            }
        }
    }

    // 7. chain.
    {
        let mut t = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        t.insert(
            &(ns, ag, m.chain_root_bytes, m.version),
            &m.statement_id_bytes,
        )?;
    }

    // 8. embed queue. The per-shard StatementEmbedWorker drains this
    // table, embeds (subject + predicate + object) text, and writes
    // the vector into StatementHnswIndex. Enqueuing here (rather than
    // in an in-memory channel) means the worker survives crashes:
    // an extractor commit followed by an immediate restart still has
    // the queue row waiting. Tombstone removes the row so a doomed
    // statement never reaches the HNSW.
    {
        let mut t = wtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE)?;
        t.insert(&m.statement_id_bytes, &s.extracted_at_unix_nanos)?;
    }

    // Defensive: tombstoned-status field. New rows aren't tombstoned;
    // assert here lets a unit test catch caller mis-use.
    debug_assert_eq!(m.tombstoned, 0, "new statement must not be tombstoned");
    debug_assert_eq!(
        m.tombstone_reason,
        tombstone_reason::NOT_TOMBSTONED,
        "new statement tombstone_reason must be 0"
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// `statements_by_predicate` lifecycle helpers.
//
// Invariant: the predicate-bucket index holds an entry
// `(predicate_id, kind, confidence_bucket) -> statement_id` only for
// statements that are **current and not tombstoned**, bucketed by their
// current confidence. The index stores a single id per key
// (last-writer-wins when two live statements land in the same bucket),
// so every mutation here is ownership-guarded: we only touch a key that
// currently points at *this* statement, never evicting a bucket-sharing
// sibling.
//
// Obligations across the statement lifecycle:
//   - create / insert_new_statement: insert (live row)
//   - confidence recompute on a live row (confidence sweep, FORGET
//     cascade evidence-drop): `rekey_predicate_index`
//   - supersede of the old row / tombstone / retract (row leaves the
//     live set): `remove_from_predicate_index`
//   - physical reclamation: the row (and every index entry) is already
//     gone by tombstone time; reclaim strips defensively.
// ---------------------------------------------------------------------------

/// Remove a statement's `statements_by_predicate` entry when it leaves
/// the live set (tombstone, retract, or the old row of a supersede).
/// Ownership-guarded: a no-op unless the bucket currently points at this
/// statement, so a bucket-sharing sibling is never evicted.
pub fn remove_from_predicate_index(
    wtxn: &WriteTransaction,
    scope: RowScope,
    predicate_id: u32,
    kind: u8,
    confidence: f32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
    let key = (
        scope.namespace_id,
        scope.space_id_bytes,
        predicate_id,
        kind,
        confidence_bucket(confidence),
        *statement_id_bytes,
    );
    if t.get(&key)?.map(|g| g.value()).as_ref() == Some(statement_id_bytes) {
        t.remove(&key)?;
    }
    Ok(())
}

/// Strip a statement's `statements_by_session` entry. Called when the row
/// is physically reclaimed; a tombstoned or superseded statement keeps its
/// entry, because it still belongs to the session it was extracted in.
pub fn remove_from_session_index(
    wtxn: &WriteTransaction,
    scope: RowScope,
    session_id: u64,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_SESSION_TABLE)?;
    t.remove(&(
        scope.namespace_id,
        scope.space_id_bytes,
        session_id,
        *statement_id_bytes,
    ))?;
    Ok(())
}

/// Count primary statement rows that name `predicate_id`, capped at `limit`.
/// The question is not whether live data exists, but whether removing the
/// predicate registry row would leave a row unable to name its predicate.
/// Tombstoned statements still name it because statement history and listings
/// that include tombstones read them, and a soft-FORGET restore inside the
/// grace window can un-tombstone them. The namespace is irrelevant: a
/// statement's namespace need not match the namespace that coined its
/// predicate, so filtering on it could green-light an unsafe drop. Predicate
/// ids are globally unique, making the id alone sufficient and correct. The
/// primary table is scanned because the predicate index holds only live rows;
/// tombstoning removes entries that still need the predicate name.
pub fn statement_reference_count_by_predicate(
    wtxn: &WriteTransaction,
    predicate_id: PredicateId,
    limit: usize,
) -> Result<usize, StatementOpError> {
    if limit == 0 {
        return Ok(0);
    }
    let want = predicate_id.raw();
    let primary = wtxn.open_table(STATEMENTS_TABLE)?;
    let mut count = 0usize;
    for entry in primary.iter()? {
        let (_sid, v) = entry?;
        let row = v.value();
        if row.predicate_id != want {
            continue;
        }
        count += 1;
        if count >= limit {
            break;
        }
    }
    Ok(count)
}

/// Whether any statement row in any namespace or space names `predicate_id`.
/// This is the existence form of [`statement_reference_count_by_predicate`],
/// so tombstones and namespace-independent references have the same safety
/// meaning everywhere.
pub fn statement_any_reference_by_predicate(
    wtxn: &WriteTransaction,
    predicate_id: PredicateId,
) -> Result<bool, StatementOpError> {
    Ok(statement_reference_count_by_predicate(wtxn, predicate_id, 1)? > 0)
}

/// Re-key a still-current statement's predicate-bucket entry after its
/// confidence changed. No-op when the coarse bucket is unchanged — this
/// is the index-churn gate that mirrors the >0.05 confidence threshold
/// callers apply before recomputing (a >0.05 drift that stays in one
/// bucket rewrites the row but not the index). Ownership-guarded on the
/// old key like [`remove_from_predicate_index`].
pub fn rekey_predicate_index(
    wtxn: &WriteTransaction,
    scope: RowScope,
    predicate_id: u32,
    kind: u8,
    old_confidence: f32,
    new_confidence: f32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let old_bucket = confidence_bucket(old_confidence);
    let new_bucket = confidence_bucket(new_confidence);
    if old_bucket == new_bucket {
        return Ok(());
    }
    let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
    let old_key = (
        scope.namespace_id,
        scope.space_id_bytes,
        predicate_id,
        kind,
        old_bucket,
        *statement_id_bytes,
    );
    if t.get(&old_key)?.map(|g| g.value()).as_ref() == Some(statement_id_bytes) {
        t.remove(&old_key)?;
    }
    t.insert(
        &(
            scope.namespace_id,
            scope.space_id_bytes,
            predicate_id,
            kind,
            new_bucket,
            *statement_id_bytes,
        ),
        statement_id_bytes,
    )?;
    Ok(())
}

/// Insert a statement's `statements_by_predicate` entry when it (re-)joins
/// the live set — the FORGET-cascade revert path re-activating a row it
/// tombstoned. Bucketed by `confidence`. Mirrors the create-path insert in
/// `insert_new_statement` step 3. Idempotent: re-inserting the same key
/// is a redb overwrite of an identical value.
pub fn add_to_predicate_index(
    wtxn: &WriteTransaction,
    scope: RowScope,
    predicate_id: u32,
    kind: u8,
    confidence: f32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
    t.insert(
        &(
            scope.namespace_id,
            scope.space_id_bytes,
            predicate_id,
            kind,
            confidence_bucket(confidence),
            *statement_id_bytes,
        ),
        statement_id_bytes,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The cell index.
// ---------------------------------------------------------------------------
//
// A cell is one `(subject, predicate)`. Four operations keep the index
// truthful, and every write path that moves a statement's subject,
// predicate, currency or existence owes one of them.

/// Enter a claim into its `(subject, predicate)` cell.
pub fn cell_index_insert(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_bytes: [u8; 16],
    predicate_id: u32,
    is_current: u8,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    t.insert(
        &cell_index_key(
            scope,
            subject_bytes,
            predicate_id,
            is_current,
            *statement_id_bytes,
        ),
        statement_id_bytes,
    )?;
    Ok(())
}

/// Remove a claim from its cell, whichever `is_current` half it sits in.
///
/// Both halves are removed unconditionally: a reclamation that ran before a
/// pending currency flip committed would otherwise leave the claim in the
/// cell with no primary row behind it, and a cell naming a statement that is
/// gone is the one state a lookup cannot tell apart from a displaced claim.
pub fn cell_index_remove(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_bytes: [u8; 16],
    predicate_id: u32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    for bit in [0u8, 1u8] {
        t.remove(&cell_index_key(
            scope,
            subject_bytes,
            predicate_id,
            bit,
            *statement_id_bytes,
        ))?;
    }
    Ok(())
}

/// Move a claim's cell row between the `is_current` halves of its own cell.
///
/// The bit is a pre-filter, so a stale one costs a primary read and can never
/// change an answer — but it is kept truthful anyway, because a reader that
/// pays for the pre-filter must get the narrowing it paid for.
pub fn cell_index_set_current(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_bytes: [u8; 16],
    predicate_id: u32,
    is_current: u8,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    let mut t = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let other = u8::from(is_current == 0);
    t.remove(&cell_index_key(
        scope,
        subject_bytes,
        predicate_id,
        other,
        *statement_id_bytes,
    ))?;
    t.insert(
        &cell_index_key(
            scope,
            subject_bytes,
            predicate_id,
            is_current,
            *statement_id_bytes,
        ),
        statement_id_bytes,
    )?;
    Ok(())
}

/// Move a claim from one subject's cell to another's, keeping the predicate.
///
/// An entity merge re-points a statement's subject, which re-keys its cell:
/// the claim leaves the merged entity's cell and joins the survivor's. A
/// reroute that skips this leaves the survivor's cell short a claim, and a
/// cell short a claim answers with a value that is not the subject's.
pub fn cell_index_resubject(
    wtxn: &WriteTransaction,
    scope: RowScope,
    from_subject_bytes: [u8; 16],
    to_subject_bytes: [u8; 16],
    predicate_id: u32,
    is_current: u8,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    cell_index_remove(
        wtxn,
        scope,
        from_subject_bytes,
        predicate_id,
        statement_id_bytes,
    )?;
    cell_index_insert(
        wtxn,
        scope,
        to_subject_bytes,
        predicate_id,
        is_current,
        statement_id_bytes,
    )
}

/// Flip a statement's `by_subject` index entry from non-current
/// (`is_current = 0`) back to current (`1`). The inverse of
/// `flip_by_subject_to_noncurrent`, used by the FORGET-cascade revert
/// path when it un-tombstones a row.
///
/// Flips the cell index's pre-filter bit with it: both structures carry the
/// bit, and only one of them deciding would leave the narrowing a cell reader
/// asked for disagreeing with the row it reads.
pub fn flip_by_subject_to_current(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_entity_bytes: [u8; 16],
    kind: u8,
    predicate_id: u32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    {
        let mut bys = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        bys.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            subject_entity_bytes,
            kind,
            predicate_id,
            0u8,
            *statement_id_bytes,
        ))?;
        bys.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                subject_entity_bytes,
                kind,
                predicate_id,
                1u8,
                *statement_id_bytes,
            ),
            statement_id_bytes,
        )?;
    }
    cell_index_set_current(
        wtxn,
        scope,
        subject_entity_bytes,
        predicate_id,
        1,
        statement_id_bytes,
    )?;
    Ok(())
}

/// Recompute a statement's confidence via noisy-OR over its evidence,
/// **iff** the evidence carries per-entry metadata. Wire callers send
/// `EvidenceRef::Inline` with `confidence_milli = 0` (per-entry metadata
/// dropped on the wire), so this is a no-op for them; in-process callers
/// (extractors / tests) populate the field. Shared by `statement_create`
/// and `statement_supersede` so the aggregation hookup lives in one
/// place.
pub(super) fn recompute_confidence_from_evidence(
    wtxn: &WriteTransaction,
    scope: RowScope,
    stmt: &mut Statement,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    if evidence_has_per_entry_metadata(wtxn, scope, &stmt.evidence)? {
        let entries = resolve_evidence_entries(wtxn, scope, &stmt.evidence)?;
        stmt.confidence = brain_core::aggregate_confidence(
            &entries,
            now_unix_nanos,
            stmt.kind,
            &brain_core::ConfidenceConfig::default_v1(),
        );
    }
    Ok(())
}

/// Flip a statement's `by_subject` index entry from current (`is_current
/// = 1`) to non-current (`0`). Shared by `statement_tombstone` and the
/// old-row path of `statement_supersede` — the deactivation flip is the
/// same in both.
///
/// The claim stays in its cell and only changes half: a displaced claim is
/// what tells a cell that was emptied apart from a cell that never existed.
pub(super) fn flip_by_subject_to_noncurrent(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_entity_bytes: [u8; 16],
    kind: u8,
    predicate_id: u32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    {
        let mut bys = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        bys.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            subject_entity_bytes,
            kind,
            predicate_id,
            1u8,
            *statement_id_bytes,
        ))?;
        bys.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                subject_entity_bytes,
                kind,
                predicate_id,
                0u8,
                *statement_id_bytes,
            ),
            statement_id_bytes,
        )?;
    }
    cell_index_set_current(
        wtxn,
        scope,
        subject_entity_bytes,
        predicate_id,
        0,
        statement_id_bytes,
    )?;
    Ok(())
}

/// True iff any inline evidence entry carries per-entry metadata
/// (`confidence_milli > 0`). Overflow rows are assumed to carry full
/// metadata (the four parallel vectors store confidence_milli per
/// entry). Noisy-OR aggregation gates on this signal — see the design
/// note in `statement_create`.
pub(super) fn evidence_has_per_entry_metadata(
    wtxn: &WriteTransaction,
    scope: RowScope,
    evidence: &EvidenceRef,
) -> Result<bool, StatementOpError> {
    match evidence {
        EvidenceRef::Inline(entries) => Ok(entries.iter().any(|e| e.confidence_milli > 0)),
        EvidenceRef::Overflow(id) => {
            let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let row: Option<EvidenceOverflow> = t
                .get(&evidence_overflow_key(scope, id.to_bytes()))?
                .map(|g| g.value());
            let Some(over) = row else {
                return Ok(false);
            };
            Ok(over.confidences_milli.iter().any(|&c| c > 0))
        }
    }
}

/// Materialise the `EvidenceEntry` slice an evidence ref refers to.
/// Inline → clone; Overflow → load + project the four parallel vectors.
pub(super) fn resolve_evidence_entries(
    wtxn: &WriteTransaction,
    scope: RowScope,
    evidence: &EvidenceRef,
) -> Result<Vec<EvidenceEntry>, StatementOpError> {
    match evidence {
        EvidenceRef::Inline(entries) => Ok(entries.to_vec()),
        EvidenceRef::Overflow(id) => {
            let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let row: Option<EvidenceOverflow> = t
                .get(&evidence_overflow_key(scope, id.to_bytes()))?
                .map(|g| g.value());
            let Some(over) = row else {
                return Err(StatementOpError::InvalidArgument(
                    "evidence overflow id references missing row",
                ));
            };
            Ok(over.to_entries())
        }
    }
}

/// Memory subjects and citations must belong to the statement's namespace
/// and space, regardless of forget flags. Absent and non-resident memories
/// produce the same refusal naming only the supplied memory id (I5).
fn require_resident_memories(
    wtxn: &WriteTransaction,
    scope: RowScope,
    statement: &Statement,
) -> Result<(), StatementOpError> {
    let entries = resolve_evidence_entries(wtxn, scope, &statement.evidence)?;
    let subject = match statement.subject {
        SubjectRef::Memory(id) => Some(id),
        _ => None,
    };
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    for id in subject
        .into_iter()
        .chain(entries.into_iter().map(|entry| entry.memory_id))
    {
        let row = memories.get(&id.to_be_bytes())?;
        if !row.is_some_and(|row| memory_in_scope(&row.value(), scope)) {
            return Err(StatementOpError::UnknownEvidenceMemory(id));
        }
    }
    Ok(())
}

fn memory_in_scope(memory: &MemoryMetadata, scope: RowScope) -> bool {
    memory.namespace_id == scope.namespace_id && memory.space_id_bytes == scope.space_id_bytes
}

/// Read through the caller's write transaction so earlier writes are visible.
/// For each reference, a missing entity and an entity outside the writing scope
/// both yield `None` and lead to the same refusal with the same requested ID.
fn entity_type_in_scope(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<Option<EntityTypeId>, StatementOpError> {
    use crate::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let t = wtxn.open_table(ENTITIES_TABLE)?;
    let row: Option<EntityMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    Ok(row
        .filter(|r| r.scope() == scope)
        .map(|r| EntityTypeId::from(r.entity_type_id)))
}

fn predicate_get_via(
    wtxn: &WriteTransaction,
    id: PredicateId,
) -> Result<Option<Predicate>, StatementOpError> {
    use crate::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
    let t = wtxn.open_table(PREDICATES_TABLE)?;
    let row: Option<PredicateDefinition> = t.get(&id.raw())?.map(|g| g.value());
    Ok(row.as_ref().map(PredicateDefinition::to_predicate))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::super::list::{statement_history, statement_list, StatementListFilter};
    use super::super::supersede::statement_supersede;
    use super::super::tombstone::statement_tombstone;
    use super::*;
    use crate::schema::predicate::predicate_intern;
    use crate::schema::predicate::predicate_set_volatile;
    use crate::test_support as resident_memory;
    use brain_core::{Entity, EntityType, StatementValue, TombstoneReason, INLINE_EVIDENCE_CAP};
    use brain_core::{MemoryId, SessionId};
    use smallvec::SmallVec;

    const T0: u64 = 1_700_000_000_000_000_000;

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn put_memory(
        wtxn: &WriteTransaction,
        scope: RowScope,
        id: MemoryId,
    ) -> crate::tables::memory::MemoryMetadata {
        use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};

        let memory = MemoryMetadata::new_active(
            id,
            brain_core::NamespaceId::from(scope.namespace_id),
            scope.space_id_bytes.into(),
            SessionId::DEFAULT,
            0,
            1,
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            T0,
        );
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), &memory)
            .unwrap();
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        memory
    }

    fn cite_memory(statement: &mut Statement, id: MemoryId) {
        let mut entries = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
        entries.push(EvidenceEntry {
            memory_id: id,
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: brain_core::ExtractorId::from(0),
        });
        statement.evidence = EvidenceRef::Inline(Box::new(entries));
    }

    fn memory_refusal(wtxn: &WriteTransaction, statement: &Statement, id: MemoryId) -> String {
        let error =
            statement_create(wtxn, test_scope(), SessionId::DEFAULT, statement, T0).unwrap_err();
        assert!(matches!(error, StatementOpError::UnknownEvidenceMemory(found) if found == id));
        let message = error.to_string();
        assert_eq!(message, format!("evidence memory {id:?} not found"));
        assert!(!message.contains("statement not found"));
        assert!(!message.contains(&format!("{:?}", statement.id)));
        assert!(wtxn
            .open_table(STATEMENTS_TABLE)
            .unwrap()
            .get(&statement.id.to_bytes())
            .unwrap()
            .is_none());
        message
    }

    #[test]
    fn statement_schema_version_defaults_zero_to_one() {
        assert_eq!(statement_schema_version(0), 1);
        assert_eq!(statement_schema_version(1), 1);
        assert_eq!(statement_schema_version(5), 5);
    }

    #[test]
    fn absent_and_non_resident_evidence_have_identical_refusals() {
        for overflow in [false, true] {
            let (_dir, mut db) = open_db();
            let subject = make_entity(&mut db, "subject");
            let object = make_entity(&mut db, "object");
            let predicate = intern_fact_entity_pred(&mut db, "evidence_residence");
            let memory = MemoryId::from_raw(41);
            let mut statement = fresh_fact(subject, predicate, object);
            cite_memory(&mut statement, memory);
            let wtxn = db.write_txn().unwrap();
            if overflow {
                let entries =
                    resolve_evidence_entries(&wtxn, test_scope(), &statement.evidence).unwrap();
                statement.evidence = EvidenceRef::Overflow(
                    allocate_evidence_overflow(&wtxn, test_scope(), &entries, T0).unwrap(),
                );
            }
            let absent = memory_refusal(&wtxn, &statement, memory);
            for foreign in [
                RowScope::from_bytes(test_scope().namespace_id, [0xCD; 16]),
                RowScope::from_bytes(42, test_scope().space_id_bytes),
            ] {
                put_memory(&wtxn, foreign, memory);
                assert_eq!(memory_refusal(&wtxn, &statement, memory), absent);
            }
        }
    }

    #[test]
    fn absent_and_non_resident_memory_subjects_have_identical_refusals() {
        let (_dir, mut db) = open_db();
        let subject = make_entity(&mut db, "subject");
        let object = make_entity(&mut db, "object");
        let predicate = intern_fact_entity_pred(&mut db, "memory_subject_residence");
        let memory = MemoryId::from_raw(42);
        let mut statement = fresh_fact(subject, predicate, object);
        statement.subject = SubjectRef::Memory(memory);
        let wtxn = db.write_txn().unwrap();
        let absent = memory_refusal(&wtxn, &statement, memory);
        for foreign in [
            RowScope::from_bytes(test_scope().namespace_id, [0xCD; 16]),
            RowScope::from_bytes(42, test_scope().space_id_bytes),
        ] {
            put_memory(&wtxn, foreign, memory);
            assert_eq!(memory_refusal(&wtxn, &statement, memory), absent);
        }
    }

    #[test]
    fn soft_forgotten_resident_memory_is_accepted_as_subject_and_evidence() {
        use crate::tables::memory::{flags, MEMORIES_TABLE};

        let (_dir, mut db) = open_db();
        let subject = make_entity(&mut db, "subject");
        let object = make_entity(&mut db, "object");
        let predicate = intern_fact_entity_pred(&mut db, "forgotten_memory");
        let memory_id = MemoryId::from_raw(43);
        let mut statement = fresh_fact(subject, predicate, object);
        statement.subject = SubjectRef::Memory(memory_id);
        cite_memory(&mut statement, memory_id);
        let wtxn = db.write_txn().unwrap();
        let mut memory = put_memory(&wtxn, test_scope(), memory_id);
        memory.set_flag(flags::ACTIVE, false);
        memory.forgot_at_unix_nanos = Some(T0);
        memory.tombstoned_at_unix_nanos = Some(T0);
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&memory_id.to_be_bytes(), &memory)
            .unwrap();
        assert!(!memory.is_active());
        assert!(!memory.is_hard_forgotten());
        assert_eq!(
            statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &statement, T0).unwrap(),
            statement.id,
        );
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let stored = statement_get(&rtxn, statement.id).unwrap().unwrap();
        assert_eq!(stored.subject, SubjectRef::Memory(memory_id));
        assert_eq!(stored.evidence, statement.evidence);
        let scope = test_scope();
        assert_eq!(
            rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)
                .unwrap()
                .get(&(
                    scope.namespace_id,
                    scope.space_id_bytes,
                    memory_id.to_be_bytes(),
                    statement.kind.as_u8(),
                    predicate.raw(),
                    1u8,
                    statement.id.to_bytes(),
                ))
                .unwrap()
                .map(|row| row.value()),
            Some(statement.id.to_bytes()),
        );
        assert!(rtxn
            .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
            .unwrap()
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                memory_id.to_be_bytes(),
                statement.id.to_bytes(),
            ))
            .unwrap()
            .is_some());
    }

    #[test]
    fn resolve_cell_checks_memory_subjects_and_evidence_at_insertion() {
        for memory_subject in [false, true] {
            let (_dir, mut db) = open_db();
            let subject = make_entity(&mut db, "subject");
            let object = make_entity(&mut db, "object");
            let predicate = intern_fact_entity_pred(&mut db, "resolved_memory");
            let memory_id = MemoryId::from_raw(44);
            let mut statement = fresh_fact(subject, predicate, object);
            if memory_subject {
                statement.subject = SubjectRef::Memory(memory_id);
            } else {
                cite_memory(&mut statement, memory_id);
            }
            let wtxn = db.write_txn().unwrap();
            let pred = predicate_get_via(&wtxn, predicate).unwrap().unwrap();
            put_memory(
                &wtxn,
                RowScope::from_bytes(test_scope().namespace_id, [0xCD; 16]),
                memory_id,
            );
            let error = super::super::resolve::resolve_cell(
                &wtxn,
                test_scope(),
                SessionId::DEFAULT,
                &statement,
                &pred,
                false,
                T0,
            )
            .unwrap_err();
            assert!(matches!(
                error,
                StatementOpError::UnknownEvidenceMemory(found) if found == memory_id
            ));
            assert!(wtxn
                .open_table(STATEMENTS_TABLE)
                .unwrap()
                .get(&statement.id.to_bytes())
                .unwrap()
                .is_none());

            let mut memory = put_memory(&wtxn, test_scope(), memory_id);
            memory.set_flag(crate::tables::memory::flags::ACTIVE, false);
            memory.forgot_at_unix_nanos = Some(T0);
            memory.tombstoned_at_unix_nanos = Some(T0);
            wtxn.open_table(crate::tables::memory::MEMORIES_TABLE)
                .unwrap()
                .insert(&memory_id.to_be_bytes(), &memory)
                .unwrap();
            assert_eq!(
                super::super::resolve::resolve_cell(
                    &wtxn,
                    test_scope(),
                    SessionId::DEFAULT,
                    &statement,
                    &pred,
                    false,
                    T0,
                )
                .unwrap(),
                CellEnding::Admitted,
            );
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            let stored = statement_get(&rtxn, statement.id).unwrap().unwrap();
            assert_eq!(stored.subject, statement.subject);
            assert_eq!(stored.evidence, statement.evidence);
        }
    }

    /// Insert a Person entity in the open db; return its EntityId.
    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        make_entity_in(db, test_scope(), name)
    }

    /// An entity resident in `scope`. A claim's subject must reside in the
    /// writing scope (§3c), so a test that writes a statement from another
    /// space has to put the subject there.
    fn make_entity_in(db: &mut crate::MetadataDb, scope: RowScope, name: &str) -> EntityId {
        let wtxn = db.write_txn().unwrap();
        let id = put_entity(&wtxn, scope, name);
        wtxn.commit().unwrap();
        id
    }

    fn put_entity(wtxn: &WriteTransaction, scope: RowScope, name: &str) -> EntityId {
        let id = EntityId::new();
        let normalized = crate::entity::ops::normalize_name(name);
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.to_string(),
            normalized,
            1_700_000_000_000_000_000,
        );
        crate::entity::ops::entity_put_named(
            wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope,
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        id
    }

    /// Intern a Fact-only Entity-object predicate; return its id.
    fn intern_fact_entity_pred(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        intern_fact_entity_pred_with_stateful(db, name, false)
    }

    fn intern_fact_entity_pred_with_stateful(
        db: &mut crate::MetadataDb,
        name: &str,
        is_stateful: bool,
    ) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            /* object: Entity */ 1,
            /* schema_version */ 1,
            "",
            is_stateful,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_pref_value_pred(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Preference),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            true,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Intern a single-valued Attribute predicate with `stateful: false`,
    /// so any supersession observed is driven by the KIND, not the flag.
    fn intern_attribute_value_pred(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Attribute),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            /* is_stateful */ false,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_event_any_pred(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Event),
            /* object: any */ 0,
            /* schema_version */ 1,
            "",
            false,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fresh_fact(subject: EntityId, predicate: PredicateId, object: EntityId) -> Statement {
        let id = StatementId::new();
        Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        )
    }

    fn fresh_pref(subject: EntityId, predicate: PredicateId, value: &str) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Preference,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        )
    }

    fn fresh_attr(subject: EntityId, predicate: PredicateId, value: &str) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        )
    }

    fn fresh_event(subject: EntityId, predicate: PredicateId, when: u64) -> Statement {
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("scheduled".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        s.event_at_unix_nanos = Some(when);
        s
    }

    #[test]
    fn reference_count_by_predicate_counts_every_row_that_names_it() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "manager-role");
        let pred = intern_fact_entity_pred(&mut db, "reports_to");
        {
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                statement_reference_count_by_predicate(&wtxn, pred, usize::MAX).unwrap(),
                0,
                "an unused predicate has no references"
            );
        }

        // One live statement on the predicate.
        let sid = {
            let wtxn = db.write_txn().unwrap();
            let s = fresh_fact(subj, pred, obj);
            let id = statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &s, T0).unwrap();
            wtxn.commit().unwrap();
            id
        };
        {
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                statement_reference_count_by_predicate(&wtxn, pred, usize::MAX).unwrap(),
                1,
                "a live statement names its predicate"
            );
            assert_eq!(
                statement_reference_count_by_predicate(
                    &wtxn,
                    PredicateId::from(pred.raw() + 7),
                    1,
                )
                .unwrap(),
                0,
                "an unrelated predicate id has no references"
            );
            assert_eq!(
                statement_reference_count_by_predicate(&wtxn, pred, 1).unwrap(),
                1,
                "the reference scan cap stops at the first hit"
            );
        }

        {
            let wtxn = db.write_txn().unwrap();
            statement_tombstone(&wtxn, sid, TombstoneReason::UserRequest, T0 + 1).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                statement_reference_count_by_predicate(&wtxn, pred, usize::MAX).unwrap(),
                1,
                "a tombstoned statement still needs its predicate name"
            );
        }

        let other_scope = RowScope::from_bytes(test_scope().namespace_id + 1, [0xAB; 16]);
        // Both the subject and the object live in the scope where the claim is
        // written. A predicate's reference count spans every scope.
        let other_subject = make_entity_in(&mut db, other_scope, "other-scope-subject");
        let other_object = make_entity_in(&mut db, other_scope, "other-scope-object");
        {
            let wtxn = db.write_txn().unwrap();
            let s = fresh_fact(other_subject, pred, other_object);
            statement_create(&wtxn, other_scope, SessionId::DEFAULT, &s, T0 + 2).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = db.write_txn().unwrap();
            assert_eq!(
                statement_reference_count_by_predicate(&wtxn, pred, usize::MAX).unwrap(),
                2,
                "a statement in another namespace still names the predicate"
            );
        }
    }

    #[test]
    fn create_fact_round_trips_via_get() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "manager-role");
        let pred = intern_fact_entity_pred(&mut db, "role");

        let s = fresh_fact(subj, pred, obj);

        let wtxn = db.write_txn().unwrap();
        let id = statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &s,
            1_700_000_000_000_000_001,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(id, s.id);

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, id).unwrap().unwrap();
        // Every field the caller supplied survives the row, including the
        // polarity, tier and writer channel the resolution ladder reads back.
        // `state_since_unix_nanos` is the one field the write assigns: it is
        // the record-time instant the claim entered its state, which only the
        // write knows.
        let mut expected = s.clone();
        expected.state_since_unix_nanos = 1_700_000_000_000_000_001;
        assert_eq!(got, expected);
    }

    #[test]
    fn create_fact_writes_all_six_indexes() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "platform-team");
        let pred = intern_fact_entity_pred(&mut db, "team");

        let s = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let sc = test_scope();
        // by_subject — range over the is_current=1 prefix; the trailing
        // statement id is now part of the key.
        let bys = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        let lo = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            1u8,
            [0u8; 16],
        );
        let hi = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            1u8,
            [0xffu8; 16],
        );
        assert!(bys.range(lo..=hi).unwrap().next().is_some());
        // by_predicate
        let byp = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
        assert!(byp
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                pred.raw(),
                StatementKind::Fact.as_u8(),
                confidence_bucket(0.9),
                s.id.to_bytes(),
            ))
            .unwrap()
            .is_some());
        // by_object_entity
        let byo = rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE).unwrap();
        assert!(byo
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                obj.to_bytes(),
                StatementKind::Fact.as_u8(),
                s.id.to_bytes(),
            ))
            .unwrap()
            .is_some());
        // chain
        let cht = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
        assert!(cht
            .get(&(sc.namespace_id, sc.space_id_bytes, s.id.to_bytes(), 1u32))
            .unwrap()
            .is_some());
    }

    #[test]
    fn cumulative_fact_identical_reapply_is_noop() {
        // On a transient LLM failure the extractor worker re-runs the whole
        // pipeline and re-applies the already-committed cumulative-kind rows.
        // An identical `(subject, predicate, object)` Fact must not leak a
        // second active row: the create is a no-op returning the first id.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "dup-subj");
        let obj = make_entity(&mut db, "dup-obj");
        let pred = intern_fact_entity_pred(&mut db, "role_dup");

        let s1 = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        let id1 =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s1, 0).unwrap();
        wtxn.commit().unwrap();

        // The retry: identical content, fresh StatementId.
        let s2 = fresh_fact(subj, pred, obj);
        assert_ne!(s1.id, s2.id);
        let wtxn = db.write_txn().unwrap();
        let id2 =
            statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s2, 1).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(id2, id1, "identical re-apply must return the existing id");
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, s2.id).unwrap().is_none());

        let filter = StatementListFilter {
            subject: Some(subj),
            predicate: Some(pred),
            kind: Some(StatementKind::Fact),
            current_only: true,
            ..Default::default()
        };
        let current = statement_list(&rtxn, test_scope(), &filter).unwrap();
        assert_eq!(current.len(), 1, "retry must not add a second Fact row");
        assert_eq!(current[0].id, s1.id);
    }

    #[test]
    fn cumulative_fact_distinct_objects_coexist() {
        // Dedup keys on the object, so two Facts with the same
        // (subject, predicate) but DIFFERENT objects are genuine
        // multi-values and both stay current.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "multi-subj");
        let obj_a = make_entity(&mut db, "obj-a");
        let obj_b = make_entity(&mut db, "obj-b");
        let pred = intern_fact_entity_pred(&mut db, "linked_role");

        for obj in [obj_a, obj_b] {
            let s = fresh_fact(subj, pred, obj);
            let wtxn = db.write_txn().unwrap();
            statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let filter = StatementListFilter {
            subject: Some(subj),
            predicate: Some(pred),
            kind: Some(StatementKind::Fact),
            current_only: true,
            ..Default::default()
        };
        let current = statement_list(&rtxn, test_scope(), &filter).unwrap();
        assert_eq!(current.len(), 2);
    }

    #[test]
    fn event_distinct_times_coexist_identical_time_dedups() {
        // Events are cumulative but distinguished by event time: two events
        // with different `event_at` coexist, while re-applying an event with
        // the same object AND time is a no-op (extractor retry).
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "event-subj");
        let pred = intern_event_any_pred(&mut db, "scheduled_at");

        let e1 = fresh_event(subj, pred, 1_700_000_100_000_000_000);
        let e2 = fresh_event(subj, pred, 1_700_000_200_000_000_000);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &e1, 0).unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &e2, 1).unwrap();
        wtxn.commit().unwrap();

        // Retry of e1: same object, same event_at, fresh id → no-op.
        let e1_retry = fresh_event(subj, pred, 1_700_000_100_000_000_000);
        let wtxn = db.write_txn().unwrap();
        let dup_id = statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &e1_retry,
            2,
        )
        .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(dup_id, e1.id, "identical-time event retry is a no-op");
        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, e1_retry.id).unwrap().is_none());

        let filter = StatementListFilter {
            subject: Some(subj),
            predicate: Some(pred),
            kind: Some(StatementKind::Event),
            current_only: true,
            ..Default::default()
        };
        let current = statement_list(&rtxn, test_scope(), &filter).unwrap();
        assert_eq!(current.len(), 2, "two distinct-time events must coexist");
    }

    /// A second value on a single-valued predicate from a first-party backend
    /// channel is a DISAGREEMENT, not an update. The kind's cardinality says
    /// the cell holds one value; it does not say which, and nothing in the
    /// pair orders them: the predicate is not declared volatile and neither
    /// claim came through the subject's own channel. Rung 4 therefore decides
    /// and no claim in the cell is current.
    ///
    /// This replaces kind-derived auto-supersession, which built a
    /// supersession chain from provenance the ladder never examined and so
    /// adopted whichever claim arrived last.
    #[test]
    fn a_second_value_from_a_backend_channel_contests_rather_than_supersedes() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_pref_value_pred(&mut db, "prefers");

        let p1 = fresh_pref(subj, pred, "async");
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &p1, T0).unwrap();
        wtxn.commit().unwrap();

        let p2 = fresh_pref(subj, pred, "written-agendas");
        let wtxn = db.write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &p2,
            T0 + 1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [p1.id, p2.id] {
            let row = statement_get(&rtxn, id).unwrap().unwrap();
            assert_eq!(row.currency, brain_core::Currency::Contested, "{id:?}");
            assert_eq!(row.superseded_by, None, "{id:?} was displaced by nobody");
            assert_eq!(row.state_since_unix_nanos, T0 + 1);
            assert!(!row.is_current(T0 + 1), "{id:?}");
        }
        let contesting =
            super::super::list::statements_contesting(&rtxn, test_scope(), subj, pred).unwrap();
        assert_eq!(contesting.len(), 2);
    }

    /// The subject's own delegated channel correcting itself IS an update:
    /// rung 3's second trigger fires without the predicate being declared
    /// volatile, because in a hosted deployment every such write is observed
    /// by construction and without it the commonest write in the system would
    /// be terminal. The deciding rung is asserted, so reaching the same
    /// answer through the tier rung still fails.
    #[test]
    fn the_subjects_own_channel_correcting_itself_supersedes() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let employer1 = make_entity(&mut db, "acme");
        let employer2 = make_entity(&mut db, "globex");
        let pred = intern_fact_entity_pred_with_stateful(&mut db, "works_at", true);
        let own = brain_core::WriterChannel::delegated(9, 9, SubjectRef::Entity(subj));

        let mut f1 = fresh_fact(subj, pred, employer1);
        f1.writer = own;
        f1.valid_from_unix_nanos = Some(T0);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        wtxn.commit().unwrap();

        let mut f2 = fresh_fact(subj, pred, employer2);
        f2.writer = own;
        f2.valid_from_unix_nanos = Some(T0 + 1_000);
        let wtxn = db.write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &f2,
            T0 + 1_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let verdict = crate::statement::resolve::decide(
            &f2,
            std::slice::from_ref(&f1),
            &crate::statement::resolve::predicate_facts(
                false,
                &brain_core::Predicate {
                    id: pred,
                    namespace: "test".into(),
                    name: "works_at".into(),
                    kind_constraint: Some(StatementKind::Fact),
                    object_type_constraint_byte: 1,
                    object_entity_type_id: 0,
                    subject_entity_type_id: 0,
                    schema_version: 1,
                    description: String::new(),
                    is_stateful: true,
                    volatile: false,
                },
            ),
            &brain_core::NoHierarchy,
            T0 + 1_000,
        );
        assert_eq!(
            verdict,
            crate::statement::resolve::CellVerdict::Win {
                superseded: vec![f1.id],
                rung: brain_core::Rung::WorldTime,
            },
            "rung 3's same-channel trigger must be what decides"
        );

        let rtxn = db.read_txn().unwrap();
        let f1_back = statement_get(&rtxn, f1.id).unwrap().unwrap();
        let f2_back = statement_get(&rtxn, f2.id).unwrap().unwrap();
        assert_eq!(f1_back.superseded_by, Some(f2.id));
        assert_eq!(f1_back.currency, brain_core::Currency::Superseded);
        assert_eq!(f1_back.state_since_unix_nanos, T0 + 1_000);
        assert_eq!(
            f1_back.valid_to_unix_nanos,
            Some(T0 + 1_000),
            "the displaced claim ends where the winner begins"
        );
        assert_eq!(f2_back.currency, brain_core::Currency::Current);
        assert!(f2_back.is_current(T0 + 1_000));
    }

    #[test]
    fn create_cumulative_fact_keeps_both_rows() {
        // Default Fact (is_stateful: false) accumulates — both rows
        // stay active. Regression: the supersession switch is gated by
        // the flag, not the kind.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let target1 = make_entity(&mut db, "raj");
        let target2 = make_entity(&mut db, "sam");
        let pred = intern_fact_entity_pred(&mut db, "knows");

        let f1 = fresh_fact(subj, pred, target1);
        let f2 = fresh_fact(subj, pred, target2);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, 0).unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f2, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let f1_back = statement_get(&rtxn, f1.id).unwrap().unwrap();
        let f2_back = statement_get(&rtxn, f2.id).unwrap().unwrap();
        assert_eq!(f1_back.superseded_by, None);
        assert_eq!(f2_back.supersedes, None);
        assert!(f1_back.is_current(1_800_000_000_000_000_000));
        assert!(f2_back.is_current(1_800_000_000_000_000_000));
    }

    /// A single-valued KIND reaches the ladder like everything else. Two
    /// backend-channel values for one Attribute cell leave neither current,
    /// rather than the second silently replacing the first.
    #[test]
    fn a_single_valued_kind_enters_the_ladder_and_contests() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_attribute_value_pred(&mut db, "city");

        let a1 = fresh_attr(subj, pred, "Paris");
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &a1, T0).unwrap();
        wtxn.commit().unwrap();

        let a2 = fresh_attr(subj, pred, "Berlin");
        let wtxn = db.write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &a2,
            T0 + 1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [a1.id, a2.id] {
            let row = statement_get(&rtxn, id).unwrap().unwrap();
            assert_eq!(row.currency, brain_core::Currency::Contested, "{id:?}");
            assert!(!row.is_current(T0 + 1), "{id:?}");
        }
        let filter = StatementListFilter {
            subject: Some(subj),
            predicate: Some(pred),
            kind: Some(StatementKind::Attribute),
            current_only: true,
            ..Default::default()
        };
        assert!(
            statement_list(&rtxn, test_scope(), &filter)
                .unwrap()
                .is_empty(),
            "a contested cell has no current claim to answer from"
        );
    }

    #[test]
    fn create_event_keeps_event_at_and_accumulates() {
        // Events are Set + append-only: each carries its own `event_at` and a
        // second Event for the same (subject, predicate) does NOT supersede —
        // both stay current so "when" and enumeration read off the same rows.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_event_any_pred(&mut db, "traveled_to");

        let e1 = fresh_event(subj, pred, 1_700_000_000);
        let e2 = fresh_event(subj, pred, 1_800_000_000);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &e1, 0).unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &e2, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let e1_back = statement_get(&rtxn, e1.id).unwrap().unwrap();
        let e2_back = statement_get(&rtxn, e2.id).unwrap().unwrap();
        // Time is owned by the fact.
        assert_eq!(e1_back.event_at_unix_nanos, Some(1_700_000_000));
        assert_eq!(e2_back.event_at_unix_nanos, Some(1_800_000_000));
        // No supersession — both current.
        assert_eq!(e1_back.superseded_by, None);
        assert_eq!(e2_back.supersedes, None);
        assert!(e1_back.is_current(1_900_000_000_000_000_000));
        assert!(e2_back.is_current(1_900_000_000_000_000_000));
    }

    #[test]
    fn create_event_allows_missing_event_at() {
        // A dateless/same-day Event persists as an Event with `event_at = None`
        // (no longer rejected, no longer demoted to Fact) so the read keeps its
        // temporal role and answers "when" from the memory's own occurred_at.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_event_any_pred(&mut db, "scheduled");

        let mut s = fresh_event(subj, pred, 1_700_000_000);
        s.event_at_unix_nanos = None;
        let wtxn = db.write_txn().unwrap();
        let id = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .expect("dateless Event should persist");
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let back = statement_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(back.kind, StatementKind::Event);
        assert_eq!(back.event_at_unix_nanos, None);
    }

    #[test]
    fn create_fact_with_event_at_rejected() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "role-mgr");
        let pred = intern_fact_entity_pred(&mut db, "role2");

        let mut s = fresh_fact(subj, pred, obj);
        s.event_at_unix_nanos = Some(123);
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .unwrap_err();
        matches!(err, StatementOpError::InvalidArgument(_))
            .then_some(())
            .expect("expected InvalidArgument");
    }

    #[test]
    fn create_unknown_predicate_rejected() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let s = fresh_fact(subj, PredicateId::from(9999), obj);
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .unwrap_err();
        matches!(err, StatementOpError::UnknownPredicate(9999))
            .then_some(())
            .expect("expected UnknownPredicate");
    }

    #[test]
    fn create_unknown_subject_rejected() {
        let (_dir, mut db) = open_db();
        let pred = intern_fact_entity_pred(&mut db, "role3");
        let phantom_subj = EntityId::new();
        let phantom_obj = EntityId::new();
        let s = fresh_fact(phantom_subj, pred, phantom_obj);
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .unwrap_err();
        matches!(err, StatementOpError::UnknownSubject(_))
            .then_some(())
            .expect("expected UnknownSubject");
    }

    #[test]
    fn create_rejects_missing_and_foreign_object_references() {
        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let foreign_scope = RowScope::from_bytes(scope.namespace_id, [0xCD; 16]);
        let subject = make_entity(&mut db, "subject");
        let predicate = intern_event_any_pred(&mut db, "reference");
        let wtxn = db.write_txn().unwrap();
        let foreign_entity = put_entity(&wtxn, foreign_scope, "foreign");
        let foreign_memory = MemoryId::from_raw(41);
        put_memory(&wtxn, foreign_scope, foreign_memory);
        let foreign_statement = fresh_event(foreign_entity, predicate, T0);
        statement_create(
            &wtxn,
            foreign_scope,
            SessionId::DEFAULT,
            &foreign_statement,
            T0,
        )
        .unwrap();

        let cases = [
            StatementObject::Entity(EntityId::new()),
            StatementObject::Entity(foreign_entity),
            StatementObject::Memory(MemoryId::from_raw(42)),
            StatementObject::Memory(foreign_memory),
            StatementObject::Statement(StatementId::new()),
            StatementObject::Statement(foreign_statement.id),
        ];
        let mut refused = Vec::new();
        for object in cases {
            let mut statement = fresh_event(subject, predicate, T0);
            statement.object = object;
            let err =
                statement_create(&wtxn, scope, SessionId::DEFAULT, &statement, T0).unwrap_err();
            match (statement.object, err) {
                (StatementObject::Entity(id), StatementOpError::UnknownObjectEntity(found)) => {
                    assert_eq!(found, id);
                }
                (
                    StatementObject::Memory(_),
                    StatementOpError::InvalidArgument("object memory not found"),
                ) => {}
                (StatementObject::Statement(id), StatementOpError::NotFound(found)) => {
                    assert_eq!(found, id);
                }
                (_, err) => panic!("unexpected refusal: {err}"),
            }
            refused.push(statement.id);
        }

        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        for id in refused {
            assert!(statement_get(&rtxn, id).unwrap().is_none());
        }
    }

    #[test]
    fn create_accepts_object_entity_written_in_same_transaction() {
        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let subject = make_entity(&mut db, "subject");
        let predicate = intern_fact_entity_pred(&mut db, "reference");
        let wtxn = db.write_txn().unwrap();
        let object = put_entity(&wtxn, scope, "object");
        let statement = fresh_fact(subject, predicate, object);

        let id = statement_create(&wtxn, scope, SessionId::DEFAULT, &statement, T0).unwrap();
        assert_eq!(id, statement.id);
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let stored = statement_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(stored.object, StatementObject::Entity(object));
    }

    // ----- Declared `object: Entity<Type>` range enforcement. -----

    const ORGANIZATION_ID: brain_core::EntityTypeId = brain_core::EntityTypeId(2);

    fn make_entity_typed(
        db: &mut crate::MetadataDb,
        name: &str,
        entity_type: brain_core::EntityTypeId,
    ) -> EntityId {
        let id = EntityId::new();
        let normalized = crate::entity::ops::normalize_name(name);
        let e = Entity::new_active(
            id,
            entity_type,
            name.to_string(),
            normalized,
            1_700_000_000_000_000_000,
        );
        let wtxn = db.write_txn().unwrap();
        crate::entity::ops::entity_put_named(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            test_scope(),
            &e,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// Intern a Fact predicate declaring `object: Entity<entity_type>`.
    fn intern_fact_entity_typed_pred(
        db: &mut crate::MetadataDb,
        name: &str,
        entity_type: brain_core::EntityTypeId,
    ) -> PredicateId {
        use crate::schema::predicate::ObjectConstraint;
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            ObjectConstraint::entity(entity_type.raw()),
            /* schema_version */ 1,
            "",
            false,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn declared_object_entity_type_accepts_conforming_object() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "typed-subject");
        let org = make_entity_typed(&mut db, "typed-org", ORGANIZATION_ID);
        let pred = intern_fact_entity_typed_pred(&mut db, "works_at_typed", ORGANIZATION_ID);

        let s = fresh_fact(subj, pred, org);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, s.id).unwrap().is_some());
    }

    #[test]
    fn declared_object_entity_type_rejects_wrong_type() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "typed-subject-2");
        let person_object = make_entity(&mut db, "not-an-org");
        let pred = intern_fact_entity_typed_pred(&mut db, "works_at_typed2", ORGANIZATION_ID);

        let s = fresh_fact(subj, pred, person_object);
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .unwrap_err();
        match err {
            StatementOpError::ObjectEntityTypeMismatch {
                entity,
                expected,
                actual,
            } => {
                assert_eq!(entity, person_object);
                assert_eq!(expected, ORGANIZATION_ID);
                assert_eq!(actual, EntityType::PERSON_ID);
            }
            other => panic!("expected ObjectEntityTypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn untyped_entity_object_declaration_permits_any_entity_type() {
        // `object: Entity<Any>` (and every implicit-from-write
        // predicate) constrains the variant only — the pre-existing
        // behaviour must not tighten.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "bare-subject");
        let concept = make_entity_typed(&mut db, "bare-concept", brain_core::EntityTypeId(6));
        let pred = intern_fact_entity_pred(&mut db, "relates_bare");

        let s = fresh_fact(subj, pred, concept);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn create_pending_subject_rejected_v1() {
        let (_dir, mut db) = open_db();
        let pred = intern_fact_entity_pred(&mut db, "role4");
        let obj = make_entity(&mut db, "x");
        let mut s = fresh_fact(EntityId::new(), pred, obj);
        s.subject = SubjectRef::Pending(brain_core::AuditId::new());
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .unwrap_err();
        matches!(err, StatementOpError::InvalidArgument(_))
            .then_some(())
            .expect("expected InvalidArgument for Pending subject");
    }

    /// Distinct objects on a MULTI-valued predicate are both current: the
    /// ladder reaches the refinement rung, finds no hierarchy edge, and a
    /// cell that may hold several values holds them. Cardinality decides the
    /// arity of the answer, never whether the ladder runs.
    #[test]
    fn distinct_objects_on_a_multi_valued_predicate_both_stay_current() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj_a = make_entity(&mut db, "mgr-a");
        let obj_b = make_entity(&mut db, "mgr-b");
        let pred = intern_fact_entity_pred(&mut db, "manages");

        let f1 = fresh_fact(subj, pred, obj_a);
        let f2 = fresh_fact(subj, pred, obj_b);

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, T0).unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &f2,
            T0 + 1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [f1.id, f2.id] {
            let row = statement_get(&rtxn, id).unwrap().unwrap();
            assert!(!row.tombstoned);
            assert_eq!(row.currency, brain_core::Currency::Current, "{id:?}");
            assert!(row.is_current(T0 + 1), "{id:?}");
        }
        let contesting =
            super::super::list::statements_contesting(&rtxn, test_scope(), subj, pred).unwrap();
        assert!(
            contesting.is_empty(),
            "two values of a multi-valued predicate do not disagree"
        );
    }

    #[test]
    fn supersede_fact_chain_root_inherited_on_second_supersede() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "role5");

        let f1 = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, 0).unwrap();
        wtxn.commit().unwrap();

        let f2 = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        statement_supersede(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            f1.id,
            &f2,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let f3 = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        statement_supersede(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            f2.id,
            &f3,
            2,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g3 = statement_get(&rtxn, f3.id).unwrap().unwrap();
        assert_eq!(g3.chain_root, f1.id);
        assert_eq!(g3.version, 3);
        assert_eq!(g3.supersedes, Some(f2.id));
    }

    #[test]
    fn supersede_preserves_explicit_valid_to() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "role6");

        let mut f1 = fresh_fact(subj, pred, obj);
        f1.valid_to_unix_nanos = Some(123_000_000);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, 0).unwrap();
        wtxn.commit().unwrap();

        let f2 = fresh_fact(subj, pred, obj);
        let wtxn = db.write_txn().unwrap();
        statement_supersede(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            f1.id,
            &f2,
            999_999_999_999,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let g1 = statement_get(&rtxn, f1.id).unwrap().unwrap();
        // Explicit valid_to preserved despite supersession.
        assert_eq!(g1.valid_to_unix_nanos, Some(123_000_000));
    }

    #[test]
    fn supersede_event_rejected() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_event_any_pred(&mut db, "sched");

        let e1 = fresh_event(subj, pred, 1);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &e1, 0).unwrap();
        wtxn.commit().unwrap();

        let e2 = fresh_event(subj, pred, 2);
        let wtxn = db.write_txn().unwrap();
        let err = statement_supersede(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            e1.id,
            &e2,
            0,
        )
        .unwrap_err();
        matches!(err, StatementOpError::EventCannotSupersede)
            .then_some(())
            .expect("expected EventCannotSupersede");
    }

    #[test]
    fn tombstone_flips_is_current_bit() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "role7");
        let f = fresh_fact(subj, pred, obj);

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f, 0).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        statement_tombstone(&wtxn, f.id, TombstoneReason::UserRequest, 42).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let sc = test_scope();
        let bys = rtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE).unwrap();
        let cur_lo = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            1u8,
            [0u8; 16],
        );
        let cur_hi = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            1u8,
            [0xffu8; 16],
        );
        assert!(
            bys.range(cur_lo..=cur_hi).unwrap().next().is_none(),
            "is_current=1 entry must be gone"
        );
        let stale_lo = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            0u8,
            [0u8; 16],
        );
        let stale_hi = (
            sc.namespace_id,
            sc.space_id_bytes,
            subj.to_bytes(),
            StatementKind::Fact.as_u8(),
            pred.raw(),
            0u8,
            [0xffu8; 16],
        );
        assert!(
            bys.range(stale_lo..=stale_hi).unwrap().next().is_some(),
            "is_current=0 entry must exist"
        );
    }

    #[test]
    fn tombstone_preserves_evidence_index() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "role8");
        let mem = MemoryId::pack(7, SessionId::DEFAULT.into(), 0);
        let mut f = fresh_fact(subj, pred, obj);
        f.evidence = EvidenceRef::Inline(Box::new({
            let entry = EvidenceEntry::from_parts(
                mem,
                brain_core::SourceGroup::from_group_id(1),
                0.8,
                1_700_000_000_000_000_000,
                brain_core::ExtractorId::from(0),
            );
            let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
            sv.push(entry);
            sv
        }));

        let wtxn = db.write_txn().unwrap();
        resident_memory::write_memory(&wtxn, test_scope(), mem).unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f, 0).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        statement_tombstone(&wtxn, f.id, TombstoneReason::UserRequest, 1).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let sc = test_scope();
        let evi = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        assert!(evi
            .get(&(
                sc.namespace_id,
                sc.space_id_bytes,
                mem.to_be_bytes(),
                f.id.to_bytes()
            ))
            .unwrap()
            .is_some());
    }

    #[test]
    fn history_walks_chain_in_version_order() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_pref_value_pred(&mut db, "prefers2");

        // One writer channel declaring when each value became true: rung 3's
        // channel-identity trigger, which is what builds a chain. Without a
        // `valid_from` the pair carries no ordering and the cell contests.
        let mut ids = Vec::new();
        for (i, v) in ["v1", "v2", "v3"].into_iter().enumerate() {
            let at = T0 + (i as u64) * 1_000;
            let mut p = fresh_pref(subj, pred, v);
            p.valid_from_unix_nanos = Some(at);
            ids.push(p.id);
            let wtxn = db.write_txn().unwrap();
            statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &p, at).unwrap();
            wtxn.commit().unwrap();
        }
        let (p1, p2, p3) = (ids[0], ids[1], ids[2]);

        let rtxn = db.read_txn().unwrap();
        let chain = statement_history(&rtxn, test_scope(), p1).unwrap();
        assert_eq!(chain.len(), 3);
        assert_eq!(chain[0].id, p1);
        assert_eq!(chain[1].id, p2);
        assert_eq!(chain[2].id, p3);

        // Anchor from any member works.
        let chain2 = statement_history(&rtxn, test_scope(), p3).unwrap();
        assert_eq!(chain2.len(), 3);
    }

    #[test]
    fn list_subject_predicate_returns_single_current() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let pred = intern_pref_value_pred(&mut db, "prefers3");
        // One channel declaring two world times: the later value supersedes
        // the earlier one, so exactly one row is left current.
        let mut p1 = fresh_pref(subj, pred, "v1");
        p1.valid_from_unix_nanos = Some(T0);
        let mut p2 = fresh_pref(subj, pred, "v2");
        p2.valid_from_unix_nanos = Some(T0 + 1_000);

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &p1, T0).unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &p2,
            T0 + 1_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let filter = StatementListFilter {
            subject: Some(subj),
            predicate: Some(pred),
            kind: Some(StatementKind::Preference),
            current_only: true,
            ..Default::default()
        };
        let out = statement_list(&rtxn, test_scope(), &filter).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, p2.id);
    }

    #[test]
    fn list_with_min_confidence_filters() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "low_conf");
        let mut s = fresh_fact(subj, pred, obj);
        s.confidence = 0.3;

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let filter = StatementListFilter {
            subject: Some(subj),
            min_confidence: Some(0.5),
            ..Default::default()
        };
        let out = statement_list(&rtxn, test_scope(), &filter).unwrap();
        assert!(out.is_empty());

        let filter2 = StatementListFilter {
            subject: Some(subj),
            min_confidence: Some(0.2),
            ..Default::default()
        };
        let out2 = statement_list(&rtxn, test_scope(), &filter2).unwrap();
        assert_eq!(out2.len(), 1);
    }

    #[test]
    fn evidence_overflow_round_trip() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "x");
        let pred = intern_fact_entity_pred(&mut db, "many_evi");

        let entries: Vec<EvidenceEntry> = (1..=10)
            .map(|i| {
                EvidenceEntry::from_parts(
                    MemoryId::pack((i as u16).into(), SessionId::DEFAULT.into(), 0),
                    brain_core::SourceGroup::from_group_id(1),
                    0.7,
                    1_700_000_000_000_000_000,
                    brain_core::ExtractorId::from(0),
                )
            })
            .collect();

        let wtxn = db.write_txn().unwrap();
        for entry in &entries {
            resident_memory::write_memory(&wtxn, test_scope(), entry.memory_id).unwrap();
        }
        let overflow_id = allocate_evidence_overflow(&wtxn, test_scope(), &entries, 1).unwrap();
        let mut s = fresh_fact(subj, pred, obj);
        s.evidence = EvidenceRef::Overflow(overflow_id);
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, s.id).unwrap().unwrap();
        match got.evidence {
            EvidenceRef::Overflow(id) => assert_eq!(id, overflow_id),
            _ => panic!("expected Overflow variant"),
        }
        let resolved = evidence_overflow_load(&rtxn, test_scope(), overflow_id)
            .unwrap()
            .unwrap();
        assert_eq!(resolved.len(), 10);

        // Reverse-evidence index: each memory points to the statement.
        let sc = test_scope();
        let evi = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        for e in &entries {
            assert!(evi
                .get(&(
                    sc.namespace_id,
                    sc.space_id_bytes,
                    e.memory_id.to_be_bytes(),
                    s.id.to_bytes(),
                ))
                .unwrap()
                .is_some());
        }
    }

    // ----- confidence aggregation hookup -----

    #[test]
    fn create_aggregates_when_evidence_has_metadata() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "role-mgr");
        let pred = intern_fact_entity_pred(&mut db, "role_agg");

        // Two pieces of c=0.9 evidence, no decay age (Event would be
        // simpler but Event-kind needs event_at; use Fact at zero age
        // — fact decay at age=0 is exp(0) = 1.0).
        let mut s = fresh_fact(subj, pred, obj);
        s.confidence = 0.5; // caller's wire-level value, should be overwritten
                            // Two writers, so these are two pieces of evidence rather than one
                            // key recorded twice.
        let entry = |writer_key: u64, conf: f32| {
            EvidenceEntry::from_parts(
                MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
                brain_core::SourceGroup::from_group_id(writer_key),
                conf,
                1_700_000_000_000_000_000,
                brain_core::ExtractorId::from(0),
            )
        };
        let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
        sv.push(entry(1, 0.9));
        sv.push(entry(2, 0.9));
        s.evidence = EvidenceRef::Inline(Box::new(sv));

        let wtxn = db.write_txn().unwrap();
        resident_memory::write_memory(
            &wtxn,
            test_scope(),
            MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
        )
        .unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, s.id).unwrap().unwrap();
        // Expected: 1 - (1 - 0.9)^2 = 0.99 (zero age → decay = 1).
        assert!(
            (got.confidence - 0.99).abs() < 1e-3,
            "got {}",
            got.confidence
        );
    }

    #[test]
    fn create_keeps_wire_confidence_when_evidence_lacks_metadata() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "role-2");
        let pred = intern_fact_entity_pred(&mut db, "role_wire");

        // Inline evidence with confidence_milli = 0 (the wire-side
        // shape — the client decodes EvidenceRefWire::Inline into entries
        // with zero metadata).
        let mut s = fresh_fact(subj, pred, obj);
        s.confidence = 0.42;
        let entry_zero = EvidenceEntry {
            memory_id: MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: brain_core::ExtractorId::from(0),
        };
        let mut sv = SmallVec::<[EvidenceEntry; INLINE_EVIDENCE_CAP]>::new();
        sv.push(entry_zero);
        s.evidence = EvidenceRef::Inline(Box::new(sv));

        let wtxn = db.write_txn().unwrap();
        resident_memory::write_memory(
            &wtxn,
            test_scope(),
            MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
        )
        .unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::DEFAULT,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, s.id).unwrap().unwrap();
        // No aggregation: caller's confidence preserved verbatim.
        assert!(
            (got.confidence - 0.42).abs() < 1e-6,
            "got {}",
            got.confidence
        );
    }

    #[test]
    fn embed_queue_seed_all_live_reenqueues_live_statements() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "Priya");
        let obj1 = make_entity(&mut db, "Stripe");
        let obj2 = make_entity(&mut db, "Plaid");
        let pred = intern_fact_entity_pred(&mut db, "works_at");
        let f1 = fresh_fact(subj, pred, obj1);
        let f2 = fresh_fact(subj, pred, obj2);

        let (id1, id2) = {
            let wtxn = db.write_txn().unwrap();
            let a = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f1, 0)
                .unwrap();
            let b = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &f2, 0)
                .unwrap();
            wtxn.commit().unwrap();
            (a, b)
        };

        // `statement_create` auto-enqueues; simulate "embedded before a
        // crash" by draining the queue, then assert it's empty.
        {
            let wtxn = db.write_txn().unwrap();
            crate::statement::statement_embed_queue_remove_many(&wtxn, &[id1, id2]).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                crate::statement::statement_embed_queue_len(&rtxn).unwrap(),
                0
            );
        }

        // Restart rebuild source: re-enqueue every live statement.
        let seeded = {
            let wtxn = db.write_txn().unwrap();
            let n = crate::statement::statement_embed_queue_seed_all_live(&wtxn).unwrap();
            wtxn.commit().unwrap();
            n
        };
        assert_eq!(seeded, 2);

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            crate::statement::statement_embed_queue_len(&rtxn).unwrap(),
            2
        );
    }

    // -- S1: Event validity invariants (validate_statement_shape) ---------

    #[test]
    fn event_with_valid_from_rejected() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_event(subj, pred, T0 + 10);
        s.valid_from_unix_nanos = Some(T0);
        assert!(
            matches!(
                validate_statement_shape(&s),
                Err(StatementOpError::InvalidArgument(_))
            ),
            "an Event carrying valid_from must be rejected"
        );
    }

    #[test]
    fn event_with_valid_to_rejected() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_event(subj, pred, T0 + 10);
        s.valid_to_unix_nanos = Some(T0 + 20);
        assert!(matches!(
            validate_statement_shape(&s),
            Err(StatementOpError::InvalidArgument(_))
        ));
    }

    #[test]
    fn event_with_only_event_at_accepted() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let s = fresh_event(subj, pred, T0 + 10);
        assert!(validate_statement_shape(&s).is_ok());
    }

    #[test]
    fn fact_with_validity_accepted() {
        let subj = EntityId::new();
        let obj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_fact(subj, pred, obj);
        s.valid_from_unix_nanos = Some(T0);
        s.valid_to_unix_nanos = Some(T0 + 100);
        assert!(validate_statement_shape(&s).is_ok());
    }

    // -- S5: extracted_at is record time, independent of valid_from -------

    #[test]
    fn create_preserves_arrival_extracted_at_with_historical_valid_from() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "manager-role");
        let pred = intern_fact_entity_pred(&mut db, "role");

        // Caller supplies a historical valid_from; extracted_at must be the
        // arrival time passed to statement_create, not the historical date.
        let historical = 1_600_000_000_000_000_000u64;
        let arrival = 1_700_000_000_000_000_500u64;
        let mut s = fresh_fact(subj, pred, obj);
        s.valid_from_unix_nanos = Some(historical);

        let wtxn = db.write_txn().unwrap();
        let id = statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &s, arrival).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let stored = statement_get(&rtxn, id).unwrap().unwrap();
        assert_eq!(stored.valid_from_unix_nanos, Some(historical));
        // extracted_at is set by Statement::new_root from the value the
        // caller passed as `extracted_at_unix_nanos` (fresh_fact uses a
        // fixed base); the point of S5 is the handler always passes arrival
        // there — this asserts the two fields stay independent in storage.
        assert_ne!(stored.extracted_at_unix_nanos, historical);
    }

    // -- S2: only overlapping claims are paired by the ladder ------------

    /// Two claims over disjoint world-time intervals are not two values of
    /// one cell at one time, so the ladder is never asked to choose between
    /// them and both stay current. The interval intersection decides which
    /// pairs enter the ladder; it never decides the outcome of a pair.
    #[test]
    fn sequential_claims_on_a_single_valued_predicate_both_stay_current() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let engineer = make_entity(&mut db, "engineer-role");
        let manager = make_entity(&mut db, "manager-role");
        let pred = intern_fact_entity_pred_with_stateful(&mut db, "role", true);

        let mut f1 = fresh_fact(subj, pred, engineer);
        f1.valid_to_unix_nanos = Some(T0 + 100);
        let mut f2 = fresh_fact(subj, pred, manager);
        f2.valid_from_unix_nanos = Some(T0 + 200);

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &f1, T0).unwrap();
        statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &f2, T0 + 1).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [f1.id, f2.id] {
            let row = statement_get(&rtxn, id).unwrap().unwrap();
            assert_eq!(
                row.currency,
                brain_core::Currency::Current,
                "{id:?} describes its own period"
            );
        }
        let contesting =
            crate::statement::statements_contesting(&rtxn, test_scope(), subj, pred).unwrap();
        assert!(contesting.is_empty(), "nothing is contested");
    }

    /// Overlapping distinct objects on a single-valued predicate cannot both
    /// be current. The two claims come from two different writer channels, so
    /// rung 3 does not order them — one source correcting itself is an update,
    /// a disagreement needs two sources — and with no declared hierarchy and a
    /// predicate nobody declared volatile the ladder reaches its last rung. A
    /// contest leaves NO row current, which is the whole behavioural change:
    /// the old write path left both.
    #[test]
    fn overlapping_distinct_claims_leave_no_row_current() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let engineer = make_entity(&mut db, "engineer-role");
        let manager = make_entity(&mut db, "manager-role");
        let pred = intern_fact_entity_pred_with_stateful(&mut db, "role", true);

        let mut f1 = fresh_fact(subj, pred, engineer);
        f1.valid_from_unix_nanos = Some(T0);
        f1.valid_to_unix_nanos = Some(T0 + 300);
        let mut f2 = fresh_fact(subj, pred, manager);
        f2.writer = brain_core::WriterChannel::first_party(2);
        f2.valid_from_unix_nanos = Some(T0 + 100);
        f2.valid_to_unix_nanos = Some(T0 + 400);

        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &f1, T0).unwrap();
        statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &f2, T0 + 1).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [f1.id, f2.id] {
            let row = statement_get(&rtxn, id).unwrap().unwrap();
            assert_eq!(row.currency, brain_core::Currency::Contested, "{id:?}");
            assert_eq!(row.state_since_unix_nanos, T0 + 1);
            assert!(!row.is_current(T0 + 1), "{id:?} must not be reportable");
        }
        let contesting =
            crate::statement::statements_contesting(&rtxn, test_scope(), subj, pred).unwrap();
        assert_eq!(
            contesting.len(),
            2,
            "a read of the cell returns every contesting claim"
        );
        let current = statement_list(
            &rtxn,
            test_scope(),
            &StatementListFilter {
                subject: Some(subj),
                predicate: Some(pred),
                kind: Some(StatementKind::Fact),
                current_only: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            current.is_empty(),
            "a contested cell has no current claim to answer from"
        );
    }

    // ── declared subject domain ─────────────────────────────────────────

    /// Intern a Fact predicate declaring `subject: Entity<entity_type>`
    /// and an unconstrained object.
    fn intern_subject_typed_pred(
        db: &mut crate::MetadataDb,
        name: &str,
        subject_entity_type: brain_core::EntityTypeId,
    ) -> PredicateId {
        use crate::schema::predicate::ObjectConstraint;
        let wtxn = db.write_txn().unwrap();
        let id = crate::schema::predicate::predicate_intern_with_subject(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            ObjectConstraint::ANY,
            subject_entity_type.raw(),
            /* schema_version */ 1,
            "",
            false,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    #[test]
    fn declared_subject_entity_type_accepts_conforming_subject() {
        let (_dir, mut db) = open_db();
        let org_subject = make_entity_typed(&mut db, "an-org", ORGANIZATION_ID);
        let object = make_entity(&mut db, "some-object");
        let pred = intern_subject_typed_pred(&mut db, "org_only_pred", ORGANIZATION_ID);

        let s = fresh_fact(org_subject, pred, object);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, s.id).unwrap().is_some());
    }

    #[test]
    fn declared_subject_entity_type_rejects_wrong_type() {
        // The real defect this closes: `prefers_fidelity` is a thing a
        // BUILDER wants, and nothing stopped it being written against the
        // environment instead. `object` could never express that.
        let (_dir, mut db) = open_db();
        let person_subject = make_entity(&mut db, "a-person");
        let object = make_entity(&mut db, "some-object-2");
        let pred = intern_subject_typed_pred(&mut db, "org_only_pred_2", ORGANIZATION_ID);

        let s = fresh_fact(person_subject, pred, object);
        let wtxn = db.write_txn().unwrap();
        let err = statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0)
            .expect_err("a wrong-typed subject must be refused");
        match err {
            StatementOpError::SubjectEntityTypeMismatch {
                expected, actual, ..
            } => {
                assert_eq!(expected, ORGANIZATION_ID);
                assert_ne!(actual, ORGANIZATION_ID);
            }
            other => panic!("expected SubjectEntityTypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn an_undeclared_subject_domain_admits_any_subject() {
        // Every schema written before the `subject` field means `0` here.
        // If this check fired on `0` it would reject essentially every
        // existing write.
        let (_dir, mut db) = open_db();
        let person_subject = make_entity(&mut db, "any-person");
        let object = make_entity(&mut db, "some-object-3");
        let pred =
            intern_subject_typed_pred(&mut db, "unconstrained_pred", brain_core::EntityTypeId(0));

        let s = fresh_fact(person_subject, pred, object);
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, test_scope(), brain_core::SessionId::DEFAULT, &s, 0).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, s.id).unwrap().is_some());
    }

    /// The safety property of predicate GC: a coined predicate that a live
    /// statement still uses must survive. Lives here because this module owns
    /// the fixtures that can create a real statement; the reclaim itself is in
    /// `schema::predicate`.
    #[test]
    fn predicate_gc_spares_a_coined_predicate_that_statements_still_use() {
        use crate::schema::predicate::predicate_reclaim_orphans;
        use crate::tables::predicate::PREDICATES_BY_SCOPE_TABLE;
        use crate::tables::scope::SPACE_BASE;

        const DAY: u64 = 24 * 60 * 60 * 1_000_000_000;
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "priya");
        let obj = make_entity(&mut db, "ada");

        // Coin it the way a write does, not via the declared path.
        let pred = {
            let wtxn = db.write_txn().unwrap();
            let id = crate::schema::predicate::predicate_intern_or_get(
                &wtxn,
                crate::tables::scope::DeclScope::base("test"),
                "mentors",
                1,
                0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };
        {
            let wtxn = db.write_txn().unwrap();
            let s = fresh_fact(subj, pred, obj);
            statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &s, T0).unwrap();
            wtxn.commit().unwrap();
        }

        // Well past grace, but still referenced.
        let summary = {
            let wtxn = db.write_txn().unwrap();
            let s = predicate_reclaim_orphans(&wtxn, 365 * DAY, 7 * DAY, 100, false).unwrap();
            wtxn.commit().unwrap();
            s
        };
        assert_eq!(
            summary.reclaimed, 0,
            "a referenced predicate is never dropped"
        );
        assert_eq!(summary.still_referenced, 1);

        let rtxn = db.read_txn().unwrap();
        let idx = rtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
        assert!(
            idx.get(&(SPACE_BASE, "test:mentors")).unwrap().is_some(),
            "the predicate row survives"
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

    /// Two claims in one single-valued cell, from DIFFERENT writer channels,
    /// ordered only by `valid_from`. Equal tiers close rung 1, a `Value`
    /// object refines nothing so rung 2 cannot fire, and the two channels
    /// close rung 3's one-channel disjunct — so the predicate's `volatile`
    /// declaration is the only thing that can order the pair.
    ///
    /// Returns the stored currency of `(earlier, later)` once both are written.
    fn world_time_cell_across_channels(
        volatile: bool,
    ) -> (brain_core::Currency, brain_core::Currency) {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "ada");
        let pred = intern_attribute_value_pred(&mut db, "lives_in");
        if volatile {
            let wtxn = db.write_txn().unwrap();
            predicate_set_volatile(&wtxn, pred, true).unwrap();
            wtxn.commit().unwrap();
        }

        let mut earlier = fresh_attr(subj, pred, "lisbon");
        earlier.valid_from_unix_nanos = Some(T0);
        let earlier_id = earlier.id;
        {
            let wtxn = db.write_txn().unwrap();
            statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &earlier, T0).unwrap();
            wtxn.commit().unwrap();
        }

        let mut later = fresh_attr(subj, pred, "berlin");
        later.writer = brain_core::WriterChannel::first_party(2);
        later.valid_from_unix_nanos = Some(T0 + 1_000);
        let later_id = later.id;
        {
            let wtxn = db.write_txn().unwrap();
            statement_create(&wtxn, test_scope(), SessionId::DEFAULT, &later, T0 + 1_000).unwrap();
            wtxn.commit().unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        (
            statement_get(&rtxn, earlier_id).unwrap().unwrap().currency,
            statement_get(&rtxn, later_id).unwrap().unwrap().currency,
        )
    }

    /// A predicate declared `volatile` is one whose value legitimately
    /// changes, so a later `valid_from` from another channel supersedes the
    /// claim on record rather than disputing it.
    #[test]
    fn a_volatile_predicate_lets_a_later_valid_from_supersede_across_channels() {
        let (earlier, later) = world_time_cell_across_channels(true);
        assert_eq!(
            earlier,
            brain_core::Currency::Superseded,
            "the claim on record is displaced by the later value"
        );
        assert_eq!(
            later,
            brain_core::Currency::Current,
            "and the later value is the one a read reports"
        );
    }

    /// The same pair on a predicate that declares nothing is a disagreement
    /// between two sources, not an update: no claim in the cell is current.
    #[test]
    fn a_predicate_that_declares_nothing_contests_the_same_pair() {
        let (earlier, later) = world_time_cell_across_channels(false);
        assert_eq!(
            earlier,
            brain_core::Currency::Contested,
            "an undeclared predicate's value does not change, so a second \
             source disputes it"
        );
        assert_eq!(later, brain_core::Currency::Contested);
    }
}
