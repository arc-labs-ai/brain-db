//! Statement tombstone and retract intent.
//!
//! Physical reclamation lives in [`crate::extractor::sweep`].

use crate::StatementWriteTransaction;
use brain_core::{
    Currency, EntityId, EvidenceOverflowId, EvidenceRef, PredicateId, StatementId, StatementObject,
    TombstoneReason,
};
use redb::ReadableTable;

use crate::evidence_reclaim::read_statement_evidence_entries_w;
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::statement::{
    cell_index_key, decode_object, object_index_key_of, occurred_index_key_of, subject_kind_byte,
    OpenStatementRows, StatementMetadata, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_OCCURRED_TABLE,
};

use super::resolve::settle_contest_after_withdrawal;
use super::{RecordView, StatementOpError};

/// The stored state a tombstone for `reason` leaves the claim in.
///
/// The reason names the state, because the two are not the same fact:
/// `Retracted` is withdrawal by an operation naming the claim, while
/// `Unsupported` is a claim whose evidence is all gone — not current, not
/// deleted, revivable (**I7**). A FORGET of the last memory that evidenced a
/// generated claim produces the second and never the first, or a `FORGET`
/// would be indistinguishable from a retraction and §9's cascade could not
/// report what it did.
///
/// `Stale` has no reason byte, and that is not an omission: a claim that lost
/// only *some* of its evidence is not tombstoned at all — the cascade leaves
/// it on record with its confidence recomputed — so no tombstone can name
/// that state.
///
/// The reason is what names the state, rather than a separate argument,
/// because the reason byte is what the WAL record carries: a state a caller
/// passed in beside it would be a rule replay reads from an input the record
/// does not have (**I3**), and a live tombstone and its replay would then be
/// free to disagree about the stored state.
#[must_use]
pub const fn tombstone_currency(reason: TombstoneReason) -> Currency {
    match reason {
        TombstoneReason::SourceMemoryForgotten => Currency::Unsupported,
        TombstoneReason::UserRequest
        | TombstoneReason::SchemaInvalidation
        | TombstoneReason::ExtractorRetraction
        | TombstoneReason::Retract
        | TombstoneReason::RetentionExpired => Currency::Retracted,
    }
}

/// Soft delete. Sets `tombstoned / tombstoned_at / tombstone_reason`, moves
/// the claim's stored state to the one [`tombstone_currency`] names for the
/// reason with the instant it entered it, and flips the by-subject
/// `is_current` bit. An explicit withdrawal of an unsupported claim ends
/// its eligibility for a source restore. A withdrawal by operation settles
/// a pending contest with fewer than two live contestants. An evidence-state
/// tombstone does not settle the contest.
///
/// The state carries `state_since` so a read at an earlier record time still
/// reports the state the claim was in then.
///
/// Forgetting the last evidence makes the claim unsupported regardless of
/// its prior currency.
pub fn statement_tombstone(
    wtxn: &StatementWriteTransaction,
    id: StatementId,
    reason: TombstoneReason,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    let mut row = {
        let t = wtxn.open_statement_rows()?;
        let r: Option<StatementMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
        r.ok_or(StatementOpError::NotFound(id))?
    };
    let state = tombstone_currency(reason);
    let finalizes_withdrawal = row.tombstone_reason
        == TombstoneReason::SourceMemoryForgotten.as_u8()
        && !state.is_evidence_state();
    if row.is_tombstoned() && !finalizes_withdrawal {
        return Ok(());
    }
    let contestant_before =
        (!state.is_evidence_state() && RecordView::Present.contested(&row)).then(|| row.clone());
    let was_current = row.is_current != 0;
    let subject_bytes = row.subject_entity_bytes;
    let kind_byte = row.kind;
    let pred = row.predicate_id;
    // Tear down the SAME scoped index keys the row was written under.
    let scope = row.scope();

    row.tombstoned = 1;
    row.tombstoned_at_unix_nanos.get_or_insert(now_unix_nanos);
    row.tombstone_reason = reason.as_u8();
    // Record-time invalidation: tombstoning is the moment the substrate
    // stops recording the row as truth. Always stamp — callers that
    // pass `0` get a zero-stamped row (reads as epoch-time at as-of
    // queries, but a tombstoned row is still tombstoned at any later
    // as_of).
    row.record_invalidated_at_unix_nanos
        .get_or_insert(now_unix_nanos);
    row.currency = super::resolve::currency_to_byte(state);
    row.state_since_unix_nanos = now_unix_nanos;
    row.is_current = 0;
    if let Some(key) = occurred_index_key_of(&row) {
        wtxn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?.remove(key)?;
    }

    crate::space_occurrence::forget_event_fact(wtxn, id, None)
        .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
    if !state.is_evidence_state() && row.canonical_citations().next().is_some() {
        withdraw_reverse_coverage(wtxn, &mut row)?;
    }

    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&row.statement_id_bytes, &row)?;
    }
    if was_current {
        super::row_write::flip_by_subject_to_noncurrent(
            wtxn,
            scope,
            subject_bytes,
            kind_byte,
            pred,
            &row.statement_id_bytes,
        )?;
        // A tombstoned row is no longer current — drop its
        // predicate-bucket entry so predicate-anchored queries stop
        // returning it. Ownership-guarded (a superseded row's entry is
        // already gone; this is then a no-op).
        super::remove_from_predicate_index(
            wtxn,
            scope,
            pred,
            kind_byte,
            row.confidence,
            &row.statement_id_bytes,
        )?;
    }
    if let Some(before) = contestant_before {
        settle_contest_after_withdrawal(wtxn, &before, now_unix_nanos)?;
    }
    // A tombstoned statement stops being a probe target for the question
    // bridge, and its question vectors go with it — but not here and not in
    // this transaction. The aid vectors are rows in `aids.cache`
    // (`crate::aids`), a separate file this transaction cannot reach, and the
    // retirement happens where the IN-RAM retirement already happens: the
    // writer's post-commit side effects, the one site that enumerates every
    // tombstoned and superseded statement and holds the store the cache hangs
    // off. Until it runs, a retired statement's aid row survives, and two
    // things make that a cache miss rather than a wrong answer: a bridge hit
    // is validated against the statement row before it reaches a reader, and
    // the boot rebuild drops a row whose statement is gone or retired.
    Ok(())
}

/// Currency of a claim whose evidence is restored. A displaced claim with a
/// recorded successor remains `Superseded`. A named member of a pending contest
/// rejoins as `Contested`. A named member of a closed contest returns as
/// `Current` if the cell has no current claim, or `Superseded` with no
/// `superseded_by` if the cell already has a current claim. A claim outside
/// those cases returns as `Current` if it was current before the forget and
/// `Superseded` otherwise.
pub fn restored_currency(
    wtxn: &StatementWriteTransaction,
    row: &StatementMetadata,
    prior_is_current: bool,
) -> Result<Currency, StatementOpError> {
    if row.superseded_by_bytes.is_some() {
        return Ok(Currency::Superseded);
    }
    if row.subject_kind == subject_kind_byte::ENTITY {
        let scope = row.scope();
        let subject = EntityId::from_bytes(row.subject_entity_bytes);
        let predicate = PredicateId(row.predicate_id);
        let key = contest_index_key(scope, subject, predicate);
        let contest = wtxn
            .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?
            .get(&key)?
            .map(|entry| entry.value());
        if let Some(contest) = contest {
            if contest
                .contradicting_statement_ids
                .contains(&row.statement_id_bytes)
            {
                if contest.outcome == contradiction_outcome::PENDING {
                    return Ok(Currency::Contested);
                }
                let current_key =
                    |id| cell_index_key(scope, row.subject_entity_bytes, row.predicate_id, 1, id);
                let cell = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
                if cell
                    .range(current_key([0; 16])..=current_key([0xff; 16]))?
                    .next()
                    .transpose()?
                    .is_some()
                {
                    return Ok(Currency::Superseded);
                }
                return Ok(Currency::Current);
            }
        }
    }
    Ok(if prior_is_current {
        Currency::Current
    } else {
        Currency::Superseded
    })
}

pub fn withdraw_reverse_coverage(
    txn: &StatementWriteTransaction,
    row: &mut StatementMetadata,
) -> Result<(), StatementOpError> {
    let scope = row.scope();
    let id = row.statement_id_bytes;
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let evidence = read_statement_evidence_entries_w(txn, row)?;
    let mut by_evidence = txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
    for source in evidence.into_iter().map(|entry| entry.memory_id) {
        by_evidence.remove((ns, space, source.to_be_bytes(), id))?;
        row.remove_canonical_citations(source);
    }
    let prior = row
        .evidence_overflow_id_bytes
        .map(|bytes| EvidenceRef::Overflow(EvidenceOverflowId::from(bytes)))
        .unwrap_or_default();
    let extracted_at = row.extracted_at_unix_nanos;
    super::cell::restore_evidence(txn, row, Vec::new(), &prior, extracted_at)?;
    if let StatementObject::Entity(object) =
        decode_object(&row.object_blob).ok_or(StatementOpError::DecodeFailed)?
    {
        txn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?
            .remove(object_index_key_of(row, object.to_bytes()))?;
    }
    if let Some(key) = occurred_index_key_of(row) {
        txn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?.remove(key)?;
    }
    Ok(())
}

/// Hard-delete intent. Tombstones the row and stamps the durable
/// [`TombstoneReason::Retract`] marker so the periodic reclamation GC
/// worker ([`crate::extractor::sweep::reclaim_retracted_statements`])
/// physically removes it from every table after the grace period. The
/// caller's `reason` is ignored for the stored byte — retract is its
/// own reason — but kept in the signature for call-site symmetry with
/// [`statement_tombstone`]; pass the audit reason for any out-of-band
/// logging the caller does.
pub fn statement_retract(
    wtxn: &StatementWriteTransaction,
    id: StatementId,
    _reason: TombstoneReason,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    statement_tombstone(wtxn, id, TombstoneReason::Retract, now_unix_nanos)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::aids::question::statement_question_put;
    use crate::aids::tables::STATEMENT_QUESTION_VECTORS_TABLE;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::{statement_create, statement_get};
    use brain_core::{
        Entity, EntityType, EvidenceRef, Slot, Statement, StatementKind, StatementObject,
        StatementValue, SubjectRef,
    };
    use brain_core::{EntityId, ExtractorId, PredicateId};

    fn test_scope() -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(
            brain_core::NamespaceId::SYSTEM.raw(),
            [0xAB; 16],
        )
    }

    fn open_db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("md.redb"),
            test_scope().namespace_id,
        );
        (dir, db)
    }

    fn make_entity(db: &mut crate::MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.to_string(),
            normalize_name(name),
            1_700_000_000_000_000_000,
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
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_fact(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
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
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn fresh_fact(subject: EntityId, predicate: PredicateId, value: &str) -> Statement {
        Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        )
    }

    fn question_rows(aids: &crate::AidsCache, id: StatementId) -> usize {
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

    /// One reason names an evidence state and the rest name a withdrawal, so
    /// a read can tell a claim that lost its grounds from one somebody
    /// withdrew (**I7**). Enumerated over every reason byte, because the
    /// defect this protects against was one state hard-coded for all of them.
    #[test]
    fn only_a_forgotten_source_names_an_evidence_state() {
        for reason in [
            TombstoneReason::SourceMemoryForgotten,
            TombstoneReason::UserRequest,
            TombstoneReason::SchemaInvalidation,
            TombstoneReason::ExtractorRetraction,
            TombstoneReason::Retract,
            TombstoneReason::RetentionExpired,
        ] {
            let state = tombstone_currency(reason);
            assert_eq!(
                state.is_evidence_state(),
                reason == TombstoneReason::SourceMemoryForgotten,
                "{reason:?} names {state:?}"
            );
            assert!(!state.reportable(), "{reason:?} must leave no readable row");
        }
    }

    #[test]
    fn tombstone_stamps_record_invalidated_at() {
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "ada");
        let pred = intern_fact(&mut db, "knows");
        let s = fresh_fact(subj, pred, "lovelace");
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::NONE,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let tomb_now: u64 = 1_700_000_000_000_000_750;
        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(&wtxn, s.id, TombstoneReason::UserRequest, tomb_now).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, s.id).unwrap().unwrap();
        assert!(got.tombstoned);
        assert_eq!(got.tombstoned_at_unix_nanos, Some(tomb_now));
        assert_eq!(got.record_invalidated_at_unix_nanos, Some(tomb_now));
    }

    #[test]
    fn tombstone_removes_predicate_bucket_entry() {
        use crate::tables::statement::{confidence_bucket, STATEMENTS_BY_PREDICATE_TABLE};
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "ada-byp");
        let pred = intern_fact(&mut db, "byp");
        let s = fresh_fact(subj, pred, "v"); // confidence 0.9 -> bucket 9
        let bucket = confidence_bucket(0.9);
        let stmt_id = s.id;
        let sid_bytes = stmt_id.to_bytes();
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::NONE,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let sc = test_scope();
        // The predicate-bucket key now carries the scope prefix + the
        // trailing statement id (multi-value). Build the exact key.
        let pkey = (
            sc.namespace_id,
            sc.space_id_bytes,
            pred.raw(),
            StatementKind::Fact.as_u8(),
            bucket,
            sid_bytes,
        );

        // Live row has a predicate-bucket entry pointing at it.
        {
            let rtxn = db.read_txn().unwrap();
            let t = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
            let got = t.get(&pkey).unwrap();
            assert_eq!(got.map(|g| g.value()), Some(sid_bytes));
        }

        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(
            &wtxn,
            stmt_id,
            TombstoneReason::UserRequest,
            1_700_000_000_000_000_500,
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Tombstoned row is gone from the predicate-bucket index.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE).unwrap();
        let got = t.get(&pkey).unwrap();
        assert!(
            got.is_none(),
            "tombstone must remove the predicate-bucket entry"
        );
    }

    #[test]
    fn double_tombstone_keeps_first_invalidation_timestamp() {
        // Re-tombstoning is a no-op (early return), so the
        // `record_invalidated_at` stays at the first call's wall-clock.
        let (_dir, mut db) = open_db();
        let subj = make_entity(&mut db, "ada-double");
        let pred = intern_fact(&mut db, "knows_double");
        let s = fresh_fact(subj, pred, "lovelace");
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(
            &wtxn,
            test_scope(),
            brain_core::SessionId::NONE,
            &s,
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let first: u64 = 1_700_000_000_000_000_500;
        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(&wtxn, s.id, TombstoneReason::UserRequest, first).unwrap();
        wtxn.commit().unwrap();

        let later: u64 = 1_700_000_000_000_001_500;
        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(&wtxn, s.id, TombstoneReason::UserRequest, later).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, s.id).unwrap().unwrap();
        assert_eq!(got.record_invalidated_at_unix_nanos, Some(first));
    }

    /// A tombstone does NOT remove the statement's question vectors, and it
    /// cannot: they are rows in `aids.cache` (`crate::aids`) and this
    /// transaction is the row store's.
    ///
    /// Pinned as an intended absence because the opposite was true until §2's
    /// file was built, and because the two mechanisms that make it safe live
    /// elsewhere and must not be removed: `brain_ops`'s semantic retriever
    /// validates every bridge hit against the statement row before returning
    /// it, and the boot rebuild drops an aid row whose statement is gone or
    /// retired rather than inserting it as a probe target. The retirement
    /// itself happens in the writer's post-commit side effects, beside the
    /// in-RAM retirement of the same points.
    #[test]
    fn a_tombstone_leaves_the_aid_cache_alone_because_it_is_another_file() {
        let (dir, mut db) = open_db();
        let aids = crate::AidsCache::open(dir.path().join(crate::AIDS_CACHE_FILE)).unwrap();
        let subject = make_entity(&mut db, "tombstone-aid-cache");
        let predicate = intern_fact(&mut db, "tombstone-aid-cache-p");
        let claim = fresh_fact(subject, predicate, "paris");
        {
            let wtxn = db.statement_write_txn().unwrap();
            statement_create(&wtxn, test_scope(), brain_core::SessionId::NONE, &claim, 1).unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = aids.write_txn().unwrap();
            for index in 0..2u8 {
                statement_question_put(
                    &wtxn,
                    claim.id,
                    index,
                    Slot::Object,
                    &[0.0; brain_core::VECTOR_DIM],
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let wtxn = db.statement_write_txn().unwrap();
        statement_tombstone(&wtxn, claim.id, TombstoneReason::UserRequest, 2).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(statement_get(&rtxn, claim.id).unwrap().unwrap().tombstoned);
        assert_eq!(
            question_rows(&aids, claim.id),
            2,
            "the row store cannot reach the aid cache, and does not pretend to",
        );
    }
}
