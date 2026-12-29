//! Statement supersession.
//!
//! The sync, in-write-txn primitive [`statement_supersede`] — the atomic
//! two-step "flip old to is_current=0, insert new with chain_root + version
//! filled in" — plus the statement-similarity + LLM-judge surfaces
//! ([`StatementSimilaritySource`], [`StatementJudge`]) the extraction path's
//! negation/disambiguation flows consult. The live supersession/contradiction
//! decision itself is made by [`crate::statement::statement_create`] (see
//! `crud.rs`); this module only supplies the primitive + the surfaces.

use crate::StatementWriteTransaction;
use std::future::Future;
use std::pin::Pin;

use brain_core::{EntityId, PredicateId, StatementId, StatementKind};
use brain_core::{Statement, SubjectRef};
use redb::{ReadTransaction, ReadableTable};

use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::scope::RowScope;
use crate::tables::statement::{subject_kind_byte, OpenStatementRows, StatementMetadata};

use super::resolve::currency_byte;
use super::row_write::{
    flip_by_subject_to_noncurrent, insert_new_statement, recompute_confidence_from_evidence,
    validate_statement_shape,
};
use super::StatementOpError;

// ---------------------------------------------------------------------------
// statement_supersede (sync, in-write-txn primitive — unchanged behaviour).
// ---------------------------------------------------------------------------

/// Supersede `old_id` with `new_statement`. Atomic two-step inside
/// `wtxn`: insert new (and chain row), update old in place + flip
/// `is_current` bit, move it to `Superseded` with the instant it entered
/// that state, bound `valid_to` by the new row's `valid_from`, and
/// stamp `record_invalidated_at` to mark when the substrate
/// stopped believing the prior row.
///
/// The ladder decides which claim in a cell survives a *write*
/// ([`crate::statement::resolve`]); this is the primitive an explicit
/// supersede operation names a row with.
pub fn statement_supersede(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    old_id: StatementId,
    new_statement: &Statement,
    now_unix_nanos: u64,
) -> Result<StatementId, StatementOpError> {
    validate_statement_shape(new_statement)?;

    // Load old.
    let mut old = {
        let t = wtxn.open_statement_rows()?;
        let row: Option<StatementMetadata> = t.get(&old_id.to_bytes())?.map(|g| g.value());
        row.ok_or(StatementOpError::NotFound(old_id))?
    };
    // Tenant wall (authoritative). The old row's owning scope is adopted
    // for the new row + every rewritten index key, so a caller from a
    // different tenant could otherwise re-home its replacement into the
    // victim's scope. The caller must own `old`; a row owned by another
    // tenant reads as NotFound (no existence leak), exactly like a
    // missing one. Once past this guard the caller scope and the row's
    // own scope are identical, so adopting either is safe.
    if scope != old.scope() {
        return Err(StatementOpError::NotFound(old_id));
    }

    // Pre-conditions.
    if old.currency == currency_byte::CONTESTED {
        let contest = if old.subject_kind == subject_kind_byte::ENTITY {
            let key = contest_index_key(
                scope,
                EntityId::from_bytes(old.subject_entity_bytes),
                PredicateId::from(old.predicate_id),
            );
            let audit = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
            let row = audit.get(&key)?.map(|guard| guard.value());
            row.filter(|row| row.outcome == contradiction_outcome::PENDING)
                .map(|row| row.audit_id())
        } else {
            None
        };
        return Err(StatementOpError::Contested {
            statement: old_id,
            contest,
        });
    }
    if old.is_tombstoned() {
        return Err(StatementOpError::AlreadyTombstoned(old_id));
    }
    if let Some(succ) = old.superseded_by_bytes {
        return Err(StatementOpError::AlreadySuperseded(
            old_id,
            StatementId::from(succ),
        ));
    }
    let old_kind = old.kind().ok_or(StatementOpError::InvalidArgument(
        "old row has unknown kind",
    ))?;
    if old_kind == StatementKind::Event {
        return Err(StatementOpError::EventCannotSupersede);
    }
    if old_kind != new_statement.kind {
        return Err(StatementOpError::KindMismatch {
            old: old_kind,
            new: new_statement.kind,
        });
    }
    if old.subject_entity_bytes
        != match new_statement.subject {
            SubjectRef::Entity(e) => e.to_bytes(),
            SubjectRef::Pending(audit) => audit.to_bytes(),
            SubjectRef::Memory(id) => id.to_be_bytes(),
            SubjectRef::Literal(id) => id.to_bytes(),
        }
    {
        return Err(StatementOpError::SubjectMismatch);
    }
    if old.predicate_id != new_statement.predicate.raw() {
        return Err(StatementOpError::PredicateMismatch);
    }

    // ID uniqueness on new.
    {
        let t = wtxn.open_statement_rows()?;
        if t.get(&new_statement.id.to_bytes())?.is_some() {
            return Err(StatementOpError::AlreadyExists(new_statement.id));
        }
    }

    // Compute new chain_root + version.
    let chain_root_bytes = if old.supersedes_bytes.is_none() {
        old.statement_id_bytes
    } else {
        old.chain_root_bytes
    };
    let new_version = old.version.saturating_add(1);

    // Build the new row with derived fields filled in.
    let mut new_to_insert = new_statement.clone();
    new_to_insert.version = new_version;
    new_to_insert.supersedes = Some(old_id);
    new_to_insert.superseded_by = None;
    new_to_insert.chain_root = StatementId::from(chain_root_bytes);
    new_to_insert.currency = brain_core::Currency::Current;
    new_to_insert.state_since_unix_nanos = now_unix_nanos;

    // Aggregate confidence over per-entry evidence metadata when
    // present (shared with statement_create — wire-vs-in-process split).
    let extracted_at = new_to_insert.extracted_at_unix_nanos;
    recompute_confidence_from_evidence(wtxn, scope, &mut new_to_insert, extracted_at)?;

    let old_subject_bytes = old.subject_entity_bytes;
    let old_kind_byte = old.kind;
    let old_pred = old.predicate_id;
    let old_was_current = old.is_current != 0;

    old.superseded_by_bytes = Some(new_to_insert.id.to_bytes());
    // The displaced claim's world-time end comes from the winner's
    // `valid_from`, never from its record time, or "when did X stop being
    // true" always answers "when we were told otherwise". A claim with no
    // declared start became true no later than it was recorded. The
    // displaced claim never ends before its own start.
    if old.kind != StatementKind::Event.as_u8() {
        old.close_for_successor(
            new_to_insert
                .valid_from_unix_nanos
                .unwrap_or(new_to_insert.extracted_at_unix_nanos),
        );
    }
    // Record-time invalidation: the substrate stops believing the prior
    // row at supersession wall-clock. Callers that pass `0` ("did not
    // stamp") get the new row's extraction time instead, so the field
    // never carries a zero — zero would read as "invalidated at the
    // unix epoch", a false positive for as-of filters.
    let invalidated_at = if now_unix_nanos == 0 {
        new_to_insert.extracted_at_unix_nanos
    } else {
        now_unix_nanos
    };
    old.record_invalidated_at_unix_nanos = Some(invalidated_at);
    old.currency = super::resolve::currency_to_byte(brain_core::Currency::Superseded);
    old.state_since_unix_nanos = invalidated_at;
    old.is_current = 0;

    {
        let mut t = wtxn.open_statement_rows_mut()?;
        t.put_graph_row(&old.statement_id_bytes, &old)?;
    }

    crate::space_occurrence::forget_event_fact(wtxn, old_id, None).map_err(|error| {
        StatementOpError::Storage(redb::StorageError::Io(std::io::Error::other(error)))
    })?;

    // Flip the by-subject index for old: current -> non-current.
    if old_was_current {
        flip_by_subject_to_noncurrent(
            wtxn,
            scope,
            old_subject_bytes,
            old_kind_byte,
            old_pred,
            &old.statement_id_bytes,
        )?;
        // The old row is no longer current — drop its predicate-bucket
        // entry before the new row (possibly) claims the same bucket
        // below. Ownership-guarded so it never evicts a sibling.
        crate::statement::remove_from_predicate_index(
            wtxn,
            scope,
            old_pred,
            old_kind_byte,
            old.confidence,
            &old.statement_id_bytes,
        )?;
    }

    // A superseded statement is retained as chain history but is no longer
    // answerable, so it stops being a probe target in the question bridge —
    // retired alongside the in-RAM points in the writer's post-commit side
    // effects, because the aid vectors are rows in a separate file
    // (`crate::aids`) that this transaction cannot reach. The replacement
    // generates its own questions through the embed queue.

    // Insert new statement + all indexes. The new row carries the new
    // utterance's session (auto-supersede within `statement_create` passes
    // its create session through; the explicit supersede paths pass the
    // caller's).
    insert_new_statement(wtxn, scope, session, &new_to_insert)?;

    Ok(new_to_insert.id)
}

// ---------------------------------------------------------------------------
// Statement similarity + judge surfaces (used by the extraction path's
// negation/disambiguation flows).
// ---------------------------------------------------------------------------

/// One candidate returned by [`StatementSimilaritySource`]: the
/// existing statement that's near the new one in embedding space.
#[derive(Debug, Clone)]
pub struct StatementSimilarityCandidate {
    pub statement_id: StatementId,
    pub statement: Statement,
    /// Cosine similarity in `[-1, 1]`; `1.0` is identical. Tier
    /// thresholds compare against this value.
    pub score: f32,
}

/// Abstracts the per-shard statement HNSW so the decider stays free
/// of `brain-index` (which would invert the dep graph). Implementations
/// live in the worker / extractor crates that own the index handle.
pub trait StatementSimilaritySource {
    /// Return the top-k candidates near `query_vector`, sorted by
    /// `score` descending. The caller-supplied `rtxn` is the read
    /// txn the decider used for Tier 0; passing it through lets the
    /// source materialise full [`Statement`] rows from the same
    /// snapshot so Tier 1/2 sees consistent state.
    fn nearest(
        &self,
        rtxn: &ReadTransaction,
        query_vector: &[f32],
        k: usize,
    ) -> Result<Vec<StatementSimilarityCandidate>, StatementOpError>;
}

/// Tier 2 LLM judge. Returns one of three verdicts for a pair of
/// statements that are similar but not Tier 1 (cosine in the
/// `[judge_lower, auto_supersede)` band).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeVerdict {
    Supersedes,
    Contradicts,
    Coexists,
}

/// Error surface for the judge call. Held as a boxed message string
/// to avoid coupling the metadata crate to the LLM transport's error
/// types.
#[derive(Debug, thiserror::Error)]
pub enum JudgeError {
    #[error("judge transport: {0}")]
    Transport(String),
    #[error("judge response could not be parsed: {0}")]
    Parse(String),
}

/// Future returned by the judge. Boxed so the trait stays object-safe
/// without pulling `async_trait` or `futures` into the metadata crate.
pub type JudgeFuture<'a> =
    Pin<Box<dyn Future<Output = Result<JudgeVerdict, JudgeError>> + Send + 'a>>;

/// LLM judge surface. The implementation lives in `brain-extractors`
/// where the LLM client and prompt cache already reside.
pub trait StatementJudge: Send + Sync {
    /// `namespace` is the tenant whose statements are being judged.
    ///
    /// It is explicit rather than derived because [`Statement`] carries no
    /// namespace of its own, and under BYOK the judgement is billed to that
    /// tenant's provider key — the same key that paid for the extraction which
    /// produced these statements. Defaulting it would silently bill the wrong
    /// party, so the caller is required to supply it.
    fn judge_supersedes<'a>(
        &'a self,
        namespace: &'a str,
        new_stmt: &'a Statement,
        existing_stmt: &'a Statement,
        rtxn: &'a ReadTransaction,
    ) -> JudgeFuture<'a>;
}

#[cfg(test)]
mod tests {
    use super::JudgeError;

    /// The judge reports exactly two failure modes: the call did not complete,
    /// or its answer did not parse. This match is exhaustive, so a third
    /// variant would stop the crate compiling here.
    #[test]
    fn judge_error_has_only_transport_and_parse() {
        let err = JudgeError::Parse("x".to_string());
        match err {
            JudgeError::Transport(_) | JudgeError::Parse(_) => {}
        }
    }
}

#[cfg(all(test, not(miri)))]
mod question_vector_tests {
    use redb::ReadableTable;

    use super::statement_supersede;
    use crate::aids::question::statement_question_put;
    use crate::aids::tables::STATEMENT_QUESTION_VECTORS_TABLE;
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::schema::predicate::predicate_intern;
    use crate::statement::crud::{statement_create, statement_get};
    use crate::tables::scope::{DeclScope, RowScope};
    use brain_core::{
        Entity, EntityId, EntityType, EvidenceRef, ExtractorId, PredicateId, SessionId, Slot,
        Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
    };

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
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
        let entity = Entity::new_active(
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
            &entity,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_fact(db: &mut crate::MetadataDb, name: &str) -> PredicateId {
        intern_predicate(db, name, false)
    }

    fn intern_predicate(db: &mut crate::MetadataDb, name: &str, stateful: bool) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            2,
            1,
            "",
            stateful,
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

    fn create(db: &mut crate::MetadataDb, statement: &Statement) {
        let wtxn = db.statement_write_txn().unwrap();
        statement_create(&wtxn, test_scope(), SessionId::NONE, statement, 1).unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn supersession_preserves_the_recorded_validity_interval() {
        use crate::tables::entity_mention::fixture_entity_keys;
        use crate::tables::statement::StatementVersion;
        use crate::{RecordStamp, VersionDisposition, VersionRead, VersionRow};
        use brain_storage::wal::Lsn;

        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let keys = fixture_entity_keys();
        let subject = make_entity(&mut db, "subject");
        let predicate = intern_fact(&mut db, "property");
        let mut original = fresh_fact(subject, predicate, "original");
        let at = original.extracted_at_unix_nanos;
        original.valid_from_unix_nanos = Some(at + 10);
        original.valid_to_unix_nanos = Some(at + 20);
        let mut correction = fresh_fact(subject, predicate, "correction");
        correction.valid_from_unix_nanos = Some(at + 16);

        let txn = db.statement_write_txn().unwrap();
        txn.with_statement_versions(|txn| {
            statement_create(txn, scope, SessionId::NONE, &original, at).unwrap();
        });
        txn.stage_statement_publication(scope, Lsn(1), 0, at, Some(&keys))
            .unwrap();
        txn.commit().unwrap();
        let pinned = db.read_txn().unwrap();

        let txn = db.statement_write_txn().unwrap();
        txn.with_statement_versions(|txn| {
            statement_supersede(txn, scope, SessionId::NONE, original.id, &correction, at).unwrap();
        });
        // A correction at the same wall time still has a new WAL position.
        txn.stage_statement_publication(scope, Lsn(2), 0, at, Some(&keys))
            .unwrap();
        txn.commit().unwrap();

        let original_key = VersionRow::Statement(original.id);
        let successor = VersionRow::Statement(correction.id);
        let prior = VersionRead::open(&pinned, scope, Some(at)).unwrap();
        let old = prior.visible(original_key, Some(at + 18)).unwrap().unwrap();
        assert_eq!(old.header().validity().to(), Some(at + 20));
        assert_eq!(old.header().recorded_until(), None);
        assert!(prior.image(successor).unwrap().is_none());

        let read = db.read_txn().unwrap();
        let revised = VersionRead::open(&read, scope, Some(at)).unwrap();
        assert_eq!(revised.record(), Some(RecordStamp::new(at, 2, 0)));
        let prior_business_time = revised
            .visible(original_key, Some(at + 15))
            .unwrap()
            .unwrap();
        assert_eq!(
            prior_business_time.header().disposition(),
            VersionDisposition::Superseded { by: successor }
        );
        let version = StatementVersion::open(&prior_business_time, &keys).unwrap();
        assert_eq!(version.row().valid_to_unix_nanos, Some(at + 16));
        assert!(revised
            .visible(original_key, Some(at + 16))
            .unwrap()
            .is_none());
        assert!(revised.visible(successor, Some(at + 16)).unwrap().is_some());

        let txn = db.statement_write_txn().unwrap();
        txn.with_statement_versions(|txn| {
            crate::recovery::currency::void_statement(
                txn,
                scope,
                correction.id,
                Some(at + 16),
                &[original.id.to_bytes()],
                at + 1,
            )
            .unwrap();
        });
        txn.stage_statement_publication(scope, Lsn(3), 0, at + 1, Some(&keys))
            .unwrap();
        txn.commit().unwrap();

        let read = db.read_txn().unwrap();
        let restored = VersionRead::open(&read, scope, None).unwrap();
        let former = restored
            .visible(original_key, Some(at + 18))
            .unwrap()
            .unwrap();
        assert_eq!(former.header().validity().to(), Some(at + 20));
        assert!(restored
            .visible(original_key, Some(at + 20))
            .unwrap()
            .is_none());
        assert!(restored.visible(successor, None).unwrap().is_none());
    }

    #[test]
    fn superseding_contested_claim_reports_open_contest_without_changing_cell() {
        assert_contested_supersede_refusal(false);
    }

    #[test]
    fn superseding_contested_claim_with_resolved_contest_leaves_cell_unchanged() {
        assert_contested_supersede_refusal(true);
    }

    fn assert_contested_supersede_refusal(resolve_contest: bool) {
        use super::{
            contest_index_key, contradiction_outcome, STATEMENT_CONTRADICTION_AUDIT_TABLE,
        };
        use crate::statement::{contest_list_open, statement_tombstone, StatementOpError};
        use crate::tables::statement::OpenStatementRows;

        let (_dir, mut db) = open_db();
        let scope = test_scope();
        let subject = make_entity(&mut db, "contested-subject");
        let predicate = intern_predicate(&mut db, "contested-predicate", true);
        let old = fresh_fact(subject, predicate, "first claim");
        let peer = fresh_fact(subject, predicate, "second claim");
        create(&mut db, &old);
        create(&mut db, &peer);

        let wtxn = db.statement_write_txn().unwrap();
        if resolve_contest {
            statement_tombstone(
                &wtxn,
                peer.id,
                brain_core::TombstoneReason::SourceMemoryForgotten,
                2,
            )
            .unwrap();
            assert!(contest_list_open(&wtxn, scope, 10, 2).unwrap().is_empty());
        }
        let contest = {
            let key = contest_index_key(scope, subject, predicate);
            let audit = wtxn
                .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
                .unwrap();
            let row = audit.get(&key).unwrap().unwrap().value();
            if resolve_contest {
                assert_eq!(row.outcome, contradiction_outcome::RESOLVED);
                None
            } else {
                assert_eq!(row.outcome, contradiction_outcome::PENDING);
                Some(row.audit_id())
            }
        };
        wtxn.commit().unwrap();

        let cell_rows = || {
            let read = db.read_txn().unwrap();
            let rows = read.open_statement_rows().unwrap();
            rows.iter()
                .unwrap()
                .map(|entry| entry.unwrap().1.value())
                .filter(|row| {
                    row.scope() == scope
                        && row.subject_entity_bytes == subject.to_bytes()
                        && row.predicate_id == predicate.raw()
                })
                .collect::<Vec<_>>()
        };
        let before = cell_rows();
        assert_eq!(before.len(), 2);
        assert!(before.iter().any(|row| {
            row.statement_id_bytes == old.id.to_bytes()
                && row.currency == super::currency_byte::CONTESTED
        }));

        let replacement = fresh_fact(subject, predicate, "replacement");
        let wtxn = db.statement_write_txn().unwrap();
        let result = statement_supersede(&wtxn, scope, SessionId::NONE, old.id, &replacement, 3);
        assert!(
            matches!(
                result,
                Err(StatementOpError::Contested { statement, contest: open })
                    if statement == old.id && open == contest
            ),
            "{result:?}"
        );
        wtxn.commit().unwrap();
        assert_eq!(cell_rows(), before);
    }

    /// Supersession does NOT remove the retired row's question vectors, and
    /// it cannot: they are rows in `aids.cache` (`crate::aids`) and this
    /// transaction is the row store's. The retirement happens beside the
    /// in-RAM retirement of the same points, in the writer's post-commit side
    /// effects, which is the one site that enumerates every superseded id and
    /// holds the store the aid cache hangs off.
    ///
    /// Pinned as an intended absence: a surviving aid for a retired statement
    /// is a cache miss rather than a wrong answer only because the read path
    /// validates every bridge hit against the statement row and the boot
    /// rebuild drops a row whose statement is no longer current. Those two are
    /// the cover for this absence, and removing either makes it a defect.
    #[test]
    fn supersession_leaves_the_aid_cache_alone_because_it_is_another_file() {
        let (dir, mut db) = open_db();
        let aids = crate::AidsCache::open(dir.path().join(crate::AIDS_CACHE_FILE)).unwrap();
        let subject = make_entity(&mut db, "supersede-subject");
        let predicate = intern_fact(&mut db, "supersede-predicate");
        let old = fresh_fact(subject, predicate, "old");
        create(&mut db, &old);
        {
            let wtxn = aids.write_txn().unwrap();
            for index in 0..3u8 {
                statement_question_put(
                    &wtxn,
                    old.id,
                    index,
                    Slot::Object,
                    &[0.0; brain_core::VECTOR_DIM],
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }
        let new = fresh_fact(subject, predicate, "new");
        let wtxn = db.statement_write_txn().unwrap();
        let returned =
            statement_supersede(&wtxn, test_scope(), SessionId::NONE, old.id, &new, 2).unwrap();
        wtxn.commit().unwrap();

        assert_eq!(returned, new.id);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            statement_get(&rtxn, old.id).unwrap().unwrap().superseded_by,
            Some(new.id),
            "the retired row must point at its replacement",
        );
        assert_eq!(
            question_rows(&aids, old.id),
            3,
            "the row store cannot reach the aid cache, and does not pretend to",
        );
    }
}
