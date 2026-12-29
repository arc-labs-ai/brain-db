use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use brain_core::{
    Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity,
    PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::cascade::{
    cascade_forget_to_cited_statements, cascade_revert_forget, UndoWriteCtx,
};
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::registry::{keys::InMemorySpaceKeys, space_create};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::space::purge::space_purge;
use brain_metadata::space_stats::OpenStatementRows;
use brain_metadata::statement::{statement_get, statement_retract, withdrawn_by_operation};
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{subject_kind_byte, STATEMENTS_BY_SUBJECT_ID_TABLE};
use brain_metadata::{
    subject_erase_phase1_live_store, DeclScope, InMemoryEntityKeys, MetadataDb, RowScope,
    StatementChange, StatementIndexMaintainer, StatementMaintainers,
};
use redb::{CommitError, ReadableTable, StorageError, WriteTransaction};

const NOW: u64 = 1_700_000_000_000_000_000;

#[derive(Default)]
struct RejectChange(AtomicBool);

impl StatementIndexMaintainer for RejectChange {
    fn maintain(&self, _: &WriteTransaction, _: &StatementChange) -> Result<(), StorageError> {
        if self.0.load(Ordering::SeqCst) {
            return Err(StorageError::Io(std::io::Error::other(
                "injected statement maintenance failure",
            )));
        }
        Ok(())
    }
}

fn put_entity(
    db: &MetadataDb,
    keys: &InMemoryEntityKeys,
    scope: RowScope,
    name: &str,
    memory: MemoryId,
) -> EntityId {
    let id = EntityId::new();
    let txn = db.write_txn().unwrap();
    entity_put_named(
        &txn,
        keys,
        scope,
        &Entity::new_active(id, EntityType::PERSON_ID, name.into(), name.into(), NOW),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        memory,
        NOW,
    )
    .unwrap();
    txn.commit().unwrap();
    id
}

fn put_claim(
    db: &MetadataDb,
    keys: &InMemoryEntityKeys,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    slot: u32,
) -> (StatementId, MemoryId) {
    let txn = db.statement_write_txn().unwrap();
    let memory = MemoryId::pack(scope.namespace_id, u64::from(slot), 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope.namespace(),
        scope.space(),
        SessionId::NONE,
        memory.slot(),
        memory.version(),
        None,
        TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        8,
        NOW,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&memory.to_be_bytes(), &row)
        .unwrap();
    memory_scope_index_put(
        &txn,
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    brain_metadata::tables::memory_payload::put_text_self_scoped(
        &txn,
        Some(keys),
        memory,
        b"activity",
    )
    .unwrap();
    let mut claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(format!("activity {slot}"))),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: memory,
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: NOW,
            extractor_id: ExtractorId::default(),
        }]),
        ExtractorId::default(),
        NOW + u64::from(slot),
        1,
    );
    claim.asserted_by = Some(FIXTURE_SUBJECT);
    let id = txn
        .create_authored_fact(scope, SessionId::NONE, &claim, keys, NOW)
        .unwrap()
        .stored_id(claim.id);
    txn.commit().unwrap();
    (id, memory)
}

type Posting = ((u32, [u8; 16], [u8; 16], u64, [u8; 16]), [u8; 16]);

fn check(db: &MetadataDb, stage: &str, sibling: Posting, target_count: usize) -> Vec<Posting> {
    let txn = db.read_txn().unwrap();
    let primary = txn.open_statement_rows().unwrap();
    let mut expected = Vec::new();
    for entry in primary.iter().unwrap() {
        let (_, value) = entry.unwrap();
        let row = value.value();
        let [source] = row.evidence_inline.as_slice() else {
            continue;
        };
        if row.subject_kind == subject_kind_byte::ENTITY
            && row.evidence_overflow_id_bytes.is_none()
            && MemoryId::from_be_bytes(source.memory_id_bytes)
                .namespace()
                .raw()
                == row.namespace_id
            && (row.record_invalidated_at_unix_nanos.is_some()
                || (row.tombstoned == 0
                    && row.superseded_by_bytes.is_none()
                    && !withdrawn_by_operation(row.currency)))
        {
            expected.push((
                (
                    row.namespace_id,
                    row.space_id_bytes,
                    row.subject_entity_bytes,
                    row.extracted_at_unix_nanos,
                    row.statement_id_bytes,
                ),
                source.memory_id_bytes,
            ));
        }
    }
    expected.sort_unstable();
    let memories = txn.open_table(MEMORIES_TABLE).unwrap();
    let mut actual: Vec<_> = txn
        .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .filter_map(|entry| {
            let ((ns, space, subject, id), _) = {
                let (key, value) = entry.unwrap();
                (key.value(), value.value())
            };
            let row = primary.get(id).unwrap().unwrap().value();
            if row.record_invalidated_at_unix_nanos.is_none()
                && !brain_metadata::statement::has_no_withdrawal(&row)
            {
                return None;
            }
            let source = row.canonical_citations().find(|span| {
                memories
                    .get(span.memory_id().to_be_bytes())
                    .unwrap()
                    .is_some_and(|memory| memory.value().is_active())
            })?;
            Some((
                (ns, space, subject, row.extracted_at_unix_nanos, id),
                source.memory_id().to_be_bytes(),
            ))
        })
        .collect();
    actual.sort_unstable();
    assert_eq!(
        actual, expected,
        "{stage}: postings differ from primary rows"
    );
    assert_eq!(
        actual
            .iter()
            .filter(|posting| (posting.0).1 == (sibling.0).1)
            .copied()
            .collect::<Vec<_>>(),
        vec![sibling],
        "{stage}: sibling"
    );
    assert_eq!(actual.len(), target_count + 1, "{stage}: fixture coverage");
    actual
}

#[test]
fn subject_postings_follow_withdrawal_and_merge() {
    for merge_first in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let rejection = Arc::new(RejectChange::default());
        let db = brain_metadata::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
        .with_statement_maintainers(Arc::new(StatementMaintainers::new(
            vec![rejection.clone()],
            Vec::new(),
            0,
        )));
        let space_keys = InMemorySpaceKeys::new();
        let target = RowScope::from_bytes(1, [1; 16]);
        let sibling = RowScope::from_bytes(1, [2; 16]);
        let mut keys = InMemoryEntityKeys::new([3; 32]);
        keys.admit_subject(FIXTURE_SUBJECT, [4; 32]);
        let txn = db.write_txn().unwrap();
        for scope in [target, sibling] {
            space_create(
                &txn,
                &space_keys,
                scope.namespace_id,
                scope.space_id_bytes,
                format!("fixture-{}", scope.space_id_bytes[0]),
                NOW,
                None,
            )
            .unwrap();
        }
        let predicate =
            predicate_intern_or_get(&txn, DeclScope::base("test"), "activity", 0, NOW).unwrap();
        txn.commit().unwrap();

        let other = put_entity(&db, &keys, sibling, "Sibling", MemoryId::from_raw(1));
        let (other_claim, other_source) = put_claim(&db, &keys, sibling, other, predicate, 14);
        let sibling_posting = (
            (
                sibling.namespace_id,
                sibling.space_id_bytes,
                other.to_bytes(),
                NOW + 14,
                other_claim.to_bytes(),
            ),
            other_source.to_be_bytes(),
        );
        let survivor = put_entity(&db, &keys, target, "Survivor", MemoryId::from_raw(2));
        let merged = put_entity(&db, &keys, target, "Merged", MemoryId::from_raw(3));
        let (withdrawn, _) = put_claim(&db, &keys, target, survivor, predicate, 10);
        let (forgotten, source) = put_claim(&db, &keys, target, merged, predicate, 11);
        let (control, _) = put_claim(&db, &keys, target, merged, predicate, 12);
        let initial = check(&db, "seed", sibling_posting, 3);

        let txn = db.statement_write_txn().unwrap();
        rejection.0.store(true, Ordering::SeqCst);
        let error =
            statement_retract(&txn, withdrawn, TombstoneReason::Retract, NOW + 20).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected statement maintenance failure"),
            "{error:?}"
        );
        assert!(matches!(
            txn.commit(),
            Err(CommitError::TransactionPoisoned)
        ));
        rejection.0.store(false, Ordering::SeqCst);
        assert_eq!(
            check(&db, "aborted withdrawal", sibling_posting, 3),
            initial
        );

        let merge_round_trip = |count, at| {
            let before = check(&db, "before merge", sibling_posting, count);
            let txn = db.statement_write_txn().unwrap();
            let actor = MergeActor::Space(target.space_id_bytes);
            merge_entity(
                &txn,
                survivor,
                merged,
                1.0,
                "fixture merge".into(),
                actor,
                brain_metadata::entity::merge::MergeAuthority::Reviewer,
                60,
                at,
            )
            .unwrap();
            txn.commit().unwrap();
            let moved = check(&db, "merge", sibling_posting, count);
            assert!(moved.iter().any(|((_, _, entity, _, statement), _)| *entity
                == survivor.to_bytes()
                && *statement == control.to_bytes()));
            let txn = db.statement_write_txn().unwrap();
            unmerge_entity(&txn, merged, actor, at + 1).unwrap();
            txn.commit().unwrap();
            assert_eq!(check(&db, "unmerge", sibling_posting, count), before);
        };
        if merge_first {
            merge_round_trip(3, NOW + 30);
        }
        let mut after_withdrawal = None;
        for stage in ["withdrawal", "repeat withdrawal"] {
            let txn = db.statement_write_txn().unwrap();
            statement_retract(&txn, withdrawn, TombstoneReason::Retract, NOW + 40).unwrap();
            txn.commit().unwrap();
            // A withdrawal strips the claim's citations, so it leaves no
            // subject posting behind.
            let state = check(&db, stage, sibling_posting, 2);
            if let Some(previous) = after_withdrawal.replace(state.clone()) {
                assert_eq!(state, previous, "{stage}");
            }
        }
        let before_forget = after_withdrawal.unwrap();
        let txn = db.statement_write_txn().unwrap();
        cascade_forget_to_cited_statements(
            &txn,
            target,
            source,
            NOW + 50,
            Some(UndoWriteCtx {
                grace_expiry_unix_nanos: NOW + 100,
            }),
        )
        .unwrap();
        txn.commit().unwrap();
        assert!(check(&db, "soft forget", sibling_posting, 1)
            .iter()
            .all(|((_, _, _, _, id), _)| *id != forgotten.to_bytes()));

        let txn = db.statement_write_txn().unwrap();
        cascade_revert_forget(&txn, target, source, NOW + 51, 16).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            check(&db, "restore in grace", sibling_posting, 2),
            before_forget
        );

        let txn = db.statement_write_txn().unwrap();
        cascade_forget_to_cited_statements(&txn, target, source, NOW + 52, None).unwrap();
        txn.commit().unwrap();
        check(&db, "hard forget", sibling_posting, 1);
        if !merge_first {
            merge_round_trip(1, NOW + 60);
        }

        assert_eq!(
            statement_get(&db.read_txn().unwrap(), control)
                .unwrap()
                .unwrap()
                .asserted_by,
            Some(FIXTURE_SUBJECT)
        );
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        let txn = db.statement_write_txn().unwrap();
        subject_erase_phase1_live_store(&txn, None, &keys, target, FIXTURE_SUBJECT).unwrap();
        txn.commit().unwrap();
        check(&db, "subject erasure", sibling_posting, 1);
        assert_eq!(
            statement_get(&db.read_txn().unwrap(), control)
                .unwrap()
                .unwrap()
                .asserted_by,
            None
        );

        let txn = db.statement_write_txn().unwrap();
        space_purge(
            &txn,
            None,
            &space_keys,
            None,
            target.namespace_id,
            DeclScope::space("test", target.space_id_bytes),
            NOW / 1_000_000,
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(
            check(&db, "purge", sibling_posting, 0),
            vec![sibling_posting]
        );
    }
}
