use brain_core::truth::{Polarity, TrustTier, WriterChannel};
use brain_core::{
    Entity, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, SessionId,
    SourceGroup, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::space_edit::{
    read_space_edit_receipt, SpaceEditOp, SpaceEditOrigin, SpaceEditOutcome,
};
use brain_metadata::space_schema::{
    read_space_schema, read_space_schema_receipt, SpaceSchemaDecls, SpaceSchemaMode,
    SpaceSchemaOrigin,
};
use brain_metadata::space_usage::{
    commit_space_usage, SpaceUsageBatch, SpaceUsageInvalid, UsageFeedback, UsageTarget,
    UsageVerdict,
};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::InMemoryEntityKeys;
use brain_storage::wal::payload::ClaimWriter;
use brain_storage::NamespaceUuid;

use super::*;

const AT: u64 = 1_700_000_000_000_000_000;

fn owner() -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        space(),
        uuid::Uuid::from_bytes([0x17; 16]),
    )
    .unwrap()
}

/// The same space under another generation, and this generation under
/// another namespace: neither owns the fixture's records.
fn strangers() -> [(SpaceIdentity, NamespaceId); 2] {
    let other = SpaceIdentity::new(
        NamespaceUuid::from_bytes([2; 16]),
        space(),
        uuid::Uuid::from_bytes([0x17; 16]),
    )
    .unwrap();
    [(other, NAMESPACE), (owner(), NamespaceId(8))]
}

fn scope() -> RowScope {
    RowScope::new(NAMESPACE, space())
}

/// A generation store owned by [`owner`], whose space is active over the
/// built-in schema baseline and whose namespace declares the fixture entity
/// types (`Person` is type 1).
fn store() -> (tempfile::TempDir, MetadataDb) {
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let identity = owner();
    let baseline = brain_metadata::system_schema::system_declarations()
        .unwrap()
        .baseline()
        .initial(identity)
        .unwrap();
    let mut stamp = [0; 64];
    stamp[..16].copy_from_slice(identity.namespace().as_bytes());
    stamp[16..32].copy_from_slice(identity.space().0.as_bytes());
    stamp[32..48].copy_from_slice(identity.generation().as_bytes());
    let txn = db.write_txn().unwrap();
    brain_metadata::test_support::fixture_entity_types(&txn, NAMESPACE.raw());
    txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", stamp.as_slice())
        .unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope().namespace_id, scope().space_id_bytes),
            SpaceMetadata::new(AT, "fixture:space".into(), None),
        )
        .unwrap();
    txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                baseline.effective_epoch(),
                *baseline.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    txn.commit().unwrap();
    (dir, db)
}

fn next_lsn(db: &MetadataDb) -> u64 {
    frontier(db).next_lsn()
}

mod edit {
    use super::*;

    fn keys() -> InMemoryEntityKeys {
        fixture_entity_keys()
    }

    /// Stores one current claim through the write path and returns its id.
    fn claim(db: &MetadataDb) -> StatementId {
        let evidence = MemoryId::pack(NAMESPACE.raw(), 1, 1);
        let txn = db.statement_write_txn().unwrap();
        brain_metadata::test_support::write_memory(&txn, scope(), evidence).unwrap();
        let subject = EntityId::new();
        entity_put_named(
            &txn,
            &keys(),
            scope(),
            &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), AT),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            evidence,
            AT,
        )
        .unwrap();
        let predicate = predicate_intern_or_get(
            &txn,
            DeclScope::space("facts", scope().space_id_bytes),
            "lives_in",
            1,
            AT,
        )
        .unwrap();
        let id = StatementId::new();
        let entry = EvidenceEntry::from_parts(
            evidence,
            SourceGroup::from_group_id(1),
            0.9,
            AT,
            ExtractorId::default(),
        );
        let mut statement = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("berlin".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[entry]),
            ExtractorId::default(),
            AT,
            1,
        );
        statement.valid_from_unix_nanos = Some(AT);
        brain_metadata::statement_create(&txn, scope(), SessionId::NONE, &statement, AT).unwrap();
        txn.commit().unwrap();
        id
    }

    fn retract(id: StatementId, request_id: RequestId) -> SpaceEdit {
        SpaceEdit::new(
            SpaceEditOrigin {
                identity: owner(),
                namespace: NAMESPACE,
                request_id,
                request_digest: [3; 32],
                at_unix_nanos: AT + 1,
                writer: ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
                subject: None,
            },
            SpaceEditOp::Retract { id },
        )
        .unwrap()
    }

    fn receipt(db: &MetadataDb, request_id: RequestId) -> bool {
        let txn = db.read_txn().unwrap();
        read_space_edit_receipt(&txn, owner(), NAMESPACE, request_id)
            .unwrap()
            .is_some()
    }

    #[test]
    fn edit_check_writes_nothing_and_commit_applies_once() {
        let (_dir, db) = store();
        let id = claim(&db);
        let request_id = RequestId::new();
        let edit = retract(id, request_id);
        let before = next_lsn(&db);

        let answer = check_edit_in(&db, owner(), NAMESPACE, &edit, &keys()).unwrap();
        assert_eq!(answer, SpaceEditAnswer::Retracted { id });
        assert!(!receipt(&db, request_id), "a check writes no receipt");
        assert_eq!(next_lsn(&db), before, "a check advances no LSN");

        let txn = db.statement_write_txn().unwrap();
        let outcome = commit_edit_in(txn, owner(), NAMESPACE, &edit, &keys(), Lsn(9)).unwrap();
        assert_eq!(*outcome.outcome(), SpaceEditOutcome::Applied(answer));
        assert!(receipt(&db, request_id));
        assert_eq!(next_lsn(&db), 10);

        let txn = db.statement_write_txn().unwrap();
        let repeat = commit_edit_in(txn, owner(), NAMESPACE, &edit, &keys(), Lsn(10)).unwrap();
        assert!(
            repeat.fact_sources().is_empty(),
            "an exact repeat changes no memory's facts"
        );
        assert_eq!(
            *repeat.outcome(),
            SpaceEditOutcome::ExactRepeat {
                answer,
                at_unix_nanos: edit.origin().at_unix_nanos
            }
        );
    }

    #[test]
    fn edit_of_another_owner_is_refused_and_writes_nothing() {
        let (_dir, db) = store();
        let id = claim(&db);
        let request_id = RequestId::new();
        let edit = retract(id, request_id);
        let before = next_lsn(&db);
        for (identity, namespace) in strangers() {
            assert!(matches!(
                check_edit_in(&db, identity, namespace, &edit, &keys()),
                Err(ResidentSpaceRecordsError::Edit(SpaceEditError::Corruption(
                    SpaceEditCorruption::WrongOwner
                )))
            ));
            let txn = db.statement_write_txn().unwrap();
            assert!(matches!(
                commit_edit_in(txn, identity, namespace, &edit, &keys(), Lsn(9)),
                Err(ResidentSpaceRecordsError::Edit(SpaceEditError::Corruption(
                    SpaceEditCorruption::WrongOwner
                )))
            ));
        }
        assert!(!receipt(&db, request_id));
        assert_eq!(next_lsn(&db), before);
    }
}

mod schema {
    use brain_protocol::schema::{parse_schema, validate};

    use super::*;

    fn request(request_id: RequestId, expected_version: u32) -> SpaceSchemaRequest {
        let schema = parse_schema(
            r#"
            namespace org
            define entity_type Person { gliner_label: "person" attributes {} }
            define predicate role { kind: Any object: Any stateful: true volatile: true }
            "#,
        )
        .unwrap();
        let decls = SpaceSchemaDecls::from_schema(validate(&schema).unwrap()).unwrap();
        SpaceSchemaRequest::new(
            SpaceSchemaOrigin {
                identity: owner(),
                namespace: NAMESPACE,
                request_id,
                request_digest: [5; 32],
                at_unix_nanos: AT,
            },
            SpaceSchemaMode::Merge(decls),
            expected_version,
        )
        .unwrap()
    }

    fn active_version(db: &MetadataDb) -> Option<u32> {
        read_space_schema(&db.read_txn().unwrap(), scope())
            .unwrap()
            .map(|active| active.version())
    }

    fn receipt(db: &MetadataDb, request_id: RequestId) -> bool {
        let txn = db.read_txn().unwrap();
        read_space_schema_receipt(&txn, owner(), NAMESPACE, request_id)
            .unwrap()
            .is_some()
    }

    #[test]
    fn schema_check_writes_nothing_and_commit_applies_once() {
        let (_dir, db) = store();
        let request_id = RequestId::new();
        let first = request(request_id, 1);

        assert_eq!(
            check_schema_in(&db, owner(), NAMESPACE, &first).unwrap(),
            SpaceSchemaOutcome::Applied { version: 1 }
        );
        assert_eq!(active_version(&db), None, "a check declares nothing");
        assert!(!receipt(&db, request_id));
        assert_eq!(next_lsn(&db), 0);

        let txn = db.statement_write_txn().unwrap();
        assert_eq!(
            commit_schema_in(txn, owner(), NAMESPACE, &first, Lsn(4)).unwrap(),
            SpaceSchemaOutcome::Applied { version: 1 }
        );
        assert_eq!(active_version(&db), Some(1));
        assert!(receipt(&db, request_id));
        assert_eq!(next_lsn(&db), 5);

        assert_eq!(
            check_schema_in(&db, owner(), NAMESPACE, &first).unwrap(),
            SpaceSchemaOutcome::ExactRepeat { version: 1 }
        );
        assert!(matches!(
            check_schema_in(&db, owner(), NAMESPACE, &request(RequestId::new(), 1)),
            Err(ResidentSpaceRecordsError::SpaceSchema(
                SpaceSchemaError::Refused(_)
            ))
        ));
    }

    #[test]
    fn schema_of_another_owner_is_refused_and_writes_nothing() {
        let (_dir, db) = store();
        let request_id = RequestId::new();
        let first = request(request_id, 1);
        for (identity, namespace) in strangers() {
            assert!(matches!(
                check_schema_in(&db, identity, namespace, &first),
                Err(ResidentSpaceRecordsError::SpaceSchema(
                    SpaceSchemaError::Corruption(SpaceSchemaCorruption::WrongOwner)
                ))
            ));
            let txn = db.statement_write_txn().unwrap();
            assert!(matches!(
                commit_schema_in(txn, identity, namespace, &first, Lsn(4)),
                Err(ResidentSpaceRecordsError::SpaceSchema(
                    SpaceSchemaError::Corruption(SpaceSchemaCorruption::WrongOwner)
                ))
            ));
        }
        assert_eq!(active_version(&db), None);
        assert!(!receipt(&db, request_id));
        assert_eq!(next_lsn(&db), 0);
    }
}

mod usage {
    use super::*;

    #[test]
    fn usage_rows_page_this_space_in_memory_order_within_bounds() {
        let (_dir, db) = store();
        let memories: Vec<MemoryId> = (1..=3)
            .map(|slot| MemoryId::pack(NAMESPACE.raw(), slot, 1))
            .collect();
        let txn = db.write_txn().unwrap();
        for &memory in &memories {
            brain_metadata::test_support::write_memory(&txn, scope(), memory).unwrap();
        }
        txn.commit().unwrap();
        let items: Vec<UsageFeedback> = memories
            .iter()
            .map(|&memory| UsageFeedback {
                memory,
                verdict: UsageVerdict::Used,
            })
            .collect();
        let target = UsageTarget {
            identity: owner(),
            namespace: NAMESPACE,
            at_unix_nanos: AT,
        };
        let batch = SpaceUsageBatch::feedback(target, RequestId::new(), [9; 32], &items).unwrap();
        commit_space_usage(db.write_txn().unwrap(), &batch, Lsn(3)).unwrap();

        let first = usage_rows_in(&db, scope(), None, 2).unwrap();
        let ids: Vec<MemoryId> = first.iter().map(|(memory, _)| *memory).collect();
        assert_eq!(ids, memories[..2]);
        assert!(first.iter().all(|(_, usage)| usage.used == 1));
        let rest = usage_rows_in(&db, scope(), Some(ids[1]), 2).unwrap();
        assert_eq!(
            rest.iter().map(|(memory, _)| *memory).collect::<Vec<_>>(),
            memories[2..]
        );

        let elsewhere = RowScope::new(NAMESPACE, SpaceId::from([9; 16]));
        assert!(usage_rows_in(&db, elsewhere, None, 2).unwrap().is_empty());
        assert!(matches!(
            usage_rows_in(&db, scope(), None, 0),
            Err(ResidentSpaceRecordsError::Usage(SpaceUsageError::Invalid(
                SpaceUsageInvalid::PageLimit { .. }
            )))
        ));
    }
}
