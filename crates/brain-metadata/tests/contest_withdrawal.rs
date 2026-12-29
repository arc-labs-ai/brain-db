use brain_core::{
    Currency, Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId,
    Polarity, PredicateId, RequestId, SessionId, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::recovery::phase_bodies::{encode_statement_tombstone, StatementTombstoneBody};
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::space_edit::{commit_space_edit, SpaceEdit, SpaceEditOp, SpaceEditOrigin};
use brain_metadata::statement::resolve::{contest_claims, contest_list_open};
use brain_metadata::statement::{statement_cell_read, statement_create, statement_get};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::test_support::open_fixture_store;
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{ClaimWriter, PhaseBodyRecord, WalPayload};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceUuid, SpaceIdentity};

const NS: u32 = 7;
const T0: u64 = 1_700_000_000_000_000_000;
const WITHDRAWN_AT: u64 = T0 + 10;

struct Cell {
    space: SpaceId,
    subject: EntityId,
    predicate: PredicateId,
}

impl Cell {
    fn scope(&self) -> RowScope {
        RowScope::new(NamespaceId::from(NS), self.space)
    }

    fn seed(db: &MetadataDb, values: &[&str]) -> (Self, Vec<StatementId>) {
        let space = SpaceId::new();
        let subject = EntityId::new();
        let scope = RowScope::new(NamespaceId::from(NS), space);
        let txn = db.statement_write_txn().unwrap();
        entity_put_named(
            &txn,
            &fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "ada".into(),
                "ada".into(),
                T0,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::NONE,
            MemoryId::pack(NS, 1, 1),
            T0,
        )
        .unwrap();
        let predicate = predicate_intern(
            &txn,
            DeclScope::space("facts", scope.space_id_bytes),
            "role",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            true,
            T0,
        )
        .unwrap();
        let mut ids = Vec::new();
        for (index, value) in values.iter().enumerate() {
            let writer = index as u64 + 1;
            let claim = Statement::new_root(
                StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(subject),
                predicate,
                StatementObject::Value(StatementValue::Text((*value).into())),
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(writer),
                0.9,
                EvidenceRef::default(),
                ExtractorId::default(),
                T0,
                1,
            );
            ids.push(statement_create(&txn, scope, SessionId::NONE, &claim, T0 + writer).unwrap());
        }
        txn.commit().unwrap();

        let cell = Self {
            space,
            subject,
            predicate,
        };
        cell.assert_contest(db, &ids, true);
        assert!(cell.current(db).is_empty());
        (cell, ids)
    }

    fn edit(&self, db: &MetadataDb, op: SpaceEditOp) {
        let edit = SpaceEdit::new(
            SpaceEditOrigin {
                identity: SpaceIdentity::new(
                    NamespaceUuid::allocate(),
                    self.space,
                    uuid::Uuid::now_v7(),
                )
                .unwrap(),
                namespace: NamespaceId::from(NS),
                request_id: RequestId::new(),
                request_digest: [1; 32],
                at_unix_nanos: WITHDRAWN_AT,
                writer: ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap(),
                subject: Some(FIXTURE_SUBJECT),
            },
            op,
        )
        .unwrap();
        commit_space_edit(
            db.statement_write_txn().unwrap(),
            &edit,
            &fixture_entity_keys(),
            Lsn(1),
        )
        .unwrap();
    }

    fn assert_contest(&self, db: &MetadataDb, expected: &[StatementId], open: bool) {
        let txn = db.statement_write_txn().unwrap();
        let claims = contest_claims(&txn, self.scope(), self.subject, self.predicate).unwrap();
        let mut actual: Vec<_> = claims.iter().map(|claim| claim.id.to_bytes()).collect();
        let mut expected: Vec<_> = expected.iter().map(|id| id.to_bytes()).collect();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
        let contests = contest_list_open(&txn, self.scope(), 10, WITHDRAWN_AT).unwrap();
        assert_eq!(contests.len(), usize::from(open));
    }

    fn current(&self, db: &MetadataDb) -> Vec<StatementId> {
        let txn = db.read_txn().unwrap();
        statement_cell_read(&txn, self.scope(), self.subject, self.predicate, 0)
            .unwrap()
            .current(WITHDRAWN_AT)
            .map(|claim| claim.id)
            .collect()
    }

    fn assert_settled(&self, db: &MetadataDb, survivor: StatementId) {
        let txn = db.read_txn().unwrap();
        assert_eq!(
            statement_get(&txn, survivor).unwrap().unwrap().currency,
            Currency::Current
        );
        assert_eq!(self.current(db), [survivor]);
        self.assert_contest(db, &[], false);
    }
}

#[test]
fn space_edit_tombstone_settles_a_two_member_contest() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture_store(dir.path().join("metadata.redb"), NS);
    let (cell, ids) = Cell::seed(&db, &["engineer", "designer"]);

    cell.edit(
        &db,
        SpaceEditOp::Tombstone {
            id: ids[0],
            reason: TombstoneReason::UserRequest,
        },
    );

    cell.assert_settled(&db, ids[1]);
}

#[test]
fn space_edit_void_settles_a_two_member_contest() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture_store(dir.path().join("metadata.redb"), NS);
    let (cell, ids) = Cell::seed(&db, &["engineer", "designer"]);

    cell.edit(
        &db,
        SpaceEditOp::Void {
            id: ids[0],
            caused_end_unix_nanos: None,
            displaced: Vec::new(),
        },
    );

    cell.assert_settled(&db, ids[1]);
}

#[test]
fn replayed_tombstone_settlement_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata.redb");
    let db = open_fixture_store(&path, NS);
    let (cell, ids) = Cell::seed(&db, &["engineer", "designer"]);
    let body = encode_statement_tombstone(&StatementTombstoneBody {
        id: ids[0].to_bytes(),
        namespace_id: NS,
        space_id: cell.scope().space_id_bytes,
        reason: TombstoneReason::UserRequest.as_u8(),
        at_unix_nanos: WITHDRAWN_AT,
    });
    db.apply(
        1,
        WITHDRAWN_AT,
        &WalPayload::PhaseBody(PhaseBodyRecord::new(
            WalRecordKind::StatementTombstone,
            cell.space,
            body,
        )),
    )
    .unwrap();
    drop(db);

    let reopened = MetadataDb::open(&path).unwrap();
    cell.assert_settled(&reopened, ids[1]);
}

#[test]
fn withdrawing_one_of_three_keeps_two_live_contestants() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture_store(dir.path().join("metadata.redb"), NS);
    let (cell, ids) = Cell::seed(&db, &["engineer", "designer", "manager"]);

    cell.edit(
        &db,
        SpaceEditOp::Tombstone {
            id: ids[0],
            reason: TombstoneReason::UserRequest,
        },
    );

    cell.assert_contest(&db, &ids[1..], true);
    assert!(cell.current(&db).is_empty());
}
