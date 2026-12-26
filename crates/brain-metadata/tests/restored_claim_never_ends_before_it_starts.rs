//! A claim restored as superseded by a cell's current claim closes by the
//! same rule a live supersede uses: it never ends before its own start.

use brain_core::{
    Currency, Entity, EntityId, EntityType, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SessionId, SourceGroup, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::cascade::{cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx};
use brain_metadata::test_support::{open_fixture_store, write_memory, FIXTURE_TYPE_NAMESPACE};
use brain_metadata::{
    entity_put_named, normalize_name, pack_evidence_ids, predicate_intern, statement_create,
    statement_get, DeclScope, MetadataDb, RowScope,
};

const NOW: u64 = 1_700_000_000_000_000_000;
const LATER_START: u64 = NOW + 1_000;
const EARLIER_START: u64 = NOW - 1_000;

fn memory(slot: u16) -> MemoryId {
    MemoryId::pack(slot.into(), SessionId::NONE.into(), 0)
}

struct Cell {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
}

impl Cell {
    fn single_valued() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = open_fixture_store(dir.path().join("metadata.redb"), FIXTURE_TYPE_NAMESPACE);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xcd; 16]);
        let subject = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        for slot in [1, 2] {
            write_memory(&wtxn, scope, memory(slot)).unwrap();
        }
        entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "Ada".into(),
                normalize_name("Ada"),
                NOW,
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::NONE,
            memory(1),
            NOW,
        )
        .unwrap();
        let predicate = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            "home_city",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            true,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        Self {
            _dir: dir,
            db,
            scope,
            subject,
            predicate,
        }
    }

    fn assert_claim(&self, object: &str, slot: u16, valid_from: u64, at: u64) -> StatementId {
        let wtxn = self.db.statement_write_txn().unwrap();
        let extractor = ExtractorId::from(0);
        let evidence = pack_evidence_ids(
            &wtxn,
            self.scope,
            vec![memory(slot)],
            SourceGroup::from_group_id(slot.into()),
            0.9,
            at,
            extractor,
        )
        .unwrap();
        let mut claim = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(self.subject),
            self.predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            extractor,
            at,
            1,
        );
        claim.valid_from_unix_nanos = Some(valid_from);
        statement_create(&wtxn, self.scope, SessionId::NONE, &claim, at).unwrap();
        wtxn.commit().unwrap();
        claim.id
    }

    fn claim(&self, id: StatementId) -> Statement {
        statement_get(&self.db.read_txn().unwrap(), id)
            .unwrap()
            .unwrap()
    }
}

#[test]
fn a_restored_claim_superseded_by_an_earlier_starting_claim_ends_at_its_own_start() {
    let cell = Cell::single_valued();
    let restored = cell.assert_claim("Paris", 1, LATER_START, NOW);

    let wtxn = cell.db.statement_write_txn().unwrap();
    cascade_forget_to_statements(
        &wtxn,
        memory(1),
        100,
        NOW + 1,
        Some(UndoWriteCtx {
            grace_expiry_unix_nanos: NOW + 100,
        }),
    )
    .unwrap();
    wtxn.commit().unwrap();
    let current = cell.assert_claim("Rome", 2, EARLIER_START, NOW + 2);

    let wtxn = cell.db.statement_write_txn().unwrap();
    let summary = cascade_revert_forget(&wtxn, cell.scope, memory(1), NOW + 3, 100).unwrap();
    assert_eq!(summary.statements_untombstoned, 1);
    wtxn.commit().unwrap();

    let restored = cell.claim(restored);
    assert_eq!(restored.currency, Currency::Superseded);
    assert_eq!(restored.superseded_by, Some(current));
    assert_eq!(restored.valid_from_unix_nanos, Some(LATER_START));
    assert_eq!(
        restored.valid_to_unix_nanos,
        Some(LATER_START),
        "a claim displaced by a successor that began earlier ends at its own start"
    );
}

#[test]
fn a_restored_claim_superseded_by_a_later_starting_claim_ends_where_the_successor_starts() {
    let cell = Cell::single_valued();
    let restored = cell.assert_claim("Paris", 1, EARLIER_START, NOW);

    let wtxn = cell.db.statement_write_txn().unwrap();
    cascade_forget_to_statements(
        &wtxn,
        memory(1),
        100,
        NOW + 1,
        Some(UndoWriteCtx {
            grace_expiry_unix_nanos: NOW + 100,
        }),
    )
    .unwrap();
    wtxn.commit().unwrap();
    let current = cell.assert_claim("Rome", 2, LATER_START, NOW + 2);

    let wtxn = cell.db.statement_write_txn().unwrap();
    cascade_revert_forget(&wtxn, cell.scope, memory(1), NOW + 3, 100).unwrap();
    wtxn.commit().unwrap();

    let restored = cell.claim(restored);
    assert_eq!(restored.superseded_by, Some(current));
    assert_eq!(restored.valid_to_unix_nanos, Some(LATER_START));
}
