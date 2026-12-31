use brain_core::{
    Currency, Entity, EntityId, EntityType, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SessionId, SourceGroup, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::cascade::{cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx};
use brain_metadata::statement::resolve::{contest_names, contest_resolve};
use brain_metadata::test_support::{
    open_fixture_store, write_memory, FixtureGraphWrite, FIXTURE_TYPE_NAMESPACE,
};
use brain_metadata::{
    entity_put_named, normalize_name, pack_evidence_ids, predicate_intern, statement_cell_read,
    statement_create, statement_get, DeclScope, MetadataDb, RowScope,
};

const NOW: u64 = 1_700_000_000_000_000_000;
const A_MEMORY: u16 = 1;
const B_MEMORY: u16 = 2;
const C_MEMORY: u16 = 3;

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
    fn new(stateful: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = open_fixture_store(dir.path().join("metadata.redb"), FIXTURE_TYPE_NAMESPACE);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xab; 16]);
        let subject = EntityId::new();
        let wtxn = FixtureGraphWrite::begin(&db, scope, NOW);
        for slot in [A_MEMORY, B_MEMORY, C_MEMORY] {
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
            memory(A_MEMORY),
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
            stateful,
            NOW,
        )
        .unwrap();
        wtxn.publish();
        Self {
            _dir: dir,
            db,
            scope,
            subject,
            predicate,
        }
    }

    fn assert_claim(&self, object: &str, polarity: Polarity, slot: u16, at: u64) -> StatementId {
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, at);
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
        let claim = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(self.subject),
            self.predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            polarity,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            evidence,
            extractor,
            at,
            1,
        );
        assert_eq!(
            statement_create(&wtxn, self.scope, SessionId::NONE, &claim, at).unwrap(),
            claim.id
        );
        wtxn.publish();
        claim.id
    }

    fn forget(&self, slot: u16, at: u64) {
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, at);
        let summary = cascade_forget_to_statements(
            &wtxn,
            memory(slot),
            100,
            at,
            Some(UndoWriteCtx {
                grace_expiry_unix_nanos: NOW + 100,
            }),
        )
        .unwrap();
        assert_eq!(summary.tombstoned_statement_ids.len(), 1);
        wtxn.publish();
    }

    fn restore_a(&self) {
        let wtxn = FixtureGraphWrite::begin(&self.db, self.scope, NOW + 4);
        let summary =
            cascade_revert_forget(&wtxn, self.scope, memory(A_MEMORY), NOW + 4, 100).unwrap();
        assert_eq!(summary.statements_untombstoned, 1);
        wtxn.publish();
    }

    fn claim(&self, id: StatementId) -> Statement {
        statement_get(&self.db.read_txn().unwrap(), id)
            .unwrap()
            .unwrap()
    }

    fn assert_current(&self, expected: &[StatementId], at: u64) {
        let rtxn = self.db.read_txn().unwrap();
        let cell = statement_cell_read(&rtxn, self.scope, self.subject, self.predicate, 0).unwrap();
        let mut current: Vec<_> = cell.current(at).map(|claim| claim.id).collect();
        current.sort_unstable();
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        assert_eq!(current, expected);
    }
}

#[test]
fn restore_preserves_the_newer_current_claim() {
    let cell = Cell::new(true);
    let a = cell.assert_claim("Paris", Polarity::Affirmed, A_MEMORY, NOW);
    cell.assert_current(&[a], NOW);
    cell.forget(A_MEMORY, NOW + 1);
    let b = cell.assert_claim("Rome", Polarity::Affirmed, B_MEMORY, NOW + 2);
    cell.assert_current(&[b], NOW + 3);

    cell.restore_a();

    cell.assert_current(&[b], NOW + 5);
    let restored = cell.claim(a);
    assert_eq!(restored.currency, Currency::Superseded);
    assert_eq!(restored.superseded_by, Some(b));
    let successor = cell.claim(b);
    assert_eq!(
        restored.valid_to_unix_nanos,
        Some(
            successor
                .valid_from_unix_nanos
                .unwrap_or(successor.extracted_at_unix_nanos)
        )
    );
}

#[test]
fn restored_contest_loser_points_at_the_winner() {
    let cell = Cell::new(false);
    let unrelated = cell.assert_claim("Rome", Polarity::Affirmed, B_MEMORY, NOW);
    let a = cell.assert_claim("Paris", Polarity::Affirmed, A_MEMORY, NOW);
    let b = cell.assert_claim("Paris", Polarity::Denied, B_MEMORY, NOW + 1);
    assert_eq!(cell.claim(a).currency, Currency::Contested);
    assert_eq!(cell.claim(b).currency, Currency::Contested);
    cell.forget(A_MEMORY, NOW + 2);

    let wtxn = FixtureGraphWrite::begin(&cell.db, cell.scope, NOW + 3);
    assert!(contest_names(&wtxn, cell.scope, cell.subject, cell.predicate, a).unwrap());
    contest_resolve(&wtxn, cell.scope, cell.subject, cell.predicate, b, NOW + 3).unwrap();
    wtxn.publish();
    cell.assert_current(&[unrelated, b], NOW + 3);

    cell.restore_a();

    cell.assert_current(&[unrelated, b], NOW + 5);
    let restored = cell.claim(a);
    assert_eq!(restored.currency, Currency::Superseded);
    assert_eq!(restored.superseded_by, Some(b));
    let successor = cell.claim(b);
    assert_eq!(
        restored.valid_to_unix_nanos,
        Some(
            successor
                .valid_from_unix_nanos
                .unwrap_or(successor.extracted_at_unix_nanos)
        )
    );
}

#[test]
fn restore_recovers_current_currency_in_an_empty_cell() {
    let cell = Cell::new(true);
    let a = cell.assert_claim("Paris", Polarity::Affirmed, A_MEMORY, NOW);
    cell.assert_current(&[a], NOW);
    cell.forget(A_MEMORY, NOW + 1);
    cell.assert_current(&[], NOW + 2);

    cell.restore_a();

    cell.assert_current(&[a], NOW + 5);
    let restored = cell.claim(a);
    assert_eq!(restored.currency, Currency::Current);
    assert_eq!(restored.superseded_by, None);
    assert_eq!(restored.valid_to_unix_nanos, None);
}

#[test]
fn restore_into_a_multi_valued_cell_keeps_both_values() {
    let cell = Cell::new(false);
    let a = cell.assert_claim("Paris", Polarity::Affirmed, A_MEMORY, NOW);
    cell.assert_current(&[a], NOW);
    cell.forget(A_MEMORY, NOW + 1);
    let b = cell.assert_claim("Rome", Polarity::Affirmed, B_MEMORY, NOW + 2);
    cell.assert_current(&[b], NOW + 3);

    cell.restore_a();

    cell.assert_current(&[a, b], NOW + 5);
    let restored = cell.claim(a);
    assert_eq!(restored.currency, Currency::Current);
    assert_eq!(restored.superseded_by, None);
    assert_eq!(restored.valid_to_unix_nanos, None);
}

#[test]
fn restored_contest_member_never_links_an_unrelated_value() {
    let cell = Cell::new(false);
    let unrelated = cell.assert_claim("Rome", Polarity::Affirmed, B_MEMORY, NOW);
    let a = cell.assert_claim("Paris", Polarity::Affirmed, A_MEMORY, NOW);
    let b = cell.assert_claim("Paris", Polarity::Denied, C_MEMORY, NOW + 1);
    assert_eq!(cell.claim(a).currency, Currency::Contested);
    assert_eq!(cell.claim(b).currency, Currency::Contested);
    cell.forget(A_MEMORY, NOW + 2);

    let wtxn = FixtureGraphWrite::begin(&cell.db, cell.scope, NOW + 3);
    contest_resolve(&wtxn, cell.scope, cell.subject, cell.predicate, b, NOW + 3).unwrap();
    wtxn.publish();
    cell.assert_current(&[unrelated, b], NOW + 3);
    cell.forget(C_MEMORY, NOW + 4);
    cell.assert_current(&[unrelated], NOW + 4);

    cell.restore_a();

    let restored = cell.claim(a);
    assert_ne!(restored.superseded_by, Some(unrelated));
    assert_eq!(restored.currency, Currency::Current);
    cell.assert_current(&[a, unrelated], NOW + 5);
}
