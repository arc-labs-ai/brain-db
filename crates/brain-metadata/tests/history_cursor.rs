use brain_core::{
    Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use brain_metadata::extractor::sweep::{reclaim_retracted_statements, sweep_superseded_statements};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::test_support::FixtureGraphWrite;
use brain_metadata::{
    entity_put_named, normalize_name, predicate_intern, statement_create, statement_history,
    statement_history_page, statement_retract, statement_supersede, statement_tombstone, DeclScope,
    MetadataDb, RowScope, StatementHistoryPage,
};

const T0: u64 = 1_700_000_000_000_000_000;
const SECOND: u64 = 1_000_000_000;
const GRACE_SECS: u64 = 7 * 24 * 60 * 60;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0x67; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity_in(wtxn: &redb::WriteTransaction, id: EntityId, name: &str) {
    entity_put_named(
        wtxn,
        &fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            T0,
        ),
        Some(FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
}

fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    put_entity_with_id(db, id, name);
    id
}

fn put_entity_with_id(db: &MetadataDb, id: EntityId, name: &str) {
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    put_entity_in(&wtxn, id, name);
    wtxn.publish();
}

fn root_claim(subject: EntityId, predicate: PredicateId, object: StatementObject) -> Statement {
    Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    )
}

fn create_claim(db: &MetadataDb, s: &Statement, at: u64) -> StatementId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), at);
    let id = statement_create(&wtxn, scope(), SessionId::NONE, s, at).unwrap();
    wtxn.publish();
    id
}

fn merge(db: &MetadataDb, survivor: EntityId, merged: EntityId, at: u64) {
    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        survivor,
        merged,
        0.99,
        "duplicate".into(),
        MergeActor::Space([1; 16]),
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        GRACE_SECS,
        at,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

fn create_chain(db: &MetadataDb, subject: EntityId) -> [StatementId; 3] {
    let predicate = {
        let wtxn = db.write_txn().unwrap();
        let predicate = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            "history_cursor",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            true,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
        predicate
    };
    let claim = |value: &str, at| {
        let mut claim = root_claim(
            subject,
            predicate,
            StatementObject::Value(StatementValue::Text(value.into())),
        );
        claim.valid_from_unix_nanos = Some(at);
        claim.extracted_at_unix_nanos = at;
        claim
    };
    let first = create_claim(db, &claim("Paris", T0), T0);
    let supersede = |previous, value, at| {
        let wtxn = FixtureGraphWrite::begin(db, scope(), at);
        let id = statement_supersede(
            &wtxn,
            scope(),
            SessionId::NONE,
            previous,
            &claim(value, at),
            at,
        )
        .unwrap();
        wtxn.publish();
        id
    };
    let second = supersede(first, "Lyon", T0 + SECOND);
    let third = supersede(second, "Nice", T0 + 2 * SECOND);
    [first, second, third]
}

fn page(db: &MetadataDb, anchor: StatementId, after: Option<StatementId>) -> StatementHistoryPage {
    let rtxn = db.read_txn().unwrap();
    statement_history_page(&rtxn, scope(), anchor, after, 1).unwrap()
}

fn assert_page(page: &StatementHistoryPage, id: StatementId, more: bool, total: u32) {
    assert_eq!(page.rows.iter().map(|row| row.id).collect::<Vec<_>>(), [id]);
    assert_eq!(page.last_statement_id, Some(id));
    assert_eq!(page.has_more, more);
    assert_eq!(page.total, total);
}

#[test]
fn history_resumes_after_the_cursor_row_is_swept() {
    let (_dir, db) = open_db();
    let subject = put_entity(&db, "Subject");
    let [first, second, third] = create_chain(&db, subject);
    let one = page(&db, first, None);
    assert_page(&one, first, true, 3);

    let wtxn = db.statement_write_txn().unwrap();
    let sweep = sweep_superseded_statements(&wtxn, 2, T0 + 3 * SECOND, 3, false).unwrap();
    assert_eq!(sweep.deleted, 1);
    wtxn.commit().unwrap();

    let two = page(&db, first, one.last_statement_id);
    assert_page(&two, second, true, 2);
    assert_page(&page(&db, first, two.last_statement_id), third, false, 2);
}

#[test]
fn history_resumes_after_merge_renumbers_the_cursor_row() {
    let (_dir, db) = open_db();
    let survivor = put_entity(&db, "Survivor");
    let source = put_entity(&db, "Source");
    let [first, second, third] = create_chain(&db, source);
    let one = page(&db, first, None);
    assert_page(&one, first, true, 3);

    merge(&db, survivor, source, T0 + 3 * SECOND);

    let merged_first = page(&db, first, None);
    assert_page(&merged_first, first, true, 3);
    assert_ne!(merged_first.rows[0].version, one.rows[0].version);
    let two = page(&db, first, one.last_statement_id);
    assert_page(&two, second, true, 3);
    assert_page(&page(&db, first, two.last_statement_id), third, false, 3);
}

#[test]
fn history_cursor_names_the_last_visible_statement() {
    let (_dir, db) = open_db();
    let subject = put_entity(&db, "Subject");
    let [first, second, third] = create_chain(&db, subject);
    let wtxn = FixtureGraphWrite::begin(&db, scope(), T0 + 3 * SECOND);
    statement_tombstone(&wtxn, first, TombstoneReason::UserRequest, T0 + 3 * SECOND).unwrap();
    wtxn.publish();

    let rtxn = db.read_txn().unwrap();
    let one = StatementHistoryPage::read(&rtxn, scope(), first, None, 1, false).unwrap();
    assert_page(&one, second, true, 3);
    let two =
        StatementHistoryPage::read(&rtxn, scope(), first, one.last_statement_id, 1, false).unwrap();
    assert_page(&two, third, false, 3);
}

fn reclaim(db: &MetadataDb, id: StatementId) {
    let wtxn = db.statement_write_txn().unwrap();
    statement_retract(&wtxn, id, TombstoneReason::UserRequest, T0 + 3 * SECOND).unwrap();
    wtxn.commit().unwrap();
    let wtxn = db.statement_write_txn().unwrap();
    let sweep = reclaim_retracted_statements(&wtxn, SECOND, T0 + 10 * SECOND, 10, false).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(sweep.deleted, 1);
}

#[test]
fn history_resumes_after_a_reclaimed_cursor_row_then_a_merge() {
    let (_dir, db) = open_db();
    let survivor = put_entity(&db, "Survivor");
    let source = put_entity(&db, "Source");
    let [first, second, third] = create_chain(&db, source);
    let one = {
        let rtxn = db.read_txn().unwrap();
        statement_history_page(&rtxn, scope(), first, None, 2).unwrap()
    };
    assert_eq!(
        one.rows.iter().map(|r| r.id).collect::<Vec<_>>(),
        [first, second]
    );
    assert_eq!(one.last_statement_id, Some(second));
    assert!(one.has_more);

    reclaim(&db, second);
    merge(&db, survivor, source, T0 + 11 * SECOND);
    let two = {
        let rtxn = db.read_txn().unwrap();
        statement_history_page(&rtxn, scope(), first, one.last_statement_id, 2).unwrap()
    };
    assert_page(&two, third, false, 2);
}

#[test]
fn history_anchored_on_a_reclaimed_root_survives_a_merge() {
    let (_dir, db) = open_db();
    let survivor = put_entity(&db, "Survivor");
    let source = put_entity(&db, "Source");
    let [first, second, third] = create_chain(&db, source);
    reclaim(&db, first);

    let assert_history = || {
        let rtxn = db.read_txn().unwrap();
        let page = statement_history_page(&rtxn, scope(), first, None, 5).unwrap();
        assert_eq!(
            page.rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            [second, third]
        );
        let history = statement_history(&rtxn, scope(), first).unwrap();
        assert_eq!(
            history.iter().map(|row| row.id).collect::<Vec<_>>(),
            [second, third]
        );
    };
    assert_history();
    merge(&db, survivor, source, T0 + 11 * SECOND);
    assert_history();
}

#[test]
fn unmerge_restores_the_reclaimed_cursor_to_its_original_chain_position() {
    for reclaim_before_merge in [false, true] {
        let (_dir, db) = open_db();
        let survivor = put_entity(&db, "Survivor");
        let source = put_entity(&db, "Source");
        let [first, second, third] = create_chain(&db, source);
        let survivor_chain = create_chain(&db, survivor);
        let original_root = page(&db, first, None).chain_root;
        let survivor_before = {
            let rtxn = db.read_txn().unwrap();
            statement_history(&rtxn, scope(), survivor_chain[0]).unwrap()
        };
        let original_third = page(&db, first, Some(second)).rows[0].version;
        let original_first = page(&db, first, None).rows[0].version;
        let original_second = page(&db, first, Some(first)).rows[0].version;

        if reclaim_before_merge {
            reclaim(&db, second);
            merge(&db, survivor, source, T0 + 11 * SECOND);
        } else {
            merge(&db, survivor, source, T0 + 3 * SECOND);
            reclaim(&db, second);
        }

        assert_eq!(unmerge(&db, source, T0 + 12 * SECOND), survivor);

        let one = page(&db, first, None);
        assert_page(&one, first, true, 2);
        assert_eq!(one.chain_root, original_root);
        assert_eq!(one.rows[0].subject, SubjectRef::Entity(source));
        assert_eq!(one.rows[0].version, original_first);
        for cursor in [first, second] {
            let two = page(&db, first, Some(cursor));
            assert_page(&two, third, false, 2);
            assert_eq!(two.rows[0].subject, SubjectRef::Entity(source));
            assert_eq!(two.rows[0].version, original_third);
        }

        assert_eq!(
            chain_keys(&db, original_root),
            [
                (original_first, first),
                (original_second, second),
                (original_third, third),
            ]
        );

        let mut cursor = None;
        for (i, id) in survivor_chain.into_iter().enumerate() {
            let page = page(&db, survivor_chain[0], cursor);
            assert_page(&page, id, i < 2, 3);
            assert_eq!(page.rows[0], survivor_before[i]);
            cursor = page.last_statement_id;
        }
    }
}

fn chain_keys(db: &MetadataDb, root: [u8; 16]) -> Vec<(u32, StatementId)> {
    use brain_metadata::tables::statement::STATEMENT_CHAIN_TABLE;
    use redb::ReadableTable;

    let rtxn = db.read_txn().unwrap();
    let chain = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
    let ns = scope().namespace_id;
    let space = scope().space_id_bytes;
    ReadableTable::range(&chain, (ns, space, root, 0)..=(ns, space, root, u32::MAX))
        .unwrap()
        .map(|entry| {
            let (key, id) = entry.unwrap();
            (key.value().3, StatementId::from_bytes(id.value()))
        })
        .collect()
}

fn unmerge(db: &MetadataDb, merged: EntityId, at: u64) -> EntityId {
    let wtxn = db.statement_write_txn().unwrap();
    let survivor = unmerge_entity(&wtxn, merged, MergeActor::Space([1; 16]), at).unwrap();
    wtxn.commit().unwrap();
    survivor
}

fn assert_restored_chain(
    db: &MetadataDb,
    first: StatementId,
    root: [u8; 16],
    original_keys: &[(u32, StatementId)],
    reclaimed: Option<StatementId>,
    owner: EntityId,
) {
    assert_eq!(chain_keys(db, root), original_keys);
    let rtxn = db.read_txn().unwrap();
    let history = statement_history(&rtxn, scope(), first).unwrap();
    let expected: Vec<_> = original_keys
        .iter()
        .copied()
        .filter(|&(_, id)| Some(id) != reclaimed)
        .collect();
    let actual: Vec<_> = history
        .iter()
        .map(|row| {
            assert_eq!(row.subject, SubjectRef::Entity(owner));
            (row.version, row.id)
        })
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn out_of_order_unmerge_restores_a_reclaimed_key_after_nested_merges() {
    for reclaim_before_outer_merge in [false, true] {
        let (_dir, db) = open_db();
        let top = put_entity(&db, "Top");
        let mid = put_entity(&db, "Mid");
        let source = put_entity(&db, "Source");
        let [first, second, _third] = create_chain(&db, source);
        let [mid_first, ..] = create_chain(&db, mid);
        let [top_first, ..] = create_chain(&db, top);
        let source_root = page(&db, first, None).chain_root;
        let mid_root = page(&db, mid_first, None).chain_root;
        let top_root = page(&db, top_first, None).chain_root;
        let source_keys = chain_keys(&db, source_root);
        let mid_keys = chain_keys(&db, mid_root);
        let top_keys = chain_keys(&db, top_root);

        merge(&db, mid, source, T0 + 3 * SECOND);
        if reclaim_before_outer_merge {
            reclaim(&db, second);
        }
        merge(&db, top, mid, T0 + 11 * SECOND);
        if !reclaim_before_outer_merge {
            reclaim(&db, second);
        }

        let assert_source = || {
            assert_restored_chain(&db, first, source_root, &source_keys, Some(second), source);
        };
        unmerge(&db, source, T0 + 12 * SECOND);
        assert_source();

        assert_eq!(unmerge(&db, mid, T0 + 13 * SECOND), top);
        assert_source();
        assert_restored_chain(&db, mid_first, mid_root, &mid_keys, None, mid);
        assert_restored_chain(&db, top_first, top_root, &top_keys, None, top);
    }
}
