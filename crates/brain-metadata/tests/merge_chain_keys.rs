use brain_core::{
    Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use brain_metadata::extractor::sweep::reclaim_retracted_statements;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::tables::statement::STATEMENT_CHAIN_TABLE;
use brain_metadata::{
    entity_put_named, normalize_name, predicate_intern, statement_create, statement_get,
    statement_retract, statement_supersede, DeclScope, MetadataDb, RowScope,
    MERGE_REDIRECT_MAX_HOPS,
};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;
const SECOND: u64 = 1_000_000_000;
const GRACE_SECS: u64 = 7 * 24 * 60 * 60;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0x68; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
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
    wtxn.commit().unwrap();
    id
}

fn claim(subject: EntityId, predicate: PredicateId, value: &str, at: u64) -> Statement {
    let mut claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        at,
        1,
    );
    claim.valid_from_unix_nanos = Some(at);
    claim
}

/// Three versions of one claim about `subject`: Paris, then Lyon, then Nice.
fn create_chain(db: &MetadataDb, subject: EntityId) -> [StatementId; 3] {
    let wtxn = db.write_txn().unwrap();
    let predicate = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        "merge_chain_keys",
        Some(StatementKind::Fact),
        2,
        1,
        "",
        true,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.statement_write_txn().unwrap();
    let first = statement_create(
        &wtxn,
        scope(),
        SessionId::NONE,
        &claim(subject, predicate, "Paris", T0),
        T0,
    )
    .unwrap();
    let second = statement_supersede(
        &wtxn,
        scope(),
        SessionId::NONE,
        first,
        &claim(subject, predicate, "Lyon", T0 + SECOND),
        T0 + SECOND,
    )
    .unwrap();
    let third = statement_supersede(
        &wtxn,
        scope(),
        SessionId::NONE,
        second,
        &claim(subject, predicate, "Nice", T0 + 2 * SECOND),
        T0 + 2 * SECOND,
    )
    .unwrap();
    wtxn.commit().unwrap();
    [first, second, third]
}

fn retract_and_reclaim(db: &MetadataDb, id: StatementId, at: u64) {
    let wtxn = db.statement_write_txn().unwrap();
    statement_retract(&wtxn, id, TombstoneReason::UserRequest, at).unwrap();
    wtxn.commit().unwrap();
    let wtxn = db.statement_write_txn().unwrap();
    let sweep = reclaim_retracted_statements(&wtxn, SECOND, at + 2 * SECOND, 10, false).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(sweep.deleted, 1);
}

/// Statement ids named by the chain entries of `root`, in version order.
fn chain_entries(db: &MetadataDb, root: StatementId) -> Vec<StatementId> {
    chain_keys(db, root).into_iter().map(|(_, id)| id).collect()
}

/// The chain entries of `root` as `(version, statement)`, in version order.
fn chain_keys(db: &MetadataDb, root: StatementId) -> Vec<(u32, StatementId)> {
    let rtxn = db.read_txn().unwrap();
    let chain = rtxn.open_table(STATEMENT_CHAIN_TABLE).unwrap();
    let (ns, space) = (scope().namespace_id, scope().space_id_bytes);
    let root = root.to_bytes();
    chain
        .range((ns, space, root, 0)..=(ns, space, root, u32::MAX))
        .unwrap()
        .map(|entry| {
            let (key, id) = entry.unwrap();
            (key.value().3, StatementId::from_bytes(id.value()))
        })
        .collect()
}

/// Asserts that the chain of `entries[0]` holds exactly `entries`, in order,
/// each keyed at its row's version and about its paired subject, and returns
/// the versions.
fn assert_chain_rows(db: &MetadataDb, entries: &[(StatementId, EntityId)]) -> Vec<u32> {
    let keys = chain_keys(db, entries[0].0);
    assert_eq!(
        keys.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
        entries.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        "the chain keeps every entry in order"
    );
    let rtxn = db.read_txn().unwrap();
    for ((version, id), (_, subject)) in keys.iter().zip(entries) {
        let row = statement_get(&rtxn, *id).unwrap().unwrap();
        assert_eq!(
            row.version, *version,
            "a chain key equals its row's version"
        );
        assert_eq!(row.subject, SubjectRef::Entity(*subject));
    }
    keys.into_iter().map(|(version, _)| version).collect()
}

/// A merge keys every chain entry at its statement's new version, so a later
/// reclamation of the chain tail, which removes the entry at the tail's
/// version, leaves no entry naming the reclaimed statement.
#[test]
fn reclaiming_a_chain_tail_after_a_merge_removes_its_chain_entry() {
    let (_dir, db) = open_db();
    let survivor = put_entity(&db, "Survivor");
    let source = put_entity(&db, "Source");
    let [first, second, third] = create_chain(&db, source);

    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        survivor,
        source,
        0.99,
        "duplicate".into(),
        MergeActor::Space([1; 16]),
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        GRACE_SECS,
        T0 + 3 * SECOND,
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(chain_entries(&db, first), [first, second, third]);

    retract_and_reclaim(&db, third, T0 + 4 * SECOND);

    assert_eq!(chain_entries(&db, first), [first, second]);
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
    .unwrap_or_else(|error| panic!("merge at {at} refused: {error}"));
    wtxn.commit().unwrap();
}

fn unmerge(db: &MetadataDb, merged: EntityId, at: u64) {
    let wtxn = db.statement_write_txn().unwrap();
    unmerge_entity(&wtxn, merged, MergeActor::Space([1; 16]), at).unwrap();
    wtxn.commit().unwrap();
}

/// A merge appends a moved chain after its current last version, in chain
/// order, so each merge that moves a chain grows its versions by the chain's
/// length, also through the deepest merge chain a survivor may have.
/// Unmerging that merge chain in reverse returns every entry to its original
/// version.
#[test]
fn each_merge_appends_a_moved_chain_after_its_last_version() {
    let (_dir, db) = open_db();
    let mut holders = vec![put_entity(&db, "Holder 0")];
    let chain = create_chain(&db, holders[0]);
    let about = |subject: EntityId| -> Vec<_> { chain.iter().map(|id| (*id, subject)).collect() };
    let original = assert_chain_rows(&db, &about(holders[0]));
    let length = u32::try_from(chain.len()).unwrap();

    let mut at = T0 + 3 * SECOND;
    let mut not_appended = Vec::new();
    for hop in 1..=MERGE_REDIRECT_MAX_HOPS {
        let survivor = put_entity(&db, &format!("Holder {hop}"));
        let last_before = *assert_chain_rows(&db, &about(*holders.last().unwrap()))
            .last()
            .unwrap();
        merge(&db, survivor, *holders.last().unwrap(), at);
        holders.push(survivor);
        at += SECOND;

        let versions = assert_chain_rows(&db, &about(survivor));
        let expected: Vec<u32> = (last_before + 1..=last_before + length).collect();
        if versions != expected {
            not_appended.push((hop, versions));
        }
    }
    assert_eq!(
        not_appended,
        Vec::<(usize, Vec<u32>)>::new(),
        "each merge appends after the last version"
    );

    while holders.len() > 1 {
        holders.pop();
        let merged = *holders.last().unwrap();
        unmerge(&db, merged, at);
        at += SECOND;
        assert_chain_rows(&db, &about(merged));
    }
    assert_eq!(assert_chain_rows(&db, &about(holders[0])), original);
}

/// Merging one entity into another and unmerging it again, over and over,
/// keeps every chain entry, keyed at its row's version, and returns the chain
/// to its original versions after each unmerge.
#[test]
fn repeated_merge_unmerge_cycles_keep_every_chain_entry() {
    const CYCLES: u64 = 100;
    let (_dir, db) = open_db();
    let survivor = put_entity(&db, "Survivor");
    let source = put_entity(&db, "Source");
    let chain = create_chain(&db, source);
    let about = |subject: EntityId| -> Vec<_> { chain.iter().map(|id| (*id, subject)).collect() };
    let original = assert_chain_rows(&db, &about(source));
    let length = u32::try_from(chain.len()).unwrap();

    for cycle in 0..CYCLES {
        let at = T0 + (3 + 2 * cycle) * SECOND;
        merge(&db, survivor, source, at);
        let last = original.last().unwrap();
        let expected: Vec<u32> = (last + 1..=last + length).collect();
        assert_eq!(
            assert_chain_rows(&db, &about(survivor)),
            expected,
            "cycle {cycle}"
        );
        unmerge(&db, source, at + SECOND);
        assert_eq!(
            assert_chain_rows(&db, &about(source)),
            original,
            "cycle {cycle}"
        );
    }
}
