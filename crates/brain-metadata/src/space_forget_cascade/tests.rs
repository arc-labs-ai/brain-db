use brain_core::{
    Cardinality, Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryKind, NamespaceId,
    PredicateId, Relation, RelationId, SessionId, SourceGroup, Statement, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier,
};

use super::*;
use crate::entity::ops::{entity_put_named, entity_rendered_name, normalize_name};
use crate::relation::ops::relation_create;
use crate::relation::types::relation_type_intern;
use crate::schema::predicate::predicate_intern;
use crate::statement::evidence::pack_evidence_ids;
use crate::statement::statement_create;
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::memory::{flags, memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::DeclScope;
use crate::tables::statement::{tombstone_reason, OpenStatementRows, StatementMetadata};
use crate::MetadataDb;

const NOW: u64 = 1_700_000_000_000_000_000;
const FORGOT_AT: u64 = NOW + 10;
const RESTORED_AT: u64 = NOW + 20;

fn scope() -> RowScope {
    RowScope::from_bytes(7, [0xAB; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::test_support::open_fixture_store(
        dir.path().join("generation.redb"),
        scope().namespace_id,
    );
    (dir, db)
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(7, slot, 1)
}

fn seed_memories(db: &MetadataDb, ids: &[MemoryId]) {
    let wtxn = db.write_txn().unwrap();
    for id in ids {
        let row = MemoryMetadata::new_active(
            *id,
            NamespaceId::from(7),
            scope().space(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), &row)
            .unwrap();
        memory_scope_index_put(
            &wtxn,
            scope().namespace_id,
            scope().space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
}

fn set_active(db: &MetadataDb, id: MemoryId, active: bool) {
    let wtxn = db.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = table.get(&id.to_be_bytes()).unwrap().unwrap().value();
        if active {
            row.flags |= flags::ACTIVE;
        } else {
            row.flags &= !flags::ACTIVE;
        }
        table.insert(&id.to_be_bytes(), &row).unwrap();
    }
    wtxn.commit().unwrap();
}

fn entity(db: &MetadataDb, name: &str, citing: MemoryId) -> EntityId {
    let id = EntityId::new();
    let row = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        NOW,
    );
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
        &fixture_entity_keys(),
        scope(),
        &row,
        Some(FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        citing,
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn predicate(db: &MetadataDb) -> PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = predicate_intern(
        &wtxn,
        DeclScope::space("test", scope().space_id_bytes),
        "works_with",
        Some(StatementKind::Fact),
        2,
        1,
        "",
        false,
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn statement(
    db: &MetadataDb,
    subject: EntityId,
    predicate: PredicateId,
    evidence: &[MemoryId],
) -> StatementId {
    let wtxn = db.statement_write_txn().unwrap();
    let evidence: EvidenceRef = pack_evidence_ids(
        &wtxn,
        scope(),
        evidence.to_vec(),
        SourceGroup::from_group_id(1),
        0.9,
        NOW,
        ExtractorId::from(0),
    )
    .unwrap();
    let id = StatementId::new();
    let row = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("platform".into())),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        evidence,
        ExtractorId::from(0),
        NOW,
        1,
    );
    statement_create(&wtxn, scope(), SessionId::DEFAULT, &row, NOW).unwrap();
    wtxn.commit().unwrap();
    id
}

fn relation(db: &MetadataDb, from: EntityId, to: EntityId, evidence: Vec<MemoryId>) -> RelationId {
    let wtxn = db.write_txn().unwrap();
    let relation_type = relation_type_intern(
        &wtxn,
        DeclScope::space("test", scope().space_id_bytes),
        "knows",
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        NOW,
    )
    .unwrap();
    let mut row = Relation::new_root(
        RelationId::new(),
        relation_type,
        from,
        to,
        0.8,
        evidence,
        ExtractorId::from(0),
        NOW,
        false,
    );
    row.is_symmetric = false;
    let id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::DEFAULT,
        &row,
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn statement_row(db: &MetadataDb, id: StatementId) -> StatementMetadata {
    let rtxn = db.read_txn().unwrap();
    let table = rtxn.open_statement_rows().unwrap();
    let row = table.get(&id.to_bytes()).unwrap().unwrap().value();
    row
}

fn relation_tombstoned(db: &MetadataDb, id: RelationId) -> bool {
    let rtxn = db.read_txn().unwrap();
    let table = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let row = table.get(&id.to_bytes()).unwrap().unwrap().value();
    row.is_tombstoned()
}

fn undo_rows(db: &MetadataDb, id: MemoryId) -> usize {
    let rtxn = db.read_txn().unwrap();
    let Ok(table) = rtxn.open_table(FORGET_UNDO_LOG_TABLE) else {
        return 0;
    };
    let (lo, hi) = forget_undo_memory_bounds(scope(), id.to_be_bytes());
    let rows = table.range(lo..=hi).unwrap().count();
    rows
}

/// The rendered mention count of `id`, or `None` when the entity is unnamed.
fn mention_count(db: &MetadataDb, id: EntityId) -> Option<u32> {
    let rtxn = db.read_txn().unwrap();
    entity_rendered_name(&rtxn, &fixture_entity_keys(), id)
        .unwrap()
        .map(|name| name.mention_count)
}

fn forget(db: &MetadataDb, id: MemoryId, transition: SpaceForgetTransition) -> SpaceForgetCascade {
    set_active(db, id, false);
    let wtxn = db.statement_write_txn().unwrap();
    let cascade = apply_space_forget_cascade(&wtxn, scope(), id, transition, FORGOT_AT).unwrap();
    wtxn.commit().unwrap();
    cascade
}

fn restore(db: &MetadataDb, id: MemoryId) -> SpaceForgetRevert {
    set_active(db, id, true);
    let wtxn = db.statement_write_txn().unwrap();
    let reverted = revert_space_forget(&wtxn, scope(), id, RESTORED_AT).unwrap();
    wtxn.commit().unwrap();
    reverted
}

struct Fixture {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    only: MemoryId,
    other: MemoryId,
    priya: EntityId,
    sole: StatementId,
    shared: StatementId,
    sole_relation: RelationId,
    shared_relation: RelationId,
}

/// Memory `only` is the sole evidence of one statement and one relation, and
/// the only citation of entity `priya`; a second statement and relation also
/// cite memory `other`.
fn fixture() -> Fixture {
    let (dir, db) = open_db();
    let only = memory(1);
    let other = memory(2);
    seed_memories(&db, &[only, other]);
    let priya = entity(&db, "Priya", only);
    let team = entity(&db, "Platform", other);
    let predicate = predicate(&db);
    let sole = statement(&db, priya, predicate, &[only]);
    let shared = statement(&db, team, predicate, &[only, other]);
    let sole_relation = relation(&db, priya, team, vec![only]);
    let shared_relation = relation(&db, team, priya, vec![only, other]);
    Fixture {
        _dir: dir,
        db,
        only,
        other,
        priya,
        sole,
        shared,
        sole_relation,
        shared_relation,
    }
}

#[test]
fn space_forget_transition_follows_the_prior_state_and_mode() {
    use SpaceMemoryState::{Absent, Active, HardForgotten, SoftForgotten};
    assert_eq!(
        SpaceForgetTransition::of(Active, false),
        Some(SpaceForgetTransition::SoftFromActive)
    );
    assert_eq!(
        SpaceForgetTransition::of(Active, true),
        Some(SpaceForgetTransition::HardFromActive)
    );
    assert_eq!(
        SpaceForgetTransition::of(SoftForgotten, true),
        Some(SpaceForgetTransition::HardFromSoft)
    );
    for (state, hard) in [
        (SoftForgotten, false),
        (HardForgotten, false),
        (HardForgotten, true),
        (Absent, false),
        (Absent, true),
    ] {
        assert_eq!(SpaceForgetTransition::of(state, hard), None);
    }
}

#[test]
fn space_hard_forget_tombstones_sole_evidence_dependents_and_keeps_multi_evidence_ones() {
    let f = fixture();
    assert_eq!(mention_count(&f.db, f.priya), Some(1));

    let cascade = forget(&f.db, f.only, SpaceForgetTransition::HardFromActive);

    assert_eq!(cascade.statements_tombstoned, vec![f.sole]);
    assert_eq!(cascade.statements_evidence_dropped, 1);
    assert_eq!(cascade.relations_tombstoned, 1);
    assert_eq!(cascade.relations_evidence_dropped, 1);
    assert_eq!(cascade.mentions_archived, 1);

    let sole = statement_row(&f.db, f.sole);
    assert!(sole.is_tombstoned());
    assert_eq!(
        sole.tombstone_reason,
        tombstone_reason::SOURCE_MEMORY_FORGOTTEN
    );
    let shared = statement_row(&f.db, f.shared);
    assert!(!shared.is_tombstoned());
    assert_eq!(
        shared
            .evidence_inline
            .iter()
            .map(|entry| MemoryId::from_be_bytes(entry.memory_id_bytes))
            .collect::<Vec<_>>(),
        vec![f.other]
    );
    assert!(relation_tombstoned(&f.db, f.sole_relation));
    assert!(!relation_tombstoned(&f.db, f.shared_relation));
    assert_eq!(
        mention_count(&f.db, f.priya),
        None,
        "the entity's only citation is archived with the forgotten memory"
    );
    assert_eq!(
        undo_rows(&f.db, f.only),
        0,
        "a hard FORGET journals nothing"
    );
}

#[test]
fn space_soft_forget_is_reverted_by_a_restore() {
    let f = fixture();
    let cascade = forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert_eq!(cascade.statements_tombstoned, vec![f.sole]);
    assert_eq!(undo_rows(&f.db, f.only), 4);
    assert_eq!(mention_count(&f.db, f.priya), None);

    let reverted = restore(&f.db, f.only);

    assert_eq!(reverted.statements_reverted, 2);
    assert_eq!(reverted.statements_untombstoned, 1);
    assert_eq!(reverted.relations_reverted, 2);
    assert_eq!(reverted.relations_untombstoned, 1);
    assert_eq!(reverted.mentions_restored, 1);
    let sole = statement_row(&f.db, f.sole);
    assert!(!sole.is_tombstoned());
    assert_eq!(sole.evidence_inline.len(), 1);
    assert_eq!(statement_row(&f.db, f.shared).evidence_inline.len(), 2);
    assert!(!relation_tombstoned(&f.db, f.sole_relation));
    assert!(!relation_tombstoned(&f.db, f.shared_relation));
    assert_eq!(mention_count(&f.db, f.priya), Some(1));
    assert_eq!(undo_rows(&f.db, f.only), 0);
}

#[test]
fn space_forget_cascade_and_revert_replay_as_no_ops() {
    let f = fixture();
    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    let after_forget = (
        statement_row(&f.db, f.sole),
        statement_row(&f.db, f.shared),
        undo_rows(&f.db, f.only),
    );

    let again = forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert!(again.statements_tombstoned.is_empty());
    assert_eq!(again.statements_evidence_dropped, 0);
    assert_eq!(again.relations_tombstoned, 0);
    assert_eq!(again.relations_evidence_dropped, 0);
    assert_eq!(
        (
            statement_row(&f.db, f.sole),
            statement_row(&f.db, f.shared),
            undo_rows(&f.db, f.only),
        ),
        after_forget
    );

    restore(&f.db, f.only);
    let after_restore = (statement_row(&f.db, f.sole), statement_row(&f.db, f.shared));
    let again = restore(&f.db, f.only);
    assert_eq!(
        (
            again.statements_reverted,
            again.statements_untombstoned,
            again.relations_reverted,
            again.relations_untombstoned,
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (statement_row(&f.db, f.sole), statement_row(&f.db, f.shared)),
        after_restore
    );
    assert_eq!(mention_count(&f.db, f.priya), Some(1));
}

#[test]
fn space_hard_forget_of_a_soft_forgotten_memory_makes_its_cascade_final() {
    let f = fixture();
    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert_eq!(undo_rows(&f.db, f.only), 4);

    let sealed = forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft);
    assert_eq!(sealed.undo_discarded, 4);
    assert!(sealed.statements_tombstoned.is_empty());
    assert_eq!(undo_rows(&f.db, f.only), 0);
    assert!(statement_row(&f.db, f.sole).is_tombstoned());
    assert!(relation_tombstoned(&f.db, f.sole_relation));
}
