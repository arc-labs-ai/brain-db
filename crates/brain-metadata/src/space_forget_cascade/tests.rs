use brain_core::{
    aggregate_confidence, Cardinality, ConfidenceConfig, Entity, EntityId, EntityType, EvidenceRef,
    ExtractorId, MemoryKind, NamespaceId, PredicateId, Relation, RelationId, SessionId,
    SourceGroup, Statement, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
};

use super::*;
use crate::entity::ops::{entity_put_named, entity_rendered_name, normalize_name};
use crate::relation::ops::relation_create;
use crate::relation::types::relation_type_intern;
use crate::schema::predicate::predicate_intern;
use crate::statement::evidence::pack_evidence_ids;
use crate::statement::statement_create;
use crate::tables::entity_class::{
    classes_of_entity, ClassTagWriter, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
};
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::memory::{flags, memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::DeclScope;
use crate::tables::statement::{tombstone_reason, OpenStatementRows, StatementMetadata};
use crate::MetadataDb;

const HISTORY_OBJECT: &str = "retained-statement-object-erasure-probe";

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
            SessionId::NONE,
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
        SessionId::NONE,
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
        StatementObject::Value(StatementValue::Text(HISTORY_OBJECT.into())),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        evidence,
        ExtractorId::from(0),
        NOW,
        1,
    );
    statement_create(&wtxn, scope(), SessionId::NONE, &row, NOW).unwrap();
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
        SessionId::NONE,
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
    let cascade = apply_space_forget_cascade(
        &wtxn,
        scope(),
        id,
        transition,
        FORGOT_AT,
        ForgetGrace::DEFAULT,
    )
    .unwrap();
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
fn memories_forget_cascade_uses_configured_grace() {
    const DAY_NANOS: u64 = 86_400_000_000_000;
    let fixture = fixture();
    let grace = ForgetGrace::new(std::time::Duration::from_secs(86_400)).unwrap();
    set_active(&fixture.db, fixture.only, false);
    let wtxn = fixture.db.statement_write_txn().unwrap();
    apply_space_forget_cascade(
        &wtxn,
        scope(),
        fixture.only,
        SpaceForgetTransition::SoftFromActive,
        FORGOT_AT,
        grace,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let rtxn = fixture.db.read_txn().unwrap();
    let table = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
    let (lo, hi) = forget_undo_memory_bounds(scope(), fixture.only.to_be_bytes());
    let mut rows = table.range(lo..=hi).unwrap().peekable();
    assert!(rows.peek().is_some(), "soft forget must journal undo rows");
    for row in rows {
        let (_, undo) = row.unwrap();
        assert_eq!(undo.value().grace_expiry_unix_nanos, FORGOT_AT + DAY_NANOS);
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
fn withdrawal_freezes_the_prior_aggregate_when_only_wire_evidence_survives() {
    let (_dir, db) = open_db();
    let source = memory(1);
    let survivor = memory(2);
    seed_memories(&db, &[source, survivor]);
    let subject = entity(&db, "Priya", source);
    let predicate = predicate(&db);
    let writer = brain_core::WriterChannel::first_party(1);
    let extractor = EvidenceEntry::from_parts(
        source,
        writer.source_group(),
        0.7,
        NOW,
        ExtractorId::from(1),
    );
    let wire = EvidenceEntry::from_parts(
        survivor,
        writer.source_group(),
        0.0,
        0,
        ExtractorId::from(0),
    );
    let prior = [extractor, wire];
    let claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(HISTORY_OBJECT.into())),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        writer,
        0.9,
        EvidenceRef::inline_from_slice(&prior),
        ExtractorId::from(1),
        NOW,
        1,
    );
    let wtxn = db.statement_write_txn().unwrap();
    statement_create(&wtxn, scope(), SessionId::NONE, &claim, NOW).unwrap();
    wtxn.commit().unwrap();

    let at = NOW + 86_400_000_000_000;
    let expected = aggregate_confidence(
        &prior,
        at,
        StatementKind::Fact,
        &ConfidenceConfig::standard(),
    );
    assert_ne!(statement_row(&db, claim.id).confidence, expected);
    let wtxn = db.statement_write_txn().unwrap();
    let outcome = AssertionProjectionSource::new(scope(), source)
        .withdraw_statement(&wtxn, claim.id, writer, at)
        .unwrap();
    assert!(matches!(outcome, StatementWithdrawal::EvidenceDropped));
    wtxn.commit().unwrap();

    let row = statement_row(&db, claim.id);
    assert!(!row.is_tombstoned());
    assert_eq!(
        row.evidence_inline.as_slice(),
        &[EvidenceEntryRow::from_entry(&wire)]
    );
    assert_eq!(row.confidence, expected);
}

#[test]
fn space_hard_forget_tombstones_sole_evidence_dependents_and_keeps_multi_evidence_ones() {
    let f = fixture();
    assert_eq!(mention_count(&f.db, f.priya), Some(1));

    let cascade = forget(&f.db, f.only, SpaceForgetTransition::HardFromActive);

    assert_eq!(cascade.statements_tombstoned, vec![f.sole]);
    assert_eq!(cascade.statements_evidence_dropped.len(), 1);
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
    assert!(again.statements_evidence_dropped.is_empty());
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

/// Seeds `only` and `other` into one shared entity, relation-pair and
/// exchange group each.
fn seed_related(f: &Fixture) {
    let wtxn = f.db.write_txn().unwrap();
    for anchor in related_anchors() {
        for id in [f.only, f.other] {
            crate::set_related_membership(&wtxn, scope(), anchor, id, Some(800)).unwrap();
        }
    }
    wtxn.commit().unwrap();
}

fn related_anchors() -> [crate::RelatedAnchor; 3] {
    [
        crate::RelatedAnchor::Entity(u128::from_be_bytes([5; 16])),
        crate::RelatedAnchor::relation_pair([1; 16], 9, [2; 16]),
        crate::RelatedAnchor::Exchange(77),
    ]
}

/// The memories the related index lists beside `id`, per shared group, with
/// no listing filter: what the index itself holds.
fn related_index(db: &MetadataDb, id: MemoryId) -> Vec<Vec<MemoryId>> {
    let rtxn = db.read_txn().unwrap();
    [
        crate::RelatedGroup::SharedEntity,
        crate::RelatedGroup::SharedRelation,
        crate::RelatedGroup::SameExchange,
    ]
    .into_iter()
    .map(|group| {
        crate::related_page(&rtxn, scope(), id, group, 100, None, |_| {
            Ok::<_, std::convert::Infallible>(true)
        })
        .unwrap()
        .items
        .into_iter()
        .map(|item| item.memory)
        .collect()
    })
    .collect()
}

#[test]
fn space_hard_forget_removes_the_memory_from_shared_related_groups() {
    let f = fixture();
    seed_related(&f);
    assert_eq!(related_index(&f.db, f.other), vec![vec![f.only]; 3]);

    forget(&f.db, f.only, SpaceForgetTransition::HardFromActive);
    assert_eq!(
        related_index(&f.db, f.other),
        vec![Vec::<MemoryId>::new(); 3]
    );
    assert_eq!(
        related_index(&f.db, f.only),
        vec![Vec::<MemoryId>::new(); 3]
    );

    // A replayed hard FORGET finds nothing left to remove.
    forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft);
    assert_eq!(
        related_index(&f.db, f.other),
        vec![Vec::<MemoryId>::new(); 3]
    );

    // A memory joining the groups afterwards is listed alone.
    let late = memory(3);
    let wtxn = f.db.write_txn().unwrap();
    for anchor in related_anchors() {
        crate::set_related_membership(&wtxn, scope(), anchor, late, Some(900)).unwrap();
    }
    wtxn.commit().unwrap();
    assert_eq!(related_index(&f.db, f.other), vec![vec![late]; 3]);
}

#[test]
fn space_soft_forget_keeps_shared_related_groups_until_a_hard_forget() {
    let f = fixture();
    seed_related(&f);
    let seeded = related_index(&f.db, f.other);

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert_eq!(related_index(&f.db, f.other), seeded);
    assert_eq!(related_index(&f.db, f.only), vec![vec![f.other]; 3]);
    restore(&f.db, f.only);
    assert_eq!(related_index(&f.db, f.other), seeded);

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft);
    assert_eq!(
        related_index(&f.db, f.other),
        vec![Vec::<MemoryId>::new(); 3]
    );
    assert_eq!(
        related_index(&f.db, f.only),
        vec![Vec::<MemoryId>::new(); 3]
    );
}

#[test]
fn memories_history_cascade_events() {
    use crate::space_history::{HistoryChange, HistoryEvidence};

    let f = fixture();
    let original = statement_row(&f.db, f.sole);
    let dropped = forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    let events = &dropped.history_events[&f.only];
    // The shared relation keeps the other memory's evidence, so it stays
    // live and its archive is not recorded.
    assert_eq!(events.len(), 5);
    assert!(events.iter().all(|event| event.by_memory == Some(f.only)));
    assert!(events.iter().any(|event| matches!(
        &event.change,
        HistoryChange::FactRetracted(before)
            if before.id == f.sole.to_bytes()
                && before.confidence == original.confidence
                && before.valid_from == original.valid_from_unix_nanos
                && before.tombstoned_at.is_none()
                && before.evidence == [original.evidence_inline[0].to_entry()]
    )));
    let archived = events
        .iter()
        .find_map(|event| match &event.change {
            HistoryChange::RelationArchived(before) if before.id == f.sole_relation.to_bytes() => {
                Some(*before)
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(archived.source, brain_core::NodeRef::Entity(f.priya));
    assert_ne!(archived.source, archived.target);
    assert!(events
        .iter()
        .any(|event| event.change == HistoryChange::RelationTombstoned(archived)));

    let other = &dropped.history_events[&f.other];
    assert_eq!(other.len(), 2);
    assert!(!other
        .iter()
        .any(|event| matches!(event.change, HistoryChange::RelationArchived(_))));
    assert!(other.iter().any(|event| matches!(
        &event.change,
        HistoryChange::EvidenceDropped(HistoryEvidence::Relation { before, evidence })
            if before.id == f.shared_relation.to_bytes() && *evidence == f.only
    )));

    let restored = restore(&f.db, f.only);
    let events = &restored.history_events[&f.only];
    assert_eq!(events.len(), 6);
    assert!(events.iter().any(|event| matches!(
        &event.change,
        HistoryChange::EvidenceReadded(HistoryEvidence::Statement { before, evidence })
            if before.id == f.sole.to_bytes()
                && before.confidence == 0.0
                && before.tombstoned_at == Some(FORGOT_AT)
                && *evidence == original.evidence_inline[0].to_entry()
    )));
    assert!(events
        .iter()
        .any(|event| event.change == HistoryChange::RelationUntombstoned(archived)));
    assert!(events
        .iter()
        .any(|event| event.change == HistoryChange::RelationRestored(archived)));
    assert_eq!(restored.history_events[&f.other].len(), 2);
    assert!(restore(&f.db, f.only).history_events.is_empty());

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert!(forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft)
        .history_events
        .is_empty());
}

#[test]
fn memories_history_statement_erasure() {
    use std::num::NonZeroUsize;

    use crate::space_history::{append_history, HistorySnapshot};

    const HISTORY: redb::TableDefinition<&[u8], &[u8]> =
        redb::TableDefinition::new("__memory_history");

    let f = fixture();
    let dropped = forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    let restored = restore(&f.db, f.only);
    let txn = f.db.write_txn().unwrap();
    let retention = f.db.history_retention();
    for (lsn, at, events_by_memory) in [
        (1, FORGOT_AT, &dropped.history_events),
        (2, RESTORED_AT, &restored.history_events),
    ] {
        for (&memory, events) in events_by_memory {
            append_history(&txn, memory, at, lsn, events, retention).unwrap();
        }
    }
    txn.commit().unwrap();

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert!(forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft)
        .history_events
        .is_empty());

    let read = f.db.read_txn().unwrap();
    let raw = read.open_table(HISTORY).unwrap();
    let mut count = 0;
    for entry in raw.iter().unwrap() {
        let (_, value) = entry.unwrap();
        assert!(!value
            .value()
            .windows(HISTORY_OBJECT.len())
            .any(|bytes| bytes == HISTORY_OBJECT.as_bytes()));
        count += 1;
    }
    assert_eq!(count, 15);

    let snapshot = HistorySnapshot::open(&read, retention, RESTORED_AT + 1).unwrap();
    for memory in [f.only, f.other] {
        let page = snapshot
            .page(memory, None, NonZeroUsize::new(16).unwrap())
            .unwrap();
        let expected: Vec<_> = dropped.history_events[&memory]
            .iter()
            .chain(&restored.history_events[&memory])
            .collect();
        assert_eq!(
            page.items
                .iter()
                .map(|item| &item.event)
                .collect::<Vec<_>>(),
            expected
        );
        assert!(!format!("{:?}", page.items).contains(HISTORY_OBJECT));
    }
}

fn tag(db: &MetadataDb, entity: EntityId, class: u32) {
    let wtxn = db.write_txn().unwrap();
    ClassTagWriter::open(&wtxn)
        .unwrap()
        .tag(scope(), entity, EntityTypeId::from(class))
        .unwrap();
    wtxn.commit().unwrap();
}

/// The classes of `entity`, read from both indexes; panics when the two
/// indexes disagree.
fn classes(db: &MetadataDb, entity: EntityId) -> Vec<u32> {
    use crate::tables::entity_class::entities_of_class;
    let rtxn = db.read_txn().unwrap();
    let by_entity = rtxn.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
    let by_class = rtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
    let held = classes_of_entity(&by_entity, scope(), entity, usize::MAX).unwrap();
    let mut pairs = 0u64;
    for class in 0..16u32 {
        let members = entities_of_class(
            &by_class,
            scope(),
            EntityTypeId::from(class),
            None,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(
            members.contains(&entity),
            held.contains(&EntityTypeId::from(class)),
            "class {class}: the two class indexes disagree"
        );
        pairs += members.len() as u64;
    }
    assert_eq!(
        pairs,
        redb::ReadableTableMetadata::len(&by_entity).unwrap(),
        "every class pair is in both indexes"
    );
    held.into_iter().map(EntityTypeId::raw).collect()
}

fn forgotten_class_tags(db: &MetadataDb, memory: MemoryId) -> usize {
    let rtxn = db.read_txn().unwrap();
    let Ok(table) = rtxn.open_table(FORGOTTEN_CLASS_TAGS_TABLE) else {
        return 0;
    };
    let (lo, hi) = forgotten_class_tags_memory_bounds(scope(), memory);
    table.range(lo..=hi).unwrap().count()
}

/// A soft FORGET of an entity's last citing memory removes its class tags
/// from both indexes, and a restore tags them again.
#[test]
fn forgetting_the_last_citing_memory_untags_the_entity_until_restored() {
    let f = fixture();
    tag(&f.db, f.priya, 3);
    tag(&f.db, f.priya, 5);

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert!(classes(&f.db, f.priya).is_empty());
    assert_eq!(forgotten_class_tags(&f.db, f.only), 2);

    restore(&f.db, f.only);
    assert_eq!(classes(&f.db, f.priya), vec![3, 5]);
    assert_eq!(forgotten_class_tags(&f.db, f.only), 0);
}

/// An entity another active memory still cites keeps its classes; the
/// FORGET of its last citing memory removes them.
#[test]
fn an_entity_keeps_its_classes_while_another_memory_cites_it() {
    let (_dir, db) = open_db();
    let (first, second) = (memory(1), memory(2));
    seed_memories(&db, &[first, second]);
    let priya = entity(&db, "Priya", first);
    let wtxn = db.write_txn().unwrap();
    crate::entity::ops::entity_mention_record(
        &wtxn,
        &fixture_entity_keys(),
        priya,
        &crate::entity::ops::MentionWrite::named(
            FIXTURE_SUBJECT,
            SessionId::NONE,
            second,
            NOW,
            "Priya",
        ),
    )
    .unwrap();
    wtxn.commit().unwrap();
    tag(&db, priya, 4);

    forget(&db, first, SpaceForgetTransition::SoftFromActive);
    assert_eq!(classes(&db, priya), vec![4]);
    assert_eq!(forgotten_class_tags(&db, first), 0);

    forget(&db, second, SpaceForgetTransition::HardFromActive);
    assert!(classes(&db, priya).is_empty());
    assert_eq!(
        forgotten_class_tags(&db, second),
        0,
        "a hard FORGET journals nothing"
    );
}

/// A hard FORGET of a soft-forgotten memory makes its class removal final.
#[test]
fn a_hard_forget_after_a_soft_one_discards_the_class_journal() {
    let f = fixture();
    tag(&f.db, f.priya, 3);
    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert_eq!(forgotten_class_tags(&f.db, f.only), 1);

    forget(&f.db, f.only, SpaceForgetTransition::HardFromSoft);
    assert_eq!(forgotten_class_tags(&f.db, f.only), 0);
    assert!(classes(&f.db, f.priya).is_empty());
}

/// A merged entity's classes are held by its survivor, which keeps them while
/// any memory cites the survivor or anything merged into it.
#[test]
fn a_survivor_keeps_its_classes_while_its_merge_tree_is_cited() {
    let f = fixture();
    let team = {
        let rtxn = f.db.read_txn().unwrap();
        let index = rtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE).unwrap();
        let (lo, hi) = mentions_of_memory_bounds(scope(), f.other);
        let first = index.range(lo..=hi).unwrap().next().unwrap().unwrap();
        EntityId::from_bytes(first.0.value().3)
    };
    tag(&f.db, f.priya, 3);
    tag(&f.db, team, 6);
    let wtxn = f.db.statement_write_txn().unwrap();
    crate::entity::merge::merge_entity(
        &wtxn,
        team,
        f.priya,
        0.99,
        "same".into(),
        crate::entity::merge::MergeActor::Space([1; 16]),
        crate::entity::merge::MergeAuthority::Reviewer,
        60,
        NOW + 1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(classes(&f.db, team), vec![3, 6]);

    forget(&f.db, f.other, SpaceForgetTransition::SoftFromActive);
    assert_eq!(
        classes(&f.db, team),
        vec![3, 6],
        "the merged entity is still cited"
    );

    forget(&f.db, f.only, SpaceForgetTransition::SoftFromActive);
    assert!(classes(&f.db, team).is_empty());
    assert!(classes(&f.db, f.priya).is_empty());

    restore(&f.db, f.only);
    assert_eq!(classes(&f.db, team), vec![3, 6]);
    assert!(classes(&f.db, f.priya).is_empty());
}
