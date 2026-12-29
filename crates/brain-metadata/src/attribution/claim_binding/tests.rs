use brain_core::nodes::statement::{Statement, StatementObject, StatementValue, SubjectRef};
use brain_core::{
    AuditId, ClaimModality, Entity, EntityId, EntityKind, EntityTypeId, EvidenceEntry, EvidenceRef,
    ExtractorId, MemoryId, Polarity, SessionId, StatedTime, StatementId, StatementKind,
};

use super::{
    memory_evidence, object_claims, BoundSubject, ClaimTime, ClaimValue, ExtractionState, Literal,
    Quantity, SubjectKinds, UnboundReason,
};
use crate::entity::ops::{entity_put_named, entity_record_kind_evidence};
use crate::schema::predicate::predicate_intern_or_get;
use crate::statement::statement_create;
use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use crate::{DeclScope, MetadataDb, ReadInstant, RowScope};
use redb::ReadableDatabase;

const T0: u64 = 1_700_000_000_000_000_000;
const SPACE: [u8; 16] = [0xCD; 16];
const READS: usize = 64;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), SPACE)
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = crate::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        crate::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, md)
}

/// An entity named `name` whose recorded kind is `kind`, when it has one.
fn put_entity(db: &redb::Database, name: &str, kind: Option<&str>) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.begin_write().unwrap();
    entity_put_named(
        &wtxn,
        &crate::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(id, EntityTypeId(1), name.into(), name.into(), T0),
        Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    if let Some(kind) = kind {
        entity_record_kind_evidence(&wtxn, id, &EntityKind::new(kind).unwrap(), None).unwrap();
    }
    wtxn.commit().unwrap();
    id
}

/// Store one claim citing `memory`; `mutate` shapes it before the write.
fn claim(
    db: &redb::Database,
    memory: MemoryId,
    subject: SubjectRef,
    object: StatementObject,
    mutate: impl FnOnce(&mut Statement),
) -> StatementId {
    let predicate = {
        let wtxn = db.begin_write().unwrap();
        let id = predicate_intern_or_get(&wtxn, DeclScope::base("test"), "make", 0, T0).unwrap();
        wtxn.commit().unwrap();
        id
    };
    let id = StatementId::new();
    let mut statement = Statement::new_root(
        id,
        StatementKind::Fact,
        subject,
        predicate,
        object,
        Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        1.0,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: memory,
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: T0,
            extractor_id: ExtractorId::default(),
        }]),
        ExtractorId::default(),
        T0,
        1,
    );
    mutate(&mut statement);
    let wtxn = crate::StatementWriteTransaction::begin(db, None).unwrap();
    let row = MemoryMetadata::new_active(
        memory,
        scope().namespace(),
        scope().space(),
        SessionId::NONE,
        memory.slot(),
        memory.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&memory.to_be_bytes(), &row)
        .unwrap();
    memory_scope_index_put(
        &wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    statement_create(&wtxn, scope(), SessionId::NONE, &statement, T0).unwrap();
    wtxn.commit().unwrap();
    id
}

fn value(text: StatementValue) -> StatementObject {
    StatementObject::Value(text)
}

fn evidence(md: &MetadataDb, memory: MemoryId) -> super::MemoryEvidence {
    memory_evidence(
        &md.db().begin_read().unwrap(),
        scope(),
        memory,
        ReadInstant::at_unix_nanos(T0),
        READS,
    )
    .unwrap()
}

#[test]
fn premise_evidence_reads_only_claims_in_force_at_the_read_instant() {
    let (_dir, md) = open_db();
    let memory = MemoryId::pack(1, 1, 1);
    let subject = put_entity(md.db(), "Mira", Some("person"));
    let object = put_entity(md.db(), "Cell Alpha", None);
    let from = T0 + 1;
    let until = from + 2;
    let id = claim(
        md.db(),
        memory,
        SubjectRef::Entity(subject),
        StatementObject::Entity(object),
        |statement| {
            statement.valid_from_unix_nanos = Some(from);
            statement.valid_to_unix_nanos = Some(until);
        },
    );
    let txn = md.db().begin_read().unwrap();
    for (at, holds) in [(T0, false), (from, true), (until - 1, true), (until, false)] {
        let at = ReadInstant::at_unix_nanos(at);
        let evidence = memory_evidence(&txn, scope(), memory, at, READS).unwrap();
        let inverse = object_claims(&txn, scope(), object, at, READS).unwrap();
        for claims in [evidence.claims(), inverse.as_slice()] {
            assert_eq!(
                claims
                    .iter()
                    .map(|claim| claim.statement())
                    .collect::<Vec<_>>(),
                holds.then_some(id).as_slice()
            );
        }
    }
}

#[test]
fn a_persons_claim_binds_the_person_as_an_agent_and_its_entity_value() {
    let (_dir, md) = open_db();
    let db = md.db();
    let jivara = put_entity(db, "Jivara", Some(EntityKind::PERSON));
    let vixie = put_entity(db, "Vixie", None);
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 1);
    let id = claim(
        db,
        turn,
        SubjectRef::Entity(jivara),
        StatementObject::Entity(vixie),
        |_| {},
    );

    let read = evidence(&md, turn);
    assert_eq!(read.memory(), turn);
    assert_eq!(read.claims().len(), 1);
    let bound = &read.claims()[0];
    assert_eq!(bound.statement(), id);
    assert_eq!(
        bound.subject(),
        BoundSubject::Entity {
            id: jivara,
            agent: true
        }
    );
    assert_eq!(bound.bound_entity(), Some(jivara));
    assert_eq!(bound.value(), &ClaimValue::Entity(vixie));
    assert!(!bound.denied());
    assert_eq!(bound.modality(), ClaimModality::Actual);
}

#[test]
fn a_things_claim_binds_the_thing_but_not_as_an_agent() {
    let (_dir, md) = open_db();
    let db = md.db();
    let tart = put_entity(db, "tart", Some(EntityKind::PLACE));
    let unkinded = put_entity(db, "cork board", None);
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 2);
    claim(
        db,
        turn,
        SubjectRef::Entity(tart),
        value(StatementValue::Text("raspberries".into())),
        |_| {},
    );
    claim(
        db,
        turn,
        SubjectRef::Entity(unkinded),
        value(StatementValue::Text("photos".into())),
        |_| {},
    );

    let read = evidence(&md, turn);
    let mut subjects: Vec<BoundSubject> = read.claims().iter().map(|c| c.subject()).collect();
    subjects.sort_by_key(|subject| format!("{subject:?}"));
    let mut expected = vec![
        BoundSubject::Entity {
            id: tart,
            agent: false,
        },
        BoundSubject::Entity {
            id: unkinded,
            agent: false,
        },
    ];
    expected.sort_by_key(|subject| format!("{subject:?}"));
    assert_eq!(subjects, expected);
}

#[test]
fn a_memory_subject_is_kept_unbound_and_never_bound_evidence() {
    let (_dir, md) = open_db();
    let db = md.db();
    let velk = put_entity(db, "Velk", Some(EntityKind::PERSON));
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 3);
    claim(
        db,
        turn,
        SubjectRef::Memory(turn),
        value(StatementValue::UnixNanos(T0)),
        |_| {},
    );
    claim(
        db,
        turn,
        SubjectRef::Entity(velk),
        value(StatementValue::Text("ice cream".into())),
        |_| {},
    );

    let read = evidence(&md, turn);
    assert_eq!(read.claims().len(), 2);
    assert_eq!(read.unbound(), 1);
    let bound: Vec<EntityId> = read.bound().filter_map(|c| c.bound_entity()).collect();
    assert_eq!(bound, vec![velk]);
    let unbound = read
        .claims()
        .iter()
        .find(|c| c.bound_entity().is_none())
        .expect("the memory's own claim is read");
    assert_eq!(
        unbound.subject(),
        BoundSubject::Unbound(UnboundReason::SourceMemory)
    );
}

#[test]
fn an_unresolved_subject_binds_no_entity() {
    let (_dir, md) = open_db();
    let rtxn = md.db().begin_read().unwrap();
    let subject = SubjectKinds::new(scope())
        .subject(&rtxn, SubjectRef::Pending(AuditId::new()))
        .unwrap();
    assert_eq!(subject, BoundSubject::Unbound(UnboundReason::Unresolved));
}

#[test]
fn a_superseded_or_tombstoned_claim_is_no_evidence() {
    let (_dir, md) = open_db();
    let db = md.db();
    let velk = put_entity(db, "Velk", Some(EntityKind::PERSON));
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 4);
    claim(
        db,
        turn,
        SubjectRef::Entity(velk),
        value(StatementValue::Text("old".into())),
        |statement| statement.superseded_by = Some(StatementId::new()),
    );
    let retracted = claim(
        db,
        turn,
        SubjectRef::Entity(velk),
        value(StatementValue::Text("gone".into())),
        |_| {},
    );
    let wtxn = crate::StatementWriteTransaction::begin(db, None).unwrap();
    crate::statement::statement_tombstone(
        &wtxn,
        retracted,
        brain_core::TombstoneReason::UserRequest,
        T0 + 1,
    )
    .unwrap();
    wtxn.commit().unwrap();

    assert!(evidence(&md, turn).claims().is_empty());
}

#[test]
fn values_read_as_literal_quantity_time_flag_or_none() {
    let (_dir, md) = open_db();
    let db = md.db();
    let velk = put_entity(db, "Velk", Some(EntityKind::PERSON));
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 5);
    let stated = StatedTime::parse("2023-05-07").unwrap();
    let cases = [
        (
            StatementValue::Text("  Chocolate\n Cake  with BERRIES ".into()),
            ClaimValue::Literal(Literal::normalized("chocolate cake with berries").unwrap()),
        ),
        (StatementValue::Text(" \t ".into()), ClaimValue::None),
        (
            StatementValue::Integer(3),
            ClaimValue::Quantity(Quantity::Integer(3)),
        ),
        (
            StatementValue::Float(2.5),
            ClaimValue::Quantity(Quantity::Decimal(2.5)),
        ),
        (
            StatementValue::UnixNanos(T0),
            ClaimValue::Time(ClaimTime::Instant(T0)),
        ),
        (
            StatementValue::Time(stated.clone()),
            ClaimValue::Time(ClaimTime::Stated(stated)),
        ),
        (StatementValue::Bool(true), ClaimValue::Flag(true)),
        (StatementValue::Blob(vec![1, 2]), ClaimValue::None),
    ];
    let mut expected = Vec::new();
    for (stored, read) in cases {
        let id = claim(db, turn, SubjectRef::Entity(velk), value(stored), |_| {});
        expected.push((id, read));
    }

    let read = evidence(&md, turn);
    assert_eq!(read.claims().len(), expected.len());
    for (id, value) in expected {
        let bound = read
            .claims()
            .iter()
            .find(|c| c.statement() == id)
            .expect("each stored claim is read");
        assert_eq!(bound.value(), &value, "statement {id:?}");
    }
}

#[test]
fn a_literal_is_folded_and_an_empty_one_is_no_literal() {
    let literal = Literal::normalized("  Writing \t Club ").unwrap();
    assert_eq!(literal.as_str(), "writing club");
    assert_eq!(Literal::normalized("\n "), None);
}

#[test]
fn a_whole_decimal_equals_its_integer() {
    assert_eq!(Quantity::Integer(3), Quantity::Decimal(3.0));
    assert_ne!(Quantity::Integer(3), Quantity::Integer(4));
    assert_ne!(Quantity::Decimal(2.5), Quantity::Integer(2));
}

#[test]
fn a_denied_intended_dated_claim_keeps_its_polarity_modality_and_instant() {
    let (_dir, md) = open_db();
    let db = md.db();
    let velk = put_entity(db, "Velk", Some(EntityKind::PERSON));
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 6);
    claim(
        db,
        turn,
        SubjectRef::Entity(velk),
        value(StatementValue::Text("kyoto".into())),
        |statement| {
            statement.polarity = Polarity::Denied;
            statement.modality = ClaimModality::Intended;
            statement.kind = StatementKind::Event;
            statement.event_at_unix_nanos = Some(T0 + 7);
        },
    );

    let read = evidence(&md, turn);
    let bound = &read.claims()[0];
    assert!(bound.denied());
    assert_eq!(bound.modality(), ClaimModality::Intended);
    assert_eq!(bound.since(), Some(T0 + 7));
}

#[test]
fn a_memory_with_no_recorded_write_reads_as_extraction_pending() {
    let (_dir, md) = open_db();
    let turn = MemoryId::pack(1, SessionId::NONE.into(), 7);
    let read = evidence(&md, turn);
    assert_eq!(read.extraction(), ExtractionState::Pending);
    assert!(read.claims().is_empty());
}

#[cfg(target_os = "linux")]
mod extraction {
    use brain_core::nodes::statement::{StatementValue, SubjectRef};
    use brain_core::{EntityKind, MemoryId, SessionId};
    use brain_storage::wal::Lsn;

    use super::{claim, evidence, open_db, put_entity, value, T0};
    use crate::attribution::ExtractionState;
    use crate::space_derivation::{admit_memory_write, memory_obligation};
    use crate::{
        apply_transition, FailureCause, MetadataDb, OperationKey, ProgressChange, Stage,
        Transition, WriteKey,
    };

    /// The write that admitted [`turn`].
    fn write() -> WriteKey {
        WriteKey::new(1, 0)
    }

    /// A memory admitted at write 1 with extraction and its links queued.
    fn admitted(md: &MetadataDb, memory: MemoryId) {
        let txn = md.db().begin_write().unwrap();
        admit_memory_write(&txn, memory, Lsn(1), 0, T0, false).unwrap();
        txn.commit().unwrap();
    }

    fn progress(md: &MetadataDb, operation: u64, change: ProgressChange) {
        let txn = md.db().begin_write().unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(operation, 0)),
                write(),
                change,
            )
            .with_event_time(T0 + operation),
        )
        .unwrap();
        txn.commit().unwrap();
    }

    fn completed(obligation: crate::Obligation) -> ProgressChange {
        ProgressChange::Complete {
            obligation,
            count: 1,
            extracted: None,
            successors: Vec::new(),
        }
    }

    fn turn() -> MemoryId {
        MemoryId::pack(1, SessionId::NONE.into(), 1)
    }

    #[test]
    fn extraction_still_queued_reads_as_pending() {
        let (_dir, md) = open_db();
        admitted(&md, turn());
        assert_eq!(evidence(&md, turn()).extraction(), ExtractionState::Pending);
    }

    #[test]
    fn completed_extraction_reads_as_settled_while_links_still_run() {
        let (_dir, md) = open_db();
        admitted(&md, turn());
        let extraction = memory_obligation(write(), turn(), Stage::Extraction);
        progress(&md, 2, ProgressChange::Start(extraction));
        progress(&md, 3, completed(extraction));
        let velk = put_entity(md.db(), "Velk", Some(EntityKind::PERSON));
        claim(
            md.db(),
            turn(),
            SubjectRef::Entity(velk),
            value(StatementValue::Text("ice cream".into())),
            |_| {},
        );

        let read = evidence(&md, turn());
        assert_eq!(read.extraction(), ExtractionState::Settled);
        assert_eq!(read.claims().len(), 1);
    }

    #[test]
    fn a_failed_extraction_reads_as_failed() {
        let (_dir, md) = open_db();
        admitted(&md, turn());
        let extraction = memory_obligation(write(), turn(), Stage::Extraction);
        progress(&md, 2, ProgressChange::Start(extraction));
        progress(
            &md,
            3,
            ProgressChange::Fail {
                obligation: extraction,
                cause: FailureCause::RetryExhausted,
            },
        );
        assert_eq!(evidence(&md, turn()).extraction(), ExtractionState::Failed);
    }

    #[test]
    fn a_link_failure_leaves_a_completed_extraction_settled() {
        let (_dir, md) = open_db();
        admitted(&md, turn());
        let extraction = memory_obligation(write(), turn(), Stage::Extraction);
        let links = memory_obligation(write(), turn(), Stage::AutoEdges);
        progress(&md, 2, ProgressChange::Start(extraction));
        progress(&md, 3, completed(extraction));
        progress(&md, 4, ProgressChange::Start(links));
        progress(
            &md,
            5,
            ProgressChange::Fail {
                obligation: links,
                cause: FailureCause::PermanentProviderFailure,
            },
        );
        assert_eq!(evidence(&md, turn()).extraction(), ExtractionState::Settled);
    }

    #[test]
    fn a_skipped_extraction_reads_as_settled() {
        let (_dir, md) = open_db();
        admitted(&md, turn());
        let txn = md.db().begin_write().unwrap();
        crate::space_derivation::skip_memory_extraction(&txn, turn(), T0 + 2).unwrap();
        txn.commit().unwrap();
        assert_eq!(evidence(&md, turn()).extraction(), ExtractionState::Settled);
    }
}

/// A completed receipt whose compose stage refused each fact of `refusals`.
fn refusing_receipt(
    refusals: Vec<brain_core::nodes::assertion_derivation::ComposeRefusal>,
) -> brain_core::nodes::assertion_derivation::DerivationReceipt {
    use brain_core::nodes::assertion_derivation::{
        AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AdmitRows, ComposeDisposition,
        ComposeReceiptRow, ComposeRows, DerivationReceipt, StageState,
    };
    let (composed, admitted): (Vec<_>, Vec<_>) = refusals
        .into_iter()
        .zip(1..)
        .map(|(refusal, ordinal)| {
            let admitted = AdmitReceiptRow {
                ordinal,
                disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    refusal.reason(),
                )),
            };
            let composed = ComposeReceiptRow {
                ordinal,
                outcome: ComposeDisposition::Refused(refusal),
            };
            (composed, admitted)
        })
        .unzip();
    DerivationReceipt::new(
        StageState::NotRun,
        StageState::Completed(ComposeRows::new(vec![], vec![], composed).unwrap()),
        StageState::Completed(AdmitRows::new(admitted, vec![], vec![]).unwrap()),
    )
    .unwrap()
}

#[test]
fn a_fact_refused_for_its_subject_is_an_unresolved_fact_of_its_relation_only() {
    use brain_core::nodes::assertion_derivation::{ComposeReason, ComposeRefusal, RefusedFact};
    let refused = |relation: &str, subject: &str| {
        ComposeRefusal::new(
            ComposeReason::InvalidReference,
            "facts[0].roles[0]".parse().unwrap(),
        )
        .withholding(RefusedFact::new(relation, subject).unwrap())
    };
    // Clinical note "She started metformin" and ticket "You reset the
    // router", neither subject resolved; a quote that was not found keeps no
    // fact.
    let receipt = refusing_receipt(vec![
        refused("start", "She"),
        ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[1].quote".parse().unwrap(),
        ),
        refused("reset", "You"),
    ]);
    let facts: Vec<_> = super::refused_facts(&receipt).collect();
    assert_eq!(
        facts,
        [
            super::UnresolvedFact::refused(super::UnresolvedRelation::Open("start".into())),
            super::UnresolvedFact::refused(super::UnresolvedRelation::Open("reset".into())),
        ]
    );
    assert!(facts
        .iter()
        .all(|fact| fact.is_refused() && fact.object().is_none() && !fact.denied()));
    assert_eq!(super::refused_facts(&refusing_receipt(vec![])).count(), 0);
}
