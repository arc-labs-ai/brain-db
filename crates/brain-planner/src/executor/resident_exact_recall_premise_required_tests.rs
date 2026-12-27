use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmitReceiptRow, AdmitRows, AssertionSetRows, ComposeDisposition,
    ComposeReceiptRow, ComposeRows, DerivationGeneration, DerivationKey, DerivationReceipt,
    SchemaGenerationId, StageState,
};
use brain_core::nodes::{
    AssertionKind, AssertionParts, AssertionPredicate, Fallback, Modality, Polarity, Recurrence,
    ReferenceLabel, ReferenceResolution, RoleReference, Value,
};
use brain_core::{
    EvidenceEntry, EvidenceRef, ExtractorId, MemoryKind, SessionId, SourceGroup, Statement,
    StatementId, StatementKind, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::{entity_mention_record, MentionWrite};
use brain_metadata::query_access::{IndexKey, ReadAdmission};
use brain_metadata::schema::predicate::{predicate_intern, ObjectConstraint};
use brain_metadata::tables::entity::{EntityMetadata, EntityVersion, ENTITIES_TABLE};
use brain_metadata::tables::entity_mention::NO_NAME_TAG;
use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::put_text_self_scoped;
use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
use brain_metadata::{AssertionProjection, EventPostingTime, RecordStamp, RowScope, VersionWriter};
use brain_storage::wal::Lsn;

use super::*;
use crate::executor::resident_space_vectors::fixture::{
    id, keys, space, Generation, AT, NAMESPACE,
};
use crate::executor::{QueryDeadline, RecallReadPolicy, RecordsPhaseSnapshot};
use crate::plan::recall::bind_cell_intent;
use crate::query::{
    refuse_required_rows, ClaimCell, QueryScope, ReadDeclaration, RelationOccurrence, VersionedRow,
};

const TEXT: &str = "A seals B";

fn filler(id: EntityId, span: Span, reference: Option<RoleReference>) -> CitedValue {
    CitedValue {
        value: Value::Entity {
            id,
            text: None,
            open_type: None,
        },
        citation: Citation::Span(span),
        schema_role: None,
        reference,
    }
}

fn assertion(predicate: PredicateId, subject: Role, object: Role, modality: Modality) -> Assertion {
    Assertion::new(
        AssertionParts {
            id: 1,
            text: TEXT.into(),
            span: Span::new(0, TEXT.len() as u32).unwrap(),
            kind: AssertionKind::Event,
            predicate: Some(
                AssertionPredicate::new(
                    "seal".into(),
                    "close an opening".into(),
                    None,
                    None,
                    "en".into(),
                    PredicateResolution::Declared(predicate),
                    TEXT,
                )
                .unwrap(),
            ),
            roles: vec![subject, object],
            circumstances: Vec::new(),
            polarity: Polarity::Positive,
            modality,
            recurrence: Recurrence::Single,
            property: None,
            attribution: Vec::new(),
            links: Vec::new(),
            nested: false,
            schema_generation: SchemaGenerationId::from_bytes([1; 32]),
            fallback: Fallback::Declared,
        },
        TEXT,
    )
    .unwrap()
}

fn assertion_rows(memory: MemoryId, lsn: Lsn, assertion: Assertion) -> AssertionSetRows {
    let key = DerivationKey::new(memory, DerivationGeneration::new(lsn.raw()).unwrap()).unwrap();
    let receipt = DerivationReceipt::new(
        StageState::NotRun,
        StageState::Completed(
            ComposeRows::new(
                vec![],
                vec![],
                vec![ComposeReceiptRow {
                    ordinal: 1,
                    outcome: ComposeDisposition::Decoded,
                }],
            )
            .unwrap(),
        ),
        StageState::Completed(
            AdmitRows::new(
                vec![AdmitReceiptRow {
                    ordinal: 1,
                    disposition: AdmissionDisposition::Admitted(key.assertion_id(1)),
                }],
                vec![],
                vec![],
            )
            .unwrap(),
        ),
    )
    .unwrap();
    AssertionSetRows::new(
        key,
        lsn.raw(),
        assertion.schema_generation(),
        vec![assertion],
        receipt,
    )
    .unwrap()
}

#[test]
fn premise_support_requires_the_same_subject_relation_and_role() {
    use PremiseUncertainty as Why;

    let generation = Generation::new(1);
    let row_scope = RowScope::new(NAMESPACE, space());
    let scope = QueryScope::from_authorized(generation.identity);
    let keys = keys();
    let subject = EntityId::new();
    let object = EntityId::new();
    let bystander = EntityId::new();
    let write = generation.db.statement_write_txn().unwrap();
    let intern = |name| {
        predicate_intern(
            &write,
            DeclScope::base("brain"),
            name,
            None,
            ObjectConstraint::ANY,
            1,
            "",
            false,
            AT,
        )
        .unwrap()
    };
    let predicate = intern("seals");
    let other_predicate = intern("opens");
    let actor_span = Span::new(0, 1).unwrap();
    let object_span = Span::new(8, 9).unwrap();
    let unresolved = RoleReference::new(
        Some(actor_span),
        ReferenceLabel::ProForm,
        ReferenceResolution::Unresolved,
    )
    .unwrap();
    let actor = filler(subject, actor_span, None);
    let target = filler(object, object_span, None);
    let cases = [
        (
            predicate,
            Role::Subject(actor.clone()),
            Role::Object(target.clone()),
            Modality::Actual,
            true,
            None,
        ),
        (
            predicate,
            Role::Subject(filler(bystander, actor_span, None)),
            Role::Object(target.clone()),
            Modality::Actual,
            true,
            Some(Why::Subject),
        ),
        (
            predicate,
            Role::Subject(target.clone()),
            Role::Object(actor.clone()),
            Modality::Actual,
            true,
            Some(Why::Subject),
        ),
        (
            other_predicate,
            Role::Subject(actor.clone()),
            Role::Object(target.clone()),
            Modality::Actual,
            true,
            Some(Why::Predicate),
        ),
        (
            predicate,
            Role::Subject(CitedValue {
                value: Value::Literal("A".into()),
                citation: Citation::Span(actor_span),
                schema_role: None,
                reference: Some(unresolved),
            }),
            Role::Object(target.clone()),
            Modality::Actual,
            true,
            Some(Why::Subject),
        ),
        (
            predicate,
            Role::Subject(actor.clone()),
            Role::Object(target.clone()),
            Modality::Intended,
            true,
            Some(Why::Modality),
        ),
        (
            predicate,
            Role::Subject(actor),
            Role::Object(target),
            Modality::Actual,
            false,
            Some(Why::Attribution),
        ),
    ];
    let assertions = SpaceAssertionTable::for_generation(generation.identity, NAMESPACE, &keys);
    let mut stored = Vec::new();
    {
        let mut writer = VersionWriter::open(&write, row_scope).unwrap();
        let mut entities = write.open_table(ENTITIES_TABLE).unwrap();
        for entity in [subject, object, bystander] {
            let row = EntityMetadata::new_identity(
                entity,
                row_scope,
                brain_core::EntityType::PERSON_ID,
                NO_NAME_TAG,
            );
            EntityVersion::publish(&mut writer, RecordStamp::new(AT, 1, 0), &row).unwrap();
            entities.insert(entity.to_bytes(), &row).unwrap();
        }
        let mut memories = write.open_table(MEMORIES_TABLE).unwrap();
        for (offset, (sense, actor, target, modality, linked, expected)) in
            cases.into_iter().enumerate()
        {
            let lsn = Lsn(offset as u64 + 2);
            let memory = id(lsn.raw());
            let statement_id = StatementId::new();
            let mut row = MemoryMetadata::new_active(
                memory,
                NAMESPACE,
                space(),
                SessionId::NONE,
                memory.slot(),
                memory.version(),
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [1; 16],
                0.5,
                TEXT.len() as u32,
                AT,
            );
            row.encoded_at_lsn = lsn.raw();
            memories.insert(memory.to_be_bytes(), &row).unwrap();
            let stamp = RecordStamp::new(AT + lsn.raw(), lsn.raw(), 0);
            MemoryVersion::publish(&mut writer, stamp, &row).unwrap();
            let mut claim = Statement::new_root(
                statement_id,
                StatementKind::Event,
                SubjectRef::Entity(subject),
                predicate,
                StatementObject::Entity(object),
                brain_core::Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                1.0,
                EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                    memory,
                    SourceGroup::from_group_id(1),
                    1.0,
                    AT,
                    ExtractorId::from(0),
                )]),
                ExtractorId::from(0),
                AT,
                1,
            );
            claim.modality = ClaimModality::of(modality).unwrap();
            StatementVersion::publish(
                &write,
                &mut writer,
                stamp,
                metadata_from_statement(&claim, row_scope),
                &keys,
            )
            .unwrap();
            stored.push((
                memory,
                statement_id,
                lsn,
                assertion(sense, actor, target, modality),
                linked,
                expected,
            ));
        }
    }
    let first_source = stored[0].0;
    for (entity, spelling) in [(subject, "A"), (object, "B"), (bystander, "C")] {
        entity_mention_record(
            &write,
            &keys,
            entity,
            &MentionWrite::tenant_named(SessionId::NONE, first_source, AT, spelling),
        )
        .unwrap();
    }
    for (memory, statement, lsn, assertion, linked, _) in &stored {
        put_text_self_scoped(&write, Some(&keys), *memory, TEXT.as_bytes()).unwrap();
        let rows = assertion_rows(*memory, *lsn, assertion.clone());
        assertions.put(&write, &rows, None, *lsn).unwrap();
        if *linked {
            let posting = EventPostingTime::new(rows.rows().next().unwrap(), None).unwrap();
            AssertionProjection::Statement(*statement)
                .record(&write, *memory, posting, AT + lsn.raw())
                .unwrap();
        }
    }
    write.commit().unwrap();

    let txn = generation.db.read_txn().unwrap();
    let deadline = QueryDeadline::new(
        Instant::now() + Duration::from_secs(10),
        Arc::new(AtomicBool::new(false)),
    );
    let phase = RecordsPhaseSnapshot {
        txn: &txn,
        identity: generation.identity,
        namespace: NAMESPACE,
    };
    let pin = ScopedRead::open(
        &txn,
        row_scope,
        None,
        None,
        ReadAdmission::new(&keys, &|_, _| true, &|_| true)
            .with_evidence_limit(brain_core::INLINE_EVIDENCE_CAP),
    )
    .unwrap();
    let read = ResidentRecallRead::from_pin(
        &phase,
        &pin,
        RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, AT),
    )
    .unwrap();
    let intent = bind_cell_intent(
        scope,
        &ClaimCell::new(subject.to_bytes(), "brain:seals").unwrap(),
    )
    .unwrap();
    let tuple =
        RequiredTuple::of(intent.answer_requirements().branch(BranchId(0)).unwrap()).unwrap();
    let group = PremiseGroup {
        subject: Some(subject),
        object: Some(object),
        witness: None,
        unresolved: None,
    };
    let mut budget = WorkBudget::new(1000, 100_000, 16 << 20, deadline.clone()).unwrap();
    for (memory, statement, _, _, _, expected) in stored {
        let mut grant = ReadGrant::new(&mut budget).unwrap();
        let (source, _) = pin.required_source(memory, &mut grant).unwrap().unwrap();
        let candidate = pin
            .claim(IndexKey::Source(memory), statement, None, &mut grant)
            .unwrap();
        let brain_metadata::query_access::CursorItem::Claim(claim) = candidate else {
            panic!("fixture claim unavailable: {statement:?}");
        };
        drop(grant);
        let witness = Witness::reference(
            RelationOccurrence(0),
            VersionedRow {
                scope,
                kind: IdentityType::Claim,
                id: statement.to_bytes(),
                recorded_from: claim.id().recorded_from(),
            },
            VersionedRow {
                scope,
                kind: IdentityType::Memory,
                id: memory.to_be_bytes(),
                recorded_from: source.recorded_from(),
            },
        )
        .unwrap();
        let actual = verify(&read, tuple, &group, witness, &mut budget).unwrap();
        match expected {
            Some(reason) => assert_eq!(actual.unwrap_err(), reason),
            None => {
                let proof = actual.unwrap();
                assert_eq!(proof.subject(), subject);
                assert_eq!(proof.predicate(), predicate);
                assert_eq!(proof.role(), AnswerRole::Subject);
                assert_eq!(proof.assertion().memory_id(), memory);
                assert_eq!(proof.coordinate(), witness);
                let mut cut = WorkBudget::new(1000, 0, 16 << 20, deadline.clone()).unwrap();
                assert!(matches!(
                    verify(&read, tuple, &group, witness, &mut cut),
                    Err(PullError::Stopped(QueryStop::Work))
                ));
            }
        }
    }
    let premises = RequiredPremises::new(&read, &intent, &mut budget).unwrap();
    let stopped = refuse_required_rows(
        ReadDeclaration::new(premises.domain, Box::new([])),
        &mut budget,
        QueryStop::Deadline.into(),
    );
    assert!(matches!(
        premises.verdict(BranchId(0), &stopped, &mut budget),
        Some(RequiredPremiseVerdict::Uncertain(Why::Incomplete(_)))
    ));

    let bound = crate::plan::recall::BoundRecall::declared(intent, None);
    let binding =
        crate::executor::PageBinding::new(ReadDomain::scoped(scope, &pin), [1; 32], None, 1);
    let request = crate::executor::ResidentProofRequest::new(
        binding,
        crate::query::OperatorBudget::new(1000, 100_000, 16 << 20, 1000),
        crate::executor::coverage_assembly::PageCost::new(32, 32, 1 << 20),
        RequiredCoverage::Covered,
        crate::query::InterpretationId::new(1),
        crate::query::AnswerNegativeRule::InsufficientOnEmpty,
    );
    let result = read.execute_proof_recall::<()>(&bound, request, |_| Ok(binding), None);
    assert!(matches!(
        result.disposition(),
        crate::executor::ResidentProofDisposition::Premise(
            BranchId(0),
            crate::executor::ResidentProofPremise::Uncertain(_)
        )
    ));
}
