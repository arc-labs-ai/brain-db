use std::cell::Cell;
use std::sync::{atomic::AtomicBool, Arc};
use std::time::{Duration, Instant};

use brain_core::{
    Entity, EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    MemoryKind, Polarity, PredicateId, SessionId, SourceGroup, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason, TrustTier,
    WriterChannel,
};
use brain_index::RankedItemId;
use brain_metadata::entity::ops::{entity_put_named, fold_name, MERGE_REDIRECT_MAX_HOPS};
use brain_metadata::entity::subject_names::{
    index_subject_name, subject_name_tag, subject_name_tag_normalized,
};
use brain_metadata::registry::{keys::InMemorySpaceKeys, space_create};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{
    statement_create, statement_retract, SubjectPostingsMaintainer, SUBJECT_POSTINGS_TABLE,
};
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    entity_type_intern, DeclScope, InMemoryEntityKeys, MetadataDb, RowScope, StatementMaintainers,
    StatementWriteTransaction, TypeScope,
};
use brain_planner::executor::{
    QueryDeadline, QueryExecutionError, QueryInterrupted, ResidentSpaceRecordsError,
};
use redb::{ReadTransaction, WriteTransaction};

use super::{
    detect_subjects, SubjectCandidates, SubjectRanking, SubjectRecall, SubjectRecallLimits,
    MAX_NAME_WINDOW,
};

const NOW: u64 = 1_700_000_000_000_000_000;
const SCOPE: RowScope = RowScope {
    namespace_id: 1,
    space_id_bytes: [1; 16],
};

struct Fixture {
    db: MetadataDb,
    keys: Arc<InMemoryEntityKeys>,
    predicate: PredicateId,
    _dir: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_statement_maintainers(Arc::new(StatementMaintainers::new(
                vec![Arc::new(SubjectPostingsMaintainer)],
                Vec::new(),
                0,
            )));
        let mut keys = InMemoryEntityKeys::new([3; 32]);
        keys.admit_subject(FIXTURE_SUBJECT, [4; 32]);
        let txn = db.write_txn().unwrap();
        space_create(
            &txn,
            &InMemorySpaceKeys::new(),
            SCOPE.namespace_id,
            SCOPE.space_id_bytes,
            "subject-tests".into(),
            NOW,
            None,
        )
        .unwrap();
        let predicate =
            predicate_intern_or_get(&txn, DeclScope::base("test"), "activity", 0, NOW).unwrap();
        txn.commit().unwrap();
        Self {
            db,
            keys: Arc::new(keys),
            predicate,
            _dir: dir,
        }
    }

    fn put_entity(
        &self,
        txn: &WriteTransaction,
        name: &str,
        kind: EntityTypeId,
        slot: u64,
    ) -> EntityId {
        let id = EntityId::new();
        entity_put_named(
            txn,
            self.keys.as_ref(),
            SCOPE,
            &Entity::new_active(id, kind, name.into(), name.into(), NOW),
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::pack(SCOPE.namespace_id, slot, 0),
            NOW,
        )
        .unwrap();
        id
    }

    fn put_statement(
        &self,
        txn: &StatementWriteTransaction,
        entity: EntityId,
        slot: u64,
    ) -> StatementId {
        let memory = MemoryId::pack(SCOPE.namespace_id, slot, 0);
        let row = MemoryMetadata::new_active(
            memory,
            SCOPE.namespace(),
            SCOPE.space(),
            SessionId::DEFAULT,
            memory.slot(),
            memory.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(memory.to_be_bytes(), &row)
            .unwrap();
        memory_scope_index_put(
            txn,
            SCOPE.namespace_id,
            SCOPE.space_id_bytes,
            memory.to_be_bytes(),
        )
        .unwrap();
        let mut claim = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(entity),
            self.predicate,
            StatementObject::Value(StatementValue::Text(format!("activity {slot}"))),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[EvidenceEntry {
                memory_id: memory,
                source_group: SourceGroup::from_group_id(1),
                confidence_milli: 900,
                timestamp_unix_nanos: NOW,
                extractor_id: ExtractorId::default(),
            }]),
            ExtractorId::default(),
            NOW + slot,
            1,
        );
        claim.asserted_by = Some(FIXTURE_SUBJECT);
        statement_create(txn, SCOPE, SessionId::DEFAULT, &claim, NOW).unwrap()
    }

    fn detect(
        &self,
        snapshot: &ReadTransaction,
        cue: &str,
        limits: SubjectRecallLimits,
    ) -> SubjectCandidates {
        detect_subjects(
            snapshot,
            SCOPE,
            self.keys.as_ref(),
            "",
            cue,
            limits,
            &|| Ok(()),
        )
        .unwrap()
    }

    fn ranker(&self, candidates: SubjectCandidates, limits: SubjectRecallLimits) -> SubjectRecall {
        SubjectRecall::new(candidates, self.keys.clone(), limits)
    }
}

fn contains_statement(ranking: &SubjectRanking, statement: StatementId) -> bool {
    ranking
        .ranked()
        .iter()
        .any(|item| item.id == RankedItemId::Statement(statement))
}

#[test]
fn subject_recall_finds_statement_before_record_invalidation() {
    let fixture = Fixture::new();
    let txn = fixture.db.statement_write_txn().unwrap();
    let entity = fixture.put_entity(&txn, "Ana", EntityType::PERSON_ID, 1);
    let first = fixture.put_statement(&txn, entity, 1);
    let memory = MemoryId::pack(SCOPE.namespace_id, 1, 0);
    let mut claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Event,
        SubjectRef::Entity(entity),
        fixture.predicate,
        StatementObject::Value(StatementValue::Text("activity 1 again".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: memory,
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 900,
            timestamp_unix_nanos: NOW,
            extractor_id: ExtractorId::default(),
        }]),
        ExtractorId::default(),
        NOW + 1,
        1,
    );
    claim.asserted_by = Some(FIXTURE_SUBJECT);
    let second = statement_create(&txn, SCOPE, SessionId::DEFAULT, &claim, NOW).unwrap();
    assert_ne!(first, second);
    let invalidated_at = NOW + 20;
    txn.commit().unwrap();
    let (retracted, live) = if first.to_bytes() < second.to_bytes() {
        (first, second)
    } else {
        (second, first)
    };
    let txn = fixture.db.statement_write_txn().unwrap();
    statement_retract(&txn, retracted, TombstoneReason::Retract, invalidated_at).unwrap();
    txn.commit().unwrap();

    let snapshot = fixture.db.read_txn().unwrap();
    let cue = "Ana activity";
    let limits = SubjectRecallLimits::new(4, 4, 26, 2, 3).unwrap();
    let ranker = fixture.ranker(fixture.detect(&snapshot, cue, limits), limits);
    for (record_time, expected) in [
        (invalidated_at + 1, live),
        (invalidated_at, live),
        (invalidated_at - 1, retracted),
    ] {
        let ranking = ranker
            .rank(&snapshot, SCOPE, cue, record_time, 1, &|| Ok(()))
            .unwrap();
        let ids: Vec<_> = ranking.ranked().iter().map(|item| item.id).collect();
        assert_eq!(
            ids,
            [RankedItemId::Statement(expected)],
            "record time {record_time}"
        );
    }
}

#[test]
fn subject_recall_work_is_bounded() {
    let limits = SubjectRecallLimits::new(4, 4, 26, 2, 3).unwrap();
    let capacity = 4 * limits.max_subjects();
    let cue = "alpha beta Gamma Delta";
    let mut baseline = None;
    for (unrelated, type_count) in [(10, 6), (10_000, 40)] {
        let fixture = Fixture::new();
        let txn = fixture.db.statement_write_txn().unwrap();
        let types: Vec<_> = (0..type_count)
            .map(|kind| {
                entity_type_intern(
                    &txn,
                    TypeScope::space(SCOPE.namespace_id, SCOPE.space_id_bytes),
                    &format!("FixtureType{kind}"),
                    Vec::new(),
                    NOW,
                )
                .unwrap()
            })
            .collect();
        for slot in 100..100 + unrelated {
            let entity = fixture.put_entity(
                &txn,
                &format!("unrelated{slot}"),
                types[slot as usize % types.len()],
                slot,
            );
            fixture.put_statement(&txn, entity, slot);
        }
        for slot in 1..=capacity as u64 + 1 {
            let entity = fixture.put_entity(
                &txn,
                &format!("candidate{slot}"),
                EntityType::PERSON_ID,
                slot,
            );
            for alias in ["alpha", "beta"] {
                index_subject_name(&txn, fixture.keys.as_ref(), SCOPE, entity, alias).unwrap();
            }
        }
        let delta = fixture.put_entity(&txn, "Delta", EntityType::PERSON_ID, 50);
        let delta_statement = fixture.put_statement(&txn, delta, 50);
        fixture.put_statement(&txn, delta, 51);
        let gamma = fixture.put_entity(&txn, "Gamma", EntityType::PERSON_ID, 52);
        let gamma_statement = fixture.put_statement(&txn, gamma, 52);
        txn.commit().unwrap();

        let snapshot = fixture.db.read_txn().unwrap();
        let explicit = detect_subjects(
            &snapshot,
            SCOPE,
            fixture.keys.as_ref(),
            "alpha",
            "",
            limits,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(explicit.work().windows(), 1);
        assert_eq!(explicit.work().name_entries(), capacity as u64);

        let detected = fixture.detect(&snapshot, cue, limits);
        let detection = detected.work();
        let ranker = fixture.ranker(detected, limits);
        let checks = Cell::new(0);
        let ranking = ranker
            .rank(&snapshot, SCOPE, cue, u64::MAX, 3, &|| {
                checks.set(checks.get() + 1);
                Ok(())
            })
            .unwrap();
        assert!(contains_statement(&ranking, delta_statement));
        assert!(contains_statement(&ranking, gamma_statement));
        let work = ranking.work();
        assert_eq!(work.windows(), detection.windows());
        assert_eq!(work.name_entries(), detection.name_entries());
        let windows = SubjectRecallLimits::windows(cue.split_whitespace().count()) as u64;
        let entry_budget = (limits.max_name_probes()
            - SubjectRecallLimits::windows(limits.max_cue_tokens()))
            as u64;
        assert!(work.windows() <= windows);
        assert!(
            work.name_entries() <= entry_budget + work.windows(),
            "{work:?}"
        );
        assert!(work.windows() + work.name_entries() <= limits.max_name_probes() as u64 + windows);
        assert!(work.entity_reads() <= capacity as u64 * (1 + MERGE_REDIRECT_MAX_HOPS) as u64);
        assert!(work.cursors() <= capacity as u64);
        for count in [work.postings(), work.scored(), work.rendered_entities()] {
            assert!(count <= limits.request_window() as u64);
        }
        let observed = (work, checks.get());
        if let Some(expected) = baseline {
            assert_eq!(observed, expected, "work grew with unrelated rows or types");
        }
        baseline = Some(observed);

        let expired = QueryDeadline::new(Instant::now(), Arc::new(AtomicBool::new(false)));
        let cancelled = QueryDeadline::new(
            Instant::now() + Duration::from_secs(60),
            Arc::new(AtomicBool::new(true)),
        );
        for (deadline, expected) in [
            (expired, QueryInterrupted::Deadline),
            (cancelled, QueryInterrupted::Cancelled),
        ] {
            let check = || deadline.check().map_err(Into::into);
            assert!(matches!(
                detect_subjects(&snapshot, SCOPE, fixture.keys.as_ref(), "", cue, limits, &check),
                Err(QueryExecutionError::Interrupted(cause)) if cause == expected
            ));
            assert!(matches!(
                ranker.rank(&snapshot, SCOPE, cue, u64::MAX, 3, &check),
                Err(QueryExecutionError::Interrupted(cause)) if cause == expected
            ));
        }

        let txn = fixture.db.write_txn().unwrap();
        txn.open_table(SUBJECT_POSTINGS_TABLE)
            .unwrap()
            .insert(
                (
                    SCOPE.namespace_id,
                    SCOPE.space_id_bytes,
                    delta.to_bytes(),
                    NOW + 53,
                    gamma_statement.to_bytes(),
                ),
                MemoryId::pack(SCOPE.namespace_id, 52, 0).to_be_bytes(),
            )
            .unwrap();
        txn.commit().unwrap();
        let snapshot = fixture.db.read_txn().unwrap();
        assert!(matches!(
            ranker.rank(&snapshot, SCOPE, cue, u64::MAX, 3, &|| Ok(())),
            Err(QueryExecutionError::Records(ResidentSpaceRecordsError::SearchIndex(message)))
                if message == "subject posting statement coordinates disagree"
        ));
    }
}

#[test]
fn subject_name_last_in_a_32_token_cue_is_detected() {
    let fixture = Fixture::new();
    let limits = SubjectRecallLimits::default();
    let txn = fixture.db.write_txn().unwrap();
    let last = fixture.put_entity(&txn, "Delta", EntityType::PERSON_ID, 1);
    txn.commit().unwrap();
    let cue = (0..31)
        .map(|i| format!("token{i}"))
        .chain(["Delta".to_owned()])
        .collect::<Vec<_>>()
        .join(" ");
    let snapshot = fixture.db.read_txn().unwrap();
    let found = fixture.detect(&snapshot, &cue, limits);
    assert_eq!(found.entities().collect::<Vec<_>>(), [last]);
    assert_eq!(found.work().windows(), 122);
    assert_eq!(
        found.work().windows() as usize,
        SubjectRecallLimits::windows(32)
    );

    let cue = "The   A  E\u{301}lan   Group";
    let tokens = ["The", "A", "E\u{301}lan", "Group"];
    let folded = fold_name(cue);
    let folded_tokens: Vec<_> = folded.split_whitespace().collect();
    for len in 1..=MAX_NAME_WINDOW {
        for start in 0..=tokens.len() - len {
            let range = start..start + len;
            let original = tokens[range.clone()].join("  ");
            let window = folded_tokens[range].join(" ");
            assert_eq!(
                subject_name_tag_normalized(fixture.keys.as_ref(), &window).unwrap(),
                subject_name_tag(fixture.keys.as_ref(), &original).unwrap(),
                "{original:?}"
            );
            let isolated = Fixture::new();
            let txn = isolated.db.write_txn().unwrap();
            let entity = isolated.put_entity(&txn, &original, EntityType::PERSON_ID, 1);
            txn.commit().unwrap();
            let snapshot = isolated.db.read_txn().unwrap();
            assert!(
                isolated
                    .detect(&snapshot, cue, limits)
                    .entities()
                    .any(|id| id == entity),
                "{original:?} was missed in {cue:?}"
            );
        }
    }

    let fixture = Fixture::new();
    let txn = fixture.db.statement_write_txn().unwrap();
    let capacity = 4 * limits.max_subjects();
    let mut tokens = Vec::new();
    for i in 0..capacity + 2 {
        let name = format!("person{i}");
        let slot = i as u64 + 1;
        let entity = fixture.put_entity(&txn, &name, EntityType::PERSON_ID, slot);
        fixture.put_statement(&txn, entity, slot);
        tokens.push(name);
    }
    let last_slot = tokens.len() as u64 + 1;
    let last = fixture.put_entity(&txn, "Delta", EntityType::PERSON_ID, last_slot);
    let statement = fixture.put_statement(&txn, last, last_slot);
    txn.commit().unwrap();
    tokens.push("Delta".to_owned());
    let cue = tokens.join(" ");
    let snapshot = fixture.db.read_txn().unwrap();
    let found = fixture.detect(&snapshot, &cue, limits);
    assert_eq!(found.len(), capacity);
    assert!(found.entities().any(|id| id == last));
    let ranking = fixture
        .ranker(found, limits)
        .rank(&snapshot, SCOPE, &cue, u64::MAX, capacity, &|| Ok(()))
        .unwrap();
    assert!(contains_statement(&ranking, statement));
}

#[test]
fn subject_name_with_leading_determiner_window_is_detected() {
    let fixture = Fixture::new();
    let limits = SubjectRecallLimits::default();
    let txn = fixture.db.statement_write_txn().unwrap();
    let entity = fixture.put_entity(&txn, "The A Team", EntityType::PERSON_ID, 1);
    let statement = fixture.put_statement(&txn, entity, 1);
    txn.commit().unwrap();

    let cue = "The A Team shipped the release";
    let snapshot = fixture.db.read_txn().unwrap();
    let found = fixture.detect(&snapshot, cue, limits);
    let ranking = fixture
        .ranker(found, limits)
        .rank(&snapshot, SCOPE, cue, u64::MAX, 1, &|| Ok(()))
        .unwrap();
    assert!(contains_statement(&ranking, statement));
}

#[test]
fn ambiguous_singleton_cannot_starve_the_last_window() {
    let fixture = Fixture::new();
    let limits = SubjectRecallLimits::new(4, 4, 26, 64, 128).unwrap();
    let txn = fixture.db.statement_write_txn().unwrap();
    for slot in 1..=16 {
        let entity = fixture.put_entity(
            &txn,
            &format!("candidate{slot}"),
            EntityType::PERSON_ID,
            slot,
        );
        index_subject_name(&txn, fixture.keys.as_ref(), SCOPE, entity, "alpha").unwrap();
    }
    let delta = fixture.put_entity(&txn, "Delta", EntityType::PERSON_ID, 17);
    let statement = fixture.put_statement(&txn, delta, 17);
    txn.commit().unwrap();

    let cue = "alpha beta gamma Delta";
    let snapshot = fixture.db.read_txn().unwrap();
    let found = fixture.detect(&snapshot, cue, limits);
    assert_eq!(found.work().windows(), 10);
    assert_eq!(found.work().name_entries(), 17);
    let ranking = fixture
        .ranker(found, limits)
        .rank(&snapshot, SCOPE, cue, u64::MAX, 1, &|| Ok(()))
        .unwrap();
    assert!(contains_statement(&ranking, statement));
}
