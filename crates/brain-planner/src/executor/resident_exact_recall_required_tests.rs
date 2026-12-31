use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, MemoryKind, NamespaceId,
    Polarity, SessionId, SourceGroup, Statement, StatementId, StatementKind, SubjectRef, TrustTier,
    WriterChannel,
};
use brain_metadata::query_access::{ClaimEnd, IndexKey};
use brain_metadata::schema::predicate::{predicate_intern, ObjectConstraint};
use brain_metadata::tables::entity::{EntityMetadata, EntityVersion, ENTITIES_TABLE};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, NO_NAME_TAG};
use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
use brain_metadata::{
    knowledge_space, DeclScope, MetadataDb, RecordStamp, RowScope, VersionDisposition,
    VersionWriter,
};
use brain_storage::{NamespaceUuid, SpaceIdentity};

use crate::executor::{QueryDeadline, RecallReadPolicy};
use crate::plan::recall::{bind_cell, RequiredProjection};
use crate::query::{
    BranchFrontier, ClaimCell, EvidenceProjection, Field, Projection, QueryScope, ReadStatus,
    RelationOccurrence, RowShape, SeekEnd, SeekObservation, Var,
};

use super::*;

const ID: Var = Var(1);
const ENDPOINT: Var = Var(2);
const PREDICATE: Var = Var(3);

struct Fixture {
    db: MetadataDb,
    scope: QueryScope,
    row_scope: RowScope,
    subject: EntityId,
    alias: EntityId,
    predicate: PredicateId,
    matching: Vec<StatementId>,
    evidence: [MemoryId; 2],
    _dir: tempfile::TempDir,
}

impl Fixture {
    fn new(matches: usize, other: usize) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let space = knowledge_space(NamespaceId::SYSTEM.raw()).into();
        let row_scope = RowScope::new(NamespaceId::SYSTEM, space);
        let scope = QueryScope::from_authorized(
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap(),
        );
        let subject = EntityId::new();
        let alias = EntityId::new();
        let unrelated = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        let predicate = predicate_intern(
            &wtxn,
            DeclScope::base("brain"),
            "measure",
            None,
            ObjectConstraint::ANY,
            1,
            "",
            false,
            1,
        )
        .unwrap();
        let other_predicate = predicate_intern(
            &wtxn,
            DeclScope::base("brain"),
            "sequence",
            None,
            ObjectConstraint::ANY,
            1,
            "",
            false,
            1,
        )
        .unwrap();
        let keys = fixture_entity_keys();
        let evidence = [MemoryId::pack(0, 1, 1), MemoryId::pack(0, 2, 1)];
        let mut matching = Vec::new();
        {
            let mut entities = wtxn.open_table(ENTITIES_TABLE).unwrap();
            let mut versions = VersionWriter::open(&wtxn, row_scope).unwrap();
            let initial = RecordStamp::new(1, 1, 0);
            let corrected = RecordStamp::new(2, 2, 0);
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            for id in evidence {
                let row = MemoryMetadata::new_active(
                    id,
                    row_scope.namespace(),
                    space,
                    SessionId::NONE,
                    id.slot(),
                    id.version(),
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [1; 16],
                    0.5,
                    12,
                    1,
                );
                memories.insert(id.to_be_bytes(), &row).unwrap();
                MemoryVersion::publish(&mut versions, initial, &row).unwrap();
            }

            for entity in [subject, alias, unrelated] {
                let row = EntityMetadata::new_identity(
                    entity,
                    row_scope,
                    EntityType::PERSON_ID,
                    NO_NAME_TAG,
                );
                EntityVersion::publish(&mut versions, initial, &row).unwrap();
                entities.insert(entity.to_bytes(), &row).unwrap();
            }
            for position in 0..(matches + other) {
                let (entity, predicate) = if position < matches {
                    (alias, predicate)
                } else if position.is_multiple_of(2) {
                    (alias, other_predicate)
                } else {
                    (unrelated, predicate)
                };
                let id = StatementId::new();
                let value = match position % 4 {
                    0 => StatementValue::Integer(position as i64),
                    1 => StatementValue::Text("μ".into()),
                    2 => StatementValue::Bool(true),
                    _ => StatementValue::Blob(vec![]),
                };
                let claim = Statement::new_root(
                    id,
                    StatementKind::Attribute,
                    SubjectRef::Entity(entity),
                    predicate,
                    StatementObject::Value(value),
                    Polarity::Affirmed,
                    TrustTier::Asserted,
                    WriterChannel::first_party(1),
                    1.0,
                    EvidenceRef::inline_from_slice(&evidence.map(|id| {
                        EvidenceEntry::from_parts(
                            id,
                            SourceGroup::from_group_id(1),
                            1.0,
                            1,
                            ExtractorId::from(0),
                        )
                    })),
                    ExtractorId::from(0),
                    1,
                    1,
                );
                StatementVersion::publish(
                    &wtxn,
                    &mut versions,
                    initial,
                    metadata_from_statement(&claim, row_scope),
                    &keys,
                )
                .unwrap();
                if position < matches {
                    matching.push(id);
                }
            }
            let mut row =
                EntityMetadata::new_identity(alias, row_scope, EntityType::PERSON_ID, NO_NAME_TAG);
            row.merged_into_bytes = Some(subject.to_bytes());
            EntityVersion::publish(&mut versions, corrected, &row).unwrap();
            versions
                .put_changed(
                    corrected,
                    VersionRow::EntityRedirect(alias),
                    ValidityInterval::open_from(None),
                    VersionDisposition::Superseded {
                        by: VersionRow::Entity(subject),
                    },
                    &[],
                )
                .unwrap();
            entities.insert(alias.to_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();
        Self {
            db,
            scope,
            row_scope,
            subject,
            alias,
            predicate,
            matching,
            evidence,
            _dir: dir,
        }
    }

    fn access_plan(&self, predicate: PredicateId) -> (RequiredIntent, ReadSource) {
        let source = ReadSource::new(
            "qualified claims",
            RelationOccurrence(1),
            RowShape::new(vec![
                Field::required(ID, ScalarType::Identity(IdentityType::Claim)),
                Field::required(ENDPOINT, ScalarType::Identity(IdentityType::Entity)),
                Field::required(PREDICATE, ScalarType::Unsigned),
            ])
            .unwrap(),
            [ENDPOINT, PREDICATE]
                .into_iter()
                .map(|var| SortKey {
                    var,
                    direction: SortDirection::Ascending,
                    nulls: NullOrder::Last,
                })
                .collect(),
        )
        .unwrap();
        let leaf = RowPlan::new(
            self.scope,
            RowOperator::Seek {
                source: source.clone(),
                constraint: SeekConstraint::Prefix(Box::new([
                    (ENDPOINT, entity_value(self.alias)),
                    (PREDICATE, Scalar::Unsigned(u64::from(predicate.raw()))),
                ])),
            },
            vec![],
        )
        .unwrap();
        (
            RequiredIntent::one(RequiredProjection::Claims, project_id(self.scope, leaf)).unwrap(),
            source,
        )
    }

    fn cell(&self, subject: EntityId, predicate: &str) -> RowPlan {
        bind_cell(
            self.scope,
            &ClaimCell::new(subject.to_bytes(), predicate).unwrap(),
        )
        .unwrap()
    }
}

fn project_id(scope: QueryScope, input: RowPlan) -> RowPlan {
    RowPlan::new(
        scope,
        RowOperator::Project(Projection {
            values: Box::new([ID]),
            premise: Box::new([]),
            evidence: EvidenceProjection::All,
        }),
        vec![input],
    )
    .unwrap()
}

fn deadline() -> QueryDeadline {
    QueryDeadline::new(
        Instant::now() + Duration::from_secs(60),
        Arc::new(AtomicBool::new(false)),
    )
}

fn raw_endpoint(
    candidate: ScopedCandidate<'_>,
    row: &mut ScopedProjection<'_, '_>,
    _: &mut WorkBudget,
) -> Result<bool, PullError> {
    let AdmittedRow::Claim(claim) = candidate.row() else {
        return Err(QueryFault::SourceContract.into());
    };
    let VersionRow::Statement(id) = claim.id().row() else {
        return Err(QueryFault::InvalidVersion.into());
    };
    row.push(&Scalar::Identity(IdentityType::Claim, id.to_bytes()))?;
    row.push(&entity_value(claim.subject().as_entity().unwrap()))?;
    row.push(&Scalar::Unsigned(u64::from(claim.row().predicate_id)))?;
    Ok(true)
}

fn consume_id(ids: &mut Vec<[u8; 16]>, row: PulledRow) -> Result<RowConsumption, ReadFailure> {
    let Some(Scalar::Identity(IdentityType::Claim, id)) = row.row().value(ID) else {
        return Err(QueryFault::SourceContract.into());
    };
    ids.push(*id);
    Ok(RowConsumption::Continue)
}

#[test]
fn qualified_seeks_visit_only_the_enrolled_ranges_and_rechecks() {
    for (matching, other, predicate_present) in [
        (0, 0, true),
        (0, 17, true),
        (1, 19, true),
        (3, 13, true),
        (9, 3, true),
        (6, 8, false),
    ] {
        let fixture = Fixture::new(matching, other);
        let txn = fixture.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let deadline = deadline();
        let policy = RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2);
        let resident = ResidentRecallRead::open(&txn, fixture.row_scope, policy).unwrap();
        let read = resident.scoped();
        let counts = PrefixReader::for_scoped(read).unwrap();
        let mut catalog = RowAccessCatalog::new(
            fixture.scope,
            fixture.row_scope,
            counts.pin().publication(),
            Some(&counts),
        )
        .unwrap();
        let predicate = if predicate_present {
            fixture.predicate
        } else {
            PredicateId::from(u32::MAX)
        };
        let (intent, source) = fixture.access_plan(predicate);
        catalog
            .enroll(
                source,
                RowAccessKey::RawEndpoint {
                    end: ClaimEnd::Subject,
                    entity: ENDPOINT,
                    predicate: Some(PREDICATE),
                },
            )
            .unwrap();
        let observations = RefCell::new(Vec::<SeekObservation>::new());
        let observe = |observation| observations.borrow_mut().push(observation);
        let mut ids = Vec::new();
        let expected = if predicate_present { matching } else { 0 };
        let mut budget = WorkBudget::new(expected, 4096, 1 << 20, deadline.clone()).unwrap();
        let outcome = resident.execute_required_read(
            &intent,
            &catalog,
            RequiredCoverage::Covered,
            &mut budget,
            |_| {
                Ok(ScopedRowSource::checked(
                    fixture.scope,
                    read,
                    &catalog,
                    raw_endpoint,
                    &observe,
                )?)
            },
            |_, row, budget| {
                let mut actual = Vec::new();
                assert!(!row.visit_witnesses(budget, |witness| {
                    actual.push(MemoryId::from_be_bytes(witness.source().unwrap().id));
                }));
                actual.sort_unstable_by_key(|id| id.to_be_bytes());
                assert_eq!(actual, fixture.evidence);
                consume_id(&mut ids, row)
            },
        );
        assert!(
            matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
            "{:?}",
            outcome.status()
        );
        ids.sort_unstable();
        let mut expected_ids: Vec<_> = fixture
            .matching
            .iter()
            .take(expected)
            .map(|id| id.to_bytes())
            .collect();
        expected_ids.sort_unstable();
        assert_eq!(ids, expected_ids);
        let observations = observations.borrow();
        assert_eq!(observations.len(), 1);
        let seek = observations[0];
        assert_eq!(
            (seek.seeks, seek.visits, seek.admitted, seek.witnesses),
            (1, expected, expected, expected * 2)
        );
        assert_eq!(seek.end, SeekEnd::Exhausted);
    }
}

#[test]
fn redirect_fallback_matches_covering_scan() {
    for (matching, other) in [(0, 0), (1, 0), (3, 2), (8, 21), (0, 13), (1, 34)] {
        let fixture = Fixture::new(matching, other);
        let txn = fixture.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let deadline = deadline();
        for (cutoff, subject) in [
            (Some(1), fixture.alias),
            (None, fixture.subject),
            (None, fixture.alias),
        ] {
            let policy = RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2)
                .with_record_as_of(cutoff);
            let resident = ResidentRecallRead::open(&txn, fixture.row_scope, policy).unwrap();
            let intent = RequiredIntent::one(
                RequiredProjection::Claims,
                fixture.cell(subject, "brain:measure"),
            )
            .unwrap();
            let mut budget =
                WorkBudget::new(matching + other, 4096, 1 << 20, deadline.clone()).unwrap();
            let mut ids = Vec::new();
            let outcome = resident.execute_required_claims(
                &intent,
                RequiredCoverage::Covered,
                &mut budget,
                |_, row, _| consume_id(&mut ids, row),
            );
            assert!(
                matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
                "{:?}",
                outcome.status()
            );
            let expected = if cutoff.is_none() && subject == fixture.alias {
                0
            } else {
                matching
            };
            assert_eq!(ids.len(), expected);
            assert!(ids
                .iter()
                .all(|id| fixture.matching.contains(&StatementId::from_bytes(*id))));
        }
    }
}

#[test]
fn required_claims_do_not_depend_on_ranked_candidates() {
    let fixture = Fixture::new(2, 3);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    for (graph, coverage, rows) in [
        (false, RequiredCoverage::Covered, 5),
        (true, RequiredCoverage::Covered, 5),
        (false, RequiredCoverage::Unsettled, 5),
        (true, RequiredCoverage::PendingOverlay, 5),
        (false, RequiredCoverage::Uncovered, 5),
        (false, RequiredCoverage::Covered, 4),
    ] {
        let policy =
            RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2).with_graph(graph);
        let resident = ResidentRecallRead::open(&txn, fixture.row_scope, policy).unwrap();
        let intent = RequiredIntent::one(
            RequiredProjection::Claims,
            fixture.cell(fixture.subject, "brain:measure"),
        )
        .unwrap();
        let mut budget = WorkBudget::new(rows, 4096, 1 << 20, deadline.clone()).unwrap();
        let mut branches = Vec::new();
        let outcome =
            resident.execute_required_claims(&intent, coverage, &mut budget, |branch, _, _| {
                branches.push(branch);
                Ok(RowConsumption::Continue)
            });
        if coverage == RequiredCoverage::Covered && rows == 5 {
            assert!(
                matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
                "{:?}",
                outcome.status()
            );
            assert_eq!(branches, [BranchId(0), BranchId(0)]);
        } else {
            assert!(
                matches!(outcome.status(), ReadStatus::Incomplete(_)),
                "{:?}",
                outcome.status()
            );
            assert!(outcome.outstanding().is_some());
            if coverage != RequiredCoverage::Covered {
                assert!(branches.is_empty());
            }
        }
    }
}

#[test]
fn an_unopened_alternative_prevents_exact_completion() {
    let fixture = Fixture::new(1, 0);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    let policy = RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2);
    let resident = ResidentRecallRead::open(&txn, fixture.row_scope, policy).unwrap();
    let unsupported = || {
        project_id(
            fixture.scope,
            RowPlan::new(
                fixture.scope,
                RowOperator::Scan(
                    ReadSource::new(
                        "uncovered relation",
                        RelationOccurrence(3),
                        RowShape::new(vec![Field::required(
                            ID,
                            ScalarType::Identity(IdentityType::Claim),
                        )])
                        .unwrap(),
                        vec![],
                    )
                    .unwrap(),
                ),
                vec![],
            )
            .unwrap(),
        )
    };
    for stop_at in 0..6 {
        let alternatives = (0..6)
            .map(|branch| {
                if branch == stop_at {
                    unsupported()
                } else {
                    fixture.cell(fixture.subject, "brain:measure")
                }
            })
            .collect();
        let intent = RequiredIntent::new(RequiredProjection::Claims, alternatives).unwrap();
        let mut budget = WorkBudget::new(6, 8192, 1 << 20, deadline.clone()).unwrap();
        let mut branches = Vec::new();
        let outcome = resident.execute_required_claims(
            &intent,
            RequiredCoverage::Covered,
            &mut budget,
            |branch, _, _| {
                branches.push(branch);
                Ok(RowConsumption::Continue)
            },
        );
        assert!(matches!(
            outcome.status(),
            ReadStatus::Incomplete(IncompleteCause::UncoveredDomain)
        ));
        assert_eq!(branches.len(), stop_at);
        assert_eq!(outcome.exhausted_branches().len(), stop_at);
        let (frontier, later) = outcome.outstanding().unwrap();
        assert_eq!(frontier, BranchFrontier::Unopened);
        assert_eq!(later[0].id(), BranchId(stop_at as u32));
        assert_eq!(later.len(), 6 - stop_at);
    }
}

fn chain(fixture: &Fixture, length: usize, reverse: bool) -> (EntityId, Vec<StatementId>) {
    let keys = fixture_entity_keys();
    let wtxn = fixture.db.write_txn().unwrap();
    let mut ids = Vec::new();
    let mut from = fixture.alias;
    let mut target = fixture.subject;
    {
        let mut entities = wtxn.open_table(ENTITIES_TABLE).unwrap();
        let mut versions = VersionWriter::open(&wtxn, fixture.row_scope).unwrap();
        for hop in 0..length {
            target = EntityId::new();
            let stamp = RecordStamp::new(3 + hop as u64, 3 + hop as u64, 0);
            let row = EntityMetadata::new_identity(
                target,
                fixture.row_scope,
                EntityType::PERSON_ID,
                NO_NAME_TAG,
            );
            EntityVersion::publish(&mut versions, stamp, &row).unwrap();
            entities.insert(target.to_bytes(), &row).unwrap();
            let (subject, object) = if reverse {
                (target, from)
            } else {
                (from, target)
            };
            let id = StatementId::new();
            let mut claim = Statement::new_root(
                id,
                StatementKind::Attribute,
                SubjectRef::Entity(subject),
                fixture.predicate,
                StatementObject::Entity(object),
                Polarity::Affirmed,
                TrustTier::Asserted,
                WriterChannel::first_party(1),
                1.0,
                EvidenceRef::default(),
                ExtractorId::from(0),
                1,
                1,
            );
            claim.event_at_unix_nanos = Some(hop as u64 + 1);
            StatementVersion::publish(
                &wtxn,
                &mut versions,
                stamp,
                metadata_from_statement(&claim, fixture.row_scope),
                &keys,
            )
            .unwrap();
            ids.push(id);
            from = target;
        }
    }
    wtxn.commit().unwrap();
    (target, ids)
}

fn chain_plan(fixture: &Fixture, length: usize, reverse: bool, empty: bool) -> RowPlan {
    use crate::plan::recall::{DeclaredHop, DeclaredOccurrence};
    use crate::query::{OccurrenceTimePredicate, PathSemantics, TimeForm, TimeRange};

    let mut answer = Var(0);
    let mut hops = Vec::new();
    for hop in 0..length {
        let occurrence = RelationOccurrence(hop as u32 + 1);
        let [id, subject, object, predicate, label, text, event] =
            std::array::from_fn(|position| Var((hop * 7 + position + 1) as u32));
        let kind = ScalarType::Identity(IdentityType::Entity);
        let source = ReadSource::new(
            "claims",
            occurrence,
            RowShape::new(vec![
                Field::required(id, ScalarType::Identity(IdentityType::Claim)),
                Field::required(subject, kind),
                Field::optional(object, kind),
                Field::required(predicate, ScalarType::Unsigned),
                Field::required(label, ScalarType::Text),
                Field::optional(text, ScalarType::Text),
                Field::time(event, occurrence, TimeAxis::Event, TimeForm::Point),
            ])
            .unwrap(),
            vec![],
        )
        .unwrap();
        let leaf = RowPlan::new(fixture.scope, RowOperator::Scan(source), vec![]).unwrap();
        let (entry, exit) = if reverse {
            (object, subject)
        } else {
            (subject, object)
        };
        let event_start = if empty {
            length as u64 + 1
        } else {
            hop as u64 + 1
        };
        let when = OccurrenceTimePredicate::new(
            occurrence,
            TimeRange::new(TimeAxis::Event, Some(event_start), Some(event_start + 1)).unwrap(),
            TimeForm::Point,
        )
        .unwrap();
        let mut source = DeclaredOccurrence::new(leaf)
            .unwrap()
            .bind(predicate, Scalar::Unsigned(fixture.predicate.raw().into()))
            .unwrap()
            .time(event, when)
            .unwrap();
        if hop == 0 {
            source = source.bind(entry, entity_value(fixture.subject)).unwrap();
        }
        hops.push(source.orient(entry, exit).unwrap());
        answer = exit;
    }
    let mut hops = hops.into_iter();
    DeclaredHop::path(
        hops.next().unwrap(),
        hops,
        PathSemantics::Simple,
        vec![answer],
    )
    .unwrap()
}

#[test]
fn required_recall_executes_the_bound_root_before_discovery() {
    use crate::plan::recall::{
        EventDistinctProjection, EventOperand, EventOperation, EventOperator, SetIntent,
        SetProjection,
    };

    for (length, reverse, empty) in [
        (1, false, false),
        (2, true, false),
        (3, false, false),
        (3, true, true),
        (4, false, false),
        (4, true, false),
    ] {
        let fixture = Fixture::new(0, length);
        let (target, expected) = chain(&fixture, length, reverse);
        let txn = fixture.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let deadline = deadline();
        let read = ResidentRecallRead::open(
            &txn,
            fixture.row_scope,
            RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
        )
        .unwrap();
        let path = || chain_plan(&fixture, length, reverse, empty);
        let answer = path().contract().shape().fields()[0].var();
        let uncovered = || {
            let shape = path().contract().shape().as_ref().clone();
            let source =
                ReadSource::new("uncovered relation", RelationOccurrence(0), shape, vec![])
                    .unwrap();
            let scan = RowPlan::new(fixture.scope, RowOperator::Scan(source), vec![]).unwrap();
            RowPlan::new(
                fixture.scope,
                RowOperator::Project(Projection {
                    values: Box::new([answer]),
                    premise: Box::new([]),
                    evidence: EvidenceProjection::All,
                }),
                vec![scan],
            )
            .unwrap()
        };
        for stopped in [false, true] {
            let mut branches = vec![path()];
            if stopped {
                branches.push(uncovered());
            }
            let bound = BoundRecall::declared(
                RequiredIntent::new(RequiredProjection::Path, branches).unwrap(),
                None,
            );
            let mut budget =
                WorkBudget::new(length * length * 8, 131_072, 1 << 22, deadline.clone()).unwrap();
            let mut observed = Vec::new();
            let outcome = read.execute_bound_recall(
                fixture.scope,
                &bound,
                RequiredCoverage::Covered,
                &mut budget,
                |_, row, budget| {
                    assert_eq!(row.row().value(answer), Some(&entity_value(target)));
                    row.visit_required_proof(budget, |witness, _| {
                        observed.push(StatementId::from_bytes(witness.row().id));
                        Ok(())
                    })?;
                    Ok(RowConsumption::Continue)
                },
            );
            if stopped {
                assert!(matches!(
                    outcome.status(),
                    ReadStatus::Incomplete(IncompleteCause::UncoveredDomain)
                ));
                assert_eq!(outcome.outstanding().unwrap().1[0].id(), BranchId(1));
            } else {
                assert!(
                    matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
                    "{:?}",
                    outcome.status()
                );
            }
            if empty {
                assert!(observed.is_empty());
            } else {
                assert_eq!(observed, expected);
            }
        }
    }

    for (matches, noise, cutoff, grant_rows) in [
        (0, 0, None, 0),
        (0, 8, None, 8),
        (1, 0, Some(1), 1),
        (3, 9, None, 12),
        (7, 2, Some(1), 9),
        (2, 4, None, 5),
    ] {
        let fixture = Fixture::new(matches, noise);
        let txn = fixture.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let deadline = deadline();
        let read = ResidentRecallRead::open(
            &txn,
            fixture.row_scope,
            RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2)
                .with_record_as_of(cutoff),
        )
        .unwrap();
        let subject = if cutoff.is_some() {
            fixture.alias
        } else {
            fixture.subject
        };
        let make_budget =
            || WorkBudget::new(grant_rows, 131_072, 1 << 22, deadline.clone()).unwrap();

        let mut budget = make_budget();
        let intent = RequiredIntent::one(
            RequiredProjection::Claims,
            fixture.cell(subject, "brain:measure"),
        )
        .unwrap();
        let bound = BoundRecall::declared(intent, cutoff);
        let mut ids = Vec::new();
        let outcome = read.execute_bound_recall(
            fixture.scope,
            &bound,
            RequiredCoverage::Covered,
            &mut budget,
            |_, row, _| consume_id(&mut ids, row),
        );
        if grant_rows == matches + noise {
            let ReadStatus::ExhaustedExact(certificate) = outcome.status() else {
                panic!("{:?}", outcome.status());
            };
            assert_eq!(certificate.exhausted_rows(), matches as u64);
            assert_eq!(ids.len(), matches);
        } else {
            assert!(matches!(outcome.status(), ReadStatus::Incomplete(_)));
            assert!(outcome.outstanding().is_some());
        }

        let count = Var(100);
        let readings = (1..=2)
            .map(|id| {
                let (_, inputs) = fixture.cell(subject, "brain:measure").into_parts();
                let RowOperator::Seek { source, constraint } =
                    inputs.into_vec().remove(0).into_parts().0
                else {
                    panic!("a declared cell binds a seek");
                };
                let source = ReadSource::new(
                    source.name(),
                    RelationOccurrence(id),
                    source.shape().clone(),
                    source.order().to_vec(),
                )
                .unwrap();
                RowPlan::new(
                    fixture.scope,
                    RowOperator::Seek { source, constraint },
                    vec![],
                )
                .unwrap()
            })
            .collect();
        let intent = SetIntent::new(
            readings,
            vec![],
            vec![ID],
            SetProjection::Count {
                output: count,
                present: None,
            },
        )
        .unwrap()
        .into_required(vec![])
        .unwrap();
        let bound = BoundRecall::declared(intent, cutoff);
        let mut grant =
            WorkBudget::new(grant_rows * 2, 131_072, 1 << 22, deadline.clone()).unwrap();
        let reduced =
            read.execute_bound_set(fixture.scope, &bound, RequiredCoverage::Covered, &mut grant);
        if grant_rows == matches + noise {
            assert!(matches!(
                reduced.outcome().status(),
                ReadStatus::ExhaustedExact(_)
            ));
            assert_eq!(
                reduced.rows()[0].row().value(count),
                Some(&Scalar::Unsigned(matches as u64))
            );
        } else {
            assert!(matches!(
                reduced.outcome().status(),
                ReadStatus::Incomplete(_)
            ));
            assert!(reduced.rows().is_empty());
        }

        let event = EventOperator::new(
            EventOperation::List(EventOperand::default()),
            EventDistinctProjection::EventId,
        )
        .unwrap();
        let events = read
            .execute_required_event(
                fixture.scope,
                &event,
                RequiredCoverage::Covered,
                &mut make_budget(),
                |_, _| Ok::<_, std::convert::Infallible>(true),
            )
            .unwrap();
        if cutoff.is_some() {
            assert!(matches!(
                events.outcome().status(),
                ReadStatus::HistoryUnavailable
            ));
        } else {
            assert!(matches!(
                events.outcome().status(),
                ReadStatus::ExhaustedExact(_)
            ));
            assert!(events.rows().is_empty());
        }

        let unbound = read.execute_bound_recall(
            fixture.scope,
            &BoundRecall::ranked(),
            RequiredCoverage::Covered,
            &mut make_budget(),
            |_, _, _| panic!("unbound cue opened a required branch"),
        );
        assert!(matches!(unbound.status(), ReadStatus::Unbound));
        let unavailable = read.execute_bound_recall(
            fixture.scope,
            &bound,
            RequiredCoverage::HistoryUnavailable,
            &mut make_budget(),
            |_, _, _| panic!("unavailable history opened a required branch"),
        );
        assert!(matches!(
            unavailable.status(),
            ReadStatus::HistoryUnavailable
        ));
    }
}

#[test]
fn stored_proofs_keep_their_versions_through_projection() {
    use super::super::statements::reopen_proof_claim;

    for matches in [1, 2, 3, 4, 6, 9] {
        let fixture = Fixture::new(matches, 2);
        let keys = fixture_entity_keys();
        let deadline = deadline();
        let original = RecordStamp::new(1, 1, 0);
        let revised = RecordStamp::new(3, 3, 0);
        let changed = fixture.matching[0];
        let changed_source = fixture.evidence[0];
        let mut claim = {
            let txn = fixture.db.read_txn().unwrap();
            let read = ResidentRecallRead::open(
                &txn,
                fixture.row_scope,
                RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
            )
            .unwrap();
            let brain_metadata::query_access::CursorItem::Claim(claim) = read
                .scoped()
                .claim(
                    IndexKey::Claim(changed),
                    changed,
                    Some(original),
                    &mut read.cursor_budget(10, 4096),
                )
                .unwrap()
            else {
                panic!("fixture claim is visible")
            };
            claim.statement().unwrap()
        };
        claim.object = StatementObject::Value(StatementValue::Text("δ".into()));
        let wtxn = fixture.db.write_txn().unwrap();
        {
            let mut versions = VersionWriter::open(&wtxn, fixture.row_scope).unwrap();
            StatementVersion::publish(
                &wtxn,
                &mut versions,
                revised,
                metadata_from_statement(&claim, fixture.row_scope),
                &keys,
            )
            .unwrap();
            let mut memory = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memory
                .get(changed_source.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            row.text_size += 1;
            MemoryVersion::publish(&mut versions, revised, &row).unwrap();
            memory.insert(changed_source.to_be_bytes(), &row).unwrap();
        }
        wtxn.commit().unwrap();

        let txn = fixture.db.read_txn().unwrap();
        for (cutoff, subject, expected) in [
            (Some(1), fixture.alias, original),
            (None, fixture.subject, revised),
        ] {
            let read = ResidentRecallRead::open(
                &txn,
                fixture.row_scope,
                RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2)
                    .with_record_as_of(cutoff),
            )
            .unwrap();
            let intent = RequiredIntent::one(
                RequiredProjection::Claims,
                fixture.cell(subject, "brain:measure"),
            )
            .unwrap();
            let bound = BoundRecall::declared(intent, cutoff);
            let mut budget =
                WorkBudget::new(matches + 3, 131_072, 1 << 22, deadline.clone()).unwrap();
            let mut projected = 0;
            let outcome = read.execute_bound_recall(
                fixture.scope,
                &bound,
                RequiredCoverage::Covered,
                &mut budget,
                |_, row, budget| {
                    row.visit_required_proof(budget, |witness, budget| {
                        if witness.row().id != changed.to_bytes() {
                            return Ok(());
                        }
                        let Some(source) = witness.source() else {
                            return Ok(());
                        };
                        let memory = MemoryId::from_be_bytes(source.id);
                        let claim = reopen_proof_claim(
                            read.scoped(),
                            witness.row(),
                            Some(memory),
                            &mut ReadGrant::new(budget)?,
                        )?;
                        assert_eq!(witness.row().recorded_from, expected);
                        assert_eq!(claim.id().recorded_from(), expected);
                        assert_eq!(
                            source.recorded_from,
                            if memory == changed_source {
                                expected
                            } else {
                                original
                            }
                        );
                        assert_eq!(
                            claim.object()
                                == &StatementObject::Value(StatementValue::Text("δ".into())),
                            cutoff.is_none()
                        );
                        projected += 1;
                        Ok(())
                    })?;
                    Ok(RowConsumption::Continue)
                },
            );
            assert!(
                matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
                "{:?}",
                outcome.status()
            );
            assert_eq!(projected, fixture.evidence.len());
        }
    }
}

#[test]
fn resident_required_recall_returns_proofs_before_discovery() {
    use std::cell::Cell;

    use crate::executor::coverage_assembly::{Envelope, PageCost, RankedPool, RankedPopulation};
    use crate::executor::{
        PageBinding, ResidentProofDisposition, ResidentProofRequest, ResidentProofResult,
    };
    use crate::plan::recall::{
        AnswerCardinality, AnswerDeclaration, AnswerValueSource, SourceRequirement,
        WitnessMultiplicity,
    };
    use crate::query::{
        AnswerAtom, AnswerDisposition, AnswerNegativeRule, CompleteAnswer, InterpretationId,
        OperatorBudget,
    };

    for (matches, unrelated, page_slots, coverage, stop_rank) in [
        (0, 2, 1, RequiredCoverage::Covered, false),
        (1, 8, 2, RequiredCoverage::Covered, true),
        (2, 12, 1, RequiredCoverage::Covered, false),
        (4, 2, 2, RequiredCoverage::Covered, false),
        (6, 3, 5, RequiredCoverage::Unsettled, false),
        (4, 1, 0, RequiredCoverage::Covered, false),
    ] {
        let fixture = Fixture::new(matches, unrelated);
        let txn = fixture.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let deadline = deadline();
        let read = ResidentRecallRead::open(
            &txn,
            fixture.row_scope,
            RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
        )
        .unwrap();
        let plan = fixture.cell(fixture.subject, "brain:measure");
        let occurrence = plan.contract().occurrences()[0];
        let mut declaration = AnswerDeclaration::rows([], WitnessMultiplicity::Canonical);
        declaration.values.push(AnswerValueSource::ClaimObject {
            occurrence,
            claim: plan.contract().shape().fields()[0].var(),
        });
        declaration
            .sources
            .push((occurrence, SourceRequirement::CitingSource));
        let intent = RequiredIntent::checked(
            RequiredProjection::Claims,
            AnswerCardinality::Set,
            vec![(plan, declaration)],
        )
        .unwrap();
        let bound = BoundRecall::declared(intent, None);
        let domain = ReadDomain::scoped(fixture.scope, read.scoped());
        let binding = PageBinding::new(domain, [1; 32], None, 1);
        let caps = PageCost::new(page_slots, fixture.evidence.len(), 1 << 20);
        let ranking_calls = Cell::new(0);
        let result = read.execute_proof_recall(
            &bound,
            ResidentProofRequest::new(
                binding,
                OperatorBudget::new(128, 131_072, 1 << 22, 128),
                caps,
                coverage,
                InterpretationId::new(1),
                AnswerNegativeRule::InsufficientOnEmpty,
            ),
            |_| Ok(binding),
            Some(Box::new(|_, residual, budget| {
                ranking_calls.set(ranking_calls.get() + 1);
                if stop_rank {
                    return Err(QueryStop::Deadline);
                }
                let mut pool = RankedPool::new(RankedPopulation::Exhaustive, residual.slots());
                pool.push(Envelope::new(1, 0, budget, || 42usize)?, None, budget)?;
                Ok(pool)
            })),
        );
        let ResidentProofResult::Bound(mut result) = result else {
            panic!("fixture has an exact bound interpretation");
        };
        if coverage != RequiredCoverage::Covered {
            assert_eq!(ranking_calls.get(), 0);
            assert!(matches!(
                result.execution().unwrap().status(),
                ReadStatus::Incomplete(IncompleteCause::Unsettled)
            ));
            continue;
        }
        if page_slots == 0 {
            assert_eq!(ranking_calls.get(), 0);
            assert!(matches!(
                result.disposition(),
                ResidentProofDisposition::Answer(AnswerDisposition::Insufficient(_))
            ));
            assert!(!result.pending());
            continue;
        }
        let mut all_positions = Vec::new();
        loop {
            let page = result.page().expect("required proof page");
            assert_eq!(page.execution().domain(), domain);
            all_positions.extend(page.required().map(|bundle| *bundle.payload()));
            if !result.pending() {
                break;
            }
            assert_eq!(ranking_calls.get(), 0);
            assert_eq!(page.ranked().len(), 0);
            result = result.resume(binding, caps, |_| Ok(binding));
        }
        assert_eq!(ranking_calls.get(), 1);
        let ResidentProofDisposition::Answer(AnswerDisposition::Complete(
            CompleteAnswer::Set(records),
            proof,
        )) = result.disposition()
        else {
            panic!("all required evidence was delivered");
        };
        assert_eq!(all_positions, (0..proof.proofs().len()).collect::<Vec<_>>());
        assert_eq!(records.iter().len(), matches.min(4));
        if matches != 0 {
            assert!(records.iter().any(|record| matches!(
                record,
                [AnswerAtom::Object(StatementObject::Value(
                    StatementValue::Integer(0)
                ))]
            )));
        }
        for proof in proof.proofs() {
            assert!(!proof.coordinates().is_empty());
            assert!(proof
                .coordinates()
                .iter()
                .all(|witness| witness.source().is_some()));
        }
    }
}

#[test]
fn required_claim_fields_feed_typed_predicates_and_proofs() {
    use crate::executor::coverage_assembly::PageCost;
    use crate::executor::{PageBinding, ResidentProofDisposition, ResidentProofRequest};
    use crate::plan::recall::{AnswerCardinality, AnswerDeclaration, WitnessMultiplicity};
    use crate::query::{
        AnswerAtom, AnswerDisposition, AnswerNegativeRule, Comparison, CompleteAnswer, Expr,
        InterpretationId, Operand, OperatorBudget, TimeForm,
    };
    let fixture = Fixture::new(5, 3);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    let read = ResidentRecallRead::open(
        &txn,
        fixture.row_scope,
        RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
    )
    .unwrap();
    let occurrence = RelationOccurrence(1);
    let [id, subject, object, predicate, label, literal, event, record, valid] =
        std::array::from_fn::<_, 9, _>(|slot| Var(slot as u32 + 1));
    let entity = ScalarType::Identity(IdentityType::Entity);
    let source = ReadSource::new(
        "claims",
        occurrence,
        RowShape::new(vec![
            Field::required(id, ScalarType::Identity(IdentityType::Claim)),
            Field::required(subject, entity),
            Field::optional(object, entity),
            Field::required(predicate, ScalarType::Unsigned),
            Field::required(label, ScalarType::Text),
            Field::optional(literal, ScalarType::Integer),
            Field::time(event, occurrence, TimeAxis::Event, TimeForm::Point),
            Field::time(record, occurrence, TimeAxis::Record, TimeForm::Point),
            Field::time(valid, occurrence, TimeAxis::Valid, TimeForm::Interval),
        ])
        .unwrap(),
        vec![],
    )
    .unwrap();
    let scan = RowPlan::new(fixture.scope, RowOperator::Scan(source), vec![]).unwrap();
    let filtered = RowPlan::new(
        fixture.scope,
        RowOperator::Filter(Expr::Compare(
            Comparison::Equal,
            Operand::Field(literal),
            Operand::Literal(Scalar::Integer(4)),
        )),
        vec![scan],
    )
    .unwrap();
    let plan = RowPlan::new(
        fixture.scope,
        RowOperator::Project(Projection {
            values: Box::new([literal, record, valid]),
            premise: Box::new([]),
            evidence: EvidenceProjection::All,
        }),
        vec![filtered],
    )
    .unwrap();
    let intent = RequiredIntent::checked(
        RequiredProjection::Claims,
        AnswerCardinality::Single,
        vec![(
            plan,
            AnswerDeclaration::rows([literal, record, valid], WitnessMultiplicity::Canonical),
        )],
    )
    .unwrap();
    let bound = BoundRecall::declared(intent, None);
    let binding = PageBinding::new(
        ReadDomain::scoped(fixture.scope, read.scoped()),
        [2; 32],
        None,
        1,
    );
    let result = read.execute_proof_recall::<()>(
        &bound,
        ResidentProofRequest::new(
            binding,
            OperatorBudget::new(128, 131_072, 1 << 22, 128),
            PageCost::new(1, fixture.evidence.len(), 1 << 20),
            RequiredCoverage::Covered,
            InterpretationId::new(2),
            AnswerNegativeRule::InsufficientOnEmpty,
        ),
        |_| Ok(binding),
        None,
    );
    let ResidentProofDisposition::Answer(AnswerDisposition::Complete(
        CompleteAnswer::Single(value),
        _,
    )) = result.disposition()
    else {
        panic!("typed storage fields are available to required row operators");
    };
    assert!(matches!(
        value,
        [AnswerAtom::Scalar(Scalar::Integer(4)), AnswerAtom::Scalar(Scalar::Time(TimeAxis::Record, 1)),
         AnswerAtom::Scalar(Scalar::Interval(range))] if range.axis() == TimeAxis::Valid
    ));
}

#[test]
fn resident_proof_handoff_rechecks_custody_after_discovery() {
    use std::cell::Cell;

    use crate::executor::coverage_assembly::{CoverageError, PageCost};
    use crate::executor::{PageBinding, ResidentProofDisposition, ResidentProofRequest};
    use crate::query::{AnswerNegativeRule, InterpretationId, OperatorBudget};

    let fixture = Fixture::new(2, 0);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    let revoked = Cell::new(false);
    let admits = |_: &MemoryMetadata| !revoked.get();
    let read = ResidentRecallRead::open(
        &txn,
        fixture.row_scope,
        RecallReadPolicy::new(&keys, &|_, _| true, &admits, &deadline, 2),
    )
    .unwrap();
    let bound = BoundRecall::declared(
        RequiredIntent::one(
            RequiredProjection::Claims,
            fixture.cell(fixture.subject, "brain:measure"),
        )
        .unwrap(),
        None,
    );
    let binding = PageBinding::new(
        ReadDomain::scoped(fixture.scope, read.scoped()),
        [1; 32],
        None,
        1,
    );
    let result = read.execute_proof_recall::<()>(
        &bound,
        ResidentProofRequest::new(
            binding,
            OperatorBudget::new(128, 131_072, 1 << 22, 128),
            PageCost::new(4, 4, 1 << 20),
            RequiredCoverage::Covered,
            InterpretationId::new(1),
            AnswerNegativeRule::InsufficientOnEmpty,
        ),
        |_| Ok(binding),
        Some(Box::new(|_, _, _| {
            revoked.set(true);
            Err(QueryStop::Deadline)
        })),
    );
    assert!(revoked.get());
    assert!(matches!(
        result.disposition(),
        ResidentProofDisposition::Delivery(CoverageError::Fault(_))
    ));
}

#[test]
fn resident_event_count_delivers_zero_for_an_exhausted_empty_domain() {
    use crate::executor::coverage_assembly::PageCost;
    use crate::executor::{
        BoundEventProof, PageBinding, ResidentProofDisposition, ResidentProofRequest,
    };
    use crate::plan::recall::{
        EventDistinctProjection, EventOperand, EventOperation, EventOperator,
    };
    use crate::query::{
        AnswerAtom, AnswerDisposition, AnswerNegativeRule, CompleteAnswer, InterpretationId,
        OperatorBudget,
    };

    let fixture = Fixture::new(0, 0);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    let read = ResidentRecallRead::open(
        &txn,
        fixture.row_scope,
        RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
    )
    .unwrap();
    let binding = PageBinding::new(
        ReadDomain::scoped(fixture.scope, read.scoped()),
        [1; 32],
        None,
        1,
    );
    let operator = EventOperator::new(
        EventOperation::CountDistinct(EventOperand::new(vec![], vec![]).unwrap()),
        EventDistinctProjection::EventId,
    )
    .unwrap();
    let bound = BoundEventProof::new(fixture.scope, operator, None).unwrap();
    let result = read.execute_event_proof_recall::<()>(
        &bound,
        ResidentProofRequest::new(
            binding,
            OperatorBudget::new(128, 131_072, 1 << 22, 128),
            PageCost::new(1, 0, 1 << 20),
            RequiredCoverage::Covered,
            InterpretationId::new(1),
            AnswerNegativeRule::InsufficientOnEmpty,
        ),
        |_| Ok(binding),
        None,
        |_, _| true,
    );
    let ResidentProofDisposition::Answer(AnswerDisposition::Complete(
        CompleteAnswer::Aggregate(answers),
        proof,
    )) = result.disposition()
    else {
        panic!("empty exact event count must be deliverable");
    };
    assert_eq!(
        answers.iter().collect::<Vec<_>>(),
        [&[AnswerAtom::Scalar(Scalar::Unsigned(0))]]
    );
    assert!(proof.proofs()[0].coordinates().is_empty());
    assert_eq!(proof.certificate().covered_branches().len(), 1);
}

#[test]
fn resident_proof_continuation_withholds_payloads_after_revocation() {
    use crate::executor::coverage_assembly::{CoverageError, PageCost};
    use crate::executor::{
        PageAccessError, PageBinding, PageIncomplete, ResidentProofDisposition,
        ResidentProofRequest, ResidentProofResult,
    };
    use crate::query::{AnswerNegativeRule, InterpretationId, OperatorBudget};

    let fixture = Fixture::new(2, 0);
    let txn = fixture.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let deadline = deadline();
    let read = ResidentRecallRead::open(
        &txn,
        fixture.row_scope,
        RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 2),
    )
    .unwrap();
    let intent = RequiredIntent::one(
        RequiredProjection::Claims,
        fixture.cell(fixture.subject, "brain:measure"),
    )
    .unwrap();
    let bound = BoundRecall::declared(intent, None);
    let binding = PageBinding::new(
        ReadDomain::scoped(fixture.scope, read.scoped()),
        [1; 32],
        None,
        1,
    );
    let cap = PageCost::new(1, 4, 1 << 20);
    let result = read.execute_proof_recall::<()>(
        &bound,
        ResidentProofRequest::new(
            binding,
            OperatorBudget::new(128, 131_072, 1 << 22, 128),
            cap,
            RequiredCoverage::Covered,
            InterpretationId::new(1),
            AnswerNegativeRule::InsufficientOnEmpty,
        ),
        |_| Ok(binding),
        None,
    );
    let ResidentProofResult::Bound(result) = result else {
        panic!("fixture has an exact bound interpretation");
    };
    assert!(result.pending());
    assert_eq!(result.page_proofs().count(), 1);
    let result = result.resume(binding, cap, |_| Err(PageAccessError::Revoked));
    assert!(matches!(
        result.disposition(),
        ResidentProofDisposition::Delivery(CoverageError::Access(PageIncomplete::AccessRevoked))
    ));
    assert!(result.execution().is_none());
    assert_eq!(result.page_proofs().count(), 0);
    assert_eq!(result.premises().count(), 0);
}
