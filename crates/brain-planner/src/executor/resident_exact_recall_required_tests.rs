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
use brain_metadata::query_access::ClaimEnd;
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
