use super::*;

fn dimensions(value: u64) -> [OperatorBudget; 4] {
    [
        OperatorBudget::new(value, 0, 0, 0),
        OperatorBudget::new(0, value, 0, 0),
        OperatorBudget::new(0, 0, value, 0),
        OperatorBudget::new(0, 0, 0, value),
    ]
}

#[test]
fn aggregate_budget_rejects_sum_over_ceiling() {
    let ceiling = OperatorBudget::new(10, 10, 10, 10);
    let budget = QueryBudget::new(ceiling);
    assert_eq!(budget.admit(&[]), Ok(()));
    assert_eq!(budget.admit(&dimensions(10)), Ok(()));

    for operator in dimensions(6) {
        assert_eq!(budget.admit(&[operator]), Ok(()));
        assert_eq!(
            budget.admit(&[operator, operator]),
            Err(QueryBudgetError::CeilingExceeded)
        );
    }

    let elapsed = Duration::from_millis(1);
    let metrics = OperatorMetrics::new(ceiling, ceiling, elapsed).expect("counts at ceiling");
    assert_eq!(metrics.counts(), ceiling);
    assert_eq!(metrics.elapsed(), elapsed);
    for counts in dimensions(11) {
        assert_eq!(
            OperatorMetrics::new(ceiling, counts, elapsed),
            Err(QueryBudgetError::CeilingExceeded)
        );
    }
}

#[test]
fn aggregate_budget_overflow_is_refusal() {
    let budget = QueryBudget::new(OperatorBudget::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX));
    for (max, one) in dimensions(u64::MAX).into_iter().zip(dimensions(1)) {
        assert_eq!(budget.admit(&[max]), Ok(()));
        assert_eq!(budget.admit(&[max, one]), Err(QueryBudgetError::Overflow));
    }
}

#[test]
fn estimate_unknown_is_not_zero() {
    assert_ne!(Estimate::Unknown, Estimate::Exact(0));
    assert_ne!(Estimate::Unknown, Estimate::Estimated(0));
    assert_ne!(Estimate::Exact(0), Estimate::Estimated(0));
}

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use brain_core::{EntityId, EntityType, NamespaceId};
use brain_metadata::query_access::{IndexKey, ReadAdmission, ScopedRead};
use brain_metadata::tables::entity::{EntityMetadata, EntityVersion, ENTITIES_TABLE};
use brain_metadata::tables::entity_mention::{fixture_entity_keys, NO_NAME_TAG};
use brain_metadata::tables::scope::knowledge_space;
use brain_metadata::{MetadataDb, RecordStamp, RowScope, VersionWriter};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::{
    AdmittedRow, Completion, Expr, Field, IdentityType, NullOrder, Operand, PhysicalRowPlan,
    ProjectedRow, PullError, QueryScope, ReadSource, RelationOccurrence, RowCursor, RowIdentity,
    RowOperator, RowShape, RowStep, Scalar, ScalarType, ScopedSeek, SeekConstraint, SortDirection,
    SortKey, Var,
};

const ID: Var = Var(0);
const ENTITY: ScalarType = ScalarType::Identity(IdentityType::Entity);

struct Fixture {
    db: MetadataDb,
    scope: QueryScope,
    metadata_scope: RowScope,
    _dir: tempfile::TempDir,
}

impl Fixture {
    fn new(ids: &[EntityId]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("rows.redb")).unwrap();
        let namespace = NamespaceId::SYSTEM;
        let space = knowledge_space(namespace.raw()).into();
        let metadata_scope = RowScope::new(namespace, space);
        let scope = QueryScope::from_authorized(
            SpaceIdentity::new(NamespaceUuid::allocate(), space, Uuid::from_u128(1)).unwrap(),
        );
        let txn = db.write_txn().unwrap();
        {
            let mut rows = txn.open_table(ENTITIES_TABLE).unwrap();
            let mut versions = VersionWriter::open(&txn, metadata_scope).unwrap();
            let record = RecordStamp::new(1, 1, 0);
            for &id in ids {
                let entity = EntityMetadata::new_identity(
                    id,
                    metadata_scope,
                    EntityType::PERSON_ID,
                    NO_NAME_TAG,
                );
                rows.insert(id.to_bytes(), &entity).unwrap();
                EntityVersion::publish(&mut versions, record, &entity).unwrap();
            }
        }
        txn.commit().unwrap();
        Self {
            db,
            scope,
            metadata_scope,
            _dir: dir,
        }
    }

    fn plan(&self, constraint: SeekConstraint) -> PhysicalRowPlan {
        let source = ReadSource::new(
            "entities",
            RelationOccurrence(0),
            RowShape::new(vec![Field::required(ID, ENTITY)]).unwrap(),
            vec![SortKey {
                var: ID,
                direction: SortDirection::Ascending,
                nulls: NullOrder::Last,
            }],
        )
        .unwrap();
        let spec = RowOperator::Seek { source, constraint };
        PhysicalRowPlan::new(
            self.scope,
            spec,
            vec![],
            OperatorBudget::default(),
            Estimate::Unknown,
        )
        .unwrap()
    }
}

fn project_entity(admitted: AdmittedRow<'_>, row: &mut ProjectedRow<'_>) -> Result<(), PullError> {
    let AdmittedRow::Entity(entity) = admitted else {
        panic!("entity source")
    };
    row.push(&Scalar::Identity(
        IdentityType::Entity,
        entity.row().entity_id().to_bytes(),
    ))
}

const FRONTIER_BYTES: usize = 1 << 16;

fn frontier(rows: usize, work: usize, cancel: &Arc<AtomicBool>) -> WorkBudget {
    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(60), Arc::clone(cancel));
    WorkBudget::new(rows, work, FRONTIER_BYTES, deadline).unwrap()
}

#[test]
fn empty_seeks_and_lookahead_consume_work() {
    let fixture = Fixture::new(&[]);
    let keys = fixture_entity_keys();
    let txn = fixture.db.read_txn().unwrap();
    let admission = ReadAdmission::new(&keys, &|_, _| true, &|_| true);
    let read = ScopedRead::open(&txn, fixture.metadata_scope, None, None, admission).unwrap();
    let seek = ScopedSeek::fixture(read, fixture.scope);
    let cancel = Arc::new(AtomicBool::new(false));
    let empty = fixture.plan(SeekConstraint::Empty);
    let missing = fixture.plan(SeekConstraint::Prefix(Box::new([(
        ID,
        Scalar::Identity(IdentityType::Entity, EntityId::new().to_bytes()),
    )])));
    for (plan, needed) in [(&empty, 1), (&missing, 2)] {
        for work in 0..=needed {
            let mut grant = frontier(0, work, &cancel);
            let mut cursor = seek
                .execute(plan, IndexKey::Entities, project_entity, &mut grant)
                .unwrap();
            let step = cursor.next().unwrap();
            if work == needed {
                assert!(matches!(step, RowStep::Exhausted));
                assert_eq!(cursor.completion(), Completion::Complete);
            } else {
                assert!(matches!(step, RowStep::Stopped(QueryStop::Work)));
                assert!(matches!(
                    cursor.next().unwrap(),
                    RowStep::Stopped(QueryStop::Work)
                ));
            }
            assert_eq!(cursor.budget().remaining_work(), 0);
        }
    }

    let mut grant = frontier(0, 2, &cancel);
    let mut cursor = seek
        .execute(&missing, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        cursor.next().unwrap(),
        RowStep::Stopped(QueryStop::Cancelled)
    ));
    assert_eq!(cursor.budget().remaining_work(), 2);
}

#[test]
fn truncation_survives_downstream_exhaustion() {
    let entity = EntityId::new();
    let fixture = Fixture::new(&[entity]);
    let keys = fixture_entity_keys();
    let txn = fixture.db.read_txn().unwrap();
    let admission = ReadAdmission::new(&keys, &|_, _| true, &|_| true);
    let read = ScopedRead::open(&txn, fixture.metadata_scope, None, None, admission).unwrap();
    let seek = ScopedSeek::fixture(read, fixture.scope);
    let cancel = Arc::new(AtomicBool::new(false));
    let leaf = || {
        fixture.plan(SeekConstraint::Prefix(Box::new([(
            ID,
            Scalar::Identity(IdentityType::Entity, entity.to_bytes()),
        )])))
    };
    let filter = PhysicalRowPlan::new(
        fixture.scope,
        RowOperator::Filter(Expr::Test(Operand::Literal(Scalar::Bool(false)))),
        vec![leaf()],
        OperatorBudget::default(),
        Estimate::Unknown,
    )
    .unwrap();

    let mut grant = frontier(0, 32, &cancel);
    let mut cursor = seek
        .execute(&filter, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    assert!(matches!(
        cursor.next().unwrap(),
        RowStep::Stopped(QueryStop::Rows)
    ));
    let Completion::Incomplete(reasons) = cursor.completion() else {
        panic!("row stop lost")
    };
    assert!(reasons.contains(IncompleteReason::Stopped(QueryStop::Rows)));

    let mut grant = frontier(1, 32, &cancel);
    grant.mark_incomplete(IncompleteReason::ApproximateSource);
    grant.mark_incomplete(IncompleteReason::IncompleteSource);
    let free = grant.remaining_frontier();
    let mut cursor = seek
        .execute(&filter, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    let Completion::Incomplete(reasons) = cursor.completion() else {
        panic!("coverage loss lost")
    };
    assert!(reasons.contains(IncompleteReason::ApproximateSource));
    assert!(reasons.contains(IncompleteReason::IncompleteSource));
    drop(cursor);
    assert_eq!(grant.remaining_frontier(), free);

    let mut grant = frontier(1, 32, &cancel);
    let plan = leaf();
    let mut cursor = seek
        .execute(&plan, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    let free = cursor.budget().remaining_frontier();
    let RowStep::Row(row) = cursor.next().unwrap() else {
        panic!("admitted row missing")
    };
    assert_eq!(cursor.completion(), Completion::Pending);
    assert!(
        matches!(row.row().identity(), RowIdentity::Stored(version) if
        version.id == entity.to_bytes() && version.recorded_from == RecordStamp::new(1, 1, 0))
    );
    assert!(cursor.budget().remaining_frontier() < free);
    drop(row);
    assert_eq!(cursor.budget().remaining_frontier(), free);
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    assert_eq!(cursor.completion(), Completion::Complete);

    let mut exhausted_grant = frontier(1, 0, &cancel);
    let reduce = |budget: &mut WorkBudget| {
        assert_eq!(budget.charge(1), Err(QueryStop::Work));
        Ok(RowStep::Exhausted)
    };
    let mut reduction = RowCursor::new(reduce, &mut exhausted_grant).unwrap();
    assert!(matches!(reduction.next().unwrap(), RowStep::Exhausted));
    let Completion::Incomplete(reasons) = reduction.completion() else {
        panic!("upstream stop lost")
    };
    assert!(reasons.contains(IncompleteReason::Stopped(QueryStop::Work)));

    let fixed_bytes = FRONTIER_BYTES - free;
    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(60), cancel);
    let mut grant = WorkBudget::new(1, 32, fixed_bytes, deadline).unwrap();
    let mut cursor = seek
        .execute(&plan, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    assert!(matches!(
        cursor.next().unwrap(),
        RowStep::Stopped(QueryStop::Frontier)
    ));
    assert_eq!(cursor.budget().remaining_frontier(), 0);
}

use std::cell::Cell;
use std::num::NonZeroUsize;

use super::super::{
    execute_required_rows, AggregateExpr, ApproximateCoverage, Approximation, BranchFrontier,
    BranchId, IncompleteCause, JoinKey, JoinKind, ProofDisplay, QueryFault, ReadDeclaration,
    ReadDomain, ReadFailure, ReadOutcome, ReadPinIdentity, ReadRequest, ReadStatus, RequiredBranch,
    RequiredRowSource, RowConsumption, RowPull, RowSource, TopKScope, VersionedRow, Witness,
};

#[derive(Clone, Copy)]
enum RequiredEnd {
    Exhaust,
    Cancel,
    Fault,
    Uncovered,
}

struct RequiredFixture {
    domain: ReadDomain,
    relations: Vec<Vec<Scalar>>,
    kinds: Vec<ScalarType>,
    end: RequiredEnd,
    cancel: Arc<AtomicBool>,
    opened: Cell<usize>,
    sources_validated: Cell<usize>,
    source_available: bool,
}

impl RequiredFixture {
    fn new(kinds: Vec<ScalarType>, relations: Vec<Vec<Scalar>>, record: u64) -> Self {
        let scope = QueryScope::from_authorized(
            SpaceIdentity::new(
                NamespaceUuid::allocate(),
                knowledge_space(NamespaceId::SYSTEM.raw()).into(),
                Uuid::from_u128(1),
            )
            .unwrap(),
        );
        Self {
            domain: ReadDomain::new(
                scope,
                ReadPinIdentity::new(u128::from(record)),
                Some(RecordStamp::new(record, 1, 0)),
                Some(record - 1),
            ),
            relations,
            kinds,
            end: RequiredEnd::Exhaust,
            cancel: Arc::new(AtomicBool::new(false)),
            opened: Cell::new(0),
            sources_validated: Cell::new(0),
            source_available: true,
        }
    }

    fn node(&self, operator: RowOperator, inputs: Vec<PhysicalRowPlan>) -> PhysicalRowPlan {
        PhysicalRowPlan::new(
            self.domain.scope(),
            operator,
            inputs,
            OperatorBudget::default(),
            Estimate::Unknown,
        )
        .unwrap()
    }

    fn scan(&self, occurrence: u32) -> PhysicalRowPlan {
        let var = Var(occurrence);
        self.node(
            RowOperator::Scan(
                ReadSource::new(
                    "records",
                    RelationOccurrence(occurrence),
                    RowShape::new(vec![Field::required(var, self.kinds[occurrence as usize])])
                        .unwrap(),
                    vec![SortKey {
                        var,
                        direction: SortDirection::Ascending,
                        nulls: NullOrder::Last,
                    }],
                )
                .unwrap(),
            ),
            vec![],
        )
    }

    fn declaration(&self, plans: &[PhysicalRowPlan]) -> ReadDeclaration {
        ReadDeclaration::new(
            self.domain,
            plans
                .iter()
                .enumerate()
                .map(|(id, plan)| {
                    RequiredBranch::new(
                        BranchId(u32::try_from(id).unwrap()),
                        plan.contract().occurrences().into(),
                    )
                })
                .collect(),
        )
    }

    fn execute(
        &self,
        plans: &[PhysicalRowPlan],
        budget: &mut WorkBudget,
        consume: impl FnMut(
            BranchId,
            super::super::PulledRow,
            &mut WorkBudget,
        ) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        execute_required_rows(
            self.declaration(plans),
            budget,
            |_| Ok(self),
            |branch, _| Ok(&plans[branch.0 as usize]),
            consume,
        )
    }
}

impl RowSource for &RequiredFixture {
    fn scope(&self) -> QueryScope {
        self.domain.scope()
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        budget.charge(1)?;
        self.opened.set(self.opened.get() + 1);
        let occurrence = request.source().occurrence();
        let contract = request.contract();
        let mut rows = self.relations[occurrence.0 as usize].iter().enumerate();
        Ok(Box::new(move |budget: &mut WorkBudget| {
            budget.charge(1)?;
            let Some((index, value)) = rows.next() else {
                return match self.end {
                    RequiredEnd::Exhaust => Ok(RowStep::Exhausted),
                    RequiredEnd::Cancel => {
                        self.cancel.store(true, Ordering::Relaxed);
                        Ok(RowStep::Exhausted)
                    }
                    RequiredEnd::Fault => Err(QueryFault::SourceRead.into()),
                    RequiredEnd::Uncovered => {
                        budget.mark_incomplete(IncompleteReason::IncompleteSource);
                        Ok(RowStep::Exhausted)
                    }
                };
            };
            budget.candidate()?;
            let version = VersionedRow {
                scope: self.domain.scope(),
                kind: IdentityType::Claim,
                id: (index as u128).to_be_bytes(),
                recorded_from: self.domain.record().unwrap(),
            };
            let citation = VersionedRow {
                kind: IdentityType::Memory,
                ..version
            };
            let mut row = ProjectedRow::new(contract, budget)?;
            row.push(value)?;
            row.witness(
                Witness::reference(occurrence, version, citation).unwrap(),
                budget,
            )?;
            row.mark_evidence_omitted();
            Ok(RowStep::Row(row.finish(RowIdentity::Stored(version))?))
        }))
    }
}

impl RequiredRowSource for &RequiredFixture {
    fn read_domain(&self) -> ReadDomain {
        self.domain
    }

    fn validate_witness(&self, witness: Witness, _: &mut WorkBudget) -> Result<(), PullError> {
        if witness.source().is_some() {
            self.sources_validated.set(self.sources_validated.get() + 1);
            if !self.source_available {
                return Err(QueryFault::SourceRead.into());
            }
        }
        Ok(())
    }
}

#[test]
fn required_branches_must_exhaust_before_certifying_exactness() {
    for (size, fanout, text, record) in [
        (0, 1, false, 3),
        (1, 1, false, 3),
        (4, 1, false, 3),
        (4, 3, false, 3),
        (4, 3, true, 3),
        (4, 3, true, 11),
        (19, 4, true, 73),
    ] {
        let kind = if text {
            ScalarType::Text
        } else {
            ScalarType::Unsigned
        };
        let fixture = RequiredFixture::new(
            vec![kind; fanout],
            (0..fanout)
                .map(|branch| {
                    (0..size)
                        .map(|index| {
                            if text {
                                let prefix = if branch % 2 == 0 { "é" } else { "e\u{301}" };
                                Scalar::Text(format!("{prefix}{index}").into())
                            } else {
                                Scalar::Unsigned(index)
                            }
                        })
                        .collect()
                })
                .collect(),
            record,
        );
        let plans: Vec<_> = (0..fanout as u32).map(|id| fixture.scan(id)).collect();
        let mut grant = frontier(size as usize * fanout, 16_384, &fixture.cancel);
        let mut display = frontier(0, 0, &fixture.cancel);
        let mut truncated = false;
        let mut read = fixture.execute(&plans, &mut grant, |_, row, _| {
            truncated |= row.visit_witnesses(&mut display, |_| panic!("display work is zero"));
            Ok(RowConsumption::Continue)
        });
        if truncated {
            read.mark_proof_display_truncated();
        }
        let ReadStatus::ExhaustedExact(certificate) = read.status() else {
            panic!("{read:?}");
        };
        assert_eq!(certificate.domain(), fixture.domain);
        assert_eq!(certificate.covered_branches().len(), fanout);
        assert_eq!(certificate.exhausted_rows(), size * fanout as u64);
        assert_eq!(fixture.sources_validated.get(), size as usize * fanout);
        assert_eq!(
            read.proof_display(),
            if size == 0 {
                ProofDisplay::Complete
            } else {
                ProofDisplay::Truncated
            }
        );
        assert!(read.outstanding().is_none());
    }

    let fixture = RequiredFixture::new(vec![ScalarType::Unsigned; 3], vec![vec![]; 3], 4);
    let plans = [fixture.scan(0), fixture.scan(1), fixture.scan(2)];
    for failure in [
        ReadFailure::Faulted(Rc::new(QueryFault::SourceRead)),
        ReadFailure::Incomplete(IncompleteCause::PendingOverlay),
        ReadFailure::Incomplete(IncompleteCause::Unsettled),
        ReadFailure::HistoryUnavailable,
        ReadFailure::Ambiguous,
        ReadFailure::Unbound,
    ] {
        let expected = match &failure {
            ReadFailure::Faulted(_) => "fault",
            ReadFailure::Incomplete(IncompleteCause::PendingOverlay) => "overlay",
            ReadFailure::Incomplete(IncompleteCause::Unsettled) => "settlement",
            ReadFailure::HistoryUnavailable => "history",
            ReadFailure::Ambiguous => "ambiguous",
            ReadFailure::Unbound => "unbound",
            _ => unreachable!(),
        };
        let mut failure = Some(failure);
        let mut grant = frontier(0, 512, &fixture.cancel);
        let read = execute_required_rows(
            fixture.declaration(&plans),
            &mut grant,
            |_| Ok(&fixture),
            |branch, _| {
                if branch == BranchId(1) {
                    Err(failure.take().unwrap())
                } else {
                    Ok(&plans[branch.0 as usize])
                }
            },
            |_, _, _| panic!("all branches are empty"),
        );
        let observed = match read.status() {
            ReadStatus::Faulted(fault) if matches!(**fault, QueryFault::SourceRead) => "fault",
            ReadStatus::Incomplete(IncompleteCause::PendingOverlay) => "overlay",
            ReadStatus::Incomplete(IncompleteCause::Unsettled) => "settlement",
            ReadStatus::HistoryUnavailable => "history",
            ReadStatus::Ambiguous => "ambiguous",
            ReadStatus::Unbound => "unbound",
            _ => panic!("{read:?}"),
        };
        assert_eq!(observed, expected);
        assert_eq!(read.exhausted_branches().len(), 1);
        let (state, outstanding) = read.outstanding().unwrap();
        assert_eq!(state, BranchFrontier::Unopened);
        assert_eq!(
            outstanding
                .iter()
                .map(RequiredBranch::id)
                .collect::<Vec<_>>(),
            [BranchId(1), BranchId(2)]
        );
    }
    assert_eq!(fixture.opened.get(), 6);

    let mut grant = frontier(0, 512, &fixture.cancel);
    let refused = execute_required_rows::<&RequiredFixture, &PhysicalRowPlan>(
        fixture.declaration(&plans),
        &mut grant,
        |_| Err(ReadFailure::HistoryUnavailable),
        |_, _| panic!("admission failed"),
        |_, _, _| panic!("admission failed"),
    );
    assert!(matches!(refused.status(), ReadStatus::HistoryUnavailable));
    assert_eq!(refused.outstanding().unwrap().1.len(), plans.len());
}

#[test]
fn the_same_read_charges_the_same_work_on_every_execution() {
    let candidates: u64 = 16;
    let fixture = RequiredFixture::new(
        vec![ScalarType::Unsigned; 2],
        vec![
            (0..candidates).map(Scalar::Unsigned).collect(),
            (0..candidates).rev().map(Scalar::Unsigned).collect(),
        ],
        8,
    );
    let join = fixture.node(
        RowOperator::Join {
            kind: JoinKind::Inner,
            keys: Box::new([JoinKey {
                left: Var(0),
                right: Var(1),
            }]),
            residual: None,
        },
        vec![fixture.scan(0), fixture.scan(1)],
    );
    let plans = [fixture.node(RowOperator::Distinct(Box::new([Var(0)])), vec![join])];
    let work = 1 << 16;
    let mut charged = None;
    for _ in 0..32 {
        let mut grant = frontier(1 << 12, work, &fixture.cancel);
        let read = fixture.execute(&plans, &mut grant, |_, _, _| Ok(RowConsumption::Continue));
        assert!(
            matches!(read.status(), ReadStatus::ExhaustedExact(certificate) if certificate.exhausted_rows() == candidates),
            "{read:?}"
        );
        let used = work - grant.remaining_work();
        assert_eq!(*charged.get_or_insert(used), used);
    }
}

/// The hash a table keyed with the public default key would give `key`.
fn public_key_hash(key: &str) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    [key].into_iter().for_each(|value| value.hash(&mut hasher));
    hasher.finish()
}

#[test]
fn tables_hash_under_a_key_other_than_the_public_default() {
    let table = crate::query::Table::<()>::default();
    let keys = ["Acme Corp", "Stripe", "", "OAuth login flow"];
    assert!(keys
        .iter()
        .any(|key| table.hash([*key]) != public_key_hash(key)));
    assert_eq!(table.hash(["Acme Corp"]), table.hash(["Acme Corp"]));
}

#[test]
fn keys_colliding_under_the_public_key_charge_work_linear_in_their_count() {
    let count = 512;
    let mask = (2 * count as u64) - 1;
    let colliding: Vec<String> = (0..)
        .map(|i| format!("Acme Corp {i}"))
        .filter(|key| public_key_hash(key) & mask == 0)
        .take(count)
        .collect();
    let cancel = Arc::new(AtomicBool::new(false));
    let work = 1 << 24;
    let mut grant = frontier(0, work, &cancel);
    let mut table = crate::query::Table::default();
    for key in &colliding {
        let hash = table.hash([key.as_str()]);
        let mut at = table.head(hash);
        while let Some(found) = table.next(&mut at, hash, &mut grant).unwrap() {
            assert_ne!(table.get(found), key);
        }
        table.insert(hash, key.clone(), &mut grant).unwrap();
    }
    let charged = work - grant.remaining_work();
    assert!(charged <= 16 * count, "{count} keys charged {charged}");
}

#[test]
fn a_page_limit_and_one_unit_short_do_not_certify_empty() {
    for candidates in [0, 1, 5] {
        let fixture = RequiredFixture::new(
            vec![ScalarType::Unsigned; 2],
            vec![
                vec![Scalar::Unsigned(0)],
                (0..candidates).map(Scalar::Unsigned).collect(),
            ],
            8,
        );
        let join = fixture.node(
            RowOperator::Join {
                kind: JoinKind::Inner,
                keys: Box::new([JoinKey {
                    left: Var(0),
                    right: Var(1),
                }]),
                residual: None,
            },
            vec![fixture.scan(0), fixture.scan(1)],
        );
        let filter = fixture.node(
            RowOperator::Filter(Expr::Test(Operand::Literal(Scalar::Bool(false)))),
            vec![join],
        );
        let distinct = fixture.node(RowOperator::Distinct(Box::new([Var(0)])), vec![filter]);
        let aggregate = fixture.node(
            RowOperator::Aggregate {
                group: Box::new([]),
                values: Box::new([(Var(2), AggregateExpr::Count { value: None })]),
            },
            vec![distinct],
        );
        let plans = [aggregate];
        let work = 1024;
        let mut grant = frontier(candidates as usize + 1, work, &fixture.cancel);
        let read = fixture.execute(&plans, &mut grant, |_, row, _| {
            assert_eq!(row.row().values(), &[Scalar::Unsigned(0)]);
            Ok(RowConsumption::Continue)
        });
        assert!(
            matches!(read.status(), ReadStatus::ExhaustedExact(_)),
            "{read:?}"
        );
        let used = work - grant.remaining_work();
        let peak = grant.peak_frontier_bytes();
        let visits = candidates as usize + 1 - grant.remaining_rows();
        for (rows, work, bytes, stop) in [
            (visits, used - 1, FRONTIER_BYTES, QueryStop::Work),
            (visits - 1, used, FRONTIER_BYTES, QueryStop::Rows),
            (visits, used, peak - 1, QueryStop::Frontier),
        ] {
            let deadline = QueryDeadline::new(
                Instant::now() + Duration::from_secs(60),
                Arc::clone(&fixture.cancel),
            );
            let mut short = WorkBudget::new(rows, work, bytes, deadline).unwrap();
            let read = fixture.execute(&plans, &mut short, |_, _, _| Ok(RowConsumption::Continue));
            assert!(
                matches!(read.status(), ReadStatus::Incomplete(IncompleteCause::Ledger(reasons))
                if reasons.contains(IncompleteReason::Stopped(stop))),
                "candidates {candidates}, short {stop:?} (rows {rows}, work {work}, bytes {bytes}): {read:?}"
            );
            assert!(read.outstanding().is_some());
        }
        let mut exact = frontier(visits, used, &fixture.cancel);
        let read = fixture.execute(&plans, &mut exact, |_, _, _| Ok(RowConsumption::PageFull));
        assert!(
            matches!(
                read.status(),
                ReadStatus::Incomplete(IncompleteCause::ConsumerPage)
            ),
            "{read:?}"
        );
        assert_eq!(read.outstanding().unwrap().0, BranchFrontier::Pulling);
    }

    for end in [
        RequiredEnd::Cancel,
        RequiredEnd::Fault,
        RequiredEnd::Uncovered,
    ] {
        let mut fixture = RequiredFixture::new(vec![ScalarType::Unsigned], vec![vec![]], 3);
        fixture.end = end;
        let mut grant = frontier(0, 512, &fixture.cancel);
        let read = fixture.execute(&[fixture.scan(0)], &mut grant, |_, _, _| {
            panic!("empty source")
        });
        assert!(
            matches!(
                (end, read.status()),
                (RequiredEnd::Cancel, ReadStatus::Cancelled)
                    | (RequiredEnd::Fault, ReadStatus::Faulted(_))
                    | (
                        RequiredEnd::Uncovered,
                        ReadStatus::Incomplete(IncompleteCause::Ledger(_))
                    )
            ),
            "{read:?}"
        );
        assert!(read.exhausted_branches().is_empty());
    }

    let mut fixture = RequiredFixture::new(
        vec![ScalarType::Unsigned],
        vec![vec![Scalar::Unsigned(1)]],
        3,
    );
    fixture.source_available = false;
    let mut grant = frontier(1, 512, &fixture.cancel);
    let read = fixture.execute(&[fixture.scan(0)], &mut grant, |_, _, _| {
        panic!("unvalidated row")
    });
    assert!(
        matches!(read.status(), ReadStatus::Faulted(fault) if matches!(**fault, QueryFault::SourceRead))
    );

    fixture.source_available = true;
    let limit = NonZeroUsize::new(1).unwrap();
    let scan = fixture.scan(0);
    let plans = [fixture.node(
        RowOperator::TopK {
            keys: scan.contract().order().into(),
            limit,
            scope: TopKScope::Display,
        },
        vec![scan],
    )];
    let mut grant = frontier(1, 512, &fixture.cancel);
    let read = fixture.execute(&plans, &mut grant, |_, _, _| Ok(RowConsumption::Continue));
    assert!(
        matches!(read.status(), ReadStatus::Incomplete(IncompleteCause::Ledger(reasons))
        if reasons.contains(IncompleteReason::WindowedSource))
    );
    let coverage = ApproximateCoverage::new(17, Approximation::RankedWindow(limit));
    let mut grant = frontier(1, 512, &fixture.cancel);
    let read = execute_required_rows(
        fixture.declaration(&plans).approximate(coverage),
        &mut grant,
        |_| Ok(&fixture),
        |_, _| Ok(&plans[0]),
        |_, _, _| Ok(RowConsumption::Continue),
    );
    assert!(matches!(read.status(), ReadStatus::Approximate(actual) if *actual == coverage));

    let deadline = QueryDeadline::new(Instant::now(), Arc::clone(&fixture.cancel));
    let mut expired = WorkBudget::new(1, 512, FRONTIER_BYTES, deadline).unwrap();
    let read = fixture.execute(&plans, &mut expired, |_, _, _| panic!("expired grant"));
    assert!(
        matches!(read.status(), ReadStatus::Incomplete(IncompleteCause::Ledger(reasons))
        if reasons.contains(IncompleteReason::Stopped(QueryStop::Deadline)))
    );
}
