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
    let mut cursor = seek
        .execute(&filter, IndexKey::Entities, project_entity, &mut grant)
        .unwrap();
    let free = cursor.budget().remaining_frontier();
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    let Completion::Incomplete(reasons) = cursor.completion() else {
        panic!("coverage loss lost")
    };
    assert!(reasons.contains(IncompleteReason::ApproximateSource));
    assert!(reasons.contains(IncompleteReason::IncompleteSource));
    assert_eq!(cursor.budget().remaining_frontier(), free);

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
