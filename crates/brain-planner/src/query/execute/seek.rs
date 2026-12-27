use std::cmp::Ordering;
use std::ops::Bound;

use brain_metadata::query_access::{
    CandidateRefusal, CursorItem, IndexKey, ReadAdmission, ReadBudget, ReadWork, ScopedRead,
    ScopedReadError, VisibleClaim, VisibleEntity,
};
use brain_metadata::{VersionId, VersionRow};

use crate::executor::RecordsPhaseSnapshot;
use crate::query::{
    FrontierReservation, IdentityType, PhysicalRow, PhysicalRowPlan, QueryScope, QueryStop,
    RowContract, RowIdentity, RowOperator, Scalar, SeekConstraint, VersionedRow, WorkBudget,
};

use super::{
    Filters, ProjectedRow, PullError, QueryFault, ReadRequest, RowCursor, RowPull, RowSource,
    RowStep,
};

/// A scoped metadata adapter over the admitted generation's existing read transaction.
pub struct ScopedSeek<'pin> {
    read: ScopedRead<'pin>,
    scope: QueryScope,
}

/// A primary version and its admitted evidence, available to the binding adapter.
#[derive(Clone, Copy)]
pub enum AdmittedRow<'a> {
    Claim(&'a VisibleClaim),
    Entity(&'a VisibleEntity),
}

impl AdmittedRow<'_> {
    pub fn identity(self, scope: QueryScope) -> Result<RowIdentity, QueryFault> {
        let (version, kind, id): (VersionId, _, _) = match self {
            Self::Claim(claim) => match claim.id().row() {
                VersionRow::Statement(id) => (claim.id(), IdentityType::Claim, id.to_bytes()),
                _ => return Err(QueryFault::InvalidVersion),
            },
            Self::Entity(entity) => match entity.id().row() {
                VersionRow::Entity(id) => (entity.id(), IdentityType::Entity, id.to_bytes()),
                _ => return Err(QueryFault::InvalidVersion),
            },
        };
        Ok(RowIdentity::Stored(VersionedRow {
            scope,
            kind,
            id,
            recorded_from: version.recorded_from(),
        }))
    }
}

impl<'pin> ScopedSeek<'pin> {
    pub fn open(
        phase: &'pin RecordsPhaseSnapshot<'_>,
        recorded_at: Option<u64>,
        valid_at: Option<u64>,
        admission: ReadAdmission<'pin>,
    ) -> Result<Self, QueryFault> {
        let read = ScopedRead::open(
            phase.transaction(),
            phase.scope(),
            recorded_at,
            valid_at,
            admission,
        )?;
        Ok(Self::new(
            read,
            QueryScope::from_authorized(phase.identity()),
        ))
    }

    pub fn new(read: ScopedRead<'pin>, scope: QueryScope) -> Self {
        Self { read, scope }
    }

    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn read(&self) -> &ScopedRead<'pin> {
        &self.read
    }

    /// The selected key covers the source constraint. The row binding supplies
    /// the source's typed fields in slot order. The cursor rechecks seek bounds.
    pub fn execute<'a>(
        &'a self,
        plan: &'a PhysicalRowPlan,
        key: IndexKey,
        mut project: impl FnMut(AdmittedRow<'_>, &mut ProjectedRow<'_>) -> Result<(), PullError> + 'a,
        budget: &'a mut WorkBudget,
    ) -> Result<RowCursor<'a, impl RowPull + 'a>, PullError> {
        if plan.contract().scope() != self.scope {
            return Err(QueryFault::ScopeMismatch.into());
        }
        let filters = Filters::new(plan, budget)?;
        let contract = filters.source.contract();
        let constraint = match filters.source.operator() {
            RowOperator::Scan(_) => None,
            RowOperator::Seek { constraint, .. } => Some(constraint),
            _ => return Err(QueryFault::UnsupportedOperator(contract.name()).into()),
        };
        let mut source = self.pull_source(key, contract, constraint, move |admitted, row, _| {
            project(admitted, row).map(|()| true)
        });

        Ok(RowCursor::new(
            move |budget: &mut WorkBudget| filters.pull(&mut source, budget),
            budget,
        )?)
    }
    /// Replayable reads for the physical executor. Binding translates selected
    /// index names and typed probe values into scoped storage keys.
    pub fn source<'a>(
        &'a self,
        key: impl for<'plan, 'probe> Fn(ReadRequest<'plan, 'probe>) -> Result<IndexKey, PullError> + 'a,
        project: impl Fn(AdmittedRow<'_>, &mut ProjectedRow<'_>, &mut WorkBudget) -> Result<bool, PullError>
            + 'a,
    ) -> impl RowSource + 'a {
        ScopedSource {
            read: &self.read,
            scope: self.scope,
            visibility: SeekVisibility::Effective,
            key,
            project,
            refused: &|_| {},
        }
    }

    pub fn pull_source<'a>(
        &'a self,
        key: IndexKey,
        contract: &'a RowContract,
        constraint: Option<&'a SeekConstraint>,
        project: impl FnMut(
                AdmittedRow<'_>,
                &mut ProjectedRow<'_>,
                &mut WorkBudget,
            ) -> Result<bool, PullError>
            + 'a,
    ) -> impl RowPull + 'a {
        pull_source(
            (&self.read, self.scope, SeekVisibility::Effective, &|_| {}),
            key,
            contract,
            constraint,
            project,
        )
    }

    pub fn recorded_source<'a>(
        read: &'a ScopedRead<'_>,
        scope: QueryScope,
        key: impl for<'plan, 'probe> Fn(ReadRequest<'plan, 'probe>) -> Result<IndexKey, PullError> + 'a,
        project: impl Fn(AdmittedRow<'_>, &mut ProjectedRow<'_>, &mut WorkBudget) -> Result<bool, PullError>
            + 'a,
        refused: &'a dyn Fn(CandidateRefusal),
    ) -> impl RowSource + 'a {
        ScopedSource {
            read,
            scope,
            visibility: SeekVisibility::Recorded,
            key,
            project,
            refused,
        }
    }
}

#[derive(Clone, Copy)]
enum SeekVisibility {
    Effective,
    Recorded,
}

fn pull_source<'a>(
    (read, scope, visibility, refused): (
        &'a ScopedRead<'_>,
        QueryScope,
        SeekVisibility,
        &'a dyn Fn(CandidateRefusal),
    ),
    key: IndexKey,
    contract: &'a RowContract,
    constraint: Option<&'a SeekConstraint>,
    mut project: impl FnMut(AdmittedRow<'_>, &mut ProjectedRow<'_>, &mut WorkBudget) -> Result<bool, PullError>
        + 'a,
) -> impl RowPull + 'a {
    let mut storage = None;
    move |budget: &mut WorkBudget| {
        if matches!(constraint, Some(SeekConstraint::Empty)) {
            budget.charge(1)?;
            return Ok(RowStep::Exhausted);
        }
        if storage.is_none() {
            let mut grant = ReadGrant::new(budget)?;
            let cursor = read.cursor(key, &mut grant).map_err(read_error)?;
            storage = Some(match visibility {
                SeekVisibility::Effective => cursor,
                SeekVisibility::Recorded => cursor.recorded(),
            });
        }
        let storage = storage.as_mut().expect("the scoped cursor is open");
        loop {
            let mut grant = ReadGrant::new(budget)?;
            let item = storage.next(&mut grant).map_err(read_error)?;
            let admitted = match &item {
                CursorItem::Claim(row) => AdmittedRow::Claim(row),
                CursorItem::Entity(row) => AdmittedRow::Entity(row),
                CursorItem::Refused(reason) => {
                    refused(*reason);
                    continue;
                }
                CursorItem::Exhausted => return Ok(RowStep::Exhausted),
                CursorItem::Stopped(stop) => return Ok(RowStep::Stopped(*stop)),
            };
            grant.work.charge(contract.shape().fields().len())?;
            let mut projected = ProjectedRow::new(contract, grant.work)?;
            if !project(admitted, &mut projected, grant.work)? {
                continue;
            }
            let projected = projected.finish(admitted.identity(scope)?)?;
            if let Some(constraint) = constraint {
                if !matches_constraint(constraint, projected.row(), grant.work)? {
                    continue;
                }
            }
            return Ok(RowStep::Row(projected));
        }
    }
}

struct ScopedSource<'a, 'pin, K, P> {
    read: &'a ScopedRead<'pin>,
    scope: QueryScope,
    visibility: SeekVisibility,
    key: K,
    project: P,
    refused: &'a dyn Fn(CandidateRefusal),
}

impl<K, P> RowSource for ScopedSource<'_, '_, K, P>
where
    K: for<'plan, 'probe> Fn(ReadRequest<'plan, 'probe>) -> Result<IndexKey, PullError>,
    P: Fn(AdmittedRow<'_>, &mut ProjectedRow<'_>, &mut WorkBudget) -> Result<bool, PullError>,
{
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        _: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let contract = request.contract();
        let key = (self.key)(request)?;
        Ok(Box::new(pull_source(
            (self.read, self.scope, self.visibility, self.refused),
            key,
            contract,
            None,
            &self.project,
        )))
    }
}

pub fn matches_constraint(
    constraint: &SeekConstraint,
    row: &PhysicalRow,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    let prefix = match constraint {
        SeekConstraint::Empty => return Ok(false),
        SeekConstraint::Prefix(prefix) | SeekConstraint::Range { prefix, .. } => prefix,
    };
    for (var, value) in prefix {
        budget.charge(1)?;
        if row.value(*var) != Some(value) {
            return Ok(false);
        }
    }
    let SeekConstraint::Range {
        field,
        lower,
        upper,
        ..
    } = constraint
    else {
        return Ok(true);
    };
    let Some(value) = row.value(*field).filter(|value| !value.is_null()) else {
        return Ok(false);
    };
    Ok(within(value, lower, Ordering::Greater, budget)?
        && within(value, upper, Ordering::Less, budget)?)
}

fn within(
    value: &Scalar,
    bound: &Bound<Scalar>,
    direction: Ordering,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    let (bound, inclusive) = match bound {
        Bound::Included(bound) => (bound, true),
        Bound::Excluded(bound) => (bound, false),
        Bound::Unbounded => return Ok(true),
    };
    budget.charge(1)?;
    let relation = value.compare(bound)?;
    Ok(relation == Some(direction) || (inclusive && relation == Some(Ordering::Equal)))
}

pub struct ReadGrant<'a> {
    work: &'a mut WorkBudget,
    retained: FrontierReservation,
}

impl<'a> ReadGrant<'a> {
    pub fn new(work: &'a mut WorkBudget) -> Result<Self, QueryStop> {
        let retained = work.reserve(0)?;
        Ok(Self { work, retained })
    }
}

impl ReadWork for ReadGrant<'_> {
    fn charge_many(&mut self, units: usize) -> Result<(), ScopedReadError> {
        self.work.charge(units).map_err(Into::into)
    }
}

impl ReadBudget for ReadGrant<'_> {
    type Scratch = FrontierReservation;

    fn candidate(&mut self) -> Result<(), ScopedReadError> {
        self.work.candidate().map_err(Into::into)
    }

    fn reserve_scratch(&mut self, bytes: usize) -> Result<Self::Scratch, ScopedReadError> {
        self.work.reserve(bytes).map_err(Into::into)
    }

    fn retain_bytes(&mut self, bytes: usize) -> Result<(), ScopedReadError> {
        self.retained.grow(bytes).map_err(Into::into)
    }
}

pub fn read_error(error: ScopedReadError) -> PullError {
    match error {
        ScopedReadError::Stopped(stop) => stop.into(),
        fault => QueryFault::from(fault).into(),
    }
}

#[cfg(test)]
impl<'pin> ScopedSeek<'pin> {
    pub fn fixture(read: ScopedRead<'pin>, scope: QueryScope) -> Self {
        Self { read, scope }
    }
}
