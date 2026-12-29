use std::cmp::Ordering;
use std::ops::Bound;

use brain_core::{time::Span, EntityId, MemoryId, StatementId};
use brain_metadata::query_access::{
    CandidateRefusal, CitationVisit, CursorItem, IndexKey, ReadAdmission, ReadBudget, ReadWork,
    ScopedRead, ScopedReadError, VisibleClaim, VisibleEntity,
};
use brain_metadata::{VersionId, VersionRow};

use crate::executor::RecordsPhaseSnapshot;
use crate::query::{
    Estimate, FrontierReservation, IdentityType, PhysicalRow, PhysicalRowPlan, QueryScope,
    QueryStop, ReadSource, RelationOccurrence, RowAccessCatalog, RowContract, RowIdentity,
    RowOperator, RowPhysicalRange, Scalar, SeekConstraint, Var, VersionedRow, Witness, WorkBudget,
};

use super::{
    Filters, ProjectedRow, PullError, QueryFault, ReadDomain, ReadRequest, RequiredRowSource,
    RowCursor, RowPull, RowSource, RowStep,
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

    pub fn pull_effective<'a>(
        read: &'a ScopedRead<'_>,
        key: IndexKey,
        contract: &'a RowContract,
        project: impl FnMut(
                AdmittedRow<'_>,
                &mut ProjectedRow<'_>,
                &mut WorkBudget,
            ) -> Result<bool, PullError>
            + 'a,
    ) -> impl RowPull + 'a {
        pull_source(
            (read, contract.scope(), SeekVisibility::Effective, &|_| {}),
            key,
            contract,
            None,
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

/// Result of a single physical probe, including a miss and an abandoned stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeekEnd {
    Exhausted,
    Stopped(QueryStop),
    Faulted,
    Open,
}

#[derive(Clone, Copy, Debug)]
pub struct SeekObservation {
    pub occurrence: RelationOccurrence,
    pub estimate: Estimate,
    pub seeks: usize,
    pub visits: usize,
    pub rejected: usize,
    pub admitted: usize,
    pub witnesses: usize,
    pub peak_frontier_bytes: usize,
    pub end: SeekEnd,
}

struct ObserveSeek<'a> {
    observation: SeekObservation,
    emit: &'a dyn Fn(SeekObservation),
}

impl ObserveSeek<'_> {
    fn stepped(&mut self, result: &Result<RowStep, PullError>, budget: &WorkBudget) {
        self.observation.peak_frontier_bytes = budget.peak_frontier_bytes();
        self.observation.end = match result {
            Ok(RowStep::Stopped(stop)) => SeekEnd::Stopped(*stop),
            Ok(RowStep::Exhausted) => SeekEnd::Exhausted,
            Ok(RowStep::Row(_)) => SeekEnd::Open,
            Err(error) => seek_error(error),
        };
    }
}

impl Drop for ObserveSeek<'_> {
    fn drop(&mut self) {
        (self.emit)(self.observation);
    }
}

/// The storage row and occurrence bounds seen by the required projection.
pub struct ScopedCandidate<'a> {
    source: &'a ReadSource,
    key: IndexKey,
    constraint: Option<&'a SeekConstraint>,
    row: AdmittedRow<'a>,
}

impl<'a> ScopedCandidate<'a> {
    pub fn source(&self) -> &'a ReadSource {
        self.source
    }

    pub fn key(&self) -> IndexKey {
        self.key
    }

    pub fn constraint(&self) -> Option<&'a SeekConstraint> {
        self.constraint
    }

    pub fn row(&self) -> AdmittedRow<'a> {
        self.row
    }
}

/// Required projections bind columns. The source owns every proof coordinate.
pub struct ScopedProjection<'a, 'contract>(&'a mut ProjectedRow<'contract>);

impl ScopedProjection<'_, '_> {
    pub fn push(&mut self, value: &Scalar) -> Result<(), PullError> {
        self.0.push(value)
    }

    pub fn text(&mut self, value: &str) -> Result<(), PullError> {
        self.0.text(value)
    }

    pub fn bytes(&mut self, value: &[u8]) -> Result<(), PullError> {
        self.0.bytes(value)
    }

    pub fn supports_claim_literal(kind: crate::query::ScalarType) -> bool {
        use crate::query::ScalarType;
        matches!(
            kind,
            ScalarType::Text
                | ScalarType::Bytes
                | ScalarType::Integer
                | ScalarType::Float
                | ScalarType::Bool
                | ScalarType::Unsigned
        )
    }

    /// A declared literal column reads the matching scalar type from the exact claim image.
    pub fn claim_literal(&mut self, object: &brain_core::StatementObject) -> Result<(), PullError> {
        use crate::query::{FiniteFloat, ScalarType};
        use brain_core::{StatementObject, StatementValue};

        let ty = self.0.field()?.scalar_type();
        let value = match (ty, object) {
            (ScalarType::Text, StatementObject::Value(StatementValue::Text(text))) => {
                return self.text(text);
            }
            (ScalarType::Bytes, StatementObject::Value(StatementValue::Blob(bytes))) => {
                return self.bytes(bytes);
            }
            (ScalarType::Integer, StatementObject::Value(StatementValue::Integer(value))) => {
                Scalar::Integer(*value)
            }
            (ScalarType::Float, StatementObject::Value(StatementValue::Float(value))) => {
                Scalar::Float(FiniteFloat::new(*value)?)
            }
            (ScalarType::Bool, StatementObject::Value(StatementValue::Bool(value))) => {
                Scalar::Bool(*value)
            }
            (ScalarType::Unsigned, StatementObject::Value(StatementValue::UnixNanos(value))) => {
                Scalar::Unsigned(*value)
            }
            _ => Scalar::Null(ty),
        };
        self.push(&value)
    }
}

/// A checked bridge from the catalog's physical keys to one admitted metadata pin.
pub struct ScopedRowSource<'a, 'pin, P> {
    read: &'a ScopedRead<'pin>,
    catalog: &'a RowAccessCatalog<'a>,
    domain: ReadDomain,
    project: P,
    observe: &'a dyn Fn(SeekObservation),
}

impl<'a, 'pin, P> ScopedRowSource<'a, 'pin, P>
where
    P: Fn(
        ScopedCandidate<'_>,
        &mut ScopedProjection<'_, '_>,
        &mut WorkBudget,
    ) -> Result<bool, PullError>,
{
    pub fn checked(
        scope: QueryScope,
        read: &'a ScopedRead<'pin>,
        catalog: &'a RowAccessCatalog<'a>,
        project: P,
        observe: &'a dyn Fn(SeekObservation),
    ) -> Result<Self, QueryFault> {
        if !catalog.covers_pin(scope, read) {
            return Err(QueryFault::ScopeMismatch);
        }
        Ok(Self {
            read,
            catalog,
            domain: ReadDomain::scoped(scope, read),
            project,
            observe,
        })
    }
}

impl<P> RowSource for ScopedRowSource<'_, '_, P>
where
    P: Fn(
        ScopedCandidate<'_>,
        &mut ScopedProjection<'_, '_>,
        &mut WorkBudget,
    ) -> Result<bool, PullError>,
{
    fn scope(&self) -> QueryScope {
        self.domain.scope()
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let contract = request.contract();
        let source = request.source();
        let constraint = request.logical_constraint();
        if contract.scope() != self.scope() || contract.occurrences() != [source.occurrence()] {
            return Err(QueryFault::ScopeMismatch.into());
        }
        let mut trace = ObserveSeek {
            observation: SeekObservation {
                occurrence: source.occurrence(),
                estimate: request.estimate(),
                seeks: 0,
                visits: 0,
                rejected: 0,
                admitted: 0,
                witnesses: 0,
                peak_frontier_bytes: budget.peak_frontier_bytes(),
                end: SeekEnd::Open,
            },
            emit: self.observe,
        };
        let range = self
            .catalog
            .resolve(source, request.constraint(), request.lookup());
        let Some(range) = range else {
            trace.observation.end = SeekEnd::Faulted;
            return Err(QueryFault::UncoveredDomain.into());
        };
        // An impossible typed prefix still consumes a probe, including its miss.
        let cursor = match range {
            RowPhysicalRange::Empty => budget.charge(1).map(|()| None).map_err(PullError::from),
            RowPhysicalRange::Key(key) => self
                .read
                .cursor(key, &mut ReadGrant::new(budget)?)
                .map(Some)
                .map_err(read_error),
        };
        let mut cursor = match cursor {
            Ok(cursor) => {
                trace.observation.seeks = 1;
                cursor
            }
            Err(error) => {
                trace.observation.end = seek_error(&error);
                return Err(error);
            }
        };
        Ok(Box::new(move |budget: &mut WorkBudget| {
            let result = match (range, cursor.as_mut()) {
                (RowPhysicalRange::Key(key), Some(cursor)) => self.pull_required(
                    (source, contract, constraint, key),
                    |grant| cursor.next(grant),
                    &mut trace.observation,
                    budget,
                ),
                _ => Ok(RowStep::Exhausted),
            };
            trace.stepped(&result, budget);
            result
        }))
    }
}

impl<P> ScopedRowSource<'_, '_, P>
where
    P: Fn(
        ScopedCandidate<'_>,
        &mut ScopedProjection<'_, '_>,
        &mut WorkBudget,
    ) -> Result<bool, PullError>,
{
    fn pull_required(
        &self,
        (source, contract, constraint, key): (
            &ReadSource,
            &RowContract,
            Option<&SeekConstraint>,
            IndexKey,
        ),
        mut next: impl FnMut(&mut ReadGrant<'_>) -> Result<CursorItem, ScopedReadError>,
        counts: &mut SeekObservation,
        budget: &mut WorkBudget,
    ) -> Result<RowStep, PullError> {
        loop {
            let before = budget.remaining_rows();
            let mut grant = ReadGrant::new(budget)?;
            let item = next(&mut grant);
            counts.visits += before - grant.work.remaining_rows();
            let item = item.map_err(read_error)?;
            let admitted = match &item {
                CursorItem::Claim(row) => AdmittedRow::Claim(row),
                CursorItem::Entity(row) => AdmittedRow::Entity(row),
                CursorItem::Refused(CandidateRefusal::UnavailableSources) => {
                    counts.rejected += 1;
                    return Err(QueryFault::SourceRead.into());
                }
                CursorItem::Refused(_) => {
                    counts.rejected += 1;
                    continue;
                }
                CursorItem::Exhausted => return Ok(RowStep::Exhausted),
                CursorItem::Stopped(stop) => return Ok(RowStep::Stopped(*stop)),
            };
            grant.work.charge(contract.shape().fields().len())?;
            let mut project = ProjectedRow::new(contract, grant.work)?;
            let candidate = ScopedCandidate {
                source,
                key,
                constraint,
                row: admitted,
            };
            if !(self.project)(candidate, &mut ScopedProjection(&mut project), grant.work)?
                || !self.catalog.rechecks(source, key, |var| project.value(var))
            {
                counts.rejected += 1;
                continue;
            }
            if let Some(constraint) = constraint {
                if !matches_bounds(constraint, |var| project.value(var), grant.work)? {
                    counts.rejected += 1;
                    continue;
                }
            }
            let identity = admitted.identity(self.scope())?;
            let RowIdentity::Stored(version) = identity else {
                return Err(QueryFault::InvalidVersion.into());
            };
            let occurrence = source.occurrence();
            match admitted {
                AdmittedRow::Claim(claim) => {
                    match claim_proof(
                        self.read,
                        claim,
                        occurrence,
                        version,
                        &mut project,
                        &mut grant,
                    )? {
                        Some(witnesses) => counts.witnesses += witnesses,
                        None => {
                            counts.rejected += 1;
                            continue;
                        }
                    }
                }
                AdmittedRow::Entity(_) => {
                    project.witness(Witness::stored(occurrence, version), grant.work)?;
                    counts.witnesses += 1;
                }
            }
            let row = project.finish(identity)?;
            counts.admitted += 1;
            return Ok(RowStep::Row(row));
        }
    }
}

impl<P> RequiredRowSource for ScopedRowSource<'_, '_, P>
where
    P: Fn(
        ScopedCandidate<'_>,
        &mut ScopedProjection<'_, '_>,
        &mut WorkBudget,
    ) -> Result<bool, PullError>,
{
    fn read_domain(&self) -> ReadDomain {
        self.domain
    }

    fn validate_witness(&self, witness: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
        let mut grant = ReadGrant::new(budget)?;
        for version in std::iter::once(witness.row()).chain(witness.source()) {
            validate_version(self.read, self.scope(), version, &mut grant)?;
        }
        Ok(())
    }
}

pub fn validate_scoped_witness(
    read: &ScopedRead<'_>,
    scope: QueryScope,
    witness: Witness,
    budget: &mut WorkBudget,
) -> Result<(), PullError> {
    let row = witness.row();
    if row.scope != scope || witness.source().is_some_and(|source| source.scope != scope) {
        return Err(QueryFault::ScopeMismatch.into());
    }
    let mut grant = ReadGrant::new(budget)?;
    if witness.source().is_some() {
        reopen_cited_witness(read, witness, &mut grant)?;
        return Ok(());
    }
    validate_version(read, scope, row, &mut grant)
}

pub fn reopen_cited_witness(
    read: &ScopedRead<'_>,
    witness: Witness,
    grant: &mut ReadGrant<'_>,
) -> Result<(VisibleClaim, brain_metadata::tables::memory::MemoryMetadata), PullError> {
    let row = witness.row();
    let source = witness.source().ok_or(QueryFault::InvalidVersion)?;
    if row.kind != IdentityType::Claim || source.kind != IdentityType::Memory {
        return Err(QueryFault::InvalidVersion.into());
    }
    let memory = MemoryId::from_be_bytes(source.id);
    let source = source_at_version(read, source, grant)?.ok_or(QueryFault::InvalidVersion)?;
    let claim = claim_at_version(read, row, Some(memory), grant)?;
    if let Some(span) = witness.span() {
        let mut matched = false;
        for citation in claim.row().listed_citations() {
            grant.work.charge(1)?;
            if citation.memory_id() == memory
                && citation.start() == span.start()
                && citation.end() == span.end()
            {
                matched = true;
                break;
            }
        }
        if !matched {
            return Err(QueryFault::InvalidVersion.into());
        }
    }
    Ok((claim, source))
}

fn validate_version(
    read: &ScopedRead<'_>,
    scope: QueryScope,
    row: VersionedRow,
    grant: &mut ReadGrant<'_>,
) -> Result<(), PullError> {
    if row.scope != scope {
        return Err(QueryFault::ScopeMismatch.into());
    }
    let version_row = match row.kind {
        IdentityType::Claim => VersionRow::Statement(StatementId::from_bytes(row.id)),
        IdentityType::Entity => VersionRow::Entity(EntityId::from_bytes(row.id)),
        IdentityType::Memory => VersionRow::Memory(MemoryId::from_be_bytes(row.id)),
        _ => return Err(QueryFault::UncoveredDomain.into()),
    };
    if read
        .visible_version(version_row, grant)
        .map_err(read_error)?
        .is_none_or(|selected| selected.recorded_from() != row.recorded_from)
    {
        return Err(QueryFault::InvalidVersion.into());
    }
    Ok(())
}

pub fn source_at_version(
    read: &ScopedRead<'_>,
    source: VersionedRow,
    budget: &mut impl ReadBudget,
) -> Result<Option<brain_metadata::tables::memory::MemoryMetadata>, PullError> {
    if source.kind != IdentityType::Memory
        || source.scope.identity().space() != read.scope().space()
        || read
            .generation()
            .is_some_and(|owner| owner != source.scope.identity())
    {
        return Err(QueryFault::InvalidVersion.into());
    }
    let id = MemoryId::from_be_bytes(source.id);
    match read.required_source(id, budget).map_err(read_error)? {
        Some((selected, row)) if selected.recorded_from() == source.recorded_from => Ok(Some(row)),
        Some(_) => Err(QueryFault::InvalidVersion.into()),
        None => Ok(None),
    }
}

/// Reopen the precise primary version under the same pin, optionally checking a citation.
pub fn claim_at_version(
    read: &ScopedRead<'_>,
    row: VersionedRow,
    citing: Option<MemoryId>,
    budget: &mut impl ReadBudget,
) -> Result<VisibleClaim, PullError> {
    if row.kind != IdentityType::Claim
        || row.scope.identity().space() != read.scope().space()
        || read
            .generation()
            .is_some_and(|owner| owner != row.scope.identity())
    {
        return Err(QueryFault::InvalidVersion.into());
    }
    let id = StatementId::from_bytes(row.id);
    let key = citing.map_or(IndexKey::Claim(id), IndexKey::Source);
    match read
        .claim(key, id, Some(row.recorded_from), budget)
        .map_err(read_error)?
    {
        CursorItem::Claim(claim) => Ok(claim),
        _ => Err(QueryFault::InvalidVersion.into()),
    }
}

fn seek_error(error: &PullError) -> SeekEnd {
    match error {
        PullError::Stopped(stop) => SeekEnd::Stopped(*stop),
        PullError::Fault(_) => SeekEnd::Faulted,
    }
}

/// Proof retains every admitted source version and its stored byte coordinates.
fn claim_proof(
    read: &ScopedRead<'_>,
    claim: &VisibleClaim,
    occurrence: RelationOccurrence,
    version: VersionedRow,
    projected: &mut ProjectedRow<'_>,
    grant: &mut ReadGrant<'_>,
) -> Result<Option<usize>, PullError> {
    let mut spans = super::scratch::Scratch::default();
    for citation in claim.row().listed_citations() {
        grant.work.charge(1)?;
        let span =
            Span::new(citation.start(), citation.end()).map_err(|_| QueryFault::InvalidVersion)?;
        spans.push((citation.memory_id(), span), grant.work)?;
    }
    let len = spans.len();
    if len > 1 {
        grant
            .work
            .charge(len.saturating_mul((len - 1).ilog2() as usize + 1))?;
        spans.sort_unstable_by_key(|(id, span)| (id.to_be_bytes(), span.start(), span.end()));
    }
    let mut witnesses = 0;
    let mut write_error = Ok(());
    let visit = read.visit_citations(claim, grant, |coordinates, grant| {
        let VersionRow::Memory(id) = coordinates.source().row() else {
            return Err(ScopedReadError::WitnessMismatch);
        };
        let source = VersionedRow {
            scope: version.scope,
            kind: IdentityType::Memory,
            id: id.to_be_bytes(),
            recorded_from: coordinates.source().recorded_from(),
        };
        if len != 0 {
            grant.work.charge(len.ilog2() as usize + 1)?;
        }
        let first = spans.partition_point(|(memory, _)| memory.to_be_bytes() < source.id);
        let spans = spans[first..]
            .iter()
            .take_while(|(memory, _)| *memory == id);
        let mut spans = spans.map(|(_, span)| Some(*span)).peekable();
        let absent_span = spans.peek().is_none().then_some(None).into_iter();
        for span in absent_span.chain(spans) {
            let witness = Witness::cited(occurrence, version, source, span)
                .map_err(|_| ScopedReadError::WitnessMismatch)?;
            if let Err(error) = projected.witness(witness, grant.work) {
                write_error = Err(error);
                return Err(ScopedReadError::WitnessMismatch);
            }
            witnesses += 1;
        }
        Ok(())
    });
    write_error?;
    match visit.map_err(read_error)? {
        CitationVisit::Exhausted { admitted: 0 } => {
            projected.witness(Witness::stored(occurrence, version), grant.work)?;
            Ok(Some(1))
        }
        CitationVisit::Exhausted { .. } => Ok(Some(witnesses)),
        CitationVisit::Denied => Ok(None),
    }
}

pub fn matches_constraint(
    constraint: &SeekConstraint,
    row: &PhysicalRow,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    matches_bounds(constraint, |var| row.value(var), budget)
}

fn matches_bounds<'a>(
    constraint: &SeekConstraint,
    value_at: impl Fn(Var) -> Option<&'a Scalar>,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    let prefix = match constraint {
        SeekConstraint::Empty => return Ok(false),
        SeekConstraint::Prefix(prefix) | SeekConstraint::Range { prefix, .. } => prefix,
    };
    for (var, value) in prefix {
        budget.charge(1)?;
        if value_at(*var) != Some(value) {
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
    let Some(value) = value_at(*field).filter(|value| !value.is_null()) else {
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

    pub fn into_reservation(self) -> FrontierReservation {
        self.retained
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
