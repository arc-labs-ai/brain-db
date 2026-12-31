use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use brain_core::time::Span;
use brain_metadata::RecordStamp;

use super::budget::{Estimate, OperatorBudget};
use super::logical::{
    BindingError, IdentityType, ReadSource, RelationOccurrence, RowContract, RowOperator,
    RowPlanError, RowShape, Scalar, SeekConstraint, Var,
};
use super::scope::{BoundQuery, QueryScope, RowPredicateSummary};
use super::vector_access::VectorAccess;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessStrategy {
    /// The memory-vector lane, read by the path the plan chose from the space's statistics.
    Vector(VectorAccess),
    GenerationPostings,
    StatementPostings,
    Graph,
    Claim,
}

/// Each input in a physical plan belongs to the same authorized generation.
#[derive(Debug, Eq, PartialEq)]
pub enum PhysicalPlan {
    Access(PhysicalAccess),
    Unary(PhysicalUnary),
    Fuse(PhysicalFuse),
    Rows(Box<PhysicalRowPlan>),
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalAccess {
    scope: QueryScope,
    strategy: AccessStrategy,
    budget: OperatorBudget,
    estimate: Estimate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnaryOperator {
    Filter(RowPredicateSummary),
    SingleLaneRrf { rrf_k: NonZeroU32 },
    Limit(NonZeroUsize),
    Hydrate { include_edges: bool },
    TxnOverlay,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalUnary {
    scope: QueryScope,
    fusion_k: Option<NonZeroU32>,
    input: Box<PhysicalPlan>,
    operator: UnaryOperator,
    budget: OperatorBudget,
    estimate: Estimate,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalFuse {
    scope: QueryScope,
    inputs: Box<[PhysicalPlan]>,
    rrf_k: NonZeroU32,
    budget: OperatorBudget,
    estimate: Estimate,
}

/// Bounded ranked source fusion over already admitted lane streams.
#[derive(Clone, Copy)]
pub struct RankedFusion {
    k: u32,
    candidates: usize,
}

impl RankedFusion {
    pub const fn new(k: u32, candidates: usize) -> Self {
        Self { k, candidates }
    }

    pub const fn smoothing(self) -> u32 {
        self.k
    }

    pub const fn candidates(self) -> usize {
        self.candidates
    }
}

/// Runtime access accepted by the occurrence projection.
#[derive(Clone, Copy)]
pub enum OccurrenceAccess {
    /// Read witnesses of the ranked seeds.
    Witnesses,
    /// Probe adjacency of bound operands and ranked seeds.
    Adjacency { fanout: usize, candidates: usize },
}

/// The execution choice keeps the logical operator's binding and witness contract.
#[derive(Debug, Default, Eq, PartialEq)]
pub enum RowStrategy {
    #[default]
    Direct,
    Access(RowAccess),
    Join(JoinAccess),
    Expand(ExpansionAccess),
}

#[derive(Debug, Eq, PartialEq)]
pub struct RowAccess {
    source: ReadSource,
    seek: Option<SeekConstraint>,
}

impl RowAccess {
    fn new(source: ReadSource, seek: Option<SeekConstraint>) -> Self {
        Self { source, seek }
    }

    pub fn source(&self) -> &ReadSource {
        &self.source
    }

    pub fn seek(&self) -> Option<&SeekConstraint> {
        self.seek.as_ref()
    }
}

/// A runtime prefix seek. Bound keys follow the static equalities in index order.
/// The original input's constraints and predicates still apply to every candidate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowLookup {
    source: ReadSource,
    prefix: Box<[(Var, Scalar)]>,
    keys: Box<[Var]>,
}

impl RowLookup {
    fn new(source: ReadSource, prefix: Box<[(Var, Scalar)]>, keys: Box<[Var]>) -> Self {
        Self {
            source,
            prefix,
            keys,
        }
    }

    pub fn source(&self) -> &ReadSource {
        &self.source
    }

    pub fn prefix(&self) -> &[(Var, Scalar)] {
        &self.prefix
    }

    pub fn keys(&self) -> &[Var] {
        &self.keys
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum InputSide {
    Left,
    Right,
}

#[derive(Debug, Eq, PartialEq)]
pub enum JoinAccess {
    NestedLoop { outer: InputSide },
    Indexed { outer: InputSide, lookup: RowLookup },
    Merge,
    Hash { build: InputSide },
}

#[derive(Debug, Eq, PartialEq)]
pub enum ExpansionAccess {
    /// Follow logical direction. With no lookup, replay the relation for each endpoint.
    FromSeed { lookup: Option<RowLookup> },
    /// Match the independently bound terminal against the original seed stream.
    FromTerminal { terminal: Scalar, lookup: RowLookup },
    /// Join the partial paths at a shared endpoint, preserving every witness prefix.
    /// Simple paths must also be disjoint across the split except at that endpoint.
    Split {
        terminal: Scalar,
        seed: RowLookup,
        reverse: RowLookup,
        seed_depth: usize,
    },
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalRowPlan {
    operator: RowOperator,
    inputs: Box<[Self]>,
    contract: RowContract,
    budget: OperatorBudget,
    estimate: Estimate,
    fusion_k: Option<NonZeroU32>,
    strategy: RowStrategy,
    work: Option<u64>,
    frontier_bytes: Option<u64>,
    estimated_seeks: Option<u64>,
    estimated_visits: Option<u64>,
    estimated_fanout: Option<u64>,
}

impl PhysicalRowPlan {
    pub fn new(
        scope: QueryScope,
        operator: RowOperator,
        inputs: Vec<Self>,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, RowPlanError> {
        let contract = operator.contract(
            scope,
            &inputs.iter().map(Self::contract).collect::<Vec<_>>(),
        )?;
        let fusion_k = if let RowOperator::Fuse { rrf_k, .. } = &operator {
            Some(*rrf_k)
        } else {
            inputs.iter().find_map(|input| input.fusion_k)
        };
        Ok(Self {
            operator,
            inputs: inputs.into_boxed_slice(),
            contract,
            budget,
            estimate,
            fusion_k,
            strategy: RowStrategy::Direct,
            work: None,
            frontier_bytes: None,
            estimated_seeks: None,
            estimated_visits: None,
            estimated_fanout: None,
        })
    }

    fn with_choice(
        mut self,
        strategy: RowStrategy,
        work: Option<u64>,
        frontier_bytes: Option<u64>,
    ) -> Self {
        if let RowStrategy::Access(access) = &strategy {
            if access.seek() != Some(&SeekConstraint::Empty) {
                self.contract = self.contract.with_read_order(access.source());
            }
        }
        self.strategy = strategy;
        self.work = work;
        self.frontier_bytes = frontier_bytes;
        self
    }

    fn with_access_estimates(
        mut self,
        estimated_seeks: Option<u64>,
        estimated_visits: Option<u64>,
        estimated_fanout: Option<u64>,
    ) -> Self {
        self.estimated_seeks = estimated_seeks;
        self.estimated_visits = estimated_visits;
        self.estimated_fanout = estimated_fanout;
        self
    }

    pub fn strategy(&self) -> &RowStrategy {
        &self.strategy
    }

    pub fn estimated_work(&self) -> Option<u64> {
        self.work
    }

    pub fn estimated_frontier_bytes(&self) -> Option<u64> {
        self.frontier_bytes
    }

    pub fn estimated_seeks(&self) -> Option<u64> {
        self.estimated_seeks
    }

    pub fn estimated_visits(&self) -> Option<u64> {
        self.estimated_visits
    }

    pub fn estimated_fanout(&self) -> Option<u64> {
        self.estimated_fanout
    }

    pub fn operator(&self) -> &RowOperator {
        &self.operator
    }

    pub fn inputs(&self) -> &[Self] {
        &self.inputs
    }

    pub fn contract(&self) -> &RowContract {
        &self.contract
    }

    pub fn budget(&self) -> OperatorBudget {
        self.budget
    }

    pub fn estimate(&self) -> Estimate {
        self.estimate
    }
}

/// The scoped row image that supplied a binding or a witness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VersionedRow {
    pub scope: QueryScope,
    pub kind: IdentityType,
    pub id: [u8; 16],
    pub recorded_from: RecordStamp,
}

impl Hash for VersionedRow {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.scope.hash(state);
        self.kind.hash(state);
        self.id.hash(state);
        self.recorded_from.recorded_at().hash(state);
        self.recorded_from.wal_order().hash(state);
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowIdentity {
    Stored(VersionedRow),
    /// Canonical identity of a composite, reduced or synthetic row within this scope.
    Derived(Box<[u8]>),
}

/// An arena-local handle to evidence for the physical row's scope.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ProvenanceHandle(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Witness {
    occurrence: RelationOccurrence,
    row: VersionedRow,
    citation: Option<(VersionedRow, Option<Span>)>,
}

impl Witness {
    pub fn new(
        occurrence: RelationOccurrence,
        row: VersionedRow,
        source: VersionedRow,
        span: Span,
    ) -> Result<Self, PhysicalRowError> {
        Self::cited(occurrence, row, source, Some(span))
    }

    pub fn stored(occurrence: RelationOccurrence, row: VersionedRow) -> Self {
        Self {
            occurrence,
            row,
            citation: None,
        }
    }

    pub fn reference(
        occurrence: RelationOccurrence,
        row: VersionedRow,
        source: VersionedRow,
    ) -> Result<Self, PhysicalRowError> {
        Self::cited(occurrence, row, source, None)
    }

    pub fn cited(
        occurrence: RelationOccurrence,
        row: VersionedRow,
        source: VersionedRow,
        span: Option<Span>,
    ) -> Result<Self, PhysicalRowError> {
        if row.scope != source.scope {
            return Err(PhysicalRowError::ScopeMismatch);
        }
        if source.kind != IdentityType::Memory {
            return Err(PhysicalRowError::InvalidSource);
        }
        Ok(Self {
            occurrence,
            row,
            citation: Some((source, span)),
        })
    }

    pub fn occurrence(self) -> RelationOccurrence {
        self.occurrence
    }

    pub fn row(self) -> VersionedRow {
        self.row
    }

    pub fn source(self) -> Option<VersionedRow> {
        self.citation.map(|(source, _)| source)
    }

    pub fn span(self) -> Option<Span> {
        self.citation.and_then(|(_, span)| span)
    }

    /// Coordinate order within a pin, independent of source enumeration order.
    pub fn compare_at_pin(self, other: Self) -> Ordering {
        let version = |row: VersionedRow| (row.kind as u8, row.id, row.recorded_from);
        let citation = |(row, span): (VersionedRow, Option<Span>)| {
            (version(row), span.map(|span| (span.start(), span.end())))
        };
        self.occurrence
            .cmp(&other.occurrence)
            .then_with(|| version(self.row).cmp(&version(other.row)))
            .then_with(|| {
                self.citation
                    .map(citation)
                    .cmp(&other.citation.map(citation))
            })
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalRow {
    scope: QueryScope,
    identity: RowIdentity,
    shape: Arc<RowShape>,
    values: Box<[Scalar]>,
    provenance: Option<ProvenanceHandle>,
}

impl PhysicalRow {
    /// The adapter supplies exact values in the contract's variable-slot order.
    pub fn new(
        contract: &RowContract,
        identity: RowIdentity,
        values: Box<[Scalar]>,
        provenance: Option<ProvenanceHandle>,
    ) -> Result<Self, PhysicalRowError> {
        let scope = contract.scope();
        if matches!(&identity, RowIdentity::Stored(row) if row.scope != scope) {
            return Err(PhysicalRowError::ScopeMismatch);
        }
        let shape = contract.shape();
        if shape.fields().len() != values.len() {
            return Err(PhysicalRowError::Arity);
        }
        for (field, value) in shape.fields().iter().zip(&values) {
            field.check(value)?;
        }
        Ok(Self {
            scope,
            identity,
            shape: Arc::clone(shape),
            values,
            provenance,
        })
    }

    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn identity(&self) -> &RowIdentity {
        &self.identity
    }

    pub fn shape(&self) -> &RowShape {
        &self.shape
    }

    pub fn values(&self) -> &[Scalar] {
        &self.values
    }

    pub fn value(&self, var: Var) -> Option<&Scalar> {
        self.shape.position(var).ok().map(|slot| &self.values[slot])
    }

    pub fn provenance(&self) -> Option<ProvenanceHandle> {
        self.provenance
    }

    pub fn with_provenance(mut self, handle: Option<ProvenanceHandle>) -> Self {
        self.provenance = handle;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PhysicalRowError {
    #[error(transparent)]
    Binding(#[from] BindingError),
    #[error("row image and source must belong to the same space generation")]
    ScopeMismatch,
    #[error("evidence must refer to a version of a source memory")]
    InvalidSource,
    #[error("row width differs from its plan contract")]
    Arity,
}

impl PhysicalPlan {
    pub fn leaf(
        bound: &BoundQuery,
        scope: QueryScope,
        strategy: AccessStrategy,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if scope != bound.scope() {
            return Err(PhysicalPlanError::ScopeMismatch);
        }
        Ok(Self::Access(PhysicalAccess {
            scope,
            strategy,
            budget,
            estimate,
        }))
    }

    pub fn unary(
        input: Self,
        operator: UnaryOperator,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if matches!(input, Self::Rows(_)) {
            return Err(PhysicalPlanError::IncompatibleInput);
        }
        let (scope, input_fusion, _, _) = input.properties();
        let fusion_k = match operator {
            UnaryOperator::SingleLaneRrf { rrf_k } => Some(rrf_k),
            _ => input_fusion,
        };
        Ok(Self::Unary(PhysicalUnary {
            scope,
            fusion_k,
            input: Box::new(input),
            operator,
            budget,
            estimate,
        }))
    }

    pub fn fuse(
        inputs: Vec<Self>,
        rrf_k: NonZeroU32,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if !(2..=4).contains(&inputs.len()) {
            return Err(PhysicalPlanError::InvalidFuseInputCount);
        }
        if inputs.iter().any(|input| matches!(input, Self::Rows(_))) {
            return Err(PhysicalPlanError::IncompatibleInput);
        }
        let scope = inputs[0].scope();
        if inputs.iter().any(|input| input.scope() != scope) {
            return Err(PhysicalPlanError::ScopeMismatch);
        }
        Ok(Self::Fuse(PhysicalFuse {
            scope,
            inputs: inputs.into_boxed_slice(),
            rrf_k,
            budget,
            estimate,
        }))
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.properties().0
    }

    /// The first fusion or single-lane rank constant below this node.
    #[must_use]
    pub fn fusion_k(&self) -> Option<NonZeroU32> {
        self.properties().1
    }

    #[must_use]
    pub fn budget(&self) -> OperatorBudget {
        self.properties().2
    }

    #[must_use]
    pub fn estimate(&self) -> Estimate {
        self.properties().3
    }

    fn properties(&self) -> (QueryScope, Option<NonZeroU32>, OperatorBudget, Estimate) {
        match self {
            Self::Access(node) => (node.scope, None, node.budget, node.estimate),
            Self::Unary(node) => (node.scope, node.fusion_k, node.budget, node.estimate),
            Self::Fuse(node) => (node.scope, Some(node.rrf_k), node.budget, node.estimate),
            Self::Rows(node) => (
                node.contract().scope(),
                node.fusion_k,
                node.budget(),
                node.estimate(),
            ),
        }
    }
}

impl PhysicalAccess {
    #[must_use]
    pub fn strategy(&self) -> AccessStrategy {
        self.strategy
    }
}

impl PhysicalUnary {
    #[must_use]
    pub fn input(&self) -> &PhysicalPlan {
        &self.input
    }

    #[must_use]
    pub fn operator(&self) -> UnaryOperator {
        self.operator
    }
}

impl PhysicalFuse {
    #[must_use]
    pub fn inputs(&self) -> &[PhysicalPlan] {
        &self.inputs
    }

    #[must_use]
    pub fn rrf_k(&self) -> NonZeroU32 {
        self.rrf_k
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PhysicalPlanError {
    #[error("physical operator scope differs from the query scope")]
    ScopeMismatch,
    #[error("physical fusion requires between two and four lanes")]
    InvalidFuseInputCount,
    #[error("ranked recall operators require ranked recall inputs")]
    IncompatibleInput,
}

#[cfg(test)]
#[path = "physical_tests.rs"]
mod tests;

#[path = "lower.rs"]
mod lower;
pub use lower::{
    ClaimLane, ClaimedRecall, ExactRecallLoweringError, ExactRecallPlan, PlannedRecall,
    UnsupportedShape, EXACT_RECALL_BUDGET,
};

#[path = "row_lower.rs"]
mod row_lower;
pub use row_lower::{lower_required_rows, GrantedRowPlan, RowLoweringError};

#[cfg(test)]
#[path = "execute/relational_tests.rs"]
mod relational_execution_tests;
