//! Query planning values for one authorized space generation.

mod budget;
mod execute;
mod explain;
mod expressions;
mod logical;
mod physical;
mod scope;
mod stats;
mod vector_access;

pub use crate::recall_limits::{GRAPH_DEPTH, GRAPH_FANOUT, MAX_RECALL_RESULTS};
pub use budget::{
    Estimate, FrontierReservation, IncompleteReason, IncompleteReasons, OperatorBudget,
    OperatorMetrics, QueryBudget, QueryBudgetError, QueryStop, WorkBudget,
};
pub use execute::{
    attach_reach, claim_at_version, entity_occurrences, execute_rows, fuse_admitted,
    present_alternatives, present_row_plan, present_rows, read_error, source_at_version,
    validate_scoped_witness, AdmittedRow, Completion, EventAdjacency, PagePosition, ProjectedRow,
    PullError, PulledRow, QueryFault, Reach, ReachAdmission, ReadGrant, ReadRequest, RowCursor,
    RowPull, RowSource, RowStep, ScopedCandidate, ScopedProjection, ScopedRowSource, ScopedSeek,
    SeekEnd, SeekObservation,
};
pub use execute::{
    execute_required_rows, refuse_required_rows, ApproximateCoverage, Approximation,
    BranchFrontier, BranchId, ExhaustionCertificate, IncompleteCause, ProofDisplay,
    ReadDeclaration, ReadDomain, ReadFailure, ReadOutcome, ReadPinIdentity, ReadStatus,
    RequiredBranch, RequiredProofEvent, RequiredRowSource, RowConsumption,
};
pub use execute::{
    AnswerAmbiguity, AnswerAtom, AnswerDelivery, AnswerDeliveryFailure, AnswerDerivation,
    AnswerDisposition, AnswerInsufficiency, AnswerNegativeRule, AnswerOccurrence, AnswerProjector,
    AnswerProof, AnswerProofSource, AnswerRecords, AnswerReductionGroup, AnswerResolution,
    AnswerWitness, AnswerWitnessImage, ClaimProofCoordinates, CompleteAnswer, CompleteAnswerProof,
    InterpretationId, ProofValidity, ResolutionFault, ScopedAnswerProofSource, SupportedAbstention,
};
pub use execute::{sort_by, Scratch, Table};
pub use logical::*;
pub use physical::{lower_required_rows, GrantedRowPlan, UnsupportedShape};
pub use physical::{
    AccessStrategy, ClaimLane, ClaimedRecall, ExactRecallLoweringError, ExactRecallPlan,
    ExpansionAccess, InputSide, JoinAccess, OccurrenceAccess, PhysicalAccess, PhysicalFuse,
    PhysicalPlan, PhysicalPlanError, PhysicalRow, PhysicalRowError, PhysicalRowPlan, PhysicalUnary,
    PlannedRecall, ProvenanceHandle, RankedFusion, RowAccess, RowIdentity, RowLookup,
    RowLoweringError, RowStrategy, UnaryOperator, VersionedRow, Witness, EXACT_RECALL_BUDGET,
};
pub use scope::*;
pub use stats::{
    LexicalState, PinnedRowStats, RowAccessBounds, RowAccessCatalog, RowAccessKey,
    RowPhysicalRange, RowStatistics, SpaceCounts, SpacePlanContext, SpaceStats, SpaceStatsError,
    VectorResidency,
};
pub use vector_access::{
    lists_for_target, AdmittedRows, AnnRefusal, AnnRoom, AnnState, ByteCost, CacheTemperature,
    IndexRequest, IvfAccess, IvfCosts, IvfReady, PredicateMatches, RecallTarget, RescoreDepth,
    VectorAccess, VectorAccessStats, VectorCosts, VectorPath, VectorRegime, VectorTier,
    VECTOR_CANDIDATES,
};

#[cfg(test)]
#[path = "lower_tests.rs"]
mod lower_tests;

#[cfg(test)]
#[path = "lower_reserve_tests.rs"]
mod lower_reserve_tests;
