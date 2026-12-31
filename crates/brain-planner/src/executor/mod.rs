//! Executor side of the planner.
//!
//! Read-only and non-write paths: plan, reason, path. Plus
//! the WriterHandle trait + WriterError + EdgeOutcome /
//! ForgetOutcome that wire handlers use for outcome classification.
//! Writes are owned by `brain_ops::RealWriterHandle::submit(Write)`.

mod adaptive_cost;
pub mod analogical;
pub mod claim_text;
pub mod context;
pub mod error;
mod evidence;
mod ivf_probe;
mod path;
mod query_context;
pub mod reason;
mod reasoning_read;
mod recall_trace;
mod resident_event_query;
mod resident_exact_recall_sets;
mod resident_hype_scorer;
mod resident_question_subject_scorer;
mod resident_read_page;
mod resident_space_links;
mod resident_space_records;
mod resident_space_vectors;
mod resident_statement_vector_scorer;
pub mod result;
mod space_access;
mod space_store_budget;
pub mod stance;
mod statement_vector_codec;
mod vector_access_costs;
mod vector_cache;
pub mod writer;

pub use crate::query::PagePosition;
pub use context::{
    BackfillControl, ExecutorContext, PendingMemorySnapshot, SharedMetadataDb, TxnSnapshot,
};
pub use error::ExecError;
pub use ivf_probe::{
    ChunkRead, Done, ExactSimilarities, ListStep, ListsRead, Planned, ProbeCandidates, ProbeError,
    ProbeOutcome, ProbeSamples, RerankRows, RerankStep, Reranking, RoundTiming, RowRead,
    RowRefused, RowsRead,
};
pub use path::{execute_path, execute_path_stream, path_stream};
pub use query_context::{ExecutionContext, QueryDeadline, QueryExecutionError, QueryInterrupted};
pub use reason::{execute_reason, execute_reason_stream, infer, infer_stream, reason_stream};
pub use reasoning_read::{ReasoningContext, ReasoningRead, ResidentReasoning};
pub use recall_trace::{RecallTraceSink, RecallTraceStage, TraceBudget, TraceLimits, TraceRow};
pub use resident_event_query::{
    execute_event_query, BoundEventProof, EventIncompleteReason, EventOperatorError,
    EventOperatorOutcome, EventPageValue,
};
pub use resident_exact_recall_sets::{
    execute_exact_set, member_sets, recall_sets, ExactSetRows, MemberListing, RecallSets,
    RecallSetsError, RecalledSet,
};
pub use resident_hype_scorer::ResidentHypeScorer;
pub use resident_question_subject_scorer::{QuestionSubjectScorer, QUESTION_SUBJECT_LANE};
pub use resident_read_page::{
    coverage_assembly, execute_bound_read_page, execute_read_page, PageAccessError,
    PageAccessPhase, PageBinding, PageFault, PageIncomplete, PageOutcome, PageRequest,
    ReadContinuation, ReadPage,
};
pub use resident_space_links::{
    plan_space_links, propose_space_links, PlannedSpaceLinks, SpaceLinkPlan,
};
#[cfg(feature = "proof-test-observer")]
pub use resident_space_records::install_required_cue_proof_observer;
pub use resident_space_records::statement_lanes;
pub use resident_space_records::{
    BuildTicket, CheckedAnswer, CheckedAnswerCount, CheckedAnswerIncomplete, CheckedAnswerValue,
    ClaimOutcome, ClosedSpaceRecords, CoveredLexicalRead, DrainingSpaceRecords, EvidenceOmissions,
    ExactRecallInputs, ExactRecallMetrics, ExactRecallOutput, FacetBuildJob, FacetBuildTicket,
    FacetPredicate, FinishedTermSummary, HitRowSource, KindSet, MatchFacet, PathEdge, PathEvidence,
    PinnedRecordsSnapshot, PlannedSpaceRecall, PlanningCounts, PremiseUncertainty, PremiseWitness,
    PreparedVectorLane, ProcessLexicalAnalyzer, RecallEvidence, RecallLaneMetrics, RecallPlanning,
    RecallReadPolicy, RecallSnapshot, RecalledWalk, RecordsFrontier, RecordsPhaseSnapshot,
    RequiredCoverage, RequiredPremiseVerdict, RequiredPremises, RequiredResidentReadError,
    ResidentMemoryLifecycle, ResidentMemorySnapshot, ResidentProofDisposition, ResidentProofPage,
    ResidentProofPremise, ResidentProofRead, ResidentProofRequest, ResidentProofResult,
    ResidentRankedContext, ResidentReadFamily, ResidentRecallRead, ResidentSpaceRead,
    ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse, ResidentSpaceWrite,
    SpacePlanning, StampedEncode, TermSummaryBuildJob, TermSummaryInstall, TermSummaryState,
    VectorLaneOutcome, WalkCompletion, WalkDepth, WalkPath, WalkReport, WalkStop, WeighingAccount,
};
pub use resident_space_records::{
    LaneFloor, MembershipAccount, MembershipAdmission, MembershipExclusion, RecallShape,
    ShapeAccount, ShapeBasis,
};
pub use resident_space_vectors::{
    ann_bytes_per_node, ready_vector_sets, with_vector_snapshot, with_vector_snapshot_on,
    AnnBuildStart, AnnBuildStep, AnnGraph, AnnStepRead, EntityHits, HypeAdmission, HypeHit,
    HypeRow, MemoryAnn, MemoryChange, MemoryRevision, PinnedAnn, ResidentHypeVectors,
    ResidentSpaceVectors, ResidentStatementVectors, ResidentVectorSet, SpaceVectorSnapshot,
    SpaceVectorsError, StatementSetState, StatementVectorAdmission, StatementVectorHits,
    StatementVectorRow, StatementVisibility, StatementWarmStep, VectorFootprint,
    VectorSetReadiness, VectorWarmWait, WarmState, WarmStep, WarmVector, WARM_ROWS_PER_STEP,
};
pub use resident_space_vectors::{
    base_lists, build_base, open_chunk, BacklogBound, BaseRows, BaseSummary, BuildError, BuiltBase,
    ChunkEntry, ChunkKeys, ChunkLevel, ChunkOpen, ChunkOpenRefused, CorruptCause, DiskIvfState,
    DiskIvfTails, DiskIvfView, FramedSeal, IndexCorrupt, IvfCalibration, KeyDomain, PendingTier,
    PinnedIvf, RowOpenError, SealRefused, SnapshotPendingError, SnapshotPendingRows,
    SnapshotRerankRows, SpaceIvfKeys, TailError, ViewLoadError, DISK_IVF_CODE_BITS, ROW_READ_BYTES,
};
pub use resident_statement_vector_scorer::{statement_vector_cue, ResidentStatementVectorScorer};
pub use result::{
    DerivedInference, EncodeResult, EvidenceItem, ForgetResult, InferenceKind, InferenceStep,
    InferenceStream, InferenceStreamTerminal, Path, PathFrame, PathResult, PathStream,
    PathStreamTerminal, PlanExecutionMetadata, PlanStatus, PlanTraceDirection,
    PlanTraceMeetingPoint, PlanTraceNode, ReasonResult, ReasonStatus, ReasonTrace, ReasonTraceBase,
    ReasonTraceCandidate, ReasonTraceCentroid, ReasonTraceEdgeCandidate, ReasonTraceScoreBreakdown,
    ReasonTraceTrim, ReasonTraceWalk,
};
pub use space_access::{
    SpaceAccessAdmission, SpaceAccessDrain, SpaceAccessDrained, SpaceAccessError, SpaceAccessGate,
    SpaceAccessState, SpaceReadCapacity, SpaceReadPermit, SpaceWritePermit,
};
pub use space_store_budget::{
    SpaceStoreAdmission, SpaceStoreAdmissionClass, SpaceStoreBudget, SpaceStoreBudgetError,
    SpaceStoreCapacity, SpaceStoreCharge, SpaceStoreCloseAttempt, SpaceStoreOpenAttempt,
    SpaceStoreResource,
};
pub use statement_vector_codec::{
    quantize, reduce, score as statement_vector_score, QuantizedVector, ReducedVector,
    StatementVectorWidth, StatementVectorWidthError,
};
pub use vector_access_costs::{IvfOffer, VectorAccessCosts};
pub use vector_cache::{ChunkKey, VectorBudget};
pub use writer::{
    EdgeOutcome, EncodeOp, EncodeOpEdge, ForgetOp, ForgetOutcome, LinkOp, UnlinkOp, WriterError,
    WriterHandle,
};
