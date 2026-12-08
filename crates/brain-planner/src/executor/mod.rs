//! Executor side of the planner.
//!
//! Read-only and non-write paths: plan, reason, path. Plus
//! the WriterHandle trait + WriterError + EdgeOutcome /
//! ForgetOutcome that wire handlers use for outcome classification.
//! Writes are owned by `brain_ops::RealWriterHandle::submit(Write)`.

pub mod analogical;
pub mod context;
pub mod error;
mod evidence;
mod path;
mod query_context;
pub mod reason;
mod resident_space_directory;
mod resident_space_records;
pub mod result;
mod space_store_budget;
mod space_use_permit;
pub mod stance;
pub mod writer;

pub use context::{
    BackfillControl, ExecutorContext, PendingMemorySnapshot, SharedMetadataDb, TxnSnapshot,
};
pub use error::ExecError;
pub use path::{execute_path, execute_path_stream};
pub use query_context::{ExecutionContext, QueryDeadline, QueryExecutionError, QueryInterrupted};
pub use reason::{execute_reason, execute_reason_stream};
pub use resident_space_directory::{
    FailedSpaceOpenCleanup, RefusedSpaceOpen, ResidentSpaceAdmission, ResidentSpaceClose,
    ResidentSpaceDirectory, ResidentSpaceDirectoryError,
};
pub use resident_space_records::{
    ClaimOutcome, ClosedSpaceRecords, DrainingSpaceRecords, ExactRecallInputs, ExactRecallMetrics,
    ExactRecallOutput, ProcessLexicalAnalyzer, RecallLaneMetrics, RecordsFrontier,
    RecordsPhaseSnapshot, ResidentMemoryLifecycle, ResidentMemorySnapshot, ResidentSpaceRead,
    ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse, ResidentSpaceWrite,
};
pub use result::{
    DerivedInference, EncodeResult, EvidenceItem, ForgetResult, InferenceKind, InferenceStep,
    InferenceStream, InferenceStreamTerminal, Path, PathFrame, PathResult, PathStream,
    PathStreamTerminal, PlanExecutionMetadata, PlanStatus, PlanTraceDirection,
    PlanTraceMeetingPoint, PlanTraceNode, ReasonResult, ReasonStatus, ReasonTrace, ReasonTraceBase,
    ReasonTraceCandidate, ReasonTraceCentroid, ReasonTraceEdgeCandidate, ReasonTraceScoreBreakdown,
    ReasonTraceTrim, ReasonTraceWalk,
};
pub use space_store_budget::{
    SpaceStoreAdmission, SpaceStoreAdmissionClass, SpaceStoreBudget, SpaceStoreBudgetError,
    SpaceStoreCapacity, SpaceStoreCharge, SpaceStoreCloseAttempt, SpaceStoreOpenAttempt,
    SpaceStoreResource,
};
pub use space_use_permit::{
    SpaceAccessAdmission, SpaceAccessDrain, SpaceAccessDrained, SpaceAccessError, SpaceAccessGate,
    SpaceAccessState, SpaceReadCapacity, SpaceReadPermit, SpaceUseAdmission, SpaceUseDrain,
    SpaceUseDrained, SpaceUseGate, SpaceUsePermit, SpaceUsePermitError, SpaceUseState,
    SpaceWritePermit,
};
pub use writer::{
    EdgeOutcome, EncodeOp, EncodeOpEdge, ForgetOp, ForgetOutcome, LinkOp, UnlinkOp, WriterError,
    WriterHandle,
};
