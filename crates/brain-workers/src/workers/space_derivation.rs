//! The extractor's port to the exact-space owner.
//!
//! The owner loads queued sources with their pinned assertion schema. Model
//! stages run off the owner lane, and admission uses the live owner snapshot.

use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::commit_counts::HeldBack;
use brain_core::conflict_key::ConflictKeys;
use brain_core::derivation_order::OriginKey;
use brain_core::nodes::assertion_derivation::{
    AnsweredQuestion, ComposedAssertions, DerivationAttemptContext, DerivationReceipt,
    DetectedSpans, StageState,
};
use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId, VECTOR_DIM};
use brain_extractors::framework::assertion_stages::StageOutput;
use brain_metadata::{CommittedObjects, DerivationUsage, DerivedCounts, SpaceStatementDocument};

pub type PortFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, SpaceDerivationPortError>> + 'a>>;

/// A batch commit's answer: an outcome per member of the answered prefix, or
/// the refusal of the whole batch with the members the owner did not take.
pub type CommitFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<DerivationMemberOutcome>, CommitRefusal>> + 'a>>;

/// The owner's refusal of a whole batch. Members it refused before staging
/// took them come back unchanged, so their finished stage results are kept
/// for their next attempt; members it took, or lost with a stopped step,
/// do not.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct CommitRefusal {
    error: SpaceDerivationPortError,
    untaken: Vec<SpaceDerivationMember>,
}

impl CommitRefusal {
    pub fn new(error: SpaceDerivationPortError, untaken: Vec<SpaceDerivationMember>) -> Self {
        Self { error, untaken }
    }

    pub fn error(&self) -> &SpaceDerivationPortError {
        &self.error
    }

    pub fn into_parts(self) -> (SpaceDerivationPortError, Vec<SpaceDerivationMember>) {
        (self.error, self.untaken)
    }
}

impl From<SpaceDerivationPortError> for CommitRefusal {
    /// A refusal that hands no member back.
    fn from(error: SpaceDerivationPortError) -> Self {
        Self::new(error, Vec::new())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpaceDerivationTarget {
    namespace: NamespaceId,
    space: SpaceId,
}

impl SpaceDerivationTarget {
    pub const fn new(namespace: NamespaceId, space: SpaceId) -> Self {
        Self { namespace, space }
    }

    pub const fn namespace(self) -> NamespaceId {
        self.namespace
    }

    pub const fn space(self) -> SpaceId {
        self.space
    }
}

/// One queued memory. An active memory carries its pinned derivation attempt
/// and the inputs its stages read; a stale memory carries only its id and is
/// settled without composing.
#[derive(Clone, Debug)]
pub enum SpaceDerivationInput {
    Stale(MemoryId),
    Active(ActiveDerivationInput),
}

/// A queued memory whose derivation attempt is pinned to the live schema.
#[derive(Clone, Debug)]
pub struct ActiveDerivationInput {
    attempt: Arc<DerivationAttemptContext>,
    text: Arc<str>,
    namespace_name: String,
    session_id: SessionId,
    kind: MemoryKind,
    subject: Option<SubjectId>,
    enqueued_at_unix_nanos: Option<u64>,
    detection_catch_up: bool,
}

impl SpaceDerivationInput {
    /// Maximum number of memory IDs in one tracked load.
    pub const MAX_TRACKED_IDS: usize = 1_024;

    pub fn new(
        attempt: DerivationAttemptContext,
        text: Arc<str>,
        namespace_name: String,
        session_id: SessionId,
        kind: MemoryKind,
        subject: Option<SubjectId>,
    ) -> Self {
        Self::Active(ActiveDerivationInput::new(
            attempt,
            text,
            namespace_name,
            session_id,
            kind,
            subject,
        ))
    }

    #[must_use]
    pub fn enqueued_at(self, unix_nanos: u64) -> Self {
        match self {
            Self::Active(active) => Self::Active(active.enqueued_at(unix_nanos)),
            stale @ Self::Stale(_) => stale,
        }
    }

    #[must_use]
    pub fn with_detection_catch_up(mut self, pending: bool) -> Self {
        if let Self::Active(active) = &mut self {
            active.detection_catch_up = pending;
        }
        self
    }

    pub fn stale(memory_id: MemoryId) -> Self {
        Self::Stale(memory_id)
    }

    pub fn is_stale(&self) -> bool {
        matches!(self, Self::Stale(_))
    }

    pub fn memory_id(&self) -> MemoryId {
        match self {
            Self::Stale(memory_id) => *memory_id,
            Self::Active(active) => active.memory_id(),
        }
    }

    pub fn attempt(&self) -> Option<&DerivationAttemptContext> {
        self.active().map(ActiveDerivationInput::attempt)
    }

    /// The memory's stage inputs; none for a stale memory.
    pub fn active(&self) -> Option<&ActiveDerivationInput> {
        match self {
            Self::Stale(_) => None,
            Self::Active(active) => Some(active),
        }
    }
}

impl ActiveDerivationInput {
    pub fn new(
        attempt: DerivationAttemptContext,
        text: Arc<str>,
        namespace_name: String,
        session_id: SessionId,
        kind: MemoryKind,
        subject: Option<SubjectId>,
    ) -> Self {
        Self {
            attempt: Arc::new(attempt),
            text,
            namespace_name,
            session_id,
            kind,
            subject,
            enqueued_at_unix_nanos: None,
            detection_catch_up: false,
        }
    }

    #[must_use]
    pub fn enqueued_at(mut self, unix_nanos: u64) -> Self {
        self.enqueued_at_unix_nanos = Some(unix_nanos);
        self
    }

    pub fn memory_id(&self) -> MemoryId {
        self.attempt.key().memory_id()
    }

    pub fn attempt(&self) -> &DerivationAttemptContext {
        &self.attempt
    }

    /// The attempt, shared with what was produced from it.
    pub fn shared_attempt(&self) -> &Arc<DerivationAttemptContext> {
        &self.attempt
    }

    pub fn enqueued_at_unix_nanos(&self) -> Option<u64> {
        self.enqueued_at_unix_nanos
    }

    pub fn detection_catch_up(&self) -> bool {
        self.detection_catch_up
    }

    pub fn text(&self) -> &Arc<str> {
        &self.text
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    pub fn kind(&self) -> MemoryKind {
        self.kind
    }

    pub fn subject(&self) -> Option<SubjectId> {
        self.subject
    }

    pub fn require_contributor(&self) -> Result<SubjectId, SpaceDerivationPortError> {
        self.subject
            .ok_or(SpaceDerivationPortError::MissingContributor {
                memory_id: u128::from(self.memory_id()),
            })
    }
}

/// What the owner committed for one memory: the row counts, the lexical
/// documents of its statements and the graph objects it committed.
#[derive(Clone, Debug)]
pub struct SpaceDerivationCommitted {
    counts: DerivedCounts,
    documents: Vec<SpaceStatementDocument>,
    has_derived_documents: bool,
    objects: CommittedObjects,
}

impl SpaceDerivationCommitted {
    pub fn new(
        counts: DerivedCounts,
        documents: Vec<SpaceStatementDocument>,
        has_derived_documents: bool,
    ) -> Self {
        Self {
            counts,
            documents,
            has_derived_documents,
            objects: CommittedObjects::default(),
        }
    }

    #[must_use]
    pub fn with_objects(mut self, objects: CommittedObjects) -> Self {
        self.objects = objects;
        self
    }

    pub fn objects(&self) -> &CommittedObjects {
        &self.objects
    }

    /// The committed member left its source pending for statement publication.
    pub fn leaves_lexical_change(&self) -> bool {
        !self.documents.is_empty() || self.has_derived_documents || self.counts.retracted > 0
    }

    pub fn counts(&self) -> DerivedCounts {
        self.counts
    }

    pub fn fact_documents(&self) -> &[SpaceStatementDocument] {
        &self.documents
    }

    pub fn into_documents(self) -> Vec<SpaceStatementDocument> {
        self.documents
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceDerivationPortError {
    /// The space's write queue admits no more work now; nothing was read or
    /// written, and the same call can be admitted after `retry_after_ms`.
    #[error("space write queue is full; retry after {retry_after_ms} ms")]
    QueueFull { retry_after_ms: u32 },
    #[error("space no longer exists")]
    SpaceGone,
    /// The owner is shutting down; nothing was read or written, the work
    /// stays queued, and the same call is admitted after the next start.
    #[error("the space's owner is shutting down")]
    OwnerClosing,
    #[error("memory {memory_id:032x} is missing a derivation contributor subject")]
    MissingContributor { memory_id: u128 },
    #[error("space derivation refused: {0}")]
    Refused(String),
    #[error("space derivation unavailable: {0}")]
    Unavailable(String),
    /// The namespace has registered no credential the work needs; nothing
    /// was read or written, and the same call is refused until one is.
    #[error("space derivation needs a credential: {0}")]
    NoCredential(String),
    /// One step of an extractor run did not finish before its deadline or
    /// before shutdown; it was abandoned and the work it carried stays queued.
    #[error("space derivation {step} {stop}")]
    StepStopped { step: SpaceStep, stop: StepStop },
}

/// A step of an extractor run that awaits the owner or the shard's
/// blocking pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceStep {
    ListSpaces,
    Load,
    LoadTracked,
    Commit,
    CommitStale,
    ApplyAudit,
}

impl std::fmt::Display for SpaceStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ListSpaces => "space listing",
            Self::Load => "queue load",
            Self::LoadTracked => "tracked queue load",
            Self::Commit => "commit",
            Self::CommitStale => "stale commit",
            Self::ApplyAudit => "apply audit",
        })
    }
}

/// Why a step stopped before it answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStop {
    Deadline { bound_ms: u64 },
    Shutdown,
}

impl std::fmt::Display for StepStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Deadline { bound_ms } => write!(f, "passed its {bound_ms} ms deadline"),
            Self::Shutdown => f.write_str("stopped at shutdown"),
        }
    }
}

/// What the owner did with one member of a derivation batch.
#[derive(Debug)]
pub enum DerivationMemberOutcome {
    Committed(SpaceDerivationCommitted),
    /// The member stays queued and must be loaded against the current snapshot.
    Stale,
    /// The member was refused without affecting other members.
    Refused(String),
    /// The member was prepared but commits only in a later batch, after the
    /// writes it waits for ([`HeldBack`]); `keys` are what its preparation
    /// read and wrote, and `member` is handed back to commit again, prepared
    /// then against the rows committed by then.
    HeldBack {
        cause: HeldBack,
        keys: ConflictKeys,
        member: Box<SpaceDerivationMember>,
    },
}

/// What the members of one commit batch commit behind, besides each other:
/// the earliest write of the space ordered before them whose result the
/// extractor has not seen, and the results it holds back with their keys.
/// A member whose preparation took an order-sensitive identity path commits
/// only when no write ordered before it is unseen; a member whose keys meet
/// those of a held result ordered before it waits for that result.
#[derive(Clone, Debug, Default)]
pub struct CommitGate {
    unseen_from: Option<OriginKey>,
    held: Vec<(OriginKey, ConflictKeys)>,
}

impl CommitGate {
    /// A gate behind the earliest unseen write `unseen_from`, if any, and the
    /// `held` results with their origins.
    #[must_use]
    pub fn new(unseen_from: Option<OriginKey>, held: Vec<(OriginKey, ConflictKeys)>) -> Self {
        Self { unseen_from, held }
    }

    /// Whether a write ordered before `origin` is unseen.
    #[must_use]
    pub fn unseen_before(&self, origin: OriginKey) -> bool {
        self.unseen_from.is_some_and(|unseen| unseen < origin)
    }

    /// This gate with `more` held results added.
    #[must_use]
    pub fn holding(&self, more: impl IntoIterator<Item = (OriginKey, ConflictKeys)>) -> Self {
        let mut held = self.held.clone();
        held.extend(more);
        Self {
            unseen_from: self.unseen_from,
            held,
        }
    }

    /// The keys of the held results ordered before `origin`.
    pub fn held_before(&self, origin: OriginKey) -> impl Iterator<Item = &ConflictKeys> {
        self.held
            .iter()
            .filter(move |(held, _)| *held < origin)
            .map(|(_, keys)| keys)
    }
}

/// Completed model outputs for admission, or the receipt for a failed attempt.
#[derive(Debug)]
pub enum SpaceDerivationStages {
    Completed {
        findings: DetectedSpans,
        /// All candidate outcomes, including unstructured proposals and rejected rows.
        composed: ComposedAssertions,
    },
    Failed(DerivationReceipt),
    DetectionCatchUp(DerivationReceipt),
}

/// The embeddings of a member's answered and contrast questions, each in
/// question order, under one embedding model.
#[derive(Debug)]
pub struct QuestionEmbeddings {
    model: [u8; 16],
    vectors: Vec<[f32; VECTOR_DIM]>,
    contrast: Vec<[f32; VECTOR_DIM]>,
}

impl QuestionEmbeddings {
    pub fn new(
        model: [u8; 16],
        vectors: Vec<[f32; VECTOR_DIM]>,
        contrast: Vec<[f32; VECTOR_DIM]>,
    ) -> Self {
        Self {
            model,
            vectors,
            contrast,
        }
    }

    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    /// One vector per answered question.
    pub fn vectors(&self) -> &[[f32; VECTOR_DIM]] {
        &self.vectors
    }

    /// One vector per contrast question.
    pub fn contrast(&self) -> &[[f32; VECTOR_DIM]] {
        &self.contrast
    }
}

/// One source attempt and its stage results, pinned to the same active schema.
#[derive(Debug)]
pub struct SpaceDerivationMember {
    attempt: Arc<DerivationAttemptContext>,
    stages: SpaceDerivationStages,
    question_embeddings: Option<QuestionEmbeddings>,
    usage: Option<DerivationUsage>,
}

impl SpaceDerivationMember {
    pub fn new(
        input: &ActiveDerivationInput,
        findings: StageOutput<DetectedSpans>,
        composed: StageOutput<ComposedAssertions>,
    ) -> Result<Self, SpaceDerivationPortError> {
        input.require_contributor()?;
        let attempt = &input.attempt;
        let generation = attempt.schema_generation_id();
        if findings.schema_generation_id() != generation
            || composed.schema_generation_id() != generation
        {
            return Err(SpaceDerivationPortError::Refused(
                "stage output belongs to a different assertion schema".into(),
            ));
        }
        Ok(Self {
            attempt: Arc::clone(attempt),
            stages: SpaceDerivationStages::Completed {
                findings: findings.into_value(),
                composed: composed.into_value(),
            },
            question_embeddings: None,
            usage: None,
        })
    }

    /// A member resuming from the completed stage results an earlier attempt
    /// of `input` produced: `attempt` is that attempt, carrying the known
    /// properties its composition was offered, which the lane's offer check
    /// validates against the current cells before the member commits.
    pub fn resumed(
        input: &ActiveDerivationInput,
        attempt: Arc<DerivationAttemptContext>,
        findings: DetectedSpans,
        composed: ComposedAssertions,
    ) -> Result<Self, SpaceDerivationPortError> {
        input.require_contributor()?;
        if attempt.key() != input.attempt.key() {
            return Err(SpaceDerivationPortError::Refused(
                "kept stage results belong to another derivation".into(),
            ));
        }
        Ok(Self {
            attempt,
            stages: SpaceDerivationStages::Completed { findings, composed },
            question_embeddings: None,
            usage: None,
        })
    }

    /// The attempt and its completed stage results; none for a failed attempt.
    pub fn into_completed(
        self,
    ) -> Option<(
        Arc<DerivationAttemptContext>,
        DetectedSpans,
        ComposedAssertions,
    )> {
        match self.stages {
            SpaceDerivationStages::Completed { findings, composed } => {
                Some((self.attempt, findings, composed))
            }
            SpaceDerivationStages::Failed(_) | SpaceDerivationStages::DetectionCatchUp(_) => None,
        }
    }

    pub fn failed(
        input: &ActiveDerivationInput,
        receipt: DerivationReceipt,
    ) -> Result<Self, SpaceDerivationPortError> {
        input.require_contributor()?;
        if !matches!(receipt.detect(), StageState::Failed(_))
            && !matches!(receipt.compose(), StageState::Failed(_))
            && !matches!(receipt.admit(), StageState::Failed(_))
        {
            return Err(SpaceDerivationPortError::Refused(
                "failed derivation requires a failed stage".into(),
            ));
        }
        Ok(Self {
            attempt: Arc::clone(&input.attempt),
            stages: SpaceDerivationStages::Failed(receipt),
            question_embeddings: None,
            usage: None,
        })
    }

    pub fn detection_catch_up(
        input: &ActiveDerivationInput,
        reason: brain_core::nodes::assertion_derivation::DetectFailure,
    ) -> Result<Self, SpaceDerivationPortError> {
        input.require_contributor()?;
        let receipt = DerivationReceipt::new(
            StageState::Failed(reason),
            StageState::NotRun,
            StageState::NotRun,
        )
        .map_err(|error| SpaceDerivationPortError::Refused(error.to_string()))?;
        Ok(Self {
            attempt: Arc::clone(&input.attempt),
            stages: SpaceDerivationStages::DetectionCatchUp(receipt),
            question_embeddings: None,
            usage: None,
        })
    }

    pub fn memory_id(&self) -> MemoryId {
        self.attempt.key().memory_id()
    }

    /// Records the model tokens this member's attempt spent.
    #[must_use]
    pub fn with_usage(mut self, usage: Option<DerivationUsage>) -> Self {
        self.usage = usage;
        self
    }

    /// Model tokens this member's attempt spent; `None` when no model call was
    /// made, the provider reported none, or the member resumed earlier results.
    pub fn usage(&self) -> Option<DerivationUsage> {
        self.usage
    }

    pub fn attempt(&self) -> &DerivationAttemptContext {
        &self.attempt
    }

    pub fn stages(&self) -> &SpaceDerivationStages {
        &self.stages
    }

    /// The questions the composed memory answers; none for a failed attempt.
    pub fn questions(&self) -> &[AnsweredQuestion] {
        match &self.stages {
            SpaceDerivationStages::Completed { composed, .. } => composed.questions().as_slice(),
            SpaceDerivationStages::Failed(_) | SpaceDerivationStages::DetectionCatchUp(_) => &[],
        }
    }

    /// The questions on subjects the composed memory does not mention; none
    /// for a failed attempt.
    pub fn contrast_questions(&self) -> &[Box<str>] {
        match &self.stages {
            SpaceDerivationStages::Completed { composed, .. } => composed.contrast().as_slice(),
            SpaceDerivationStages::Failed(_) | SpaceDerivationStages::DetectionCatchUp(_) => &[],
        }
    }

    /// Attaches one embedding per answered and per contrast question, in
    /// question order.
    pub fn embed_questions(
        &mut self,
        embeddings: QuestionEmbeddings,
    ) -> Result<(), SpaceDerivationPortError> {
        if embeddings.vectors.len() != self.questions().len()
            || embeddings.contrast.len() != self.contrast_questions().len()
        {
            return Err(SpaceDerivationPortError::Refused(
                "question embeddings must match the member's questions".into(),
            ));
        }
        self.question_embeddings = Some(embeddings);
        Ok(())
    }

    pub fn question_embeddings(&self) -> Option<&QuestionEmbeddings> {
        self.question_embeddings.as_ref()
    }
}

/// The exact-space owner as the extractor sees it.
///
/// - `QueueFull` ends work on the space until its retry delay elapses.
/// - `load` returning no input means the queue is drained and its pending hint is cleared.
/// - `load_tracked` takes up to [`SpaceDerivationInput::MAX_TRACKED_IDS`] distinct IDs,
///   returns only those still queued, and preserves the pending hint.
/// - `commit_batch` takes 1..=[`MAX_DERIVATIONS_PER_RECORD`] distinct memories
///   of one space and answers a prefix in input order. An error commits no member.
///
/// [`MAX_DERIVATIONS_PER_RECORD`]: brain_metadata::MAX_DERIVATIONS_PER_RECORD
pub trait SpaceDerivationPort {
    fn collect_post_timings(
        &self,
        _target: SpaceDerivationTarget,
        _memory: MemoryId,
        _source_revision: u64,
        _cycle: &brain_core::derivation_timing::Cycle,
    ) {
    }

    fn observe_pipeline(
        &self,
        _target: SpaceDerivationTarget,
        _memory: MemoryId,
        _source_revision: u64,
        _attempt: &brain_core::derivation_timing::Attempt,
        _usage: [u64; 4],
    ) {
    }

    fn observe_stage(
        &self,
        _target: SpaceDerivationTarget,
        _memory: MemoryId,
        _source_revision: u64,
        _stage: brain_core::derivation_timing::Stage,
        _sample: brain_core::derivation_timing::Sample,
    ) {
    }

    /// Read up to `limit` cached hints and take one durable sweep step.
    /// The step can add one uncached target and advance the cursor on an empty
    /// page. `None` starts a sweep, `Some((namespace, Some(space)))` resumes
    /// strictly after that raw row, and `Some((namespace, None))` resumes at
    /// the next namespace.
    fn pending_spaces<'a>(
        &'a self,
        limit: NonZeroUsize,
        cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> PortFuture<'a, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>>;
    fn load_tracked(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>>;
    fn commit_batch(
        &self,
        target: SpaceDerivationTarget,
        members: Vec<SpaceDerivationMember>,
        gate: CommitGate,
    ) -> CommitFuture<'_>;
    /// Settle the still-inactive prefix of a stale batch, subject to the same
    /// bounds as a derivation batch. The first reactivated memory and the
    /// suffix stay queued for another load.
    fn commit_stale(
        &self,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> PortFuture<'_, Vec<DerivationMemberOutcome>>;
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::assertion_derivation::{
        AssertionSchema, DerivationGeneration, DerivationKey, DetectFailure, SchemaGenerationId,
        SchemaViewLimits,
    };
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    use brain_core::time::{TimePoint, TimePrecision};

    use super::*;

    #[test]
    fn failed_member_keeps_the_source_revision_and_active_schema() {
        let memory_id = MemoryId::pack(7, 1, 1);
        let key = DerivationKey::new(memory_id, DerivationGeneration::new(2).unwrap()).unwrap();
        let schema = Arc::new(
            AssertionSchema::new(
                SchemaGenerationId::from_bytes([7; 32]),
                Box::default(),
                Box::default(),
                SchemaViewLimits {
                    max_entries: 0,
                    max_text_bytes: 0,
                },
            )
            .unwrap(),
        );
        let text = "The transfer completed.";
        let created_at = CreatedAt::new(
            TimePoint::Instant(1_000_000_000),
            TimePrecision::Second,
            None,
        )
        .unwrap();
        let source = SourceContext::new(
            SourceContextParts {
                created_at: Some(created_at.clone()),
                creator: None,
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap();
        let attempt = DerivationAttemptContext::new(
            key,
            5,
            Some(source),
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::clone(&schema),
        )
        .unwrap();
        let input = SpaceDerivationInput::new(
            attempt,
            text.into(),
            "test".into(),
            SessionId(3),
            MemoryKind::Episodic,
            Some(SubjectId::from_bytes([8; 16])),
        );
        let receipt = DerivationReceipt::new(
            StageState::Failed(DetectFailure::Unavailable),
            StageState::NotRun,
            StageState::NotRun,
        )
        .unwrap();
        let member = SpaceDerivationMember::failed(input.active().unwrap(), receipt).unwrap();

        assert_eq!(member.memory_id(), memory_id);
        assert_eq!(member.attempt().key(), key);
        assert_eq!(member.attempt().source_revision(), 5);
        assert_eq!(
            member.attempt().source_context().unwrap().created_at(),
            Some(&created_at),
        );
        assert!(std::ptr::eq(member.attempt().schema(), schema.as_ref()));
    }
}
