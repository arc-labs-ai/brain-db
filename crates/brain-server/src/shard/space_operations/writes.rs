//! The write seam: every write to a space is a [`SlotWrite`] that carries its
//! caller's reply.
//!
//! A write runs in two steps against a [`LaneCtx`], the space's generation
//! as the space's single writer holds it. [`stage`] decides the write: it
//! either answers at once, faults the space, or yields one WAL record and the
//! [`PendingWrite`] that applies it. [`finish`] applies that record once its
//! WAL disposition is known. Neither step owns the space or sends a reply:
//! each returns the [`Answer`], and the lane sends it after it has published
//! the step's effect on the space. Both steps run on the blocking pool and
//! never await.

use std::convert::Infallible;

use brain_core::{NamespaceId, RequestId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{
    BackfillVisit, GenerationReadKeys, SpaceEntityVectorsApplied, SpaceLinkApplied,
    SpaceMemoryVectorsApplied, SpacePlacement, SpaceStatementVectorsApplied, SpaceWork,
    StatementEmbedCandidate,
};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{AdminRestoreOutcome, OpError};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRead, ResidentSpaceUse, ResidentSpaceVectors};
use brain_protocol::envelope::response::{MemoryFeedbackResponse, ResponseBody, TxnCommitResponse};
use brain_protocol::{ReextractResponse, StatementCreateResponse};
use brain_storage::layout::SpacePaths;
use brain_storage::wal::{DurableLsn, Lsn, WalRecord};
use brain_storage::{SpaceGenerationPaths, SpaceIdentity};
use brain_workers::workers::space_consolidation::ConsolidationApplied;
use brain_workers::workers::space_link::LinkCommit;
use brain_workers::workers::SpaceDerivationTarget;

use super::admin::{
    BackfillWrite, PendingBackfill, PendingReextract, PendingRequeue, PendingRestore,
    PendingSchemaPage, ReextractWrite, RequeueWrite, RestoreWrite, SchemaPageWrite,
};
use super::backlog::SpaceDerivationBacklog;
use super::consolidation::{ConsolidationWrite, PendingConsolidation};
use super::custody::NamespaceCustody;
use super::derivation::{
    BatchAnswer, ClaimWrite, DerivationBatch, GraphWrite, HintClear, PendingClaim,
    PendingDerivations, PendingGraph,
};
use super::derived_index::{EntityVectorsWrite, LinkWrite, PendingEntityVectors, PendingLinks};
use super::derived_statement_index::{
    ClassVectorsStore, StatementEmbedClaim, StatementVisibilityAck,
};
use super::edit::{EditWrite, PendingEdit};
#[cfg(test)]
use super::encode::ContentHitWrite;
use super::encode::{EncodeAnswer, EncodeStages, EncodeWrite, PendingEncode};
use super::erasure::{PendingSubjectErase, SpaceSubjectErasure, SubjectEraseWrite};
use super::errors::{owner_faulted, unavailable};
use super::flow::{ProcessingBacklog, ProcessingFlow};
use super::history_expiry::HistoryExpiry;
use super::key_rotation::{KeyRotation, KeyRotationWrite, PendingKeyRotation};
use super::memory_vectors::{MemoryVectorsWrite, PendingMemoryVectors};
use super::now_unix_nanos;
use super::reclaim::{PendingReclaim, ReclaimExpired};
use super::registry::{HintObservation, PublishedRead, SlotKey, SlotRead, SpaceWorkHints};
use super::schema::{PendingSchema, SchemaWrite};
use super::session::{
    PendingSessionCreate, PendingSessionForget, SessionCreateWrite, SessionForgetBatch,
    SessionForgetWrite,
};
use super::transaction::{PendingTransaction, SettledTransaction, SingleWrite, TransactionWrite};
use super::usage::{PendingRecallUsage, PendingUsage, RecallUsageWrite, UsageWrite};
use super::write_group::TurnFacts;
use super::SpaceRequeueOutcome;
use super::{PendingStatementVectors, StatementVectorsWrite};
#[cfg(test)]
use brain_metadata::SpaceEncodeReceipt;
use brain_protocol::SessionCreateResponse;

/// The one answer to a write job. A caller that stopped waiting is not an
/// error: the write still runs to its terminal disposition.
pub struct LaneReply<T>(flume::Sender<Result<T, OpError>>);

impl<T> LaneReply<T> {
    /// A reply and the receiver its caller waits on.
    pub fn channel() -> (Self, flume::Receiver<Result<T, OpError>>) {
        let (sender, receiver) = flume::bounded(1);
        (Self(sender), receiver)
    }

    pub fn send(self, result: Result<T, OpError>) {
        let _ = self.0.send(result);
    }
}

/// A write a caller submits to one space. It becomes a [`SlotWrite`] that
/// answers `Output` through its reply.
pub trait SlotJob: Send + 'static {
    type Output: Send + 'static;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite;
}

/// Every write a space serialises, each with its caller's reply.
pub enum SlotWrite {
    /// An ENCODE with ACK that inserts one memory.
    Encode(EncodeWrite, LaneReply<EncodeAnswer>),
    /// An ENCODE probe: a prior receipt or a content hit, never a WAL record.
    #[cfg(test)]
    ContentHit(ContentHitWrite, LaneReply<Option<SpaceEncodeReceipt>>),
    /// A test's records-only edit under the lane's writer.
    #[cfg(test)]
    RecordsEdit(RecordsEdit, LaneReply<()>),
    /// TXN_COMMIT of a scoped transaction.
    Transaction(TransactionWrite, LaneReply<TxnCommitResponse>),
    /// FORGET, LINK or UNLINK outside a transaction.
    Single(SingleWrite, LaneReply<ResponseBody>),
    /// STATEMENT_CREATE as a claim of the generation.
    Claim(ClaimWrite, LaneReply<StatementCreateResponse>),
    /// ENTITY_CREATE or RELATION_CREATE: a one-member derivation record.
    Graph(GraphWrite, LaneReply<ResponseBody>),
    /// A claim correction: one edit record.
    Edit(EditWrite, LaneReply<ResponseBody>),
    /// An extractor batch: one derivation record of up to 16 members.
    Derivations(DerivationBatch, LaneReply<BatchAnswer>),
    /// Clear a work hint when the exact-space writer sees no work for it.
    ClearHint(HintClear, LaneReply<bool>),
    /// MEMORY_FEEDBACK: one usage record counting the caller's verdicts.
    Usage(UsageWrite, LaneReply<MemoryFeedbackResponse>),
    RecallUsage(RecallUsageWrite, LaneReply<usize>),
    /// SCHEMA_UPLOAD, SCHEMA_REPLACE or SCHEMA_DROP at `scope = space`: one
    /// schema record creating the space's next schema version.
    Schema(SchemaWrite, LaneReply<ResponseBody>),
    /// An operator restore of a soft-forgotten memory.
    Restore(RestoreWrite, LaneReply<AdminRestoreOutcome>),
    /// An erasure of one subject from the generation.
    SubjectErase(SubjectEraseWrite, LaneReply<SpaceSubjectErasure>),
    /// A rotation of the generation's root key.
    KeyRotation(KeyRotationWrite, LaneReply<KeyRotation>),
    /// An operator requeue of memories for derivation.
    Requeue(RequeueWrite, LaneReply<SpaceRequeueOutcome>),
    SchemaPage(SchemaPageWrite, LaneReply<()>),
    Backfill(BackfillWrite, LaneReply<Option<BackfillVisit>>),
    Reclaim(ReclaimExpired, LaneReply<usize>),
    Reextract(ReextractWrite, LaneReply<ReextractResponse>),
    /// One batch of a SESSION_DELETE: a session FORGET of up to 1000 memories.
    SessionCreate(SessionCreateWrite, LaneReply<SessionCreateResponse>),
    SessionForget(SessionForgetWrite, LaneReply<SessionForgetBatch>),
    /// A planned link batch: one record of similarity and temporal edges.
    Links(LinkWrite, LaneReply<LinkCommit<SpaceLinkApplied>>),
    /// One records-only page of expired memory history.
    HistoryExpiry(HistoryExpiry, LaneReply<usize>),
    /// A batch of entity vectors: one record of sealed vectors.
    EntityVectors(EntityVectorsWrite, LaneReply<SpaceEntityVectorsApplied>),
    StatementVectors(
        StatementVectorsWrite,
        LaneReply<SpaceStatementVectorsApplied>,
    ),
    /// A page of queued statement embeds claimed for the statement-vector
    /// worker; records only.
    StatementEmbedClaim(StatementEmbedClaim, LaneReply<Vec<StatementEmbedCandidate>>),
    /// Stored statement vectors acknowledged visible to recall; records only.
    StatementVisibility(StatementVisibilityAck, LaneReply<()>),
    /// Embedded class vectors stored for still-queued classes; records only.
    ClassVectors(
        ClassVectorsStore,
        LaneReply<brain_metadata::ClassVectorsStored>,
    ),
    /// A batch of memory embeddings written after their ENCODEs' ack: one
    /// record of sealed vectors.
    MemoryVectors(MemoryVectorsWrite, LaneReply<SpaceMemoryVectorsApplied>),
    /// One consolidation step: one record of at most one consolidated memory
    /// and the memories that leave the consolidation queue.
    Consolidation(ConsolidationWrite, LaneReply<ConsolidationApplied>),
}

impl SlotJob for EncodeWrite {
    type Output = EncodeAnswer;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Encode(self, reply)
    }
}

#[cfg(test)]
impl SlotJob for ContentHitWrite {
    type Output = Option<SpaceEncodeReceipt>;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::ContentHit(self, reply)
    }
}

/// A test's direct edit of a space's records, run in its turn on the space's
/// lane under the lane's writer, so no lane job or background step holds the
/// writer while it runs. Records only: it logs no WAL record.
#[cfg(test)]
pub struct RecordsEdit(Box<EditFn>);

#[cfg(test)]
type EditFn = dyn FnOnce(&LaneCtx<'_>) -> Result<(), OpError> + Send;

#[cfg(test)]
impl RecordsEdit {
    pub fn new(edit: impl FnOnce(&LaneCtx<'_>) -> Result<(), OpError> + Send + 'static) -> Self {
        Self(Box::new(edit))
    }
}

#[cfg(test)]
impl SlotJob for RecordsEdit {
    type Output = ();

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::RecordsEdit(self, reply)
    }
}

impl SlotJob for TransactionWrite {
    type Output = TxnCommitResponse;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Transaction(self, reply)
    }
}

impl SlotJob for SingleWrite {
    type Output = ResponseBody;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Single(self, reply)
    }
}

impl SlotJob for ClaimWrite {
    type Output = StatementCreateResponse;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Claim(self, reply)
    }
}

impl SlotJob for GraphWrite {
    type Output = ResponseBody;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Graph(self, reply)
    }
}

impl SlotJob for EditWrite {
    type Output = ResponseBody;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Edit(self, reply)
    }
}

impl SlotJob for DerivationBatch {
    type Output = BatchAnswer;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Derivations(self, reply)
    }
}

impl SlotJob for HintClear {
    type Output = bool;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::ClearHint(self, reply)
    }
}

impl SlotJob for UsageWrite {
    type Output = MemoryFeedbackResponse;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Usage(self, reply)
    }
}

impl SlotJob for SchemaWrite {
    type Output = ResponseBody;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Schema(self, reply)
    }
}

impl SlotJob for RestoreWrite {
    type Output = AdminRestoreOutcome;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Restore(self, reply)
    }
}

impl SlotJob for ReextractWrite {
    type Output = ReextractResponse;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Reextract(self, reply)
    }
}

impl SlotJob for BackfillWrite {
    type Output = Option<BackfillVisit>;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Backfill(self, reply)
    }
}

impl SlotJob for ReclaimExpired {
    type Output = usize;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Reclaim(self, reply)
    }
}

impl SlotJob for RequeueWrite {
    type Output = SpaceRequeueOutcome;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Requeue(self, reply)
    }
}

impl SlotJob for SchemaPageWrite {
    type Output = ();

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::SchemaPage(self, reply)
    }
}

impl SlotJob for SessionCreateWrite {
    type Output = SessionCreateResponse;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::SessionCreate(self, reply)
    }
}

impl SlotJob for SessionForgetWrite {
    type Output = SessionForgetBatch;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::SessionForget(self, reply)
    }
}

impl SlotJob for HistoryExpiry {
    type Output = usize;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::HistoryExpiry(self, reply)
    }
}

impl SlotJob for LinkWrite {
    type Output = LinkCommit<SpaceLinkApplied>;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Links(self, reply)
    }
}

impl SlotJob for EntityVectorsWrite {
    type Output = SpaceEntityVectorsApplied;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::EntityVectors(self, reply)
    }
}

impl SlotJob for MemoryVectorsWrite {
    type Output = SpaceMemoryVectorsApplied;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::MemoryVectors(self, reply)
    }
}

impl SlotJob for StatementVectorsWrite {
    type Output = SpaceStatementVectorsApplied;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::StatementVectors(self, reply)
    }
}

impl SlotJob for StatementEmbedClaim {
    type Output = Vec<StatementEmbedCandidate>;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::StatementEmbedClaim(self, reply)
    }
}

impl SlotJob for StatementVisibilityAck {
    type Output = ();

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::StatementVisibility(self, reply)
    }
}

impl SlotJob for ClassVectorsStore {
    type Output = brain_metadata::ClassVectorsStored;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::ClassVectors(self, reply)
    }
}

impl SlotWrite {
    /// Answer the caller with `refusal`. The write never stages; a
    /// transaction stays open and retryable.
    pub fn refuse(self, refusal: OpError) {
        self.refused(refusal).send();
    }

    /// What decides whether this write may share a lane turn; `None` for a
    /// write that runs alone.
    pub fn turn_facts(&self) -> Option<TurnFacts> {
        match self {
            Self::Encode(write, _) => write.turn_facts(),
            #[cfg(test)]
            Self::ContentHit(write, _) => write.turn_facts(),
            Self::Derivations(..) | Self::MemoryVectors(..) => Some(TurnFacts::Derived),
            _ => None,
        }
    }

    /// Bytes the write keeps in memory from admission until it is answered.
    pub fn admission_bytes(&self) -> u64 {
        match self {
            Self::Encode(write, _) => write.admission_bytes(),
            _ => u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap_or(u64::MAX),
        }
    }

    fn refused(self, refusal: OpError) -> Answer {
        let result = match self {
            Self::Encode(_, reply) => Reply::Encode(reply, Err(refusal)),
            #[cfg(test)]
            Self::ContentHit(_, reply) => Reply::ContentHit(reply, Err(refusal)),
            #[cfg(test)]
            Self::RecordsEdit(_, reply) => Reply::RecordsEdit(reply, Err(refusal)),
            Self::Transaction(_, reply) => Reply::Transaction(reply, Err(refusal)),
            Self::Single(_, reply) => Reply::Single(reply, Err(refusal)),
            Self::Claim(_, reply) => Reply::Claim(reply, Err(refusal)),
            Self::Graph(_, reply) => Reply::Graph(reply, Err(refusal)),
            Self::Edit(_, reply) => Reply::Edit(reply, Err(refusal)),
            Self::Derivations(_, reply) => Reply::Derivations(reply, Err(refusal)),
            Self::ClearHint(_, reply) => Reply::ClearHint(reply, Err(refusal)),
            Self::Usage(_, reply) => Reply::Usage(reply, Err(refusal)),
            Self::RecallUsage(_, reply) => Reply::RecallUsage(reply, Err(refusal)),
            Self::Schema(_, reply) => Reply::Schema(reply, Err(refusal)),
            Self::Restore(_, reply) => Reply::Restore(reply, Err(refusal)),
            Self::SubjectErase(_, reply) => Reply::SubjectErase(reply, Err(refusal)),
            Self::KeyRotation(_, reply) => Reply::KeyRotation(reply, Err(refusal)),
            Self::Reextract(_, reply) => Reply::Reextract(reply, Err(refusal)),
            Self::Requeue(_, reply) => Reply::Requeue(reply, Err(refusal)),
            Self::SchemaPage(_, reply) => Reply::SchemaPage(reply, Err(refusal)),
            Self::Backfill(_, reply) => Reply::Backfill(reply, Err(refusal)),
            Self::Reclaim(_, reply) => Reply::Reclaim(reply, Err(refusal)),
            Self::SessionCreate(_, reply) => Reply::SessionCreate(reply, Err(refusal)),
            Self::SessionForget(_, reply) => Reply::SessionForget(reply, Err(refusal)),
            Self::HistoryExpiry(_, reply) => Reply::HistoryExpiry(reply, Err(refusal)),
            Self::Links(_, reply) => Reply::Links(reply, Err(refusal)),
            Self::EntityVectors(_, reply) => Reply::EntityVectors(reply, Err(refusal)),
            Self::StatementVectors(_, reply) => Reply::StatementVectors(reply, Err(refusal)),
            Self::StatementEmbedClaim(_, reply) => Reply::StatementEmbedClaim(reply, Err(refusal)),
            Self::StatementVisibility(_, reply) => Reply::StatementVisibility(reply, Err(refusal)),
            Self::ClassVectors(_, reply) => Reply::ClassVectors(reply, Err(refusal)),
            Self::MemoryVectors(_, reply) => Reply::MemoryVectors(reply, Err(refusal)),
            Self::Consolidation(_, reply) => Reply::Consolidation(reply, Err(refusal)),
        };
        Answer(result)
    }
}

/// The shard services a write uses besides its space's generation.
pub struct WriteEnv<'s> {
    stores: &'s NamespaceStores,
    backlog: &'s SpaceDerivationBacklog,
    flow: &'s ProcessingFlow,
    hints: &'s SpaceWorkHints,
    statement_vectors: bool,
}

impl<'s> WriteEnv<'s> {
    pub fn new(
        stores: &'s NamespaceStores,
        backlog: &'s SpaceDerivationBacklog,
        flow: &'s ProcessingFlow,
        hints: &'s SpaceWorkHints,
        statement_vectors: bool,
    ) -> Self {
        Self {
            stores,
            backlog,
            flow,
            hints,
            statement_vectors,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct LaneNotifications {
    links: bool,
    extraction: bool,
    statement_vectors: bool,
    memory_vectors: bool,
}

impl LaneNotifications {
    pub fn publish(self, hints: &SpaceWorkHints) {
        if self.links {
            hints.signal_links();
        }
        if self.extraction {
            hints.signal_extraction();
        }
        if self.statement_vectors {
            hints.signal_statement_vectors();
        }
        if self.memory_vectors {
            hints.signal_memory_vectors();
        }
    }
}

/// One space's generation as its lane holds it from a write's staging
/// through its finish: the single writer's use of its records, a reader of
/// the committed generation with its read keys, its namespace custody, and
/// the published read it was opened under.
pub struct LaneCtx<'s> {
    key: SlotKey,
    records: &'s ResidentSpaceUse,
    read: &'s SlotRead,
    custody: &'s NamespaceCustody,
    published: &'s PublishedRead,
    env: WriteEnv<'s>,
    notifications: LaneNotifications,
}

impl<'s> LaneCtx<'s> {
    pub fn new(
        key: SlotKey,
        records: &'s ResidentSpaceUse,
        read: &'s SlotRead,
        custody: &'s NamespaceCustody,
        published: &'s PublishedRead,
        env: WriteEnv<'s>,
    ) -> Self {
        Self {
            key,
            records,
            read,
            custody,
            published,
            env,
            notifications: LaneNotifications::default(),
        }
    }

    /// The writer's use of the generation.
    pub fn records(&self) -> &'s ResidentSpaceUse {
        self.records
    }

    /// A reader of the generation's committed rows.
    pub fn reader(&self) -> &'s ResidentSpaceRead {
        self.read.records()
    }

    /// The generation's read keys: existing payload keys and its name-tag
    /// key, never minting one.
    pub fn keys(&self) -> &'s GenerationReadKeys {
        self.read.keys()
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.published.identity()
    }

    pub fn custody(&self) -> &'s NamespaceCustody {
        self.custody
    }

    pub fn namespace(&self) -> NamespaceId {
        self.published.namespace()
    }

    pub fn placement(&self) -> SpacePlacement {
        self.published.placement()
    }

    pub fn binding(&self) -> GenerationBindingId {
        self.published.binding()
    }

    pub fn stores(&self) -> &'s NamespaceStores {
        self.env.stores
    }

    /// The generation's own directory, the root its vector frames live
    /// under, as the shard catalog places it.
    pub fn frame_paths(&self) -> Result<SpacePaths, OpError> {
        let identity = self.identity();
        let catalog = self.env.stores.catalog();
        let namespace = catalog
            .lookup(self.namespace())
            .filter(|paths| paths.uuid() == identity.namespace())
            .ok_or_else(|| unavailable("the shard catalog no longer places this namespace"))?;
        let generation = SpaceGenerationPaths::new(catalog.shard_root(), &namespace, identity)
            .map_err(unavailable)?;
        Ok(SpacePaths {
            root: generation.root().to_path_buf(),
        })
    }

    /// Re-measure this space's derivation queue and processing lag after apply.
    pub fn measure_backlog(&self) {
        self.env.backlog.measure(self.namespace(), self.records);
        measure_processing_backlog(self.env.flow, self.key, self.records);
    }

    /// The generation's warm memory and entity vector indexes.
    pub fn vectors(&self) -> &'s ResidentSpaceVectors {
        self.published.vectors()
    }

    /// Mark this space as holding derivation or schema rebuild work before
    /// the write that creates it reaches the WAL.
    pub fn mark_derivation(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::Derivation)?;
        self.notifications.extraction = true;
        Ok(())
    }

    /// Mark this space as holding memories awaiting links, durably, before
    /// the write that queues them reaches the WAL.
    pub fn mark_links(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::Links)?;
        self.notifications.links = true;
        Ok(())
    }

    pub fn notifications(&self) -> LaneNotifications {
        self.notifications
    }

    /// Mark this space as holding entities awaiting a vector, durably, before
    /// the derivation that queues them reaches the WAL.
    pub fn mark_entity_vectors(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::EntityVectors)?;
        self.notifications.extraction = true;
        Ok(())
    }

    /// Mark this space as holding memories awaiting their embedding,
    /// durably, before the ENCODE that queues them reaches the WAL.
    pub fn mark_memory_vectors(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::MemoryVectors)?;
        self.notifications.memory_vectors = true;
        Ok(())
    }

    pub fn statement_vectors_enabled(&self) -> bool {
        self.env.statement_vectors
    }

    pub fn mark_statement_vectors(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::StatementVectors)?;
        self.notifications.statement_vectors = true;
        Ok(())
    }

    /// Mark this space as holding memories queued for consolidation,
    /// durably, before the link record that can queue them reaches the WAL.
    pub fn mark_consolidation(&mut self) -> Result<(), OpError> {
        self.mark(SpaceWork::Consolidation)
    }

    fn mark(&mut self, kind: SpaceWork) -> Result<(), OpError> {
        self.env
            .hints
            .mark(self.env.stores, self.key, kind, now_unix_nanos()?)
    }

    /// What this space's `kind` hint is now. Take it before reading the
    /// queue a clear depends on.
    pub fn observe_hint(&self, kind: SpaceWork) -> HintObservation {
        self.env.hints.observe(self.key, kind)
    }

    /// Clear the hint `observation` saw after the queue read since was
    /// empty. Returns `false`, clearing nothing, when the space was marked
    /// since.
    pub fn clear_hint(&self, observation: HintObservation) -> Result<bool, OpError> {
        self.env.hints.clear(self.env.stores, observation)
    }

    /// Forget this space's derivation backlog once its derivation hint
    /// cleared.
    pub fn clear_backlog(&self) {
        self.env.backlog.clear(SpaceDerivationTarget::new(
            self.namespace(),
            self.identity().space(),
        ));
    }
}

/// A write whose WAL disposition is unknown faults the space; a storage
/// fault is answered as the shard's.
pub fn unresolved<T>(
    operation: &'static str,
    request_id: RequestId,
    error: WalSinkError,
) -> (Effect, Result<T, OpError>) {
    tracing::error!(error = %error, operation, "space write WAL disposition is unresolved");
    let refusal = match error {
        WalSinkError::StorageFaulted { detail } => OpError::ShardStorageFaulted { detail },
        _ => owner_faulted(),
    };
    (
        Effect::Faulted {
            fault: WriteFault::new(request_id, None),
            applied: None,
        },
        Err(refusal),
    )
}

/// A synced record the generation failed to apply faults the space until
/// replay reconciles it.
pub fn apply_failed<T>(request_id: RequestId, lsn: Lsn) -> (Effect, Result<T, OpError>) {
    (
        Effect::Faulted {
            fault: WriteFault::new(request_id, Some(lsn)),
            applied: None,
        },
        Err(owner_faulted()),
    )
}

/// The space can no longer serve: a write's outcome is unresolved or its
/// apply failed, and only replay at restart reconciles the generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteFault {
    request_id: RequestId,
    lsn: Option<Lsn>,
}

impl WriteFault {
    /// `lsn` is the synced record's LSN, when the record synced.
    pub fn new(request_id: RequestId, lsn: Option<Lsn>) -> Self {
        Self { request_id, lsn }
    }

    pub fn request_id(self) -> RequestId {
        self.request_id
    }

    pub fn lsn(self) -> Option<Lsn> {
        self.lsn
    }
}

/// Why staging stopped before a WAL record.
pub enum StageError {
    /// The caller is answered with this refusal; the space is unchanged.
    Refused(OpError),
    /// The space faulted.
    Faulted(WriteFault),
}

impl From<OpError> for StageError {
    fn from(error: OpError) -> Self {
        Self::Refused(error)
    }
}

/// One write's staging, before its reply is attached.
pub enum Stage<T, P> {
    /// Answered without a WAL record.
    Answer(Result<T, OpError>),
    /// The space faulted; the caller hears that it faulted.
    Fault(WriteFault),
    /// Append `record`, then finish `pending` with the append's outcome.
    Append { record: WalRecord, pending: P },
}

impl<T, P> From<Result<Stage<T, P>, StageError>> for Stage<T, P> {
    fn from(result: Result<Stage<T, P>, StageError>) -> Self {
        match result {
            Ok(stage) => stage,
            Err(StageError::Refused(refusal)) => Self::Answer(Err(refusal)),
            Err(StageError::Faulted(fault)) => Self::Fault(fault),
        }
    }
}

/// Measure committed work under the space's writer on the blocking pool.
pub fn measure_processing_backlog(flow: &ProcessingFlow, key: SlotKey, records: &ResidentSpaceUse) {
    let backlog = records.derivation_queue_len().and_then(|extraction| {
        Ok(ProcessingBacklog {
            extraction,
            embedding: records.memory_embed_queue_len()?,
            lexical: records.pending_lexical_change_count()?,
        })
    });
    match backlog {
        Ok(backlog) => flow.record(key, backlog),
        Err(error) => {
            tracing::warn!(space = %key.space().0, %error, "space processing lag read failed")
        }
    }
}

/// What a finished write did to its space.
pub enum Effect {
    /// The generation applied the record at `lsn`. Its watermark advances to
    /// `lsn`, then `lexical` is published.
    Applied {
        lsn: Lsn,
        lexical: Vec<LexicalChange>,
    },
    /// The space faulted. `applied` is the LSN the generation applied before
    /// the fault, if it did; the watermark advances to it.
    Faulted {
        fault: WriteFault,
        applied: Option<Lsn>,
    },
}

/// A write's answer, sent once the writer has published the write's effect.
pub struct Answer(Reply);

enum Reply {
    Encode(LaneReply<EncodeAnswer>, Result<EncodeAnswer, OpError>),
    #[cfg(test)]
    ContentHit(
        LaneReply<Option<SpaceEncodeReceipt>>,
        Result<Option<SpaceEncodeReceipt>, OpError>,
    ),
    #[cfg(test)]
    RecordsEdit(LaneReply<()>, Result<(), OpError>),
    Transaction(
        LaneReply<TxnCommitResponse>,
        Result<TxnCommitResponse, OpError>,
    ),
    Single(LaneReply<ResponseBody>, Result<Box<ResponseBody>, OpError>),
    Claim(
        LaneReply<StatementCreateResponse>,
        Result<StatementCreateResponse, OpError>,
    ),
    Graph(LaneReply<ResponseBody>, Result<Box<ResponseBody>, OpError>),
    Edit(LaneReply<ResponseBody>, Result<Box<ResponseBody>, OpError>),
    Derivations(LaneReply<BatchAnswer>, Result<BatchAnswer, OpError>),
    ClearHint(LaneReply<bool>, Result<bool, OpError>),
    RecallUsage(LaneReply<usize>, Result<usize, OpError>),
    HistoryExpiry(LaneReply<usize>, Result<usize, OpError>),
    Reclaim(LaneReply<usize>, Result<usize, OpError>),
    Usage(
        LaneReply<MemoryFeedbackResponse>,
        Result<MemoryFeedbackResponse, OpError>,
    ),
    Schema(LaneReply<ResponseBody>, Result<Box<ResponseBody>, OpError>),
    Restore(
        LaneReply<AdminRestoreOutcome>,
        Result<AdminRestoreOutcome, OpError>,
    ),
    SubjectErase(
        LaneReply<SpaceSubjectErasure>,
        Result<SpaceSubjectErasure, OpError>,
    ),
    KeyRotation(LaneReply<KeyRotation>, Result<KeyRotation, OpError>),
    Reextract(
        LaneReply<ReextractResponse>,
        Result<ReextractResponse, OpError>,
    ),
    Backfill(
        LaneReply<Option<BackfillVisit>>,
        Result<Option<BackfillVisit>, OpError>,
    ),
    Requeue(
        LaneReply<SpaceRequeueOutcome>,
        Result<SpaceRequeueOutcome, OpError>,
    ),
    SchemaPage(LaneReply<()>, Result<(), OpError>),
    SessionCreate(
        LaneReply<SessionCreateResponse>,
        Result<SessionCreateResponse, OpError>,
    ),
    SessionForget(
        LaneReply<SessionForgetBatch>,
        Result<SessionForgetBatch, OpError>,
    ),
    Links(
        LaneReply<LinkCommit<SpaceLinkApplied>>,
        Result<LinkCommit<SpaceLinkApplied>, OpError>,
    ),
    EntityVectors(
        LaneReply<SpaceEntityVectorsApplied>,
        Result<SpaceEntityVectorsApplied, OpError>,
    ),
    StatementVectors(
        LaneReply<SpaceStatementVectorsApplied>,
        Result<SpaceStatementVectorsApplied, OpError>,
    ),
    StatementEmbedClaim(
        LaneReply<Vec<StatementEmbedCandidate>>,
        Result<Vec<StatementEmbedCandidate>, OpError>,
    ),
    StatementVisibility(LaneReply<()>, Result<(), OpError>),
    ClassVectors(
        LaneReply<brain_metadata::ClassVectorsStored>,
        Result<brain_metadata::ClassVectorsStored, OpError>,
    ),
    MemoryVectors(
        LaneReply<SpaceMemoryVectorsApplied>,
        Result<SpaceMemoryVectorsApplied, OpError>,
    ),
    Consolidation(
        LaneReply<ConsolidationApplied>,
        Result<ConsolidationApplied, OpError>,
    ),
}

impl Answer {
    pub fn publish_encoded(&mut self, events: &brain_ops::EventBus) {
        if let Reply::Encode(_, Ok(answer)) = &mut self.0 {
            answer.publish_encoded(events);
        }
    }

    pub fn record_encode_stages(&mut self, stages: EncodeStages) {
        if let Reply::Encode(_, Ok(answer)) = &mut self.0 {
            answer.record_stages(stages);
        }
    }

    pub fn send(self) {
        match self.0 {
            Reply::Encode(reply, result) => reply.send(result),
            #[cfg(test)]
            Reply::ContentHit(reply, result) => reply.send(result),
            #[cfg(test)]
            Reply::RecordsEdit(reply, result) => reply.send(result),
            Reply::Transaction(reply, result) => reply.send(result),
            Reply::Single(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Claim(reply, result) => reply.send(result),
            Reply::Graph(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Edit(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Derivations(reply, result) => reply.send(result),
            Reply::ClearHint(reply, result) => reply.send(result),
            Reply::Usage(reply, result) => reply.send(result),
            Reply::RecallUsage(reply, result) => reply.send(result),
            Reply::HistoryExpiry(reply, result) => reply.send(result),
            Reply::Schema(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Restore(reply, result) => reply.send(result),
            Reply::SubjectErase(reply, result) => reply.send(result),
            Reply::KeyRotation(reply, result) => reply.send(result),
            Reply::Reextract(reply, result) => reply.send(result),
            Reply::Requeue(reply, result) => reply.send(result),
            Reply::SchemaPage(reply, result) => reply.send(result),
            Reply::Backfill(reply, result) => reply.send(result),
            Reply::Reclaim(reply, result) => reply.send(result),
            Reply::SessionCreate(reply, result) => reply.send(result),
            Reply::SessionForget(reply, result) => reply.send(result),
            Reply::Links(reply, result) => reply.send(result),
            Reply::EntityVectors(reply, result) => reply.send(result),
            Reply::StatementVectors(reply, result) => reply.send(result),
            Reply::StatementEmbedClaim(reply, result) => reply.send(result),
            Reply::StatementVisibility(reply, result) => reply.send(result),
            Reply::ClassVectors(reply, result) => reply.send(result),
            Reply::MemoryVectors(reply, result) => reply.send(result),
            Reply::Consolidation(reply, result) => reply.send(result),
        }
    }
}

/// A staged write's outcome.
pub enum Staged {
    /// Answered without a WAL record; the space is unchanged.
    Answered(Answer),
    /// The space faulted before any WAL record.
    Faulted { fault: WriteFault, answer: Answer },
    /// Append `record` while the space's writer stays held, then [`finish()`]
    /// `pending` with the append's outcome.
    Append {
        record: WalRecord,
        pending: PendingWrite,
    },
}

/// A staged write waiting for its WAL record's disposition, with its reply.
pub enum PendingWrite {
    Encode(Box<PendingEncode>, LaneReply<EncodeAnswer>),
    Transaction(Box<PendingTransaction>, LaneReply<TxnCommitResponse>),
    Single(Box<PendingTransaction>, LaneReply<ResponseBody>),
    Claim(Box<PendingClaim>, LaneReply<StatementCreateResponse>),
    Graph(PendingGraph, LaneReply<ResponseBody>),
    Edit(Box<PendingEdit>, LaneReply<ResponseBody>),
    Derivations(Box<PendingDerivations>, LaneReply<BatchAnswer>),
    Usage(Box<PendingUsage>, LaneReply<MemoryFeedbackResponse>),
    RecallUsage(PendingRecallUsage, LaneReply<usize>),
    Schema(Box<PendingSchema>, LaneReply<ResponseBody>),
    Restore(Box<PendingRestore>, LaneReply<AdminRestoreOutcome>),
    SubjectErase(Box<PendingSubjectErase>, LaneReply<SpaceSubjectErasure>),
    KeyRotation(Box<PendingKeyRotation>, LaneReply<KeyRotation>),
    Reextract(Box<PendingReextract>, LaneReply<ReextractResponse>),
    Requeue(Box<PendingRequeue>, LaneReply<SpaceRequeueOutcome>),
    SchemaPage(Box<PendingSchemaPage>, LaneReply<()>),
    Backfill(Box<PendingBackfill>, LaneReply<Option<BackfillVisit>>),
    Reclaim(Box<PendingReclaim>, LaneReply<usize>),
    SessionCreate(Box<PendingSessionCreate>, LaneReply<SessionCreateResponse>),
    SessionForget(Box<PendingSessionForget>, LaneReply<SessionForgetBatch>),
    Links(Box<PendingLinks>, LaneReply<LinkCommit<SpaceLinkApplied>>),
    EntityVectors(
        Box<PendingEntityVectors>,
        LaneReply<SpaceEntityVectorsApplied>,
    ),
    StatementVectors(
        Box<PendingStatementVectors>,
        LaneReply<SpaceStatementVectorsApplied>,
    ),
    MemoryVectors(
        Box<PendingMemoryVectors>,
        LaneReply<SpaceMemoryVectorsApplied>,
    ),
    Consolidation(Box<PendingConsolidation>, LaneReply<ConsolidationApplied>),
}

enum MemoryTransition {
    Retire,
    Invalidate,
}

impl PendingWrite {
    fn memory_transition(&self) -> Option<MemoryTransition> {
        match self {
            Self::Restore(..) | Self::SubjectErase(..) => Some(MemoryTransition::Invalidate),
            Self::Encode(pending, _) if pending.predecessor().is_some() => {
                Some(MemoryTransition::Retire)
            }
            Self::Transaction(pending, _) | Self::Single(pending, _)
                if pending.retires_memories() =>
            {
                Some(MemoryTransition::Retire)
            }
            Self::SessionForget(pending, _) if pending.retires_memories() => {
                Some(MemoryTransition::Retire)
            }
            _ => None,
        }
    }
}

/// A finished write: its effect on the space and its caller's answer.
pub struct Finished {
    effect: Effect,
    answer: Answer,
}

impl Finished {
    pub fn into_parts(self) -> (Effect, Answer) {
        (self.effect, self.answer)
    }
}

/// Whether the record can make a statement eligible or change its embed input.
fn marks_statement_vectors(write: &SlotWrite) -> bool {
    match write {
        SlotWrite::Derivations(..)
        | SlotWrite::Claim(..)
        | SlotWrite::Edit(..)
        | SlotWrite::Transaction(..)
        | SlotWrite::Restore(..)
        | SlotWrite::SubjectErase(..)
        | SlotWrite::Requeue(..)
        | SlotWrite::Backfill(..)
        | SlotWrite::Reclaim(..)
        | SlotWrite::Graph(..)
        | SlotWrite::Single(..)
        | SlotWrite::SessionForget(..) => true,
        SlotWrite::Reextract(..)
        | SlotWrite::Encode(..)
        | SlotWrite::KeyRotation(..)
        | SlotWrite::ClearHint(..)
        | SlotWrite::Usage(..)
        | SlotWrite::RecallUsage(..)
        | SlotWrite::Schema(..)
        | SlotWrite::SchemaPage(..)
        | SlotWrite::SessionCreate(..)
        | SlotWrite::Links(..)
        | SlotWrite::HistoryExpiry(..)
        | SlotWrite::Consolidation(..)
        | SlotWrite::EntityVectors(..)
        | SlotWrite::StatementVectors(..)
        | SlotWrite::StatementEmbedClaim(..)
        | SlotWrite::StatementVisibility(..)
        | SlotWrite::ClassVectors(..)
        | SlotWrite::MemoryVectors(..) => false,
        #[cfg(test)]
        SlotWrite::ContentHit(..) | SlotWrite::RecordsEdit(..) => false,
    }
}

/// Decide `write` against the space. Blocking; never awaits.
pub fn stage(ctx: &mut LaneCtx<'_>, write: SlotWrite) -> Staged {
    if ctx.statement_vectors_enabled() && marks_statement_vectors(&write) {
        if let Err(error) = ctx.mark_statement_vectors() {
            return Staged::Answered(write.refused(error));
        }
    }
    match write {
        SlotWrite::Encode(job, reply) => attach(
            job.stage(ctx),
            reply,
            |reply, result| {
                Reply::Encode(reply, result.map(|applied| EncodeAnswer::new(Ok(applied))))
            },
            |pending, reply| PendingWrite::Encode(Box::new(pending), reply),
        ),
        #[cfg(test)]
        SlotWrite::ContentHit(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::ContentHit,
            |never: Infallible, _| match never {},
        ),
        SlotWrite::Transaction(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::Transaction,
            |pending, reply| PendingWrite::Transaction(Box::new(pending), reply),
        ),
        SlotWrite::Single(job, reply) => attach(
            job.stage(ctx),
            reply,
            |reply, result| Reply::Single(reply, result.map(Box::new)),
            |pending, reply| PendingWrite::Single(Box::new(pending), reply),
        ),
        SlotWrite::Claim(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Claim, |pending, reply| {
                PendingWrite::Claim(Box::new(pending), reply)
            })
        }
        SlotWrite::Graph(job, reply) => attach(
            job.stage(ctx),
            reply,
            |reply, result| Reply::Graph(reply, result.map(Box::new)),
            PendingWrite::Graph,
        ),
        SlotWrite::Edit(job, reply) => attach(
            job.stage(ctx),
            reply,
            |reply, result| Reply::Edit(reply, result.map(Box::new)),
            |pending, reply| PendingWrite::Edit(Box::new(pending), reply),
        ),
        SlotWrite::Derivations(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::Derivations,
            |pending, reply| PendingWrite::Derivations(Box::new(pending), reply),
        ),
        SlotWrite::ClearHint(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::ClearHint,
            |never: Infallible, _| match never {},
        ),
        SlotWrite::Usage(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Usage, |pending, reply| {
                PendingWrite::Usage(Box::new(pending), reply)
            })
        }
        SlotWrite::RecallUsage(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::RecallUsage,
            PendingWrite::RecallUsage,
        ),
        SlotWrite::Schema(job, reply) => attach(
            job.stage(ctx),
            reply,
            |reply, result| Reply::Schema(reply, result.map(Box::new)),
            |pending, reply| PendingWrite::Schema(Box::new(pending), reply),
        ),
        SlotWrite::Restore(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Restore, |pending, reply| {
                PendingWrite::Restore(Box::new(pending), reply)
            })
        }
        SlotWrite::SubjectErase(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::SubjectErase,
            |pending, reply| PendingWrite::SubjectErase(Box::new(pending), reply),
        ),
        SlotWrite::KeyRotation(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::KeyRotation,
            |pending, reply| PendingWrite::KeyRotation(Box::new(pending), reply),
        ),
        SlotWrite::Reextract(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Reextract, |pending, reply| {
                PendingWrite::Reextract(Box::new(pending), reply)
            })
        }
        SlotWrite::Requeue(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Requeue, |pending, reply| {
                PendingWrite::Requeue(Box::new(pending), reply)
            })
        }
        SlotWrite::SchemaPage(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::SchemaPage,
            |pending, reply| PendingWrite::SchemaPage(Box::new(pending), reply),
        ),
        SlotWrite::Backfill(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Backfill, |pending, reply| {
                PendingWrite::Backfill(Box::new(pending), reply)
            })
        }
        SlotWrite::Reclaim(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Reclaim, |pending, reply| {
                PendingWrite::Reclaim(Box::new(pending), reply)
            })
        }
        SlotWrite::SessionCreate(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::SessionCreate,
            |pending, reply| PendingWrite::SessionCreate(Box::new(pending), reply),
        ),
        SlotWrite::SessionForget(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::SessionForget,
            |pending, reply| PendingWrite::SessionForget(Box::new(pending), reply),
        ),
        SlotWrite::HistoryExpiry(job, reply) => {
            Staged::Answered(Answer(Reply::HistoryExpiry(reply, job.commit(ctx))))
        }
        #[cfg(test)]
        SlotWrite::RecordsEdit(RecordsEdit(edit), reply) => {
            Staged::Answered(Answer(Reply::RecordsEdit(reply, edit(ctx))))
        }
        SlotWrite::Links(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Links, |pending, reply| {
                PendingWrite::Links(Box::new(pending), reply)
            })
        }
        SlotWrite::EntityVectors(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::EntityVectors,
            |pending, reply| PendingWrite::EntityVectors(Box::new(pending), reply),
        ),
        SlotWrite::StatementVectors(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::StatementVectors,
            |pending, reply| PendingWrite::StatementVectors(Box::new(pending), reply),
        ),
        SlotWrite::StatementEmbedClaim(job, reply) => {
            Staged::Answered(Answer(Reply::StatementEmbedClaim(reply, job.commit(ctx))))
        }
        SlotWrite::StatementVisibility(job, reply) => {
            Staged::Answered(Answer(Reply::StatementVisibility(reply, job.commit(ctx))))
        }
        SlotWrite::ClassVectors(job, reply) => {
            Staged::Answered(Answer(Reply::ClassVectors(reply, job.commit(ctx))))
        }
        SlotWrite::MemoryVectors(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::MemoryVectors,
            |pending, reply| PendingWrite::MemoryVectors(Box::new(pending), reply),
        ),
        SlotWrite::Consolidation(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::Consolidation,
            |pending, reply| PendingWrite::Consolidation(Box::new(pending), reply),
        ),
    }
}

/// Apply `pending` given its WAL record's disposition. Blocking; never awaits.
pub fn finish(
    ctx: &LaneCtx<'_>,
    pending: PendingWrite,
    receipt: Result<DurableLsn, WalSinkError>,
) -> Finished {
    let outcome = receipt.clone().map(DurableLsn::lsn);
    let restores_source = matches!(&pending, PendingWrite::Restore(..));
    let memory_change = pending
        .memory_transition()
        .filter(|_| outcome.is_ok())
        .map(|transition| (ctx.vectors().begin_memory_change(), transition));
    let mut finished = match pending {
        PendingWrite::Encode(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Encode(reply, Ok(EncodeAnswer::new(result)))),
            }
        }
        PendingWrite::Transaction(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            let result = result.and_then(|settled| match settled {
                SettledTransaction::Scoped(response) => Ok(response),
                SettledTransaction::Single(_) | SettledTransaction::Admin => Err(
                    OpError::Internal("transaction commit settled as a single operation".into()),
                ),
            });
            Finished {
                effect,
                answer: Answer(Reply::Transaction(reply, result)),
            }
        }
        PendingWrite::Single(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            let result = result.and_then(|settled| match settled {
                SettledTransaction::Single(response) => Ok(response),
                SettledTransaction::Scoped(_) | SettledTransaction::Admin => Err(
                    OpError::Internal("single operation settled as a transaction commit".into()),
                ),
            });
            Finished {
                effect,
                answer: Answer(Reply::Single(reply, result)),
            }
        }
        PendingWrite::Claim(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Claim(reply, result)),
            }
        }
        PendingWrite::Graph(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Graph(reply, result.map(Box::new))),
            }
        }
        PendingWrite::Edit(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Edit(reply, result.map(Box::new))),
            }
        }
        PendingWrite::Derivations(pending, reply) => {
            let (effect, result, clock) = pending.finish(ctx, outcome);
            if matches!(result, Ok(Ok(_))) {
                clock.settle();
            }
            Finished {
                effect,
                answer: Answer(Reply::Derivations(reply, result)),
            }
        }
        PendingWrite::Usage(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Usage(reply, result)),
            }
        }
        PendingWrite::RecallUsage(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::RecallUsage(reply, result)),
            }
        }
        PendingWrite::Schema(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Schema(reply, result.map(Box::new))),
            }
        }
        PendingWrite::Restore(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Restore(reply, result)),
            }
        }
        PendingWrite::SubjectErase(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::SubjectErase(reply, result)),
            }
        }
        PendingWrite::KeyRotation(pending, reply) => {
            let (effect, result) = pending.finish(ctx, receipt);
            Finished {
                effect,
                answer: Answer(Reply::KeyRotation(reply, result)),
            }
        }
        PendingWrite::Reextract(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Reextract(reply, result)),
            }
        }
        PendingWrite::Requeue(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Requeue(reply, result)),
            }
        }
        PendingWrite::SchemaPage(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::SchemaPage(reply, result)),
            }
        }
        PendingWrite::Backfill(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Backfill(reply, result)),
            }
        }
        PendingWrite::Reclaim(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Reclaim(reply, result)),
            }
        }
        PendingWrite::SessionCreate(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::SessionCreate(reply, result)),
            }
        }
        PendingWrite::SessionForget(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::SessionForget(reply, result)),
            }
        }
        PendingWrite::Links(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Links(reply, result)),
            }
        }
        PendingWrite::EntityVectors(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::EntityVectors(reply, result)),
            }
        }
        PendingWrite::StatementVectors(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::StatementVectors(reply, result)),
            }
        }
        PendingWrite::MemoryVectors(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::MemoryVectors(reply, result)),
            }
        }
        PendingWrite::Consolidation(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Consolidation(reply, result)),
            }
        }
    };
    add_derived_source_changes(ctx, &mut finished, restores_source);
    if let (Some((change, transition)), Effect::Applied { lexical, .. }) =
        (memory_change, &finished.effect)
    {
        let retired = lexical.iter().filter_map(|change| match change {
            LexicalChange::MemoryForgotten { id, .. } => Some(*id),
            _ => None,
        });
        change.finish(retired, matches!(transition, MemoryTransition::Invalidate));
    }
    if let Effect::Applied { lexical, .. } = &finished.effect {
        evict_erased_questions(ctx, lexical);
    }
    finished
}

/// A hard-forgotten memory's answered questions stop scoring with the commit
/// that erased their stored rows.
fn evict_erased_questions(ctx: &LaneCtx<'_>, changes: &[LexicalChange]) {
    let hype = ctx.vectors().hype();
    for change in changes {
        if let LexicalChange::MemoryForgotten { id, hard: true, .. } = change {
            hype.remove_source(*id);
        }
    }
}

/// Apply a run of synced ENCODEs, in LSN order, in one metadata commit; see
/// [`PendingEncode::finish_run`]. Blocking; never awaits.
pub fn finish_encodes(
    ctx: &LaneCtx<'_>,
    run: Vec<(Box<PendingEncode>, LaneReply<EncodeAnswer>, Lsn)>,
) -> Vec<Finished> {
    let mut replies = Vec::with_capacity(run.len());
    let encodes = run
        .into_iter()
        .map(|(pending, reply, lsn)| {
            replies.push(reply);
            (*pending, lsn)
        })
        .collect();
    PendingEncode::finish_run(ctx, encodes)
        .into_iter()
        .zip(replies)
        .map(|((effect, result), reply)| {
            let mut finished = Finished {
                effect,
                answer: Answer(Reply::Encode(reply, Ok(EncodeAnswer::new(result)))),
            };
            add_derived_source_changes(ctx, &mut finished, false);
            finished
        })
        .collect()
}

/// An applied write also invalidates the lexical documents derived from
/// the sources it changed.
fn add_derived_source_changes(ctx: &LaneCtx<'_>, finished: &mut Finished, restores_source: bool) {
    if let Effect::Applied { lexical, .. } = &mut finished.effect {
        let changes = derived_source_lexical_changes(ctx, lexical, restores_source);
        match changes {
            Ok(changes) => lexical.extend(changes),
            Err(error) => {
                tracing::warn!(%error, "derived source lexical changes could not be loaded")
            }
        }
    }
}

fn derived_source_lexical_changes(
    ctx: &LaneCtx<'_>,
    changes: &[LexicalChange],
    restores_source: bool,
) -> Result<Vec<LexicalChange>, String> {
    let mut sources = changes
        .iter()
        .filter_map(|change| match change {
            LexicalChange::MemoryWritten { id, space, .. } if restores_source => {
                Some((*id, *space))
            }
            _ => None,
        })
        .peekable();
    if sources.peek().is_none() {
        return Ok(Vec::new());
    }
    ctx.records().with_scoped_snapshot(
        |error| error.to_string(),
        |txn, scope| {
            let mut documents = Vec::new();
            for (source, space) in sources {
                documents.push(LexicalChange::DerivedSourceInvalidated {
                    space: brain_index::SpaceAddress::new(ctx.namespace(), space),
                    source,
                });
                brain_ops::index::text_indexer::statement::visit_source_derived_documents(
                    txn,
                    ctx.identity(),
                    scope,
                    ctx.keys(),
                    source,
                    |document| {
                        documents.push(LexicalChange::DerivedDocumentIndexed(document));
                        Ok(())
                    },
                )
                .map_err(|error| error.to_string())?;
            }
            Ok(documents)
        },
    )
}

fn attach<T, P, O>(
    stage: Stage<T, P>,
    reply: LaneReply<O>,
    answer: impl FnOnce(LaneReply<O>, Result<T, OpError>) -> Reply,
    pending: impl FnOnce(P, LaneReply<O>) -> PendingWrite,
) -> Staged {
    match stage {
        Stage::Answer(result) => Staged::Answered(Answer(answer(reply, result))),
        Stage::Fault(fault) => Staged::Faulted {
            fault,
            answer: Answer(answer(reply, Err(owner_faulted()))),
        },
        Stage::Append {
            record,
            pending: staged,
        } => Staged::Append {
            record,
            pending: pending(staged, reply),
        },
    }
}
