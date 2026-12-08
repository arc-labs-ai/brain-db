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
use brain_metadata::{GenerationReadKeys, SpaceEncodeReceipt, SpacePlacement, SpaceWork};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{AdminRestoreOutcome, OpError};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRead, ResidentSpaceUse};
use brain_protocol::envelope::response::{MemoryFeedbackResponse, ResponseBody, TxnCommitResponse};
use brain_protocol::StatementCreateResponse;
use brain_storage::wal::{Lsn, WalRecord};
use brain_storage::SpaceIdentity;
use brain_workers::workers::SpaceDerivationTarget;

use super::admin::{PendingRequeue, PendingRestore, RequeueWrite, RestoreWrite};
use super::backlog::SpaceDerivationBacklog;
use super::custody::NamespaceCustody;
use super::derivation::{
    BatchAnswer, ClaimWrite, DerivationBatch, GraphWrite, HintClear, PendingClaim,
    PendingDerivations, PendingGraph,
};
use super::encode::{ContentHitWrite, EncodeWrite, PendingEncode};
use super::errors::owner_faulted;
use super::now_unix_nanos;
use super::registry::{
    HintObservation, LaneWork, PublishedRead, SlotKey, SlotRead, SpaceWorkHints,
};
use super::transaction::{PendingTransaction, SettledTransaction, SingleWrite, TransactionWrite};
use super::usage::{PendingUsage, UsageWrite};
use super::SpaceRequeueOutcome;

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
    Encode(EncodeWrite, LaneReply<SpaceEncodeReceipt>),
    /// An ENCODE probe: a prior receipt or a content hit, never a WAL record.
    ContentHit(ContentHitWrite, LaneReply<Option<SpaceEncodeReceipt>>),
    /// TXN_COMMIT of a scoped transaction.
    Transaction(TransactionWrite, LaneReply<TxnCommitResponse>),
    /// FORGET, LINK or UNLINK outside a transaction.
    Single(SingleWrite, LaneReply<ResponseBody>),
    /// STATEMENT_CREATE as a claim of the generation.
    Claim(ClaimWrite, LaneReply<StatementCreateResponse>),
    /// ENTITY_CREATE or RELATION_CREATE: a one-member derivation record.
    Graph(GraphWrite, LaneReply<ResponseBody>),
    /// An extractor batch: one derivation record of up to 16 members.
    Derivations(DerivationBatch, LaneReply<BatchAnswer>),
    /// The derivation hint's clear, decided on the queue as the writer sees
    /// it; never a WAL record.
    ClearHint(HintClear, LaneReply<bool>),
    /// MEMORY_FEEDBACK: one usage record counting the caller's verdicts.
    Usage(UsageWrite, LaneReply<MemoryFeedbackResponse>),
    /// An operator restore of a soft-forgotten memory.
    Restore(RestoreWrite, LaneReply<AdminRestoreOutcome>),
    /// An operator requeue of memories for derivation.
    Requeue(RequeueWrite, LaneReply<SpaceRequeueOutcome>),
}

impl SlotJob for EncodeWrite {
    type Output = SpaceEncodeReceipt;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Encode(self, reply)
    }
}

impl SlotJob for ContentHitWrite {
    type Output = Option<SpaceEncodeReceipt>;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::ContentHit(self, reply)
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

impl SlotJob for RestoreWrite {
    type Output = AdminRestoreOutcome;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Restore(self, reply)
    }
}

impl SlotJob for RequeueWrite {
    type Output = SpaceRequeueOutcome;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::Requeue(self, reply)
    }
}

impl LaneWork for SlotWrite {
    /// The write never stages; a transaction stays open and retryable.
    fn refuse(self, refusal: OpError) {
        match self {
            Self::Encode(_, reply) => reply.send(Err(refusal)),
            Self::ContentHit(_, reply) => reply.send(Err(refusal)),
            Self::Transaction(_, reply) => reply.send(Err(refusal)),
            Self::Single(_, reply) => reply.send(Err(refusal)),
            Self::Claim(_, reply) => reply.send(Err(refusal)),
            Self::Graph(_, reply) => reply.send(Err(refusal)),
            Self::Derivations(_, reply) => reply.send(Err(refusal)),
            Self::ClearHint(_, reply) => reply.send(Err(refusal)),
            Self::Usage(_, reply) => reply.send(Err(refusal)),
            Self::Restore(_, reply) => reply.send(Err(refusal)),
            Self::Requeue(_, reply) => reply.send(Err(refusal)),
        }
    }
}

/// The shard services a write uses besides its space's generation.
pub struct WriteEnv<'s> {
    stores: &'s NamespaceStores,
    backlog: &'s SpaceDerivationBacklog,
    hints: &'s SpaceWorkHints,
}

impl<'s> WriteEnv<'s> {
    pub fn new(
        stores: &'s NamespaceStores,
        backlog: &'s SpaceDerivationBacklog,
        hints: &'s SpaceWorkHints,
    ) -> Self {
        Self {
            stores,
            backlog,
            hints,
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

    /// Re-measure this space's derivation queue after a write applied.
    pub fn measure_backlog(&self) {
        self.env.backlog.measure(self.namespace(), self.records);
    }

    /// Mark this space as holding memories awaiting derivation, durably,
    /// before the write that queues them reaches the WAL.
    pub fn mark_derivation(&mut self) -> Result<(), OpError> {
        self.env.hints.mark(
            self.env.stores,
            self.key,
            SpaceWork::Derivation,
            now_unix_nanos()?,
        )
    }

    /// What this space's derivation hint is now. Take it before reading the
    /// queue a clear depends on.
    pub fn observe_derivation(&self) -> HintObservation {
        self.env.hints.observe(self.key, SpaceWork::Derivation)
    }

    /// Clear the derivation hint `observation` saw, and this space's backlog,
    /// after the queue read since was empty. Returns `false`, clearing
    /// nothing, when the space was marked since.
    pub fn clear_derivation_hint(&mut self, observation: HintObservation) -> Result<bool, OpError> {
        if !self.env.hints.clear(self.env.stores, observation)? {
            return Ok(false);
        }
        self.env.backlog.clear(SpaceDerivationTarget::new(
            self.namespace(),
            self.identity().space(),
        ));
        Ok(true)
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
    Encode(
        LaneReply<SpaceEncodeReceipt>,
        Result<SpaceEncodeReceipt, OpError>,
    ),
    ContentHit(
        LaneReply<Option<SpaceEncodeReceipt>>,
        Result<Option<SpaceEncodeReceipt>, OpError>,
    ),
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
    Derivations(LaneReply<BatchAnswer>, Result<BatchAnswer, OpError>),
    ClearHint(LaneReply<bool>, Result<bool, OpError>),
    Usage(
        LaneReply<MemoryFeedbackResponse>,
        Result<MemoryFeedbackResponse, OpError>,
    ),
    Restore(
        LaneReply<AdminRestoreOutcome>,
        Result<AdminRestoreOutcome, OpError>,
    ),
    Requeue(
        LaneReply<SpaceRequeueOutcome>,
        Result<SpaceRequeueOutcome, OpError>,
    ),
}

impl Answer {
    pub fn send(self) {
        match self.0 {
            Reply::Encode(reply, result) => reply.send(result),
            Reply::ContentHit(reply, result) => reply.send(result),
            Reply::Transaction(reply, result) => reply.send(result),
            Reply::Single(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Claim(reply, result) => reply.send(result),
            Reply::Graph(reply, result) => reply.send(result.map(|body| *body)),
            Reply::Derivations(reply, result) => reply.send(result),
            Reply::ClearHint(reply, result) => reply.send(result),
            Reply::Usage(reply, result) => reply.send(result),
            Reply::Restore(reply, result) => reply.send(result),
            Reply::Requeue(reply, result) => reply.send(result),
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
    Encode(Box<PendingEncode>, LaneReply<SpaceEncodeReceipt>),
    Transaction(Box<PendingTransaction>, LaneReply<TxnCommitResponse>),
    Single(Box<PendingTransaction>, LaneReply<ResponseBody>),
    Claim(Box<PendingClaim>, LaneReply<StatementCreateResponse>),
    Graph(PendingGraph, LaneReply<ResponseBody>),
    Derivations(PendingDerivations, LaneReply<BatchAnswer>),
    Usage(Box<PendingUsage>, LaneReply<MemoryFeedbackResponse>),
    Restore(Box<PendingRestore>, LaneReply<AdminRestoreOutcome>),
    Requeue(Box<PendingRequeue>, LaneReply<SpaceRequeueOutcome>),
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

/// Decide `write` against the space. Blocking; never awaits.
pub fn stage(ctx: &mut LaneCtx<'_>, write: SlotWrite) -> Staged {
    match write {
        SlotWrite::Encode(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Encode, |pending, reply| {
                PendingWrite::Encode(Box::new(pending), reply)
            })
        }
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
        SlotWrite::Derivations(job, reply) => attach(
            job.stage(ctx),
            reply,
            Reply::Derivations,
            PendingWrite::Derivations,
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
        SlotWrite::Restore(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Restore, |pending, reply| {
                PendingWrite::Restore(Box::new(pending), reply)
            })
        }
        SlotWrite::Requeue(job, reply) => {
            attach(job.stage(ctx), reply, Reply::Requeue, |pending, reply| {
                PendingWrite::Requeue(Box::new(pending), reply)
            })
        }
    }
}

/// Apply `pending` given its WAL record's disposition. Blocking; never awaits.
pub fn finish(
    ctx: &LaneCtx<'_>,
    pending: PendingWrite,
    outcome: Result<Lsn, WalSinkError>,
) -> Finished {
    match pending {
        PendingWrite::Encode(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Encode(reply, result)),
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
        PendingWrite::Derivations(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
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
        PendingWrite::Restore(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Restore(reply, result)),
            }
        }
        PendingWrite::Requeue(pending, reply) => {
            let (effect, result) = pending.finish(ctx, outcome);
            Finished {
                effect,
                answer: Answer(Reply::Requeue(reply, result)),
            }
        }
    }
}

fn attach<T, P>(
    stage: Stage<T, P>,
    reply: LaneReply<T>,
    answer: impl FnOnce(LaneReply<T>, Result<T, OpError>) -> Reply,
    pending: impl FnOnce(P, LaneReply<T>) -> PendingWrite,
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
