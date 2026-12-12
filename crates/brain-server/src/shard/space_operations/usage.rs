//! Explicit memory feedback and asynchronous recall hits are counted in the
//! space's exact generation.
//!
//! The space's lane checks the feedback, appends one `SpaceUsage` record, counts the
//! batch that record carries and then answers. A repeat of a recorded request
//! id with the same content answers what the first request recorded and
//! appends nothing; with other content it is a conflict. A memory the space
//! does not hold as active, another space's memory included, is answered as
//! unknown and is not counted.
//!
//! A record's body is the request digest and its verdicts in ascending memory
//! order; [`usage_batch_of_record`] rebuilds the batch the record counts, on
//! the lane after the append and on replay alike.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use brain_core::MemoryId;
use brain_metadata::space_usage::{
    commit_space_usage, read_space_usage_receipt, RecallHit, SpaceUsageBatch, SpaceUsageInvalid,
    SpaceUsageOutcome, UsageFeedback, UsageTarget, UsageVerdict, MAX_RECALL_HIT_MEMORIES,
};
use brain_ops::writer::WalSinkError;
use brain_ops::{
    check_feedback, commit_feedback, FeedbackCommit, NativeFeedback, OpError, RequestCaller,
    DEFAULT_ACCESS_BUFFER_CAPACITY,
};
use brain_protocol::envelope::request::MemoryFeedbackRequest;
use brain_protocol::envelope::response::MemoryFeedbackResponse;
use brain_storage::wal::payload::SpaceUsagePayload;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::{SpaceAccessSource, WorkerError};
use parking_lot::Mutex;

use super::errors::{unavailable, use_refusal};
use super::registry::{JobClass, SlotKey};
use super::writes::{
    apply_failed, unresolved, Effect, LaneCtx, LaneReply, SlotJob, SlotWrite, Stage, StageError,
};
use super::{now_unix_nanos, require_scope, SpaceOperations};

/// Explicit feedback body:
/// `kind u8 | digest (32) | count u8 | count × (memory (16, big-endian) | verdict u8)`.
const BODY_SCHEMA: u8 = 1;
/// Recall-hit body: `kind u8 | batch (8, big-endian) | memory (16, big-endian)*`.
const RECALL_HITS: u8 = 0;
const BODY_HEADER_LEN: usize = 1 + 32 + 1;
const BODY_ITEM_LEN: usize = 16 + 1;

const VERDICT_USED: u8 = 0;
const VERDICT_NOT_USED: u8 = 1;
const VERDICT_WRONG: u8 = 2;

/// A `SpaceUsage` record body this shard cannot count.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UsageRecordError {
    #[error("usage record body is truncated")]
    Truncated,
    #[error("usage record body schema {0} is unknown")]
    Schema(u8),
    #[error("usage record verdict {0} is unknown")]
    Verdict(u8),
    #[error("usage record body has trailing bytes")]
    TrailingBytes,
    #[error("recall hits request id does not match its batch")]
    RecallRequestId,
    #[error("usage record batch: {0}")]
    Batch(#[from] SpaceUsageInvalid),
}

/// The feedback batch `record` counts: its generation, local namespace and
/// staging time, its request id, and the digest and verdicts of its body.
pub fn usage_batch_of_record(
    record: &SpaceUsagePayload,
) -> Result<SpaceUsageBatch, UsageRecordError> {
    let body = record.body();
    if let Some((&RECALL_HITS, payload)) = body.split_first() {
        return recall_hits_of_record(record, payload);
    }
    let header = body
        .get(..BODY_HEADER_LEN)
        .ok_or(UsageRecordError::Truncated)?;
    if header[0] != BODY_SCHEMA {
        return Err(UsageRecordError::Schema(header[0]));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&header[1..33]);
    let count = usize::from(header[33]);
    let items = &body[BODY_HEADER_LEN..];
    if items.len() < count * BODY_ITEM_LEN {
        return Err(UsageRecordError::Truncated);
    }
    if items.len() > count * BODY_ITEM_LEN {
        return Err(UsageRecordError::TrailingBytes);
    }
    let items = items
        .as_chunks::<BODY_ITEM_LEN>()
        .0
        .iter()
        .map(|item| {
            let mut memory = [0u8; 16];
            memory.copy_from_slice(&item[..16]);
            Ok(UsageFeedback {
                memory: MemoryId::from_raw(u128::from_be_bytes(memory)),
                verdict: verdict_of_byte(item[16])?,
            })
        })
        .collect::<Result<Vec<_>, UsageRecordError>>()?;
    let target = UsageTarget {
        identity: record.identity(),
        namespace: record.local_namespace(),
        at_unix_nanos: record.at_unix_nanos(),
    };
    Ok(SpaceUsageBatch::feedback(
        target,
        record.request_id(),
        digest,
        &items,
    )?)
}

/// Recall-hit records count one access per distinct memory in the batch.
fn recall_hits_of_record(
    record: &SpaceUsagePayload,
    payload: &[u8],
) -> Result<SpaceUsageBatch, UsageRecordError> {
    let (sequence, memories) = payload
        .split_first_chunk::<8>()
        .ok_or(UsageRecordError::Truncated)?;
    let (memories, tail) = memories.as_chunks::<16>();
    if !tail.is_empty() {
        return Err(UsageRecordError::TrailingBytes);
    }
    if memories.len() > MAX_RECALL_HIT_MEMORIES {
        return Err(SpaceUsageInvalid::TooMany {
            limit: MAX_RECALL_HIT_MEMORIES,
        }
        .into());
    }
    let hits: Vec<_> = memories
        .iter()
        .map(|memory| RecallHit {
            memory: MemoryId::from_raw(u128::from_be_bytes(*memory)),
            recalls: 1,
        })
        .collect();
    let target = UsageTarget {
        identity: record.identity(),
        namespace: record.local_namespace(),
        at_unix_nanos: record.at_unix_nanos(),
    };
    let batch = SpaceUsageBatch::recall_hits(target, u64::from_be_bytes(*sequence), &hits)?;
    if batch.request_id() != record.request_id() {
        return Err(UsageRecordError::RecallRequestId);
    }
    Ok(batch)
}

#[derive(Default)]
pub struct RecallAccesses {
    pending: Mutex<HashSet<(SlotKey, SpaceIdentity, MemoryId)>>,
}

impl RecallAccesses {
    pub fn record(
        &self,
        key: SlotKey,
        identity: SpaceIdentity,
        memories: &[brain_protocol::ops::memory::MemoryResult],
    ) {
        let mut pending = self.pending.lock();
        for memory in memories {
            if pending.len() >= DEFAULT_ACCESS_BUFFER_CAPACITY {
                break;
            }
            pending.insert((key, identity, MemoryId::from_raw(memory.memory_id)));
        }
    }
}

impl SpaceAccessSource for SpaceOperations {
    fn apply_accesses(
        self: Arc<Self>,
        limit: usize,
        deadline: Instant,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>>>> {
        Box::pin(async move {
            let mut spaces = HashMap::<_, Vec<_>>::new();
            {
                let mut pending = self.recall_accesses.pending.lock();
                for (key, identity, memory) in pending.extract_if(|_| true).take(limit) {
                    spaces.entry((key, identity)).or_default().push(memory);
                }
            }
            let mut applied = 0;
            let mut failure = None;
            for ((key, identity), memories) in spaces {
                for chunk in memories.chunks(MAX_RECALL_HIT_MEMORIES) {
                    if Instant::now() >= deadline {
                        let mut pending = self.recall_accesses.pending.lock();
                        let remaining = DEFAULT_ACCESS_BUFFER_CAPACITY - pending.len();
                        pending.extend(chunk.iter().take(remaining).map(|&id| (key, identity, id)));
                        continue;
                    }
                    let write = RecallUsageWrite {
                        identity,
                        memories: chunk.to_vec(),
                    };
                    match self
                        .submit(key, write, JobClass::Background, Some(deadline))
                        .await
                    {
                        Ok(count) => applied += count,
                        Err(error) => {
                            failure.get_or_insert_with(|| WorkerError::Ops(error.to_string()));
                        }
                    }
                }
            }
            failure.map_or(Ok(applied), Err)
        })
    }
}

pub struct RecallUsageWrite {
    identity: SpaceIdentity,
    memories: Vec<MemoryId>,
}

impl SlotJob for RecallUsageWrite {
    type Output = usize;

    fn into_write(self, reply: LaneReply<usize>) -> SlotWrite {
        SlotWrite::RecallUsage(self, reply)
    }
}

impl RecallUsageWrite {
    pub fn stage(self, ctx: &LaneCtx<'_>) -> Stage<usize, PendingRecallUsage> {
        self.try_stage(ctx).into()
    }

    fn try_stage(self, ctx: &LaneCtx<'_>) -> Result<Stage<usize, PendingRecallUsage>, StageError> {
        if self.identity != ctx.identity() {
            return Ok(Stage::Answer(Ok(0)));
        }
        let target = UsageTarget {
            identity: self.identity,
            namespace: ctx.namespace(),
            at_unix_nanos: now_unix_nanos()?,
        };
        let random = uuid::Uuid::new_v4().as_u128();
        let sequence = ((random >> 64) ^ random) as u64;
        let hits: Vec<_> = self
            .memories
            .into_iter()
            .map(|memory| RecallHit { memory, recalls: 1 })
            .collect();
        let batch = SpaceUsageBatch::recall_hits(target, sequence, &hits)
            .map_err(|error| OpError::Internal(error.to_string()))?;
        let mut body = Vec::with_capacity(9 + 16 * hits.len());
        body.push(RECALL_HITS);
        body.extend_from_slice(&sequence.to_be_bytes());
        for hit in hits {
            body.extend_from_slice(&hit.memory.to_be_bytes());
        }
        let record = SpaceUsagePayload::new(
            target.identity,
            target.namespace,
            batch.request_id(),
            target.at_unix_nanos,
            body,
        )
        .map_err(|error| OpError::Internal(error.to_string()))?;
        Ok(Stage::Append {
            record: record.wal_record(),
            pending: PendingRecallUsage(batch),
        })
    }
}

pub struct PendingRecallUsage(SpaceUsageBatch);

impl PendingRecallUsage {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<usize, OpError>) {
        let request_id = self.0.request_id();
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space recall usage", request_id, error),
        };
        let committed = ctx
            .records()
            .commit_usage(ctx.placement(), use_refusal, |txn| {
                commit_space_usage(txn, &self.0, lsn).map_err(unavailable)
            });
        match committed {
            Ok(outcome) => {
                let applied = match outcome {
                    SpaceUsageOutcome::Applied(answer) => answer.recorded() as usize,
                    SpaceUsageOutcome::ExactRepeat(_) => 0,
                };
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), %error, "synced space recall usage needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// The `SpaceUsage` record that counts `feedback` for `target`.
fn usage_record(
    target: &UsageTarget,
    feedback: &NativeFeedback,
) -> Result<SpaceUsagePayload, OpError> {
    let items = feedback.items();
    let count = u8::try_from(items.len())
        .map_err(|_| OpError::PermanentFault("MEMORY_FEEDBACK holds too many items".into()))?;
    let mut body = Vec::with_capacity(BODY_HEADER_LEN + items.len() * BODY_ITEM_LEN);
    body.push(BODY_SCHEMA);
    body.extend_from_slice(&feedback.digest());
    body.push(count);
    for item in items {
        body.extend_from_slice(&item.memory.to_be_bytes());
        body.push(verdict_byte(item.verdict));
    }
    SpaceUsagePayload::new(
        target.identity,
        target.namespace,
        feedback.request_id(),
        target.at_unix_nanos,
        body,
    )
    .map_err(|error| OpError::PermanentFault(format!("MEMORY_FEEDBACK record: {error}")))
}

fn verdict_byte(verdict: UsageVerdict) -> u8 {
    match verdict {
        UsageVerdict::Used => VERDICT_USED,
        UsageVerdict::NotUsed => VERDICT_NOT_USED,
        UsageVerdict::Wrong => VERDICT_WRONG,
    }
}

fn verdict_of_byte(byte: u8) -> Result<UsageVerdict, UsageRecordError> {
    match byte {
        VERDICT_USED => Ok(UsageVerdict::Used),
        VERDICT_NOT_USED => Ok(UsageVerdict::NotUsed),
        VERDICT_WRONG => Ok(UsageVerdict::Wrong),
        other => Err(UsageRecordError::Verdict(other)),
    }
}

/// A MEMORY_FEEDBACK by its effective caller.
pub struct UsageWrite {
    feedback: NativeFeedback,
}

/// A feedback batch staged on its space's lane, waiting for its WAL append.
pub struct PendingUsage {
    batch: SpaceUsageBatch,
}

impl SpaceOperations {
    /// Serve a MEMORY_FEEDBACK in the caller's exact generation. The WAL
    /// record is durable before the answer, and a failed count faults the
    /// space until replay reconciles it. The caller is the effective
    /// identity, the `act_as` target when the request names one.
    pub async fn record_feedback(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryFeedbackRequest,
    ) -> Result<MemoryFeedbackResponse, OpError> {
        let feedback = NativeFeedback::prepare(&caller, request)?;
        require_scope(&caller)?;
        let key = self.slot_key(&caller).await?;
        self.submit(key, UsageWrite { feedback }, JobClass::Foreground, None)
            .await
    }
}

impl UsageWrite {
    /// Answer a recorded request, or check the feedback against the
    /// generation and yield its usage record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<MemoryFeedbackResponse, PendingUsage> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<MemoryFeedbackResponse, PendingUsage>, StageError> {
        let feedback = self.feedback;
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let target = UsageTarget {
            identity,
            namespace,
            at_unix_nanos: now_unix_nanos()?,
        };
        feedback.usage_batch(target)?;
        let payload = usage_record(&target, &feedback)?;
        let batch = usage_batch_of_record(&payload).map_err(|error| {
            OpError::PermanentFault(format!("MEMORY_FEEDBACK record does not decode: {error}"))
        })?;
        let operation = ctx.records();
        let response = operation.check_usage(use_refusal, |txn| check_feedback(txn, &batch))?;
        let recorded = operation.with_scoped_snapshot(unavailable, |txn, _| {
            read_space_usage_receipt(txn, identity, namespace, batch.request_id())
                .map_err(unavailable)
        })?;
        if recorded.is_some() {
            return Ok(Stage::Answer(Ok(response)));
        }
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingUsage { batch },
        })
    }
}

impl PendingUsage {
    /// Count the batch at its synced LSN. An unresolved append or a failed
    /// count faults the space; a storage fault is answered as the shard's.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<MemoryFeedbackResponse, OpError>) {
        let request_id = self.batch.request_id();
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space feedback", request_id, error),
        };
        let committed = ctx
            .records()
            .commit_usage(ctx.placement(), use_refusal, |txn| {
                commit_feedback(txn, &self.batch, lsn)
            });
        match committed {
            Ok(FeedbackCommit::Applied(response) | FeedbackCommit::ExactRepeat(response)) => (
                Effect::Applied {
                    lsn,
                    lexical: Vec::new(),
                },
                Ok(response),
            ),
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space feedback needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::RequestId;
    use brain_core::{NamespaceId, SpaceId};
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use super::*;

    fn target() -> UsageTarget {
        UsageTarget {
            identity: SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId(uuid::Uuid::from_bytes([0x5A; 16])),
                uuid::Uuid::now_v7(),
            )
            .unwrap(),
            namespace: NamespaceId::from(7),
            at_unix_nanos: 1_700_000_000_000_000_000,
        }
    }

    fn record(body: Vec<u8>) -> SpaceUsagePayload {
        let target = target();
        SpaceUsagePayload::new(
            target.identity,
            target.namespace,
            RequestId::from([1; 16]),
            target.at_unix_nanos,
            body,
        )
        .unwrap()
    }

    fn body(count: u8, items: &[(u128, u8)]) -> Vec<u8> {
        let mut body = vec![BODY_SCHEMA];
        body.extend_from_slice(&[9; 32]);
        body.push(count);
        for (memory, verdict) in items {
            body.extend_from_slice(&memory.to_be_bytes());
            body.push(*verdict);
        }
        body
    }

    #[test]
    fn usage_record_body_rebuilds_the_staged_batch() {
        let memories = [MemoryId::pack(7, 1, 1), MemoryId::pack(7, 2, 1)];
        let encoded = record(body(
            2,
            &[
                (memories[0].raw(), VERDICT_USED),
                (memories[1].raw(), VERDICT_WRONG),
            ],
        ));
        let decoded = SpaceUsagePayload::decode(&encoded.encode()).unwrap();
        let batch = usage_batch_of_record(&decoded).unwrap();
        let expected = SpaceUsageBatch::feedback(
            UsageTarget {
                identity: encoded.identity(),
                namespace: encoded.local_namespace(),
                at_unix_nanos: encoded.at_unix_nanos(),
            },
            RequestId::from([1; 16]),
            [9; 32],
            &[
                UsageFeedback {
                    memory: memories[0],
                    verdict: UsageVerdict::Used,
                },
                UsageFeedback {
                    memory: memories[1],
                    verdict: UsageVerdict::Wrong,
                },
            ],
        )
        .unwrap();
        assert_eq!(batch, expected);
        assert_eq!(batch.entries()[1].wrong(), 1);
    }

    #[test]
    fn usage_record_body_refuses_malformed_bytes() {
        let memory = MemoryId::pack(7, 1, 1).raw();
        assert_eq!(
            usage_batch_of_record(&record(vec![BODY_SCHEMA])),
            Err(UsageRecordError::Truncated)
        );
        let mut other_schema = body(1, &[(memory, VERDICT_USED)]);
        other_schema[0] = 2;
        assert_eq!(
            usage_batch_of_record(&record(other_schema)),
            Err(UsageRecordError::Schema(2))
        );
        assert_eq!(
            usage_batch_of_record(&record(body(2, &[(memory, VERDICT_USED)]))),
            Err(UsageRecordError::Truncated)
        );
        let mut trailing = body(1, &[(memory, VERDICT_USED)]);
        trailing.push(0);
        assert_eq!(
            usage_batch_of_record(&record(trailing)),
            Err(UsageRecordError::TrailingBytes)
        );
        assert_eq!(
            usage_batch_of_record(&record(body(1, &[(memory, 3)]))),
            Err(UsageRecordError::Verdict(3))
        );
        assert!(matches!(
            usage_batch_of_record(&record(body(0, &[]))),
            Err(UsageRecordError::Batch(_))
        ));
        let foreign = MemoryId::pack(8, 1, 1).raw();
        assert!(matches!(
            usage_batch_of_record(&record(body(1, &[(foreign, VERDICT_USED)]))),
            Err(UsageRecordError::Batch(_))
        ));
    }
}
