//! MEMORY_FEEDBACK as a write of a space: the caller's verdicts on memories of
//! its own space, counted once per request in the space's exact generation.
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

use std::sync::Arc;

use brain_core::MemoryId;
use brain_metadata::space_usage::{
    read_space_usage_receipt, SpaceUsageBatch, SpaceUsageInvalid, UsageFeedback, UsageTarget,
    UsageVerdict,
};
use brain_ops::writer::WalSinkError;
use brain_ops::{
    check_feedback, commit_feedback, FeedbackCommit, NativeFeedback, OpError, RequestCaller,
};
use brain_protocol::envelope::request::MemoryFeedbackRequest;
use brain_protocol::envelope::response::MemoryFeedbackResponse;
use brain_storage::wal::payload::SpaceUsagePayload;
use brain_storage::wal::Lsn;

use super::errors::{unavailable, use_refusal};
use super::registry::JobClass;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, require_scope, SpaceOperations};

/// The body layout of a `SpaceUsage` record:
/// `schema u8 | digest (32) | count u8 | count × (memory (16, big-endian) | verdict u8)`.
const BODY_SCHEMA: u8 = 1;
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
    #[error("usage record batch: {0}")]
    Batch(#[from] SpaceUsageInvalid),
}

/// The feedback batch `record` counts: its generation, local namespace and
/// staging time, its request id, and the digest and verdicts of its body.
pub fn usage_batch_of_record(
    record: &SpaceUsagePayload,
) -> Result<SpaceUsageBatch, UsageRecordError> {
    let body = record.body();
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
