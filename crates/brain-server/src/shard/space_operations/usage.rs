//! MEMORY_FEEDBACK on a space owner: the caller's verdicts on memories of its
//! own space, counted once per request in the space's exact generation.
//!
//! The owner checks the feedback, appends one `SpaceUsage` record, counts the
//! batch that record carries and then answers. A repeat of a recorded request
//! id with the same content answers what the first request recorded and
//! appends nothing; with other content it is a conflict. A memory the space
//! does not hold as active, another space's memory included, is answered as
//! unknown and is not counted.
//!
//! A record's body is the request digest and its verdicts in ascending memory
//! order; [`usage_batch_of_record`] rebuilds the batch the record counts, on
//! the owner after the append and on replay alike.

use std::sync::Arc;

use brain_core::{MemoryId, RequestId};
use brain_metadata::space_usage::{
    read_space_usage_receipt, SpaceUsageBatch, SpaceUsageInvalid, UsageFeedback, UsageTarget,
    UsageVerdict,
};
use brain_ops::writer::{WalSink, WalSinkError};
use brain_ops::{
    check_feedback, commit_feedback, FeedbackCommit, NativeFeedback, OpError, RequestCaller,
};
use brain_planner::executor::ResidentSpaceUse;
use brain_protocol::envelope::request::MemoryFeedbackRequest;
use brain_protocol::envelope::response::MemoryFeedbackResponse;
use brain_storage::wal::payload::SpaceUsagePayload;
use brain_storage::wal::{Lsn, WalRecord};

use super::errors::{owner_busy, owner_faulted, unavailable, use_refusal};
use super::{
    now_unix_nanos, require_scope, take_ready, FaultedSpace, ReadySpace, ResidentState,
    SpaceOperations,
};

/// The body layout of a `SpaceUsage` record:
/// `schema u8 | digest (32) | count u8 | count × (memory (16, big-endian) | verdict u8)`.
const BODY_SCHEMA: u8 = 1;
const BODY_HEADER_LEN: usize = 1 + 32 + 1;
const BODY_ITEM_LEN: usize = 16 + 1;

const VERDICT_USED: u8 = 0;
const VERDICT_NOT_USED: u8 = 1;
const VERDICT_WRONG: u8 = 2;

/// A `SpaceUsage` record body this owner cannot count.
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

/// A feedback batch staged under the owner, waiting for its WAL append.
/// Release the counted use before the resident engine and custody.
pub struct PendingUsage {
    operation: ResidentSpaceUse,
    batch: SpaceUsageBatch,
    ready: ReadySpace,
    admission: u64,
}

impl PendingUsage {
    /// The request id the staged record carries.
    pub fn request_id(&self) -> RequestId {
        self.batch.request_id()
    }
}

/// Feedback either answers a recorded request or appends its record.
enum PreparedUsage {
    Repeat(MemoryFeedbackResponse),
    Append { admission: u64, record: WalRecord },
}

impl SpaceOperations {
    /// Serve a MEMORY_FEEDBACK in the caller's exact generation. The WAL
    /// record is durable before the answer, and a failed count faults the
    /// owner until replay reconciles it. The caller is the effective identity,
    /// the `act_as` target when the request names one.
    pub async fn record_feedback(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryFeedbackRequest,
    ) -> Result<MemoryFeedbackResponse, OpError> {
        let feedback = NativeFeedback::prepare(&caller, request)?;
        require_scope(&caller)?;
        let owner = self.clone();
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.stage_usage(&caller, &feedback))
            .await?;
        let (admission, record) = match prepared {
            PreparedUsage::Repeat(response) => return Ok(response),
            PreparedUsage::Append { admission, record } => (admission, record),
        };
        let outcome = self.wal.append(record).await;
        glommio::executor()
            .spawn_blocking(move || self.finish_usage(admission, outcome))
            .await
    }

    fn stage_usage(
        &self,
        caller: &RequestCaller,
        feedback: &NativeFeedback,
    ) -> Result<PreparedUsage, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let target = UsageTarget {
            identity,
            namespace,
            at_unix_nanos: now_unix_nanos()?,
        };
        feedback.usage_batch(target)?;
        let payload = usage_record(&target, feedback)?;
        let batch = usage_batch_of_record(&payload).map_err(|error| {
            OpError::PermanentFault(format!("MEMORY_FEEDBACK record does not decode: {error}"))
        })?;
        let response = operation.check_usage(use_refusal, |txn| check_feedback(txn, &batch))?;
        let recorded = operation.with_scoped_snapshot(unavailable, |txn, _| {
            read_space_usage_receipt(txn, identity, namespace, batch.request_id())
                .map_err(unavailable)
        })?;
        if recorded.is_some() {
            return Ok(PreparedUsage::Repeat(response));
        }
        let admission = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner.state);
        owner.last_admission = admission;
        owner.state = ResidentState::PendingUsage(Box::new(PendingUsage {
            operation,
            batch,
            ready,
            admission,
        }));
        Ok(PreparedUsage::Append { admission, record })
    }

    fn finish_usage(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<MemoryFeedbackResponse, OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingUsage(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "feedback completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::PendingUsage(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending feedback while holding its lock");
        };
        let PendingUsage {
            operation,
            batch,
            ready,
            ..
        } = *pending;
        let request_id = batch.request_id();
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let result = operation
                    .commit_usage(ready.placement, use_refusal, |txn| {
                        commit_feedback(txn, &batch, lsn)
                    })
                    .map(|committed| (lsn, committed))
                    .map_err(|error| {
                        tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space feedback needs replay reconciliation");
                        owner_faulted()
                    });
                (Some(lsn), result)
            }
            Err(error) => {
                tracing::error!(error = %error, "space feedback WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        drop(operation);
        match result {
            Ok((lsn, committed)) => {
                self.watermark.commit(lsn.raw(), lsn.raw());
                owner.state = ResidentState::Ready(ready);
                Ok(match committed {
                    FeedbackCommit::Applied(response) | FeedbackCommit::ExactRepeat(response) => {
                        response
                    }
                })
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn,
                });
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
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
