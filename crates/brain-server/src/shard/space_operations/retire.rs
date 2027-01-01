//! SPACE_DELETE: retiring a space's Active generation as a job on its lane.
//!
//! The delete runs behind every write the lane already holds. It is staged
//! under the space's writer: a legal hold on the space refuses it with
//! nothing changed; otherwise the placement is marked `Retiring` and the
//! slot stops admitting readers and jobs. Its `SpaceRetire` record is then
//! synced. A synced record is final: the generation's readers drain, its
//! records close, and [`GenerationRetirement`] erases it before the WAL
//! watermark passes the record and before the caller is answered. A record
//! whose outcome is unknown faults the slot, and restart either completes
//! or reverts the delete.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::RequestId;
use brain_metadata::{
    abort_space_retirement, begin_space_retirement, GenerationReadKeys, SpaceRetirementError,
};
use brain_ops::writer::WalSink;
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{SpaceDeleteRequest, SpaceDeleteResponse};
use brain_storage::wal::payload::SpaceRetirePayload;
use brain_storage::wal::Lsn;

#[cfg(feature = "wal-crash-test-hooks")]
use super::super::space_retire::crash;
use super::super::space_retire::{GenerationRetirement, RetireError};
use super::custody::NamespaceCustody;
use super::errors::{custody_refusal, owner_faulted, unavailable, use_refusal};
use super::registry::{RetiredGeneration, RetiringClose, RetiringGeneration, SlotFault};
use super::writes::{self, LaneReply};
use super::{
    now_unix_nanos, JobClass, LaneHold, LaneJob, PublishedRead, Slot, SlotKey, SpaceOperations,
};

/// The longest pause between two attempts to close a draining generation.
const DRAIN_POLL_CEILING: Duration = Duration::from_millis(16);

/// A SPACE_DELETE waiting on its space's lane, with its caller's reply.
pub struct RetireJob {
    space: String,
    request_id: RequestId,
    request_digest: [u8; 32],
    reply: LaneReply<SpaceDeleteResponse>,
}

impl RetireJob {
    /// The delete never staged; the space is unchanged.
    pub fn refuse(self, refusal: OpError) {
        self.reply.send(Err(refusal));
    }

    fn answered(&self, existed: bool, memories_forgotten: u64) -> SpaceDeleteResponse {
        SpaceDeleteResponse {
            space: self.space.clone(),
            existed,
            memories_forgotten,
        }
    }
}

#[cfg(test)]
impl RetireJob {
    /// A delete of `space` admitted under `request_id`, and the receiver its
    /// caller waits on.
    pub fn waiting(
        space: &str,
        request_id: RequestId,
    ) -> (Self, flume::Receiver<Result<SpaceDeleteResponse, OpError>>) {
        let (reply, answer) = LaneReply::channel();
        let job = Self {
            space: space.to_owned(),
            request_id,
            request_digest: [0; 32],
            reply,
        };
        (job, answer)
    }
}

/// A delete staged under the space's writer, waiting for its record to
/// sync. Its slot is `Retiring`, and so is its placement.
struct StagedRetire {
    held: LaneHold,
    order: SpaceRetirePayload,
    memories: u64,
    keys: Arc<GenerationReadKeys>,
    job: RetireJob,
}

/// Retire the caller's exact space. A space that was never created, or was
/// already deleted, answers `existed: false`; one whose delete is already
/// under way is refused as retryable.
pub async fn delete_space(
    operations: Arc<SpaceOperations>,
    caller: RequestCaller,
    _request: SpaceDeleteRequest,
) -> Result<SpaceDeleteResponse, OpError> {
    caller.require(brain_metadata::api_keys::bits::FORGET, "SPACE_DELETE")?;
    let request_id = RequestId::from(caller.operation_key()?);
    if request_id.0.is_nil() {
        return Err(OpError::InvalidField {
            field: "idempotency_key".into(),
            expected: Some("a nonzero 16-byte key".into()),
            actual: None,
            reason: "must be nonzero".into(),
        });
    }
    let (reply, answer) = LaneReply::channel();
    let job = RetireJob {
        space: caller.space_string.clone(),
        request_id,
        request_digest: request_digest(&caller, request_id),
        reply,
    };
    let absent = job.answered(false, 0);
    let key = match operations.slot_key(&caller).await {
        Ok(key) => key,
        Err(OpError::NotFound { what: "space", .. }) => return Ok(absent),
        Err(error) => return Err(error),
    };
    operations
        .stores
        .check_admission(key.namespace())
        .map_err(OpError::from)?;
    let admitted = operations
        .enqueue(key, LaneJob::Retire(job), JobClass::Foreground, None)
        .await
        .map_err(OpError::from);
    let wait = match admitted {
        Ok(wait) => wait,
        Err(OpError::NotFound { what: "space", .. }) if operations.registry.is_retiring(key) => {
            return Err(delete_under_way());
        }
        Err(OpError::NotFound { what: "space", .. }) => return Ok(absent),
        Err(error) => return Err(error),
    };
    wait.answer(answer)
        .await
        .unwrap_or_else(|_| Err(OpError::Internal("space delete ended unanswered".into())))
}

/// Binds a delete's record to its effective scope and request.
fn request_digest(caller: &RequestCaller, request_id: RequestId) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"space_retire:");
    for part in [
        caller.namespace.as_bytes(),
        caller.space_string.as_bytes(),
        caller.space_id.0.as_bytes().as_slice(),
        request_id.0.as_bytes().as_slice(),
    ] {
        hasher.update(&(part.len() as u32).to_le_bytes());
        hasher.update(part);
    }
    *hasher.finalize().as_bytes()
}

/// Another SPACE_DELETE holds the space until its erase finishes.
fn delete_under_way() -> OpError {
    unavailable("this space is already being deleted")
}

impl SpaceOperations {
    /// The delete's turn on `slot`'s lane: stage it, sync its record, then
    /// erase the generation and answer.
    pub async fn run_retire(
        self: Arc<Self>,
        key: SlotKey,
        slot: Arc<Slot<LaneJob>>,
        job: RetireJob,
    ) {
        let Some(published) = slot.published() else {
            job.refuse(super::lane_refusal(&slot));
            return;
        };
        let Some(custody) = slot.with_ready(|ready| ready.custody().clone()) else {
            job.refuse(super::lane_refusal(&slot));
            return;
        };
        let operations = Arc::clone(&self);
        let staging = Arc::clone(&slot);
        let staged = brain_blocking::spawn(move || {
            operations.stage_retire(key, &staging, published, custody, job)
        })
        .await;
        let Some(staged) = staged else {
            return;
        };
        let started = Instant::now();
        let outcome = self.wal.append(staged.order.wal_record()).await;
        slot.lane().record_append(started.elapsed());
        self.hold_after_sync(outcome.as_ref().ok().copied()).await;
        #[cfg(feature = "wal-crash-test-hooks")]
        if outcome.is_ok() {
            crash::stop_if_requested(&self.stores, staged.order.identity(), crash::SYNCED);
        }
        match outcome {
            Ok(lsn) => self.finish_retire(key, slot, staged, lsn).await,
            Err(error) => {
                let StagedRetire {
                    held, order, job, ..
                } = staged;
                drop(held);
                let (_, refusal) = writes::unresolved::<SpaceDeleteResponse>(
                    "SPACE_DELETE",
                    order.request_id(),
                    error,
                );
                let fault = SlotFault::new(order.identity(), order.request_id(), None);
                self.registry.fault_slot(key, &slot, fault);
                job.reply.send(refusal);
            }
        }
    }

    /// Mark the generation's placement and its slot `Retiring` under the
    /// space's writer. A refusal answers the job and leaves the space as it
    /// was. Blocking pool only.
    fn stage_retire(
        &self,
        key: SlotKey,
        slot: &Slot<LaneJob>,
        published: Arc<PublishedRead>,
        custody: NamespaceCustody,
        job: RetireJob,
    ) -> Option<StagedRetire> {
        let staged = self.try_stage_retire(key, slot, published, custody, &job);
        match staged {
            Ok((held, order, memories, keys)) => Some(StagedRetire {
                held,
                order,
                memories,
                keys,
                job,
            }),
            Err(refusal) => {
                job.refuse(refusal);
                None
            }
        }
    }

    fn try_stage_retire(
        &self,
        key: SlotKey,
        slot: &Slot<LaneJob>,
        published: Arc<PublishedRead>,
        custody: NamespaceCustody,
        job: &RetireJob,
    ) -> Result<(LaneHold, SpaceRetirePayload, u64, Arc<GenerationReadKeys>), OpError> {
        let control = self.stores.get(key.namespace()).map_err(OpError::from)?;
        // The erase destroys the generation's root key, so a delete stages
        // only while every custody replica is present.
        custody.require_intact().map_err(custody_refusal)?;
        let held = LaneHold::take(published, custody)?;
        let identity = held.published.identity();
        let memories = held
            .write
            .resident()
            .stats()
            .map_err(use_refusal)?
            .rows()
            .ok_or_else(|| OpError::Internal("space statistics were not observed".into()))?;
        let order = SpaceRetirePayload::new(
            identity,
            key.namespace(),
            job.request_id,
            job.request_digest,
            now_unix_nanos()?,
        )
        .map_err(|error| OpError::InvalidRequest(format!("SPACE_DELETE: {error}")))?;
        begin_space_retirement(
            control.db(),
            identity,
            key.namespace(),
            *job.request_id.0.as_bytes(),
        )
        .map_err(retirement_refusal)?;
        if self.registry.begin_retire(slot, job.request_id).is_none() {
            if let Err(error) =
                abort_space_retirement(control.db(), identity, *job.request_id.0.as_bytes())
            {
                tracing::warn!(
                    error = %error,
                    request_id = %job.request_id.0,
                    "space delete left its placement retiring after its slot stopped serving"
                );
            }
            return Err(unavailable("the space stopped serving before its delete"));
        }
        #[cfg(feature = "wal-crash-test-hooks")]
        crash::stop_if_requested(&self.stores, identity, crash::MARKED);
        let keys = Arc::clone(held.published.keys());
        Ok((held, order, memories, keys))
    }

    /// The delete's record is synced: drain and close the generation, erase
    /// it, then advance the watermark through the record, take the slot out
    /// of the registry and answer.
    async fn finish_retire(
        self: Arc<Self>,
        key: SlotKey,
        slot: Arc<Slot<LaneJob>>,
        staged: StagedRetire,
        lsn: Lsn,
    ) {
        let StagedRetire {
            held,
            order,
            memories,
            keys,
            job,
        } = staged;
        drop(held);
        let Some(generation) = self.registry.drain_retired(&slot) else {
            job.reply.send(Err(OpError::Internal(
                "a synced space delete no longer holds its slot".into(),
            )));
            return;
        };
        let draining = Instant::now();
        let retired = close_drained(generation).await;
        let drain = draining.elapsed();
        let lexical_closed = self
            .lexical
            .close_space(key.namespace(), key.space())
            .await
            .map_err(RetireError::lexical_close);
        let operations = Arc::clone(&self);
        let erased = brain_blocking::spawn(move || {
            let _span = tracing::debug_span!(
                "space.slot",
                namespace_id = key.namespace().raw(),
                space_id = %key.space().0,
            )
            .entered();
            let outcome =
                lexical_closed.and_then(|()| operations.erase(&order, lsn, keys, memories, drain));
            operations.settle(key, &slot, retired, &order, lsn, outcome)
        })
        .await;
        let answer = erased.map(|()| job.answered(true, memories));
        job.reply.send(answer);
    }

    /// Run the generation's erase and log its evidence. Blocking pool only.
    fn erase(
        &self,
        order: &SpaceRetirePayload,
        lsn: Lsn,
        keys: Arc<GenerationReadKeys>,
        memories: u64,
        drain: Duration,
    ) -> Result<(), RetireError> {
        let journal = self.registry.source().repair_journal().map_err(|error| {
            tracing::warn!(
                wal_lsn = lsn.raw(),
                generation = %order.identity().generation(),
                error = %error,
                "space retirement could not open the repair journal"
            );
            RetireError::journal(error)
        })?;
        let report =
            GenerationRetirement::new(&self.stores, self.registry.custody(), journal.as_ref())
                .run(order, lsn, Some(keys))?
                .drained(memories, drain);
        report.log();
        Ok(())
    }

    /// An erased generation's record is committed and its slot leaves the
    /// registry. An erase that stopped part way faults the slot at the
    /// record's LSN, and the watermark stays below it until restart replays
    /// the record. Blocking pool only.
    fn settle(
        &self,
        key: SlotKey,
        slot: &Arc<Slot<LaneJob>>,
        retired: RetiredGeneration,
        order: &SpaceRetirePayload,
        lsn: Lsn,
        erased: Result<(), RetireError>,
    ) -> Result<(), OpError> {
        if erased.is_err() {
            let fault = SlotFault::new(order.identity(), order.request_id(), Some(lsn));
            self.registry.fault_retired(key, slot, retired, fault);
            // An erase stopped by a custody loss answers the namespace's
            // quarantine, which names the re-anchor that lifts it.
            self.stores.check_admission(key.namespace())?;
            return Err(owner_faulted());
        }
        self.watermark.commit(lsn.raw(), lsn.raw());
        self.registry.remove_retired(key, slot, retired)
    }
}

/// Close a retiring generation once its last reader and writer end. Each
/// attempt runs on the blocking pool; between attempts the lane waits a
/// doubling pause up to [`DRAIN_POLL_CEILING`].
async fn close_drained(mut generation: RetiringGeneration) -> RetiredGeneration {
    let mut pause = Duration::from_millis(1);
    loop {
        let attempt = brain_blocking::spawn(move || generation.try_close()).await;
        match attempt {
            RetiringClose::Closed(retired) => return retired,
            RetiringClose::Held(held) => generation = held,
        }
        glommio::timer::sleep(pause).await;
        pause = (pause * 2).min(DRAIN_POLL_CEILING);
    }
}

/// How the control store's refusal to mark a delete answers its caller.
fn retirement_refusal(error: SpaceRetirementError) -> OpError {
    match error {
        SpaceRetirementError::LegalHold => OpError::Conflict("space is under legal hold".into()),
        other => unavailable(other),
    }
}
