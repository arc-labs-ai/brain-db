//! Rebuild attempts follow the lifetime of a published space generation.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::Duration;

#[cfg(test)]
use brain_metadata::space_stats::StatsReconcile;
use brain_metadata::space_stats::{
    DerivedReadiness, RedbSpaceStats, SpaceStatsError, SpaceStatsHeader, StatsRebuildError,
    StatsRebuildProgress,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tracing::Instrument;

use super::registry::{
    ContinuationRefusal, GenerationHooks, ResidentIdentity, Slot, SlotKey, SlotRead,
};
#[cfg(test)]
use super::LaneWork;
use super::{LaneJob, OpError, SpaceOperations};
use crate::machine::StatsScanExecutor;

const FIRST_RETRY: Duration = Duration::from_millis(10);
const MAX_RETRY: Duration = Duration::from_secs(1);
const REVISION_RETRIES: usize = 2;
const SCAN_POLL: Duration = Duration::from_millis(2);

#[cfg(test)]
type RebuildGate = (flume::Sender<()>, flume::Receiver<()>);

#[cfg(test)]
struct ScanGate {
    pause: RebuildGate,
    stale: flume::Sender<bool>,
}

#[derive(Default)]
struct Slots {
    last_attempt: u64,
    attempts: HashMap<SpaceIdentity, Entry>,
    pending: HashMap<SpaceIdentity, Admission>,
    admission_wake: Option<flume::Sender<()>>,
    executor: Option<Arc<StatsScanExecutor>>,
    #[cfg(test)]
    scan_fault: Option<flume::Sender<()>>,
    #[cfg(test)]
    scan_gate: Option<ScanGate>,
    #[cfg(test)]
    publish_gate: Option<RebuildGate>,
}

impl Slots {
    fn next_attempt(&mut self) -> NonZeroU64 {
        let attempt = self
            .last_attempt
            .checked_add(1)
            .and_then(NonZeroU64::new)
            .expect("stats attempt identifiers exhausted");
        self.last_attempt = attempt.get();
        attempt
    }
}

struct Admission {
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
    wake: flume::Receiver<()>,
    withdrawn: tokio::sync::oneshot::Receiver<()>,
    span: tracing::Span,
}

struct Entry {
    attempt: NonZeroU64,
    wake: flume::Sender<()>,
    withdraw: tokio::sync::oneshot::Sender<()>,
    /// The owner found the stats exact and waits for the next change.
    #[cfg(test)]
    parked: bool,
}

pub struct StatsRebuildSlots(Mutex<Slots>);

impl StatsRebuildSlots {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        Self(Mutex::new(Slots {
            attempts: HashMap::with_capacity(max_resident.get()),
            ..Slots::default()
        }))
    }

    pub fn set_executor(&self, executor: Option<Arc<StatsScanExecutor>>) {
        self.0.lock().executor = executor;
    }

    pub fn bind(&self, owner: &Arc<SpaceOperations>) {
        let mut slots = self.0.lock();
        if slots.admission_wake.is_some() || slots.executor.is_none() {
            return;
        }
        let (notify, wake) = flume::bounded(1);
        slots.admission_wake = Some(notify);
        drop(slots);
        let owner = Arc::downgrade(owner);
        glommio::spawn_local(dispatch(owner, wake).in_current_span()).detach();
    }

    pub fn changed(&self, identity: SpaceIdentity) {
        if let Some(entry) = self.0.lock().attempts.get(&identity) {
            match entry.wake.try_send(()) {
                Ok(()) | Err(flume::TrySendError::Full(())) => {}
                Err(flume::TrySendError::Disconnected(())) => {
                    tracing::debug!(space_id = %identity.space().0, "stats owner stopped");
                }
            }
        }
    }

    pub async fn stop(&self) {
        let executor = {
            let mut slots = self.0.lock();
            slots.admission_wake = None;
            slots.pending.clear();
            slots.attempts.clear();
            slots.executor.take()
        };
        if let Some(executor) = executor {
            let span = tracing::Span::current();
            brain_blocking::spawn(move || span.in_scope(|| drop(executor))).await;
        }
    }

    #[cfg(test)]
    pub fn attempt(&self, identity: SpaceIdentity) -> Option<NonZeroU64> {
        self.0
            .lock()
            .attempts
            .get(&identity)
            .map(|entry| entry.attempt)
    }

    /// The owner of `identity` found its stats exact, waits for the next
    /// change, and no change is pending for it.
    #[cfg(test)]
    pub fn idle(&self, identity: SpaceIdentity) -> bool {
        self.0
            .lock()
            .attempts
            .get(&identity)
            .is_some_and(|entry| entry.parked && entry.wake.is_empty())
    }

    #[cfg(test)]
    fn set_parked(&self, identity: SpaceIdentity, parked: bool) {
        if let Some(entry) = self.0.lock().attempts.get_mut(&identity) {
            entry.parked = parked;
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.0.lock().attempts.len()
    }
}

#[cfg(test)]
impl<J: LaneWork> GenerationHooks<J> for StatsRebuildSlots {
    fn admitted(&self, _key: SlotKey, identity: ResidentIdentity<J>) {
        let mut slots = self.0.lock();
        slots.add(identity.space());
    }

    fn withdrawn(&self, identity: SpaceIdentity) {
        self.remove(identity);
    }
}

pub struct StatsGenerationHooks(Arc<StatsRebuildSlots>);

impl StatsGenerationHooks {
    pub fn new(slots: Arc<StatsRebuildSlots>) -> Self {
        Self(slots)
    }
}

impl GenerationHooks<LaneJob> for StatsGenerationHooks {
    fn admitted(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        let mut slots = self.0 .0.lock();
        let space = identity.space();
        let (wake, withdrawn) = slots.add(space);
        if slots.admission_wake.is_none() {
            return;
        }
        slots.pending.insert(
            space,
            Admission {
                key,
                identity,
                wake,
                withdrawn,
                span: tracing::Span::current(),
            },
        );
        if let Some(notify) = &slots.admission_wake {
            match notify.try_send(()) {
                Ok(()) | Err(flume::TrySendError::Full(())) => {}
                Err(flume::TrySendError::Disconnected(())) => {
                    tracing::debug!("stats admission dispatcher stopped");
                }
            }
        }
    }

    fn withdrawn(&self, identity: SpaceIdentity) {
        self.0.remove(identity);
    }
}

impl Slots {
    fn add(
        &mut self,
        identity: SpaceIdentity,
    ) -> (flume::Receiver<()>, tokio::sync::oneshot::Receiver<()>) {
        let (notify, wake) = flume::bounded(1);
        let (withdraw, withdrawn) = tokio::sync::oneshot::channel();
        let attempt = self.next_attempt();
        self.attempts.insert(
            identity,
            Entry {
                attempt,
                wake: notify,
                withdraw,
                #[cfg(test)]
                parked: false,
            },
        );
        (wake, withdrawn)
    }
}

impl StatsRebuildSlots {
    fn remove(&self, identity: SpaceIdentity) {
        let mut slots = self.0.lock();
        slots.pending.remove(&identity);
        if let Some(entry) = slots.attempts.remove(&identity) {
            if entry.withdraw.send(()).is_err() {
                tracing::debug!(space_id = %identity.space().0, "stats withdrawal receiver closed");
            }
        }
    }
}

async fn dispatch(owner: Weak<SpaceOperations>, wake: flume::Receiver<()>) {
    while wake.recv_async().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let pending = std::mem::take(&mut operations.stats.0.lock().pending);
        drop(operations);
        for admission in pending.into_values() {
            let owner = owner.clone();
            glommio::spawn_local(
                async move {
                    futures_lite::future::race(
                        coordinate(owner, admission.key, admission.identity, admission.wake),
                        async {
                            if admission.withdrawn.await.is_err() {
                                tracing::debug!("stats withdrawal sender closed");
                            }
                        },
                    )
                    .await;
                }
                .instrument(admission.span),
            )
            .detach();
        }
    }
}

type StepFuture = std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>;
type RunStep = Box<dyn FnOnce(Arc<Slot<LaneJob>>) -> StepFuture + Send>;

pub struct StatsStep(RunStep);

impl StatsStep {
    pub async fn run(self, slot: Arc<Slot<LaneJob>>) {
        (self.0)(slot).await;
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(error = %refusal, "stats continuation refused by lane");
    }
}

#[derive(Debug, thiserror::Error)]
enum AttemptError {
    #[error("space generation withdrawn")]
    Withdrawn,
    #[error(transparent)]
    Admission(#[from] ContinuationRefusal),
    #[error("stats continuation ended without an answer")]
    Unanswered,
    #[error(transparent)]
    Rebuild(#[from] StatsRebuildError),
    #[error(transparent)]
    Records(#[from] brain_planner::executor::ResidentSpaceRecordsError),
    #[error(transparent)]
    ScanSubmit(#[from] crate::machine::StatsScanSubmitError),
    #[error(transparent)]
    ScanFailed(#[from] crate::machine::StatsScanFailure),
    #[error(transparent)]
    Scan(StatsRebuildError),
    #[error(transparent)]
    Operation(#[from] OpError),
}

struct Generation {
    owner: Weak<SpaceOperations>,
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
}

impl Generation {
    #[cfg(test)]
    fn parked(&self, parked: bool) {
        if let Some(owner) = self.owner.upgrade() {
            owner.stats.set_parked(self.identity.space(), parked);
        }
    }

    async fn step<T: Send + 'static>(
        &self,
        step: impl FnOnce(&Arc<super::PublishedRead>) -> Result<T, AttemptError> + Send + 'static,
    ) -> Result<T, AttemptError> {
        let owner = self.owner.upgrade().ok_or(AttemptError::Withdrawn)?;
        let (reply, answer) = tokio::sync::oneshot::channel();
        let identity = self.identity.space();
        let work = StatsStep(Box::new(move |slot| {
            Box::pin(async move {
                let span = tracing::Span::current();
                let result = brain_blocking::spawn(move || {
                    span.in_scope(|| match slot.published() {
                        Some(published) if published.identity() == identity => step(&published),
                        _ => Err(AttemptError::Withdrawn),
                    })
                })
                .await;
                if reply.send(result).is_err() {
                    tracing::debug!("stats continuation receiver closed");
                }
            })
        }));
        let key = self.key;
        owner
            .registry
            .continue_resident(
                key,
                &self.identity,
                LaneJob::Stats(work),
                super::write_pipeline::WritePipelineStart::new(Arc::clone(&owner), key),
            )
            .await?;
        drop(owner);
        answer.await.map_err(|_| AttemptError::Unanswered)?
    }

    async fn readiness(&self) -> Result<Readiness, AttemptError> {
        self.step(|published| {
            let generation = published.identity().generation();
            published
                .read()
                .map_err(OpError::from)?
                .records()
                .with_scoped_snapshot(AttemptError::from, |txn, scope| {
                    match SpaceStatsHeader::read_scoped(txn, scope) {
                        Ok(None) => Ok(Readiness::NeedsRebuild(RebuildReason::FirstBuild)),
                        Ok(Some(header)) if header.ready_bank().is_some() => {
                            match RedbSpaceStats::new(txn, scope)
                                .derived_readiness(generation)
                                .map_err(StatsRebuildError::from)?
                            {
                                DerivedReadiness::Published { .. } => Ok(Readiness::Exact),
                                DerivedReadiness::Unpublished => {
                                    Ok(Readiness::NeedsRebuild(RebuildReason::FirstBuild))
                                }
                            }
                        }
                        Ok(Some(header)) if header.is_quarantined() => {
                            Ok(Readiness::NeedsRebuild(RebuildReason::Quarantined))
                        }
                        Ok(Some(_)) => Ok(Readiness::NeedsRebuild(RebuildReason::Interrupted)),
                        Err(SpaceStatsError::CorruptHeader) => {
                            Ok(Readiness::NeedsRebuild(RebuildReason::CorruptHeader))
                        }
                        Err(error) => Err(StatsRebuildError::from(error).into()),
                    }
                })
        })
        .await
    }

    async fn rebuild(&self) -> Result<(), AttemptError> {
        let owner = self.owner.upgrade().ok_or(AttemptError::Withdrawn)?;
        let attempt = {
            let mut slots = owner.stats.0.lock();
            let attempt = slots.next_attempt();
            slots
                .attempts
                .get_mut(&self.identity.space())
                .ok_or(AttemptError::Withdrawn)?
                .attempt = attempt;
            attempt
        };
        drop(owner);

        let mut candidate = self
            .step(move |published| {
                let writer = published
                    .records()
                    .try_write(published.identity())
                    .map_err(super::use_refusal)?;
                Ok(writer.begin_stats_rebuild(attempt)?)
            })
            .await?;
        loop {
            let (next, cleared) = self
                .step(move |published| {
                    let writer = published
                        .records()
                        .try_write(published.identity())
                        .map_err(super::use_refusal)?;
                    let cleared = writer.clear_stats_rebuild_batch(&mut candidate)?;
                    Ok((candidate, cleared))
                })
                .await?;
            candidate = next;
            if cleared {
                break;
            }
            glommio::yield_if_needed().await;
        }

        let reader: SlotRead = self
            .step(|published| published.read().map_err(OpError::from).map_err(Into::into))
            .await?;
        let scan = candidate.start_scan()?;
        let owner = self.owner.upgrade().ok_or(AttemptError::Withdrawn)?;
        let executor = owner
            .stats
            .0
            .lock()
            .executor
            .clone()
            .ok_or(AttemptError::Withdrawn)?;
        #[cfg(test)]
        let (fault, scan_gate, gate) = {
            let mut slots = owner.stats.0.lock();
            (
                slots.scan_fault.take(),
                slots.scan_gate.take(),
                slots.publish_gate.take(),
            )
        };
        let scratch_root = owner.stores.catalog().shard_root().to_path_buf();
        let completion = executor.try_submit(move |grant| {
            #[cfg(test)]
            if let Some(fault) = fault {
                fault.send(()).expect("scan fault observer");
                return Err(StatsRebuildError::InvalidTemporaryFile);
            }
            let scan = || {
                reader
                    .records()
                    .run_stats_rebuild_scan(scan, scratch_file(&scratch_root)?, grant)
            };
            #[cfg(test)]
            if let Some(gate) = scan_gate {
                let (paused, resume) = gate.pause;
                paused.send(()).expect("scan observer");
                resume.recv().map_err(|_| StatsRebuildError::Disconnected)?;
                let result = scan();
                gate.stale
                    .send(matches!(&result, Err(StatsRebuildError::Stale)))
                    .expect("scan outcome observer");
                return result;
            }
            scan()
        })?;
        drop(executor);
        drop(owner);
        let completion = std::pin::pin!(completion);
        #[cfg(test)]
        let mut completion = completion;
        #[cfg(test)]
        let completed = if let Some((paused, resume)) = gate {
            // The empty fixture streams only the final publication marker.
            completion.as_mut().await?.map_err(AttemptError::Scan)?;
            paused.send_async(()).await.expect("publish observer");
            resume.recv_async().await.expect("publish gate");
            true
        } else {
            false
        };
        #[cfg(not(test))]
        let completed = false;

        // The scan streams through a capacity-one channel. Drain it while
        // the worker runs so a full channel cannot hold up the rebuild.
        loop {
            let advance = self
                .step(move |published| {
                    let writer = published
                        .records()
                        .try_write(published.identity())
                        .map_err(super::use_refusal)?;
                    let progress = writer.advance_stats_rebuild(&mut candidate)?;
                    Ok((candidate, progress))
                })
                .await;
            let (next, progress) = match advance {
                Err(error @ AttemptError::Rebuild(StatsRebuildError::Disconnected))
                    if !completed =>
                {
                    // The continuation dropped its candidate and writer before replying.
                    completion.await?.map_err(AttemptError::Scan)?;
                    return Err(error);
                }
                other => other?,
            };
            candidate = next;
            match progress {
                StatsRebuildProgress::WaitingForScan => glommio::timer::sleep(SCAN_POLL).await,
                StatsRebuildProgress::More => glommio::yield_if_needed().await,
                StatsRebuildProgress::Published => break,
            }
        }
        if !completed {
            completion.await?.map_err(AttemptError::Scan)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RebuildReason {
    FirstBuild,
    Quarantined,
    CorruptHeader,
    Interrupted,
}

enum Readiness {
    Exact,
    NeedsRebuild(RebuildReason),
}

enum RebuildEvent<'a> {
    Started(RebuildReason),
    Published(RebuildReason),
    Deferred(&'a AttemptError),
    ScanFailed(&'a AttemptError),
}

struct RebuildSummary {
    key: SlotKey,
}

impl RebuildSummary {
    fn emit(&self, event: RebuildEvent<'_>) {
        let space_id = self.key.space().0;
        let namespace_id = self.key.namespace().raw();
        match event {
            RebuildEvent::Started(RebuildReason::Quarantined) => {
                tracing::warn!(%space_id, namespace_id, cause = "index corruption", "space stats quarantined");
            }
            RebuildEvent::Started(RebuildReason::CorruptHeader) => {
                tracing::warn!(%space_id, namespace_id, cause = "corrupt control row", "space stats control corrupt");
            }
            RebuildEvent::Started(RebuildReason::FirstBuild) => {
                tracing::debug!(%space_id, namespace_id, "space stats initialization started");
            }
            RebuildEvent::Started(RebuildReason::Interrupted) => {
                tracing::debug!(%space_id, namespace_id, "space stats rebuild resumed");
            }
            RebuildEvent::Published(RebuildReason::Quarantined) => {
                tracing::warn!(%space_id, namespace_id, cause = "index corruption", "space stats repaired");
            }
            RebuildEvent::Published(RebuildReason::CorruptHeader) => {
                tracing::warn!(%space_id, namespace_id, cause = "corrupt control row", "space stats repaired");
            }
            RebuildEvent::Published(RebuildReason::FirstBuild) => {
                tracing::debug!(%space_id, namespace_id, "space stats built");
            }
            RebuildEvent::Published(RebuildReason::Interrupted) => {
                tracing::debug!(%space_id, namespace_id, "space stats rebuild completed");
            }
            RebuildEvent::Deferred(error) => {
                tracing::debug!(%space_id, namespace_id, cause = %error, "space stats rebuild deferred");
            }
            RebuildEvent::ScanFailed(error) => {
                tracing::warn!(%space_id, namespace_id, cause = %error, "space stats scan failed");
            }
        }
    }
}

async fn coordinate(
    owner: Weak<SpaceOperations>,
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
    wake: flume::Receiver<()>,
) {
    let generation = Generation {
        owner,
        key,
        identity,
    };
    let summary = RebuildSummary { key };
    let mut backoff = FIRST_RETRY;
    let mut active_reason = None;
    loop {
        let result = match generation.readiness().await {
            Ok(Readiness::Exact) => {
                active_reason = None;
                backoff = FIRST_RETRY;
                #[cfg(test)]
                generation.parked(true);
                if wake.recv_async().await.is_err() {
                    return;
                }
                #[cfg(test)]
                generation.parked(false);
                continue;
            }
            Ok(Readiness::NeedsRebuild(observed)) => {
                let reason = match observed {
                    RebuildReason::Interrupted => active_reason.unwrap_or(observed),
                    _ => observed,
                };
                if active_reason != Some(reason) {
                    summary.emit(RebuildEvent::Started(reason));
                }
                active_reason = Some(reason);
                let mut result = generation.rebuild().await;
                for _ in 0..REVISION_RETRIES {
                    if !matches!(
                        result,
                        Err(AttemptError::Rebuild(StatsRebuildError::Counts(
                            brain_metadata::MemoryCountError::RevisionMoved
                        )))
                    ) {
                        break;
                    }
                    result = generation.rebuild().await;
                }
                result.map(|()| reason)
            }
            Err(error) => Err(error),
        };
        match result {
            Ok(reason) => {
                summary.emit(RebuildEvent::Published(reason));
                active_reason = None;
                backoff = FIRST_RETRY;
            }
            Err(AttemptError::Withdrawn | AttemptError::Admission(ContinuationRefusal::Stale)) => {
                return;
            }
            Err(error) => {
                let event = match error {
                    AttemptError::Scan(
                        StatsRebuildError::Stale | StatsRebuildError::Disconnected,
                    ) => RebuildEvent::Deferred(&error),
                    AttemptError::Scan(_) | AttemptError::ScanFailed(_) => {
                        RebuildEvent::ScanFailed(&error)
                    }
                    _ => RebuildEvent::Deferred(&error),
                };
                summary.emit(event);
                glommio::timer::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_RETRY);
            }
        }
    }
}

fn scratch_file(root: &Path) -> Result<File, StatsRebuildError> {
    let path = root.join(format!("brain-space-stats-{}", uuid::Uuid::new_v4()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    std::fs::remove_file(path)?;
    Ok(file)
}

#[cfg(test)]
pub fn test_executor() -> Arc<StatsScanExecutor> {
    use brain_core::{bounds::MachineBounds, MemoryBudget};
    let bounds = MachineBounds {
        stats_rebuild_scans_per_shard: 1,
        stats_rebuild_scan_cache_bytes_per_store: 1024 * 1024,
        ..MachineBounds::default()
    };
    Arc::new(
        StatsScanExecutor::new(
            MemoryBudget::from_sensed(Some(bounds.stats_rebuild_scan_cache_bytes_per_store)),
            &bounds,
        )
        .unwrap(),
    )
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::path::PathBuf;

    use brain_core::{MemoryId, MemoryKind, RequestId, Salience, SessionId, TrustTier};
    use brain_metadata::space_stats::{
        record_transition, RedbSpaceStats, StatsAnswer, StatsBudget, StatsDimension, StatsImage,
        StatsProvider, SPACE_STATS_TABLE,
    };
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::{MetadataDb, SpacePlacements};
    use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
    use brain_ops::writer::{channel_wal_sink, WalAppendMessage};
    use brain_ops::{RedbCommittedWatermark, RequestCaller};
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::wal::Lsn;
    use brain_storage::{ShardPaths, SpaceGenerationPaths};
    use redb::ReadableTable;

    use super::*;
    use crate::shard::space_operations::{JobClass, RegistryBounds};
    use crate::shard::WalReplyDisposition;

    struct Fixture {
        _root: tempfile::TempDir,
        owner: Arc<SpaceOperations>,
        drain: flume::Receiver<WalAppendMessage>,
        key: SlotKey,
        identity: SpaceIdentity,
        caller: RequestCaller,
        records: PathBuf,
    }

    struct ParkedScan {
        paused: flume::Receiver<()>,
        resume: flume::Sender<()>,
        rejected: flume::Receiver<bool>,
    }

    impl Fixture {
        fn new(executor: Arc<StatsScanExecutor>, seed: bool) -> Self {
            let (root, keys, caller) = crate::shard::space_operations::published_encode_fixture();
            let shard_root = root.path().join("0");
            let shared =
                Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
            let txn = shared.read_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_lookup_by_name(&txn, &caller.namespace)
                    .unwrap()
                    .unwrap();
            drop(txn);
            let key = SlotKey::new(namespace, caller.space_id).unwrap();
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let paths = stores.catalog().lookup(namespace).unwrap();
            let control = stores.get(namespace).unwrap();
            let identity = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                .unwrap()
                .lookup(key.space())
                .unwrap()
                .unwrap()
                .intent()
                .identity();
            let records = SpaceGenerationPaths::new(&shard_root, &paths, identity)
                .unwrap()
                .records();
            {
                let db = MetadataDb::open(&records).unwrap();
                let transaction = db.write_txn().unwrap();
                let mut table = transaction.open_table(MEMORIES_TABLE).unwrap();
                for slot in [1, 2, 65_537].into_iter().filter(|_| seed) {
                    let id = MemoryId::pack(namespace.raw(), slot, 1);
                    let row = MemoryMetadata::new_active(
                        id,
                        namespace,
                        key.space(),
                        SessionId::NONE,
                        slot,
                        1,
                        None,
                        TrustTier::Observed,
                        MemoryKind::Episodic,
                        [1; 16],
                        0.5,
                        0,
                        100,
                    );
                    table.insert(row.memory_id_bytes, &row).unwrap();
                    memory_scope_index_put(
                        &transaction,
                        namespace.raw(),
                        key.space().into(),
                        row.memory_id_bytes,
                    )
                    .unwrap();
                }
                drop(table);
                // A space whose stats are unindexed, as rows written without
                // their stats transitions leave it: publication's empty index
                // is dropped, so the owner must rebuild it from the rows.
                let scope = RowScope::new(namespace, key.space());
                let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
                let mut stats = transaction.open_table(SPACE_STATS_TABLE).unwrap();
                for row in stats
                    .extract_if(
                        (ns, space, 0, 0, 0)..=(ns, space, u8::MAX, u64::MAX, u32::MAX),
                        |_, _| true,
                    )
                    .unwrap()
                {
                    row.unwrap();
                }
                drop(stats);
                transaction.commit().unwrap();
            }
            let (wal, drain) = channel_wal_sink();
            let machine = brain_core::bounds::active();
            let owner = SpaceOperations::with_bounds(
                stores,
                Some(keys),
                wal,
                RedbCommittedWatermark::new(),
                RegistryBounds::for_shard(machine, machine.requests_per_shard),
                None,
                Default::default(),
                executor,
                None,
            )
            .unwrap();
            Self {
                _root: root,
                owner: Arc::new(owner),
                drain,
                key,
                identity,
                caller,
                records,
            }
        }

        fn cardinality(records: &Path, key: SlotKey) -> (StatsAnswer<u64>, u64) {
            let db = MetadataDb::open(records).unwrap();
            let read = db.read_txn().unwrap();
            let scope = RowScope::new(key.namespace(), key.space());
            Self::snapshot_cardinality(&read, scope)
        }

        fn snapshot_cardinality(
            read: &redb::ReadTransaction,
            scope: RowScope,
        ) -> (StatsAnswer<u64>, u64) {
            const EPISODIC: u8 = 0;
            let count = RedbSpaceStats::new(read, scope)
                .cardinality(StatsDimension::Kind(EPISODIC))
                .unwrap();
            let rows = read
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .map(|row| row.unwrap().1.value())
                .filter(|row| {
                    row.namespace_id == scope.namespace_id
                        && row.space_id_bytes == scope.space_id_bytes
                        && row.is_active()
                        && row.kind == EPISODIC
                })
                .count();
            (count, rows as u64)
        }

        async fn reader(&self) -> SlotRead {
            self.owner
                .published(self.key, JobClass::Foreground, None)
                .await
                .unwrap()
                .read()
                .unwrap()
        }

        async fn read_cardinality(reader: Arc<SlotRead>) -> (StatsAnswer<u64>, u64) {
            let span = tracing::Span::current();
            brain_blocking::spawn(move || {
                span.in_scope(|| {
                    reader
                        .records()
                        .with_scoped_snapshot(
                            |error| error,
                            |txn, scope| Ok(Self::snapshot_cardinality(txn, scope)),
                        )
                        .unwrap()
                })
            })
            .await
        }

        fn park_scan(&self) -> ParkedScan {
            let (pause, paused) = flume::bounded(1);
            let (resume, gate) = flume::bounded(1);
            let (stale, rejected) = flume::bounded(1);
            assert!(self
                .owner
                .stats
                .0
                .lock()
                .scan_gate
                .replace(ScanGate {
                    pause: (pause, gate),
                    stale,
                })
                .is_none());
            ParkedScan {
                paused,
                resume,
                rejected,
            }
        }

        async fn readiness(&self) -> StatsReconcile {
            let published = self
                .owner
                .published(self.key, JobClass::Foreground, None)
                .await
                .unwrap();
            let read = published.read().unwrap();
            drop(published);
            let span = tracing::Span::current();
            brain_blocking::spawn(move || span.in_scope(|| read.records().stats_readiness()))
                .await
                .unwrap()
        }

        async fn wait_exact(&self) {
            while self.readiness().await != StatsReconcile::Exact {
                glommio::timer::sleep(Duration::from_millis(5)).await;
            }
        }

        async fn acknowledge(&self, lsn: u64) {
            let message = self.drain.recv_async().await.unwrap();
            WalReplyDisposition::for_records(&message.records).complete(
                &self.owner.watermark,
                message.reply,
                Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(lsn))]),
            );
        }

        async fn encode(&self, slot: u64) {
            let intent = self.encode_intent(slot, Some(Box::new([1.0; brain_core::VECTOR_DIM])));
            let (receipt, ()) = futures_lite::future::zip(
                self.owner
                    .clone()
                    .persist_encode(self.caller.clone(), intent),
                self.acknowledge(slot),
            )
            .await;
            receipt.unwrap();
        }

        /// ENCODE memories `slots` without embeddings, as many at once as the
        /// space's write budget admits. Writes queued together are logged as
        /// one batch and applied in one metadata commit, and each memory
        /// records its own stats transition. Records commit at LSNs counting
        /// up from the first slot. A write refused with backpressure is sent
        /// again after its retry estimate, as a client does.
        async fn encode_unembedded_many(&self, slots: std::ops::RangeInclusive<u64>) {
            let admitted = self.owner.registry.bounds().write_budget_bytes().get()
                / u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap();
            let window = usize::try_from(admitted).unwrap().max(1);
            let mut lsn = *slots.start();
            let mut pending: Vec<u64> = slots.collect();
            while !pending.is_empty() {
                let chunk: Vec<u64> = pending.drain(..pending.len().min(window)).collect();
                let writes: Vec<_> = chunk
                    .iter()
                    .map(|&slot| {
                        let write = self.owner.clone().persist_pipelined_encode(
                            self.caller.clone(),
                            self.encode_intent(slot, None),
                        );
                        (slot, glommio::spawn_local(write))
                    })
                    .collect();
                let mut answered = glommio::spawn_local(async move {
                    let mut refused = Vec::new();
                    for (slot, write) in writes {
                        match write.await {
                            Ok(_) => {}
                            Err(OpError::SpaceWriteBackpressure { retry_after_ms, .. }) => {
                                refused.push((slot, retry_after_ms.get()));
                            }
                            Err(error) => panic!("ENCODE {slot} refused: {error:?}"),
                        }
                    }
                    refused
                });
                let refused = loop {
                    let next =
                        futures_lite::future::or(async { Ok((&mut answered).await) }, async {
                            Err(self.drain.recv_async().await.unwrap())
                        })
                        .await;
                    match next {
                        Ok(refused) => break refused,
                        Err(message) => {
                            let lsns: Vec<Lsn> =
                                (lsn..).take(message.records.len()).map(Lsn).collect();
                            lsn += lsns.len() as u64;
                            WalReplyDisposition::for_records(&message.records).complete(
                                &self.owner.watermark,
                                message.reply,
                                Ok(lsns
                                    .into_iter()
                                    .map(brain_storage::wal::DurableLsn::fixture)
                                    .collect()),
                            );
                        }
                    }
                };
                if let Some(wait) = refused.iter().map(|&(_, wait)| wait).max() {
                    glommio::timer::sleep(Duration::from_millis(u64::from(wait))).await;
                    pending.splice(0..0, refused.into_iter().map(|(slot, _)| slot));
                }
            }
        }

        fn encode_intent(
            &self,
            slot: u64,
            vector: Option<Box<[f32; brain_core::VECTOR_DIM]>>,
        ) -> SpaceEncodeIntent {
            let request = RequestId(uuid::Uuid::from_u128(u128::from(slot)));
            let space = self.key.space();
            let namespace = self.key.namespace();
            let write = Write::single(
                WriteId::from_request(request, space),
                space,
                Phase::UpsertMemory {
                    source_context: None,
                    id: MemoryId::pack(namespace.raw(), slot, 1),
                    text: "stats worker concurrent write".into(),
                    vector,
                    kind: MemoryKind::Episodic,
                    salience: Salience::default(),
                    session_id: SessionId::NONE,
                    subject: None,
                    tier: self.caller.trust_tier(),
                    ingested_at: 100,
                    arena_slot: slot,
                    embedding_model_fp: [1; 16],
                    content_hash: None,
                    deduplicate: false,
                },
            )
            .with_namespace(namespace)
            .with_request_hash(*blake3::hash(request.0.as_bytes()).as_bytes());
            SpaceEncodeIntent::new(self.identity, self.owner.stores.catalog(), request, write)
                .unwrap()
        }

        async fn close_and_recount(self, expected: u64) {
            self.owner.close().await;
            assert_eq!(
                Self::cardinality(&self.records, self.key),
                (StatsAnswer::Exact(expected), expected)
            );
        }
    }

    #[derive(Clone, Default)]
    struct Trace(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Trace {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Trace {
        fn capture(&self) -> tracing::subscriber::DefaultGuard {
            let writer = self.clone();
            tracing::subscriber::set_default(
                tracing_subscriber::fmt()
                    .json()
                    .with_max_level(tracing::Level::DEBUG)
                    .with_writer(move || writer.clone())
                    .finish(),
            )
        }

        async fn wait_for(&self, message: &str) {
            while self.events(message).is_empty() {
                glommio::timer::sleep(Duration::from_millis(5)).await;
            }
        }

        fn events(&self, message: &str) -> Vec<serde_json::Value> {
            std::str::from_utf8(&self.0.lock())
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .filter(|event| event["fields"]["message"] == message)
                .collect()
        }

        fn assert_event(&self, message: &str, level: &str, key: SlotKey, cause: Option<&str>) {
            let events = self.events(message);
            assert_eq!(events.len(), 1, "{message}: {events:?}");
            let event = &events[0];
            assert_eq!(event["level"], level);
            assert_eq!(event["fields"]["space_id"], key.space().0.to_string());
            assert_eq!(event["fields"]["namespace_id"], key.namespace().raw());
            assert_eq!(event["fields"]["cause"].as_str(), cause);
        }
    }

    fn stage_quarantine(fixture: &Fixture, commit: bool) {
        let db = MetadataDb::open(&fixture.records).unwrap();
        let scope = RowScope::new(fixture.key.namespace(), fixture.key.space());
        // Stats control and kind cardinality row keys for bank A.
        let header_key = (scope.namespace_id, scope.space_id_bytes, 0xff, 0, 0);
        let kind_count = (scope.namespace_id, scope.space_id_bytes, 0x40, 0, 0);
        let write = db.write_txn().unwrap();
        let mut table = write.open_table(SPACE_STATS_TABLE).unwrap();
        let bank = SpaceStatsHeader::default().control().0;
        let header = SpaceStatsHeader::ready(bank).encode_for(&header_key);
        table.insert(header_key, header.as_slice()).unwrap();
        table.insert(kind_count, b"corrupt".as_slice()).unwrap();
        drop(table);
        write.commit().unwrap();

        let read = db.read_txn().unwrap();
        let memory = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .first()
            .unwrap()
            .unwrap()
            .1
            .value();
        let write = db.write_txn().unwrap();
        let _work = record_transition(
            &write,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&memory)),
        )
        .unwrap();
        if commit {
            write.commit().unwrap();
        } else {
            write.abort().unwrap();
        }
        let read = db.read_txn().unwrap();
        assert_eq!(
            SpaceStatsHeader::read_scoped(&read, scope)
                .unwrap()
                .unwrap()
                .is_quarantined(),
            commit
        );
    }

    fn run<F: Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
        run_with_timeout(Duration::from_secs(10), make);
    }

    fn run_with_timeout<F: Future<Output = ()> + 'static>(
        timeout: Duration,
        make: impl FnOnce() -> F + Send + 'static,
    ) {
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(timeout, async move {
                    make().await;
                    Ok(())
                })
                .await
                .expect("stats owner timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn stats_rebuild_owner_publish_equals_recount() {
        run(|| async {
            let fixture = Fixture::new(test_executor(), true);
            assert_eq!(
                Fixture::cardinality(&fixture.records, fixture.key),
                (StatsAnswer::Unindexed, 3)
            );
            fixture.wait_exact().await;
            fixture.close_and_recount(3).await;
        });
    }

    #[test]
    fn stats_rebuild_owner_transient_failure_retries() {
        run(|| async {
            let trace = Trace::default();
            let _subscriber = trace.capture();
            let fixture = Fixture::new(test_executor(), true);
            let key = fixture.key;
            let (fail, failed) = flume::bounded(1);
            fixture.owner.stats.0.lock().scan_fault = Some(fail);
            assert_eq!(fixture.readiness().await, StatsReconcile::NeedsRebuild);
            failed.recv_async().await.unwrap();
            fixture.wait_exact().await;
            trace.wait_for("space stats built").await;
            fixture.close_and_recount(3).await;

            trace.assert_event("space stats initialization started", "DEBUG", key, None);
            trace.assert_event(
                "space stats scan failed",
                "WARN",
                key,
                Some("temporary stats file must be a new empty file"),
            );
            trace.assert_event("space stats built", "DEBUG", key, None);
            assert!(trace.events("space stats repaired").is_empty());
            assert!(trace.events("space stats rebuild resumed").is_empty());
        });
    }

    /// The background refusals with `cause` the owner's registry counted.
    fn background_refusals(owner: &SpaceOperations, cause: &str) -> u64 {
        owner
            .registry
            .sample()
            .backpressure()
            .into_iter()
            .flatten()
            .find(|&(class, counted, _)| class == "background" && counted == cause)
            .map(|(_, _, count)| count)
            .unwrap()
    }

    #[test]
    fn readiness_woken_while_a_background_write_holds_the_seat_reaches_exact_without_refusal() {
        run(|| async {
            let fixture = Fixture::new(test_executor(), true);
            fixture.wait_exact().await;
            super::super::tests::planning_builds_settled(&fixture.owner, fixture.key).await;
            // The owner's last readiness check after its rebuild has answered.
            while !fixture.owner.stats.idle(fixture.identity) {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            let registry = &fixture.owner.registry;
            let (started, holding) = flume::bounded(1);
            let (release, gate) = flume::bounded(1);
            let held = StatsStep(Box::new(move |_slot| {
                Box::pin(async move {
                    started.send_async(()).await.unwrap();
                    gate.recv_async().await.unwrap();
                })
            }));
            let _held = registry
                .submit(
                    fixture.key,
                    LaneJob::Stats(held),
                    super::super::JobClass::Background,
                    std::time::Instant::now() + Duration::from_secs(10),
                    super::super::write_pipeline::WritePipelineStart::new(
                        Arc::clone(&fixture.owner),
                        fixture.key,
                    ),
                )
                .await
                .unwrap();
            holding.recv_async().await.unwrap();
            // The held write took the background seat from every earlier
            // job, and a job's service is counted before its seat is freed.
            let served = registry.sample().write_service().count;

            fixture.owner.stats.changed(fixture.identity);
            glommio::timer::sleep(Duration::from_millis(100)).await;
            assert_eq!(
                background_refusals(&fixture.owner, "queue_full"),
                0,
                "readiness polled the lane while the seat was held"
            );
            assert_eq!(registry.sample().write_service().count, served);

            release.send_async(()).await.unwrap();
            // The held write and the woken readiness check, and nothing else.
            while !fixture.owner.stats.idle(fixture.identity)
                || registry.sample().write_service().count < served + 2
            {
                glommio::timer::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(registry.sample().write_service().count, served + 2);
            assert_eq!(background_refusals(&fixture.owner, "queue_full"), 0);
            fixture.wait_exact().await;
            fixture.close_and_recount(3).await;
        });
    }

    #[test]
    fn stats_rebuild_owner_quarantine_commit_and_repair() {
        run(|| async {
            let trace = Trace::default();
            let _subscriber = trace.capture();
            let fixture = Fixture::new(test_executor(), true);
            let key = fixture.key;
            stage_quarantine(&fixture, true);
            assert!(trace.events("space stats quarantined").is_empty());
            assert!(trace
                .events("space stats index corruption detected")
                .is_empty());
            fixture.wait_exact().await;
            trace.wait_for("space stats repaired").await;
            fixture.close_and_recount(3).await;

            trace.assert_event(
                "space stats quarantined",
                "WARN",
                key,
                Some("index corruption"),
            );
            trace.assert_event(
                "space stats repaired",
                "WARN",
                key,
                Some("index corruption"),
            );
            assert!(trace.events("space stats built").is_empty());
        });
    }

    #[test]
    fn stats_rebuild_owner_aborted_quarantine_is_quiet() {
        run(|| async {
            let trace = Trace::default();
            let _subscriber = trace.capture();
            let fixture = Fixture::new(test_executor(), true);
            stage_quarantine(&fixture, false);
            assert_eq!(fixture.readiness().await, StatsReconcile::Exact);
            fixture.owner.close().await;
            assert!(trace.events("space stats quarantined").is_empty());
            assert!(trace
                .events("space stats index corruption detected")
                .is_empty());
            assert!(trace.events("space stats repaired").is_empty());
        });
    }

    #[test]
    fn stats_rebuild_owner_executor_refusal_retries() {
        run(|| async {
            let executor = test_executor();
            let (release, blocked) = flume::bounded(1);
            let occupied = executor
                .try_submit(move |_grant| blocked.recv().unwrap())
                .unwrap();
            let fixture = Fixture::new(executor.clone(), false);
            assert_eq!(fixture.readiness().await, StatsReconcile::NeedsRebuild);
            let first = fixture.owner.stats.attempt(fixture.identity).unwrap();
            while fixture.owner.stats.attempt(fixture.identity).unwrap().get() < first.get() + 2 {
                glommio::timer::sleep(Duration::from_millis(5)).await;
            }
            fixture.encode(42).await;
            assert_eq!(fixture.readiness().await, StatsReconcile::NeedsRebuild);
            release.send_async(()).await.unwrap();
            occupied.await.unwrap();
            drop(executor);
            fixture.wait_exact().await;
            fixture.close_and_recount(1).await;
        });
    }

    #[test]
    fn stats_rebuild_progress_paused_scan() {
        use brain_protocol::ops::space_state::{Count, Known, UnknownReason};

        run(|| async {
            let fixture = Fixture::new(test_executor(), false);
            let scan = fixture.park_scan();
            let reader = Arc::new(fixture.reader().await);
            scan.paused.recv_async().await.unwrap();
            fixture.encode(1).await;
            let building = fixture
                .owner
                .clone()
                .space_state(fixture.caller.clone())
                .await
                .unwrap();
            assert_eq!(
                building.counts,
                Known::Unknown {
                    reason: UnknownReason::Rebuilding
                }
            );
            assert_eq!(
                building.stored_bytes,
                Known::Unknown {
                    reason: UnknownReason::Rebuilding
                }
            );
            assert_eq!(
                Fixture::read_cardinality(reader).await,
                (StatsAnswer::Unindexed, 1)
            );
            scan.resume.send_async(()).await.unwrap();
            assert!(!scan.rejected.recv_async().await.unwrap());
            fixture.wait_exact().await;
            let ready = fixture
                .owner
                .clone()
                .space_state(fixture.caller.clone())
                .await
                .unwrap();
            assert_eq!(ready.stats_epoch, building.stats_epoch);
            assert!(matches!(ready.counts, Known::Exact { value }
                if value.memories == (Count::Exact { value: 1 })));
            assert!(
                matches!(ready.stored_bytes, Known::Exact { value } if value.vectors == brain_storage::frames::VECTOR_BYTES as u64)
            );
            fixture.close_and_recount(1).await;
        });
    }

    #[test]
    fn stats_rebuild_progress_overflow_retries() {
        run_with_timeout(Duration::from_secs(360), || async {
            const JOURNAL_LIMIT: u64 = 4_096;
            let fixture = Fixture::new(test_executor(), false);
            let scan = fixture.park_scan();
            let reader = Arc::new(fixture.reader().await);
            scan.paused.recv_async().await.unwrap();
            let first = fixture.owner.stats.attempt(fixture.identity).unwrap();
            fixture.encode_unembedded_many(1..=JOURNAL_LIMIT + 2).await;
            let expected = (StatsAnswer::Unindexed, JOURNAL_LIMIT + 2);
            assert_eq!(Fixture::read_cardinality(reader.clone()).await, expected);

            let retry = fixture.park_scan();
            scan.resume.send_async(()).await.unwrap();
            assert!(scan.rejected.recv_async().await.unwrap());
            glommio::timer::timeout(Duration::from_secs(10), async {
                retry.paused.recv_async().await.unwrap();
                Ok(())
            })
            .await
            .expect("overflowed scan did not retry");
            assert!(fixture.owner.stats.attempt(fixture.identity).unwrap() > first);
            assert_eq!(Fixture::read_cardinality(reader).await, expected);
            retry.resume.send_async(()).await.unwrap();
            assert!(!retry.rejected.recv_async().await.unwrap());
            fixture.wait_exact().await;
            fixture.close_and_recount(JOURNAL_LIMIT + 2).await;
        });
    }

    async fn assert_retired(
        fixture: Fixture,
        resume: flume::Sender<()>,
        scan_rejected: Option<flume::Receiver<bool>>,
    ) {
        let reader = Arc::new(fixture.reader().await);
        let caller = RequestCaller::from_scope(
            fixture.key.space(),
            [7; 16],
            [8; 16],
            fixture.caller.namespace.clone(),
            brain_metadata::api_keys::bits::FULL,
        )
        .with_operation_key([9; 16]);
        let (deleted, ()) = futures_lite::future::zip(
            fixture
                .owner
                .clone()
                .delete_space(caller, brain_protocol::SpaceDeleteRequest { act_as: None }),
            async {
                fixture.acknowledge(1).await;
                while fixture.owner.stats.attempt(fixture.identity).is_some() {
                    glommio::timer::sleep(Duration::from_millis(5)).await;
                }
                if let Some(rejected) = scan_rejected {
                    resume.send_async(()).await.unwrap();
                    assert!(rejected.recv_async().await.unwrap());
                } else {
                    while !resume.is_disconnected() {
                        glommio::timer::sleep(Duration::from_millis(5)).await;
                    }
                }
                assert_eq!(
                    Fixture::read_cardinality(reader).await,
                    (StatsAnswer::Unindexed, 0)
                );
            },
        )
        .await;
        assert!(deleted.unwrap().existed);
        assert!(!fixture.records.exists());
        fixture.owner.close().await;
    }

    #[test]
    fn stats_rebuild_progress_retired_during_scan() {
        run(|| async {
            let fixture = Fixture::new(test_executor(), false);
            let scan = fixture.park_scan();
            assert_eq!(fixture.readiness().await, StatsReconcile::NeedsRebuild);
            scan.paused.recv_async().await.unwrap();
            assert_retired(fixture, scan.resume, Some(scan.rejected)).await;
        });
    }

    #[test]
    fn stats_rebuild_progress_retired_during_publish() {
        run(|| async {
            let fixture = Fixture::new(test_executor(), false);
            let (pause, paused) = flume::bounded(1);
            let (resume, gate) = flume::bounded(1);
            fixture.owner.stats.0.lock().publish_gate = Some((pause, gate));
            assert_eq!(fixture.readiness().await, StatsReconcile::NeedsRebuild);
            paused.recv_async().await.unwrap();
            assert_retired(fixture, resume, None).await;
        });
    }
}
