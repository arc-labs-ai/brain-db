//! Registry tests against real published generations: one namespace whose
//! spaces are provisioned and published through generation custody, then
//! opened, read, written and evicted through the registry.

use std::cell::Cell;
use std::future::Future;
use std::io::Write;
use std::num::{NonZeroU64, NonZeroUsize};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::bounds::{resolve, MachineBounds, Overrides, Probe};
use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{
    MetadataDb, SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
    SpaceSummaries, SpaceSummary, StagedSpaceRegistration,
};
use brain_ops::{BackpressureCause, OpError, RedbCommittedWatermark};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecordsError, SpaceAccessError, SpaceReadCapacity};
use brain_storage::{ShardPaths, SpaceIdentity};
use tracing::Instrument;

use super::super::custody::CustodyCache;
use super::super::stats_rebuild::StatsRebuildSlots;
use super::slot::{SlotPhase, SlotReadError};
use super::*;
use crate::shard::keys::KeystoreKeySources;

mod distrust;

const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();
const PENDING_LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
const NAMESPACE: &str = "registry_fixture";
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
/// A space record share smaller than one space's charge: the shard keeps its
/// floor of two resident spaces, and its budget pays for exactly those two.
const TWO_RESIDENT_SHARE: u64 = MIB;

/// A namespace with `spaces` published spaces, each with a live generation.
struct Fixture {
    _root: tempfile::TempDir,
    stores: NamespaceStores,
    keys: Arc<KeystoreKeySources>,
    namespace: NamespaceId,
    spaces: Vec<SpaceIdentity>,
}

impl Fixture {
    fn new(spaces: u8) -> Self {
        Self::with_namespaces(spaces, None).0
    }

    fn with_namespaces(spaces: u8, second: Option<&str>) -> (Self, Option<SlotKey>) {
        let root = tempfile::tempdir().unwrap();
        let shard_root = root.path().join("0");
        brain_storage::ensure_dirs(&shard_root).unwrap();
        let config = crate::config::KeystoreConfig {
            dir: Some(root.path().join("keys")),
            replica_dir: Some(root.path().join("replica")),
            signing_seed: None,
        };
        let keys = Arc::new(crate::shard::keys::open(&config, root.path(), None).unwrap());
        let shared = Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
        let txn = shared.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&txn, NAMESPACE, 1).unwrap();
        let second = second
            .map(|name| brain_metadata::namespace::namespace_intern_or_get(&txn, name, 1).unwrap());
        txn.commit().unwrap();
        let mut stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
        if second.is_some() {
            let machine = MachineBounds {
                open_namespace_stores_per_shard: 1,
                namespace_metadata_cache_bytes_per_store: CACHE.get() as u64,
                aids_cache_bytes_per_store: CACHE.get() as u64,
                ..Default::default()
            };
            stores = stores.with_admission(
                brain_planner::executor::context::NamespaceStorePartition::new(
                    brain_core::MemoryBudget::from_sensed(None),
                    &machine,
                ),
            );
        }
        let published = Self::provision(&stores, &keys, namespace, spaces);
        let second = second.map(|id| {
            let published = Self::provision(&stores, &keys, id, 1);
            SlotKey::new(id, published[0].space()).unwrap()
        });
        (
            Self {
                _root: root,
                stores,
                keys,
                namespace,
                spaces: published,
            },
            second,
        )
    }

    fn provision(
        stores: &NamespaceStores,
        keys: &Arc<KeystoreKeySources>,
        namespace: NamespaceId,
        spaces: u8,
    ) -> Vec<SpaceIdentity> {
        let paths = stores.catalog().lookup(namespace).unwrap();
        std::fs::create_dir_all(paths.root()).unwrap();
        let control = stores.get(namespace).unwrap();
        SpacePlacements::new(control.db(), paths.uuid(), PENDING_LIMIT)
            .unwrap()
            .initialize()
            .unwrap();
        // Provisioning uses its own custody, closed before any registry opens
        // the namespace's keystore.
        let custody = CustodyCache::new(Some(Arc::clone(keys)))
            .open_or_initialize(namespace, &paths, || Ok(false))
            .unwrap();
        custody
            .write(|keystore, ring| {
                let mut publish = SpacePublicationContinuation::new(
                    &control,
                    stores.catalog(),
                    namespace,
                    keystore,
                    ring,
                    CACHE,
                    PENDING_LIMIT,
                )
                .unwrap();
                Ok((1..=spaces)
                    .map(|number| {
                        let registration = StagedSpaceRegistration::new(
                            paths.uuid(),
                            SpaceId::from([number; 16]),
                            [number; 16],
                            10,
                            format!("space-{number}"),
                            None,
                        )
                        .unwrap();
                        let SpaceProvisionOutcome::Published(receipt) =
                            publish.provision_first(registration).unwrap()
                        else {
                            panic!("a fresh namespace publishes a generation");
                        };
                        receipt.identity()
                    })
                    .collect::<Vec<_>>())
            })
            .unwrap()
    }

    fn key(&self, index: usize) -> SlotKey {
        SlotKey::new(self.namespace, self.spaces[index].space()).unwrap()
    }

    fn source(&self) -> SlotSource {
        SlotSource::new(self.stores.clone(), RedbCommittedWatermark::new())
    }

    fn custody(&self) -> CustodyCache {
        CustodyCache::new(Some(Arc::clone(&self.keys)))
    }

    fn registry(&self, bounds: RegistryBounds) -> Arc<SpaceRegistry<HeldWrite>> {
        let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
        self.registry_with_hooks(bounds, hooks)
    }

    fn registry_with_hooks(
        &self,
        bounds: RegistryBounds,
        hooks: Arc<dyn GenerationHooks<HeldWrite>>,
    ) -> Arc<SpaceRegistry<HeldWrite>> {
        Arc::new(
            SpaceRegistry::new(self.source(), Arc::new(self.custody()), bounds, hooks).unwrap(),
        )
    }
}

/// A lane job that stands for a write admitted to a space and not yet
/// finished: it holds its lane seat until the lane is driven.
struct HeldWrite;

impl LaneWork for HeldWrite {
    fn refuse(self, _refusal: OpError) {}

    fn foreground_order(&self) -> ForegroundOrder {
        ForegroundOrder::AdmissionOrder
    }
}

fn bounds(share_bytes: u64, requests_in_flight: usize) -> RegistryBounds {
    let machine = MachineBounds {
        space_records_cache_share_bytes: share_bytes,
        ..resolve(&Probe::unconfigured(), &Overrides::default())
    };
    RegistryBounds::for_shard(&machine, requests_in_flight)
        .with_service_deadline(Duration::from_secs(2))
}

fn run_on_shard<F: Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(20), async move {
                make().await;
                Ok(())
            })
            .await
            .expect("registry test timed out");
        })
        .unwrap()
        .join()
        .unwrap();
}

fn within(duration: Duration) -> Instant {
    Instant::now() + duration
}

fn refusal<T>(answer: Result<T, OpError>) -> OpError {
    match answer {
        Ok(_) => panic!("expected the registry to refuse"),
        Err(error) => error,
    }
}

fn is_residency_full(error: &OpError) -> bool {
    matches!(
        error,
        OpError::SpaceWriteBackpressure {
            cause: BackpressureCause::ResidencyFull,
            ..
        }
    )
}

/// Admit one write to `key`'s lane and leave it unfinished.
fn hold_write(registry: &SpaceRegistry<HeldWrite>, key: SlotKey) {
    let slot = registry.slot(key).unwrap();
    let (admitted, _queued) = slot
        .lane()
        .try_submit(
            HeldWrite,
            JobSeat::Foreground(None),
            within(Duration::from_secs(60)),
        )
        .unwrap();
    assert_eq!(admitted, LaneAdmission::StartDriver);
}

/// Admit one background job to `key`'s lane, holding its background seat,
/// and leave it unfinished.
fn hold_background(registry: &SpaceRegistry<HeldWrite>, key: SlotKey, deadline: Instant) {
    let slot = registry.slot(key).unwrap();
    let Ok(SeatRequest::Seated(seat)) = slot.lane().request_background_seat() else {
        panic!("the background seat was not free");
    };
    let (admitted, _queued) = slot
        .lane()
        .try_submit(HeldWrite, JobSeat::Background(seat), deadline)
        .unwrap();
    assert_eq!(admitted, LaneAdmission::StartDriver);
}

/// Run every job admitted to `key`'s lane, as the lane's driver does. A
/// background seat it frees passes to the next caller in line.
async fn run_writes(registry: &Arc<SpaceRegistry<HeldWrite>>, key: SlotKey) {
    let slot = registry.slot(key).unwrap();
    registry
        .drive_lane(slot, |_slot, _finished: HeldWrite| async {})
        .await;
}

/// Finish every write held on `key`'s lane, as the lane's driver does.
async fn finish_writes(registry: &Arc<SpaceRegistry<HeldWrite>>, key: SlotKey) {
    let slot = registry.slot(key).unwrap();
    registry
        .drive_lane(Arc::clone(&slot), |_slot, _finished: HeldWrite| async {})
        .await;
    assert!(slot.lane().is_idle());
}

#[derive(Clone, Default)]
struct LogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

impl Write for LogBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The fields of the registry's summary line as it would log now.
fn summary(registry: &SpaceRegistry<HeldWrite>) -> serde_json::Value {
    let log = LogBuffer::default();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_max_level(tracing::Level::INFO)
        .with_writer({
            let log = log.clone();
            move || log.clone()
        })
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        registry.report().log(ReportPhase::Shutdown);
    });
    let bytes = log.0.lock().unwrap();
    let event: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    event["fields"].clone()
}

/// A `published(key)` call running beside the test, and whether it has
/// answered.
struct PublishedCall {
    task: glommio::Task<Result<Arc<PublishedRead>, OpError>>,
    answered: Rc<Cell<bool>>,
}

/// Run `published(key)` beside the test, recording when it answers.
fn spawn_published(
    registry: &Arc<SpaceRegistry<HeldWrite>>,
    key: SlotKey,
    deadline: Instant,
) -> PublishedCall {
    let answered = Rc::new(Cell::new(false));
    let registry = Arc::clone(registry);
    let flag = Rc::clone(&answered);
    let task = glommio::spawn_local(async move {
        let published = registry
            .published(key, JobClass::Foreground, deadline)
            .await;
        flag.set(true);
        published
    });
    PublishedCall { task, answered }
}

#[test]
fn an_idle_namespace_store_is_evicted_for_the_next_namespace() {
    let (fixture, second) = Fixture::with_namespaces(1, Some("registry_second"));
    run_on_shard(move || async move {
        let registry = fixture.registry(bounds(GIB, 16));
        let first = fixture.key(0);
        let second = second.unwrap();
        let kind = brain_metadata::SpaceWork::Derivation;
        let writer = SpaceWorkHints::new();
        let deadline = within(Duration::from_secs(10));

        drop(
            registry
                .published(first, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        hold_write(&registry, first);
        let held = fixture.stores.get(first.namespace()).unwrap();
        writer.mark(&fixture.stores, first, kind, 1).unwrap();
        let error = refusal(
            registry
                .published(second, JobClass::Foreground, deadline)
                .await,
        );
        assert_eq!(
            error.error_code(),
            brain_ops::ErrorCode::Overloaded,
            "{error:?}"
        );
        assert!(Arc::ptr_eq(
            &held,
            &fixture.stores.get(first.namespace()).unwrap()
        ));
        finish_writes(&registry, first).await;
        drop(held);

        drop(
            registry
                .published(second, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        hold_write(&registry, second);
        writer.mark(&fixture.stores, second, kind, 2).unwrap();
        finish_writes(&registry, second).await;
        assert!(registry.resident(first).is_some());
        assert!(registry.resident(second).is_some());

        let loaded = SpaceWorkHints::new();
        loaded.load(&fixture.stores, kind).unwrap();
        let snapshot = loaded.list(kind);
        assert!(snapshot.loaded(), "a prior namespace pinned its store");
        assert_eq!(snapshot.spaces().len(), 2);
        assert!(snapshot.spaces().contains(&second));
    });
}

#[test]
fn hint_load_keeps_other_namespaces_when_one_is_saturated() {
    let (fixture, second) = Fixture::with_namespaces(1, Some("registry_second"));
    let first = fixture.key(0);
    let second = second.unwrap();
    let kind = brain_metadata::SpaceWork::Derivation;
    let writer = SpaceWorkHints::new();
    for key in [second, first] {
        writer.mark(&fixture.stores, key, kind, 1).unwrap();
    }
    assert!(first.namespace() < second.namespace());
    for available in [first, second] {
        let held = fixture.stores.get(available.namespace()).unwrap();
        let hints = SpaceWorkHints::new();
        hints.load(&fixture.stores, kind).unwrap();
        assert!(!hints.list(kind).loaded());
        assert_eq!(hints.list(kind).spaces(), &[available]);

        drop(held);
        hints.load(&fixture.stores, kind).unwrap();
        assert!(hints.list(kind).loaded());
        assert_eq!(hints.list(kind).spaces(), &[first, second]);
    }
}

#[test]
fn a_residency_refusal_is_counted_under_the_callers_job_class() {
    let fixture = Fixture::new(3);
    run_on_shard(move || async move {
        let (a, b, c) = (fixture.key(0), fixture.key(1), fixture.key(2));
        let registry = fixture.registry(bounds(TWO_RESIDENT_SHARE, 15));
        assert_eq!(registry.bounds.max_resident().get(), 2);
        let long = Duration::from_secs(10);
        let short = Duration::from_millis(20);
        for key in [a, c] {
            drop(
                registry
                    .published(key, JobClass::Foreground, within(long))
                    .await
                    .unwrap(),
            );
            hold_write(&registry, key);
        }
        let residency_full = |class| {
            registry
                .metrics
                .backpressure_count(class, BackpressureCause::ResidencyFull)
        };

        let worker = refusal(
            registry
                .published(b, JobClass::Background, within(short))
                .await,
        );
        assert!(is_residency_full(&worker), "{worker:?}");
        assert_eq!(residency_full(JobClass::Background), 1, "a worker's read");
        assert_eq!(residency_full(JobClass::Foreground), 0);

        let worker = refusal(
            registry
                .acquire_read(b, JobClass::Background, within(short), None)
                .await,
        );
        assert!(is_residency_full(&worker), "{worker:?}");
        assert_eq!(residency_full(JobClass::Background), 2, "a worker's reader");
        assert_eq!(residency_full(JobClass::Foreground), 0);

        let client = refusal(
            registry
                .acquire_read(b, JobClass::Foreground, within(short), None)
                .await,
        );
        assert!(is_residency_full(&client), "{client:?}");
        assert_eq!(residency_full(JobClass::Foreground), 1, "a client's read");
        assert_eq!(residency_full(JobClass::Background), 2);

        finish_writes(&registry, a).await;
        finish_writes(&registry, c).await;
    });
}

/// A generation that closes idle records its registry row as the space's
/// summary; the next open of the space removes it before any write.
#[test]
fn a_closed_generation_leaves_its_summary_and_an_open_removes_it() {
    let fixture = Fixture::new(2);
    run_on_shard(move || async move {
        let summaries = |fixture: &Fixture| {
            let control = fixture.stores.get(fixture.namespace).unwrap();
            SpaceSummaries::new(control.db())
                .read(&fixture.spaces)
                .unwrap()
        };
        let deadline = within(Duration::from_secs(10));
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        assert_eq!(summaries(&fixture), [None, None]);
        registry.close().await;
        let closed = summaries(&fixture);
        assert_eq!(
            closed[0].as_ref().map(SpaceSummary::space),
            Some("space-1"),
            "the closed generation's registry row"
        );
        assert_eq!(closed[1], None, "a space never resident has no summary");

        let registry = fixture.registry(bounds(GIB, 16));
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        assert_eq!(
            summaries(&fixture),
            [None, None],
            "an open removes the summary"
        );
        registry.close().await;
    });
}

#[test]
fn eviction_never_takes_a_busy_slot() {
    let fixture = Fixture::new(4);
    run_on_shard(move || async move {
        let (a, b, c, d) = (
            fixture.key(0),
            fixture.key(1),
            fixture.key(2),
            fixture.key(3),
        );
        let registry = fixture.registry(bounds(TWO_RESIDENT_SHARE, 15));
        assert_eq!(registry.bounds.max_resident().get(), 2);
        let long = Duration::from_secs(10);
        let short = Duration::from_millis(60);

        // A and C fill the shard, and each holds an unfinished write.
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        drop(
            registry
                .published(c, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_write(&registry, a);
        hold_write(&registry, c);

        assert_eq!(registry.sample().eviction_skipped_busy(), 0);
        let refused = refusal(
            registry
                .published(b, JobClass::Foreground, within(short))
                .await,
        );
        assert!(registry.sample().eviction_skipped_busy() > 0);
        assert!(is_residency_full(&refused), "{refused:?}");
        assert!(registry.slot(b).is_none(), "a failed open leaves no slot");
        assert_eq!(registry.slot(a).unwrap().phase(), SlotPhase::Ready);
        assert_eq!(registry.slot(c).unwrap().phase(), SlotPhase::Ready);

        // B waits for A's write; once it finishes, A is evicted and B opens.
        let PublishedCall {
            task: opening,
            answered,
        } = spawn_published(&registry, b, within(long));
        glommio::timer::sleep(Duration::from_millis(40)).await;
        assert!(
            !answered.get(),
            "B opened while both resident slots were busy"
        );
        finish_writes(&registry, a).await;
        let published_b = opening.await.unwrap();
        assert_eq!(published_b.identity(), fixture.spaces[1]);
        assert!(registry.slot(a).is_none(), "A was evicted");
        assert_eq!(registry.slot(c).unwrap().phase(), SlotPhase::Ready);
        let fields = summary(&registry);
        assert_eq!(fields["evictions"], 1);
        assert_eq!(fields["cold_opens"], 3);
        assert!(
            fields["foreground_backpressure_residency_full"]
                .as_u64()
                .unwrap()
                >= 1
        );

        // B now has an idle lane but a held reader: D waits for the reader.
        let reader = published_b.read().unwrap();
        drop(published_b);
        let refused = refusal(
            registry
                .published(d, JobClass::Foreground, within(short))
                .await,
        );
        assert!(is_residency_full(&refused), "{refused:?}");
        assert!(registry.slot(b).is_none(), "B's records drain once evicted");
        let frontier = reader
            .records()
            .with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
            .unwrap();
        assert_eq!(
            frontier.memory_rows(),
            0,
            "a draining generation still serves its reader"
        );

        let PublishedCall {
            task: opening,
            answered,
        } = spawn_published(&registry, d, within(long));
        glommio::timer::sleep(Duration::from_millis(40)).await;
        assert!(
            !answered.get(),
            "D opened while B's reader still held its charge"
        );
        drop(reader);
        let published_d = opening.await.unwrap();
        assert_eq!(published_d.identity(), fixture.spaces[3]);
        assert_eq!(registry.slot(c).unwrap().phase(), SlotPhase::Ready);
        assert_eq!(summary(&registry)["evictions"], 2);

        finish_writes(&registry, c).await;
    });
}

#[test]
fn a_background_job_waits_for_the_background_seat() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 15));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_background(&registry, a, within(long));
        let mut second = Box::pin(registry.submit(
            a,
            HeldWrite,
            JobClass::Background,
            within(long),
            |_slot, _job: HeldWrite| async {},
        ));
        let first_poll = futures_lite::future::poll_once(&mut second).await;
        assert!(
            first_poll.is_none(),
            "background submit completed with {:?}",
            first_poll.map(|result| result.err())
        );
        run_writes(&registry, a).await;
        assert!(futures_lite::future::poll_once(&mut second)
            .await
            .expect("freeing the seat must resolve the wait before the deadline")
            .is_ok());
        assert_eq!(summary(&registry)["background_backpressure_queue_full"], 0);
        finish_writes(&registry, a).await;
    });
}

/// A background write waiting for its lane's seat when the shard's teardown
/// begins is admitted and answered, never refused as closing: teardown stops
/// the workers, which wait for their writes, before it closes the registry.
#[test]
fn teardown_answers_a_background_write_waiting_for_its_seat() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 15));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_background(&registry, a, within(long));
        let mut waiting = Box::pin(registry.submit(
            a,
            HeldWrite,
            JobClass::Background,
            within(long),
            |_slot, _job: HeldWrite| async {},
        ));
        assert!(futures_lite::future::poll_once(&mut waiting)
            .await
            .is_none());
        // The job ahead finishes and hands the seat to the waiting write.
        run_writes(&registry, a).await;
        for part in crate::shard::ShardPart::teardown_order() {
            match part {
                crate::shard::ShardPart::Workers => {
                    let answered = waiting.as_mut().await;
                    assert!(
                        answered.is_ok(),
                        "the waiting write was refused: {:?}",
                        answered.err()
                    );
                    finish_writes(&registry, a).await;
                }
                crate::shard::ShardPart::SpaceRegistry => registry.close().await,
                crate::shard::ShardPart::ClassifierLanes
                | crate::shard::ShardPart::ReceiptFlush
                | crate::shard::ShardPart::RepairTask => {}
            }
        }
    });
}

#[test]
fn a_background_seat_held_past_the_deadline_is_refused_queue_full() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 15));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_background(&registry, a, within(long));
        let error = refusal(
            registry
                .submit(
                    a,
                    HeldWrite,
                    JobClass::Background,
                    within(Duration::from_millis(1)),
                    |_slot, _job: HeldWrite| async {},
                )
                .await
                .map_err(OpError::from),
        );
        assert!(matches!(
            error,
            OpError::SpaceWriteBackpressure {
                cause: BackpressureCause::QueueFull,
                ..
            }
        ));
        finish_writes(&registry, a).await;
    });
}

#[test]
fn concurrent_first_reads_cold_open_once() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        assert!(registry.bounds.open_waiters().get() >= 7);

        let readers: Vec<_> = (0..8)
            .map(|_| spawn_published(&registry, a, within(Duration::from_secs(10))).task)
            .collect();
        let mut published = Vec::new();
        for reader in readers {
            published.push(reader.await.unwrap());
        }

        assert!(published
            .iter()
            .all(|read| Arc::ptr_eq(read, &published[0])));
        assert_eq!(published[0].identity(), fixture.spaces[0]);
        assert_eq!(published[0].epoch(), 0);
        let fields = summary(&registry);
        assert_eq!(fields["cold_opens"], 1);
        assert_eq!(fields["ready"], 1);
        assert_eq!(registry.custody().opens(), 1);

        let again = registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(1)))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&again, &published[0]));
        assert!(Arc::ptr_eq(&registry.resident(a).unwrap(), &published[0]));
        assert_eq!(summary(&registry)["cold_opens"], 1);
        assert_eq!(registry.custody().opens(), 1);
    });
    let fixture = Fixture::new(3);
    run_on_shard(move || async move {
        let (a, b, c) = (fixture.key(0), fixture.key(1), fixture.key(2));
        let registry = fixture.registry(bounds(TWO_RESIDENT_SHARE, 15));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        drop(
            registry
                .published(c, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_write(&registry, a);
        hold_write(&registry, c);

        let deadline = within(long);
        let first = glommio::spawn_local({
            let registry = Arc::clone(&registry);
            async move {
                registry
                    .acquire_read(b, JobClass::Foreground, deadline, None)
                    .await
            }
            .in_current_span()
        });
        while registry.sample().eviction_skipped_busy() == 0 {
            assert!(Instant::now() < deadline, "B never examined busy victims");
            glommio::executor().yield_now().await;
        }

        let mut second =
            std::pin::pin!(registry.acquire_read(b, JobClass::Foreground, within(long), None));
        assert!(futures_lite::future::poll_once(second.as_mut())
            .await
            .is_none());
        assert_eq!(registry.open_waiters.load(Ordering::Relaxed), 1);
        finish_writes(&registry, a).await;
        let (first, _first_read) = first.await.unwrap();
        let (second, _second_read) = second.await.unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        let sample = registry.sample();
        assert_eq!(sample.cold_opens(), 3);
        assert_eq!(sample.cold_open().count, 3);
        assert_eq!(sample.reads(), 2);
        assert_eq!(sample.read_reopens(), 2);

        let (warm, _warm_read) = registry
            .acquire_read(b, JobClass::Foreground, within(long), None)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &warm));
        let sample = registry.sample();
        assert_eq!(sample.cold_opens(), 3);
        assert_eq!(sample.cold_open().count, 3);
        assert_eq!(sample.reads(), 3);
        assert_eq!(sample.read_reopens(), 2);
        finish_writes(&registry, c).await;
    });
}

/// A cold open that meets its generation still charged to a slot leaving the
/// map waits for that slot's drain and then opens the generation once; it is
/// never refused for the other slot's charge.
#[test]
fn a_cold_open_waits_for_a_leaving_slot_of_its_generation_and_opens_it_once() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let long = Duration::from_secs(10);
        let first = registry
            .published(key, JobClass::Foreground, within(long))
            .await
            .unwrap();
        // The first half of a withdrawal: the slot leaves the map while its
        // generation is still charged resident.
        let leaving = registry.slots.lock().remove(&key).unwrap();
        drop(first);

        let reopen = spawn_published(&registry, key, within(long));
        glommio::timer::sleep(Duration::from_millis(50)).await;
        assert!(
            !reopen.answered.get(),
            "an open refused or served while its generation is charged to a leaving slot"
        );

        let (ready, published) = leaving.begin_close().unwrap();
        let records = registry.idle_records(ready, &published);
        registry.withdraw(published);
        {
            let mut residency = registry.residency.lock();
            residency.leave_ring(&key);
            assert!(residency.begin_drain(records).is_ok());
        }
        registry.signal.notify();

        let reopened = reopen.task.await.expect("the open waits and then succeeds");
        assert_eq!(reopened.identity(), fixture.spaces[0]);
        assert_eq!(summary(&registry)["cold_opens"], 2);
        assert_eq!(summary(&registry)["ready"], 1);
        assert!(Arc::ptr_eq(&registry.resident(key).unwrap(), &reopened));
    });
}

#[test]
fn a_space_that_was_never_created_leaves_no_slot() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let registry = fixture.registry(bounds(GIB, 16));
        let missing = SlotKey::new(fixture.namespace, SpaceId::from([0x7F; 16])).unwrap();

        let refused = refusal(
            registry
                .acquire_read(
                    missing,
                    JobClass::Foreground,
                    within(Duration::from_secs(1)),
                    None,
                )
                .await,
        );

        assert!(
            matches!(refused, OpError::NotFound { what: "space", .. }),
            "{refused:?}"
        );
        assert!(registry.slot(missing).is_none());
        assert!(registry.resident(missing).is_none());
        assert_eq!(summary(&registry)["cold_opens"], 0);
        assert_eq!(summary(&registry)["reserved_bytes"], 0);
        let sample = registry.sample();
        assert_eq!(sample.reads(), 0);
        assert_eq!(sample.read_reopens(), 0);
        assert_eq!(sample.cold_open().count, 0);
    });
}

#[test]
fn registry_sample_includes_retired_replay_skips() {
    crate::shard::space_recovery::with_retired_replay_proof(|stores, keys, proof| {
        let source =
            SlotSource::new(stores, RedbCommittedWatermark::new()).with_reconciled_wal(proof);
        let bounds = bounds(GIB, 16);
        let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
        let registry = SpaceRegistry::<HeldWrite>::new(
            source,
            Arc::new(CustodyCache::new(Some(keys))),
            bounds,
            hooks,
        )
        .unwrap();
        assert_eq!(registry.sample().replay_retired_skipped(), 1);
    });
}

#[test]
fn memories_history_retention_reaches_records() {
    crate::shard::space_recovery::check_configured_space_grace(
        |stores, custody, key, proof, _, expected| {
            let stage = if proof.is_some() {
                "repair reopen"
            } else {
                "normal open"
            };
            let mut source = SlotSource::new(stores.clone(), RedbCommittedWatermark::new());
            if let Some(proof) = proof {
                source = source.with_reconciled_wal(proof);
            }
            let bounds = bounds(GIB, 16);
            let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
            let mut registry =
                SpaceRegistry::<HeldWrite>::new(source, Arc::new(custody), bounds, hooks).unwrap();
            registry.history_retention = expected;

            let (ready, published) = registry.open_blocking(key, None).unwrap().into_parts();
            let writer = ready.records().try_write(published.identity()).unwrap();
            let observed = writer
                .resident()
                .commit_with_records(published.placement(), std::convert::identity, |db, _txn| {
                    Ok(db.history_retention())
                })
                .unwrap();
            assert_eq!(format!("{observed:?}"), format!("{expected:?}"), "{stage}");
        },
    );
}

fn open(fixture: &Fixture, readers: usize) -> (ReadySlot, PublishedRead) {
    let custody = fixture.custody();
    open_slot(
        &fixture.source(),
        &custody,
        fixture.key(0),
        &bounds(GIB, 16),
        SpaceReadCapacity::new(readers).unwrap(),
        crate::config::MemoryConfig::default().history_retention(),
        |_| Ok(()),
    )
    .unwrap()
    .into_parts()
}

fn refused_with(read: Result<SlotRead, SlotReadError>, expected: SpaceAccessError) -> bool {
    matches!(
        read,
        Err(SlotReadError::Refused(ResidentSpaceRecordsError::Access(error))) if error == expected
    )
}

#[test]
fn read_and_write_permits_on_real_generation() {
    let fixture = Fixture::new(1);
    let identity = fixture.spaces[0];
    let (ready, published) = open(&fixture, 3);
    assert_eq!(published.identity(), identity);
    assert_eq!(published.namespace(), fixture.namespace);
    assert_eq!(published.epoch(), 0);

    let writer = ready.records().try_write(identity).unwrap();
    assert!(matches!(
        ready.records().try_write(identity),
        Err(ResidentSpaceRecordsError::Access(
            SpaceAccessError::WriterHeld
        ))
    ));

    // A held writer refuses no reader; the read lane admits three.
    let first = published.read().unwrap();
    let shared = first.clone();
    let second = published.read().unwrap();
    let third = published.read().unwrap();
    assert!(refused_with(
        published.read(),
        SpaceAccessError::ReadersAtCapacity
    ));
    let frontier = second
        .records()
        .with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
        .unwrap();
    assert_eq!(
        frontier.next_lsn().saturating_sub(1),
        published.applied_lsn().raw()
    );

    // Clones share one permit: it frees with the last of them.
    drop(first);
    assert!(refused_with(
        published.read(),
        SpaceAccessError::ReadersAtCapacity
    ));
    drop(shared);
    let fourth = published.read().unwrap();

    drop(writer);
    let writer = ready.records().try_write(identity).unwrap();
    drop((writer, second, third, fourth));
}

#[test]
fn close_waits_for_reader_and_writer() {
    let fixture = Fixture::new(1);
    let identity = fixture.spaces[0];
    let (ready, published) = open(&fixture, 4);
    let reader = published.read().unwrap();
    let writer = ready.records().try_write(identity).unwrap();
    drop(published);

    let Ok(records) = Arc::try_unwrap(ready.into_records()) else {
        panic!("the ready slot owns its records once no read is published");
    };
    let draining = records.begin_close();
    assert_eq!(draining.identity(), identity);
    let Err(draining) = draining.try_close() else {
        panic!("closed under a held reader and writer");
    };
    reader
        .records()
        .with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
        .unwrap();

    drop(reader);
    let Err(draining) = draining.try_close() else {
        panic!("closed under a held writer");
    };
    drop(writer);
    let closed = draining.try_close();
    assert!(closed.is_ok(), "closes once its reader and writer finish");

    // The closed generation's files are free: the space opens again.
    let (_, reopened) = open(&fixture, 4);
    assert_eq!(reopened.identity(), identity);
}

fn delete_request() -> brain_core::RequestId {
    brain_core::RequestId(uuid::Uuid::from_bytes([0xD1; 16]))
}

fn is_space_not_found(error: &OpError) -> bool {
    matches!(error, OpError::NotFound { what: "space", .. })
}

/// Close `generation` once nothing holds it, as a durable delete does.
fn closed(mut generation: RetiringGeneration) -> RetiredGeneration {
    for _ in 0..100 {
        match generation.try_close() {
            RetiringClose::Closed(retired) => return retired,
            RetiringClose::Held(held) => generation = held,
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("a retiring generation nothing holds did not close");
}

#[test]
fn retire_drains_a_held_reader_before_close_and_releases_the_charge() {
    let fixture = Fixture::new(2);
    run_on_shard(move || async move {
        let (a, b) = (fixture.key(0), fixture.key(1));
        let registry = fixture.registry(bounds(GIB, 16));
        let published = registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(10)))
            .await
            .unwrap();
        drop(
            registry
                .published(b, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        let reserved_by_two = summary(&registry)["reserved_bytes"].as_u64().unwrap();
        let reader = published.read().unwrap();
        let slot = registry.slot(a).unwrap();

        let retirement = registry.begin_retire(&slot, delete_request()).unwrap();
        assert_eq!(retirement.identity(), fixture.spaces[0]);
        assert_eq!(retirement.request_id(), delete_request());
        assert!(registry.is_retiring(a));
        assert!(!registry.is_retiring(b));
        assert!(registry.begin_retire(&slot, delete_request()).is_none());
        assert!(registry.resident(a).is_none());
        let refused = refusal(
            registry
                .published(a, JobClass::Foreground, within(Duration::from_secs(1)))
                .await,
        );
        assert!(is_space_not_found(&refused), "{refused:?}");
        let fields = summary(&registry);
        assert_eq!(fields["retiring"], 1);
        assert_eq!(fields["ready"], 1);

        // The reader admitted before the delete still reads its generation.
        drop(published);
        let generation = registry.drain_retired(&slot).unwrap();
        assert_eq!(generation.retirement(), retirement);
        assert_eq!(
            generation.custody().namespace(),
            fixture.spaces[0].namespace()
        );
        assert!(registry.drain_retired(&slot).is_none());
        assert!(
            !registry.abort_retire(&slot),
            "a durable delete cannot abort"
        );
        let RetiringClose::Held(generation) = generation.try_close() else {
            panic!("a retiring generation closed under a held reader");
        };
        reader
            .records()
            .with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
            .unwrap();
        drop(reader);
        let retired = closed(generation);
        assert_eq!(retired.retirement(), retirement);
        assert_eq!(retired.custody().namespace(), fixture.spaces[0].namespace());
        assert!(
            registry.is_retiring(a),
            "the slot stays until it is removed"
        );

        registry.remove_retired(a, &slot, retired).unwrap();
        assert!(registry.slot(a).is_none());
        assert!(!registry.is_retiring(a));
        assert!(
            matches!(slot.begin_open(), OpenTurn::Retiring(_)),
            "a caller still holding the removed slot is refused"
        );
        let fields = summary(&registry);
        assert_eq!(fields["retiring"], 0);
        assert_eq!(fields["retirements"], 1);
        assert_eq!(fields["evictions"], 0);
        let reserved_by_one = fields["reserved_bytes"].as_u64().unwrap();
        assert!(
            reserved_by_one < reserved_by_two,
            "{reserved_by_one} >= {reserved_by_two}"
        );
        assert_eq!(registry.slot(b).unwrap().phase(), SlotPhase::Ready);
    });
}

#[test]
fn retire_keeps_the_slot_from_eviction() {
    let fixture = Fixture::new(3);
    run_on_shard(move || async move {
        let (a, b, c) = (fixture.key(0), fixture.key(1), fixture.key(2));
        let registry = fixture.registry(bounds(TWO_RESIDENT_SHARE, 15));
        assert_eq!(registry.bounds.max_resident().get(), 2);
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(a, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        drop(
            registry
                .published(c, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        let slot = registry.slot(a).unwrap();
        registry.begin_retire(&slot, delete_request()).unwrap();
        drop(slot);

        // B needs room: only C is evictable.
        let published_b = registry
            .published(b, JobClass::Foreground, within(long))
            .await
            .unwrap();
        assert_eq!(published_b.identity(), fixture.spaces[1]);
        assert!(registry.slot(c).is_none(), "C was evicted");
        assert_eq!(registry.slot(a).unwrap().phase(), SlotPhase::Retiring);
        assert_eq!(summary(&registry)["evictions"], 1);

        // With A retiring and B in use, nothing is evictable.
        let refused = refusal(
            registry
                .published(c, JobClass::Foreground, within(Duration::from_millis(60)))
                .await,
        );
        assert!(is_residency_full(&refused), "{refused:?}");
        assert_eq!(registry.slot(a).unwrap().phase(), SlotPhase::Retiring);
    });
}

#[test]
fn retire_abort_republishes_the_same_read() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let published = registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(10)))
            .await
            .unwrap();
        let slot = registry.slot(a).unwrap();
        assert!(
            !registry.abort_retire(&slot),
            "a ready slot has nothing to abort"
        );

        registry.begin_retire(&slot, delete_request()).unwrap();
        assert!(registry.abort_retire(&slot));
        assert!(!registry.is_retiring(a));
        let again = registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(1)))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&again, &published));
        let fields = summary(&registry);
        assert_eq!(fields["retire_aborts"], 1);
        assert_eq!(fields["retirements"], 0);
        assert_eq!(fields["cold_opens"], 1);
        drop(again.read().unwrap());
    });
}

#[test]
fn retire_staged_then_faulted_refuses_until_restart() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        drop(
            registry
                .published(a, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        let slot = registry.slot(a).unwrap();
        let retirement = registry.begin_retire(&slot, delete_request()).unwrap();

        registry.fault_slot(
            a,
            &slot,
            SlotFault::new(retirement.identity(), delete_request(), None),
        );
        assert_eq!(slot.phase(), SlotPhase::Faulted);
        assert!(!registry.is_retiring(a));
        assert!(registry.drain_retired(&slot).is_none());
        let refused = refusal(
            registry
                .published(a, JobClass::Foreground, within(Duration::from_secs(1)))
                .await,
        );
        assert!(!is_space_not_found(&refused), "{refused:?}");
        assert_eq!(summary(&registry)["slot_faults"], 1);
    });
}

#[test]
fn retire_fault_after_close_releases_the_charge() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let a = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        drop(
            registry
                .published(a, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        let slot = registry.slot(a).unwrap();
        let retirement = registry.begin_retire(&slot, delete_request()).unwrap();
        let retired = closed(registry.drain_retired(&slot).unwrap());

        registry.fault_retired(
            a,
            &slot,
            retired,
            SlotFault::new(retirement.identity(), delete_request(), None),
        );
        assert_eq!(slot.phase(), SlotPhase::Faulted);
        let fields = summary(&registry);
        assert_eq!(fields["reserved_bytes"], 0);
        assert_eq!(fields["slot_faults"], 1);
        assert_eq!(fields["retirements"], 0);
        assert!(registry
            .published(a, JobClass::Foreground, within(Duration::from_secs(1)))
            .await
            .is_err());
    });
}

#[test]
fn unlogged_retiring_reverts() {
    let fixture = Fixture::new(2);
    let (target, sibling) = (fixture.spaces[0], fixture.spaces[1]);
    let control = fixture.stores.get(fixture.namespace).unwrap();
    let placements = || {
        let paths = fixture.stores.catalog().lookup(fixture.namespace).unwrap();
        let placements = SpacePlacements::new(control.db(), paths.uuid(), PENDING_LIMIT).unwrap();
        (
            placements.lookup(target.space()).unwrap().unwrap(),
            placements.lookup(sibling.space()).unwrap().unwrap(),
        )
    };
    let (active, sibling_before) = placements();
    brain_metadata::begin_space_retirement(
        control.db(),
        target,
        fixture.namespace,
        *delete_request().0.as_bytes(),
    )
    .unwrap();
    assert!(matches!(
        placements().0.state(),
        brain_metadata::PlacementState::Retiring { .. }
    ));

    let (_ready, published) = open(&fixture, 1);

    assert_eq!(published.identity(), target);
    assert_eq!(placements(), (active, sibling_before));
}

#[derive(Debug, PartialEq, Eq)]
enum GenerationEvent {
    Admitted(SpaceIdentity),
    Withdrawn(SpaceIdentity),
}

struct RecordedAdmission {
    key: SlotKey,
    identity: ResidentIdentity<HeldWrite>,
    was_ready: bool,
}

#[derive(Default)]
struct RecordedHooks {
    events: Mutex<Vec<GenerationEvent>>,
    admission: Mutex<Option<RecordedAdmission>>,
}

impl GenerationHooks<HeldWrite> for RecordedHooks {
    fn admitted(&self, key: SlotKey, identity: ResidentIdentity<HeldWrite>) {
        let was_ready = identity.slot.upgrade().is_some_and(|slot| {
            slot.with_ready(|ready| ready.records().identity()) == Some(identity.space())
        });
        self.events
            .lock()
            .push(GenerationEvent::Admitted(identity.space()));
        *self.admission.lock() = Some(RecordedAdmission {
            key,
            identity,
            was_ready,
        });
    }

    fn withdrawn(&self, identity: SpaceIdentity) {
        self.events
            .lock()
            .push(GenerationEvent::Withdrawn(identity));
    }
}

#[test]
fn stats_admission_token_runs_on_current_lane_without_foreground_write() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let hooks = Arc::new(RecordedHooks::default());
        let registry = fixture.registry_with_hooks(bounds(GIB, 16), hooks.clone());
        drop(
            registry
                .published(key, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        let admission = hooks.admission.lock().take().unwrap();
        assert_eq!(admission.key, key);
        assert!(admission.was_ready, "admission preceded publication");
        let (sent, received) = flume::bounded(1);
        registry
            .continue_resident(
                admission.key,
                &admission.identity,
                HeldWrite,
                move |running, _| {
                    assert!(Arc::ptr_eq(&slot, &running));
                    assert!(!running.lane().is_idle());
                    sent.try_send(()).unwrap();
                    async {}
                },
            )
            .await
            .unwrap();
        glommio::timer::timeout(Duration::from_secs(2), async {
            received.recv_async().await.unwrap();
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(registry.sample().cold_opens(), 1);
    });
}

#[test]
fn stats_admission_token_stale_after_reopen_is_refused() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let hooks = Arc::new(RecordedHooks::default());
        let registry = fixture.registry_with_hooks(bounds(GIB, 16), hooks.clone());
        let deadline = within(Duration::from_secs(10));
        let original = registry
            .published(key, JobClass::Foreground, deadline)
            .await
            .unwrap();
        let admission = hooks.admission.lock().take().unwrap();
        let token = admission.identity;
        assert_eq!(admission.key, key);
        assert_eq!(token.space(), original.identity());
        drop(original);

        assert!(registry.evict_one());
        assert!(token.slot.upgrade().is_none());
        let reopened = registry
            .published(key, JobClass::Foreground, deadline)
            .await
            .unwrap();
        assert_eq!(token.space(), reopened.identity());

        let result = registry
            .continue_resident(admission.key, &token, HeldWrite, |_, _| async {
                panic!("stale admission token entered the replacement lane")
            })
            .await;
        assert!(matches!(result, Err(ContinuationRefusal::Stale)));
        assert!(registry.slot(key).unwrap().lane().is_idle());
        assert_eq!(registry.sample().cold_opens(), 2);
    });
}

#[test]
fn stats_generation_hooks_continuation_refuses_stale() {
    let fixture = Fixture::new(2);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let deadline = within(Duration::from_secs(10));
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        let identity = SpaceRegistry::resident_identity(&slot).unwrap();
        async fn assert_stale(
            registry: &Arc<SpaceRegistry<HeldWrite>>,
            key: SlotKey,
            identity: &ResidentIdentity<HeldWrite>,
        ) {
            let opens = registry.sample().cold_opens();
            let result = registry
                .continue_resident(key, identity, HeldWrite, |_, _| async {
                    panic!("stale continuation ran")
                })
                .await;
            assert!(matches!(result, Err(ContinuationRefusal::Stale)));
            assert_eq!(registry.sample().cold_opens(), opens);
        }

        registry.begin_retire(&slot, delete_request()).unwrap();
        assert_stale(&registry, key, &identity).await;
        assert!(registry.abort_retire(&slot));
        drop(slot);
        assert!(registry.evict_one());
        assert_stale(&registry, key, &identity).await;

        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        assert_stale(&registry, key, &identity).await;
        let replacement = registry.slot(key).unwrap();
        let mut wrong_space = SpaceRegistry::resident_identity(&replacement).unwrap();
        wrong_space.space = fixture.spaces[1];
        assert!(matches!(
            registry
                .continue_resident(key, &wrong_space, HeldWrite, |_, _| async {
                    panic!("wrong physical generation ran")
                })
                .await,
            Err(ContinuationRefusal::Stale)
        ));
        assert_eq!(registry.sample().cold_opens(), 2);
    });
}

/// The registry's count of background refusals with `cause`.
fn background_refusals(registry: &SpaceRegistry<HeldWrite>, cause: BackpressureCause) -> u64 {
    registry
        .metrics
        .backpressure_count(JobClass::Background, cause)
}

#[test]
fn a_continuation_waits_for_the_held_background_seat_and_runs() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(key, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        let identity = SpaceRegistry::resident_identity(&slot).unwrap();
        drop(slot);
        let (release, gate) = flume::bounded::<()>(1);
        let _held = registry
            .submit(
                key,
                HeldWrite,
                JobClass::Background,
                within(long),
                move |_slot, _job: HeldWrite| {
                    let gate = gate.clone();
                    async move { gate.recv_async().await.unwrap() }
                },
            )
            .await
            .unwrap();

        let (ran, observed) = flume::bounded(1);
        let answered = Rc::new(Cell::new(false));
        let continuation = glommio::spawn_local({
            let registry = Arc::clone(&registry);
            let answered = Rc::clone(&answered);
            async move {
                let result = registry
                    .continue_resident(key, &identity, HeldWrite, move |_slot, _job: HeldWrite| {
                        let ran = ran.clone();
                        async move { ran.send_async(()).await.unwrap() }
                    })
                    .await;
                answered.set(true);
                result
            }
        });
        glommio::timer::sleep(Duration::from_millis(50)).await;
        assert!(
            !answered.get(),
            "the continuation was answered while the seat was held"
        );
        assert!(
            observed.is_empty(),
            "the continuation ran while the seat was held"
        );

        release.send_async(()).await.unwrap();
        continuation.await.unwrap();
        observed.recv_async().await.unwrap();
        assert_eq!(
            background_refusals(&registry, BackpressureCause::QueueFull),
            0
        );
    });
}

#[test]
fn a_continuation_is_refused_queue_full_when_the_seat_stays_held_past_the_lane_limit() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        drop(
            registry
                .published(key, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        let identity = SpaceRegistry::resident_identity(&slot).unwrap();
        hold_background(&registry, key, within(Duration::from_secs(10)));
        let started = Instant::now();
        let refusal = registry
            .continue_resident(key, &identity, HeldWrite, |_, _| async {
                panic!("refused continuation ran")
            })
            .await
            .unwrap_err();
        assert!(matches!(
            refusal,
            ContinuationRefusal::Backpressure(error) if error.cause() == BackpressureCause::QueueFull
        ));
        assert!(started.elapsed() >= registry.bounds().service_deadline());
        assert_eq!(
            background_refusals(&registry, BackpressureCause::QueueFull),
            1
        );
        assert_eq!(
            registry
                .metrics
                .backpressure_count(JobClass::Foreground, BackpressureCause::QueueFull),
            0
        );
        assert_eq!(slot.lane().load().queued, 1);
        drop(slot);
        finish_writes(&registry, key).await;
    });
}

#[test]
fn a_continuation_in_line_leaves_it_stale_once_its_generation_is_withdrawn() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let deadline = within(Duration::from_secs(10));
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        let identity = SpaceRegistry::resident_identity(&slot).unwrap();
        hold_background(&registry, key, deadline);
        let mut continuation = Box::pin(registry.continue_resident(
            key,
            &identity,
            HeldWrite,
            |_, _| async { panic!("a continuation ran on a withdrawn generation") },
        ));
        assert!(
            futures_lite::future::poll_once(&mut continuation)
                .await
                .is_none(),
            "the continuation waits in line while the seat is held"
        );
        let Ok(SeatRequest::Queued(mut behind)) = slot.lane().request_background_seat() else {
            panic!("a later caller lines up behind the continuation");
        };

        registry.fault_slot(
            key,
            &slot,
            SlotFault::new(identity.space(), delete_request(), None),
        );
        assert!(
            matches!(
                futures_lite::future::poll_once(&mut continuation).await,
                Some(Err(ContinuationRefusal::Stale))
            ),
            "the continuation leaves the line as soon as its generation is withdrawn"
        );
        assert!(
            behind.try_take().is_none(),
            "the running job still holds the seat"
        );
        run_writes(&registry, key).await;
        assert!(
            behind.try_take().is_some(),
            "the freed seat skips the continuation that left"
        );
        assert_eq!(
            background_refusals(&registry, BackpressureCause::QueueFull),
            0
        );
    });
}

#[test]
fn background_jobs_waiting_for_the_seat_are_admitted_in_arrival_order() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 16));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(key, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_background(&registry, key, within(long));
        let admitted = Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut waiters = Vec::new();
        for id in 0..4 {
            let registry = Arc::clone(&registry);
            let admitted = Rc::clone(&admitted);
            waiters.push(glommio::spawn_local(async move {
                registry
                    .submit(
                        key,
                        HeldWrite,
                        JobClass::Background,
                        within(long),
                        |_slot, _job: HeldWrite| async {},
                    )
                    .await
                    .unwrap();
                admitted.borrow_mut().push(id);
            }));
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            admitted.borrow().is_empty(),
            "every job waits while the seat is held"
        );

        run_writes(&registry, key).await;
        for waiter in waiters {
            waiter.await;
        }
        assert_eq!(
            *admitted.borrow(),
            vec![0, 1, 2, 3],
            "the seat serves waiting jobs in the order they arrived"
        );
        assert_eq!(
            background_refusals(&registry, BackpressureCause::QueueFull),
            0
        );
        while !registry.slot(key).unwrap().lane().is_idle() {
            glommio::timer::sleep(Duration::from_millis(1)).await;
        }
    });
}

#[test]
fn stats_generation_hooks_withdraw_by_identity() {
    let fixture = Fixture::new(1);
    let old = fixture.spaces[0];
    let new = SpaceIdentity::new(
        old.namespace(),
        old.space(),
        uuid::Uuid::from_bytes([0xAB; 16]),
    )
    .unwrap();
    let slots = StatsRebuildSlots::new(NonZeroUsize::new(2).unwrap());
    for space in [old, new] {
        slots.admitted(
            fixture.key(0),
            ResidentIdentity::<HeldWrite> {
                space,
                slot: Weak::new(),
            },
        );
    }
    let attempt = slots.attempt(new).unwrap();
    assert!(attempt > slots.attempt(old).unwrap());
    <StatsRebuildSlots as GenerationHooks<HeldWrite>>::withdrawn(&slots, old);
    assert_eq!(slots.len(), 1);
    assert_eq!(slots.attempt(old), None);
    assert_eq!(slots.attempt(new), Some(attempt));
}

#[test]
fn stats_generation_hooks_close_withdraws_each_once() {
    use GenerationEvent::{Admitted, Withdrawn};

    let fixture = Fixture::new(4);
    run_on_shard(move || async move {
        let hooks = Arc::new(RecordedHooks::default());
        let registry = fixture.registry_with_hooks(bounds(GIB, 16), hooks.clone());
        let deadline = within(Duration::from_secs(10));
        let key = fixture.key(0);
        let a = fixture.spaces[0];
        let b = fixture.spaces[1];
        let c = fixture.spaces[2];
        let d = fixture.spaces[3];

        let missing = SlotKey::new(key.namespace(), SpaceId::from([0xFF; 16])).unwrap();
        assert!(is_space_not_found(&refusal(
            registry
                .published(missing, JobClass::Foreground, deadline)
                .await
        )));
        assert!(hooks.events.lock().is_empty());

        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        assert!(registry.evict_one());
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        assert!(registry.withdraw_for_reopen(key, &slot));
        drop(slot);
        drop(
            registry
                .published(key, JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let slot = registry.slot(key).unwrap();
        registry.begin_retire(&slot, delete_request()).unwrap();
        let draining = registry.drain_retired(&slot).unwrap();

        drop(
            registry
                .published(fixture.key(1), JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let staged = registry.slot(fixture.key(1)).unwrap();
        registry.begin_retire(&staged, delete_request()).unwrap();

        drop(
            registry
                .published(fixture.key(2), JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        let faulted = registry.slot(fixture.key(2)).unwrap();
        registry.fault_slot(
            fixture.key(2),
            &faulted,
            SlotFault::new(c, delete_request(), None),
        );

        drop(
            registry
                .published(fixture.key(3), JobClass::Foreground, deadline)
                .await
                .unwrap(),
        );
        registry.close().await;
        registry.close().await;
        let events = hooks.events.lock();
        assert_eq!(
            &events[..10],
            &[
                Admitted(a),
                Withdrawn(a),
                Admitted(a),
                Withdrawn(a),
                Admitted(a),
                Withdrawn(a),
                Admitted(b),
                Admitted(c),
                Withdrawn(c),
                Admitted(d)
            ]
        );
        assert_eq!(events.len(), 12);
        assert!(events[10..].contains(&Withdrawn(b)));
        assert!(events[10..].contains(&Withdrawn(d)));
        drop(draining);
    });
}

#[test]
fn stats_generation_hooks_slots_bound_by_residency() {
    for spaces in [3, 6] {
        let fixture = Fixture::new(spaces);
        run_on_shard(move || async move {
            let bounds = bounds(TWO_RESIDENT_SHARE, 16);
            let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
            let registry = fixture.registry_with_hooks(bounds, hooks.clone());
            for index in 0..usize::from(spaces) {
                drop(
                    registry
                        .published(
                            fixture.key(index),
                            JobClass::Foreground,
                            within(Duration::from_secs(10)),
                        )
                        .await
                        .unwrap(),
                );
                assert_eq!(hooks.len(), (index + 1).min(2));
            }
            registry.close().await;
            assert_eq!(hooks.len(), 0);
        });
    }
}

#[cfg(feature = "wal-crash-test-hooks")]
fn move_reopen_records(fixture: &Fixture) -> std::path::PathBuf {
    let catalog = fixture.stores.catalog();
    let paths = catalog.lookup(fixture.namespace).unwrap();
    let records =
        brain_storage::SpaceGenerationPaths::new(catalog.shard_root(), &paths, fixture.spaces[0])
            .unwrap()
            .records()
            .to_path_buf();
    std::fs::rename(&records, records.with_extension("held")).unwrap();
    records
}

#[cfg(feature = "wal-crash-test-hooks")]
#[test]
fn a_reopen_marker_waits_for_a_busy_lane() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 15));
        let long = Duration::from_secs(10);
        drop(
            registry
                .published(key, JobClass::Foreground, within(long))
                .await
                .unwrap(),
        );
        hold_write(&registry, key);
        let records = move_reopen_records(&fixture);

        let mut call = Box::pin(registry.published(key, JobClass::Foreground, within(long)));
        assert!(
            futures_lite::future::poll_once(&mut call).await.is_none(),
            "a marked generation on a busy lane was served stale"
        );
        finish_writes(&registry, key).await;
        assert!(call.await.is_err());
        assert!(!records.exists());
    });
}

#[cfg(feature = "wal-crash-test-hooks")]
#[test]
fn a_reopen_marker_on_a_lane_busy_past_the_deadline_is_refused() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let key = fixture.key(0);
        let registry = fixture.registry(bounds(GIB, 15));
        drop(
            registry
                .published(key, JobClass::Foreground, within(Duration::from_secs(10)))
                .await
                .unwrap(),
        );
        hold_write(&registry, key);
        move_reopen_records(&fixture);

        let error = futures_lite::future::or(
            async {
                refusal(
                    registry
                        .published(key, JobClass::Foreground, within(Duration::from_millis(1)))
                        .await,
                )
            },
            async {
                glommio::timer::sleep(Duration::from_secs(2)).await;
                panic!("busy-lane reopen failed to return its deadline refusal within 2 s");
            },
        )
        .await;
        assert!(matches!(error, OpError::NamespaceStorageUnavailable { .. }));
        finish_writes(&registry, key).await;
    });
}

/// Open the target of [`crate::shard::space_recovery::with_booted_sibling_spaces`]
/// (records at LSN 2) with the shard frontier `watermark` describes.
fn open_target_with(watermark: impl FnOnce() -> RedbCommittedWatermark) -> Result<(), String> {
    let mut outcome = None;
    crate::shard::space_recovery::with_booted_sibling_spaces(|stores, custody, key, proof| {
        let source = SlotSource::new(stores.clone(), watermark()).with_reconciled_wal(proof);
        let bounds = bounds(GIB, 16);
        let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
        let registry =
            SpaceRegistry::<HeldWrite>::new(source, Arc::new(custody), bounds, hooks).unwrap();
        outcome = Some(match registry.open_blocking(key, None) {
            Ok(_) => Ok(()),
            Err(OpenFailure::RepairFault(detail)) => Err(detail),
            Err(other) => panic!("unexpected open failure: {other:?}"),
        });
    });
    outcome.unwrap()
}

/// One WAL append of two records reserves one range; the lane commits each
/// record's LSN as it publishes it. Once both are committed, a cold open of
/// the space must not see its records ahead of the shard's WAL.
#[test]
fn cold_open_after_a_group_append_committed_record_by_record() {
    let opened = open_target_with(|| {
        let watermark = RedbCommittedWatermark::sealed_through(0);
        watermark.reserve(1, 2);
        watermark.commit(1, 1);
        watermark.commit(2, 2);
        watermark
    });
    assert_eq!(opened, Ok(()));
}

/// Another space's write logged below this space's records is still being
/// applied. The space's records are durable in the WAL, so its cold open
/// must serve rather than latch a repair fault.
#[test]
fn cold_open_while_a_sibling_write_below_is_still_applying() {
    let opened = open_target_with(|| {
        let watermark = RedbCommittedWatermark::sealed_through(0);
        watermark.reserve(1, 1);
        watermark.reserve(2, 2);
        watermark.commit(2, 2);
        watermark
    });
    assert_eq!(opened, Ok(()));
}

/// Records ahead of every LSN this shard has logged were never written
/// through the WAL: the open still refuses them.
#[test]
fn cold_open_refuses_records_ahead_of_everything_logged() {
    let opened = open_target_with(|| {
        let watermark = RedbCommittedWatermark::sealed_through(0);
        watermark.reserve(1, 1);
        watermark.commit(1, 1);
        watermark
    });
    assert!(
        matches!(&opened, Err(detail) if detail.contains("source LSN 2 exceeds reconciled WAL LSN 1")),
        "{opened:?}"
    );
}

/// A space whose repair check failed is answered from its fault record: it
/// holds no slot, its next request does not run the check again, and every
/// caller gets the same non-retryable refusal.
#[test]
fn a_repair_faulted_space_is_answered_from_its_record_without_a_slot() {
    let fixture = Fixture::new(1);
    run_on_shard(move || async move {
        let registry = fixture.registry(bounds(GIB, 16));
        let key = SlotKey::new(
            fixture.namespace,
            SpaceId(uuid::Uuid::from_u128(0xfa17_0001)),
        )
        .unwrap();
        let SlotTurn { turn, .. } = registry.turn(key).unwrap();
        let OpenTurn::Open(ticket) = turn else {
            panic!("a new space starts cold");
        };
        ticket.repair_fault("records ahead of the WAL".into());
        registry.remember_fault(key, "records ahead of the WAL");
        assert!(registry.slot(key).is_none(), "the record replaces the slot");
        for _ in 0..3 {
            match registry.turn(key) {
                Err(AdmissionRefusal::Refused(OpError::SpaceRepairFaulted { detail })) => {
                    assert_eq!(detail, "records ahead of the WAL");
                }
                Err(other) => panic!("unexpected refusal {other:?}"),
                Ok(_) => panic!("a repair-faulted space must not open again"),
            }
        }
        assert!(registry.slot(key).is_none(), "no slot is created for it");
        assert_eq!(registry.census().faulted(), 1);
    });
}

/// Fault records are bounded: past the limit the oldest is forgotten and
/// that space runs the check again on its next request.
#[test]
fn fault_records_keep_the_newest_within_their_limit() {
    let mut records = super::FaultRecords::default();
    let key = |index: usize| {
        SlotKey::new(
            NamespaceId(1),
            SpaceId(uuid::Uuid::from_u128(0xfa17_0000 + index as u128)),
        )
        .unwrap()
    };
    for index in 0..=super::FaultRecords::LIMIT {
        records.insert(key(index), "fault");
    }
    assert_eq!(records.len(), super::FaultRecords::LIMIT);
    assert!(records.detail(&key(0)).is_none());
    assert!(records.detail(&key(super::FaultRecords::LIMIT)).is_some());
}
