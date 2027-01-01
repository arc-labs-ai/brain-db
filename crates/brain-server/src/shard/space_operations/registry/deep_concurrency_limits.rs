//! Registry admission limits read back at the edge of each limit.
//!
//! Each test opens real published generations through generation custody and
//! drives the registry the way a shard does. The file proves:
//!
//! - **event_cursors**: event page leases stop at the space read capacity, a
//!   parked cursor returns its read permit when its idle lease ends, and
//!   parked cursors must leave ordinary reads admitted;
//! - **read_capacity**: a generation admits exactly its read capacity of
//!   concurrent readers and answers the next one busy with a retry hint;
//! - **write_budget**: foreground writes whose bytes sum to the budget are
//!   admitted, one byte more is refused `QueueFull` with a bounded retry hint,
//!   counted under the foreground class, and holds no bytes;
//! - **retire_race**: a read during each phase of a retirement is answered
//!   space-not-found, and a read refused because its generation drains must
//!   be answered busy.
//!
//! Run alone: `cargo test -p brain-server --lib -- deep_concurrency_limits`.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::bounds::{resolve, MachineBounds, Overrides, Probe};
use brain_core::nodes::{EventDistinctKey, EventId};
use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{
    MetadataDb, SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
    StagedSpaceRegistration,
};
use brain_ops::{BackpressureCause, ErrorCode, OpError, RedbCommittedWatermark, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::QueryDeadline;
use brain_storage::{ShardPaths, SpaceIdentity};

use super::super::custody::CustodyCache;
use super::super::stats_rebuild::StatsRebuildSlots;
use super::*;
use crate::network::auth::AuthStore;
use crate::shard::keys::KeystoreKeySources;

const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();
const PENDING_LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
const NAMESPACE: &str = "deep_limits_fixture";
const GIB: u64 = 1024 * 1024 * 1024;
/// Requests in flight per shard; the read capacity is this plus the space's
/// four background readers.
const REQUESTS_IN_FLIGHT: usize = 1;
const LONG: Duration = Duration::from_secs(10);

/// One namespace with published spaces, each with a live generation.
struct Fixture {
    root: tempfile::TempDir,
    stores: NamespaceStores,
    keys: Arc<KeystoreKeySources>,
    namespace: NamespaceId,
    spaces: Vec<SpaceIdentity>,
}

impl Fixture {
    fn new(spaces: u8) -> Self {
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
        txn.commit().unwrap();
        let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
        let spaces = Self::provision(&stores, &keys, namespace, spaces);
        Self {
            root,
            stores,
            keys,
            namespace,
            spaces,
        }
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

    fn registry(&self, bounds: RegistryBounds) -> Arc<SpaceRegistry<SizedWrite>> {
        let hooks = Arc::new(StatsRebuildSlots::new(bounds.max_resident()));
        Arc::new(
            SpaceRegistry::new(
                SlotSource::new(self.stores.clone(), RedbCommittedWatermark::new()),
                Arc::new(CustodyCache::new(Some(Arc::clone(&self.keys)))),
                bounds,
                hooks,
            )
            .unwrap(),
        )
    }
}

/// A lane job standing for one admitted write of `.0` bytes: it holds its
/// reservation until the lane is driven.
struct SizedWrite(u64);

impl LaneWork for SizedWrite {
    fn refuse(self, _refusal: OpError) {}

    fn admission_bytes(&self) -> u64 {
        self.0
    }

    fn foreground_order(&self) -> ForegroundOrder {
        ForegroundOrder::AdmissionOrder
    }
}

fn bounds() -> RegistryBounds {
    let machine = MachineBounds {
        space_records_cache_share_bytes: GIB,
        ..resolve(&Probe::unconfigured(), &Overrides::default())
    };
    RegistryBounds::for_shard(&machine, REQUESTS_IN_FLIGHT)
        .with_service_deadline(Duration::from_secs(2))
}

fn run_on_shard<F: std::future::Future<Output = ()> + 'static>(
    make: impl FnOnce() -> F + Send + 'static,
) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(30), async move {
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

fn is_busy(error: &OpError) -> bool {
    matches!(
        error,
        OpError::SpaceWriteBackpressure {
            cause: BackpressureCause::Busy,
            ..
        }
    ) && error.error_code() == ErrorCode::Overloaded
        && error.retry_after_ms() == Some(1000)
}

fn is_space_not_found(error: &OpError) -> bool {
    matches!(error, OpError::NotFound { what: "space", .. })
}

fn query_deadline() -> QueryDeadline {
    QueryDeadline::new(within(LONG), Arc::new(AtomicBool::new(false)))
}

/// Ordinary foreground reads of `key` the registry admits right now, held
/// until the caller drops them; stops at the first refusal and returns it.
async fn reads_until_refused(
    registry: &Arc<SpaceRegistry<SizedWrite>>,
    key: SlotKey,
    most: usize,
) -> (Vec<SlotRead>, Option<OpError>) {
    let mut held = Vec::new();
    for _ in 0..most {
        match registry
            .acquire_read(key, JobClass::Foreground, within(LONG), None)
            .await
        {
            Ok((_published, read)) => held.push(read),
            Err(error) => return (held, Some(error)),
        }
    }
    (held, None)
}

mod event_cursors {
    use super::*;

    /// A RECALL caller of `key`'s space and the live credential its cursor
    /// binds to.
    struct Credential {
        store: Arc<AuthStore>,
        key_hash: [u8; 32],
        caller: RequestCaller,
    }

    impl Credential {
        fn new(fixture: &Fixture, key: SlotKey) -> Self {
            let store =
                Arc::new(AuthStore::open(fixture.root.path().join("api_keys.redb")).unwrap());
            let space = *key.space().0.as_bytes();
            let minted = store
                .mint(
                    [0; 16],
                    [3; 16],
                    NAMESPACE.into(),
                    space,
                    brain_metadata::api_keys::bits::RECALL,
                    Vec::new(),
                    1,
                )
                .unwrap();
            let caller = RequestCaller::from_scope(
                key.space(),
                [0; 16],
                [3; 16],
                NAMESPACE.into(),
                brain_metadata::api_keys::bits::RECALL,
            );
            Self {
                store,
                key_hash: minted.key_hash,
                caller,
            }
        }

        fn binding(&self, key: SlotKey, operation: u8) -> EventCursorBinding {
            EventCursorBinding::new(
                key,
                &self.caller,
                Arc::clone(&self.store),
                self.key_hash,
                [operation; 32],
            )
            .unwrap()
        }
    }

    /// Open one event page, run it, and park it behind a cursor. `Err` when
    /// the registry refused to open the page.
    async fn park_one(
        registry: &Arc<SpaceRegistry<SizedWrite>>,
        credential: &Credential,
        key: SlotKey,
        page: u8,
    ) -> Result<EventCursor, OpError> {
        let lease = registry
            .begin_event_page(
                credential.binding(key, page),
                within(LONG),
                &query_deadline(),
            )
            .await?;
        let (executed, ()) = lease.with_view(&query_deadline(), |_view| Ok(())).unwrap();
        let cursor = registry
            .release_event_page(
                executed,
                Some(EventDistinctKey::EventId(EventId::from_bytes([page; 16]))),
            )
            .unwrap()
            .expect("a page with a next position parks behind a cursor");
        Ok(cursor)
    }

    /// Park pages until the registry refuses the next, at most `most`.
    async fn park_until_refused(
        registry: &Arc<SpaceRegistry<SizedWrite>>,
        credential: &Credential,
        key: SlotKey,
        most: usize,
    ) -> (Vec<EventCursor>, Option<OpError>) {
        let mut parked = Vec::new();
        for page in 0..most {
            match park_one(registry, credential, key, page as u8 + 1).await {
                Ok(cursor) => parked.push(cursor),
                Err(error) => return (parked, Some(error)),
            }
        }
        (parked, None)
    }

    #[test]
    fn event_page_leases_stop_below_the_read_capacity() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry = fixture.registry(bounds());
            let capacity = registry.read_capacity.get();
            assert_eq!(capacity, REQUESTS_IN_FLIGHT + 4);
            let credential = Credential::new(&fixture, key);

            let (parked, refused) =
                park_until_refused(&registry, &credential, key, capacity + 1).await;
            assert_eq!(
                parked.len(),
                capacity - 1,
                "every lease below the cap parks: {refused:?}"
            );
            let refused = refused.expect("the lease past the cap is refused");
            assert_eq!(refused.error_code(), ErrorCode::Overloaded, "{refused:?}");
            assert!(refused.retry_after_ms().is_some(), "{refused:?}");
        });
    }

    #[test]
    fn an_expired_parked_cursor_returns_its_read_permit() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let idle = Duration::from_millis(50);
            let registry = fixture.registry(bounds().with_event_cursor_idle(idle));
            let capacity = registry.read_capacity.get();
            let credential = Credential::new(&fixture, key);
            let (mut parked, _) = park_until_refused(&registry, &credential, key, capacity).await;
            assert_eq!(parked.len(), capacity - 1);

            glommio::timer::sleep(idle * 4).await;
            let started = Instant::now();
            let (held, refused) = loop {
                let (held, refused) = reads_until_refused(&registry, key, capacity + 1).await;
                if held.len() == capacity || started.elapsed() > Duration::from_secs(5) {
                    break (held, refused);
                }
                drop(held);
                glommio::timer::sleep(idle).await;
            };
            assert_eq!(
                held.len(),
                capacity,
                "every permit a parked page held is free once its lease ends: {refused:?}"
            );
            assert!(refused.is_some_and(|error| is_busy(&error)));
            drop(held);
            let stale = refusal(
                registry
                    .resume_event_page(
                        &parked.remove(0).into_bytes(),
                        credential.binding(key, 1),
                        &query_deadline(),
                    )
                    .await,
            );
            assert_eq!(stale.error_code(), ErrorCode::InvalidRequest, "{stale:?}");
        });
    }

    #[test]
    fn parked_event_cursors_leave_ordinary_reads_admitted() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry = fixture.registry(bounds());
            let capacity = registry.read_capacity.get();
            let credential = Credential::new(&fixture, key);
            let (parked, _) = park_until_refused(&registry, &credential, key, capacity + 1).await;
            assert!(!parked.is_empty());

            let read = registry
                .acquire_read(key, JobClass::Foreground, within(LONG), None)
                .await;
            assert!(
                read.is_ok(),
                "{} parked cursors left no read permit: {:?}",
                parked.len(),
                read.err()
            );
            drop(parked);
        });
    }
}

mod read_capacity {
    use super::*;

    #[test]
    fn a_generation_admits_its_read_capacity_and_answers_the_next_reader_busy() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry = fixture.registry(bounds());
            let capacity = registry.read_capacity.get();
            assert_eq!(capacity, REQUESTS_IN_FLIGHT + 4);

            let (mut held, refused) = reads_until_refused(&registry, key, capacity - 1).await;
            assert_eq!(held.len(), capacity - 1, "capacity - 1: {refused:?}");
            let (last, refused) = reads_until_refused(&registry, key, 1).await;
            assert_eq!(last.len(), 1, "exactly at capacity: {refused:?}");
            held.extend(last);

            for _ in 0..3 {
                let (extra, refused) = reads_until_refused(&registry, key, 1).await;
                assert!(extra.is_empty(), "capacity + 1 is admitted");
                let refused = refused.expect("capacity + 1 is refused");
                assert!(is_busy(&refused), "{refused:?}");
            }

            // Clones share one permit: a clone frees nothing.
            let clone = held[0].clone();
            drop(held.remove(0));
            let (extra, refused) = reads_until_refused(&registry, key, 1).await;
            assert!(extra.is_empty() && refused.is_some_and(|error| is_busy(&error)));
            drop(clone);
            let (freed, refused) = reads_until_refused(&registry, key, 1).await;
            assert_eq!(freed.len(), 1, "a released permit admits one: {refused:?}");
            held.extend(freed);
            assert_eq!(held.len(), capacity);

            drop(held);
            let (all, refused) = reads_until_refused(&registry, key, capacity).await;
            assert_eq!(all.len(), capacity, "{refused:?}");
        });
    }
}

mod write_budget {
    use super::*;

    const BUDGET: u64 = 1_000;

    /// Seat a background job on `key`'s lane and leave its driver unstarted,
    /// so every foreground write admitted behind it keeps its reservation.
    fn hold_lane(registry: &SpaceRegistry<SizedWrite>, key: SlotKey) {
        let slot = registry.slot(key).unwrap();
        let Ok(SeatRequest::Seated(seat)) = slot.lane().request_background_seat() else {
            panic!("the background seat was not free");
        };
        let (admitted, _queued) = slot
            .lane()
            .try_submit(SizedWrite(0), JobSeat::Background(seat), within(LONG))
            .unwrap();
        assert_eq!(admitted, LaneAdmission::StartDriver);
    }

    async fn submit(
        registry: &Arc<SpaceRegistry<SizedWrite>>,
        key: SlotKey,
        bytes: u64,
        wait: Duration,
    ) -> Result<LaneWait<SizedWrite>, OpError> {
        registry
            .submit(
                key,
                SizedWrite(bytes),
                JobClass::Foreground,
                within(wait),
                |_slot, _job: SizedWrite| async {},
            )
            .await
            .map_err(OpError::from)
    }

    #[test]
    fn writes_up_to_the_budget_are_admitted_and_one_byte_more_is_refused_queue_full() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry =
                fixture.registry(bounds().with_write_budget(NonZeroU64::new(BUDGET).unwrap()));
            drop(
                registry
                    .published(key, JobClass::Foreground, within(LONG))
                    .await
                    .unwrap(),
            );
            hold_lane(&registry, key);
            let queue_full = |class| {
                registry
                    .metrics
                    .backpressure_count(class, BackpressureCause::QueueFull)
            };

            let mut waits = Vec::new();
            for bytes in [400, BUDGET - 401] {
                waits.push(submit(&registry, key, bytes, LONG).await.unwrap());
            }
            assert_eq!(registry.write_budget.held(), BUDGET - 1, "budget - 1");
            waits.push(submit(&registry, key, 1, LONG).await.unwrap());
            assert_eq!(registry.write_budget.held(), BUDGET, "exactly the budget");

            for attempt in 1..=2u64 {
                let refused = refusal(submit(&registry, key, 1, Duration::from_millis(1)).await);
                assert!(
                    matches!(
                        refused,
                        OpError::SpaceWriteBackpressure {
                            cause: BackpressureCause::QueueFull,
                            ..
                        }
                    ),
                    "budget + 1: {refused:?}"
                );
                let retry = refused.retry_after_ms().expect("a retry hint");
                assert!((5..=5_000).contains(&retry), "retry hint {retry} ms");
                assert_eq!(queue_full(JobClass::Foreground), attempt);
                assert_eq!(queue_full(JobClass::Background), 0);
                assert_eq!(
                    registry.write_budget.held(),
                    BUDGET,
                    "a refused write holds no bytes"
                );
            }

            let slot = registry.slot(key).unwrap();
            registry
                .drive_lane(Arc::clone(&slot), |_slot, _job: SizedWrite| async {})
                .await;
            assert!(slot.lane().is_idle());
            drop(waits);
            assert_eq!(registry.write_budget.held(), 0, "every answer released");

            // A write larger than the whole budget is charged the budget and
            // admitted alone.
            hold_lane(&registry, key);
            let alone = submit(&registry, key, BUDGET + 1, LONG).await.unwrap();
            assert_eq!(registry.write_budget.held(), BUDGET);
            registry
                .drive_lane(Arc::clone(&slot), |_slot, _job: SizedWrite| async {})
                .await;
            drop(alone);
            assert_eq!(registry.write_budget.held(), 0);
        });
    }
}

mod retire_race {
    use super::*;

    fn delete_request() -> brain_core::RequestId {
        brain_core::RequestId(uuid::Uuid::from_bytes([0xD2; 16]))
    }

    async fn assert_read_not_found(
        registry: &Arc<SpaceRegistry<SizedWrite>>,
        key: SlotKey,
        phase: &str,
    ) {
        let short = Duration::from_millis(200);
        let published = refusal(
            registry
                .published(key, JobClass::Foreground, within(short))
                .await,
        );
        assert!(is_space_not_found(&published), "{phase}: {published:?}");
        let read = refusal(
            registry
                .acquire_read(key, JobClass::Foreground, within(short), None)
                .await,
        );
        assert!(is_space_not_found(&read), "{phase}: {read:?}");
        assert_ne!(read.error_code(), ErrorCode::InternalError, "{phase}");
    }

    #[test]
    fn a_read_in_every_phase_of_a_retirement_is_space_not_found() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry = fixture.registry(bounds());
            let (published, reader) = registry
                .acquire_read(key, JobClass::Foreground, within(LONG), None)
                .await
                .unwrap();
            drop(published);
            let slot = registry.slot(key).unwrap();

            registry.begin_retire(&slot, delete_request()).unwrap();
            assert_read_not_found(&registry, key, "retiring").await;

            let mut generation = registry.drain_retired(&slot).unwrap();
            assert_read_not_found(&registry, key, "draining").await;
            reader
                .records()
                .with_phase_snapshot(|error| error, |snapshot| snapshot.frontier())
                .expect("a reader admitted before the delete still reads its generation");
            drop(reader);

            let retired = loop {
                match generation.try_close() {
                    RetiringClose::Closed(retired) => break retired,
                    RetiringClose::Held(held) => generation = held,
                }
                glommio::timer::sleep(Duration::from_millis(1)).await;
            };
            assert_read_not_found(&registry, key, "closed").await;
            registry.remove_retired(key, &slot, retired).unwrap();
        });
    }

    #[test]
    fn a_read_refused_by_a_draining_generation_is_answered_busy() {
        let fixture = Fixture::new(1);
        run_on_shard(move || async move {
            let key = fixture.key(0);
            let registry = fixture.registry(bounds());
            drop(
                registry
                    .published(key, JobClass::Foreground, within(LONG))
                    .await
                    .unwrap(),
            );
            registry.refuse_next_read_as_draining();
            match registry
                .acquire_read(key, JobClass::Foreground, within(LONG), None)
                .await
            {
                Ok(_) => {}
                Err(error) => {
                    assert_eq!(error.error_code(), ErrorCode::Overloaded, "{error:?}");
                    assert!(error.retry_after_ms().is_some(), "{error:?}");
                }
            }
        });
    }
}
