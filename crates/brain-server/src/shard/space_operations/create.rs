//! SPACE_CREATE: publishing a space under its namespace custody, then
//! serving its first answer from the space's slot.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::Instant;

use brain_core::deadline::RequestDeadline;
use brain_core::{CacheConsumer, CacheGrant, MemoryBudget, QueueRefusal, SpaceId};
use brain_crypto::{FileReplica, GenerationKeystore, KeyRing};
use brain_metadata::{
    db::StoreAdmission, ActiveSpaceProvision, MetadataDbError, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::{OpError, RequestCaller};
use brain_protocol::{ExtractionMode, SpaceCreateRequest, SpaceCreateResponse};

use super::super::PublicationCache;
use super::errors::{custody_refusal, unavailable};
use super::registry::{JobClass, SlotKey};
use super::SpaceOperations;

impl SpaceOperations {
    #[cfg(test)]
    pub async fn create(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<SpaceCreateResponse, OpError> {
        self.create_admitted_until(
            caller,
            request,
            PublicationCache::fixture(),
            RequestDeadline::from_service(Instant::now()),
        )
        .await
    }

    #[cfg(test)]
    pub async fn publish(
        self: &Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        self.publish_admitted(
            caller,
            request,
            PublicationCache::fixture(),
            RequestDeadline::from_service(Instant::now()),
        )
        .await
    }

    /// Publish a space under its namespace custody, then answer from the
    /// space's slot, which opens the published generation as every later
    /// request does. Scope is validated before any control or custody file is
    /// opened or initialized. No resident generation is closed: a space
    /// already published answers from its slot as it stands. A space whose
    /// SPACE_DELETE is under way is refused as retryable until the delete
    /// finishes; the space can then be created again as a new generation.
    /// The create waits for a publication cache no later than the request's
    /// `deadline`.
    pub async fn create_admitted_until(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
        cache: PublicationCache,
        deadline: RequestDeadline,
    ) -> Result<SpaceCreateResponse, OpError> {
        let extraction = request.extraction;
        let (key, active) = self
            .publish_admitted(caller, request, cache, deadline)
            .await?;
        self.answer_active_creation(key, active, Some(extraction))
            .await
    }

    /// Publish the space a SPACE_CREATE names, or find its Active
    /// generation, under its namespace custody. The request is validated
    /// before it waits for a publication cache, and the cache is held until
    /// the publication ends.
    async fn publish_admitted(
        self: &Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
        cache: PublicationCache,
        deadline: RequestDeadline,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        let prepared = brain_ops::dispatch::prepare_native_space_create(caller.clone(), request)?;
        let waiters = NonZeroUsize::new(brain_core::bounds::active().requests_per_shard)
            .unwrap_or(NonZeroUsize::MIN);
        let grant = admit_publication(&cache.budget, cache.bytes, waiters, deadline).await?;
        let now_unix_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_nanos();
        let now_unix_nanos = u64::try_from(now_unix_nanos)
            .map_err(|_| OpError::PermanentFault("space creation clock exceeds u64".into()))?;
        let operations = Arc::clone(self);
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                operations.publish_blocking(
                    caller,
                    prepared.into_parts(),
                    now_unix_nanos,
                    cache.bytes,
                    grant,
                    deadline,
                )
            })
        })
        .await
    }

    /// Answer a SPACE_CREATE from the slot of the space `active` published.
    /// A published space the slot no longer finds was deleted since its
    /// publication, and the create is refused as retryable.
    #[cfg(test)]
    pub async fn answer_created(
        self: Arc<Self>,
        key: SlotKey,
        active: ActiveSpaceProvision,
    ) -> Result<SpaceCreateResponse, OpError> {
        self.answer_active_creation(key, active, None).await
    }

    async fn answer_active_creation(
        self: Arc<Self>,
        key: SlotKey,
        active: ActiveSpaceProvision,
        extraction: Option<ExtractionMode>,
    ) -> Result<SpaceCreateResponse, OpError> {
        let published = match self.published(key, JobClass::Foreground, None).await {
            Err(OpError::NotFound { what: "space", .. }) => return Err(space_being_deleted()),
            published => published?,
        };
        if published.placement() != active.placement()
            || published.identity() != active.placement().intent().identity()
        {
            return Err(OpError::Conflict(
                "space placement changed during native creation".into(),
            ));
        }
        let read = published.read()?;
        drop(published);
        let span = tracing::Span::current();
        let (created, row) = brain_blocking::spawn(move || {
            span.in_scope(|| read.records().read_active_creation(active))
        })
        .await
        .map_err(unavailable)?;
        if extraction.is_some_and(|mode| mode != row.extraction) {
            return Err(OpError::InvalidField {
                field: "extraction".into(),
                expected: None,
                actual: None,
                reason: "must match the extraction mode set at space creation".into(),
            });
        }
        Ok(SpaceCreateResponse {
            space: row.space_string,
            created,
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_active_unix_nanos: row.last_active_unix_nanos,
            memory_count: row.memory_count,
            session_count: row.session_count,
        })
    }

    /// Admit the namespace and publish the space's first generation, or find
    /// its Active one, inside the publication cache `_publication` holds.
    /// The namespace's store waits for a slot no later than `deadline`.
    /// Blocking pool only.
    fn publish_blocking(
        &self,
        caller: RequestCaller,
        (namespace_name, space, label, request_id, request): (
            String,
            SpaceId,
            String,
            [u8; 16],
            SpaceCreateRequest,
        ),
        now_unix_nanos: u64,
        cache_bytes: NonZeroUsize,
        _publication: CacheGrant,
        deadline: RequestDeadline,
    ) -> Result<(SlotKey, ActiveSpaceProvision), OpError> {
        if caller.namespace != namespace_name || caller.space_id != space {
            return Err(OpError::Unauthorized(
                "SPACE_CREATE effective scope changed after validation".into(),
            ));
        }
        // SPACE_CREATE is the one operation that brings the caller's namespace
        // into existence; every other operation refuses an unknown namespace.
        let namespace = self.stores.admit_namespace(&caller.namespace)?;
        let key = SlotKey::new(namespace, space)?;
        if self.registry.is_retiring(key) {
            return Err(space_being_deleted());
        }
        let custody_cache = self.registry.custody();
        custody_cache
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let control = self
            .stores
            .get_until(namespace, deadline)
            .map_err(OpError::from)?;

        // This is the explicit namespace-space creation boundary. A partial
        // pair is corruption and remains a refusal in SpacePlacements.
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        placements.initialize().map_err(unavailable)?;

        let custody = custody_cache.open_or_initialize(namespace, &paths, || {
            let (existing, _) = placements
                .placement_page(None, NonZeroUsize::MIN)
                .map_err(unavailable)?
                .into_parts();
            Ok(!existing.is_empty())
        })?;

        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            space,
            request_id,
            now_unix_nanos,
            label,
            request.metadata,
        )
        .and_then(|registration| registration.with_extraction(request.extraction))
        .map_err(unavailable)?;
        let publish = |keystore: &mut GenerationKeystore<Arc<FileReplica>>,
                       ring: &KeyRing|
         -> Result<_, OpError> {
            let mut publication = SpacePublicationContinuation::new(
                &control,
                catalog,
                namespace,
                keystore,
                ring,
                cache_bytes,
                NonZeroU64::MIN,
            )
            .map_err(unavailable)?;
            match publication
                .provision_first(registration)
                .map_err(unavailable)?
            {
                SpaceProvisionOutcome::Published(receipt) => publication
                    .active_after_publication(receipt)
                    .map_err(unavailable),
                SpaceProvisionOutcome::Active(active) => Ok(active),
                SpaceProvisionOutcome::Pending(_) => Err(unavailable(
                    "space publication is pending for this exact scope",
                )),
            }
        };
        let active = custody
            .write(|keystore, ring| Ok(publish(keystore, ring)))
            .map_err(custody_refusal)??;
        Ok((key, active))
    }
}

/// A SPACE_CREATE that meets the space's SPACE_DELETE waits for it to finish.
fn space_being_deleted() -> OpError {
    unavailable("this space is being deleted; retry once the delete finishes")
}

/// Why a publication was refused a publication cache. Each answers
/// Overloaded with a retry hint; nothing was published or reserved. A
/// publication larger than the whole envelope is refused as a store
/// admission instead, before it queues.
#[derive(Debug, thiserror::Error)]
enum PublicationAdmission {
    /// More publications wait for a cache than the shard queues.
    #[error(
        "space publication queue is full: {consumer} reservation queue holds its limit of \
         {waiters} waiters"
    )]
    QueueFull {
        consumer: CacheConsumer,
        waiters: NonZeroUsize,
    },
    /// No cache was released before the request's deadline.
    #[error("no space publication cache was released before the request deadline")]
    Deadline,
}

impl From<PublicationAdmission> for OpError {
    fn from(refusal: PublicationAdmission) -> Self {
        OpError::Overloaded(refusal.to_string())
    }
}

/// Take one of the shard's publication caches, `bytes` from `budget`, the
/// shard's publication envelope. With none free the publication waits on the
/// shard executor, in arrival order behind earlier publications, until one is
/// released or `deadline` passes; at most `waiters` publications wait. A
/// publication that leaves the wait, by refusal or deadline, holds nothing.
async fn admit_publication(
    budget: &MemoryBudget,
    bytes: NonZeroUsize,
    waiters: NonZeroUsize,
    deadline: RequestDeadline,
) -> Result<CacheGrant, OpError> {
    let consumer = CacheConsumer::SpacePublicationPageCaches;
    let reservation = match budget.reserve_queued(consumer, bytes.get() as u64, waiters) {
        Ok(reservation) => reservation,
        Err(QueueRefusal::ExceedsCeiling(refusal)) => {
            return Err(MetadataDbError::from(StoreAdmission::from(refusal)).into())
        }
        Err(QueueRefusal::Full { consumer, waiters }) => {
            return Err(PublicationAdmission::QueueFull { consumer, waiters }.into())
        }
    };
    let remaining = deadline.remaining(Instant::now());
    futures_lite::future::or(async { Ok(reservation.await) }, async {
        glommio::timer::sleep(remaining).await;
        Err(PublicationAdmission::Deadline.into())
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;
    use std::time::Duration;

    use super::*;

    const SLOT: usize = 4096;
    const C: CacheConsumer = CacheConsumer::SpacePublicationPageCaches;

    fn bytes() -> NonZeroUsize {
        NonZeroUsize::new(SLOT).unwrap()
    }

    fn waiters(count: usize) -> NonZeroUsize {
        NonZeroUsize::new(count).unwrap()
    }

    fn envelope(slots: u64) -> MemoryBudget {
        MemoryBudget::from_sensed(Some(slots * SLOT as u64))
    }

    fn within(duration: Duration) -> RequestDeadline {
        RequestDeadline::at(Instant::now() + duration)
    }

    fn on_shard_executor<F, Fut>(test: F)
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .spawn(test)
            .unwrap()
            .join()
            .unwrap();
    }

    fn is_overloaded(error: &OpError) -> bool {
        error.error_code() == brain_ops::ErrorCode::Overloaded && error.retry_after_ms().is_some()
    }

    #[test]
    fn a_publication_without_a_free_cache_waits_on_the_executor_until_one_is_released() {
        on_shard_executor(|| async {
            let budget = envelope(1);
            let held = budget.reserve(C, SLOT as u64).unwrap();
            let released = Rc::new(Cell::new(false));
            // The release runs on the same single-threaded executor: the
            // waiting publication must yield it the thread.
            let release = glommio::spawn_local({
                let released = Rc::clone(&released);
                async move {
                    glommio::timer::sleep(Duration::from_millis(20)).await;
                    released.set(true);
                    drop(held);
                }
            });
            let grant =
                admit_publication(&budget, bytes(), waiters(1), within(Duration::from_secs(5)))
                    .await
                    .expect("granted once the held cache is released");
            assert!(released.get());
            assert_eq!(grant.bytes(), SLOT as u64);
            assert_eq!(budget.reserved_by(C), SLOT as u64);
            assert_eq!(budget.waiting(), 0);
            release.await;
        });
    }

    #[test]
    fn waiting_publications_are_admitted_in_arrival_order_and_never_exceed_the_envelope() {
        on_shard_executor(|| async {
            const SLOTS: u64 = 2;
            const PUBLICATIONS: usize = 6;
            let budget = envelope(SLOTS);
            let order = Rc::new(std::cell::RefCell::new(Vec::new()));
            let peak = Rc::new(Cell::new(0u64));
            let mut tasks = Vec::new();
            for index in 0..PUBLICATIONS {
                let (budget, order, peak) = (budget.clone(), Rc::clone(&order), Rc::clone(&peak));
                tasks.push(glommio::spawn_local(async move {
                    let grant = admit_publication(
                        &budget,
                        bytes(),
                        waiters(PUBLICATIONS),
                        within(Duration::from_secs(5)),
                    )
                    .await
                    .expect("every publication is admitted in turn");
                    order.borrow_mut().push(index);
                    peak.set(peak.get().max(budget.reserved_by(C)));
                    glommio::timer::sleep(Duration::from_millis(5)).await;
                    drop(grant);
                }));
                // Each publication enqueues before the next one starts.
                glommio::executor().yield_task_queue_now().await;
            }
            for task in tasks {
                task.await;
            }
            assert_eq!(*order.borrow(), (0..PUBLICATIONS).collect::<Vec<_>>());
            assert_eq!(peak.get(), SLOTS * SLOT as u64);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(budget.waiting(), 0);
        });
    }

    #[test]
    fn a_publication_still_waiting_at_its_deadline_is_refused_and_holds_nothing() {
        on_shard_executor(|| async {
            let budget = envelope(1);
            let _held = budget.reserve(C, SLOT as u64).unwrap();
            let started = Instant::now();
            let refused = admit_publication(
                &budget,
                bytes(),
                waiters(1),
                within(Duration::from_millis(30)),
            )
            .await
            .expect_err("no cache is released before the deadline");
            assert!(started.elapsed() >= Duration::from_millis(30));
            assert!(is_overloaded(&refused), "{refused:?}");
            assert!(refused.to_string().contains("deadline"), "{refused}");
            assert_eq!(budget.reserved_by(C), SLOT as u64);
            assert_eq!(budget.waiting(), 0);
        });
    }

    #[test]
    fn publications_past_the_waiter_bound_are_refused_at_once() {
        on_shard_executor(|| async {
            let budget = envelope(1);
            let _held = budget.reserve(C, SLOT as u64).unwrap();
            let waiting = glommio::spawn_local({
                let budget = budget.clone();
                async move {
                    admit_publication(
                        &budget,
                        bytes(),
                        waiters(1),
                        within(Duration::from_millis(200)),
                    )
                    .await
                }
            });
            glommio::executor().yield_task_queue_now().await;
            assert_eq!(budget.waiting(), 1);
            let refused =
                admit_publication(&budget, bytes(), waiters(1), within(Duration::from_secs(5)))
                    .await
                    .expect_err("the queue holds its bound");
            assert!(is_overloaded(&refused), "{refused:?}");
            assert!(refused.to_string().contains("queue is full"), "{refused}");
            assert!(waiting.await.is_err(), "the queued one meets its deadline");
            assert_eq!(budget.reserved_by(C), SLOT as u64);
            assert_eq!(budget.waiting(), 0);
        });
    }
}
