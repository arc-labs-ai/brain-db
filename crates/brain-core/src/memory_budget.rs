//! The process's memory budget: one ledger every sized consumer reserves
//! against.
//!
//! The ceiling is what the machine reported when the process booted. Each
//! consumer that grows to a machine-derived size — a page cache, a writer heap,
//! an in-flight budget — takes a [`CacheGrant`] for the bytes it may reach, and
//! the grant returns those bytes when it is dropped. A reservation that would
//! take the ledger past a sensed ceiling is refused with a [`CacheRefusal`]
//! naming the consumer, what it asked for and what was left, so a promise the
//! machine cannot keep is refused where it is made rather than discovered
//! under memory pressure.
//!
//! A ceiling the machine would not report is [`Ceiling::Unsensed`]: every
//! reservation is granted and counted, because there is nothing to refuse
//! against, and the ledger still says what was promised.
//!
//! A consumer that would rather wait than be refused queues with
//! [`MemoryBudget::reserve_queued`]: queued reservations are granted in
//! arrival order as dropped grants return their bytes, the queue holds at most
//! the waiters its caller allows, and a reservation dropped before it is
//! granted leaves the queue and the ledger as they were.

use std::collections::VecDeque;
use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::pin::Pin;
use std::sync::atomic::{fence, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};

/// Everything that reserves bytes against the [`MemoryBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheConsumer {
    /// Derivation's in-flight prompt, schema and response bytes, process-wide.
    DerivationInFlight,
    /// Every shard's metadata page cache.
    MetadataPageCaches,
    /// Every shard's LLM response page cache.
    LlmResponsePageCaches,
    /// Every lexical index writer heap.
    TextWriterHeaps,
    /// The process-wide embedding cache.
    EmbeddingCache,
    /// The process-wide API key store's page cache.
    ApiKeysPageCache,
    /// The erasure receipt chain's page cache, open for one append at a time.
    ErasureReceiptsPageCache,
    /// Resident namespace aid-store page caches.
    AidsPageCaches,
    /// Resident namespace LLM credential-store page caches.
    LlmCredentialsPageCaches,
    /// Every shard's resident spaces: each one's record page cache, segment
    /// offset indexes, per-store state and warm vector indexes.
    ResidentSpaces,
    /// Resident namespace metadata database caches.
    NamespaceMetadataPageCaches,
    /// Temporary record page caches used during space publication.
    SpacePublicationPageCaches,
    /// Memory ANN index budgets across all shards.
    SpaceGraphs,
    /// Scratch page caches held by dedicated space stats rebuild scans.
    StatsRebuildScans,
}

impl CacheConsumer {
    /// Every consumer, in ledger order.
    pub const ALL: [Self; 14] = [
        Self::DerivationInFlight,
        Self::MetadataPageCaches,
        Self::LlmResponsePageCaches,
        Self::TextWriterHeaps,
        Self::EmbeddingCache,
        Self::ApiKeysPageCache,
        Self::ErasureReceiptsPageCache,
        Self::AidsPageCaches,
        Self::LlmCredentialsPageCaches,
        Self::ResidentSpaces,
        Self::NamespaceMetadataPageCaches,
        Self::SpacePublicationPageCaches,
        Self::SpaceGraphs,
        Self::StatsRebuildScans,
    ];

    /// The consumer's stable snake-case name, as logs and errors spell it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DerivationInFlight => "derivation_in_flight",
            Self::MetadataPageCaches => "metadata_page_caches",
            Self::LlmResponsePageCaches => "llm_response_page_caches",
            Self::TextWriterHeaps => "text_writer_heaps",
            Self::EmbeddingCache => "embedding_cache",
            Self::ApiKeysPageCache => "api_keys_page_cache",
            Self::ErasureReceiptsPageCache => "erasure_receipts_page_cache",
            Self::AidsPageCaches => "aids_page_caches",
            Self::LlmCredentialsPageCaches => "llm_credentials_page_caches",
            Self::ResidentSpaces => "resident_spaces",
            Self::NamespaceMetadataPageCaches => "namespace_metadata_page_caches",
            Self::SpacePublicationPageCaches => "space_publication_page_caches",
            Self::SpaceGraphs => "space_graphs",
            Self::StatsRebuildScans => "stats_rebuild_scans",
        }
    }

    const fn slot(self) -> usize {
        match self {
            Self::DerivationInFlight => 0,
            Self::MetadataPageCaches => 1,
            Self::LlmResponsePageCaches => 2,
            Self::TextWriterHeaps => 3,
            Self::EmbeddingCache => 4,
            Self::ApiKeysPageCache => 5,
            Self::ErasureReceiptsPageCache => 6,
            Self::AidsPageCaches => 7,
            Self::LlmCredentialsPageCaches => 8,
            Self::ResidentSpaces => 9,
            Self::NamespaceMetadataPageCaches => 10,
            Self::SpacePublicationPageCaches => 11,
            Self::SpaceGraphs => 12,
            Self::StatsRebuildScans => 13,
        }
    }
}

impl std::fmt::Display for CacheConsumer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The memory a budget may hand out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ceiling {
    /// The machine reported this many bytes for the process.
    Sensed(NonZeroU64),
    /// The machine would not say; reservations are counted, never refused.
    Unsensed,
}

impl Ceiling {
    /// The ceiling a sensor reading implies. No reading, and a reading of
    /// zero, are both no ceiling at all.
    #[must_use]
    pub fn from_sensed(bytes: Option<u64>) -> Self {
        bytes
            .and_then(NonZeroU64::new)
            .map_or(Self::Unsensed, Self::Sensed)
    }

    /// The ceiling in bytes, or `None` when the machine would not say.
    #[must_use]
    pub fn bytes(self) -> Option<u64> {
        match self {
            Self::Sensed(bytes) => Some(bytes.get()),
            Self::Unsensed => None,
        }
    }
}

/// A reservation the budget refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{consumer} asked for {requested} bytes and the memory budget has {available} left")]
pub struct CacheRefusal {
    consumer: CacheConsumer,
    requested: u64,
    available: u64,
}

impl CacheRefusal {
    /// The consumer whose reservation was refused.
    #[must_use]
    pub const fn consumer(&self) -> CacheConsumer {
        self.consumer
    }

    /// The bytes it asked for.
    #[must_use]
    pub const fn requested(&self) -> u64 {
        self.requested
    }

    /// The bytes the budget had left when it refused.
    #[must_use]
    pub const fn available(&self) -> u64 {
        self.available
    }
}

/// A queued reservation the budget refused before it waited.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum QueueRefusal {
    /// The queue already holds as many waiters as the caller allows.
    #[error("{consumer} reservation queue holds its limit of {waiters} waiters")]
    Full {
        consumer: CacheConsumer,
        waiters: NonZeroUsize,
    },
    /// The reservation exceeds the whole ceiling, so no release can grant it.
    #[error(transparent)]
    ExceedsCeiling(#[from] CacheRefusal),
}

/// One queued reservation, in arrival order.
#[derive(Debug)]
struct Waiter {
    ticket: u64,
    waker: Option<Waker>,
}

#[derive(Debug, Default)]
struct WaitQueue {
    waiters: VecDeque<Waiter>,
    next_ticket: u64,
}

impl WaitQueue {
    /// The waker of the waiter at the head, the only one that may reserve
    /// next. The caller wakes it after releasing the queue's lock.
    fn head_waker(&mut self) -> Option<Waker> {
        self.waiters.front_mut().and_then(|head| head.waker.take())
    }
}

#[derive(Debug)]
struct Ledger {
    ceiling: Ceiling,
    reserved: AtomicU64,
    by_consumer: [AtomicU64; CacheConsumer::ALL.len()],
    /// Queued reservations; `waiting` mirrors its length so a dropped grant
    /// takes the lock only when someone waits.
    queue: Mutex<WaitQueue>,
    waiting: AtomicUsize,
    _parent_grant: Option<CacheGrant>,
}

impl Ledger {
    fn queue(&self) -> MutexGuard<'_, WaitQueue> {
        // The queue holds no invariant a panicking holder could break
        // halfway: every critical section is a push, a pop or a removal.
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wake the head waiter after bytes returned to the ledger.
    fn released(&self) {
        // Pairs with the fence in `QueuedReservation::poll`: either this load
        // sees the waiter, or the waiter's reservation sees the returned bytes.
        fence(Ordering::SeqCst);
        if self.waiting.load(Ordering::Relaxed) > 0 {
            let waker = self.queue().head_waker();
            if let Some(waker) = waker {
                waker.wake();
            }
        }
    }
}

/// The process's memory budget. Cloning shares the one ledger.
#[derive(Clone, Debug)]
pub struct MemoryBudget {
    ledger: Arc<Ledger>,
}

impl MemoryBudget {
    /// A budget with nothing reserved against `ceiling`.
    #[must_use]
    pub fn new(ceiling: Ceiling) -> Self {
        Self::with_parent(ceiling, None)
    }

    fn with_parent(ceiling: Ceiling, parent_grant: Option<CacheGrant>) -> Self {
        Self {
            ledger: Arc::new(Ledger {
                ceiling,
                _parent_grant: parent_grant,
                reserved: AtomicU64::new(0),
                by_consumer: std::array::from_fn(|_| AtomicU64::new(0)),
                queue: Mutex::new(WaitQueue::default()),
                waiting: AtomicUsize::new(0),
            }),
        }
    }

    /// A budget against what the machine sensor reported.
    #[must_use]
    pub fn from_sensed(bytes: Option<u64>) -> Self {
        Self::new(Ceiling::from_sensed(bytes))
    }

    /// Reserve `bytes` for `consumer` until the returned grant is dropped.
    ///
    /// # Errors
    /// [`CacheRefusal`] when the reservation would take the ledger past a
    /// sensed ceiling, or past `u64::MAX`. A refused reservation changes
    /// nothing.
    pub fn reserve(&self, consumer: CacheConsumer, bytes: u64) -> Result<CacheGrant, CacheRefusal> {
        reserve_on(&self.ledger, consumer, bytes)
    }

    /// Reserve `bytes` for `consumer`, waiting behind earlier queued
    /// reservations until released bytes cover it.
    ///
    /// Queued reservations are granted in arrival order: only the head of the
    /// queue reserves, and a reservation that fits while others wait still
    /// queues behind them. The returned future resolves to the grant; dropping
    /// it before then leaves the queue and reserves nothing. Waiting takes no
    /// thread: the future is woken by the drop that returns the bytes.
    /// [`Self::reserve`] does not queue and may take bytes ahead of waiters.
    ///
    /// # Errors
    /// [`QueueRefusal::Full`] when `max_waiters` reservations already wait;
    /// [`QueueRefusal::ExceedsCeiling`] when `bytes` exceeds the whole sensed
    /// ceiling. A refusal changes nothing.
    pub fn reserve_queued(
        &self,
        consumer: CacheConsumer,
        bytes: u64,
        max_waiters: NonZeroUsize,
    ) -> Result<QueuedReservation, QueueRefusal> {
        let limit = self.ledger.ceiling.bytes().unwrap_or(u64::MAX);
        if bytes > limit {
            return Err(QueueRefusal::ExceedsCeiling(CacheRefusal {
                consumer,
                requested: bytes,
                available: limit.saturating_sub(self.reserved_bytes()),
            }));
        }
        let mut queue = self.ledger.queue();
        if queue.waiters.is_empty() {
            if let Ok(grant) = reserve_on(&self.ledger, consumer, bytes) {
                return Ok(QueuedReservation {
                    ledger: Arc::clone(&self.ledger),
                    consumer,
                    bytes,
                    state: Queued::Granted(grant),
                });
            }
        }
        if queue.waiters.len() >= max_waiters.get() {
            return Err(QueueRefusal::Full {
                consumer,
                waiters: max_waiters,
            });
        }
        let ticket = queue.next_ticket;
        queue.next_ticket += 1;
        queue.waiters.push_back(Waiter {
            ticket,
            waker: None,
        });
        self.ledger.waiting.fetch_add(1, Ordering::Relaxed);
        Ok(QueuedReservation {
            ledger: Arc::clone(&self.ledger),
            consumer,
            bytes,
            state: Queued::Waiting(ticket),
        })
    }

    /// Reservations queued and not yet granted.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.ledger.waiting.load(Ordering::Relaxed)
    }

    /// Reserve a fixed envelope whose grants keep the parent reservation alive.
    ///
    /// # Errors
    /// Returns a typed refusal if the parent budget cannot hold the envelope.
    pub fn reserve_envelope(
        &self,
        consumer: CacheConsumer,
        capacity: NonZeroU64,
    ) -> Result<Self, CacheRefusal> {
        let parent = self.reserve(consumer, capacity.get())?;
        Ok(Self::with_parent(Ceiling::Sensed(capacity), Some(parent)))
    }

    /// Size a positive allocation for a fixed number of equal instances.
    ///
    /// # Errors
    /// Returns a typed refusal for the consumer if the byte count is zero or overflows.
    pub fn instance_capacity(
        &self,
        consumer: CacheConsumer,
        bytes_per_instance: u64,
        instances: u64,
    ) -> Result<NonZeroU64, CacheRefusal> {
        let bytes = bytes_per_instance.checked_mul(instances);
        bytes
            .and_then(NonZeroU64::new)
            .ok_or_else(|| self.size_refusal(consumer, bytes.unwrap_or(u64::MAX)))
    }

    /// Reserve equal charges for a fixed number of instances.
    ///
    /// # Errors
    /// Returns a typed refusal if the total overflows or exceeds the budget.
    pub fn reserve_instances(
        &self,
        consumer: CacheConsumer,
        bytes_per_instance: u64,
        instances: u64,
    ) -> Result<CacheGrant, CacheRefusal> {
        let bytes = bytes_per_instance
            .checked_mul(instances)
            .ok_or_else(|| self.size_refusal(consumer, u64::MAX))?;
        self.reserve(consumer, bytes)
    }

    fn size_refusal(&self, consumer: CacheConsumer, requested: u64) -> CacheRefusal {
        CacheRefusal {
            consumer,
            requested,
            available: self
                .headroom_bytes()
                .unwrap_or(u64::MAX - self.reserved_bytes()),
        }
    }

    /// The ceiling this budget reserves against.
    #[must_use]
    pub fn ceiling(&self) -> Ceiling {
        self.ledger.ceiling
    }

    /// Bytes currently reserved by every live grant.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.ledger.reserved.load(Ordering::Acquire)
    }

    /// Bytes currently reserved by `consumer`'s live grants.
    #[must_use]
    pub fn reserved_by(&self, consumer: CacheConsumer) -> u64 {
        self.ledger.by_consumer[consumer.slot()].load(Ordering::Acquire)
    }

    /// Bytes still available under a sensed ceiling, or `None` when the
    /// machine would not say.
    #[must_use]
    pub fn headroom_bytes(&self) -> Option<u64> {
        self.ledger
            .ceiling
            .bytes()
            .map(|ceiling| ceiling.saturating_sub(self.reserved_bytes()))
    }
}

fn reserve_on(
    ledger: &Arc<Ledger>,
    consumer: CacheConsumer,
    bytes: u64,
) -> Result<CacheGrant, CacheRefusal> {
    let limit = ledger.ceiling.bytes().unwrap_or(u64::MAX);
    let mut reserved = ledger.reserved.load(Ordering::Acquire);
    loop {
        let Some(total) = reserved.checked_add(bytes).filter(|total| *total <= limit) else {
            return Err(CacheRefusal {
                consumer,
                requested: bytes,
                available: limit.saturating_sub(reserved),
            });
        };
        match ledger.reserved.compare_exchange_weak(
            reserved,
            total,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(current) => reserved = current,
        }
    }
    ledger.by_consumer[consumer.slot()].fetch_add(bytes, Ordering::AcqRel);
    Ok(CacheGrant {
        ledger: Arc::clone(ledger),
        consumer,
        bytes,
    })
}

/// Bytes one consumer holds against the [`MemoryBudget`]; returned on drop.
#[derive(Debug)]
#[must_use = "a grant returns its bytes to the budget the moment it is dropped"]
pub struct CacheGrant {
    ledger: Arc<Ledger>,
    consumer: CacheConsumer,
    bytes: u64,
}

impl CacheGrant {
    /// The consumer holding the grant.
    #[must_use]
    pub const fn consumer(&self) -> CacheConsumer {
        self.consumer
    }

    /// The bytes the grant holds.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for CacheGrant {
    fn drop(&mut self) {
        self.ledger.by_consumer[self.consumer.slot()].fetch_sub(self.bytes, Ordering::AcqRel);
        self.ledger.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
        self.ledger.released();
    }
}

#[derive(Debug)]
enum Queued {
    /// Granted, not yet handed to the caller.
    Granted(CacheGrant),
    /// Waiting in the queue under this ticket.
    Waiting(u64),
    /// Handed to the caller.
    Done,
}

/// A reservation waiting its turn in a [`MemoryBudget`]'s queue; resolves to
/// the [`CacheGrant`]. Dropped before it resolves, it leaves the queue and
/// holds nothing.
#[derive(Debug)]
#[must_use = "a queued reservation waits only while it is polled, and leaves the queue when dropped"]
pub struct QueuedReservation {
    ledger: Arc<Ledger>,
    consumer: CacheConsumer,
    bytes: u64,
    state: Queued,
}

impl Future for QueuedReservation {
    type Output = CacheGrant;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<CacheGrant> {
        let this = self.get_mut();
        let ticket = match std::mem::replace(&mut this.state, Queued::Done) {
            Queued::Granted(grant) => return Poll::Ready(grant),
            Queued::Done => panic!("QueuedReservation polled after it resolved"),
            Queued::Waiting(ticket) => ticket,
        };
        let mut queue = this.ledger.queue();
        if queue.waiters.front().map(|head| head.ticket) == Some(ticket) {
            // Pairs with the fence in `Ledger::released`.
            fence(Ordering::SeqCst);
            if let Ok(grant) = reserve_on(&this.ledger, this.consumer, this.bytes) {
                queue.waiters.pop_front();
                this.ledger.waiting.fetch_sub(1, Ordering::Relaxed);
                // The next waiter may fit in what remains.
                let next = queue.head_waker();
                drop(queue);
                if let Some(next) = next {
                    next.wake();
                }
                return Poll::Ready(grant);
            }
        }
        if let Some(waiter) = queue.waiters.iter_mut().find(|w| w.ticket == ticket) {
            match &mut waiter.waker {
                Some(waker) => waker.clone_from(cx.waker()),
                slot => *slot = Some(cx.waker().clone()),
            }
        }
        this.state = Queued::Waiting(ticket);
        Poll::Pending
    }
}

impl Drop for QueuedReservation {
    fn drop(&mut self) {
        let Queued::Waiting(ticket) = self.state else {
            return;
        };
        let mut queue = self.ledger.queue();
        let Some(position) = queue.waiters.iter().position(|w| w.ticket == ticket) else {
            return;
        };
        queue.waiters.remove(position);
        self.ledger.waiting.fetch_sub(1, Ordering::Relaxed);
        let next = if position == 0 {
            queue.head_waker()
        } else {
            None
        };
        drop(queue);
        if let Some(next) = next {
            next.wake();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn sensed(bytes: u64) -> MemoryBudget {
        MemoryBudget::from_sensed(Some(bytes))
    }

    #[test]
    fn a_reservation_within_the_ceiling_is_granted_and_counted() {
        let budget = sensed(100 * MIB);
        let grant = budget
            .reserve(CacheConsumer::MetadataPageCaches, 40 * MIB)
            .expect("fits");
        assert_eq!(grant.bytes(), 40 * MIB);
        assert_eq!(grant.consumer(), CacheConsumer::MetadataPageCaches);
        assert_eq!(budget.reserved_bytes(), 40 * MIB);
        assert_eq!(
            budget.reserved_by(CacheConsumer::MetadataPageCaches),
            40 * MIB
        );
        assert_eq!(budget.headroom_bytes(), Some(60 * MIB));
    }

    #[test]
    fn a_reservation_past_the_ceiling_is_refused_with_its_cause() {
        let budget = sensed(100 * MIB);
        let _held = budget
            .reserve(CacheConsumer::TextWriterHeaps, 70 * MIB)
            .expect("fits");
        let refusal = budget
            .reserve(CacheConsumer::EmbeddingCache, 31 * MIB)
            .expect_err("past the ceiling");
        assert_eq!(refusal.consumer(), CacheConsumer::EmbeddingCache);
        assert_eq!(refusal.requested(), 31 * MIB);
        assert_eq!(refusal.available(), 30 * MIB);
        assert_eq!(
            budget.reserved_bytes(),
            70 * MIB,
            "a refusal changes nothing"
        );
        assert_eq!(budget.reserved_by(CacheConsumer::EmbeddingCache), 0);
        assert!(refusal.to_string().contains("embedding_cache"));
    }

    #[test]
    fn a_reservation_that_exactly_fills_the_ceiling_is_granted() {
        let budget = sensed(10);
        let _grant = budget
            .reserve(CacheConsumer::DerivationInFlight, 10)
            .expect("fills it exactly");
        assert_eq!(budget.headroom_bytes(), Some(0));
    }

    #[test]
    fn a_dropped_grant_returns_its_bytes() {
        let budget = sensed(100 * MIB);
        let grant = budget
            .reserve(CacheConsumer::AidsPageCaches, 80 * MIB)
            .expect("fits");
        assert!(budget
            .reserve(CacheConsumer::AidsPageCaches, 30 * MIB)
            .is_err());
        drop(grant);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.reserved_by(CacheConsumer::AidsPageCaches), 0);
        let _again = budget
            .reserve(CacheConsumer::AidsPageCaches, 30 * MIB)
            .expect("the dropped grant's bytes are available again");
    }

    #[test]
    fn a_reservation_that_would_overflow_is_refused_not_wrapped() {
        let budget = MemoryBudget::from_sensed(None);
        let _held = budget
            .reserve(CacheConsumer::MetadataPageCaches, u64::MAX - 1)
            .expect("an unsensed ceiling counts anything that fits a u64");
        let refusal = budget
            .reserve(CacheConsumer::LlmResponsePageCaches, 2)
            .expect_err("the total would wrap");
        assert_eq!(refusal.available(), 1);
        assert_eq!(budget.reserved_bytes(), u64::MAX - 1);
    }

    #[test]
    fn an_unsensed_ceiling_grants_and_counts() {
        let budget = MemoryBudget::from_sensed(None);
        assert_eq!(budget.ceiling(), Ceiling::Unsensed);
        let _a = budget
            .reserve(CacheConsumer::EmbeddingCache, 1 << 40)
            .expect("nothing to refuse against");
        assert_eq!(budget.reserved_bytes(), 1 << 40);
        assert_eq!(budget.headroom_bytes(), None);
    }

    #[test]
    fn a_zero_reading_is_no_ceiling_rather_than_an_empty_one() {
        assert_eq!(Ceiling::from_sensed(Some(0)), Ceiling::Unsensed);
        assert_eq!(Ceiling::from_sensed(Some(5)).bytes(), Some(5));
    }

    #[test]
    fn consumers_are_counted_apart() {
        let budget = sensed(100 * MIB);
        let _a = budget
            .reserve(CacheConsumer::ApiKeysPageCache, MIB)
            .expect("fits");
        let _b = budget
            .reserve(CacheConsumer::ErasureReceiptsPageCache, 2 * MIB)
            .expect("fits");
        let _c = budget
            .reserve(CacheConsumer::ApiKeysPageCache, MIB)
            .expect("fits");
        assert_eq!(budget.reserved_by(CacheConsumer::ApiKeysPageCache), 2 * MIB);
        assert_eq!(
            budget.reserved_by(CacheConsumer::ErasureReceiptsPageCache),
            2 * MIB
        );
        let total: u64 = CacheConsumer::ALL
            .iter()
            .map(|c| budget.reserved_by(*c))
            .sum();
        assert_eq!(total, budget.reserved_bytes());
    }

    #[test]
    fn every_consumer_has_its_own_slot_and_name() {
        let mut slots: Vec<usize> = CacheConsumer::ALL.iter().map(|c| c.slot()).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots, (0..CacheConsumer::ALL.len()).collect::<Vec<_>>());
        let mut names: Vec<&str> = CacheConsumer::ALL.iter().map(|c| c.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), CacheConsumer::ALL.len());
    }

    #[test]
    fn concurrent_reservations_never_exceed_the_ceiling() {
        let budget = sensed(1000);
        let granted = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let budget = budget.clone();
                    scope.spawn(move || {
                        (0..100)
                            .filter_map(|_| budget.reserve(CacheConsumer::AidsPageCaches, 7).ok())
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("thread"))
                .collect::<Vec<_>>()
        });
        assert_eq!(granted.len(), 1000 / 7);
        assert_eq!(budget.reserved_bytes(), (1000 / 7) * 7);
        drop(granted);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    mod queued {
        use super::*;
        use std::sync::atomic::AtomicBool;
        use std::task::Wake;

        const SLOT: u64 = 10;
        const C: CacheConsumer = CacheConsumer::SpacePublicationPageCaches;

        fn limit(waiters: usize) -> NonZeroUsize {
            NonZeroUsize::new(waiters).expect("positive")
        }

        #[derive(Default)]
        struct Flag(AtomicBool);

        impl Wake for Flag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        impl Flag {
            fn woken(&self) -> bool {
                self.0.swap(false, Ordering::SeqCst)
            }
        }

        fn poll(reservation: &mut QueuedReservation, flag: &Arc<Flag>) -> Option<CacheGrant> {
            let waker = Waker::from(Arc::clone(flag));
            match Pin::new(reservation).poll(&mut Context::from_waker(&waker)) {
                Poll::Ready(grant) => Some(grant),
                Poll::Pending => None,
            }
        }

        struct Unpark(std::thread::Thread);

        impl Wake for Unpark {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }

        fn block_on(mut reservation: QueuedReservation) -> CacheGrant {
            let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
            let mut cx = Context::from_waker(&waker);
            loop {
                if let Poll::Ready(grant) = Pin::new(&mut reservation).poll(&mut cx) {
                    return grant;
                }
                std::thread::park();
            }
        }

        #[test]
        fn a_free_slot_is_granted_without_waiting() {
            let budget = sensed(2 * SLOT);
            let mut reservation = budget.reserve_queued(C, SLOT, limit(1)).expect("queued");
            let flag = Arc::new(Flag::default());
            let grant = poll(&mut reservation, &flag).expect("granted at once");
            assert_eq!(grant.bytes(), SLOT);
            assert_eq!(budget.waiting(), 0);
            assert_eq!(budget.reserved_by(C), SLOT);
        }

        #[test]
        fn a_waiter_proceeds_as_soon_as_a_grant_is_released() {
            let budget = sensed(SLOT);
            let held = budget.reserve(C, SLOT).expect("fills the envelope");
            let flag = Arc::new(Flag::default());
            let mut waiting = budget.reserve_queued(C, SLOT, limit(4)).expect("queued");
            assert!(poll(&mut waiting, &flag).is_none());
            assert_eq!(budget.waiting(), 1);
            assert_eq!(budget.reserved_by(C), SLOT);
            drop(held);
            assert!(flag.woken(), "the release wakes the head waiter");
            let grant = poll(&mut waiting, &flag).expect("granted after the release");
            assert_eq!(grant.bytes(), SLOT);
            assert_eq!(budget.waiting(), 0);
            assert_eq!(budget.reserved_by(C), SLOT);
        }

        #[test]
        fn waiters_are_granted_in_arrival_order() {
            let budget = sensed(SLOT);
            let held = budget.reserve(C, SLOT).expect("fills the envelope");
            let flags: Vec<_> = (0..3).map(|_| Arc::new(Flag::default())).collect();
            let mut waiters: Vec<_> = (0..3)
                .map(|_| budget.reserve_queued(C, SLOT, limit(3)).expect("queued"))
                .collect();
            for (waiter, flag) in waiters.iter_mut().zip(&flags).rev() {
                assert!(poll(waiter, flag).is_none());
            }
            let mut grant = held;
            for index in 0..3 {
                // A later waiter polled first still waits behind the head.
                for later in index + 1..3 {
                    assert!(poll(&mut waiters[later], &flags[later]).is_none());
                }
                drop(grant);
                assert!(flags[index].woken(), "waiter {index} is the head");
                grant = poll(&mut waiters[index], &flags[index]).expect("head is granted");
                assert_eq!(budget.reserved_by(C), SLOT);
            }
            assert_eq!(budget.waiting(), 0);
        }

        #[test]
        fn a_fresh_reservation_queues_behind_waiters_even_when_bytes_are_free() {
            let budget = sensed(SLOT);
            let held = budget.reserve(C, SLOT).expect("fills the envelope");
            let head_flag = Arc::new(Flag::default());
            let mut head = budget.reserve_queued(C, SLOT, limit(2)).expect("queued");
            assert!(poll(&mut head, &head_flag).is_none());
            drop(held);
            let late_flag = Arc::new(Flag::default());
            let mut late = budget.reserve_queued(C, SLOT, limit(2)).expect("queued");
            assert!(poll(&mut late, &late_flag).is_none(), "no barging");
            let grant = poll(&mut head, &head_flag).expect("the head takes the slot");
            drop(grant);
            assert!(late_flag.woken());
            assert!(poll(&mut late, &late_flag).is_some());
        }

        #[test]
        fn a_dropped_waiter_leaves_the_queue_and_reserves_nothing() {
            let budget = sensed(SLOT);
            let held = budget.reserve(C, SLOT).expect("fills the envelope");
            let head_flag = Arc::new(Flag::default());
            let next_flag = Arc::new(Flag::default());
            let mut head = budget.reserve_queued(C, SLOT, limit(2)).expect("queued");
            let mut next = budget.reserve_queued(C, SLOT, limit(2)).expect("queued");
            assert!(poll(&mut head, &head_flag).is_none());
            assert!(poll(&mut next, &next_flag).is_none());
            drop(head);
            assert!(next_flag.woken(), "the next waiter becomes the head");
            assert_eq!(budget.waiting(), 1);
            assert_eq!(budget.reserved_by(C), SLOT);
            drop(next);
            assert_eq!(budget.waiting(), 0);
            assert_eq!(budget.reserved_by(C), SLOT);
            drop(held);
            assert_eq!(budget.reserved_bytes(), 0);
        }

        #[test]
        fn waiters_past_the_bound_are_refused_with_their_cause() {
            let budget = sensed(SLOT);
            let _held = budget.reserve(C, SLOT).expect("fills the envelope");
            let _waiters: Vec<_> = (0..2)
                .map(|_| budget.reserve_queued(C, SLOT, limit(2)).expect("queued"))
                .collect();
            let refusal = budget
                .reserve_queued(C, SLOT, limit(2))
                .expect_err("the queue is full");
            assert_eq!(
                refusal,
                QueueRefusal::Full {
                    consumer: C,
                    waiters: limit(2)
                }
            );
            assert_eq!(budget.waiting(), 2);
            assert_eq!(budget.reserved_by(C), SLOT);
        }

        #[test]
        fn a_reservation_larger_than_the_ceiling_is_refused_rather_than_queued() {
            let budget = sensed(SLOT);
            let refusal = budget
                .reserve_queued(C, SLOT + 1, limit(1))
                .expect_err("no release can grant it");
            assert!(matches!(
                refusal,
                QueueRefusal::ExceedsCeiling(cause) if cause.requested() == SLOT + 1
            ));
            assert_eq!(budget.waiting(), 0);
        }

        #[test]
        fn concurrent_queued_reservations_never_exceed_the_ceiling() {
            const SLOTS: u64 = 3;
            const THREADS: usize = 8;
            const ROUNDS: usize = 200;
            let budget = sensed(SLOTS * SLOT);
            let peak = AtomicU64::new(0);
            std::thread::scope(|scope| {
                for _ in 0..THREADS {
                    scope.spawn(|| {
                        for _ in 0..ROUNDS {
                            let reservation = budget
                                .reserve_queued(C, SLOT, limit(THREADS))
                                .expect("every thread fits the queue");
                            let grant = block_on(reservation);
                            peak.fetch_max(budget.reserved_by(C), Ordering::SeqCst);
                            std::thread::yield_now();
                            drop(grant);
                        }
                    });
                }
            });
            assert!(peak.load(Ordering::SeqCst) <= SLOTS * SLOT);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(budget.waiting(), 0);
        }
    }
}
