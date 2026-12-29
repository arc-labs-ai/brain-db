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

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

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

#[derive(Debug)]
struct Ledger {
    ceiling: Ceiling,
    reserved: AtomicU64,
    by_consumer: [AtomicU64; CacheConsumer::ALL.len()],
    _parent_grant: Option<CacheGrant>,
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
        let limit = self.ledger.ceiling.bytes().unwrap_or(u64::MAX);
        let mut reserved = self.ledger.reserved.load(Ordering::Acquire);
        loop {
            let Some(total) = reserved.checked_add(bytes).filter(|total| *total <= limit) else {
                return Err(CacheRefusal {
                    consumer,
                    requested: bytes,
                    available: limit.saturating_sub(reserved),
                });
            };
            match self.ledger.reserved.compare_exchange_weak(
                reserved,
                total,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(current) => reserved = current,
            }
        }
        self.ledger.by_consumer[consumer.slot()].fetch_add(bytes, Ordering::AcqRel);
        Ok(CacheGrant {
            ledger: Arc::clone(&self.ledger),
            consumer,
            bytes,
        })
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
}
