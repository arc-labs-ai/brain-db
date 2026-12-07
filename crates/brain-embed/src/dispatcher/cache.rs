//! LRU cache for text → vector.
//!
//! Behaviour:
//!
//! - Key = [`cache_key`]`(role, text)` — the retrieval role is part of the
//!   key, so a passage and a query for one surface text are two rows.
//! - Value = `(vector, fingerprint)`.
//! - Fingerprint mismatch on lookup → miss; stale entries are *not*
//!   auto-removed, they age out via LRU.
//! - LRU eviction via the `lru` crate.
//! - Capacity is a byte budget. A budget below one entry disables the
//!   cache entirely, pure passthrough.
//! - Process-wide telemetry folds per-thread hit, miss and eviction
//!   counts and reads occupancy gauges without taking the cache mutex.
//!
//! Wraps any [`Dispatcher`]. Implements `Dispatcher` itself, so
//! it composes cleanly: a `CachingDispatcher` over the configured
//! endpoint's dispatcher is what a shard holds; ops see only the trait.
//!
//! The query side is cached under the caller's own text, not under
//! whatever the provider sends to its model. A provider that marks a query
//! by a request field rather than by a prefix returns a different vector
//! for the same bytes, and the role in the key is what keeps that vector
//! out of passage lookups.
//!
//! `embed_batch` is a pure passthrough: the cache keys on single "cue"
//! texts (via `ENCODE` / `RECALL` / etc.), so a batched call neither
//! reads nor fills it.
//!
//! Size-bound LRU eviction is the only eviction there is. Nothing prunes
//! an entry by age: the `EmbedderCacheEvict` worker runs against a
//! pluggable source that is always the disabled one in production, and
//! no `prune_older_than` exists on this type for it to call.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_telemetry::{per_thread, Gauge, LocalCounter};
use lru::LruCache;
use parking_lot::Mutex;
use tracing::Instrument as _;

use crate::dispatcher::surface::{EmbedBatchFuture, EmbedFuture};
use crate::dispatcher::Dispatcher;
use crate::fingerprint::{cache_key, EmbedRole};
use crate::vector::VECTOR_DIM;

/// One LRU entry.
#[derive(Clone, Copy, Debug)]
struct CachedEmbedding {
    vector: [f32; VECTOR_DIM],
    fingerprint: [u8; 16],
}

/// Bytes the LRU spends on one entry beyond the key and the value.
///
/// Each entry is a heap node carrying `prev` and `next` links, and the lookup
/// table holds a reference to the node's key beside a pointer to the node,
/// with one control byte per slot.
const ENTRY_OVERHEAD_BYTES: usize = 4 * std::mem::size_of::<*const ()>() + 1;

/// Bytes one cached embedding costs this process.
///
/// A caller sizing the cache in bytes gets this many bytes per entry it will
/// hold: the 16-byte key, the vector and the fingerprint of the model that
/// produced it, and the LRU's own per-entry bookkeeping. Published so a caller
/// that needs an exact number of entries can ask for exactly that many bytes.
pub const ENTRY_BYTES: usize =
    std::mem::size_of::<[u8; 16]>() + std::mem::size_of::<CachedEmbedding>() + ENTRY_OVERHEAD_BYTES;

/// Entries a byte budget buys.
///
/// Whole entries only: a budget that does not cover one entry buys none, and
/// a cache of zero entries is a disabled cache rather than one that evicts
/// what it just stored.
#[must_use]
pub const fn entries_for_bytes(capacity_bytes: u64) -> usize {
    let entries = capacity_bytes / ENTRY_BYTES as u64;
    // A budget larger than this machine can address is clamped rather than
    // wrapped: the clamp is a cache that holds everything offered, the wrap is
    // a cache that evicts after a handful of rows.
    if entries > usize::MAX as u64 {
        usize::MAX
    } else {
        entries as usize
    }
}

/// Snapshot of cache counters. Cheap to construct; read without
/// holding the cache mutex (counters are atomics).
#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub size: u64,
}

impl CacheStats {
    /// `hits / (hits + misses)` — `None` when the cache has done no
    /// work (disabled cache or just-created instance).
    #[must_use]
    pub fn hit_rate(&self) -> Option<f64> {
        let total = self.hits + self.misses;
        if total == 0 {
            None
        } else {
            #[allow(clippy::cast_precision_loss)]
            Some(self.hits as f64 / total as f64)
        }
    }
}

/// A scrape of the cue cache's occupancy, budget, and counters.
#[derive(Debug, Clone, Copy)]
pub struct CacheMeterSnapshot {
    entries: u64,
    bytes: u64,
    limit_bytes: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl CacheMeterSnapshot {
    /// Returns the sampled entry count with no additional work.
    pub fn entries(&self) -> u64 {
        self.entries
    }

    /// Returns the sampled occupied bytes with no additional work.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Returns the sampled configured byte budget with no additional work.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Returns the folded cache hit count with no additional work.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the folded cache miss count with no additional work.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Returns the folded capacity eviction count with no additional work.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }
}

#[derive(Default)]
struct CacheEvents {
    hits: LocalCounter,
    misses: LocalCounter,
    evictions: LocalCounter,
}

per_thread!(static CACHE_EVENTS: CacheEvents);

struct CacheGauges {
    entries: Gauge,
    bytes: Gauge,
    limit_bytes: Gauge,
}

impl CacheGauges {
    const fn new() -> Self {
        Self {
            entries: Gauge::new(),
            bytes: Gauge::new(),
            limit_bytes: Gauge::new(),
        }
    }

    #[inline]
    fn set_occupancy(&self, entries: usize) {
        self.entries.set(entries as i64);
        self.bytes.set((entries as u64 * ENTRY_BYTES as u64) as i64);
    }

    fn snapshot(&self) -> CacheMeterSnapshot {
        // Signed gauge storage preserves all bits of the unsigned measurements.
        CacheMeterSnapshot {
            entries: self.entries.get() as u64,
            bytes: self.bytes.get() as u64,
            limit_bytes: self.limit_bytes.get() as u64,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }
}

static CACHE_GAUGES: CacheGauges = CacheGauges::new();

/// Read the process-wide cue cache meter without taking the cache lock.
/// Returns zeros when telemetry is disabled. Otherwise, samples gauges and
/// counters independently and visits one slot per registered writer thread.
#[must_use]
pub fn cache_meter() -> CacheMeterSnapshot {
    CACHE_EVENTS.fold(CACHE_GAUGES.snapshot(), |mut snapshot, slot| {
        snapshot.hits = snapshot.hits.wrapping_add(slot.hits.get());
        snapshot.misses = snapshot.misses.wrapping_add(slot.misses.get());
        snapshot.evictions = snapshot.evictions.wrapping_add(slot.evictions.get());
        snapshot
    })
}

/// LRU-cached wrapper around any [`Dispatcher`]. Generic so the inner
/// dispatcher's methods inline into the miss path.
pub struct CachingDispatcher<D: Dispatcher> {
    inner: D,
    /// `None` when the budget does not cover one entry — cache disabled,
    /// pure passthrough.
    #[allow(clippy::type_complexity)]
    state: Option<Arc<Mutex<LruCache<[u8; 16], CachedEmbedding>>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    #[cfg(test)]
    gauges: CacheGauges,
}

impl<D: Dispatcher> CachingDispatcher<D> {
    /// Wrap `inner` with an LRU bounded to `capacity_bytes`.
    ///
    /// The budget is resident bytes, not rows: it is divided by
    /// [`ENTRY_BYTES`] and the cache holds that many entries. A budget under
    /// one entry disables the cache entirely.
    #[must_use]
    pub fn new(inner: D, capacity_bytes: u64) -> Self {
        let state = NonZeroUsize::new(entries_for_bytes(capacity_bytes))
            .map(|cap| Arc::new(Mutex::new(LruCache::new(cap))));
        let cache = Self {
            inner,
            state,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            #[cfg(test)]
            gauges: CacheGauges::new(),
        };
        cache.gauges().limit_bytes.set(capacity_bytes as i64);
        cache
    }

    #[cfg(not(test))]
    #[inline]
    fn gauges(&self) -> &CacheGauges {
        &CACHE_GAUGES
    }

    #[cfg(test)]
    fn gauges(&self) -> &CacheGauges {
        &self.gauges
    }

    /// Read the current counters. Atomic load; does not contend the
    /// cache mutex (size is computed under the lock).
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        let size = self.state.as_ref().map_or(0, |s| s.lock().len() as u64);
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            size,
        }
    }

    /// Drop every entry. Useful after a model migration or for tests.
    /// Has no effect when the cache is disabled.
    pub fn clear(&self) {
        if let Some(state) = &self.state {
            let mut guard = state.lock();
            guard.clear();
            self.gauges().set_occupancy(0);
        }
    }

    /// Borrow the wrapped inner dispatcher. Escape hatch for callers
    /// that need to bypass the cache (e.g. forced re-embed during
    /// migration).
    #[must_use]
    pub fn inner(&self) -> &D {
        &self.inner
    }

    /// Send `text` to the inner dispatcher on the side `role` names.
    fn dispatch<'a>(&'a self, role: EmbedRole, text: &'a str) -> EmbedFuture<'a> {
        match role {
            EmbedRole::Passage => self.inner.embed(text),
            EmbedRole::Query => self.inner.embed_query(text),
        }
    }

    /// Answer `text` on the side `role` names, from the cache when the
    /// stored vector came from the model now in force.
    fn cached<'a>(&'a self, role: EmbedRole, text: &'a str) -> EmbedFuture<'a> {
        let span = tracing::info_span!("brain.embed");
        Box::pin(
            async move {
                // Disabled cache: pure passthrough.
                let Some(state) = &self.state else {
                    return self.dispatch(role, text).await;
                };

                let key = cache_key(role, text);
                let current_fp = self.inner.fingerprint();

                // Hit path. `peek` doesn't bump LRU — we promote only on
                // confirmed hits below.
                {
                    let _cache_span = tracing::info_span!("brain.embedder.cache_lookup").entered();
                    let mut guard = state.lock();
                    if let Some(entry) = guard.peek(&key) {
                        if entry.fingerprint == current_fp {
                            let vector = entry.vector;
                            // Bump to MRU on a real hit.
                            guard.get(&key);
                            drop(guard);
                            self.hits.fetch_add(1, Ordering::Relaxed);
                            CACHE_EVENTS.with(|slot| slot.hits.inc());
                            return Ok(vector);
                        }
                        // Fingerprint mismatch: fall through as miss. Don't
                        // delete — stale entries age out via LRU.
                    }
                }

                // Miss path. The cache mutex is never held across the call
                // into the inner dispatcher, which may reach a model over
                // the network.
                self.misses.fetch_add(1, Ordering::Relaxed);
                CACHE_EVENTS.with(|slot| slot.misses.inc());
                let vector = self.dispatch(role, text).await?;
                let entry = CachedEmbedding {
                    vector,
                    fingerprint: current_fp,
                };
                {
                    let mut guard = state.lock();
                    // `push` returns `Some((evicted_key, evicted_value))`
                    // when a capacity-driven eviction happens. (`put` would
                    // only return the old value on same-key overwrite — not
                    // what we want to count here.)
                    if let Some((evicted_key, _)) = guard.push(key, entry) {
                        // Skip the "same-key overwrite" case: `push` returns
                        // the old entry then too, but we don't want to count
                        // it as an eviction.
                        if evicted_key != key {
                            self.evictions.fetch_add(1, Ordering::Relaxed);
                            CACHE_EVENTS.with(|slot| slot.evictions.inc());
                        }
                    }
                    self.gauges().set_occupancy(guard.len());
                }
                Ok(vector)
            }
            .instrument(span),
        )
    }
}

impl<D: Dispatcher> Dispatcher for CachingDispatcher<D> {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.cached(EmbedRole::Passage, text)
    }

    /// Pure passthrough; cache covers cues (single texts).
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.inner.embed_batch(texts)
    }

    /// Pure passthrough on the same terms as [`Self::embed_batch`], and
    /// answered by the inner dispatcher's own query path — so whatever marks
    /// a query for that provider is applied exactly once.
    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.inner.embed_query_batch(texts)
    }

    fn query_prefix(&self) -> &str {
        self.inner.query_prefix()
    }

    fn query_is_symmetric(&self) -> bool {
        self.inner.query_is_symmetric()
    }

    /// Cached under the caller's text on the query side, and answered by
    /// the inner dispatcher's own query path on a miss — so whatever marks
    /// a query for that provider is applied exactly once.
    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        // A provider whose two sides are one vector shares ONE row for both,
        // so a text already embedded as a passage answers a later query for
        // it without reaching the provider again. A provider that marks its
        // query side keeps the sides in separate rows.
        let role = if self.inner.query_is_symmetric() {
            EmbedRole::Passage
        } else {
            EmbedRole::Query
        };
        self.cached(role, text)
    }

    /// The wrapped provider's bound, not this decorator's. The cache runs no
    /// model of its own, and a shard holds the cache rather than the provider
    /// behind it; answering with anything but the inner number would admit
    /// passes against a bound the thing actually running them never stated.
    fn max_concurrent_passes(&self) -> usize {
        self.inner.max_concurrent_passes()
    }

    /// The wrapped provider's answer. A hit is served from memory and
    /// occupies nobody; a miss runs the provider's pass, so what a caller
    /// must protect its reactor from is whatever that provider does.
    fn occupies_calling_thread(&self) -> bool {
        self.inner.occupies_calling_thread()
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.inner.fingerprint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EmbedError;
    use futures_lite::future::block_on;
    use std::sync::atomic::AtomicU64;

    /// Mock dispatcher that counts calls and returns a deterministic
    /// vector per (text, fingerprint). Lets us assert exactly how
    /// many times the cache called through.
    struct CountingMock {
        fp: [u8; 16],
        calls: AtomicU64,
    }

    impl CountingMock {
        fn new(fp: [u8; 16]) -> Self {
            Self {
                fp,
                calls: AtomicU64::new(0),
            }
        }
        fn calls(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }
        fn vector_for(&self, text: &str) -> [f32; VECTOR_DIM] {
            let mut v = [0.0f32; VECTOR_DIM];
            // Encode the first 4 bytes of the text + first byte of
            // fp into the vector so different inputs are
            // distinguishable.
            let bytes = text.as_bytes();
            for (i, slot) in v.iter_mut().take(8).enumerate() {
                *slot = *bytes.get(i).unwrap_or(&0) as f32;
            }
            v[VECTOR_DIM - 1] = self.fp[0] as f32;
            v
        }
    }

    impl Dispatcher for CountingMock {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Ok(self.vector_for(text))
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.calls.fetch_add(texts.len() as u64, Ordering::Relaxed);
                Ok(texts.iter().map(|t| self.vector_for(t)).collect())
            })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            self.fp
        }
    }

    fn fp(b: u8) -> [u8; 16] {
        [b; 16]
    }

    /// A shard holds the cache, not the provider behind it, and asks the
    /// thing it holds how many passes it may run. A decorator answering for
    /// itself would admit a network provider's requests against the local
    /// blocking pool's width, or hold a local model to a network bound.
    #[test]
    fn the_cache_reports_the_wrapped_providers_pass_bound() {
        struct Wide;
        impl Dispatcher for Wide {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn max_concurrent_passes(&self) -> usize {
                64
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let cached = CachingDispatcher::new(Wide, 1 << 20);
        assert_eq!(cached.max_concurrent_passes(), 64);
        assert_eq!(
            cached.max_concurrent_passes(),
            cached.inner().max_concurrent_passes(),
        );
    }

    /// Whether a pass occupies the calling thread is the wrapped provider's
    /// answer too. A cache in front of a network provider that answered for
    /// itself would send every miss to a blocking lane it never needed; one
    /// in front of a local model would stall the shard's reactor for the
    /// length of every miss.
    #[test]
    fn the_cache_reports_the_wrapped_providers_thread_occupancy() {
        struct Hosted;
        impl Dispatcher for Hosted {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async { Ok([0.0; VECTOR_DIM]) })
            }
            fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn occupies_calling_thread(&self) -> bool {
                false
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let hosted = CachingDispatcher::new(Hosted, 1 << 20);
        assert!(!hosted.occupies_calling_thread());
        let local = CachingDispatcher::new(CountingMock::new(fp(1)), 1 << 20);
        assert!(
            local.occupies_calling_thread(),
            "a provider that occupies the thread must not be hidden by the cache",
        );
    }

    /// A byte budget that holds exactly `entries` entries.
    fn room_for(entries: u64) -> u64 {
        entries * ENTRY_BYTES as u64
    }

    #[test]
    fn miss_then_hit_counts_one_inner_call() {
        let mock = CountingMock::new(fp(0x11));
        let cache = CachingDispatcher::new(mock, room_for(10));

        let v1 = block_on(cache.embed("hello")).unwrap();
        let v2 = block_on(cache.embed("hello")).unwrap();
        assert_eq!(v1, v2);
        assert_eq!(cache.inner().calls(), 1, "second call must hit cache");

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.size, 1);
        assert!((stats.hit_rate().unwrap() - 0.5).abs() < 1e-9);
    }

    /// An empty query prefix is not a claim of symmetry: a provider that has
    /// not declared its two sides identical keeps them in separate rows and
    /// is reached once for each.
    #[test]
    fn an_empty_prefix_alone_does_not_share_the_row() {
        let cache = CachingDispatcher::new(CountingMock::new(fp(0x41)), room_for(10));
        block_on(cache.embed("cue")).unwrap();
        block_on(cache.embed_query("cue")).unwrap();
        assert_eq!(
            cache.inner().calls(),
            2,
            "an undeclared provider's two sides must be fetched apart",
        );
        assert_eq!(cache.stats().size, 2, "and must occupy two rows");
    }

    /// A provider whose two sides are one vector shares a single row, so a
    /// text embedded as a passage answers a later query for it without
    /// reaching the provider again.
    #[test]
    fn a_symmetric_provider_answers_a_query_from_the_passage_row() {
        struct Symmetric {
            calls: AtomicU64,
        }
        impl Dispatcher for Symmetric {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async move {
                    self.calls.fetch_add(1, Ordering::Relaxed);
                    Ok([0.5f32; VECTOR_DIM])
                })
            }
            fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(texts.iter().map(|_| [0.5f32; VECTOR_DIM]).collect()) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn query_is_symmetric(&self) -> bool {
                true
            }
            fn fingerprint(&self) -> [u8; 16] {
                [7; 16]
            }
        }

        let cache = CachingDispatcher::new(
            Symmetric {
                calls: AtomicU64::new(0),
            },
            room_for(10),
        );
        let passage = block_on(cache.embed("cue")).unwrap();
        let query = block_on(cache.embed_query("cue")).unwrap();
        assert_eq!(passage, query);
        assert_eq!(
            cache.inner().calls.load(Ordering::Relaxed),
            1,
            "a symmetric provider must be reached once for both sides",
        );
        assert_eq!(cache.stats().size, 1, "and both sides share one row");
    }

    #[test]
    fn distinct_texts_all_miss() {
        let mock = CountingMock::new(fp(0x22));
        let cache = CachingDispatcher::new(mock, room_for(10));
        for t in ["a", "b", "c", "d"] {
            block_on(cache.embed(t)).unwrap();
        }
        assert_eq!(cache.inner().calls(), 4);
        assert_eq!(cache.stats().misses, 4);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().size, 4);
    }

    #[test]
    fn capacity_enforced_via_lru_eviction() {
        let mock = CountingMock::new(fp(0x33));
        let cache = CachingDispatcher::new(mock, room_for(2));

        block_on(cache.embed("a")).unwrap(); // [a]
        block_on(cache.embed("b")).unwrap(); // [b, a]
        block_on(cache.embed("c")).unwrap(); // [c, b]  — `a` evicted
        block_on(cache.embed("a")).unwrap(); // miss again, [a, c] — `b` evicted

        let stats = cache.stats();
        assert_eq!(stats.size, 2, "cache must respect capacity");
        // 4 distinct keys all missed; the re-fetch of "a" also missed
        // because it had been evicted.
        assert_eq!(stats.misses, 4);
        assert_eq!(stats.hits, 0);
        assert!(stats.evictions >= 2, "evictions = {}", stats.evictions);
    }

    #[test]
    fn a_budget_under_one_entry_disables_entirely() {
        let mock = CountingMock::new(fp(0x44));
        let cache = CachingDispatcher::new(mock, ENTRY_BYTES as u64 - 1);

        block_on(cache.embed("x")).unwrap();
        block_on(cache.embed("x")).unwrap();
        block_on(cache.embed("x")).unwrap();

        // Every call must go to the inner dispatcher.
        assert_eq!(cache.inner().calls(), 3);
        let stats = cache.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.size, 0);
        assert!(stats.hit_rate().is_none());
    }

    #[test]
    fn fingerprint_change_makes_lookup_miss() {
        // A stored vector carries the fingerprint of the model that
        // produced it. A cache sitting in front of a different model must
        // treat that row as absent rather than answer with another model's
        // vector, which the index would then accept as its own.
        let cache = CachingDispatcher::new(CountingMock::new(fp(0x55)), room_for(4));
        let v_a = block_on(cache.embed("ping")).unwrap();
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 1);

        let cache_b = CachingDispatcher::new(CountingMock::new(fp(0x56)), room_for(4));
        if let Some(state) = &cache_b.state {
            state.lock().put(
                cache_key(EmbedRole::Passage, "ping"),
                CachedEmbedding {
                    vector: v_a,
                    fingerprint: fp(0x55), // STALE
                },
            );
        }

        let v_b = block_on(cache_b.embed("ping")).unwrap();
        // The stale entry must NOT be returned — it has a different fp.
        assert_ne!(v_a, v_b, "stale fp entry must not satisfy lookup");
        let stats = cache_b.stats();
        assert_eq!(stats.hits, 0, "fingerprint mismatch counts as miss");
        assert_eq!(stats.misses, 1);
        // The miss path overwrote the stale entry, so size stays 1.
        assert_eq!(stats.size, 1);
    }

    #[test]
    fn clear_drops_entries() {
        let cache = CachingDispatcher::new(CountingMock::new(fp(0x77)), room_for(10));
        block_on(cache.embed("a")).unwrap();
        block_on(cache.embed("b")).unwrap();
        assert_eq!(cache.stats().size, 2);
        cache.clear();
        assert_eq!(cache.stats().size, 0);
        // Counters survive clear — they're observability, not state.
        let stats = cache.stats();
        assert_eq!(stats.misses, 2);
    }

    #[test]
    fn batch_is_passthrough_and_uncached() {
        let cache = CachingDispatcher::new(CountingMock::new(fp(0x88)), room_for(10));
        let out = block_on(cache.embed_batch(&["a", "b", "c"])).unwrap();
        assert_eq!(out.len(), 3);
        // Batch is a passthrough; the cache should be untouched.
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().size, 0);
        // The mock should see 3 batched calls (passthrough).
        assert_eq!(cache.inner().calls(), 3);

        // A subsequent single embed for "a" must still miss — the
        // batch did NOT populate the cache.
        block_on(cache.embed("a")).unwrap();
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);
    }

    /// A provider with four distinct paths — passage single, passage batch,
    /// query single, query batch — each answering with its own lane and
    /// counting its own calls. Which lane a vector carries is which path the
    /// cache reached.
    struct FourWayMock {
        passage_calls: AtomicU64,
        passage_batch_calls: AtomicU64,
        query_calls: AtomicU64,
        query_batch_calls: AtomicU64,
    }

    const FOUR_WAY_PASSAGE: f32 = 1.0;
    const FOUR_WAY_PASSAGE_BATCH: f32 = 2.0;
    const FOUR_WAY_QUERY: f32 = 3.0;
    const FOUR_WAY_QUERY_BATCH: f32 = 4.0;

    impl FourWayMock {
        fn new() -> Self {
            Self {
                passage_calls: AtomicU64::new(0),
                passage_batch_calls: AtomicU64::new(0),
                query_calls: AtomicU64::new(0),
                query_batch_calls: AtomicU64::new(0),
            }
        }
        /// `(passage, passage_batch, query, query_batch)`.
        fn counts(&self) -> (u64, u64, u64, u64) {
            (
                self.passage_calls.load(Ordering::Relaxed),
                self.passage_batch_calls.load(Ordering::Relaxed),
                self.query_calls.load(Ordering::Relaxed),
                self.query_batch_calls.load(Ordering::Relaxed),
            )
        }
        fn lane(value: f32) -> [f32; VECTOR_DIM] {
            let mut v = [0.0_f32; VECTOR_DIM];
            v[0] = value;
            v
        }
    }

    impl Dispatcher for FourWayMock {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.passage_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Self::lane(FOUR_WAY_PASSAGE))
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.passage_batch_calls.fetch_add(1, Ordering::Relaxed);
                Ok(vec![Self::lane(FOUR_WAY_PASSAGE_BATCH); texts.len()])
            })
        }
        fn embed_query<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.query_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Self::lane(FOUR_WAY_QUERY))
            })
        }
        fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.query_batch_calls.fetch_add(1, Ordering::Relaxed);
                Ok(vec![Self::lane(FOUR_WAY_QUERY_BATCH); texts.len()])
            })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0x4F; 16]
        }
    }

    /// A query batch is answered by the wrapped provider's QUERY batch path.
    /// Routing it to the passage batch instead returns passage vectors for
    /// cues — vectors in the wrong space, which score plausibly and nothing
    /// downstream can detect.
    #[test]
    fn a_query_batch_reaches_the_inner_query_path() {
        let cache = CachingDispatcher::new(FourWayMock::new(), room_for(10));
        let out = block_on(cache.embed_query_batch(&["who owns billing", "ship date"])).unwrap();

        assert_eq!(out.len(), 2, "one vector per cue");
        for v in &out {
            assert_eq!(
                v[0], FOUR_WAY_QUERY_BATCH,
                "a query batch must not be answered from the passage batch path",
            );
        }
        assert_eq!(
            cache.inner().counts(),
            (0, 0, 0, 1),
            "exactly one call, on the query batch path",
        );
    }

    /// The passage batch stays on the passage path, so the two batch sides
    /// are not one path with two names.
    #[test]
    fn a_passage_batch_reaches_the_inner_passage_path() {
        let cache = CachingDispatcher::new(FourWayMock::new(), room_for(10));
        let out = block_on(cache.embed_batch(&["priya works at stripe"])).unwrap();

        assert_eq!(out.len(), 1);
        assert_eq!(out[0][0], FOUR_WAY_PASSAGE_BATCH);
        assert_eq!(cache.inner().counts(), (0, 1, 0, 0));
    }

    /// A query batch is a passthrough: it neither reads the cue cache nor
    /// fills it, so a later single query for a text the batch covered still
    /// reaches the provider.
    #[test]
    fn a_query_batch_leaves_the_cue_cache_empty() {
        let cache = CachingDispatcher::new(FourWayMock::new(), room_for(10));
        block_on(cache.embed_query_batch(&["who owns billing", "ship date"])).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.size, 0, "a batch fills no rows");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0, "a batch is not a lookup");

        // The same cue, now as a single query: the provider is reached again.
        let single = block_on(cache.embed_query("who owns billing")).unwrap();
        assert_eq!(single[0], FOUR_WAY_QUERY, "answered on the query side");
        assert_eq!(
            cache.inner().counts(),
            (0, 0, 1, 1),
            "the batch left nothing for the single query to read",
        );
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().size, 1);

        // That single query DID fill a row; a repeat is served from it.
        let repeat = block_on(cache.embed_query("who owns billing")).unwrap();
        assert_eq!(repeat[0], FOUR_WAY_QUERY);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(
            cache.inner().counts(),
            (0, 0, 1, 1),
            "the cached cue must not reach the provider twice",
        );

        // And a cached single query does not satisfy a later batch either.
        let again = block_on(cache.embed_query_batch(&["who owns billing"])).unwrap();
        assert_eq!(again[0][0], FOUR_WAY_QUERY_BATCH);
        assert_eq!(
            cache.inner().counts(),
            (0, 0, 1, 2),
            "a batch never reads the cue cache",
        );
    }

    /// A provider that marks the query side by a request field rather than
    /// by text: `embed_query` and `embed` are handed identical bytes and
    /// answer with different vectors, and it reports no query prefix.
    struct SidedMock {
        passage_calls: AtomicU64,
        query_calls: AtomicU64,
    }

    impl SidedMock {
        fn new() -> Self {
            Self {
                passage_calls: AtomicU64::new(0),
                query_calls: AtomicU64::new(0),
            }
        }
        fn counts(&self) -> (u64, u64) {
            (
                self.passage_calls.load(Ordering::Relaxed),
                self.query_calls.load(Ordering::Relaxed),
            )
        }
    }

    const PASSAGE_LANE: f32 = 1.0;
    const QUERY_LANE: f32 = 2.0;

    impl Dispatcher for SidedMock {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.passage_calls.fetch_add(1, Ordering::Relaxed);
                let mut v = [0.0_f32; VECTOR_DIM];
                v[0] = PASSAGE_LANE;
                Ok(v)
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn embed_query<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.query_calls.fetch_add(1, Ordering::Relaxed);
                let mut v = [0.0_f32; VECTOR_DIM];
                v[0] = QUERY_LANE;
                Ok(v)
            })
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0x99; 16]
        }
    }

    /// One surface text is two cache rows, and each row is filled from its
    /// own side of the provider. A provider whose query prefix is empty
    /// still gets the separation: a cache that keyed on the text alone
    /// would answer a passage lookup with a query vector, which the index
    /// would store as if it were a passage and nothing downstream could
    /// detect.
    #[test]
    fn query_and_passage_are_separate_rows_without_a_prefix() {
        let cache = CachingDispatcher::new(SidedMock::new(), room_for(10));
        assert_eq!(
            cache.query_prefix(),
            "",
            "this provider marks queries without touching the text",
        );

        let passage = block_on(cache.embed("priya works at stripe")).unwrap();
        let query = block_on(cache.embed_query("priya works at stripe")).unwrap();
        assert_eq!(passage[0], PASSAGE_LANE);
        assert_eq!(query[0], QUERY_LANE, "the query row holds a query vector");

        let stats = cache.stats();
        assert_eq!(stats.misses, 2, "neither side satisfied the other");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.size, 2, "one text, two rows");
        assert_eq!(cache.inner().counts(), (1, 1));

        // Both rows are live and each answers only its own side.
        let passage_again = block_on(cache.embed("priya works at stripe")).unwrap();
        let query_again = block_on(cache.embed_query("priya works at stripe")).unwrap();
        assert_eq!(passage_again[0], PASSAGE_LANE);
        assert_eq!(query_again[0], QUERY_LANE);
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(
            cache.inner().counts(),
            (1, 1),
            "both sides were answered from cache",
        );
    }

    /// An error from the inner dispatcher is not cached: the next call
    /// tries the model again rather than being refused from a row.
    #[test]
    fn a_failed_embed_leaves_no_row() {
        struct Failing;
        impl Dispatcher for Failing {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async {
                    Err(EmbedError::ProviderTransport {
                        provider: "failing",
                        detail: "nope".to_owned(),
                    })
                })
            }
            fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                Box::pin(async {
                    Err(EmbedError::ProviderTransport {
                        provider: "failing",
                        detail: "nope".to_owned(),
                    })
                })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let cache = CachingDispatcher::new(Failing, room_for(10));
        assert!(block_on(cache.embed("x")).is_err());
        assert_eq!(cache.stats().size, 0);
        assert!(block_on(cache.embed("x")).is_err());
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.stats().hits, 0);
    }

    #[test]
    fn a_byte_budget_buys_whole_entries() {
        // The budget is resident bytes, and what the cache holds is that
        // budget divided by what one entry costs.
        assert_eq!(entries_for_bytes(room_for(1)), 1);
        assert_eq!(entries_for_bytes(room_for(1_000)), 1_000);
        // A budget that does not cover one entry buys none.
        assert_eq!(entries_for_bytes(ENTRY_BYTES as u64 - 1), 0);
        assert_eq!(entries_for_bytes(0), 0);
        // A partial entry is not held.
        assert_eq!(entries_for_bytes(room_for(3) + ENTRY_BYTES as u64 / 2), 3);
    }

    #[test]
    fn an_entry_costs_the_vector_the_fingerprint_the_key_and_the_links() {
        // 1024 f32s and a 16-byte fingerprint is what a row stores; the key and
        // the LRU's own bookkeeping are what holding it costs on top.
        assert_eq!(
            ENTRY_BYTES,
            VECTOR_DIM * 4 + 16 + 16 + ENTRY_OVERHEAD_BYTES,
            "an entry is the vector, the fingerprint, the key and the links"
        );
    }

    #[test]
    fn an_implausible_budget_does_not_wrap_the_entry_count() {
        assert_eq!(
            entries_for_bytes(u64::MAX),
            (u64::MAX / ENTRY_BYTES as u64) as usize
        );
    }

    #[test]
    fn a_budget_bounds_what_the_cache_holds() {
        // Five entries' worth of budget, six distinct texts: the cache never
        // holds more than the budget covers.
        let cache = CachingDispatcher::new(CountingMock::new(fp(0x88)), room_for(5));
        for t in ["a", "b", "c", "d", "e", "f"] {
            block_on(cache.embed(t)).unwrap();
        }
        assert_eq!(cache.stats().size, 5);
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn cache_meter_tracks_occupancy_and_counters() {
        fn thread_counts() -> (u64, u64, u64) {
            let mut counts = (0, 0, 0);
            CACHE_EVENTS.with(|slot| {
                counts = (slot.hits.get(), slot.misses.get(), slot.evictions.get());
            });
            counts
        }

        let enabled = brain_telemetry::ENABLED;
        for capacity in [1, 4] {
            let (hits, misses, evictions) = thread_counts();
            let limit_bytes = room_for(capacity) + 1;
            let cache = CachingDispatcher::new(CountingMock::new(fp(0x88)), limit_bytes);
            for text in ["a", "a", "b", "c", "d", "e"] {
                block_on(cache.embed(text)).unwrap();
                let stats = cache.stats();
                let meter = cache.gauges().snapshot();
                assert_eq!(meter.entries(), if enabled { stats.size } else { 0 });
                assert_eq!(meter.bytes(), meter.entries() * ENTRY_BYTES as u64);
                assert_eq!(meter.limit_bytes(), if enabled { limit_bytes } else { 0 });
                let (current_hits, current_misses, current_evictions) = thread_counts();
                assert_eq!(
                    (
                        current_hits.wrapping_sub(hits),
                        current_misses.wrapping_sub(misses),
                        current_evictions.wrapping_sub(evictions),
                    ),
                    if enabled {
                        (stats.hits, stats.misses, stats.evictions)
                    } else {
                        (0, 0, 0)
                    }
                );
            }
            assert_eq!(cache.stats().evictions, 5 - capacity);
            cache.clear();
            let meter = cache.gauges().snapshot();
            assert_eq!((meter.entries(), meter.bytes()), (0, 0));
        }

        if !enabled {
            let meter = cache_meter();
            assert_eq!(
                (
                    meter.entries(),
                    meter.bytes(),
                    meter.limit_bytes(),
                    meter.hits(),
                    meter.misses(),
                    meter.evictions(),
                ),
                (0, 0, 0, 0, 0, 0)
            );
        }
    }
}
