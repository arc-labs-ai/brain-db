//! The cue cache: text → vector, shared by every dispatcher of a process and
//! partitioned by the scope that produced each vector.
//!
//! Behaviour:
//!
//! - [`CueCache`] is the shared store. Its key is `(scope, role, text)`: a
//!   16-byte digest of the [`DispatcherScope`] beside [`cache_key`]`(role,
//!   text)`, so a passage and a query for one surface text are two rows, and
//!   one text cued by two scopes is two rows.
//! - [`CachingDispatcher`] is one scope's view of that store. A lookup reads
//!   only rows its own scope wrote: one tenant's cues are never answered from
//!   another tenant's rows, nor from the operator's, and a tenant whose
//!   credential is re-registered is a new scope that starts cold.
//! - Value = `(vector, fingerprint)`. Fingerprint mismatch on lookup → miss;
//!   stale entries are *not* auto-removed, they age out via LRU.
//! - Capacity is a byte budget for the whole store, every scope together.
//!   A budget below one entry disables the cache entirely, pure passthrough.
//! - The store is striped: each stripe is its own LRU behind its own lock,
//!   and a key always lands in the same stripe. The stripes' capacities sum
//!   to at most the budget, so the bound holds whatever stripe a key lands
//!   in. LRU order is kept per stripe.
//! - Hit / miss / eviction counters live on the view, so each scope counts
//!   its own; they are `AtomicU64` so observers never take a stripe lock.
//! - Process-wide telemetry folds per-thread hit, miss and eviction
//!   counts and reads occupancy gauges without taking a stripe lock.
//!
//! A view wraps any [`Dispatcher`] and implements `Dispatcher` itself, so it
//! composes cleanly: a shard holds the operator view over the configured
//! endpoint, a tenant's dispatcher is a tenant view over that tenant's
//! endpoint; ops see only the trait.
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

/// Where one cached vector lives: the scope that produced it, and the role
/// and text it was produced for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CueKey {
    /// [`DispatcherScope::digest`] of the view that filled the row.
    scope: [u8; 16],
    /// [`cache_key`] of the role and the text.
    text: [u8; 16],
}

impl CueKey {
    /// The stripe this key lives in, out of `stripes`.
    fn stripe(&self, stripes: usize) -> usize {
        let text = u64::from_le_bytes(self.text[..8].try_into().expect("a 16-byte digest"));
        let scope = u64::from_le_bytes(self.scope[..8].try_into().expect("a 16-byte digest"));
        // The modulus is below `usize::MAX`, so the remainder fits.
        #[allow(clippy::cast_possible_truncation)]
        let stripe = ((text ^ scope) % stripes as u64) as usize;
        stripe
    }
}

/// Whose cues a [`CachingDispatcher`] answers.
///
/// Rows are keyed by scope, so a view never reads a row another scope
/// filled.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DispatcherScope {
    /// The deployment's own embedder, on the operator's key.
    Operator,
    /// A tenant embedding on its own registered credential. The
    /// credential's space and registration instant are part of the scope,
    /// so a space-level and a namespace-level credential never share rows,
    /// and a rotated credential is a different scope and reads none of its
    /// predecessor's rows.
    Tenant {
        /// The tenant's namespace.
        namespace: String,
        /// The space the credential is registered on; `None` for a
        /// credential registered on the namespace as a whole.
        space: Option<[u8; 16]>,
        /// When the credential in force was registered, in Unix nanoseconds.
        credential_registered_at: u64,
    },
}

impl DispatcherScope {
    /// The 16-byte digest a row filled under this scope is keyed by.
    ///
    /// Each variant hashes under its own domain, and the namespace and the
    /// space are each length-prefixed (an absent space is length zero), so no
    /// two distinct scopes share an encoding.
    fn digest(&self) -> [u8; 16] {
        let mut hasher = blake3::Hasher::new();
        match self {
            Self::Operator => {
                hasher.update(b"cue-scope:operator");
            }
            Self::Tenant {
                namespace,
                space,
                credential_registered_at,
            } => {
                hasher.update(b"cue-scope:tenant:");
                hasher.update(&(namespace.len() as u64).to_le_bytes());
                hasher.update(namespace.as_bytes());
                let space: &[u8] = space.as_ref().map_or(&[], |space| space.as_slice());
                hasher.update(&(space.len() as u64).to_le_bytes());
                hasher.update(space);
                hasher.update(&credential_registered_at.to_le_bytes());
            }
        }
        hasher.finalize().as_bytes()[..16]
            .try_into()
            .expect("invariant: BLAKE3 digest is 32 bytes, so the 16-byte prefix exists")
    }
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
/// hold: the 32-byte scope-and-text key, the vector and the fingerprint of the
/// model that produced it, and the LRU's own per-entry bookkeeping. Published
/// so a caller that needs an exact number of entries can ask for exactly that
/// many bytes.
pub const ENTRY_BYTES: usize =
    std::mem::size_of::<CueKey>() + std::mem::size_of::<CachedEmbedding>() + ENTRY_OVERHEAD_BYTES;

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

/// Stripes a cue cache shared by `shards` shards is split into.
///
/// One stripe per shard, rounded up to a power of two, so shards cueing at
/// once mostly take different locks and no lock is crossed by every shard.
/// Zero shards is read as the one shard that must exist.
#[must_use]
pub fn stripes_for_shards(shards: usize) -> NonZeroUsize {
    NonZeroUsize::new(shards.max(1).next_power_of_two()).unwrap_or(NonZeroUsize::MIN)
}

/// The byte-bounded, striped store every [`CachingDispatcher`] view of one
/// process shares.
pub struct CueCache {
    /// Empty when the budget does not cover one entry — cache disabled.
    #[allow(clippy::type_complexity)]
    stripes: Box<[Mutex<LruCache<CueKey, CachedEmbedding>>]>,
    /// The entries the stripes hold between them at most.
    capacity: usize,
    /// The configured byte budget this store reports to the cache meter.
    limit_bytes: u64,
    #[cfg(test)]
    gauges: CacheGauges,
}

impl std::fmt::Debug for CueCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CueCache")
            .field("stripes", &self.stripes.len())
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl CueCache {
    /// A store bounded to `capacity_bytes`, split into at most `stripes`
    /// stripes.
    ///
    /// The budget is resident bytes, not rows: it is divided by
    /// [`ENTRY_BYTES`] and the store holds at most that many entries across
    /// all stripes. A budget too small to give every stripe one entry gets
    /// fewer stripes, one entry each; a budget under one entry disables the
    /// cache entirely.
    #[must_use]
    pub fn new(capacity_bytes: u64, stripes: NonZeroUsize) -> Self {
        let entries = entries_for_bytes(capacity_bytes);
        let count = stripes.get().min(entries);
        let per_stripe = entries.checked_div(count).unwrap_or(0);
        let stripes: Box<[_]> = NonZeroUsize::new(per_stripe)
            .map(|cap| (0..count).map(|_| Mutex::new(LruCache::new(cap))).collect())
            .unwrap_or_default();
        let cache = Self {
            capacity: per_stripe * stripes.len(),
            stripes,
            limit_bytes: capacity_bytes,
            #[cfg(test)]
            gauges: CacheGauges::new(),
        };
        // Signed gauge storage preserves all bits of the unsigned budget.
        cache.gauges().add_limit(capacity_bytes as i64);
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

    /// A store bounded to `capacity_bytes`, striped for `shards` shards by
    /// [`stripes_for_shards`].
    #[must_use]
    pub fn for_shards(capacity_bytes: u64, shards: usize) -> Self {
        Self::new(capacity_bytes, stripes_for_shards(shards))
    }

    /// Whether the store holds anything at all.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        !self.stripes.is_empty()
    }

    /// The stripes the store is split into; zero when disabled.
    #[must_use]
    pub fn stripe_count(&self) -> usize {
        self.stripes.len()
    }

    /// The entries the store may hold, every scope together.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The entries the store holds now, every scope together. Takes each
    /// stripe's lock in turn, never two at once.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stripes.iter().map(|stripe| stripe.lock().len()).sum()
    }

    /// Whether the store holds no entry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resident bytes the held entries cost, at [`ENTRY_BYTES`] each.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.len() as u64 * ENTRY_BYTES as u64
    }

    /// Drop every entry of every scope. Has no effect when disabled.
    pub fn clear(&self) {
        for stripe in &*self.stripes {
            let mut guard = stripe.lock();
            let held = guard.len();
            guard.clear();
            self.gauges().add_entries(-(held as i64));
        }
    }

    fn stripe(&self, key: &CueKey) -> Option<&Mutex<LruCache<CueKey, CachedEmbedding>>> {
        self.stripes.get(key.stripe(self.stripes.len()))
    }

    /// The vector stored under `key` when the model now in force produced
    /// it; promotes the row to most recently used only on such a hit.
    fn lookup(&self, key: &CueKey, fingerprint: [u8; 16]) -> Option<[f32; VECTOR_DIM]> {
        let mut guard = self.stripe(key)?.lock();
        // `peek` doesn't bump LRU — a fingerprint mismatch is a miss and
        // leaves the stale row to age out.
        let vector = guard
            .peek(key)
            .filter(|entry| entry.fingerprint == fingerprint)
            .map(|entry| entry.vector)?;
        guard.get(key);
        Some(vector)
    }

    /// Store `entry` under `key`; answers whether another row was evicted
    /// to make room.
    fn insert(&self, key: CueKey, entry: CachedEmbedding) -> bool {
        let Some(stripe) = self.stripe(&key) else {
            return false;
        };
        // `push` hands back the displaced row: another key's on a capacity
        // eviction, this key's own on an overwrite, which is not an eviction.
        let displaced = stripe.lock().push(key, entry);
        if displaced.is_none() {
            self.gauges().add_entries(1);
        }
        matches!(displaced, Some((evicted, _)) if evicted != key)
    }
}

impl Drop for CueCache {
    /// Withdraws this store's entries and budget from the process-wide meter.
    fn drop(&mut self) {
        let held: usize = self
            .stripes
            .iter_mut()
            .map(|stripe| stripe.get_mut().len())
            .sum();
        self.gauges().add_entries(-(held as i64));
        self.gauges().add_limit(-(self.limit_bytes as i64));
    }
}

/// Snapshot of one view's counters. Cheap to construct; the counters are
/// atomics read without any stripe lock.
#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    /// Lookups this view answered from a row its scope filled.
    pub hits: u64,
    /// Lookups this view sent to its inner dispatcher.
    pub misses: u64,
    /// Rows of any scope this view's fills displaced.
    pub evictions: u64,
    /// Entries the shared store holds, every scope together.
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

    /// Moves the entry count, and the bytes those entries cost, by `delta`.
    #[inline]
    fn add_entries(&self, delta: i64) {
        self.entries.add(delta);
        self.bytes.add(delta.wrapping_mul(ENTRY_BYTES as i64));
    }

    /// Moves the summed configured byte budget by `delta`.
    #[inline]
    fn add_limit(&self, delta: i64) {
        self.limit_bytes.add(delta);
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

/// Read the process-wide cue cache meter without taking a stripe lock.
/// Occupancy and budget sum every live [`CueCache`]. Returns zeros when
/// telemetry is disabled. Otherwise, samples gauges and counters
/// independently and visits one slot per registered writer thread.
#[must_use]
pub fn cache_meter() -> CacheMeterSnapshot {
    CACHE_EVENTS.fold(CACHE_GAUGES.snapshot(), |mut snapshot, slot| {
        snapshot.hits = snapshot.hits.wrapping_add(slot.hits.get());
        snapshot.misses = snapshot.misses.wrapping_add(slot.misses.get());
        snapshot.evictions = snapshot.evictions.wrapping_add(slot.evictions.get());
        snapshot
    })
}

/// One scope's cached view of a shared [`CueCache`] around any
/// [`Dispatcher`]. Generic so the inner dispatcher's methods inline into the
/// miss path.
pub struct CachingDispatcher<D: Dispatcher> {
    inner: D,
    cache: Arc<CueCache>,
    scope: DispatcherScope,
    /// `scope.digest()`, computed once.
    scope_key: [u8; 16],
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl<D: Dispatcher> CachingDispatcher<D> {
    /// The `scope` view of the shared `cache` around `inner`.
    #[must_use]
    pub fn scoped(inner: D, cache: Arc<CueCache>, scope: DispatcherScope) -> Self {
        Self {
            inner,
            cache,
            scope_key: scope.digest(),
            scope,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Read this view's counters. Atomic loads; the size takes each stripe
    /// lock in turn.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            size: self.cache.len() as u64,
        }
    }

    /// The scope this view reads and fills.
    #[must_use]
    pub fn scope(&self) -> &DispatcherScope {
        &self.scope
    }

    /// The shared store this view reads and fills.
    #[must_use]
    pub fn cue_cache(&self) -> &Arc<CueCache> {
        &self.cache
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

    /// Answer `text` on the side `role` names, from a row this view's scope
    /// filled when the stored vector came from the model now in force.
    fn cached<'a>(&'a self, role: EmbedRole, text: &'a str) -> EmbedFuture<'a> {
        let span = tracing::info_span!("brain.embed");
        Box::pin(
            async move {
                // Disabled cache: pure passthrough.
                if !self.cache.is_enabled() {
                    return self.dispatch(role, text).await;
                }

                let key = CueKey {
                    scope: self.scope_key,
                    text: cache_key(role, text),
                };
                let current_fp = self.inner.fingerprint();

                let hit = {
                    let _cache_span = tracing::info_span!("brain.embedder.cache_lookup").entered();
                    self.cache.lookup(&key, current_fp)
                };
                if let Some(vector) = hit {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    CACHE_EVENTS.with(|slot| slot.hits.inc());
                    return Ok(vector);
                }

                // Miss path. No stripe lock is held across the call into
                // the inner dispatcher, which may reach a model over the
                // network.
                self.misses.fetch_add(1, Ordering::Relaxed);
                CACHE_EVENTS.with(|slot| slot.misses.inc());
                let vector = self.dispatch(role, text).await?;
                let entry = CachedEmbedding {
                    vector,
                    fingerprint: current_fp,
                };
                if self.cache.insert(key, entry) {
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                    CACHE_EVENTS.with(|slot| slot.evictions.inc());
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

    /// The operator view of a store of its own bounded to `capacity_bytes`,
    /// in one stripe, so every key competes for the same rows and LRU order
    /// is the whole store's whatever shard count the bounds resolve.
    fn operator<D: Dispatcher>(inner: D, capacity_bytes: u64) -> CachingDispatcher<D> {
        CachingDispatcher::scoped(
            inner,
            Arc::new(CueCache::new(capacity_bytes, NonZeroUsize::MIN)),
            DispatcherScope::Operator,
        )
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
        let cached = operator(Wide, 1 << 20);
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
        let hosted = operator(Hosted, 1 << 20);
        assert!(!hosted.occupies_calling_thread());
        let local = operator(CountingMock::new(fp(1)), 1 << 20);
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
        let cache = operator(mock, room_for(10));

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
        let cache = operator(CountingMock::new(fp(0x41)), room_for(10));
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

        let cache = operator(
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
        let cache = operator(mock, room_for(10));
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
        let cache = operator(mock, room_for(2));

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
        let cache = operator(mock, ENTRY_BYTES as u64 - 1);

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
        let cache = operator(CountingMock::new(fp(0x55)), room_for(4));
        let v_a = block_on(cache.embed("ping")).unwrap();
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 1);

        // The same scope over the same store, in front of another model: the
        // row the first model filled is STALE for it.
        let cache_b = CachingDispatcher::scoped(
            CountingMock::new(fp(0x56)),
            cache.cue_cache().clone(),
            DispatcherScope::Operator,
        );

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
        let cache = operator(CountingMock::new(fp(0x77)), room_for(10));
        block_on(cache.embed("a")).unwrap();
        block_on(cache.embed("b")).unwrap();
        assert_eq!(cache.stats().size, 2);
        cache.cue_cache().clear();
        assert_eq!(cache.stats().size, 0);
        // Counters survive clear — they're observability, not state.
        let stats = cache.stats();
        assert_eq!(stats.misses, 2);
    }

    #[test]
    fn batch_is_passthrough_and_uncached() {
        let cache = operator(CountingMock::new(fp(0x88)), room_for(10));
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
        let cache = operator(FourWayMock::new(), room_for(10));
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
        let cache = operator(FourWayMock::new(), room_for(10));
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
        let cache = operator(FourWayMock::new(), room_for(10));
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
        let cache = operator(SidedMock::new(), room_for(10));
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
        let cache = operator(Failing, room_for(10));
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
        // 1024 f32s and a 16-byte fingerprint is what a row stores; the
        // 16-byte scope digest beside the 16-byte text key, and the LRU's own
        // bookkeeping, are what holding it costs on top.
        assert_eq!(
            ENTRY_BYTES,
            VECTOR_DIM * 4 + 16 + 32 + ENTRY_OVERHEAD_BYTES,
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
        let cache = operator(CountingMock::new(fp(0x88)), room_for(5));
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
            let store = Arc::new(CueCache::new(limit_bytes, NonZeroUsize::MIN));
            let cache = CachingDispatcher::scoped(
                CountingMock::new(fp(0x88)),
                store.clone(),
                DispatcherScope::Operator,
            );
            for text in ["a", "a", "b", "c", "d", "e"] {
                block_on(cache.embed(text)).unwrap();
                let stats = cache.stats();
                let meter = store.gauges().snapshot();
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
            store.clear();
            let meter = store.gauges().snapshot();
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

    fn tenant(namespace: &str, registered_at: u64) -> DispatcherScope {
        DispatcherScope::Tenant {
            namespace: namespace.to_owned(),
            space: None,
            credential_registered_at: registered_at,
        }
    }

    fn space_tenant(namespace: &str, space: [u8; 16], registered_at: u64) -> DispatcherScope {
        DispatcherScope::Tenant {
            namespace: namespace.to_owned(),
            space: Some(space),
            credential_registered_at: registered_at,
        }
    }

    /// One store, one stripe: every key competes for the same rows.
    fn shared(entries: u64) -> Arc<CueCache> {
        Arc::new(CueCache::new(room_for(entries), NonZeroUsize::MIN))
    }

    /// The same text cued by two tenants, or by a tenant and the operator,
    /// is answered by each one's own provider: no scope reads a row another
    /// scope filled, and each scope's counters see only its own lookups.
    #[test]
    fn one_text_under_two_scopes_never_answers_across() {
        let cache = shared(10);
        let acme = CachingDispatcher::scoped(
            CountingMock::new(fp(0x01)),
            cache.clone(),
            tenant("acme", 1),
        );
        let globex = CachingDispatcher::scoped(
            CountingMock::new(fp(0x01)),
            cache.clone(),
            tenant("globex", 1),
        );
        let operator = CachingDispatcher::scoped(
            CountingMock::new(fp(0x01)),
            cache.clone(),
            DispatcherScope::Operator,
        );

        block_on(acme.embed_query("who owns billing")).unwrap();
        block_on(globex.embed_query("who owns billing")).unwrap();
        block_on(operator.embed_query("who owns billing")).unwrap();
        assert_eq!(acme.inner().calls(), 1);
        assert_eq!(
            globex.inner().calls(),
            1,
            "another tenant's row must not answer this tenant's cue",
        );
        assert_eq!(
            operator.inner().calls(),
            1,
            "a tenant's row must not answer the operator's cue",
        );
        assert_eq!(cache.len(), 3, "one text, three scopes, three rows");

        // Each scope's repeat is served from its own row.
        block_on(acme.embed_query("who owns billing")).unwrap();
        block_on(globex.embed_query("who owns billing")).unwrap();
        assert_eq!(acme.inner().calls(), 1);
        assert_eq!(globex.inner().calls(), 1);
        assert_eq!((acme.stats().hits, acme.stats().misses), (1, 1));
        assert_eq!((globex.stats().hits, globex.stats().misses), (1, 1));
        assert_eq!(
            (operator.stats().hits, operator.stats().misses),
            (0, 1),
            "the counters are per scope",
        );
    }

    /// A namespace that is a prefix of another, joined to a registration
    /// instant, is still a different scope.
    #[test]
    fn scope_digests_do_not_collide_on_concatenation() {
        assert_ne!(tenant("ab", 1).digest(), tenant("a", 1).digest());
        assert_ne!(tenant("acme", 1).digest(), tenant("acme", 2).digest());
        assert_ne!(tenant("", 0).digest(), DispatcherScope::Operator.digest());
        assert_eq!(tenant("acme", 1).digest(), tenant("acme", 1).digest());
        assert_ne!(
            space_tenant("acme", [7; 16], 1).digest(),
            tenant("acme", 1).digest(),
            "a space-level credential is not the namespace-level one",
        );
        assert_ne!(
            space_tenant("acme", [7; 16], 1).digest(),
            space_tenant("acme", [9; 16], 1).digest(),
        );
        assert_ne!(
            space_tenant("acme", [0; 16], 1).digest(),
            tenant("acme", 1).digest(),
            "an all-zero space is still a space",
        );
        assert_eq!(
            space_tenant("acme", [7; 16], 1).digest(),
            space_tenant("acme", [7; 16], 1).digest(),
        );
    }

    /// One text cued under a namespace-level and a space-level credential of
    /// one tenant, registered at the same instant, is answered by each
    /// credential's own provider: neither reads the other's row.
    #[test]
    fn a_space_credential_and_the_namespace_credential_never_share_cues() {
        let cache = shared(10);
        let namespace = CachingDispatcher::scoped(
            CountingMock::new(fp(0x05)),
            cache.clone(),
            tenant("acme", 1),
        );
        let space = CachingDispatcher::scoped(
            CountingMock::new(fp(0x05)),
            cache.clone(),
            space_tenant("acme", [7; 16], 1),
        );
        block_on(namespace.embed_query("who owns billing")).unwrap();
        block_on(space.embed_query("who owns billing")).unwrap();
        assert_eq!(namespace.inner().calls(), 1);
        assert_eq!(
            space.inner().calls(),
            1,
            "the namespace credential's row must not answer the space credential's cue",
        );
        assert_eq!(cache.len(), 2, "one text, two credentials, two rows");
    }

    /// A re-registered credential is a new scope: its first cue misses and
    /// reaches the new provider, though the old rows are still held.
    #[test]
    fn a_rotated_credential_misses_the_previous_credentials_rows() {
        let cache = shared(10);
        let before = CachingDispatcher::scoped(
            CountingMock::new(fp(0x02)),
            cache.clone(),
            tenant("acme", 100),
        );
        block_on(before.embed("priya works at stripe")).unwrap();
        block_on(before.embed("priya works at stripe")).unwrap();
        assert_eq!(before.inner().calls(), 1);

        let after = CachingDispatcher::scoped(
            CountingMock::new(fp(0x02)),
            cache.clone(),
            tenant("acme", 101),
        );
        block_on(after.embed("priya works at stripe")).unwrap();
        assert_eq!(
            after.inner().calls(),
            1,
            "the rotated credential must reach its own provider",
        );
        assert_eq!((after.stats().hits, after.stats().misses), (0, 1));
        assert_eq!(cache.len(), 2, "the old row ages out; it is not shared");
    }

    /// The byte budget bounds the whole store, every scope together: many
    /// scopes filling it never hold more than the budget covers.
    #[test]
    fn the_byte_bound_holds_across_scopes() {
        let cache = shared(5);
        let budget = room_for(5);
        let mut evictions = 0;
        for namespace in ["acme", "globex", "initech"] {
            let view = CachingDispatcher::scoped(
                CountingMock::new(fp(0x03)),
                cache.clone(),
                tenant(namespace, 1),
            );
            for text in ["a", "b", "c", "d"] {
                block_on(view.embed(text)).unwrap();
                assert!(cache.resident_bytes() <= budget);
            }
            evictions += view.stats().evictions;
        }
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.resident_bytes(), budget);
        assert_eq!(
            evictions,
            12 - 5,
            "every fill past the budget evicted one row"
        );
    }

    /// A striped store keeps the whole budget, not a budget per stripe: its
    /// stripes' capacities sum to at most the entries the bytes buy, and a
    /// budget smaller than the stripe count gets fewer stripes.
    #[test]
    fn a_striped_cache_stays_within_its_budget() {
        let stripes = NonZeroUsize::new(8).unwrap();
        let cache = Arc::new(CueCache::new(room_for(20), stripes));
        assert_eq!(cache.stripe_count(), 8);
        assert!(cache.capacity() <= 20);
        let view = CachingDispatcher::scoped(
            CountingMock::new(fp(0x04)),
            cache.clone(),
            tenant("acme", 1),
        );
        for i in 0..1_000 {
            block_on(view.embed(&format!("cue {i}"))).unwrap();
            assert!(
                cache.len() <= 20,
                "{} entries over a 20-entry budget",
                cache.len()
            );
        }
        assert!(cache.resident_bytes() <= room_for(20));
        assert_eq!(
            cache.len(),
            cache.capacity(),
            "every stripe filled to its share"
        );

        let small = CueCache::new(room_for(3), stripes);
        assert_eq!(
            small.stripe_count(),
            3,
            "one entry per stripe at most three stripes"
        );
        assert_eq!(small.capacity(), 3);

        let none = CueCache::new(ENTRY_BYTES as u64 - 1, stripes);
        assert!(!none.is_enabled());
        assert_eq!(none.stripe_count(), 0);
    }

    /// The stripe count follows the shard count, so shards do not all queue
    /// on one lock.
    #[test]
    fn the_stripe_count_follows_the_shard_count() {
        assert_eq!(stripes_for_shards(0).get(), 1);
        assert_eq!(stripes_for_shards(1).get(), 1);
        assert_eq!(stripes_for_shards(9).get(), 16);
        assert_eq!(stripes_for_shards(127).get(), 128);
        let cache = CueCache::for_shards(room_for(1_000), 9);
        assert_eq!(cache.stripe_count(), 16);
    }
}
