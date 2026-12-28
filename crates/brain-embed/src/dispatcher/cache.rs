//! The cue cache: one process-wide, byte-bounded LRU of single-text vectors,
//! scoped per namespace, space and credential.
//!
//! - A row's key is a BLAKE3 hash keyed by a secret drawn when the cache is
//!   built and never exposed, over the namespace, space, the credential identity the
//!   vector was billed to, the model fingerprint, the retrieval role and the
//!   text. A row is only ever served to a caller in the same namespace and space, on
//!   the same credential, against the same model, for the same side of
//!   retrieval and the same text. Neither the text nor the namespace name is
//!   stored, and a key computed in one process means nothing in another.
//! - Every namespace shares the one store; capacity is a byte budget divided
//!   by [`ENTRY_BYTES`]. A budget below one entry disables the cache, and
//!   [`CueCache::scoped`] then hands back the provider untouched.
//! - The store is striped: each stripe is its own LRU behind its own lock, a
//!   key always lands in the same stripe, and the stripes' capacities sum to
//!   at most the budget. Admission checks at most eight of the oldest rows
//!   in the target stripe and evicts only above a namespace’s one-row floor.
//!   A miss that cannot be admitted still returns the provider result.
//!   One stripe per shard,
//!   rounded up to a power of two ([`stripes_for_shards`]), so shards cueing
//!   at once mostly take different locks.
//! - A provider error leaves no row: the next call reaches the provider again.
//! - [`CueCache::scoped`] answers one scoped provider per namespace, space and
//!   provider allocation, the same `Arc` on every call, so callers that batch
//!   or bound concurrency by the provider's allocation see one provider. The
//!   scoped providers are bounded ([`SCOPED_PROVIDERS_PER_STRIPE`] per
//!   stripe), the least recently handed out dropped first, and a purge drops
//!   its namespace's.
//! - [`CueCache::purge_namespace`] drops every row of one namespace, operator
//!   and tenant alike; credential registration and revocation call it.
//! - Hits, misses, evictions and resident entries are counted by
//!   [`CueBilling`]: whether the vector was billed to the operator or to a
//!   tenant's own key. No count carries a namespace.
//!
//! Batches are a passthrough. The cache answers single cue texts — RECALL,
//! QUERY, PLAN, REASON cues, entity names, worker single embeds — and a
//! batched call neither reads nor fills it.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use lru::LruCache;
use parking_lot::Mutex;
use tracing::Instrument as _;
use zeroize::Zeroizing;

use crate::dispatcher::surface::{BatchLimits, EmbedBatchFuture, EmbedFuture};
use crate::dispatcher::Dispatcher;
use crate::error::EmbedError;
use crate::fingerprint::EmbedRole;
use crate::vector::VECTOR_DIM;

/// Whose credential paid for a cached vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CueBilling {
    /// Embedded on the operator's own key.
    Operator,
    /// Embedded on a key the tenant registered for itself.
    Byo,
}

impl CueBilling {
    /// Every billing kind, in exposition order.
    pub const ALL: [Self; 2] = [Self::Operator, Self::Byo];

    /// The label value metrics carry for this billing kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Operator => "operator",
            Self::Byo => "byo",
        }
    }

    /// A provider naming a credential identity embeds on a tenant's key; one
    /// naming none embeds on the operator's.
    const fn of(credential: Option<[u8; 16]>) -> Self {
        match credential {
            Some(_) => Self::Byo,
            None => Self::Operator,
        }
    }

    const fn slot(self) -> usize {
        match self {
            Self::Operator => 0,
            Self::Byo => 1,
        }
    }
}

/// A cue cache that could not be built.
#[derive(Debug, thiserror::Error)]
pub enum CueCacheError {
    /// The system random source refused to supply the cache's key. A cache
    /// with a guessable key would let keys be precomputed, so none is built.
    #[error("the system random source could not supply the cue cache's key")]
    Entropy,
}

/// A row's 32-byte key.
type CueKey = [u8; 32];

/// A namespace as the cache knows it: a keyed digest of the name.
type NamespaceTag = [u8; 32];

/// The secret every key and namespace tag is computed under.
struct CueKeyer {
    secret: Zeroizing<[u8; 32]>,
}

impl CueKeyer {
    /// A keyer over 32 fresh bytes from the system random source.
    fn generate() -> Result<Self, CueCacheError> {
        let mut secret = Zeroizing::new([0u8; 32]);
        aws_lc_rs::rand::fill(secret.as_mut()).map_err(|_| CueCacheError::Entropy)?;
        Ok(Self { secret })
    }

    /// The tag every row of `namespace` carries.
    fn namespace_tag(&self, namespace: &str) -> NamespaceTag {
        let mut hasher = blake3::Hasher::new_keyed(&self.secret);
        hasher.update(b"namespace");
        hasher.update(&(namespace.len() as u64).to_le_bytes());
        hasher.update(namespace.as_bytes());
        *hasher.finalize().as_bytes()
    }

    /// The key of the vector for `text` on `role`, embedded in `(namespace, space)` on
    /// `credential` by the model `fingerprint` names. Every field is fixed
    /// width, tagged or length-prefixed, so no two distinct tuples share an
    /// input.
    fn key(
        &self,
        namespace: &NamespaceTag,
        space: [u8; 16],
        credential: Option<[u8; 16]>,
        fingerprint: [u8; 16],
        role: EmbedRole,
        text: &str,
    ) -> CueKey {
        let mut hasher = blake3::Hasher::new_keyed(&self.secret);
        hasher.update(b"cue");
        hasher.update(namespace);
        hasher.update(&space);
        match credential {
            None => hasher.update(&[0]),
            Some(identity) => hasher.update(&[1]).update(&identity),
        };
        hasher.update(&fingerprint);
        hasher.update(&[role.key_tag()]);
        hasher.update(&(text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
        *hasher.finalize().as_bytes()
    }
}

/// Renders nothing of the secret.
impl std::fmt::Debug for CueKeyer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CueKeyer(<redacted>)")
    }
}

/// One cached vector.
struct CueRow {
    vector: [f32; VECTOR_DIM],
    namespace: NamespaceTag,
    billing: CueBilling,
    residency: Arc<AtomicUsize>,
}

/// Bytes the LRU spends on one entry beyond the key and the value.
///
/// Each entry is a heap node carrying `prev` and `next` links, and the lookup
/// table holds a reference to the node's key beside a pointer to the node,
/// with one control byte per slot.
const ENTRY_OVERHEAD_BYTES: usize = 4 * std::mem::size_of::<*const ()>() + 1;

/// A row as its stripe's namespace index holds it.
type IndexKey = (NamespaceTag, CueKey);

/// Bytes the namespace index spends on one entry at most.
///
/// The index is a B-tree of eleven-slot nodes, each at least five slots full
/// below the root, so one entry costs at most eleven fifths of a slot in its
/// leaf, and the inner nodes above add less than another fifth.
const ENTRY_INDEX_BYTES: usize = std::mem::size_of::<IndexKey>() * 12 / 5;

/// Maximum number of oldest rows examined for one admission.
const MAX_VICTIM_PROBES: usize = 8;

/// Space for one residency record per row slot. Reserve four hash buckets per
/// record for table growth, plus the counter and the Arc's strong and weak reference counts.
const ENTRY_RESIDENCY_BYTES: usize = 4
    * (std::mem::size_of::<(NamespaceTag, Arc<AtomicUsize>)>() + 1)
    + 3 * std::mem::size_of::<AtomicUsize>();

/// Bytes one cached vector costs this process: the 32-byte key, the vector,
/// its namespace tag and billing kind, the LRU's per-entry bookkeeping and
/// its namespace index slot and tenant residency record. Published so a caller that needs an exact
/// number of entries can ask for exactly that many bytes.
pub const ENTRY_BYTES: usize = std::mem::size_of::<CueKey>()
    + std::mem::size_of::<CueRow>()
    + ENTRY_OVERHEAD_BYTES
    + ENTRY_INDEX_BYTES
    + ENTRY_RESIDENCY_BYTES;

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

/// The stripe `key` lives in, out of `stripes`. A key is a keyed BLAKE3
/// digest, so its leading bytes are already uniform.
fn stripe_of(key: &CueKey, stripes: usize) -> usize {
    let mut leading = [0u8; 8];
    leading.copy_from_slice(&key[..8]);
    // The modulus is below `usize::MAX`, so the remainder fits.
    #[allow(clippy::cast_possible_truncation)]
    let stripe = (u64::from_le_bytes(leading) % stripes as u64) as usize;
    stripe
}

/// One billing kind's counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CueCounts {
    /// Lookups answered from a row.
    pub hits: u64,
    /// Lookups that reached the provider, failed calls included.
    pub misses: u64,
    /// Rows the byte budget displaced.
    pub evictions: u64,
    /// Rows resident now.
    pub entries: u64,
}

/// A snapshot of the cache's counts by billing kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CueStats {
    by_billing: [CueCounts; 2],
}

impl CueStats {
    /// The counts for one billing kind.
    #[must_use]
    pub const fn of(&self, billing: CueBilling) -> CueCounts {
        self.by_billing[billing.slot()]
    }

    /// Rows resident now, every billing kind together.
    #[must_use]
    pub const fn entries(&self) -> u64 {
        self.by_billing[0]
            .entries
            .saturating_add(self.by_billing[1].entries)
    }
}

#[derive(Default)]
struct BillingCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    entries: AtomicU64,
}

/// Namespace counters shared by all digest stripes.
struct Residency {
    tenants: Mutex<HashMap<NamespaceTag, Arc<AtomicUsize>>>,
    capacity: usize,
}

impl Residency {
    fn new(capacity: usize) -> Self {
        Self {
            tenants: Mutex::new(HashMap::new()),
            capacity,
        }
    }

    fn acquire(&self, namespace: NamespaceTag) -> Option<Admission<'_>> {
        let mut tenants = self.tenants.lock();
        if tenants.len() == self.capacity && !tenants.contains_key(&namespace) {
            return None;
        }
        let count = Arc::clone(tenants.entry(namespace).or_default());
        Some(Admission {
            residency: self,
            namespace,
            count: Some(count),
        })
    }

    fn prune(&self, namespace: &NamespaceTag) {
        let mut tenants = self.tenants.lock();
        // Only the map owns a counter when it has neither rows nor admissions.
        if tenants
            .get(namespace)
            .is_some_and(|count| Arc::strong_count(count) == 1)
        {
            tenants.remove(namespace);
        }
    }
}

/// Keeps the namespace counter live until the admission aborts or owns a row.
struct Admission<'a> {
    residency: &'a Residency,
    namespace: NamespaceTag,
    count: Option<Arc<AtomicUsize>>,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        if let Some(count) = self.count.take() {
            drop(count);
            self.residency.prune(&self.namespace);
        }
    }
}

/// One stripe: its rows in LRU order, and every row's key under its
/// namespace, so a purge visits only the purged namespace's rows.
struct Stripe {
    rows: LruCache<CueKey, CueRow>,
    /// Exactly the resident rows, as `(namespace, key)`.
    by_namespace: BTreeSet<IndexKey>,
    #[cfg(test)]
    victim_probes: usize,
}

impl Stripe {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            rows: LruCache::new(capacity),
            by_namespace: BTreeSet::new(),
            #[cfg(test)]
            victim_probes: 0,
        }
    }

    fn evict_above_floor(&mut self) -> Option<CueRow> {
        #[cfg(test)]
        {
            self.victim_probes = 0;
        }
        let (namespace, key) =
            self.rows
                .iter()
                .rev()
                .take(MAX_VICTIM_PROBES)
                .find_map(|(key, row)| {
                    #[cfg(test)]
                    {
                        self.victim_probes += 1;
                    }
                    let count = row.residency.load(Ordering::Relaxed);
                    (count > 1
                        && row
                            .residency
                            .compare_exchange(
                                count,
                                count - 1,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            )
                            .is_ok())
                    .then_some((row.namespace, *key))
                })?;
        self.by_namespace.remove(&(namespace, key));
        self.rows.pop(&key)
    }

    /// Drop every row of `namespace`, answering how many were dropped by
    /// billing kind. Visits the namespace's rows only.
    fn purge(&mut self, namespace: &NamespaceTag) -> [u64; 2] {
        let first = (*namespace, [0u8; 32]);
        let last = (*namespace, [u8::MAX; 32]);
        let doomed: Vec<CueKey> = self
            .by_namespace
            .range(first..=last)
            .map(|(_, key)| *key)
            .collect();
        let mut dropped = [0u64; 2];
        for key in &doomed {
            self.by_namespace.remove(&(*namespace, *key));
            if let Some(row) = self.rows.pop(key) {
                row.residency.fetch_sub(1, Ordering::Relaxed);
                dropped[row.billing.slot()] += 1;
            }
        }
        dropped
    }
}

/// The live cache behind an enabled [`CueCache`].
struct CueStore {
    keyer: CueKeyer,
    /// Never empty: a budget that buys no stripe builds no store.
    stripes: Box<[Mutex<Stripe>]>,
    /// The entries the stripes hold between them at most.
    capacity: usize,
    residency: Residency,
    counters: [BillingCounters; 2],
}

impl CueStore {
    fn counters(&self, billing: CueBilling) -> &BillingCounters {
        &self.counters[billing.slot()]
    }

    fn stripe(&self, key: &CueKey) -> &Mutex<Stripe> {
        &self.stripes[stripe_of(key, self.stripes.len())]
    }

    /// The row's vector, promoted to most recently used in its stripe, or
    /// `None`. Counts the hit or the miss under `billing`.
    fn lookup(
        &self,
        key: &CueKey,
        billing: CueBilling,
        epoch: &CueEpoch,
    ) -> Option<[f32; VECTOR_DIM]> {
        let found = {
            let _span = tracing::info_span!("brain.embedder.cache_lookup").entered();
            let mut stripe = self.stripe(key).lock();
            if epoch.is_live() {
                stripe.rows.get(key).map(|row| row.vector)
            } else {
                None
            }
        };
        let counter = match found {
            Some(_) => &self.counters(billing).hits,
            None => &self.counters(billing).misses,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    /// Admit a provider result without displacing a tenant's last row.
    fn insert(
        &self,
        key: CueKey,
        namespace: NamespaceTag,
        billing: CueBilling,
        vector: [f32; VECTOR_DIM],
        epoch: &CueEpoch,
    ) {
        let Some(mut admission) = self.residency.acquire(namespace) else {
            return;
        };
        let mut stripe = self.stripe(&key).lock();
        if !epoch.is_live() {
            return;
        }
        if let Some(row) = stripe.rows.get_mut(&key) {
            row.vector = vector;
            return;
        }
        let evicted_namespace = if stripe.rows.len() == stripe.rows.cap().get() {
            let Some(displaced) = stripe.evict_above_floor() else {
                return;
            };
            let counters = self.counters(displaced.billing);
            counters.entries.fetch_sub(1, Ordering::Relaxed);
            counters.evictions.fetch_add(1, Ordering::Relaxed);
            Some(displaced.namespace)
        } else {
            None
        };
        let residency = admission.count.take().expect("admission owns a counter");
        residency.fetch_add(1, Ordering::Relaxed);
        stripe.rows.put(
            key,
            CueRow {
                vector,
                namespace,
                billing,
                residency,
            },
        );
        stripe.by_namespace.insert((namespace, key));
        self.counters(billing)
            .entries
            .fetch_add(1, Ordering::Relaxed);
        drop(stripe);
        if let Some(namespace) = evicted_namespace {
            self.residency.prune(&namespace);
        }
    }
}

/// Scoped providers one view stripe holds at most.
///
/// A shard's tenant resolver holds at most
/// `DEFAULT_TENANT_DISPATCHERS` (256) providers and there is one stripe per
/// shard, so the scoped providers kept match the providers the resolvers keep.
pub const SCOPED_PROVIDERS_PER_STRIPE: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(capacity) => capacity,
    None => unreachable!(),
};

/// A scoped provider's key includes the namespace tag, space and address of the
/// provider it wraps. The entry holding the scoped provider holds the
/// provider too, so no other provider can occupy that address while the
/// entry exists.
type ViewKey = (NamespaceTag, [u8; 16], usize);

/// One stripe of scoped providers, the least recently handed out first to go.
struct ViewStripe {
    views: LruCache<ViewKey, Arc<ScopedCues>>,
    epochs: LruCache<NamespaceTag, Arc<AtomicBool>>,
}

/// The namespace cache generation captured before credential resolution.
pub struct CueEpoch {
    namespace: NamespaceTag,
    live: Weak<AtomicBool>,
}

impl CueEpoch {
    fn is_live(&self) -> bool {
        self.live
            .upgrade()
            .is_some_and(|live| live.load(Ordering::Acquire))
    }
}

/// The scoped providers handed out, one per namespace, space and provider
/// allocation. A namespace's providers all live in one stripe.
struct ScopedViews {
    /// Never empty: one per cue stripe.
    stripes: Box<[Mutex<ViewStripe>]>,
}

impl ScopedViews {
    fn new(count: usize) -> Self {
        Self {
            stripes: (0..count)
                .map(|_| {
                    Mutex::new(ViewStripe {
                        views: LruCache::new(SCOPED_PROVIDERS_PER_STRIPE),
                        epochs: LruCache::new(SCOPED_PROVIDERS_PER_STRIPE),
                    })
                })
                .collect(),
        }
    }

    fn stripe(&self, namespace: &NamespaceTag) -> &Mutex<ViewStripe> {
        &self.stripes[stripe_of(namespace, self.stripes.len())]
    }

    fn epoch(&self, namespace: NamespaceTag) -> CueEpoch {
        let mut stripe = self.stripe(&namespace).lock();
        if let Some(live) = stripe.epochs.get(&namespace) {
            return CueEpoch {
                namespace,
                live: Arc::downgrade(live),
            };
        }
        let live = Arc::new(AtomicBool::new(true));
        let epoch = CueEpoch {
            namespace,
            live: Arc::downgrade(&live),
        };
        if let Some((_, displaced)) = stripe.epochs.push(namespace, live) {
            displaced.store(false, Ordering::Release);
        }
        epoch
    }

    fn get_or_build(
        &self,
        store: &Arc<CueStore>,
        space: [u8; 16],
        inner: &Arc<dyn Dispatcher>,
        epoch: CueEpoch,
    ) -> Arc<dyn Dispatcher> {
        let key = (
            epoch.namespace,
            space,
            Arc::as_ptr(inner).cast::<()>().addr(),
        );
        let mut stripe = self.stripe(&epoch.namespace).lock();
        if !stripe
            .epochs
            .peek(&epoch.namespace)
            .is_some_and(|live| std::ptr::eq(epoch.live.as_ptr(), Arc::as_ptr(live)))
        {
            return Arc::clone(inner);
        }
        if let Some(view) = stripe.views.get(&key) {
            if view.epoch.live.ptr_eq(&epoch.live) {
                return Arc::clone(view) as Arc<dyn Dispatcher>;
            }
        }
        let view = Arc::new(ScopedCues {
            store: Arc::clone(store),
            space,
            inner: Arc::clone(inner),
            epoch,
        });
        let displaced = stripe.views.push(key, Arc::clone(&view));
        drop(stripe);
        drop(displaced);
        view
    }

    fn len(&self) -> usize {
        self.stripes
            .iter()
            .map(|stripe| stripe.lock().views.len())
            .sum()
    }
}

/// The live cache and its scoped providers.
struct Enabled {
    store: Arc<CueStore>,
    views: ScopedViews,
}

/// The process's cue cache. Every shard holds the same one.
pub struct CueCache {
    /// `None` when the budget covers no entry: every scoped provider is the
    /// provider itself.
    enabled: Option<Enabled>,
}

/// Renders the capacity, the stripes and the resident count, never a key or
/// the secret.
impl std::fmt::Debug for CueCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CueCache")
            .field("capacity_entries", &self.capacity_entries())
            .field("stripes", &self.stripe_count())
            .field("entries", &self.stats().entries())
            .finish_non_exhaustive()
    }
}

impl CueCache {
    /// A cache holding at most as many entries as `capacity_bytes` buys,
    /// split into at most `stripes` stripes and keyed under a fresh secret.
    ///
    /// The budget is shared by the stripes, never multiplied by them: a
    /// budget too small to give every stripe one entry gets fewer stripes,
    /// one entry each, and a budget below one entry builds a disabled cache
    /// and draws no secret.
    ///
    /// # Errors
    /// [`CueCacheError::Entropy`] when the system random source refuses.
    pub fn new(capacity_bytes: u64, stripes: NonZeroUsize) -> Result<Self, CueCacheError> {
        let entries = entries_for_bytes(capacity_bytes);
        let count = stripes.get().min(entries);
        let Some(per_stripe) = entries.checked_div(count).and_then(NonZeroUsize::new) else {
            return Ok(Self::disabled());
        };
        Ok(Self {
            enabled: Some(Enabled {
                store: Arc::new(CueStore {
                    keyer: CueKeyer::generate()?,
                    stripes: (0..count)
                        .map(|_| Mutex::new(Stripe::new(per_stripe)))
                        .collect(),
                    capacity: per_stripe.get() * count,
                    residency: Residency::new(per_stripe.get() * count),
                    counters: Default::default(),
                }),
                views: ScopedViews::new(count),
            }),
        })
    }

    /// A cache bounded to `capacity_bytes`, striped for `shards` shards by
    /// [`stripes_for_shards`].
    ///
    /// # Errors
    /// [`CueCacheError::Entropy`] when the system random source refuses.
    pub fn for_shards(capacity_bytes: u64, shards: usize) -> Result<Self, CueCacheError> {
        Self::new(capacity_bytes, stripes_for_shards(shards))
    }

    /// A cache that holds nothing: every scoped provider is the provider
    /// itself and every count stays zero.
    #[must_use]
    pub const fn disabled() -> Self {
        Self { enabled: None }
    }

    fn store(&self) -> Option<&Arc<CueStore>> {
        self.enabled.as_ref().map(|enabled| &enabled.store)
    }

    /// Entries the byte budget bought, every stripe together; zero for a
    /// disabled cache.
    #[must_use]
    pub fn capacity_entries(&self) -> usize {
        self.store().map_or(0, |store| store.capacity)
    }

    /// The stripes the cache is split into; zero when disabled.
    #[must_use]
    pub fn stripe_count(&self) -> usize {
        self.store().map_or(0, |store| store.stripes.len())
    }

    /// The counts by billing kind. Reads atomics only; never takes a lock.
    #[must_use]
    pub fn stats(&self) -> CueStats {
        let Some(store) = self.store() else {
            return CueStats::default();
        };
        let mut stats = CueStats::default();
        for billing in CueBilling::ALL {
            let counters = store.counters(billing);
            stats.by_billing[billing.slot()] = CueCounts {
                hits: counters.hits.load(Ordering::Relaxed),
                misses: counters.misses.load(Ordering::Relaxed),
                evictions: counters.evictions.load(Ordering::Relaxed),
                entries: counters.entries.load(Ordering::Relaxed),
            };
        }
        stats
    }

    /// Bytes in resident cue keys and rows, shared by the process.
    #[must_use]
    pub fn resident_row_bytes(&self) -> u64 {
        self.stats().entries() * std::mem::size_of::<(CueKey, CueRow)>() as u64
    }

    /// Scoped providers held now, every stripe together; zero when disabled.
    #[must_use]
    pub fn scoped_providers(&self) -> usize {
        self.enabled
            .as_ref()
            .map_or(0, |enabled| enabled.views.len())
    }

    /// Revoke the namespace epoch, then drop every row and scoped provider, whichever
    /// credential paid for it, and answer how many rows were dropped. Other
    /// namespaces' rows stay. Takes each stripe's lock in turn and visits only
    /// the namespace's own rows: credential registration and revocation call
    /// it, never a read or a write.
    pub fn purge_namespace(&self, namespace: &str) -> usize {
        let Some(Enabled { store, views }) = &self.enabled else {
            return 0;
        };
        let tag = store.keyer.namespace_tag(namespace);
        let mut view_stripe = views.stripe(&tag).lock();
        if let Some(live) = view_stripe.epochs.pop(&tag) {
            live.store(false, Ordering::Release);
        }
        let keys: Vec<_> = view_stripe
            .views
            .iter()
            .filter(|((namespace, _, _), _)| *namespace == tag)
            .map(|(key, _)| *key)
            .collect();
        let dropped_views: Vec<_> = keys
            .iter()
            .filter_map(|key| view_stripe.views.pop(key))
            .collect();
        let mut purged = 0;
        for stripe in &*store.stripes {
            let mut rows = stripe.lock();
            let dropped = rows.purge(&tag);
            // Counted out under the stripe's lock, as the rows were counted in.
            for billing in CueBilling::ALL {
                let count = dropped[billing.slot()];
                store
                    .counters(billing)
                    .entries
                    .fetch_sub(count, Ordering::Relaxed);
                purged += count;
            }
            drop(rows);
        }
        drop(view_stripe);
        drop(dropped_views);
        store.residency.prune(&tag);
        usize::try_from(purged).unwrap_or(usize::MAX)
    }

    /// `inner`, answering single embeds and query batches for `(namespace, space)`
    /// from this cache.
    ///
    /// A row is keyed on `(namespace, space)`, on `inner`'s credential identity and
    /// model fingerprint as they stand at each call, on the role and on the
    /// text. Every call for one namespace, space and `inner` allocation answers
    /// the same `Arc` while it is held, so batching and concurrency bounds
    /// keyed on the provider's allocation treat those calls as one provider;
    /// a hit allocates nothing. A disabled cache returns `inner` itself.
    #[must_use]
    pub fn scoped(
        &self,
        namespace: &str,
        space: [u8; 16],
        inner: &Arc<dyn Dispatcher>,
    ) -> Arc<dyn Dispatcher> {
        self.scoped_at(space, inner, self.epoch(namespace))
    }

    /// Capture the cache generation before choosing a namespace credential.
    #[must_use]
    pub fn epoch(&self, namespace: &str) -> Option<CueEpoch> {
        let Enabled { store, views } = self.enabled.as_ref()?;
        Some(views.epoch(store.keyer.namespace_tag(namespace)))
    }

    /// Scope a resolved provider only while its captured generation is live.
    #[must_use]
    pub fn scoped_at(
        &self,
        space: [u8; 16],
        inner: &Arc<dyn Dispatcher>,
        epoch: Option<CueEpoch>,
    ) -> Arc<dyn Dispatcher> {
        match (&self.enabled, epoch) {
            (Some(Enabled { store, views }), Some(epoch)) => {
                views.get_or_build(store, space, inner, epoch)
            }
            _ => Arc::clone(inner),
        }
    }
}

/// A provider whose single embeds and query batches for one namespace and space go
/// through the cue cache.
struct ScopedCues {
    store: Arc<CueStore>,
    epoch: CueEpoch,
    space: [u8; 16],
    inner: Arc<dyn Dispatcher>,
}

impl ScopedCues {
    /// The rows a query is cached under: the passage rows for a provider whose
    /// two sides are one vector, the query rows otherwise.
    fn query_role(&self) -> EmbedRole {
        if self.inner.query_is_symmetric() {
            EmbedRole::Passage
        } else {
            EmbedRole::Query
        }
    }

    fn key(
        &self,
        role: EmbedRole,
        text: &str,
        credential: Option<[u8; 16]>,
        fingerprint: [u8; 16],
    ) -> CueKey {
        self.store.keyer.key(
            &self.epoch.namespace,
            self.space,
            credential,
            fingerprint,
            role,
            text,
        )
    }

    /// Send `text` to the provider on the side `role` names.
    fn dispatch<'a>(&'a self, role: EmbedRole, text: &'a str) -> EmbedFuture<'a> {
        match role {
            EmbedRole::Passage => self.inner.embed(text),
            EmbedRole::Query => self.inner.embed_query(text),
        }
    }

    /// Answer `text` on the side `role` names from this namespace and space's row on
    /// the provider's current credential and model, or from the provider. The
    /// lock is never held across the provider call.
    fn cached<'a>(&'a self, role: EmbedRole, text: &'a str) -> EmbedFuture<'a> {
        let span = tracing::info_span!("brain.embed");
        Box::pin(
            async move {
                let credential = self.inner.credential_identity();
                let billing = CueBilling::of(credential);
                let key = self.key(role, text, credential, self.inner.fingerprint());
                if let Some(vector) = self.store.lookup(&key, billing, &self.epoch) {
                    return Ok(vector);
                }
                let vector = self.dispatch(role, text).await?;
                self.store
                    .insert(key, self.epoch.namespace, billing, vector, &self.epoch);
                Ok(vector)
            }
            .instrument(span),
        )
    }
}

impl Dispatcher for ScopedCues {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.cached(EmbedRole::Passage, text)
    }

    /// Passthrough: batches neither read nor fill the cache.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        self.inner.embed_batch(texts)
    }

    /// Each text is answered from its query row when present, exactly as a
    /// single query would be; the texts with no row go to the provider's own
    /// query batch path in one pass, in their input order, and fill their rows.
    /// A batch whose every text has a row reaches no provider. A provider that
    /// answers a different number of vectors than it was sent fails the batch
    /// and fills nothing.
    fn embed_query_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        let role = self.query_role();
        Box::pin(
            async move {
                let credential = self.inner.credential_identity();
                let billing = CueBilling::of(credential);
                let fingerprint = self.inner.fingerprint();
                let keys: Vec<CueKey> = texts
                    .iter()
                    .map(|text| self.key(role, text, credential, fingerprint))
                    .collect();
                let mut vectors: Vec<Option<[f32; VECTOR_DIM]>> = keys
                    .iter()
                    .map(|key| self.store.lookup(key, billing, &self.epoch))
                    .collect();
                let missing: Vec<usize> = (0..texts.len())
                    .filter(|&index| vectors[index].is_none())
                    .collect();
                if !missing.is_empty() {
                    let misses: Vec<&str> = missing.iter().map(|&index| texts[index]).collect();
                    let fresh = self.inner.embed_query_batch(&misses).await?;
                    if fresh.len() != misses.len() {
                        return Err(EmbedError::ProviderRowCountMismatch {
                            provider: "cue cache",
                            expected: misses.len(),
                            got: fresh.len(),
                        });
                    }
                    for (index, vector) in missing.into_iter().zip(fresh) {
                        self.store.insert(
                            keys[index],
                            self.epoch.namespace,
                            billing,
                            vector,
                            &self.epoch,
                        );
                        vectors[index] = Some(vector);
                    }
                }
                Ok(vectors.into_iter().flatten().collect())
            }
            .instrument(tracing::info_span!("brain.embed")),
        )
    }

    fn query_prefix(&self) -> &str {
        self.inner.query_prefix()
    }

    fn query_is_symmetric(&self) -> bool {
        self.inner.query_is_symmetric()
    }

    /// Cached under the caller's text on the query side and answered by the
    /// provider's own query path on a miss. A provider whose two sides are one
    /// vector shares the passage row, so a text already embedded as a passage
    /// answers a later query for it.
    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        self.cached(self.query_role(), text)
    }

    fn cached_query(&self, text: &str) -> Option<[f32; VECTOR_DIM]> {
        let credential = self.inner.credential_identity();
        let key = self.key(
            self.query_role(),
            text,
            credential,
            self.inner.fingerprint(),
        );
        self.store
            .lookup(&key, CueBilling::of(credential), &self.epoch)
    }

    /// The provider's bound: the cache runs no model of its own.
    fn max_concurrent_passes(&self) -> usize {
        self.inner.max_concurrent_passes()
    }

    /// The provider's answer: a hit occupies nobody, a miss runs the
    /// provider's pass.
    fn occupies_calling_thread(&self) -> bool {
        self.inner.occupies_calling_thread()
    }

    fn batch_limits(&self) -> BatchLimits {
        self.inner.batch_limits()
    }

    fn credential_identity(&self) -> Option<[u8; 16]> {
        self.inner.credential_identity()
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

    const NS: &str = "acme";
    const SPACE: [u8; 16] = [1; 16];
    const OTHER_SPACE: [u8; 16] = [2; 16];
    const OTHER_NS: &str = "globex";

    /// Counts its calls and answers a vector that encodes the text and its
    /// own fingerprint, on whichever credential it names.
    struct CountingMock {
        fp: [u8; 16],
        credential: Option<[u8; 16]>,
        calls: AtomicU64,
    }

    impl CountingMock {
        fn operator(fp: [u8; 16]) -> Arc<Self> {
            Arc::new(Self {
                fp,
                credential: None,
                calls: AtomicU64::new(0),
            })
        }
        fn tenant(fp: [u8; 16], credential: [u8; 16]) -> Arc<Self> {
            Arc::new(Self {
                fp,
                credential: Some(credential),
                calls: AtomicU64::new(0),
            })
        }
        fn calls(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }
        fn vector_for(&self, text: &str) -> [f32; VECTOR_DIM] {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, slot) in v.iter_mut().take(8).enumerate() {
                *slot = f32::from(*text.as_bytes().get(i).unwrap_or(&0));
            }
            v[VECTOR_DIM - 1] = f32::from(self.fp[0]);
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
        fn credential_identity(&self) -> Option<[u8; 16]> {
            self.credential
        }
        fn fingerprint(&self) -> [u8; 16] {
            self.fp
        }
    }

    fn fp(b: u8) -> [u8; 16] {
        [b; 16]
    }

    /// A byte budget that holds exactly `entries` entries.
    fn room_for(entries: u64) -> u64 {
        entries * ENTRY_BYTES as u64
    }

    fn cache(entries: u64) -> CueCache {
        CueCache::new(room_for(entries), NonZeroUsize::MIN)
            .expect("the system random source answers")
    }

    fn scoped<D: Dispatcher + 'static>(
        cache: &CueCache,
        namespace: &str,
        inner: &Arc<D>,
    ) -> Arc<dyn Dispatcher> {
        cache.scoped(
            namespace,
            SPACE,
            &(Arc::clone(inner) as Arc<dyn Dispatcher>),
        )
    }

    /// A shard holds the scoped provider, not the provider behind it, and
    /// asks it how many passes it may run and whether a pass occupies the
    /// calling thread; both are the provider's answers.
    #[test]
    fn the_scoped_provider_reports_the_wrapped_providers_bounds() {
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
            fn max_concurrent_passes(&self) -> usize {
                64
            }
            fn occupies_calling_thread(&self) -> bool {
                false
            }
            fn credential_identity(&self) -> Option<[u8; 16]> {
                Some([3; 16])
            }
            fn fingerprint(&self) -> [u8; 16] {
                [9; 16]
            }
        }
        let cache = cache(4);
        let hosted = scoped(&cache, NS, &Arc::new(Hosted));
        assert_eq!(hosted.max_concurrent_passes(), 64);
        assert!(!hosted.occupies_calling_thread());
        assert_eq!(hosted.credential_identity(), Some([3; 16]));
        assert_eq!(hosted.fingerprint(), [9; 16]);
        let local = scoped(&cache, NS, &CountingMock::operator(fp(1)));
        assert!(
            local.occupies_calling_thread(),
            "a provider that occupies the thread must not be hidden by the cache",
        );
    }

    #[test]
    fn miss_then_hit_counts_one_inner_call() {
        let cache = cache(10);
        let mock = CountingMock::operator(fp(0x11));
        let d = scoped(&cache, NS, &mock);
        let v1 = block_on(d.embed("hello")).unwrap();
        let v2 = block_on(d.embed("hello")).unwrap();
        assert_eq!(v1, v2);
        assert_eq!(mock.calls(), 1, "second call must hit cache");
        let counts = cache.stats().of(CueBilling::Operator);
        assert_eq!(
            counts,
            CueCounts {
                hits: 1,
                misses: 1,
                evictions: 0,
                entries: 1
            }
        );
    }

    #[test]
    fn local_recall_cache_reads_only_the_query_row() {
        let cache = cache(4);
        let provider = CountingMock::operator(fp(1));
        let dispatcher = scoped(&cache, NS, &provider);
        assert_eq!(provider.cached_query("cue"), None);
        assert_eq!(dispatcher.cached_query("cue"), None);
        assert_eq!(provider.calls(), 0);
        assert_eq!(cache.stats().entries(), 0);

        block_on(dispatcher.embed("cue")).unwrap();
        assert_eq!(dispatcher.cached_query("cue"), None);
        assert_eq!(provider.calls(), 1);
        let query = block_on(dispatcher.embed_query("cue")).unwrap();
        assert_eq!(dispatcher.cached_query("cue"), Some(query));
        assert_eq!(provider.calls(), 2);
        assert_eq!(
            cache.stats().of(CueBilling::Operator),
            CueCounts {
                hits: 1,
                misses: 4,
                evictions: 0,
                entries: 2,
            }
        );
    }

    #[test]
    fn local_recall_cache_respects_scope_and_revoked_epochs() {
        let cache = cache(8);
        let provider = CountingMock::tenant(fp(1), fp(10));
        let original = scoped(&cache, NS, &provider);
        let query = block_on(original.embed_query("cue")).unwrap();
        let rotated = CountingMock::tenant(fp(1), fp(11));
        let new_model = CountingMock::tenant(fp(2), fp(10));
        let other_space = cache.scoped(
            NS,
            OTHER_SPACE,
            &(Arc::clone(&provider) as Arc<dyn Dispatcher>),
        );
        for dispatcher in [
            scoped(&cache, OTHER_NS, &provider),
            other_space,
            scoped(&cache, NS, &rotated),
            scoped(&cache, NS, &new_model),
        ] {
            assert_eq!(dispatcher.cached_query("cue"), None);
        }
        assert_eq!(provider.calls(), 1);
        assert_eq!(rotated.calls(), 0);
        assert_eq!(new_model.calls(), 0);
        assert_eq!(cache.stats().entries(), 1);

        assert_eq!(cache.purge_namespace(NS), 1);
        let current = scoped(&cache, NS, &provider);
        assert_eq!(current.cached_query("cue"), None);
        assert_eq!(block_on(current.embed_query("cue")).unwrap(), query);
        assert_eq!(current.cached_query("cue"), Some(query));
        assert_eq!(original.cached_query("cue"), None);
        assert_eq!(provider.calls(), 2);
    }

    /// The defect this cache replaces: one text cued from two namespaces is
    /// two rows, each filled by its own call. A shared row would let one
    /// tenant observe, by latency, which texts another tenant embedded.
    #[test]
    fn cache_never_shares_across_namespaces() {
        let cache = cache(10);
        let mock = CountingMock::operator(fp(0x12));
        let acme = scoped(&cache, NS, &mock);
        let globex = scoped(&cache, OTHER_NS, &mock);

        block_on(acme.embed_query("who owns billing")).unwrap();
        assert_eq!(mock.calls(), 1);
        block_on(globex.embed_query("who owns billing")).unwrap();
        let counts = cache.stats().of(CueBilling::Operator);
        assert_eq!(counts.misses, 2, "the second namespace must miss");
        assert_eq!(counts.hits, 0, "no cross-namespace hit");
        assert_eq!(mock.calls(), 2);
        assert_eq!(counts.entries, 2, "one row per namespace");

        // Each namespace now hits its own row only.
        block_on(acme.embed_query("who owns billing")).unwrap();
        assert_eq!(mock.calls(), 2);
        block_on(globex.embed_query("who owns billing")).unwrap();
        assert_eq!(cache.stats().of(CueBilling::Operator).hits, 2);
        assert_eq!(mock.calls(), 2);
    }

    #[test]
    fn cue_scope_each_dimension_misses() {
        let original = CountingMock::tenant(fp(1), fp(10));
        let rotated = CountingMock::tenant(fp(1), fp(11));
        let new_model = CountingMock::tenant(fp(2), fp(10));

        for (dimension, space, provider, role, text) in [
            ("space", OTHER_SPACE, &original, EmbedRole::Query, "cue"),
            ("credential", SPACE, &rotated, EmbedRole::Query, "cue"),
            ("model", SPACE, &new_model, EmbedRole::Query, "cue"),
            ("role", SPACE, &original, EmbedRole::Passage, "cue"),
            ("text", SPACE, &original, EmbedRole::Query, "other"),
        ] {
            let cache = cache(4);
            let base = scoped(&cache, NS, &original);
            let before = original.calls();
            block_on(base.embed_query("cue")).unwrap();
            assert_eq!(original.calls(), before + 1, "prime for {dimension}");

            let view = cache.scoped(NS, space, &(Arc::clone(provider) as Arc<dyn Dispatcher>));
            let embed = || match role {
                EmbedRole::Query => view.embed_query(text),
                EmbedRole::Passage => view.embed(text),
            };
            let before = provider.calls();
            block_on(embed()).unwrap();
            assert_eq!(provider.calls(), before + 1, "{dimension} must miss");
            block_on(embed()).unwrap();
            assert_eq!(provider.calls(), before + 1, "{dimension} must then hit");
        }
    }

    #[test]
    fn cue_scope_batch_uses_the_same_space_key_as_single() {
        let cache = cache(8);
        let mock = CountingMock::operator(fp(1));
        let first = scoped(&cache, NS, &mock);
        let second = cache.scoped(NS, OTHER_SPACE, &(Arc::clone(&mock) as Arc<dyn Dispatcher>));

        block_on(first.embed_query("cue")).unwrap();
        assert_eq!(mock.calls(), 1);
        block_on(first.embed_query_batch(&["cue"])).unwrap();
        assert_eq!(mock.calls(), 1, "the batch must hit in the first space");
        block_on(second.embed_query_batch(&["cue"])).unwrap();
        assert_eq!(mock.calls(), 2, "the batch must miss in the second space");
        block_on(second.embed_query("cue")).unwrap();
        assert_eq!(mock.calls(), 2, "the single must hit in the second space");
    }

    /// A namespace that replaced its credential, or moved from the operator's
    /// key to its own, never reads a row the previous credential paid for.
    #[test]
    fn a_new_credential_identity_misses() {
        let cache = cache(10);
        let first = CountingMock::tenant(fp(0x13), [1; 16]);
        let rotated = CountingMock::tenant(fp(0x13), [2; 16]);
        let operator = CountingMock::operator(fp(0x13));

        block_on(scoped(&cache, NS, &first).embed_query("cue")).unwrap();
        block_on(scoped(&cache, NS, &rotated).embed_query("cue")).unwrap();
        block_on(scoped(&cache, NS, &operator).embed_query("cue")).unwrap();

        assert_eq!(first.calls(), 1);
        assert_eq!(rotated.calls(), 1, "a rotated credential must miss");
        assert_eq!(operator.calls(), 1, "the operator must not read a BYO row");
        let stats = cache.stats();
        assert_eq!(stats.of(CueBilling::Byo).misses, 2);
        assert_eq!(stats.of(CueBilling::Byo).hits, 0);
        assert_eq!(stats.of(CueBilling::Operator).misses, 1);
        assert_eq!(stats.of(CueBilling::Operator).hits, 0);
    }

    /// A BYO-key vector is cached like an operator one: the tenant's provider
    /// is reached once for a repeated cue.
    #[test]
    fn a_byo_vector_is_served_from_the_cache_on_the_second_call() {
        let cache = cache(10);
        let tenant = CountingMock::tenant(fp(0x14), [7; 16]);
        let d = scoped(&cache, NS, &tenant);
        let first = block_on(d.embed_query("cue")).unwrap();
        let second = block_on(d.embed_query("cue")).unwrap();
        assert_eq!(first, second);
        assert_eq!(tenant.calls(), 1, "the tenant's provider is called once");
        assert_eq!(
            cache.stats().of(CueBilling::Byo),
            CueCounts {
                hits: 1,
                misses: 1,
                evictions: 0,
                entries: 1
            }
        );
        assert_eq!(cache.stats().of(CueBilling::Operator), CueCounts::default());
    }

    #[test]
    fn tenant_floor_byo_and_operator_rows_count_apart() {
        let cache = cache(2);
        let operator = CountingMock::operator(fp(0x15));
        let tenant = CountingMock::tenant(fp(0x15), [5; 16]);
        block_on(scoped(&cache, NS, &operator).embed("a")).unwrap();
        block_on(scoped(&cache, OTHER_NS, &tenant).embed("b")).unwrap();
        // Both namespaces are at their floor when the third row arrives.
        block_on(scoped(&cache, OTHER_NS, &tenant).embed("c")).unwrap();
        let stats = cache.stats();
        assert_eq!(stats.of(CueBilling::Operator).entries, 1);
        assert_eq!(stats.of(CueBilling::Operator).evictions, 0);
        assert_eq!(stats.of(CueBilling::Byo).entries, 1);
        assert_eq!(stats.of(CueBilling::Byo).evictions, 0);
        assert_eq!(stats.entries(), 2);
    }

    #[test]
    fn revoked_view_cannot_reinsert() {
        struct ParkedProvider {
            ready: AtomicBool,
        }

        impl Dispatcher for ParkedProvider {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(std::future::poll_fn(|_| {
                    if self.ready.load(Ordering::Relaxed) {
                        std::task::Poll::Ready(Ok([1.0; VECTOR_DIM]))
                    } else {
                        std::task::Poll::Pending
                    }
                }))
            }

            fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
                unreachable!("this fixture dispatches a single cue")
            }

            fn query_prefix(&self) -> &str {
                ""
            }

            fn credential_identity(&self) -> Option<[u8; 16]> {
                Some(fp(0x62))
            }

            fn fingerprint(&self) -> [u8; 16] {
                fp(0x61)
            }
        }

        let cache = cache(10);
        let provider = Arc::new(ParkedProvider {
            ready: AtomicBool::new(true),
        });
        let inner = Arc::clone(&provider) as Arc<dyn Dispatcher>;
        let old = cache.scoped(NS, SPACE, &inner);
        assert_eq!(
            block_on(old.embed("resident cue")).unwrap(),
            [1.0; VECTOR_DIM]
        );

        provider.ready.store(false, Ordering::Relaxed);
        let mut parked = old.embed("parked cue");
        assert!(block_on(futures_lite::future::poll_once(&mut parked)).is_none());

        let pending_resolution = cache.epoch(NS);
        assert_eq!(cache.purge_namespace(NS), 1);
        let late_view = cache.scoped_at(SPACE, &inner, pending_resolution);
        assert!(Arc::ptr_eq(&late_view, &inner));
        assert_eq!(cache.scoped_providers(), 0);

        provider.ready.store(true, Ordering::Relaxed);
        assert_eq!(block_on(parked).unwrap(), [1.0; VECTOR_DIM]);
        assert_eq!(cache.stats().entries(), 0, "revoked view reinserted a row");

        let fresh_provider = CountingMock::tenant(fp(0x61), fp(0x62));
        let fresh = scoped(&cache, NS, &fresh_provider);
        assert_eq!(
            block_on(fresh.embed("parked cue")).unwrap(),
            fresh_provider.vector_for("parked cue")
        );
        assert_eq!(fresh_provider.calls(), 1);
        provider.ready.store(false, Ordering::Relaxed);
        let mut old_query = old.embed("parked cue");
        assert!(block_on(futures_lite::future::poll_once(&mut old_query)).is_none());
    }

    /// Purging a namespace drops its operator and tenant rows and leaves every
    /// other namespace's.
    #[test]
    fn purge_removes_only_that_namespaces_rows() {
        let cache = cache(10);
        let operator = CountingMock::operator(fp(0x16));
        let tenant = CountingMock::tenant(fp(0x16), [6; 16]);
        block_on(scoped(&cache, NS, &operator).embed_query("a")).unwrap();
        block_on(scoped(&cache, NS, &tenant).embed_query("b")).unwrap();
        block_on(scoped(&cache, OTHER_NS, &operator).embed_query("a")).unwrap();
        assert_eq!(cache.stats().entries(), 3);

        assert_eq!(cache.purge_namespace(NS), 2);
        let stats = cache.stats();
        assert_eq!(stats.of(CueBilling::Byo).entries, 0);
        assert_eq!(stats.of(CueBilling::Operator).entries, 1);
        assert_eq!(
            stats.of(CueBilling::Operator).evictions,
            0,
            "a purge is not an eviction"
        );

        // The purged namespace reaches its provider again; the other still hits.
        block_on(scoped(&cache, NS, &operator).embed_query("a")).unwrap();
        block_on(scoped(&cache, OTHER_NS, &operator).embed_query("a")).unwrap();
        assert_eq!(operator.calls(), 3);
        assert_eq!(cache.purge_namespace("nobody"), 0);
    }

    /// A key is a function of the process's own secret: the same tuple keys
    /// differently under another secret, so a key observed or precomputed
    /// elsewhere selects nothing here.
    #[test]
    fn keys_differ_across_process_secrets() {
        let one = CueKeyer::generate().unwrap();
        let two = CueKeyer::generate().unwrap();
        let tag_one = one.namespace_tag(NS);
        let tag_two = two.namespace_tag(NS);
        assert_ne!(tag_one, tag_two);
        assert_ne!(
            one.key(&tag_one, SPACE, None, fp(1), EmbedRole::Query, "cue"),
            two.key(&tag_one, SPACE, None, fp(1), EmbedRole::Query, "cue"),
        );
        // Under one secret the key is stable.
        assert_eq!(
            one.key(&tag_one, SPACE, None, fp(1), EmbedRole::Query, "cue"),
            one.key(
                &one.namespace_tag(NS),
                SPACE,
                None,
                fp(1),
                EmbedRole::Query,
                "cue"
            ),
        );
    }

    /// Every field moves the key: namespace, credential, fingerprint, role and
    /// text. A field that did not would let two scopes share a row.
    #[test]
    fn every_field_moves_the_key() {
        let keyer = CueKeyer::generate().unwrap();
        let ns = keyer.namespace_tag(NS);
        let base = keyer.key(&ns, SPACE, None, fp(1), EmbedRole::Query, "cue");
        let variants = [
            keyer.key(
                &keyer.namespace_tag(OTHER_NS),
                SPACE,
                None,
                fp(1),
                EmbedRole::Query,
                "cue",
            ),
            keyer.key(&ns, SPACE, Some([0; 16]), fp(1), EmbedRole::Query, "cue"),
            keyer.key(&ns, SPACE, None, fp(2), EmbedRole::Query, "cue"),
            keyer.key(&ns, SPACE, None, fp(1), EmbedRole::Passage, "cue"),
            keyer.key(&ns, SPACE, None, fp(1), EmbedRole::Query, "cuE"),
            keyer.key(&ns, SPACE, None, fp(1), EmbedRole::Query, ""),
        ];
        for variant in variants {
            assert_ne!(base, variant);
        }
        // Length prefixing keeps a namespace/text split unambiguous.
        assert_ne!(keyer.namespace_tag("ab"), keyer.namespace_tag("a"));
    }

    #[test]
    fn the_secret_never_renders() {
        let keyer = CueKeyer::generate().unwrap();
        let rendered = format!("{keyer:?}");
        assert_eq!(rendered, "CueKeyer(<redacted>)");
        assert!(!rendered.contains(&format!("{:?}", &keyer.secret[..4])));
        let cache = cache(3);
        let rendered = format!("{cache:?}");
        assert!(rendered.contains("capacity_entries: 3"), "{rendered}");
        assert!(!rendered.contains("secret"), "{rendered}");
    }

    /// An empty query prefix is not a claim of symmetry: a provider that has
    /// not declared its two sides identical keeps them in separate rows.
    #[test]
    fn an_empty_prefix_alone_does_not_share_the_row() {
        let cache = cache(10);
        let mock = CountingMock::operator(fp(0x41));
        let d = scoped(&cache, NS, &mock);
        block_on(d.embed("cue")).unwrap();
        block_on(d.embed_query("cue")).unwrap();
        assert_eq!(mock.calls(), 2);
        assert_eq!(cache.stats().entries(), 2);
    }

    /// A provider whose two sides are one vector shares a single row.
    #[test]
    fn local_recall_cache_reads_a_symmetric_providers_passage_row() {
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
        let cache = cache(10);
        let inner = Arc::new(Symmetric {
            calls: AtomicU64::new(0),
        });
        let d = scoped(&cache, NS, &inner);
        let passage = block_on(d.embed("cue")).unwrap();
        assert_eq!(d.cached_query("cue"), Some(passage));
        let query = block_on(d.embed_query("cue")).unwrap();
        assert_eq!(passage, query);
        assert_eq!(inner.calls.load(Ordering::Relaxed), 1);
        assert_eq!(cache.stats().entries(), 1);
    }

    #[test]
    fn a_budget_bounds_what_the_cache_holds() {
        // Five entries' worth of budget, six distinct texts: the cache never
        // holds more than the budget covers.
        let cache = cache(5);
        let mock = CountingMock::operator(fp(0x88));
        let d = scoped(&cache, NS, &mock);
        for t in ["a", "b", "c", "d", "e", "f"] {
            block_on(d.embed(t)).unwrap();
        }
        let counts = cache.stats().of(CueBilling::Operator);
        assert_eq!(counts.entries, 5);
        assert_eq!(counts.evictions, 1);
        // The evicted, least recently used row misses again.
        block_on(d.embed("a")).unwrap();
        assert_eq!(mock.calls(), 7);
        assert_eq!(cache.stats().of(CueBilling::Operator).entries, 5);
    }

    #[test]
    fn a_budget_under_one_entry_disables_entirely() {
        let cache = CueCache::new(ENTRY_BYTES as u64 - 1, NonZeroUsize::MIN).unwrap();
        assert_eq!(cache.capacity_entries(), 0);
        let mock = CountingMock::operator(fp(0x44));
        let inner = Arc::clone(&mock) as Arc<dyn Dispatcher>;
        let d = cache.scoped(NS, SPACE, &inner);
        assert!(Arc::ptr_eq(&d, &inner), "a disabled cache wraps nothing");
        for _ in 0..3 {
            block_on(d.embed("x")).unwrap();
        }
        assert_eq!(mock.calls(), 3);
        assert_eq!(cache.stats(), CueStats::default());
        assert_eq!(cache.purge_namespace(NS), 0);
    }

    #[test]
    fn a_new_model_fingerprint_misses() {
        let cache = cache(4);
        let old = CountingMock::operator(fp(0x55));
        let new = CountingMock::operator(fp(0x56));
        let v_old = block_on(scoped(&cache, NS, &old).embed("ping")).unwrap();
        let v_new = block_on(scoped(&cache, NS, &new).embed("ping")).unwrap();
        assert_ne!(
            v_old, v_new,
            "another model's vector must not satisfy the lookup"
        );
        assert_eq!(new.calls(), 1);
        assert_eq!(cache.stats().of(CueBilling::Operator).hits, 0);
    }

    #[test]
    fn a_batch_is_passthrough_and_uncached() {
        let cache = cache(10);
        let mock = CountingMock::operator(fp(0x88));
        let d = scoped(&cache, NS, &mock);
        let out = block_on(d.embed_batch(&["a", "b", "c"])).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(cache.stats(), CueStats::default());
        assert_eq!(mock.calls(), 3);
        block_on(d.embed("a")).unwrap();
        assert_eq!(cache.stats().of(CueBilling::Operator).misses, 1);
    }

    /// A provider with four distinct paths, each answering with its own lane
    /// and counting its own calls.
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
        fn new() -> Arc<Self> {
            Arc::new(Self {
                passage_calls: AtomicU64::new(0),
                passage_batch_calls: AtomicU64::new(0),
                query_calls: AtomicU64::new(0),
                query_batch_calls: AtomicU64::new(0),
            })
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

    /// A query batch is answered by the provider's QUERY batch path; the
    /// passage batch stays on the passage path.
    #[test]
    fn each_batch_reaches_its_own_provider_path() {
        let cache = cache(10);
        let mock = FourWayMock::new();
        let d = scoped(&cache, NS, &mock);
        let queries = block_on(d.embed_query_batch(&["who owns billing", "ship date"])).unwrap();
        assert!(queries.iter().all(|v| v[0] == FOUR_WAY_QUERY_BATCH));
        let passages = block_on(d.embed_batch(&["priya works at stripe"])).unwrap();
        assert_eq!(passages[0][0], FOUR_WAY_PASSAGE_BATCH);
        assert_eq!(mock.counts(), (0, 1, 0, 1));
    }

    /// A query batch reads and fills the rows single queries use: only the
    /// texts with no row reach the provider, in one batch pass, the answer
    /// keeps the input order, and a repeat is served whole from the cache.
    #[test]
    fn a_query_batch_reads_and_fills_the_query_rows() {
        let cache = cache(10);
        let mock = FourWayMock::new();
        let d = scoped(&cache, NS, &mock);
        let single = block_on(d.embed_query("who owns billing")).unwrap();
        assert_eq!(single[0], FOUR_WAY_QUERY);

        let batch = block_on(d.embed_query_batch(&["who owns billing", "ship date"])).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0][0], FOUR_WAY_QUERY, "served from the single's row");
        assert_eq!(batch[1][0], FOUR_WAY_QUERY_BATCH, "filled by the batch");

        let repeat = block_on(d.embed_query_batch(&["ship date", "who owns billing"])).unwrap();
        assert_eq!(repeat[0][0], FOUR_WAY_QUERY_BATCH);
        assert_eq!(repeat[1][0], FOUR_WAY_QUERY);
        let again = block_on(d.embed_query("ship date")).unwrap();
        assert_eq!(
            again[0], FOUR_WAY_QUERY_BATCH,
            "a single reads the batch's row"
        );

        assert_eq!(mock.counts(), (0, 0, 1, 1));
        let stats = cache.stats().of(CueBilling::Operator);
        assert_eq!((stats.hits, stats.misses, stats.entries), (4, 2, 2));
    }

    /// Answers one vector fewer than it was sent.
    struct ShortBatch;

    impl Dispatcher for ShortBatch {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async { Ok([0.0; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len().saturating_sub(1)]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0x5B; 16]
        }
    }

    #[test]
    fn a_short_query_batch_fails_and_fills_nothing() {
        let cache = cache(10);
        let d = cache.scoped(NS, SPACE, &(Arc::new(ShortBatch) as Arc<dyn Dispatcher>));
        let err = block_on(d.embed_query_batch(&["a", "b"])).unwrap_err();
        assert!(
            matches!(
                err,
                EmbedError::ProviderRowCountMismatch {
                    expected: 2,
                    got: 1,
                    ..
                }
            ),
            "{err:?}"
        );
        assert_eq!(cache.stats().of(CueBilling::Operator).entries, 0);
    }

    /// One surface text is two rows, each filled from its own side, even for
    /// a provider with no query prefix.
    #[test]
    fn query_and_passage_are_separate_rows_without_a_prefix() {
        let cache = cache(10);
        let mock = FourWayMock::new();
        let d = scoped(&cache, NS, &mock);
        let passage = block_on(d.embed("priya works at stripe")).unwrap();
        let query = block_on(d.embed_query("priya works at stripe")).unwrap();
        assert_eq!(passage[0], FOUR_WAY_PASSAGE);
        assert_eq!(query[0], FOUR_WAY_QUERY);
        let passage_again = block_on(d.embed("priya works at stripe")).unwrap();
        let query_again = block_on(d.embed_query("priya works at stripe")).unwrap();
        assert_eq!(passage_again[0], FOUR_WAY_PASSAGE);
        assert_eq!(query_again[0], FOUR_WAY_QUERY);
        assert_eq!(mock.counts(), (1, 0, 1, 0));
        assert_eq!(cache.stats().of(CueBilling::Operator).hits, 2);
    }

    /// An error from the provider is not cached: the next call tries the
    /// provider again rather than being refused from a row.
    #[test]
    fn a_failed_embed_leaves_no_row() {
        struct Failing {
            calls: AtomicU64,
        }
        impl Dispatcher for Failing {
            fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
                Box::pin(async move {
                    self.calls.fetch_add(1, Ordering::Relaxed);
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
            fn credential_identity(&self) -> Option<[u8; 16]> {
                Some([4; 16])
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let cache = cache(10);
        let inner = Arc::new(Failing {
            calls: AtomicU64::new(0),
        });
        let d = scoped(&cache, NS, &inner);
        assert!(block_on(d.embed_query("x")).is_err());
        assert!(block_on(d.embed_query("x")).is_err());
        assert_eq!(inner.calls.load(Ordering::Relaxed), 2);
        let counts = cache.stats().of(CueBilling::Byo);
        assert_eq!(counts.entries, 0);
        assert_eq!(counts.misses, 2);
        assert_eq!(counts.hits, 0);
    }

    #[test]
    fn a_byte_budget_buys_whole_entries() {
        assert_eq!(entries_for_bytes(room_for(1)), 1);
        assert_eq!(entries_for_bytes(room_for(1_000)), 1_000);
        assert_eq!(entries_for_bytes(ENTRY_BYTES as u64 - 1), 0);
        assert_eq!(entries_for_bytes(0), 0);
        assert_eq!(entries_for_bytes(room_for(3) + ENTRY_BYTES as u64 / 2), 3);
        assert_eq!(
            entries_for_bytes(u64::MAX),
            (u64::MAX / ENTRY_BYTES as u64) as usize
        );
    }

    #[test]
    fn tenant_floor_entry_budget_includes_residency() {
        let word = std::mem::size_of::<usize>();
        let row_bytes = (VECTOR_DIM * 4 + 32 + 1).next_multiple_of(word) + word;
        assert_eq!(std::mem::size_of::<CueRow>(), row_bytes);
        let map_bytes = 4 * (32 + word + 1) + 3 * word;
        assert_eq!(
            ENTRY_BYTES,
            32 + row_bytes + ENTRY_OVERHEAD_BYTES + 64 * 12 / 5 + map_bytes
        );
    }

    #[test]
    fn tenant_floor_survives_neighbour_flood() {
        let cache = CueCache::new(room_for(4), NonZeroUsize::new(2).unwrap()).unwrap();
        let store = cache.store().unwrap();
        let mock = CountingMock::operator(fp(0x31));
        let quiet = scoped(&cache, NS, &mock);
        let busy = scoped(&cache, OTHER_NS, &mock);
        let quiet_tag = store.keyer.namespace_tag(NS);
        let busy_tag = store.keyer.namespace_tag(OTHER_NS);
        let texts_for = |tag: &NamespaceTag, stripe| {
            (0..)
                .map(|i| format!("cue {i}"))
                .filter(|text| {
                    let key = store
                        .keyer
                        .key(tag, SPACE, None, mock.fp, EmbedRole::Passage, text);
                    stripe_of(&key, 2) == stripe
                })
                .take(65)
                .collect::<Vec<_>>()
        };
        let quiet_texts = [texts_for(&quiet_tag, 0), texts_for(&quiet_tag, 1)];
        let busy_texts = [texts_for(&busy_tag, 0), texts_for(&busy_tag, 1)];
        for (quiet_texts, busy_texts) in quiet_texts.iter().zip(&busy_texts) {
            block_on(quiet.embed(&quiet_texts[0])).unwrap();
            block_on(busy.embed(&busy_texts[0])).unwrap();
        }

        let start = std::sync::Barrier::new(2);
        std::thread::scope(|threads| {
            let start = &start;
            let busy = &busy;
            for texts in &busy_texts {
                threads.spawn(move || {
                    start.wait();
                    for text in &texts[1..] {
                        block_on(busy.embed(text)).unwrap();
                    }
                });
            }
        });

        let residents = |tag: &NamespaceTag| {
            store
                .stripes
                .iter()
                .map(|stripe| {
                    stripe
                        .lock()
                        .rows
                        .iter()
                        .filter(|(_, row)| row.namespace == *tag)
                        .count()
                })
                .sum::<usize>()
        };
        assert_eq!(residents(&quiet_tag), 1);
        assert_eq!(residents(&busy_tag), 3);
        assert!(cache.stats().of(CueBilling::Operator).evictions > 1);
        let counters = store.residency.tenants.lock();
        assert_eq!(counters[&quiet_tag].load(Ordering::Relaxed), 1);
        assert_eq!(counters[&busy_tag].load(Ordering::Relaxed), 3);
        drop(counters);
        assert_eq!(cache.purge_namespace(NS), 1);
        assert!(!store.residency.tenants.lock().contains_key(&quiet_tag));
    }

    #[test]
    fn tenant_floor_probe_bound() {
        for capacity in [16, 1_024] {
            let cache = cache(capacity);
            let mock = CountingMock::operator(fp(0x31));
            for i in 0..9 {
                let view = scoped(&cache, &format!("quiet {i}"), &mock);
                block_on(view.embed("resident")).unwrap();
            }
            let busy = scoped(&cache, NS, &mock);
            for i in 9..capacity {
                block_on(busy.embed(&format!("resident {i}"))).unwrap();
            }

            let contender = scoped(&cache, OTHER_NS, &mock);
            let calls = mock.calls();
            for _ in 0..2 {
                assert_eq!(
                    block_on(contender.embed("uncached")).unwrap(),
                    mock.vector_for("uncached")
                );
                assert_eq!(cache.store().unwrap().stripes[0].lock().victim_probes, 8);
            }
            assert_eq!(mock.calls(), calls + 2);
            assert_eq!(cache.stats().entries(), capacity);
            assert_eq!(cache.stats().of(CueBilling::Operator).evictions, 0);
            assert_eq!(cache.store().unwrap().residency.tenants.lock().len(), 10);
        }
    }

    /// The byte budget bounds the whole cache, every namespace and every
    /// stripe together: many namespaces filling it never hold more than the
    /// budget covers.
    #[test]
    fn the_byte_bound_holds_across_namespaces() {
        let cache = cache(5);
        let mock = CountingMock::operator(fp(0x31));
        for namespace in ["acme", "globex", "initech"] {
            let view = scoped(&cache, namespace, &mock);
            for text in ["a", "b", "c", "d"] {
                block_on(view.embed(text)).unwrap();
                assert!(cache.stats().entries() <= 5);
            }
        }
        let counts = cache.stats().of(CueBilling::Operator);
        assert_eq!(counts.entries, 5);
        assert_eq!(
            counts.evictions,
            12 - 5,
            "every fill past the budget evicted one row"
        );
    }

    /// A striped cache keeps the whole budget, not a budget per stripe: its
    /// stripes' capacities sum to at most the entries the bytes buy, and a
    /// budget smaller than the stripe count gets fewer stripes.
    #[test]
    fn a_striped_cache_stays_within_its_budget() {
        let stripes = NonZeroUsize::new(8).unwrap();
        let cache = CueCache::new(room_for(20), stripes).unwrap();
        assert_eq!(cache.stripe_count(), 8);
        assert!(cache.capacity_entries() <= 20);
        let mock = CountingMock::operator(fp(0x32));
        let view = scoped(&cache, NS, &mock);
        for i in 0..1_000 {
            block_on(view.embed(&format!("cue {i}"))).unwrap();
            let held = cache.stats().entries();
            assert!(held <= 20, "{held} entries over a 20-entry budget");
        }
        assert_eq!(
            cache.stats().entries(),
            cache.capacity_entries() as u64,
            "every stripe filled to its share"
        );

        let small = CueCache::new(room_for(3), stripes).unwrap();
        assert_eq!(
            small.stripe_count(),
            3,
            "one entry per stripe at most three stripes"
        );
        assert_eq!(small.capacity_entries(), 3);

        let none = CueCache::new(ENTRY_BYTES as u64 - 1, stripes).unwrap();
        assert_eq!(none.stripe_count(), 0);
        assert_eq!(none.capacity_entries(), 0);
    }

    /// The stripe count follows the shard count, so shards do not all queue
    /// on one lock.
    #[test]
    fn the_stripe_count_follows_the_shard_count() {
        assert_eq!(stripes_for_shards(0).get(), 1);
        assert_eq!(stripes_for_shards(1).get(), 1);
        assert_eq!(stripes_for_shards(9).get(), 16);
        assert_eq!(stripes_for_shards(127).get(), 128);
        let cache = CueCache::for_shards(room_for(1_000), 9).unwrap();
        assert_eq!(cache.stripe_count(), 16);
    }

    /// Every call for one namespace and one provider answers the same
    /// scoped provider, so a caller that batches or bounds concurrency by the
    /// provider's allocation sees one provider; another namespace or another
    /// provider is another scoped provider.
    #[test]
    fn one_namespace_and_provider_share_one_scoped_provider() {
        let cache = CueCache::new(room_for(64), NonZeroUsize::new(4).unwrap()).unwrap();
        let operator = CountingMock::operator(fp(0x61)) as Arc<dyn Dispatcher>;
        let tenant = CountingMock::tenant(fp(0x61), [8; 16]) as Arc<dyn Dispatcher>;

        let first = cache.scoped(NS, SPACE, &operator);
        let second = cache.scoped(NS, SPACE, &Arc::clone(&operator));
        assert!(Arc::ptr_eq(&first, &second), "one namespace, one provider");
        assert!(!Arc::ptr_eq(
            &first,
            &cache.scoped(OTHER_NS, SPACE, &operator)
        ));
        assert!(!Arc::ptr_eq(&first, &cache.scoped(NS, SPACE, &tenant)));
        assert!(!Arc::ptr_eq(&first, &operator), "the provider is wrapped");
        assert_eq!(cache.scoped_providers(), 3);
    }

    /// A purge drops the namespace's scoped providers with its rows; the next
    /// call builds a fresh one, and other namespaces keep theirs.
    #[test]
    fn a_purge_drops_the_namespaces_scoped_providers() {
        let cache = cache(16);
        let operator = CountingMock::operator(fp(0x62)) as Arc<dyn Dispatcher>;
        let before = cache.scoped(NS, SPACE, &operator);
        let other = cache.scoped(OTHER_NS, SPACE, &operator);
        cache.purge_namespace(NS);
        assert_eq!(cache.scoped_providers(), 1);
        assert!(!Arc::ptr_eq(&before, &cache.scoped(NS, SPACE, &operator)));
        assert!(Arc::ptr_eq(
            &other,
            &cache.scoped(OTHER_NS, SPACE, &operator)
        ));
    }

    /// The scoped providers kept are bounded per stripe, the least recently
    /// handed out dropped first, and a dropped one releases its provider.
    #[test]
    fn the_scoped_providers_kept_are_bounded() {
        let cache = cache(16);
        let bound = SCOPED_PROVIDERS_PER_STRIPE.get();
        let mut providers = Vec::new();
        for i in 0..=bound {
            let inner = CountingMock::operator(fp(0x63)) as Arc<dyn Dispatcher>;
            drop(cache.scoped(&format!("ns-{i}"), SPACE, &inner));
            providers.push(inner);
        }
        assert_eq!(cache.scoped_providers(), bound);
        assert_eq!(
            Arc::strong_count(&providers[0]),
            1,
            "the least recently handed out scoped provider released its provider",
        );
        assert_eq!(Arc::strong_count(&providers[bound]), 2);
    }

    /// Inserts and purges racing on one namespace never show a resident
    /// count above the rows the budget holds: neither one wrapped below zero
    /// nor one counting a new row before its displaced one is counted out.
    #[test]
    fn the_resident_count_never_wraps_under_racing_purges() {
        use std::sync::atomic::AtomicBool;
        const CAPACITY: u64 = 64;
        let cache = Arc::new(cache(CAPACITY));
        let mock = CountingMock::operator(fp(0x64));
        let done = Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4)
            .map(|writer| {
                let cache = Arc::clone(&cache);
                let view = scoped(&cache, NS, &mock);
                std::thread::spawn(move || {
                    for i in 0..20_000 {
                        block_on(view.embed(&format!("{writer} {}", i % 128))).unwrap();
                    }
                })
            })
            .collect();
        let purger = {
            let cache = Arc::clone(&cache);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    cache.purge_namespace(NS);
                }
            })
        };
        let mut worst = 0;
        while writers.iter().any(|writer| !writer.is_finished()) {
            let stats = cache.stats();
            for billing in CueBilling::ALL {
                worst = worst.max(stats.of(billing).entries);
            }
        }
        done.store(true, Ordering::Relaxed);
        for writer in writers {
            writer.join().unwrap();
        }
        purger.join().unwrap();
        assert!(worst <= CAPACITY, "resident count read {worst}");
        cache.purge_namespace(NS);
        assert_eq!(cache.stats().entries(), 0);
    }

    /// Each stripe's namespace index holds exactly its resident rows through
    /// evictions, replacements and purges, so a purge that visits only the
    /// index finds every row of its namespace.
    #[test]
    fn the_namespace_index_tracks_the_resident_rows() {
        let cache = CueCache::new(room_for(24), NonZeroUsize::new(4).unwrap()).unwrap();
        let mock = CountingMock::operator(fp(0x65));
        let tenant = CountingMock::tenant(fp(0x65), [9; 16]);
        let namespaces = ["acme", "globex", "initech"];
        for round in 0..3 {
            for (n, namespace) in namespaces.iter().enumerate() {
                let operator = scoped(&cache, namespace, &mock);
                let byo = scoped(&cache, namespace, &tenant);
                for i in 0..10 {
                    block_on(operator.embed(&format!("cue {round} {n} {i}"))).unwrap();
                    block_on(byo.embed_query(&format!("cue {i}"))).unwrap();
                }
            }
            cache.purge_namespace(namespaces[round]);
            let store = cache.store().unwrap();
            for stripe in &*store.stripes {
                let stripe = stripe.lock();
                let mut resident: Vec<IndexKey> = stripe
                    .rows
                    .iter()
                    .map(|(key, row)| (row.namespace, *key))
                    .collect();
                resident.sort_unstable();
                let indexed: Vec<IndexKey> = stripe.by_namespace.iter().copied().collect();
                assert_eq!(indexed, resident, "round {round}");
            }
            let purged = store.keyer.namespace_tag(namespaces[round]);
            assert!(store.stripes.iter().all(|stripe| stripe
                .lock()
                .rows
                .iter()
                .all(|(_, row)| row.namespace != purged)));
            let held: u64 = store
                .stripes
                .iter()
                .map(|stripe| stripe.lock().rows.len() as u64)
                .sum();
            assert_eq!(cache.stats().entries(), held);
        }
    }

    /// A purge reaches every stripe: a namespace's rows are gone wherever
    /// their keys landed, and other namespaces' rows stay.
    #[test]
    fn a_purge_reaches_every_stripe() {
        let cache = CueCache::new(room_for(512), NonZeroUsize::new(8).unwrap()).unwrap();
        let mock = CountingMock::operator(fp(0x33));
        let acme = scoped(&cache, NS, &mock);
        let globex = scoped(&cache, OTHER_NS, &mock);
        for i in 0..16 {
            block_on(acme.embed(&format!("cue {i}"))).unwrap();
            block_on(globex.embed(&format!("cue {i}"))).unwrap();
        }
        assert_eq!(cache.stats().entries(), 32);
        assert_eq!(cache.purge_namespace(NS), 16);
        assert_eq!(cache.stats().entries(), 16);
        for i in 0..16 {
            block_on(globex.embed(&format!("cue {i}"))).unwrap();
        }
        assert_eq!(mock.calls(), 32, "the other namespace's rows all survive");
    }
}
