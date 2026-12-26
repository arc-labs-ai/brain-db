//! One shard's vector bytes and the eviction order for graphs and decoded chunks.

use std::cmp::Ordering as PriorityOrdering;
use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use brain_index::{ivf::chunk::DecodedChunk, CompactHnsw};
use brain_storage::vector_index::ChunkPointer;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::resident_space_vectors::{AnnGraph, KeyDomain, PinnedBytes, ViewBudget};

/// The generation, stored extent and key domain that identify a decoded chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkKey {
    identity: SpaceIdentity,
    pointer: ChunkPointer,
    domain: KeyDomain,
}

impl ChunkKey {
    #[must_use]
    pub fn new(identity: SpaceIdentity, pointer: ChunkPointer, domain: KeyDomain) -> Self {
        Self {
            identity,
            pointer,
            domain,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EntryKey {
    Graph(u64),
    Chunk(ChunkKey),
}

#[derive(Clone, Copy, Debug)]
struct Priority(f64);

impl PartialEq for Priority {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Priority {}

impl PartialOrd for Priority {
    fn partial_cmp(&self, other: &Self) -> Option<PriorityOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for Priority {
    fn cmp(&self, other: &Self) -> PriorityOrdering {
        self.0.total_cmp(&other.0)
    }
}

enum Held {
    Graph(Weak<AnnGraph>),
    Chunk(Arc<DecodedChunk>),
}

type Rank = (Priority, u64, u64);

struct Entry {
    held: Held,
    bytes: u64,
    frequency: u64,
    reload_cost: Duration,
    priority: Priority,
    last_used: u64,
    serial: u64,
}

impl Entry {
    fn rank(&self) -> Rank {
        (self.priority, self.last_used, self.serial)
    }

    fn price(&mut self, inflation: f64) {
        // An empty entry has a one-byte denominator so its priority is defined.
        self.priority = Priority(
            inflation
                + self.frequency as f64 * self.reload_cost.as_nanos() as f64
                    / self.bytes.max(1) as f64,
        );
    }
}

/// GreedyDual-Size-Frequency. Each eviction advances the inflation term to the
/// victim's priority. Equal priorities prefer the older access, then the older entry.
#[derive(Default)]
struct Gdsf {
    inflation: f64,
    entries: HashMap<EntryKey, Entry>,
    order: BTreeMap<Rank, EntryKey>,
    next_serial: u64,
}

impl Gdsf {
    fn serial(&mut self) -> u64 {
        let serial = self.next_serial;
        // A distinct serial separates entries with the same priority and access time.
        self.next_serial = serial.checked_add(1).expect("cache entry serial exhausted");
        serial
    }

    fn insert(&mut self, key: EntryKey, mut entry: Entry) {
        entry.price(self.inflation);
        self.order.insert(entry.rank(), key);
        self.entries.insert(key, entry);
    }

    fn remove(&mut self, key: EntryKey) -> Option<Entry> {
        let entry = self.entries.remove(&key)?;
        self.order.remove(&entry.rank());
        Some(entry)
    }

    fn update(&mut self, key: EntryKey, update: impl FnOnce(&mut Entry)) -> Option<&Entry> {
        let entry = self.entries.get_mut(&key)?;
        // A skipped entry returns to the order after the eviction pass examines its peers.
        let ordered = self.order.remove(&entry.rank()).is_some();
        update(entry);
        entry.price(self.inflation);
        if ordered {
            self.order.insert(entry.rank(), key);
        }
        Some(entry)
    }

    fn touch(&mut self, key: EntryKey, now: u64) -> Option<&Entry> {
        self.update(key, |entry| {
            // Each access contributes one to the lifetime frequency.
            entry.frequency = entry.frequency.saturating_add(1);
            entry.last_used = entry.last_used.max(now);
        })
    }

    fn chunk(&mut self, key: ChunkKey, now: u64) -> Option<Arc<DecodedChunk>> {
        match &self.touch(EntryKey::Chunk(key), now)?.held {
            Held::Chunk(chunk) => Some(Arc::clone(chunk)),
            Held::Graph(_) => unreachable!("a chunk key holds a chunk"),
        }
    }
}

/// The graph side of eviction. The cache may attempt to detach a graph under
/// its lock, and drops the detached index before releasing its charge.
pub trait GraphEviction {
    fn evict(graph: &Arc<Self>, before: Option<u64>) -> Option<CompactHnsw>;
    fn release_evicted(&self);
}

/// The shard's shared charge for pinned bytes, memory ANN nodes and cached chunks.
pub struct VectorBudget {
    capacity: u64,
    reserved: AtomicU64,
    pinned: AtomicU64,
    cached: AtomicU64,
    erasures: AtomicU64,
    epoch: Instant,
    cache: Mutex<Gdsf>,
    weak: Weak<Self>,
    #[cfg(test)]
    pub eviction_attempts: AtomicU64,
}

impl VectorBudget {
    /// A budget of `bytes`, the shard's share of the machine's index memory.
    #[must_use]
    pub fn new(bytes: u64) -> Arc<Self> {
        Arc::new_cyclic(|weak| Self {
            capacity: bytes,
            reserved: AtomicU64::default(),
            pinned: AtomicU64::default(),
            cached: AtomicU64::default(),
            erasures: AtomicU64::default(),
            epoch: Instant::now(),
            cache: Mutex::default(),
            weak: weak.clone(),
            #[cfg(test)]
            eviction_attempts: AtomicU64::default(),
        })
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Bytes charged across all vector structures.
    pub fn reserved(&self) -> u64 {
        self.reserved.load(Ordering::Acquire)
    }

    /// Bytes held by explicit pinned reservations.
    pub fn pinned(&self) -> u64 {
        self.pinned.load(Ordering::Acquire)
    }

    /// Bytes charged to decoded chunks still in the cache.
    pub fn cached_bytes(&self) -> u64 {
        self.cached.load(Ordering::Acquire)
    }

    /// The bytes the budget can give unpinned structures: its capacity less the
    /// pinned bytes, which no eviction frees. An index needing more cannot fit.
    pub fn unpinned(&self) -> u64 {
        self.capacity.saturating_sub(self.pinned())
    }

    /// Whether pinned bytes leave room to retry `DiskIvf::begin_load` from
    /// `OverBudget`. The load still has to reserve its bytes.
    pub fn could_pin(&self, bytes: u64) -> bool {
        bytes <= self.capacity - self.pinned()
    }

    fn now(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn fits(&self, bytes: u64) -> bool {
        bytes <= self.capacity - self.reserved()
    }

    /// Reserve `bytes`; a refusal reserves nothing.
    fn try_reserve(&self, bytes: u64) -> bool {
        self.reserved
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                held.checked_add(bytes)
                    .filter(|&next| next <= self.capacity)
            })
            .is_ok()
    }

    fn release(&self, bytes: u64) {
        self.reserved.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// Free room by priority. Active entries and graphs at or after the
    /// requester's creation keep their charges. Work is O(e·log n) for e
    /// examined entries among n cached entries.
    fn make_room(&self, bytes: u64, before: Option<u64>) {
        #[cfg(test)]
        // Each overfull request contributes one attempt, independent of its victim count.
        self.eviction_attempts.fetch_add(1, Ordering::Relaxed);

        let mut skipped = Vec::new();
        loop {
            let mut cache = self.cache.lock();
            if self.fits(bytes) {
                break;
            }
            let Some(((priority, _, _), key)) = cache.order.pop_first() else {
                break;
            };
            match &cache.entries[&key].held {
                // The cache holds the sole Arc for an idle chunk.
                Held::Chunk(chunk) if Arc::strong_count(chunk) == 1 => {
                    let entry = cache.remove(key).expect("ordered entry exists");
                    cache.inflation = priority.0;
                    drop(cache);
                    let Entry { held, bytes, .. } = entry;
                    drop(held);
                    self.release_cached(bytes);
                }
                Held::Chunk(_) => skipped.push(key),
                Held::Graph(weak) => {
                    let Some(graph) = weak.upgrade() else {
                        cache.remove(key);
                        continue;
                    };
                    let index = AnnGraph::evict(&graph, before);
                    if index.is_some() {
                        cache.remove(key);
                        cache.inflation = priority.0;
                    } else {
                        skipped.push(key);
                    }
                    drop(cache);
                    if let Some(index) = index {
                        drop(index);
                        graph.release_evicted();
                    }
                }
            }
        }
        if !skipped.is_empty() {
            let mut cache = self.cache.lock();
            for key in skipped {
                if let Some(entry) = cache.entries.get(&key) {
                    let rank = entry.rank();
                    cache.order.insert(rank, key);
                }
            }
        }
    }

    /// Get a cached plaintext chunk and count the access.
    pub fn chunk(&self, key: &ChunkKey) -> Option<Arc<DecodedChunk>> {
        self.cache.lock().chunk(*key, self.now())
    }

    /// Capture the cache fence before checking custody and opening the chunk.
    pub fn begin_chunk_load(&self) -> ChunkLoad<'_> {
        ChunkLoad {
            budget: self,
            erasures: self.erasures.load(Ordering::Acquire),
        }
    }

    fn insert_chunk(
        &self,
        load: ChunkLoad<'_>,
        key: ChunkKey,
        chunk: DecodedChunk,
        reload_cost: Duration,
    ) -> Arc<DecodedChunk> {
        // Charge the decoded handle and the plaintext buffer it owns.
        let bytes = (chunk.byte_len() + size_of::<DecodedChunk>()) as u64;
        let mut cache = self.cache.lock();
        if !load.can_admit() {
            return Arc::new(chunk);
        }
        if let Some(cached) = cache.chunk(key, self.now()) {
            return cached;
        }
        let reserved = if self.try_reserve(bytes) {
            true
        } else {
            drop(cache);
            self.make_room(bytes, None);
            cache = self.cache.lock();
            if !load.can_admit() {
                return Arc::new(chunk);
            }
            if let Some(cached) = cache.chunk(key, self.now()) {
                return cached;
            }
            self.try_reserve(bytes)
        };
        let chunk = Arc::new(chunk);
        if reserved {
            let serial = cache.serial();
            let entry = Entry {
                held: Held::Chunk(Arc::clone(&chunk)),
                bytes,
                // Admission supplies the first access that loaded the chunk.
                frequency: 1,
                reload_cost,
                priority: Priority(cache.inflation),
                last_used: self.now(),
                serial,
            };
            cache.insert(EntryKey::Chunk(key), entry);
            self.cached.fetch_add(bytes, Ordering::AcqRel);
        }
        chunk
    }

    /// After custody destroys a subject's key, fence outstanding loads and
    /// evict its decoded chunks in this generation. Existing readers keep
    /// their Arcs. Returns the bytes released from the cache.
    pub fn forget_domain(&self, identity: SpaceIdentity, domain: KeyDomain) -> u64 {
        let mut cache = self.cache.lock();
        self.erasures.fetch_add(1, Ordering::Release);
        let in_domain = |key| matches!(key, EntryKey::Chunk(chunk) if chunk.identity == identity && chunk.domain == domain);
        cache.order.retain(|_, key| !in_domain(*key));
        let mut released = 0;
        cache.entries.retain(|&key, entry| {
            if in_domain(key) {
                released += entry.bytes;
                false
            } else {
                true
            }
        });
        self.release_cached(released);
        released
    }

    fn release_cached(&self, bytes: u64) {
        self.cached.fetch_sub(bytes, Ordering::AcqRel);
        self.release(bytes);
    }
}

/// A load under the cache fence current before the chunk was opened.
pub struct ChunkLoad<'a> {
    budget: &'a VectorBudget,
    erasures: u64,
}

impl ChunkLoad<'_> {
    /// Cache the chunk if it fits and no erasure crossed the load.
    /// A concurrent insertion wins for the same key. A refused admission
    /// returns the decoded chunk for the caller's probe.
    pub fn admit(
        self,
        key: ChunkKey,
        chunk: DecodedChunk,
        reload_cost: Duration,
    ) -> Arc<DecodedChunk> {
        self.budget.insert_chunk(self, key, chunk, reload_cost)
    }

    fn can_admit(&self) -> bool {
        self.budget.erasures.load(Ordering::Acquire) == self.erasures
    }
}

impl std::fmt::Debug for VectorBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorBudget")
            .field("capacity", &self.capacity())
            .field("reserved", &self.reserved())
            .field("pinned", &self.pinned())
            .field("cached", &self.cached_bytes())
            .finish_non_exhaustive()
    }
}

impl ViewBudget for VectorBudget {
    fn pin(&self, bytes: u64) -> Option<PinnedBytes> {
        if !self.could_pin(bytes) {
            return None;
        }
        if !self.try_reserve(bytes) {
            self.make_room(bytes, None);
            if !self.try_reserve(bytes) {
                return None;
            }
        }
        self.pinned.fetch_add(bytes, Ordering::AcqRel);
        Some(PinnedBytes::new(
            bytes,
            PinGuard {
                budget: self.weak.clone(),
                bytes,
            },
        ))
    }
}

/// A graph's charge and cache entry, both released when the graph drops.
#[derive(Debug)]
pub struct Reservation {
    budget: Arc<VectorBudget>,
    bytes: AtomicU64,
    serial: OnceLock<u64>,
}

impl Reservation {
    pub fn new(budget: &Arc<VectorBudget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            bytes: AtomicU64::default(),
            serial: OnceLock::new(),
        }
    }

    pub fn budget(&self) -> &Arc<VectorBudget> {
        &self.budget
    }

    pub fn now(&self) -> u64 {
        self.budget.now()
    }

    pub fn register_graph(&self, graph: &Arc<AnnGraph>, created: u64) {
        let mut cache = self.budget.cache.lock();
        let serial = cache.serial();
        let priority = Priority(cache.inflation);
        cache.insert(
            EntryKey::Graph(serial),
            Entry {
                held: Held::Graph(Arc::downgrade(graph)),
                // A new build has no nodes, measured rebuild time or probes.
                bytes: 0,
                frequency: 0,
                reload_cost: Duration::ZERO,
                priority,
                last_used: created,
                serial,
            },
        );
        assert!(self.serial.set(serial).is_ok());
    }

    fn key(&self) -> EntryKey {
        EntryKey::Graph(*self.serial.get().expect("graph is registered before use"))
    }

    pub fn touch(&self, now: u64) {
        self.budget.cache.lock().touch(self.key(), now);
    }

    pub fn resize(&self, reload_cost: Option<Duration>) {
        self.budget.cache.lock().update(self.key(), |entry| {
            entry.bytes = self.bytes();
            if let Some(cost) = reload_cost {
                entry.reload_cost = cost;
            }
        });
    }

    pub fn make_room(&self, bytes: u64, created: u64) {
        self.budget.make_room(bytes, Some(created));
    }

    pub fn grow(&self, bytes: u64) -> bool {
        if !self.budget.try_reserve(bytes) {
            return false;
        }
        self.bytes.fetch_add(bytes, Ordering::AcqRel);
        true
    }

    pub fn shrink(&self, bytes: u64) {
        self.bytes.fetch_sub(bytes, Ordering::AcqRel);
        self.budget.release(bytes);
    }

    pub fn release_all(&self) {
        let bytes = self.bytes.swap(0, Ordering::AcqRel);
        self.budget.release(bytes);
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Acquire)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(&serial) = self.serial.get() {
            self.budget.cache.lock().remove(EntryKey::Graph(serial));
        }
        self.budget.release(*self.bytes.get_mut());
    }
}

struct PinGuard {
    budget: Weak<VectorBudget>,
    bytes: u64,
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        if let Some(budget) = self.budget.upgrade() {
            budget.pinned.fetch_sub(self.bytes, Ordering::AcqRel);
            budget.release(self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::VECTOR_DIM;
    use brain_index::ivf::chunk::{self, ChunkRow};
    use brain_index::rabitq::{CodeBits, RabitqEncoder, RotatedCentroid, Rotation, BLOCK_CODES};
    use brain_index::IndexParams;
    use brain_storage::frames::FRAME_NONCE_BYTES;
    use brain_storage::vector_index::{IndexBinding, Manifest, ManifestDraft, CHUNK_POINTER_BYTES};
    use brain_storage::GenerationFileIdentity;
    use proptest::prelude::*;

    use super::super::resident_space_vectors::fixture::{
        axis, identity, Generation, Memory, ALICE,
    };
    use super::super::resident_space_vectors::{
        ann_bytes_per_node, AnnBuildStart, AnnBuildStep, Calibration, DiskIvf, DiskIvfState,
        DiskIvfView, ListRow, ManifestOpenRefused, ManifestOpener, ManifestPayload, MemoryAnn,
    };
    use super::*;
    use crate::query::AnnState;

    // Model a positive reload cost in the cache clock's smallest unit.
    const RELOAD: Duration = Duration::from_nanos(1);

    fn key(segment: u64, domain: KeyDomain) -> ChunkKey {
        // Model distinct segment ids in the first field of the pointer layout.
        let mut pointer = [0; CHUNK_POINTER_BYTES];
        pointer[..size_of::<u64>()].copy_from_slice(&segment.to_le_bytes());
        ChunkKey::new(identity(1), ChunkPointer::from_bytes(&pointer), domain)
    }

    fn decoded(count: usize) -> DecodedChunk {
        // Use one-bit codes and a fixed rotation for reproducible chunk sizes.
        let bits = CodeBits::new(1).unwrap();
        let rotation = Rotation::from_seed(0);
        let centroid = RotatedCentroid::new(&rotation, &[0.0; VECTOR_DIM]).unwrap();
        let encoder = RabitqEncoder::new(rotation, bits);
        let code = encoder.encode(&axis(0), &centroid).unwrap();
        let rows: Vec<_> = (0..count)
            .map(|i| ChunkRow {
                key: (i as u128).to_be_bytes(),
                code: code.clone(),
            })
            .collect();
        DecodedChunk::from_plaintext(chunk::encode(bits, &rows).unwrap()).unwrap()
    }

    fn charge(chunk: &DecodedChunk) -> u64 {
        (chunk.byte_len() + size_of::<DecodedChunk>()) as u64
    }

    #[test]
    fn pinned_reservations_are_never_evicted() {
        // One pin and one cached chunk split the capacity.
        let first = decoded(1);
        let bytes = charge(&first);
        let budget = VectorBudget::new(bytes + bytes);
        let pin = budget.pin(bytes).unwrap();
        let cached_key = key(0, KeyDomain::Space);
        let cached = budget.begin_chunk_load().admit(cached_key, first, RELOAD);
        let duplicate = budget
            .begin_chunk_load()
            .admit(cached_key, decoded(cached.rows()), RELOAD);
        assert!(Arc::ptr_eq(&cached, &duplicate));

        // A probe holding the only cache entry forces the next chunk to stay uncached.
        let overflow_key = key(1, KeyDomain::Space);
        let overflow =
            budget
                .begin_chunk_load()
                .admit(overflow_key, decoded(cached.rows()), RELOAD);
        assert_eq!(overflow.rows(), cached.rows());
        assert!(budget.chunk(&overflow_key).is_none());
        drop((cached, duplicate));
        // Even evicting the idle chunk leaves this reservation one byte short.
        assert!(budget.pin(bytes + 1).is_none());
        assert!(budget.chunk(&cached_key).is_some());
        assert_eq!(budget.pinned(), pin.bytes());
        assert_eq!(budget.reserved(), budget.capacity());
    }

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Pin(u16),
        DropPin(usize),
        Insert(u8, bool, usize, u16),
        Hit(u8, bool),
        Forget(bool),
    }

    fn operations() -> impl Strategy<Value = Op> {
        // Two code blocks exercise empty, full and partially filled block layouts.
        let counts = 0..=2 * BLOCK_CODES;
        // Reuse a key set with one member per bit of the generated segment id.
        let keys = 0..u8::BITS as u8;
        prop_oneof![
            any::<u16>().prop_map(Op::Pin),
            any::<usize>().prop_map(Op::DropPin),
            (keys.clone(), any::<bool>(), counts, any::<u16>())
                .prop_map(|(id, subject, rows, cost)| Op::Insert(id, subject, rows, cost)),
            (keys, any::<bool>()).prop_map(|(id, subject)| Op::Hit(id, subject)),
            any::<bool>().prop_map(Op::Forget),
        ]
    }

    fn domain(subject: bool) -> KeyDomain {
        if subject {
            KeyDomain::Subject(ALICE)
        } else {
            KeyDomain::Space
        }
    }

    proptest! {
        #[test]
        fn the_cache_never_holds_more_than_its_budget(
            capacity in any::<u16>(),
            ops in prop::collection::vec(operations(), ..=BLOCK_CODES),
        ) {
            let budget = VectorBudget::new(u64::from(capacity));
            let mut pins = Vec::new();
            for op in ops {
                match op {
                    Op::Pin(bytes) => pins.extend(budget.pin(u64::from(bytes))),
                    Op::DropPin(i) if !pins.is_empty() => {
                        pins.swap_remove(i % pins.len());
                    }
                    Op::DropPin(_) => {}
                    Op::Insert(id, subject, rows, cost) => {
                        budget.begin_chunk_load().admit(
                            key(u64::from(id), domain(subject)),
                            decoded(rows),
                            Duration::from_nanos(u64::from(cost)),
                        );
                    }
                    Op::Hit(id, subject) => {
                        budget.chunk(&key(u64::from(id), domain(subject)));
                    }
                    Op::Forget(subject) => {
                        let before = budget.cached_bytes();
                        let released = budget.forget_domain(identity(1), domain(subject));
                        prop_assert_eq!(before - budget.cached_bytes(), released);
                    }
                }
                prop_assert!(budget.reserved() <= budget.capacity());
                prop_assert_eq!(budget.reserved(), budget.pinned() + budget.cached_bytes());
            }
        }
    }

    #[test]
    fn an_idle_graph_yields_to_a_busier_chunk_set() {
        // One memory builds one ANN node. Two separately addressed chunks
        // occupy the rest of the budget.
        let generation = Generation::new(1);
        generation.add(&[Memory::new(1, axis(0))]);
        let params = IndexParams::default();
        let ann = MemoryAnn::new(generation.identity, params).unwrap();
        let keys = [key(0, KeyDomain::Space), key(1, KeyDomain::Space)];
        let node_bytes = ann_bytes_per_node(params);
        let chunk = decoded(1);
        let budget = VectorBudget::new(node_bytes + keys.len() as u64 * charge(&chunk));

        ann.want(1);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::Started);
        let step = generation
            .snapshot(|snapshot| ann.build_step(snapshot))
            .unwrap();
        assert_eq!(step, AnnBuildStep::Ready);

        for key in keys {
            budget
                .begin_chunk_load()
                .admit(key, decoded(chunk.rows()), RELOAD);
            // Visit each chunk once for every possible probe start in a code block.
            for _ in 0..BLOCK_CODES {
                assert!(budget.chunk(&key).is_some());
            }
        }
        assert_eq!(budget.reserved(), budget.capacity());

        let pin = budget.pin(node_bytes).unwrap();
        assert_eq!(ann.pin().state(), AnnState::Absent);
        assert!(keys.iter().all(|key| budget.chunk(key).is_some()));
        assert_eq!(budget.reserved(), pin.bytes() + budget.cached_bytes());
    }

    struct Plaintext;

    impl ManifestOpener for Plaintext {
        fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
            Ok(manifest.sealed_payload().to_vec())
        }
    }

    fn view(sequence: u64) -> DiskIvfView {
        // One live list and no on-disk chunks are sufficient to charge the directory.
        let binding = IndexBinding::new(identity(1), GenerationFileIdentity::mint(), [0; 16]);
        let payload = ManifestPayload::Base {
            erasure_epoch: 0,
            rotation_seed: 0,
            lists: vec![ListRow::new(axis(0), 0.0, 0, 0).unwrap()],
            calibration: Calibration::default(),
            chunks: Vec::new(),
        };
        let manifest = ManifestDraft::base(sequence, binding, Vec::new())
            .unwrap()
            .finish(&[0; FRAME_NONCE_BYTES], &payload.encode().unwrap())
            .unwrap();
        DiskIvfView::load(
            vec![(sequence, manifest.as_bytes().to_vec())],
            &binding,
            &Plaintext,
        )
        .unwrap()
    }

    #[test]
    fn a_view_refused_by_the_budget_reads_over_budget_and_loads_once_bytes_free() {
        // The first published view and one competing pin each need the whole budget.
        let sequence = 1;
        let disk = DiskIvf::new();
        let decoded = view(sequence);
        let bytes = decoded.resident_bytes();
        let budget = VectorBudget::new(bytes);
        let blocker = budget.pin(bytes).unwrap();
        disk.published(sequence);

        let ticket = disk.begin_load().unwrap();
        assert_eq!(
            disk.finish_load(ticket, Ok(decoded), budget.as_ref()),
            DiskIvfState::OverBudget { bytes }
        );
        assert_eq!(disk.state(), DiskIvfState::OverBudget { bytes });
        assert!(!budget.could_pin(bytes));

        drop(blocker);
        assert!(budget.could_pin(bytes));
        let ticket = disk.begin_load().unwrap();
        assert!(matches!(
            disk.finish_load(ticket, Ok(view(sequence)), budget.as_ref()),
            DiskIvfState::Ready { seq, .. } if seq == sequence
        ));
        assert!(matches!(disk.state(), DiskIvfState::Ready { .. }));
        assert_eq!(budget.pinned(), bytes);
    }
}
