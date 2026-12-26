//! Which spaces hold queued work, per kind of work, kept in memory beside the
//! durable hint rows of each namespace's control store.
//!
//! A space's first mark of a kind writes the durable row before the write
//! that queues the work reaches the WAL; later marks of a marked space do no
//! I/O. A clear removes the row only when no mark of that space and kind
//! happened since its caller observed the hint and then read the work, so a
//! clear never drops a mark whose work the caller did not see. The caller
//! reads the work under the space's write permit, after every earlier write
//! to the space has applied.
//!
//! The state lock is never held across control-store I/O. A clear opens the
//! control store's write transaction before it checks its observation, so a
//! mark that starts after the check commits after the clear.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use arc_swap::ArcSwap;
use brain_core::NamespaceId;
use brain_metadata::{
    work_pending_clear, work_pending_list, work_pending_mark, MetadataDb, SpaceWork,
};
use brain_ops::OpError;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::ExecError;
use parking_lot::Mutex;

use super::super::errors::unavailable;
use super::SlotKey;

/// Spaces tracked in memory per kind of work. Marks beyond it are written
/// durably on every call and found again by the next load.
const TRACKED_SPACES_PER_KIND: usize = 4096;

/// The control stores the hints are kept in.
pub trait HintStores {
    /// The control store of `namespace`.
    fn control(&self, namespace: NamespaceId) -> Result<Arc<MetadataDb>, OpError>;

    /// Every tenant namespace with a control store on this shard.
    fn namespaces(&self) -> Result<Vec<NamespaceId>, OpError>;
}

impl HintStores for NamespaceStores {
    fn control(&self, namespace: NamespaceId) -> Result<Arc<MetadataDb>, OpError> {
        self.get(namespace).map_err(OpError::from)
    }

    fn namespaces(&self) -> Result<Vec<NamespaceId>, OpError> {
        let catalog = self.catalog();
        Ok(catalog
            .snapshot()
            .keys()
            .copied()
            .filter(|namespace| !namespace.is_system())
            .filter(|namespace| {
                catalog
                    .lookup(*namespace)
                    .is_some_and(|paths| paths.metadata_db().is_file())
            })
            .collect())
    }
}

/// The spaces with `kind` pending, as last published. `truncated` means more
/// spaces hold durable hints than memory tracks; `loaded` is false until the
/// durable hints were read.
pub struct HintSnapshot {
    loaded: bool,
    #[cfg_attr(not(test), expect(dead_code))]
    truncated: bool,
    spaces: Arc<[SlotKey]>,
}

impl HintSnapshot {
    pub fn loaded(&self) -> bool {
        self.loaded
    }

    #[cfg(test)]
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// In key order.
    pub fn spaces(&self) -> &[SlotKey] {
        &self.spaces
    }
}

/// What a clear's caller saw of one space's hint before it read the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HintObservation {
    key: SlotKey,
    kind: SpaceWork,
    seen: Seen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// Durably marked by the mark numbered `sequence`.
    Marked { sequence: u64 },
    /// A first mark was still being written.
    Marking,
    /// Not tracked; `untracked` marks of this kind had gone to the
    /// durable rows alone.
    Untracked { untracked: u64 },
}

/// One tracked space: the number of its latest mark, and whether that mark
/// is durable yet.
#[derive(Clone, Copy)]
struct Tracked {
    sequence: u64,
    durable: bool,
}

struct KindState {
    loaded: bool,
    truncated: bool,
    tracked: BTreeMap<SlotKey, Tracked>,
    /// Numbers every mark of this kind.
    sequence: u64,
    /// Counts marks of spaces memory could not track.
    untracked: u64,
}

impl KindState {
    fn new() -> Self {
        Self {
            loaded: false,
            truncated: false,
            tracked: BTreeMap::new(),
            sequence: 0,
            untracked: 0,
        }
    }

    fn next_sequence(&mut self) -> u64 {
        self.sequence += 1;
        self.sequence
    }

    fn seen(&self, key: SlotKey) -> Seen {
        match self.tracked.get(&key) {
            Some(Tracked {
                sequence,
                durable: true,
            }) => Seen::Marked {
                sequence: *sequence,
            },
            Some(_) => Seen::Marking,
            None => Seen::Untracked {
                untracked: self.untracked,
            },
        }
    }

    fn snapshot(&self) -> HintSnapshot {
        HintSnapshot {
            loaded: self.loaded,
            truncated: self.truncated,
            spaces: self.tracked.keys().copied().collect(),
        }
    }
}

struct KindHints {
    snapshot: ArcSwap<HintSnapshot>,
    state: Mutex<KindState>,
}

impl KindHints {
    fn new() -> Self {
        let state = KindState::new();
        Self {
            snapshot: ArcSwap::from_pointee(state.snapshot()),
            state: Mutex::new(state),
        }
    }

    fn publish(&self, state: &KindState) {
        self.snapshot.store(Arc::new(state.snapshot()));
    }
}

/// The work hints of every space on one shard, one set per kind of work.
pub struct SpaceWorkHints {
    capacity: NonZeroUsize,
    derivation: KindHints,
    extraction_ready: flume::Sender<()>,
    extraction_input: flume::Receiver<()>,
    links: KindHints,
    link_ready: flume::Sender<()>,
    link_input: flume::Receiver<()>,
    entity_vectors: KindHints,
    consolidation: KindHints,
    statement_vectors: KindHints,
    statement_vector_ready: flume::Sender<()>,
    statement_vector_input: flume::Receiver<()>,
    memory_vectors: KindHints,
    memory_vector_ready: flume::Sender<()>,
    memory_vector_input: flume::Receiver<()>,
}

impl SpaceWorkHints {
    pub fn new() -> Self {
        Self::with_capacity(Self::tracking_capacity())
    }

    pub fn tracking_capacity() -> NonZeroUsize {
        NonZeroUsize::MIN.saturating_add(TRACKED_SPACES_PER_KIND - 1)
    }

    fn with_capacity(capacity: NonZeroUsize) -> Self {
        let (extraction_ready, extraction_input) = flume::bounded(1);
        let (link_ready, link_input) = flume::bounded(1);
        let (statement_vector_ready, statement_vector_input) = flume::bounded(1);
        let (memory_vector_ready, memory_vector_input) = flume::bounded(1);
        Self {
            capacity,
            extraction_ready,
            extraction_input,
            link_ready,
            link_input,
            derivation: KindHints::new(),
            links: KindHints::new(),
            entity_vectors: KindHints::new(),
            consolidation: KindHints::new(),
            statement_vectors: KindHints::new(),
            statement_vector_ready,
            statement_vector_input,
            memory_vectors: KindHints::new(),
            memory_vector_ready,
            memory_vector_input,
        }
    }

    pub fn extraction_input(&self) -> flume::Receiver<()> {
        self.extraction_input.clone()
    }

    pub fn signal_extraction(&self) {
        match self.extraction_ready.try_send(()) {
            Ok(()) | Err(flume::TrySendError::Full(())) => {}
            Err(flume::TrySendError::Disconnected(())) => {
                unreachable!("work hints own an extraction receiver")
            }
        }
    }

    pub fn link_input(&self) -> flume::Receiver<()> {
        self.link_input.clone()
    }

    pub fn signal_links(&self) {
        match self.link_ready.try_send(()) {
            Ok(()) | Err(flume::TrySendError::Full(())) => {}
            Err(flume::TrySendError::Disconnected(())) => {
                unreachable!("work hints own a link receiver")
            }
        }
    }

    pub fn statement_vector_input(&self) -> flume::Receiver<()> {
        self.statement_vector_input.clone()
    }

    pub fn signal_statement_vectors(&self) {
        match self.statement_vector_ready.try_send(()) {
            Ok(()) | Err(flume::TrySendError::Full(())) => {}
            Err(flume::TrySendError::Disconnected(())) => {
                unreachable!("work hints own a statement-vector receiver")
            }
        }
    }

    pub fn memory_vector_input(&self) -> flume::Receiver<()> {
        self.memory_vector_input.clone()
    }

    pub fn signal_memory_vectors(&self) {
        match self.memory_vector_ready.try_send(()) {
            Ok(()) | Err(flume::TrySendError::Full(())) => {}
            Err(flume::TrySendError::Disconnected(())) => {
                unreachable!("work hints own a memory-vector receiver")
            }
        }
    }

    fn kind(&self, kind: SpaceWork) -> &KindHints {
        match kind {
            SpaceWork::Derivation => &self.derivation,
            SpaceWork::Links => &self.links,
            SpaceWork::EntityVectors => &self.entity_vectors,
            SpaceWork::Consolidation => &self.consolidation,
            SpaceWork::StatementVectors => &self.statement_vectors,
            SpaceWork::MemoryVectors => &self.memory_vectors,
        }
    }

    /// The spaces with `kind` pending. Takes no lock.
    pub fn list(&self, kind: SpaceWork) -> Arc<HintSnapshot> {
        self.kind(kind).snapshot.load_full()
    }

    /// Read the durable hints of `kind` from every namespace into memory,
    /// retrying after admission backpressure or after a truncated set empties. Blocking.
    pub fn load(&self, stores: &impl HintStores, kind: SpaceWork) -> Result<(), OpError> {
        let hints = self.kind(kind);
        let tracked: BTreeSet<_> = {
            let state = hints.state.lock();
            if state.loaded {
                return Ok(());
            }
            state.tracked.keys().copied().collect()
        };
        let room = self.capacity.get() - tracked.len();
        let mut found = Vec::new();
        let mut retry = false;
        let mut truncated = false;
        for namespace in stores.namespaces()? {
            let remaining = room - found.len();
            if remaining == 0 {
                truncated = true;
                break;
            }
            let rows = {
                let control = match stores.control(namespace) {
                    Ok(control) => control,
                    Err(OpError::ExecError(ExecError::StoreAdmission(_))) => {
                        retry = true;
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                let txn = control.read_txn().map_err(unavailable)?;
                let limit = remaining + tracked.len();
                let rows = work_pending_list(&txn, Some(kind), None, limit).map_err(unavailable)?;
                truncated |= rows.len() == limit;
                rows
            };
            for (space, _) in rows {
                let key = SlotKey::new(namespace, space)?;
                if !tracked.contains(&key) {
                    if found.len() == room {
                        truncated = true;
                        break;
                    }
                    found.push(key);
                }
            }
        }
        let mut state = hints.state.lock();
        for key in found {
            if state.tracked.len() == self.capacity.get() {
                truncated = true;
                break;
            }
            if !state.tracked.contains_key(&key) {
                let sequence = state.next_sequence();
                state.tracked.insert(
                    key,
                    Tracked {
                        sequence,
                        durable: true,
                    },
                );
            }
        }
        state.loaded |= !retry;
        state.truncated |= truncated;
        hints.publish(&state);
        Ok(())
    }

    /// Mark `kind` pending for `key`, durably, before the write that queues
    /// the work reaches the WAL. A space already durably marked costs no I/O.
    /// A failed mark refuses that write. Blocking.
    pub fn mark(
        &self,
        stores: &impl HintStores,
        key: SlotKey,
        kind: SpaceWork,
        at_unix_nanos: u64,
    ) -> Result<(), OpError> {
        let hints = self.kind(kind);
        let tracked = {
            let mut state = hints.state.lock();
            let sequence = state.next_sequence();
            if let Some(entry) = state.tracked.get_mut(&key) {
                if entry.durable {
                    entry.sequence = sequence;
                    return Ok(());
                }
                entry.sequence = sequence;
                Some(sequence)
            } else if state.tracked.len() < self.capacity.get() {
                state.tracked.insert(
                    key,
                    Tracked {
                        sequence,
                        durable: false,
                    },
                );
                hints.publish(&state);
                Some(sequence)
            } else {
                state.untracked += 1;
                state.truncated = true;
                hints.publish(&state);
                None
            }
        };
        let written = write_mark(stores, key, kind, at_unix_nanos);
        let Some(sequence) = tracked else {
            return written;
        };
        let mut state = hints.state.lock();
        let Some(entry) = state.tracked.get_mut(&key) else {
            return written;
        };
        if entry.sequence != sequence {
            // A later mark of this space owns the entry and settles it.
            return written;
        }
        match written {
            Ok(()) => {
                entry.durable = true;
                Ok(())
            }
            Err(error) => {
                state.tracked.remove(&key);
                hints.publish(&state);
                Err(error)
            }
        }
    }

    /// What the caller sees of `key`'s `kind` hint now. Take it before
    /// reading the work a clear depends on.
    pub fn observe(&self, key: SlotKey, kind: SpaceWork) -> HintObservation {
        HintObservation {
            key,
            kind,
            seen: self.kind(kind).state.lock().seen(key),
        }
    }

    /// Clear the hint `observation` saw, durably, when the work read after it
    /// was empty. Returns `false`, clearing nothing, when the space was marked
    /// since, or a first mark was still being written when it was observed.
    /// Blocking.
    pub fn clear(
        &self,
        stores: &impl HintStores,
        observation: HintObservation,
    ) -> Result<bool, OpError> {
        let HintObservation { key, kind, seen } = observation;
        let hints = self.kind(kind);
        let control = stores.control(key.namespace())?;
        // Opened before the check: a mark that starts after it waits for
        // this transaction to commit.
        let txn = control.write_txn().map_err(unavailable)?;
        let removed = {
            let mut state = hints.state.lock();
            if seen == Seen::Marking || state.seen(key) != seen {
                return Ok(false);
            }
            let removed = state.tracked.remove(&key);
            if removed.is_some() {
                hints.publish(&state);
            }
            removed
        };
        let cleared = work_pending_clear(&txn, key.space(), kind)
            .map_err(unavailable)
            .and_then(|_| txn.commit().map_err(unavailable));
        let mut state = hints.state.lock();
        match cleared {
            Ok(()) => {
                if state.truncated && state.tracked.is_empty() {
                    state.loaded = false;
                    state.truncated = false;
                    hints.publish(&state);
                }
                Ok(true)
            }
            Err(error) => {
                if let Some(entry) = removed {
                    state.tracked.entry(key).or_insert(entry);
                    hints.publish(&state);
                }
                Err(error)
            }
        }
    }
}

fn write_mark(
    stores: &impl HintStores,
    key: SlotKey,
    kind: SpaceWork,
    at_unix_nanos: u64,
) -> Result<(), OpError> {
    let control = stores.control(key.namespace())?;
    let txn = control.write_txn().map_err(unavailable)?;
    work_pending_mark(&txn, key.space(), kind, at_unix_nanos).map_err(unavailable)?;
    txn.commit().map_err(unavailable)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use brain_core::SpaceId;
    use brain_metadata::work_pending_get;

    use super::*;

    /// One control store per namespace, in a temporary directory. When
    /// `gate` holds a pair, the first `control` call reports that it was
    /// entered and waits to be released.
    struct TestStores {
        _dir: tempfile::TempDir,
        stores: HashMap<NamespaceId, Arc<MetadataDb>>,
        gate: std::sync::Mutex<Option<(flume::Sender<()>, flume::Receiver<()>)>>,
    }

    impl TestStores {
        fn new(namespaces: &[u32]) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let stores = namespaces
                .iter()
                .map(|n| {
                    let db = MetadataDb::open(dir.path().join(format!("{n}.redb"))).unwrap();
                    (NamespaceId::from(*n), Arc::new(db))
                })
                .collect();
            Self {
                _dir: dir,
                stores,
                gate: std::sync::Mutex::new(None),
            }
        }

        fn durable(&self, key: SlotKey, kind: SpaceWork) -> bool {
            let txn = self.stores[&key.namespace()].read_txn().unwrap();
            work_pending_get(&txn, key.space())
                .unwrap()
                .is_some_and(|hint| hint.is_pending(kind))
        }
    }

    impl HintStores for TestStores {
        fn control(&self, namespace: NamespaceId) -> Result<Arc<MetadataDb>, OpError> {
            let gate = self.gate.lock().unwrap().take();
            if let Some((entered, release)) = gate {
                entered.send(()).unwrap();
                release.recv().unwrap();
            }
            self.stores
                .get(&namespace)
                .cloned()
                .ok_or_else(|| unavailable("no control store"))
        }

        fn namespaces(&self) -> Result<Vec<NamespaceId>, OpError> {
            let mut namespaces: Vec<_> = self.stores.keys().copied().collect();
            namespaces.sort();
            Ok(namespaces)
        }
    }

    fn key(namespace: u32, space: u8) -> SlotKey {
        SlotKey::new(NamespaceId::from(namespace), SpaceId::from([space; 16])).unwrap()
    }

    const DERIVATION: SpaceWork = SpaceWork::Derivation;
    const LINKS: SpaceWork = SpaceWork::Links;

    #[test]
    fn mark_writes_once_and_lists_per_kind() {
        let stores = TestStores::new(&[1, 2]);
        let hints = SpaceWorkHints::new();
        let (a, b) = (key(1, 1), key(2, 2));
        hints.mark(&stores, a, DERIVATION, 10).unwrap();
        hints.mark(&stores, b, LINKS, 11).unwrap();
        assert!(stores.durable(a, DERIVATION));
        assert!(!stores.durable(a, LINKS));
        assert!(stores.durable(b, LINKS));
        assert_eq!(hints.list(DERIVATION).spaces(), &[a]);
        assert_eq!(hints.list(LINKS).spaces(), &[b]);

        // A marked space costs no I/O: with its store unreachable, the mark
        // still succeeds.
        let hints_only = TestStores::new(&[]);
        hints.mark(&hints_only, a, DERIVATION, 12).unwrap();
        assert!(hints.mark(&hints_only, key(1, 9), DERIVATION, 12).is_err());
        assert_eq!(hints.list(DERIVATION).spaces(), &[a]);
    }

    #[test]
    fn clear_removes_an_unchanged_hint() {
        let stores = TestStores::new(&[1]);
        let hints = SpaceWorkHints::new();
        let a = key(1, 1);
        hints.mark(&stores, a, DERIVATION, 10).unwrap();
        hints.mark(&stores, a, LINKS, 10).unwrap();
        let seen = hints.observe(a, DERIVATION);
        assert!(hints.clear(&stores, seen).unwrap());
        assert!(!stores.durable(a, DERIVATION));
        assert!(
            stores.durable(a, LINKS),
            "clearing one kind keeps the other"
        );
        assert!(hints.list(DERIVATION).spaces().is_empty());
        assert_eq!(hints.list(LINKS).spaces(), &[a]);

        // After the clear, the next mark is a first mark again.
        hints.mark(&stores, a, DERIVATION, 20).unwrap();
        assert!(stores.durable(a, DERIVATION));
    }

    /// T12 (B3): the work was read empty, then an encode marked the space
    /// before the clear ran. The mark found the space already marked and
    /// wrote nothing, so a clear that went ahead would strand its queue row.
    #[test]
    fn clear_after_concurrent_mark_keeps_the_hint() {
        let stores = TestStores::new(&[1]);
        let hints = SpaceWorkHints::new();
        let a = key(1, 1);
        hints.mark(&stores, a, DERIVATION, 10).unwrap();

        let seen = hints.observe(a, DERIVATION);
        hints.mark(&stores, a, DERIVATION, 20).unwrap();
        assert!(!hints.clear(&stores, seen).unwrap());
        assert!(stores.durable(a, DERIVATION));
        assert_eq!(hints.list(DERIVATION).spaces(), &[a]);

        // An observation taken after that mark clears it.
        let seen = hints.observe(a, DERIVATION);
        assert!(hints.clear(&stores, seen).unwrap());
        assert!(!stores.durable(a, DERIVATION));
    }

    /// An unmarked space observed empty, then marked for the first time,
    /// keeps that mark.
    #[test]
    fn clear_after_a_first_mark_keeps_the_hint() {
        let stores = TestStores::new(&[1]);
        let hints = SpaceWorkHints::new();
        let a = key(1, 1);
        let seen = hints.observe(a, DERIVATION);
        hints.mark(&stores, a, DERIVATION, 10).unwrap();
        assert!(!hints.clear(&stores, seen).unwrap());
        assert!(stores.durable(a, DERIVATION));
    }

    /// A clear observed while a first mark is still being written leaves it.
    #[test]
    fn clear_during_an_inflight_first_mark_keeps_the_hint() {
        let stores = Arc::new(TestStores::new(&[1]));
        let hints = Arc::new(SpaceWorkHints::new());
        let a = key(1, 1);
        let (entered_tx, entered) = flume::bounded(1);
        let (release, release_rx) = flume::bounded(1);
        *stores.gate.lock().unwrap() = Some((entered_tx, release_rx));

        let marker = {
            let (stores, hints) = (Arc::clone(&stores), Arc::clone(&hints));
            std::thread::spawn(move || hints.mark(&*stores, a, DERIVATION, 10))
        };
        entered.recv().unwrap();
        let seen = hints.observe(a, DERIVATION);
        assert!(!hints.clear(&*stores, seen).unwrap());
        release.send(()).unwrap();
        marker.join().unwrap().unwrap();
        assert!(stores.durable(a, DERIVATION));
        assert_eq!(hints.list(DERIVATION).spaces(), &[a]);
    }

    /// A mark of a space memory does not track still refuses a clear of any
    /// untracked space observed before it.
    #[test]
    fn untracked_marks_go_to_the_store_and_refuse_older_clears() {
        let stores = TestStores::new(&[1]);
        let hints = SpaceWorkHints::with_capacity(NonZeroUsize::new(1).unwrap());
        let (a, b) = (key(1, 1), key(1, 2));
        hints.mark(&stores, a, DERIVATION, 10).unwrap();
        let seen = hints.observe(b, DERIVATION);
        hints.mark(&stores, b, DERIVATION, 11).unwrap();
        assert!(stores.durable(b, DERIVATION));
        assert!(hints.list(DERIVATION).truncated());
        assert_eq!(hints.list(DERIVATION).spaces(), &[a]);
        assert!(!hints.clear(&stores, seen).unwrap());
        assert!(stores.durable(b, DERIVATION));

        let seen = hints.observe(b, DERIVATION);
        assert!(hints.clear(&stores, seen).unwrap());
        assert!(!stores.durable(b, DERIVATION));
    }

    #[test]
    fn hint_load_counts_only_new_hints_against_remaining_capacity() {
        let stores = TestStores::new(&[1, 2]);
        let (a, b, c, d) = (key(1, 1), key(1, 2), key(1, 3), key(2, 1));
        let hints = SpaceWorkHints::with_capacity(NonZeroUsize::new(3).unwrap());
        for key in [a, d] {
            hints.mark(&stores, key, LINKS, 1).unwrap();
        }
        for key in [b, c] {
            write_mark(&stores, key, LINKS, 1).unwrap();
        }

        hints.load(&stores, LINKS).unwrap();
        let snapshot = hints.list(LINKS);
        assert_eq!(snapshot.spaces(), &[a, b, d]);
        assert!(snapshot.truncated());
    }

    #[test]
    fn load_reads_every_namespace_and_reloads_once_a_truncated_set_empties() {
        let stores = TestStores::new(&[1, 2]);
        let writer = SpaceWorkHints::new();
        let (a, b, c) = (key(1, 1), key(1, 2), key(2, 3));
        for k in [a, b, c] {
            writer.mark(&stores, k, LINKS, 5).unwrap();
        }
        writer.mark(&stores, c, DERIVATION, 5).unwrap();

        let hints = SpaceWorkHints::with_capacity(NonZeroUsize::new(2).unwrap());
        assert!(!hints.list(LINKS).loaded());
        hints.load(&stores, LINKS).unwrap();
        let listed = hints.list(LINKS);
        assert!(listed.loaded());
        assert!(listed.truncated());
        assert_eq!(listed.spaces(), &[a, b]);
        assert!(!hints.list(DERIVATION).loaded());

        for k in [a, b] {
            let seen = hints.observe(k, LINKS);
            assert!(hints.clear(&stores, seen).unwrap());
        }
        assert!(!hints.list(LINKS).loaded());
        hints.load(&stores, LINKS).unwrap();
        assert_eq!(hints.list(LINKS).spaces(), &[c]);
        assert!(!hints.list(LINKS).truncated());

        hints.load(&stores, DERIVATION).unwrap();
        assert_eq!(hints.list(DERIVATION).spaces(), &[c]);
    }

    #[test]
    fn a_failed_first_mark_leaves_nothing_tracked() {
        let stores = TestStores::new(&[]);
        let hints = SpaceWorkHints::new();
        assert!(hints.mark(&stores, key(1, 1), DERIVATION, 10).is_err());
        assert!(hints.list(DERIVATION).spaces().is_empty());
        assert!(matches!(
            hints.observe(key(1, 1), DERIVATION).seen,
            Seen::Untracked { .. }
        ));
    }
}
