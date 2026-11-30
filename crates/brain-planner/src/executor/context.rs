//! The handle bag passed to every `execute_*` function.
//!
//! Handles are cheap to clone (Arc-based). Each executor task gets its
//! own handles; no contention. Every field is shareable across tasks
//! (Send + Sync).
//!
//! Ships embedder + index + metadata (read side) + writer (write
//! side). An `arena: Arc<Arena>` field may be added later if a caller
//! needs raw arena access — current executors don't.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use brain_core::{
    BackfillId, BackfillProgress, BackfillRequest, EdgeKind, MemoryId, MemoryKind, SessionId,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::SpaceVectorSource;
use brain_metadata::{EntityKeys, MetadataDb, SpaceKeys};

use super::writer::WriterHandle;

/// The two key sources one namespace's rows are written under.
///
/// Resolved together because they are one key tree: the space key a
/// [`SpaceKeys`] mints is the key a [`EntityKeys`] derives its name-tag MAC
/// from and wraps its subject data keys under. A store holding one without the
/// other could provision a space it cannot then write an entity into.
pub struct NamespaceKeys {
    /// What the entity graph computes name tags with and seals mentions under.
    pub entity: Arc<dyn EntityKeys + Send + Sync>,
    /// What space provisioning mints from and a purge destroys first.
    pub space: Arc<dyn SpaceKeys + Send + Sync>,
}

/// Prints shape only. A `Debug` that rendered either source would put key
/// material in any log line that formats the pair.
impl std::fmt::Debug for NamespaceKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamespaceKeys").finish_non_exhaustive()
    }
}

/// Why a namespace's key sources could not be produced.
///
/// Opaque by design. The deployment key ring, the keystore replica and the
/// destruction-log signer all live above this crate, so their error types
/// cannot be named here, and a planner has nothing to do with a key failure
/// beyond refusing the write and saying why.
#[derive(Debug, thiserror::Error)]
#[error("no key sources for namespace {namespace}: {reason}")]
pub struct NamespaceKeyError {
    pub namespace: u32,
    pub reason: String,
}

impl NamespaceKeyError {
    #[must_use]
    pub fn new(namespace: brain_core::NamespaceId, reason: impl Into<String>) -> Self {
        Self {
            namespace: namespace.raw(),
            reason: reason.into(),
        }
    }
}

/// Resolves a namespace to the key sources its store writes under.
///
/// Injected into [`NamespaceStores`] at construction, because the sources
/// cannot be built here: they need the deployment [`KeyRing`], a log verifier
/// and the destruction-log signer, none of which belong in a planner. The
/// implementor holds those; this crate holds only the point at which a store
/// asks for them.
///
/// One call per namespace per process: [`NamespaceStores::get`] attaches the
/// result to the store it opens and caches the store, so an implementation may
/// do real work (unwrapping a keystore, verifying a log) without a hot path
/// paying for it.
///
/// Both sources are bound to a `(namespace, space)` in production, and the
/// space dimension lives in the key id rather than in the handle: [`SpaceKeys`]
/// takes the scope on every call, and a store serving several of a namespace's
/// spaces needs an [`EntityKeys`] that spans them.
///
/// [`KeyRing`]: https://docs.rs/brain-crypto
pub trait NamespaceKeySources: Send + Sync {
    /// The key sources for `namespace`.
    ///
    /// # Errors
    /// [`NamespaceKeyError`] when the deployment holds no key material for this
    /// namespace, or when the keystore refuses. The store then opens with no
    /// sources attached, which refuses every write rather than operating blind.
    fn key_sources(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<NamespaceKeys, NamespaceKeyError>;
}

/// A [`NamespaceKeySources`] that hands every namespace the in-process fixture
/// key sources.
///
/// **A test fixture, not a key source**, in the same sense as
/// [`brain_metadata::InMemoryEntityKeys`] and
/// [`brain_metadata::registry::keys::InMemorySpaceKeys`] that it is built from:
/// the material is held in process, so a destruction here is not a destruction
/// record and proves nothing. It exists because a keyless store refuses every
/// write, which is correct — and a test that needs a write to land therefore
/// has to supply something, rather than the resolver inventing a key when none
/// was attached.
///
/// Each namespace gets its own pair, and the entity half **mints a data key at
/// a subject's first seal**, which is what production's own key source does.
/// It previously admitted only
/// [`brain_metadata::tables::entity_mention::FIXTURE_SUBJECT`] and refused
/// every other subject — a claim that a mention sealed under any other subject
/// "is refused exactly as it would be in production", which was false: a real
/// deployment mints at the first seal. Once a memory's TEXT is a sealed payload
/// that refusal reached every write by a second credential, so the fixture now
/// models the minting instead of being stricter than the thing it stands in
/// for.
///
/// It is weaker than production in one stated respect: the pairs share
/// `fixture_entity_keys`' fixed tag key, so a tag computed in one namespace
/// equals the same name's tag in another. That is deliberate — a test that
/// computes an expected tag with `fixture_entity_keys` out of band has to get
/// the same answer — and it means this fixture proves nothing about
/// cross-namespace tag isolation.
#[derive(Debug, Default)]
pub struct FixtureKeySources;

impl NamespaceKeySources for FixtureKeySources {
    fn key_sources(
        &self,
        _namespace: brain_core::NamespaceId,
    ) -> Result<NamespaceKeys, NamespaceKeyError> {
        Ok(NamespaceKeys {
            entity: Arc::new(brain_metadata::tables::entity_mention::MintingFixtureKeys::new()),
            space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
        })
    }
}

/// Shared handle to the per-shard `MetadataDb`. Both reads and writes
/// flow through `&self` — redb's MVCC lets unbounded readers share
/// the handle without locking, and redb itself serialises writes per
/// database. The single-writer-per-shard invariant lives in the
/// shard's writer task discipline, not in a mutex; wrapping the DB
/// in `Arc<Mutex<...>>` previously serialised readers against
/// readers for no real safety win.
pub type SharedMetadataDb = Arc<MetadataDb>;

/// Resolves a namespace to the metadata store holding its rows.
///
/// **Every namespace resolves to its OWN database file**, under
/// `<root>/ns/<id>/`. The two accessors below are therefore NOT
/// interchangeable, and confusing them is the most common defect this crate has
/// produced: a row written through one is invisible through the other, with no
/// error — the read simply finds nothing, or opens a table that store never
/// materialised. It has been found in six places across five crates, in
/// production code as often as in fixtures.
///
/// This doc previously said every namespace resolved to one shared database and
/// that "behaviour is identical", describing a split as a later phase. The split
/// has happened. That sentence is what made every one of those mix-ups look safe
/// to write, so it is recorded here rather than quietly deleted.
///
/// The seam exists because redb serialises writes *per database*: one store per
/// shard queued every tenant's writes behind every other tenant's.
///
/// Two accessors, and the difference is load-bearing:
///
/// - [`Self::get`] is for a **tenant's rows** — memories, entities, relations,
///   statements — and opens that namespace's own file. A worker sweeping
///   `sweep_targets()` visits these and NEVER the shared store.
/// - [`Self::shared`] is for **shard-level state that must never be split**:
///   the namespace name→id registry above all, since a store cannot be chosen
///   before the name is resolved, plus worker checkpoints and anything else a
///   boot must read before it knows which namespaces exist. Splitting the
///   registry would create a chicken-and-egg that the on-disk namespace
///   catalog (`spec/08_storage/00_purpose.md` §3a) exists to avoid.
///
/// Resolution is fallible, and deliberately so: a namespace whose database
/// cannot be opened yields an error, never another namespace's database.
/// Serving one tenant out of a different tenant's store is the single outcome
/// this type exists to make impossible, so there is no fallback path to audit.
#[derive(Clone)]
pub struct NamespaceStores {
    shared: SharedMetadataDb,
    /// Each namespace's `ns.meta`, opened on first use and cached.
    per_namespace: Arc<
        std::sync::RwLock<std::collections::HashMap<brain_core::NamespaceId, SharedMetadataDb>>,
    >,
    /// Each space's `rows.redb`, opened on first use: see [`SpaceCache`].
    per_space: Arc<std::sync::Mutex<SpaceCache>>,
    /// The shard root. Every per-namespace path derives from it through
    /// `brain_storage`'s layout, which owns the on-disk shape.
    shard_root: std::path::PathBuf,
    /// What supplies each namespace's key sources, injected by whoever holds
    /// the deployment key material.
    ///
    /// `None` is the keyless state, and it **refuses** rather than defaulting:
    /// a store opened without sources computes no name tag, mints no space key
    /// and therefore admits no entity write. Nothing here invents a key for a
    /// store that was handed none — a name tag is only an index key for as long
    /// as every write in the space computes the same one.
    keys: Option<Arc<dyn NamespaceKeySources>>,
}

/// A space, as the store cache keys it: its namespace and ordinal, which is
/// what a `MemoryId` carries.
type SpaceKey = (brain_core::NamespaceId, brain_storage::SpaceOrd);

/// The open space stores: a weak handle to every store that is open anywhere,
/// and strong handles to the most recently used, bounded by
/// [`brain_metadata::page_cache::RESIDENT_SPACE_STORES`].
///
/// A store leaves the resident set when it is least recently used, and closes
/// once nothing else holds it. One still held elsewhere is found through its
/// weak handle and handed back rather than opened again — redb refuses a
/// second open of a file that is already open.
#[derive(Default)]
struct SpaceCache {
    open: std::collections::HashMap<SpaceKey, std::sync::Weak<brain_metadata::MetadataDb>>,
    resident: std::collections::VecDeque<(SpaceKey, SharedMetadataDb)>,
}

impl SpaceCache {
    /// The open store for `key`, made most recently used.
    fn get(&mut self, key: SpaceKey) -> Option<SharedMetadataDb> {
        let store = self.open.get(&key)?.upgrade()?;
        self.touch(key, &store);
        Some(store)
    }

    /// Record `store` as open and most recently used, closing the least
    /// recently used beyond the bound.
    fn insert(&mut self, key: SpaceKey, store: &SharedMetadataDb) {
        self.open.insert(key, Arc::downgrade(store));
        self.touch(key, store);
    }

    fn touch(&mut self, key: SpaceKey, store: &SharedMetadataDb) {
        self.resident.retain(|(k, _)| *k != key);
        self.resident.push_back((key, Arc::clone(store)));
        while self.resident.len() > brain_metadata::page_cache::RESIDENT_SPACE_STORES {
            self.resident.pop_front();
        }
        self.open.retain(|_, weak| weak.strong_count() > 0);
    }
}

impl brain_metadata::SpaceStoreOf for NamespaceStores {
    fn space_store(&self, id: brain_core::MemoryId) -> Option<SharedMetadataDb> {
        self.memory_store(id).ok()
    }
}

/// Prints shape only, including **whether** key sources are attached — the one
/// thing worth seeing in a log line, since a keyless store refuses every write.
/// Printing the sources themselves would put key material in that line.
impl std::fmt::Debug for NamespaceStores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamespaceStores")
            .field("shard_root", &self.shard_root)
            .field(
                "open_namespaces",
                &self.per_namespace.read().map(|m| m.len()).ok(),
            )
            .field(
                "open_spaces",
                &self.per_space.lock().map(|c| c.resident.len()).ok(),
            )
            .field("has_key_sources", &self.keys.is_some())
            .finish()
    }
}

impl NamespaceStores {
    /// `shared` keeps the namespace registry and anything else a boot must read
    /// before it knows which namespaces exist; `shard_root` is the shard
    /// directory whose per-namespace layout `brain_storage` defines.
    #[must_use]
    pub fn new(shared: SharedMetadataDb, shard_root: std::path::PathBuf) -> Self {
        Self {
            shared,
            per_namespace: Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
            per_space: Arc::new(std::sync::Mutex::new(SpaceCache::default())),
            shard_root,
            keys: None,
        }
    }

    /// Inject what supplies each namespace's key sources. Called once, by
    /// whoever holds the deployment key material — shard activation.
    ///
    /// Without it every store this resolver opens is keyless, and a keyless
    /// store refuses: it provisions no space and admits no entity write. That
    /// is the state to be in rather than one to discover later, so there is no
    /// fallback and no test-only default.
    #[must_use]
    pub fn with_key_sources(mut self, keys: Arc<dyn NamespaceKeySources>) -> Self {
        // The open-store cache is shared with every clone of this resolver, so
        // a store already opened keyless is not re-keyed by this call and
        // cannot be: redb refuses a second open of the same file. Attaching
        // late therefore leaves some namespaces refusing writes while others
        // accept them, which is worth a line in the log.
        let already_open = self
            .per_namespace
            .read()
            .map(|map| map.len())
            .unwrap_or_default()
            + self
                .per_space
                .lock()
                .map(|c| c.resident.len())
                .unwrap_or_default();
        if already_open > 0 {
            tracing::warn!(
                already_open,
                "key sources attached after namespace stores were opened; those stores stay \
                 keyless and keep refusing writes",
            );
        }
        self.keys = Some(keys);
        self
    }

    /// Whether a store this resolver opens can write. `false` means every
    /// entity write and every space provisioning in every namespace refuses.
    #[must_use]
    pub fn has_key_sources(&self) -> bool {
        self.keys.is_some()
    }

    /// A namespace's own store, `ns.meta`: its spaces and their ordinals, its
    /// holds and budgets, and its schema. Opened on first use and cached.
    ///
    /// Holds no space's rows. A caller that needs a memory, an entity, a
    /// statement or anything else a space owns asks [`Self::space`], and one
    /// that asks here for a row table gets `TableDoesNotExist`.
    ///
    /// Returns an owned handle, which is what lets a call site write
    /// `namespace(ns)?.read_txn()` in one expression: a redb transaction
    /// outlives the handle it came from, pinned by
    /// `brain_metadata::transaction_ownership::a_read_txn_outliving_its_arc_handle`.
    pub fn namespace(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        if let Ok(map) = self.per_namespace.read() {
            if let Some(found) = map.get(&namespace) {
                return Ok(Arc::clone(found));
            }
        }
        // An authenticated namespace always has a store. The directories are
        // created on first access so a context that never ran a namespace
        // intern is not a special case, and the call is idempotent. This is not
        // a fallback: a freshly created store holds no rows, so it can never
        // answer with another tenant's data.
        let _ = brain_storage::ensure_namespace_dirs(&self.shard_root, namespace);
        let path = brain_storage::NamespacePaths::at(&self.shard_root, namespace).ns_meta();
        let mut db =
            brain_metadata::MetadataDb::open_at(&path, brain_metadata::StoreLevel::Namespace)?;
        self.mirror_registry_row(&db, namespace);
        self.attach_keys(&mut db, namespace);
        let handle: SharedMetadataDb = Arc::new(db);
        let mut map = self
            .per_namespace
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(Arc::clone(map.entry(namespace).or_insert(handle)))
    }

    /// One space's store, `ns/<namespace>/<ordinal>/rows.redb`: every row the
    /// space owns. Opened on first use and cached; the space is given its
    /// ordinal in `ns.meta` the first time it is seen.
    ///
    /// This is the physical unit of the space layout (architecture §2): no
    /// other space's row is in this file, so a read here cannot return one.
    pub fn space(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        let ord = self.space_ord(namespace, space)?;
        self.space_at(namespace, ord)
    }

    /// The ordinal `space` holds in `namespace`, assigned on first sight.
    pub fn space_ord(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
    ) -> Result<brain_storage::SpaceOrd, brain_metadata::MetadataDbError> {
        Ok(self
            .namespace(namespace)?
            .space_ordinal_assign(namespace.raw(), space.into())?)
    }

    /// Take `space`'s store out of the resident set, so it closes — and the
    /// RAM state hanging off it (its vector pools) is freed — once no one
    /// else holds it. An eviction's half of §8c: nothing on disk changes, and
    /// a writer still holding the store keeps it open until it is done.
    ///
    /// # Errors
    /// The ordinal lookup.
    pub fn close_space(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
    ) -> Result<(), brain_metadata::MetadataDbError> {
        let ord = self.space_ord(namespace, space)?;
        let mut cache = self
            .per_space
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.resident.retain(|(k, _)| *k != (namespace, ord));
        Ok(())
    }

    /// Hand an Inactive space's row store to `export` — which archives it
    /// (§8c's Offloaded edge) — then mark the space offloaded and delete the
    /// store and the droppable caches beside it (the graph, the aid cache and
    /// the LLM cache, every one derived and refilled on use).
    ///
    /// The order is what makes a crash safe. The caller has already recorded
    /// the space Offloaded; `export` completes (its archive verified) before
    /// the marker is written, and the marker before anything is deleted. So a
    /// crash leaves the rows in place, or archived and marked, and
    /// [`Self::unarchive_space`] restores either.
    ///
    /// # Errors
    /// The store is still open somewhere (a write is using it), `export`
    /// failed, or a file operation failed.
    pub fn archive_space(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
        export: impl FnOnce(&std::path::Path) -> Result<(), String>,
    ) -> Result<(), brain_metadata::MetadataDbError> {
        use brain_metadata::MetadataDbError as E;
        let ord = self.space_ord(namespace, space)?;
        {
            let mut cache = self
                .per_space
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.resident.retain(|(k, _)| *k != (namespace, ord));
            if cache
                .open
                .get(&(namespace, ord))
                .is_some_and(|weak| weak.strong_count() > 0)
            {
                return Err(E::Archive(std::io::Error::new(
                    std::io::ErrorKind::ResourceBusy,
                    "the space's store is still in use",
                )));
            }
            cache.open.remove(&(namespace, ord));
        }
        let paths = brain_storage::SpacePaths::at(&self.shard_root, namespace, ord);
        if paths.rows_db().exists() {
            export(&paths.rows_db()).map_err(|e| E::Archive(std::io::Error::other(e)))?;
            std::fs::write(paths.offloaded_marker(), b"").map_err(E::Archive)?;
            sync_dir(paths.root()).map_err(E::Archive)?;
            std::fs::remove_file(paths.rows_db()).map_err(E::Archive)?;
        }
        // The arena went with the rows (the export carries it); a crash
        // between the two deletes leaves an arena restore overwrites.
        match std::fs::remove_file(paths.vectors_arena()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(E::Archive(e)),
        }
        for cache in [paths.graph_hnsw(), paths.aids_cache(), paths.llm_cache_db()] {
            match std::fs::remove_file(&cache) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(E::Archive(e)),
            }
        }
        sync_dir(paths.root()).map_err(E::Archive)
    }

    /// Bring an Offloaded space's row store back: `import` writes it from the
    /// archive to the path it is handed, which is then moved into place and
    /// the offloaded marker removed. A space whose rows are still in place —
    /// an offload that crashed before deleting them — keeps them; only the
    /// marker goes.
    ///
    /// # Errors
    /// `import` failed, or a file operation failed.
    pub fn unarchive_space(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
        import: impl FnOnce(&std::path::Path) -> Result<(), String>,
    ) -> Result<(), brain_metadata::MetadataDbError> {
        use brain_metadata::MetadataDbError as E;
        let ord = self.space_ord(namespace, space)?;
        let paths = brain_storage::SpacePaths::at(&self.shard_root, namespace, ord);
        if !paths.rows_db().exists() {
            let staging = paths.root().join("rows.redb.restoring");
            let _ = std::fs::remove_file(&staging);
            import(&staging).map_err(|e| E::Archive(std::io::Error::other(e)))?;
            std::fs::File::open(&staging)
                .and_then(|f| f.sync_all())
                .map_err(E::Archive)?;
            std::fs::rename(&staging, paths.rows_db()).map_err(E::Archive)?;
            sync_dir(paths.root()).map_err(E::Archive)?;
        }
        match std::fs::remove_file(paths.offloaded_marker()) {
            Ok(()) => sync_dir(paths.root()).map_err(E::Archive),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(E::Archive(e)),
        }
    }

    /// Whether something besides this resolver's own resident set holds
    /// space `ord`'s store open — a write in flight, a request mid-read, a
    /// sweep. Never opens the store. What an eviction must not cut under
    /// (§8c): closing a space a write is using would drop the RAM state it is
    /// keeping current.
    #[must_use]
    pub fn space_in_use_at(
        &self,
        namespace: brain_core::NamespaceId,
        ord: brain_storage::SpaceOrd,
    ) -> bool {
        let cache = self
            .per_space
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(store) = cache
            .open
            .get(&(namespace, ord))
            .and_then(std::sync::Weak::upgrade)
        else {
            return false;
        };
        let held_by_cache = cache
            .resident
            .iter()
            .filter(|(key, _)| *key == (namespace, ord))
            .count();
        // One reference is the upgrade just taken.
        Arc::strong_count(&store) > held_by_cache + 1
    }

    /// The space stores open right now: the resident set and any still held
    /// elsewhere. A background pass over resident RAM state walks these, and
    /// never opens a closed space to do it.
    #[must_use]
    pub fn open_space_stores(&self) -> Vec<SharedMetadataDb> {
        let cache = self
            .per_space
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .open
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect()
    }

    /// Where one space's files live under this shard.
    pub fn space_paths(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
    ) -> Result<brain_storage::SpacePaths, brain_metadata::MetadataDbError> {
        let ord = self.space_ord(namespace, space)?;
        Ok(brain_storage::SpacePaths::at(
            &self.shard_root,
            namespace,
            ord,
        ))
    }

    /// The store of the space a memory lives in, read off its id.
    pub fn memory_store(
        &self,
        id: brain_core::MemoryId,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.space_at(id.namespace(), id.space_ord())
    }

    /// Release a deleted space's directory: drop it from the resident set,
    /// move it under the namespace's `.trash/`, and remove it.
    ///
    /// Called once the space's purge has committed, so nothing it holds is
    /// still owed to anyone. The move comes first and is the step that
    /// matters: once it lands, no path a live space resolves to reaches the
    /// directory, and a crash before the removal leaves only trash. The
    /// ordinal stays assigned, so a later write to the same space id gets a
    /// fresh, empty directory at the same place.
    ///
    /// # Errors
    /// The ordinal lookup, or the move.
    pub fn release_space(
        &self,
        namespace: brain_core::NamespaceId,
        space: impl Into<[u8; 16]>,
    ) -> Result<(), brain_metadata::MetadataDbError> {
        let ord = self.space_ord(namespace, space)?;
        {
            let mut cache = self
                .per_space
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.open.remove(&(namespace, ord));
            cache.resident.retain(|(k, _)| *k != (namespace, ord));
        }
        let ns_paths = brain_storage::NamespacePaths::at(&self.shard_root, namespace);
        let from = ns_paths.space(ord).root().to_path_buf();
        if !from.exists() {
            return Ok(());
        }
        let trash = ns_paths.trash();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        let to = trash.join(format!("{ord}-{unique}"));
        let moved = std::fs::create_dir_all(&trash)
            .and_then(|()| std::fs::rename(&from, &to))
            .and_then(|()| std::fs::File::open(ns_paths.root()).and_then(|dir| dir.sync_all()));
        if let Err(error) = moved {
            tracing::warn!(
                namespace = namespace.raw(),
                ord,
                %error,
                "a deleted space's directory was not moved to trash; its rows are purged \
                 and its key destroyed, so only the files remain",
            );
            return Ok(());
        }
        if let Err(error) = std::fs::remove_dir_all(&to) {
            tracing::warn!(
                namespace = namespace.raw(),
                ord,
                %error,
                "a deleted space's trashed directory was not removed; it is swept next time",
            );
        }
        Ok(())
    }

    /// The store of space `ord` in `namespace`.
    pub fn space_at(
        &self,
        namespace: brain_core::NamespaceId,
        ord: brain_storage::SpaceOrd,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        // Held across the open: two callers missing at once would otherwise
        // both open the file, and redb refuses the second.
        let mut cache = self
            .per_space
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = cache.get((namespace, ord)) {
            return Ok(found);
        }
        let paths = brain_storage::SpacePaths::at(&self.shard_root, namespace, ord);
        let path = paths.rows_db();
        if !path.exists() && paths.offloaded_marker().exists() {
            return Err(brain_metadata::MetadataDbError::Offloaded(
                paths.offloaded_marker(),
            ));
        }
        let _ = std::fs::create_dir_all(paths.root());
        let mut db = brain_metadata::MetadataDb::open_at(&path, brain_metadata::StoreLevel::Space)?;
        db.set_namespace_meta(self.namespace(namespace)?);
        // §2's `aids.cache`, beside the row store it was taken out of. Opened
        // here because this is the one place a space's store comes into
        // existence, so no derivation worker has to remember to do it.
        //
        // A cache that will not open is NOT a reason to refuse the store: the
        // aids are a cache (§4a), nothing an answer depends on is in them, and
        // a store without one answers every read slightly worse ordered. That
        // is the one place this file gets a "missing is fine" branch, and it is
        // a cold cache rather than a compatibility fallback — there is no
        // second place to read an aid from.
        match brain_metadata::AidsCache::open_beside(&path) {
            Ok(aids) => db.set_aids(Arc::new(aids)),
            Err(error) => tracing::warn!(
                namespace = namespace.raw(),
                %error,
                "aids.cache would not open; this space runs with a cold retrieval-aid \
                 cache, which costs ranking and no answer",
            ),
        }
        // §2's `llm_cache.redb`, for the same reason and with the same
        // cold-cache fallback as the aids: a response is recomputable.
        match brain_metadata::LlmCacheDb::open(paths.llm_cache_db()) {
            Ok(llm) => db.set_llm_cache(Arc::new(parking_lot::Mutex::new(llm))),
            Err(error) => tracing::warn!(
                namespace = namespace.raw(),
                %error,
                "llm_cache.redb would not open; this space re-asks the model on every \
                 derivation, which costs money and no answer",
            ),
        }
        self.attach_keys(&mut db, namespace);
        let handle: SharedMetadataDb = Arc::new(db);
        cache.insert((namespace, ord), &handle);
        Ok(handle)
    }

    /// Mirror the shard registry's row for `namespace` into its `ns.meta`, so a
    /// schema write there resolves the namespace's name to the shard's id. A
    /// namespace the registry does not hold yet has no row to mirror; the
    /// intern that registers it opens `ns.meta` afterwards and mirrors then.
    fn mirror_registry_row(
        &self,
        meta: &brain_metadata::MetadataDb,
        namespace: brain_core::NamespaceId,
    ) {
        let Ok(rtxn) = self.shared.read_txn() else {
            return;
        };
        let Ok(Some(name)) = brain_metadata::namespace::namespace_name(&rtxn, namespace) else {
            return;
        };
        let mirrored = meta.write_txn().ok().and_then(|wtxn| {
            brain_metadata::namespace::namespace_mirror(&wtxn, namespace, &name, 0).ok()?;
            wtxn.commit().ok()
        });
        if mirrored.is_none() {
            tracing::warn!(
                namespace = namespace.raw(),
                "namespace registry row not mirrored into ns.meta; a schema write there \
                 will refuse rather than mint a second id",
            );
        }
    }

    /// Key a store as it comes into existence, so no write path has to
    /// remember to do it. A store that cannot be keyed is left keyless and
    /// refuses every write; it is never given another namespace's sources and
    /// never given invented ones.
    fn attach_keys(&self, db: &mut brain_metadata::MetadataDb, namespace: brain_core::NamespaceId) {
        if let Some(factory) = self.keys.as_deref() {
            match factory.key_sources(namespace) {
                Ok(keys) => {
                    db.set_entity_keys(keys.entity);
                    db.set_space_keys(keys.space);
                }
                Err(error) => {
                    tracing::error!(
                        namespace = namespace.raw(),
                        %error,
                        "store opened with no key sources; every entity write and \
                         every space provisioning in it will refuse",
                    );
                }
            }
        } else {
            tracing::warn!(
                namespace = namespace.raw(),
                "no key-source factory is attached to this resolver; the store \
                 refuses every entity write and every space provisioning",
            );
        }
    }

    /// Every space store of `namespace`, each with its ordinal — less the
    /// Offloaded spaces, whose rows lie in their `archive/` and open only once
    /// restored.
    pub fn namespace_spaces(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<Vec<(brain_storage::SpaceOrd, SharedMetadataDb)>, brain_metadata::MetadataDbError>
    {
        self.spaces_where(namespace, |activity| {
            activity != brain_metadata::tables::space::SpaceActivity::Offloaded
        })
    }

    /// Every Active space store of `namespace`, each with its ordinal: what
    /// boot recovers and what a background sweep visits. An Inactive space is
    /// opened, recovered and swept when it is activated (§4b: boot and
    /// background work are proportional to the active set, not the corpus).
    pub fn active_namespace_spaces(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<Vec<(brain_storage::SpaceOrd, SharedMetadataDb)>, brain_metadata::MetadataDbError>
    {
        self.spaces_where(namespace, |activity| {
            activity == brain_metadata::tables::space::SpaceActivity::Active
        })
    }

    /// The space stores of `namespace` whose lifecycle state `keep` admits.
    /// A space with no registry row is taken as Active: it was written before
    /// any lifecycle was recorded for it, and has never been evicted.
    fn spaces_where(
        &self,
        namespace: brain_core::NamespaceId,
        keep: impl Fn(brain_metadata::tables::space::SpaceActivity) -> bool,
    ) -> Result<Vec<(brain_storage::SpaceOrd, SharedMetadataDb)>, brain_metadata::MetadataDbError>
    {
        let meta = self.namespace(namespace)?;
        let ordinals = meta.space_ordinals(namespace.raw())?;
        let rtxn = meta.read_txn()?;
        let mut out = Vec::with_capacity(ordinals.len());
        for (space, ord) in ordinals {
            let activity = brain_metadata::space_get(&rtxn, namespace.raw(), space)
                .ok()
                .flatten()
                .map_or(brain_metadata::tables::space::SpaceActivity::Active, |m| {
                    m.activity
                });
            if keep(activity) {
                out.push((ord, self.space_at(namespace, ord)?));
            }
        }
        Ok(out)
    }

    /// The stores a read scoped to `spaces` of `namespace` covers: those
    /// spaces' stores, or every space of the namespace when `spaces` is empty
    /// (a namespace-wide read).
    pub fn scope_stores(
        &self,
        namespace: brain_core::NamespaceId,
        spaces: &[[u8; 16]],
    ) -> Result<Vec<SharedMetadataDb>, brain_metadata::MetadataDbError> {
        if spaces.is_empty() {
            return Ok(self
                .namespace_spaces(namespace)?
                .into_iter()
                .map(|(_, store)| store)
                .collect());
        }
        spaces
            .iter()
            .map(|space| self.space(namespace, *space))
            .collect()
    }

    /// A read-only view of one table across the spaces memories live in,
    /// opened lazily per space. See [`MemoryTables`].
    #[must_use]
    pub fn memory_tables<K: redb::Key + 'static, V: redb::Value + 'static>(
        &self,
        definition: redb::TableDefinition<'static, K, V>,
    ) -> MemoryTables<K, V> {
        MemoryTables {
            stores: self.clone(),
            definition,
            open: std::cell::RefCell::new(std::collections::HashMap::new()),
        }
    }

    /// The shard-level store: the namespace registry and anything else that
    /// must be readable before a namespace is known. Never per-namespace.
    #[must_use]
    pub fn shared(&self) -> &SharedMetadataDb {
        &self.shared
    }

    /// Every space store a background sweep must visit: one per space of every
    /// namespace under the shard's `ns/`, which the namespace catalog keeps in
    /// step with the registry.
    ///
    /// Unlike [`Self::space`] this is best-effort: a store that will not open is
    /// logged and skipped, because a background sweep that aborts entirely on
    /// one tenant's storage fault is worse than one that misses a pass. Skipping
    /// is safe in a way falling back never is — it reads no one else's rows.
    pub fn sweep_targets(&self) -> Vec<SharedMetadataDb> {
        self.sweep_spaces()
            .into_iter()
            .map(|(_, _, store)| store)
            .collect()
    }

    /// Every space store a sweep must visit, each with the namespace and space
    /// that own it. Best-effort, as [`Self::sweep_targets`].
    pub fn sweep_spaces(&self) -> Vec<(brain_core::NamespaceId, [u8; 16], SharedMetadataDb)> {
        let mut targets = Vec::new();
        for (namespace, meta) in self.sweep_namespaces() {
            let ordinals = match meta.space_ordinals(namespace.raw()) {
                Ok(ordinals) => ordinals,
                Err(error) => {
                    tracing::warn!(
                        namespace = namespace.raw(),
                        %error,
                        "space ordinals unreadable; sweep skips this namespace's spaces this pass",
                    );
                    continue;
                }
            };
            let rtxn = meta.read_txn().ok();
            for (space, ord) in ordinals {
                // Background work is proportional to the active set: an
                // Inactive or Offloaded space is swept once it is activated.
                let active = rtxn
                    .as_ref()
                    .and_then(|rtxn| brain_metadata::space_get(rtxn, namespace.raw(), space).ok())
                    .flatten()
                    .is_none_or(|m| {
                        m.activity == brain_metadata::tables::space::SpaceActivity::Active
                    });
                if !active {
                    continue;
                }
                match self.space_at(namespace, ord) {
                    Ok(store) => targets.push((namespace, space, store)),
                    Err(error) => {
                        tracing::warn!(
                            namespace = namespace.raw(),
                            ord,
                            %error,
                            "space store unopenable; sweep skips it this pass",
                        );
                    }
                }
            }
        }
        targets
    }

    /// Every namespace's `ns.meta` a sweep must visit, each with its namespace.
    ///
    /// Best-effort, for the reason stated on [`Self::sweep_targets`]: a store
    /// that will not open is logged and skipped, which reads no one else's
    /// rows.
    pub fn sweep_namespaces(&self) -> Vec<(brain_core::NamespaceId, SharedMetadataDb)> {
        let ns_root = brain_storage::ShardPaths::at(&self.shard_root).ns_root();
        let entries = match std::fs::read_dir(&ns_root) {
            Ok(entries) => entries,
            Err(error) => {
                tracing::warn!(
                    ns_root = %ns_root.display(),
                    %error,
                    "namespace directory unreadable; sweep visits nothing this pass",
                );
                return Vec::new();
            }
        };
        let mut targets = Vec::new();
        for entry in entries.flatten() {
            let Some(id) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<u32>().ok())
            else {
                continue;
            };
            let namespace = brain_core::NamespaceId::from(id);
            match self.namespace(namespace) {
                Ok(store) => targets.push((namespace, store)),
                Err(error) => {
                    tracing::warn!(
                        namespace = id,
                        %error,
                        "namespace store unopenable; sweep skips it this pass",
                    );
                }
            }
        }
        targets
    }
}

/// One table, read across the spaces of a shard: the table of the space a
/// memory lives in, chosen by the ordinal its `MemoryId` carries.
///
/// A row keyed by a memory lives only in its own space's store, so a lookup
/// that starts from an id — an index hit, a graph neighbour — reads that one
/// store. Each space's table is opened on first use and kept for the view's
/// life, which pins one read snapshot per space.
pub struct MemoryTables<K: redb::Key + 'static, V: redb::Value + 'static> {
    stores: NamespaceStores,
    definition: redb::TableDefinition<'static, K, V>,
    open: std::cell::RefCell<OpenTables<K, V>>,
}

/// Each space's table, opened at most once per view; `None` when it would not.
type OpenTables<K, V> = std::collections::HashMap<SpaceKey, Option<Rc<redb::ReadOnlyTable<K, V>>>>;

impl<K: redb::Key + 'static, V: redb::Value + 'static> MemoryTables<K, V> {
    /// The table of the space `id` lives in, or `None` when that space's store
    /// or table will not open.
    pub fn for_memory(&self, id: MemoryId) -> Option<Rc<redb::ReadOnlyTable<K, V>>> {
        self.for_space(id.namespace(), id.space_ord())
    }

    /// The table of space `ord` in `namespace`.
    pub fn for_space(
        &self,
        namespace: brain_core::NamespaceId,
        ord: brain_storage::SpaceOrd,
    ) -> Option<Rc<redb::ReadOnlyTable<K, V>>> {
        if let Some(found) = self.open.borrow().get(&(namespace, ord)) {
            return found.clone();
        }
        let opened = self
            .stores
            .space_at(namespace, ord)
            .ok()
            .and_then(|store| store.read_txn().ok())
            .and_then(|rtxn| rtxn.open_table(self.definition).ok())
            .map(Rc::new);
        self.open
            .borrow_mut()
            .insert((namespace, ord), opened.clone());
        opened
    }
}

/// Read-your-writes snapshot of an in-flight transaction.
/// RECALL/PLAN/REASON within a txn must see the buffer's pending
/// writes layered on top of committed state. brain-ops builds this
/// from its `TxnBuffer` and attaches it to a cloned `ExecutorContext`
/// for the duration of the request.
#[derive(Clone, Debug, Default)]
pub struct TxnSnapshot {
    /// Pending edges added by the txn: `(source, kind, target, weight)`.
    pub pending_links: Vec<(MemoryId, EdgeKind, MemoryId, f32)>,
    /// Edges the txn has removed (canonical triple).
    pub pending_unlinks: HashSet<(MemoryId, EdgeKind, MemoryId)>,
    /// Pending memories created in the txn: vector + salience + kind +
    /// context + created_at. Used for the RECALL lens (cosine over
    /// pending vectors) and for REASON's base-resolution (a base
    /// memory id might point at a pending row).
    pub pending_memories: HashMap<MemoryId, PendingMemorySnapshot>,
    /// Memories tombstoned by an in-txn FORGET. Dropped from lens
    /// outputs in RECALL/PLAN/REASON.
    pub tombstoned: HashSet<MemoryId>,
}

#[derive(Clone, Debug)]
pub struct PendingMemorySnapshot {
    pub vector: [f32; VECTOR_DIM],
    pub salience: f32,
    pub kind: MemoryKind,
    pub session_id: SessionId,
    pub created_at_unix_nanos: u64,
}

/// Control handle onto the per-shard backfill worker.
///
/// `brain_workers::BackfillWorker` lives above this crate in the
/// dependency graph, so the concrete worker can't be named here. The
/// shard registers one worker in its scheduler and threads the *same*
/// `Arc` onto the executor context as this trait object, giving the
/// dispatch path (`ADMIN_BACKFILL` / `ADMIN_BACKFILL_CANCEL`) a way to
/// submit and cancel resumable runs without a back-dependency on
/// `brain-workers`.
///
/// The worker's `submit` / `cancel` / `progress` are all `&self` over
/// interior state (single-writer-per-shard; no new lock on a hot
/// path), so a shared `Arc` suffices — no `&mut` and no `Mutex` wrapper.
pub trait BackfillControl {
    /// Enqueue a backfill run; returns its id (the idempotency key).
    fn submit(&self, request: BackfillRequest) -> BackfillId;
    /// Flag the in-flight run matching `request_id` for cancellation.
    /// Returns `true` if a matching run was flagged.
    fn cancel(&self, request_id: BackfillId) -> bool;
    /// Snapshot the most-recent run's progress.
    fn progress(&self) -> BackfillProgress;
}

/// Executor-side context. Cheap to clone (every field is `Arc` or
/// already cheap to clone).
#[derive(Clone)]
pub struct ExecutorContext {
    pub embedder: Arc<dyn Dispatcher>,
    /// The read path's semantic retriever, installed by the ops context
    /// that wraps this executor. Seeds a REASON or PATH from text by
    /// probing the caller's own space (§5). `None` in an executor no ops
    /// context wraps, where a text seed finds nothing.
    pub semantic: Option<Arc<dyn brain_index::SemanticRetriever>>,
    /// Namespace→store resolver. **The only way to reach a metadata store from
    /// here**, deliberately: there is no bare `metadata` field any more.
    ///
    /// A bare handle could not say whether an access was on behalf of one
    /// tenant or of the shard, so a new tenant-scoped read could silently take
    /// the shard store and nothing would complain. Now the choice is forced at
    /// the call site: [`Self::tenant_store`] for a caller's rows,
    /// [`NamespaceStores::shared`] for the namespace registry and shard paths,
    /// [`NamespaceStores::sweep_targets`] for a background sweep.
    pub stores: NamespaceStores,
    pub writer: Arc<dyn WriterHandle>,
    /// `Some` only inside the request scope of a txn-flagged op. Carries
    /// the in-flight buffer so the executor's edge / memory lookups can
    /// layer pending state on committed state.
    pub txn: Option<Arc<TxnSnapshot>>,
    /// Authenticated caller for **this request only**. The shared
    /// per-shard `ExecutorContext` carries the connection-less
    /// default; `brain-ops::dispatch` clones the ctx and stamps the
    /// per-request value via [`Self::with_caller_space`] before
    /// invoking handlers. The encode executor reads it to populate
    /// `EncodeOp.space_id`, which the writer then stamps onto the
    /// memory row + WAL payload + EventEnvelope so the subscribe
    /// `spaces` filter can isolate per-tenant.
    pub caller_space: brain_core::SpaceId,
    /// Authenticated caller's namespace (tenant) for **this request
    /// only**, the outer half of the `(namespace, space)` scope key.
    /// Stamped per-request by `brain-ops::dispatch` alongside
    /// `caller_space`; the encode executor passes it to the writer so
    /// every row is owned by the caller's tenant, and the read path
    /// scopes results to it. Defaults to [`brain_core::NamespaceId::SYSTEM`].
    pub caller_namespace: brain_core::NamespaceId,
    /// Authenticated caller's human-readable space string for **this
    /// request only** — the structured selector the wire `act_as` carried
    /// (empty for a raw key-bound space). Handlers stamp it onto space
    /// registry writes so `SPACE_LIST` surfaces the original string; the
    /// 16-byte `caller_space` is a non-invertible UUIDv5 of it.
    pub caller_space_string: String,
    /// Per-shard by-slot vector source, wired at shard construction over
    /// the arena. `Some` on the live shard read path; `None` in tests and
    /// non-arena callers. Handed to the semantic retriever, whose lanes read
    /// every vector from the by-id rows rather than through it. Held as
    /// `Rc<dyn _>` (the arena is `!Send`), which makes this context
    /// `!Send` — already true of the whole dispatch path (`OpsContext`),
    /// so no new constraint. `Clone` still holds (`Rc: Clone`).
    pub space_vectors: Option<Rc<dyn SpaceVectorSource>>,
    /// Per-shard backfill worker handle, wired at shard construction
    /// from the registered `BackfillWorker` `Arc`. `None` on contexts
    /// that didn't provision the worker (unit tests, non-shard callers);
    /// the `ADMIN_BACKFILL` dispatch arm returns a clean "backfill worker
    /// not provisioned" error rather than panicking in that case. Held
    /// as `Arc<dyn BackfillControl>` (not the concrete type) to avoid a
    /// back-dependency on `brain-workers`.
    pub backfill_handle: Option<Rc<dyn BackfillControl>>,
}

impl ExecutorContext {
    /// The store holding the authenticated caller's rows: the caller's space's
    /// own `rows.redb`.
    ///
    /// Use this for any row access made on behalf of one tenant. The caller's
    /// namespace-level state — its spaces, holds, budgets and schema — is in
    /// [`Self::namespace_store`], and shard-level state — the namespace
    /// registry, worker checkpoints — in `stores.shared()`. The three are not
    /// interchangeable: each holds only its own tables.
    pub fn tenant_store(&self) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.stores.space(self.caller_namespace, self.caller_space)
    }

    /// The caller's namespace's own store, `ns.meta`: its spaces, holds,
    /// budgets and schema. Holds no row a space owns.
    pub fn namespace_store(&self) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.stores.namespace(self.caller_namespace)
    }

    /// The `(namespace, space)` scope every row this request may read or write
    /// belongs to.
    ///
    /// Scope comes from the key, never the request (**I5**), and this is where
    /// the authenticated pair becomes the value a sealed payload's associated
    /// data is bound to: a payload read under another scope fails to open
    /// rather than decrypting as this caller's content.
    #[must_use]
    pub fn caller_scope(&self) -> brain_metadata::RowScope {
        brain_metadata::RowScope::new(self.caller_namespace, self.caller_space)
    }

    #[must_use]
    pub fn new(
        embedder: Arc<dyn Dispatcher>,
        metadata: SharedMetadataDb,
        writer: Arc<dyn WriterHandle>,
    ) -> Self {
        Self {
            embedder,
            semantic: None,
            stores: {
                let shard_root = metadata
                    .path()
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .to_path_buf();
                NamespaceStores::new(metadata, shard_root)
            },
            writer,
            txn: None,
            caller_space: brain_core::SpaceId::default(),
            caller_namespace: brain_core::NamespaceId::SYSTEM,
            caller_space_string: String::new(),
            space_vectors: None,
            backfill_handle: None,
        }
    }

    /// Attach what supplies each namespace store's key sources.
    ///
    /// Call it on the chain from [`Self::new`], before anything resolves a
    /// store: [`NamespaceStores`] caches each database it opens, so a store
    /// already opened keyless stays keyless.
    #[must_use]
    pub fn with_key_sources(mut self, keys: Arc<dyn NamespaceKeySources>) -> Self {
        self.stores = self.stores.with_key_sources(keys);
        self
    }

    /// Wire the per-shard backfill worker handle. Called once at shard
    /// construction with the same `Arc` registered in the scheduler.
    #[must_use]
    pub fn with_backfill_handle(mut self, handle: Rc<dyn BackfillControl>) -> Self {
        self.backfill_handle = Some(handle);
        self
    }

    /// Wire the per-shard by-slot vector source (the arena) for the
    /// single-space brute-force lane. Called once at shard construction.
    #[must_use]
    pub fn with_space_vectors(mut self, src: Rc<dyn SpaceVectorSource>) -> Self {
        self.space_vectors = Some(src);
        self
    }

    #[must_use]
    pub fn with_txn(mut self, snapshot: Arc<TxnSnapshot>) -> Self {
        self.txn = Some(snapshot);
        self
    }

    /// Stamp the per-request authenticated space. Called by
    /// `brain-ops::dispatch` after cloning the shared ctx so the
    /// per-request flow doesn't mutate shared state.
    #[must_use]
    pub fn with_caller_space(mut self, space: brain_core::SpaceId) -> Self {
        self.caller_space = space;
        self
    }

    /// Stamp the per-request authenticated namespace (tenant). Called by
    /// `brain-ops::dispatch` alongside [`Self::with_caller_space`].
    #[must_use]
    pub fn with_caller_namespace(mut self, namespace: brain_core::NamespaceId) -> Self {
        self.caller_namespace = namespace;
        self
    }

    /// Stamp the per-request human-readable space string. Called by
    /// `brain-ops::dispatch` alongside [`Self::with_caller_space`].
    #[must_use]
    pub fn with_caller_space_string(mut self, space_string: String) -> Self {
        self.caller_space_string = space_string;
        self
    }

    /// Does memory `id` belong to the caller's `(namespace, space)`?
    ///
    /// The per-shard memory-edge graph and HNSW are keyed by id alone (tenant-
    /// blind), so any traversal/recall path that seeds or projects a raw memory
    /// id must re-verify its owner scope here — otherwise a caller could reach
    /// another tenant's memory by id. Reads the owner scope from
    /// `MEMORIES_TABLE` and compares BOTH halves. Fail-closed: a missing row or
    /// any read error returns `false` (deny), never a wrong-tenant true.
    /// Whether `id` names a memory whose row exists and is not forgotten.
    /// The row is authoritative; nothing else records liveness.
    #[must_use]
    pub fn memory_is_live(&self, id: MemoryId) -> bool {
        let Ok(store) = self.stores.memory_store(id) else {
            return false;
        };
        let Ok(rtxn) = store.read_txn() else {
            return false;
        };
        let Ok(table) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            return false;
        };
        matches!(table.get(&id.to_be_bytes()), Ok(Some(row)) if row.value().is_active())
    }

    /// The `k` live memories of the caller's own space nearest `vector`,
    /// strongest first: a probe of that space alone (§5), never of a
    /// structure holding another tenant's vectors.
    pub fn caller_space_neighbours(
        &self,
        vector: &[f32; brain_index::VECTOR_DIM],
        k: usize,
    ) -> Result<Vec<(MemoryId, f32)>, super::error::ExecError> {
        let Some(semantic) = &self.semantic else {
            return Ok(Vec::new());
        };
        let mut config = brain_index::SemanticRetrieverConfig {
            top_k: k,
            similarity_threshold: f32::NEG_INFINITY,
            ..Default::default()
        };
        config.filters.0.namespace_id = self.caller_namespace.raw();
        config.filters.0.space_ids = vec![self.caller_space];
        let items = semantic
            .retrieve(
                &brain_index::SemanticQuery::Vector(Box::new(*vector)),
                brain_index::SemanticScope::Memory,
                &config,
                None,
            )
            .map_err(|e| super::error::ExecError::IndexSearchFailed(e.to_string()))?;
        Ok(items
            .into_iter()
            .filter_map(|item| match item.id {
                brain_index::RankedItemId::Memory(id) => Some((id, item.score)),
                _ => None,
            })
            .collect())
    }

    #[must_use]
    pub fn memory_in_caller_scope(&self, id: MemoryId) -> bool {
        let Ok(store) = self.tenant_store() else {
            return false;
        };
        let Ok(rtxn) = store.read_txn() else {
            return false;
        };
        let Ok(table) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            return false;
        };
        match table.get(&id.to_be_bytes()) {
            Ok(Some(guard)) => {
                let row = guard.value();
                row.namespace_id == self.caller_namespace.raw()
                    && row.space_id_bytes == <[u8; 16]>::from(self.caller_space)
            }
            _ => false,
        }
    }
}

// ExecutorContext is intentionally `!Send + !Sync`: WriterHandle is
// per-shard (single-writer-per-shard). The per-shard Glommio executor
// is the containment boundary; no cross-thread sharing is required.

/// Make a directory's entries durable after a rename into or out of it.
fn sync_dir(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(test)]
mod namespace_stores_tests {
    use super::*;
    use brain_core::NamespaceId;

    /// Returns the guard alongside the handle: redb holds the file open, so the
    /// `TempDir` must outlive the store rather than being leaked.
    ///
    /// Keyless, as a resolver with no factory attached is. The key-source tests
    /// below attach one.
    fn shard(namespaces: &[u32]) -> (tempfile::TempDir, NamespaceStores, SharedMetadataDb) {
        let dir = tempfile::tempdir().expect("tempdir");
        let shared = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).expect("open"));
        for id in namespaces {
            brain_storage::ensure_namespace_dirs(dir.path(), NamespaceId::from(*id))
                .expect("ns dirs");
        }
        let stores = NamespaceStores::new(Arc::clone(&shared), dir.path().to_path_buf());
        (dir, stores, shared)
    }

    /// Every write in a namespace store seals under that store's key sources,
    /// so a resolver that opens one without attaching them hands back a store
    /// that cannot write. Asserted on both halves of the key tree, because a
    /// store with one and not the other provisions a space it then cannot write
    /// an entity into.
    #[test]
    fn a_namespace_store_is_opened_with_both_halves_of_its_key_tree_attached() {
        let (_dir, stores, _shared) = shard(&[1]);
        let stores = stores.with_key_sources(Arc::new(FixtureKeySources));
        let store = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open ns 1");

        assert!(
            store.entity_keys().is_ok(),
            "no entity key source: every name tag and every mention seal refuses"
        );
        assert!(
            store
                .space_keys()
                .mint_space_key("1", "default")
                .expect("a mint reaches the attached source"),
            "no space key source: no space is provisioned, so no write has a space to land in"
        );
    }

    /// A resolver with no factory refuses rather than defaulting. The failure
    /// has to be a refusal at the key boundary and not an invented key: a name
    /// tag is only an index key for as long as every write in the space
    /// computes the same one, so a store that guessed would corrupt the index
    /// it was writing.
    #[test]
    fn a_store_opened_without_key_sources_refuses_every_write() {
        let (_dir, stores, _shared) = shard(&[1]);
        assert!(!stores.has_key_sources());
        let store = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open ns 1");

        assert!(
            store.entity_keys().is_err(),
            "a keyless store must refuse to compute a tag, not compute a wrong one"
        );
        assert!(
            store.space_keys().mint_space_key("1", "default").is_err(),
            "a keyless store must mint no space key"
        );
    }

    /// Key sources are resolved per namespace, so one tenant's store is never
    /// handed another tenant's sources. Asserted on the resolver being asked
    /// once per namespace with that namespace's own id.
    #[test]
    fn each_namespace_is_keyed_under_its_own_id() {
        #[derive(Debug, Default)]
        struct Recording {
            asked: std::sync::Mutex<Vec<u32>>,
        }
        impl NamespaceKeySources for Recording {
            fn key_sources(
                &self,
                namespace: NamespaceId,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.asked
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(namespace.raw());
                FixtureKeySources.key_sources(namespace)
            }
        }

        let (_dir, stores, _shared) = shard(&[1, 2]);
        let recorder = Arc::new(Recording::default());
        let stores = stores.with_key_sources(Arc::clone(&recorder) as Arc<dyn NamespaceKeySources>);

        let _ = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open ns 1");
        let _ = stores
            .space(NamespaceId::from(2u32), [0u8; 16])
            .expect("open ns 2");
        // Cached, so no second ask.
        let _ = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("reopen ns 1");

        let asked = recorder
            .asked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert!(
            asked.iter().all(|id| [1, 2].contains(id)),
            "every ask is under the namespace's own id: {asked:?}"
        );
        let mut distinct = asked.clone();
        distinct.dedup();
        assert_eq!(
            distinct,
            vec![1, 2],
            "no namespace is asked for another's keys"
        );
    }

    /// A factory that cannot produce a namespace's sources leaves the store
    /// keyless, which refuses. It must not fall through to another namespace's
    /// sources and must not invent one.
    #[test]
    fn a_key_source_failure_leaves_the_store_refusing_rather_than_writing_blind() {
        #[derive(Debug)]
        struct Unavailable;
        impl NamespaceKeySources for Unavailable {
            fn key_sources(
                &self,
                namespace: NamespaceId,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                Err(NamespaceKeyError::new(
                    namespace,
                    "no keystore in this test",
                ))
            }
        }

        let (_dir, stores, _shared) = shard(&[1]);
        let stores = stores.with_key_sources(Arc::new(Unavailable));
        let store = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("the store still opens");

        assert!(store.entity_keys().is_err());
        assert!(store.space_keys().mint_space_key("1", "default").is_err());
    }

    /// Two namespaces resolve to two different databases. This is the whole
    /// point of the type: if it ever passes by resolving both to one handle,
    /// every tenant-scoped read in the tree is reading a shared store.
    #[test]
    fn two_namespaces_resolve_to_two_different_databases() {
        let (_dir, stores, _shared) = shard(&[1, 2]);
        let one = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open ns 1");
        let two = stores
            .space(NamespaceId::from(2u32), [0u8; 16])
            .expect("open ns 2");
        assert!(
            !Arc::ptr_eq(&one, &two),
            "two namespaces must not share one database"
        );
        assert_ne!(one.path(), two.path(), "each namespace owns its own file");
    }

    /// Two spaces of one namespace are two files, each under its own ordinal
    /// directory: the space is the physical unit (architecture §2).
    #[test]
    fn two_spaces_of_one_namespace_are_two_files() {
        let (dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let a = stores.space(ns, [1u8; 16]).expect("open a");
        let b = stores.space(ns, [2u8; 16]).expect("open b");
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(a.path(), dir.path().join("ns/1/1/rows.redb"));
        assert_eq!(b.path(), dir.path().join("ns/1/2/rows.redb"));
        assert_eq!(
            stores.namespace(ns).expect("ns.meta").path(),
            dir.path().join("ns/1/ns.meta")
        );
        let id = brain_core::MemoryId::pack_in(1, 2, 9, 0);
        assert!(Arc::ptr_eq(&stores.memory_store(id).expect("by id"), &b));
    }

    /// Background sweeps visit Active spaces only, a namespace-wide read
    /// covers every space but an Offloaded one, and boot's set is the Active
    /// spaces: work is proportional to the active set (§4b).
    #[test]
    fn sweeps_visit_the_active_set_and_no_read_opens_an_offloaded_space() {
        use brain_metadata::tables::space::{
            space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE,
        };
        let (_dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let spaces = [
            ([1u8; 16], SpaceActivity::Active),
            ([2u8; 16], SpaceActivity::Inactive),
            ([3u8; 16], SpaceActivity::Offloaded),
        ];
        for (space, activity) in spaces {
            drop(stores.space(ns, space).expect("open"));
            let meta = stores.namespace(ns).unwrap();
            let wtxn = meta.write_txn().unwrap();
            let mut row = SpaceMetadata::new(1, String::new(), None);
            row.activity = activity;
            wtxn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(&space_key(1, space), &row)
                .unwrap();
            wtxn.commit().unwrap();
        }
        stores
            .archive_space(ns, [3u8; 16], |_| Ok(()))
            .expect("archive the offloaded space");

        let swept: Vec<[u8; 16]> = stores
            .sweep_spaces()
            .into_iter()
            .map(|(_, s, _)| s)
            .collect();
        assert_eq!(swept, vec![[1u8; 16]], "only the Active space is swept");
        assert_eq!(stores.active_namespace_spaces(ns).unwrap().len(), 1);
        assert_eq!(
            stores
                .namespace_spaces(ns)
                .expect("an Offloaded space is skipped, not an error")
                .len(),
            2
        );
    }

    /// An archived space does not open in place — that would create an
    /// empty store and serve it as a space holding nothing — and restoring
    /// it brings back the store the export was handed. Archiving refuses a
    /// store something still holds, and a failed export deletes nothing.
    #[test]
    fn an_archived_space_refuses_to_open_until_restored() {
        let (dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let held = stores.space(ns, [3u8; 16]).expect("open");
        assert!(
            stores.archive_space(ns, [3u8; 16], |_| Ok(())).is_err(),
            "a held store is not archived"
        );
        drop(held);
        let space = dir.path().join("ns/1/1");
        std::fs::write(
            space.join(brain_storage::layout::GRAPH_HNSW_FILE),
            b"derived",
        )
        .unwrap();

        assert!(stores
            .archive_space(ns, [3u8; 16], |_| Err("export failed".into()))
            .is_err());
        assert!(
            space.join("rows.redb").exists(),
            "a failed export deletes nothing"
        );
        assert!(!space.join(brain_storage::layout::OFFLOADED_MARKER).exists());

        let kept = dir.path().join("exported.redb");
        stores
            .archive_space(ns, [3u8; 16], |rows| {
                std::fs::copy(rows, &kept)
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            })
            .expect("archive");
        assert!(space.join(brain_storage::layout::OFFLOADED_MARKER).exists());
        assert!(!space.join("rows.redb").exists());
        assert!(
            !space.join(brain_storage::layout::GRAPH_HNSW_FILE).exists(),
            "caches are dropped"
        );
        assert!(matches!(
            stores.space(ns, [3u8; 16]),
            Err(brain_metadata::MetadataDbError::Offloaded(_))
        ));

        let restore = |dest: &std::path::Path| {
            std::fs::copy(&kept, dest)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        stores
            .unarchive_space(ns, [3u8; 16], restore)
            .expect("restore");
        stores
            .unarchive_space(ns, [3u8; 16], |_| Err("not called".into()))
            .expect("restore keeps rows already in place");
        assert!(space.join("rows.redb").exists());
        assert!(!space.join(brain_storage::layout::OFFLOADED_MARKER).exists());
        stores.space(ns, [3u8; 16]).expect("a restored space opens");
    }

    /// Each store holds only its own level's tables, so a read that reaches
    /// the wrong one fails loudly instead of finding an empty table.
    #[test]
    fn a_space_store_holds_no_namespace_table_and_ns_meta_holds_no_row_table() {
        let (_dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let space = stores.space(ns, [1u8; 16]).expect("space");
        let meta = stores.namespace(ns).expect("ns.meta");
        let rtxn = space.read_txn().expect("rtxn");
        assert!(matches!(
            rtxn.open_table(brain_metadata::tables::space::SPACES_TABLE),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
        let rtxn = meta.read_txn().expect("rtxn");
        assert!(matches!(
            rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
    }

    /// The resolver keeps a bounded set of space stores resident. A store
    /// pushed out of it while someone still holds it is handed back rather
    /// than opened twice; one nobody holds closes and reopens cleanly.
    #[test]
    fn space_stores_beyond_the_resident_bound_close_and_reopen() {
        let (_dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let held = stores.space(ns, [1u8; 16]).expect("first space");
        let bound = brain_metadata::page_cache::RESIDENT_SPACE_STORES;
        for i in 0..bound + 2 {
            let mut space = [2u8; 16];
            space[..8].copy_from_slice(&(i as u64).to_be_bytes());
            drop(stores.space(ns, space).expect("another space"));
        }
        let again = stores.space(ns, [1u8; 16]).expect("held space, reused");
        assert!(
            Arc::ptr_eq(&held, &again),
            "a held store is reused, not reopened"
        );
        let mut first = [2u8; 16];
        first[..8].copy_from_slice(&0u64.to_be_bytes());
        stores
            .space(ns, first)
            .expect("an evicted, unheld store reopens");
    }

    /// Releasing a deleted space moves its directory out of the live tree and
    /// removes it; the same space id written again gets a fresh store.
    #[test]
    fn a_released_space_leaves_no_directory_and_comes_back_empty() {
        let (dir, stores, _shared) = shard(&[1]);
        let ns = NamespaceId::from(1u32);
        let store = stores.space(ns, [5u8; 16]).expect("space");
        let path = store.path().to_path_buf();
        drop(store);
        stores.release_space(ns, [5u8; 16]).expect("release");
        assert!(!path.exists(), "the deleted space's store is gone");
        let trash = dir.path().join("ns/1/.trash");
        assert!(
            std::fs::read_dir(&trash).map(|d| d.count()).unwrap_or(0) == 0,
            "nothing is left in trash"
        );
        let again = stores.space(ns, [5u8; 16]).expect("same space again");
        assert_eq!(again.path(), path, "same ordinal, same place");
    }

    /// Resolving the same namespace twice reuses the open database rather than
    /// opening the file again — redb would refuse the second open.
    #[test]
    fn resolving_a_namespace_twice_reuses_the_open_database() {
        let (_dir, stores, _shared) = shard(&[1]);
        let first = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open");
        let second = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("reopen");
        assert!(Arc::ptr_eq(&first, &second));
    }

    /// The shard-level accessor is a different database from any tenant's — it
    /// holds the registry, which cannot live inside the thing it resolves.
    #[test]
    fn the_shared_store_is_not_any_namespaces_store() {
        let (_dir, stores, shared) = shard(&[1]);
        let tenant = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open");
        assert!(Arc::ptr_eq(stores.shared(), &shared));
        assert!(!Arc::ptr_eq(&tenant, &shared));
    }

    /// A sweep visits every namespace on disk.
    #[test]
    fn a_sweep_visits_every_namespace() {
        let (_dir, stores, shared) = shard(&[1, 2, 7]);
        for id in [1u32, 2, 7] {
            stores
                .space(NamespaceId::from(id), [1u8; 16])
                .expect("open a space");
        }
        let targets = stores.sweep_targets();
        assert_eq!(targets.len(), 3, "one target per space");
        for target in &targets {
            assert!(
                !Arc::ptr_eq(target, &shared),
                "a sweep must visit tenant stores, not the shard store"
            );
        }
    }

    /// A namespace the shard has never seen gets its own empty store — never
    /// the shard store, and never another namespace's. This is the invariant
    /// the type exists for: the failure mode worth preventing is answering out
    /// of someone else's database, not refusing an unknown id.
    #[test]
    fn an_unseen_namespace_gets_its_own_store_not_someone_elses() {
        let (_dir, stores, shared) = shard(&[1]);
        let known = stores
            .space(NamespaceId::from(1u32), [0u8; 16])
            .expect("open ns 1");
        let unseen = stores
            .space(NamespaceId::from(u32::MAX), [0u8; 16])
            .expect("an authenticated namespace always has a store");
        assert!(
            !Arc::ptr_eq(&unseen, &shared),
            "an unseen namespace must not be served the shard store"
        );
        assert!(
            !Arc::ptr_eq(&unseen, &known),
            "an unseen namespace must not be served another namespace's store"
        );
        assert_ne!(unseen.path(), known.path());
    }
}
