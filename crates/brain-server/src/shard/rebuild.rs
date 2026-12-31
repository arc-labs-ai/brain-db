//! Shared, authoritative-state rebuild routines for the shard's
//! derived in-RAM indexes.
//!
//! These routines restore each derived index from a checkpoint bundle's
//! snapshot when the authoritative rows prove it current, and rebuild it
//! from those rows otherwise. None of them reads the arena. (The memory HNSW
//! is not rebuilt here: `spawn_shard` rebuilds it from the arena, which
//! WAL recovery has just repopulated, and the HNSW maintenance worker
//! and `POST /v1/rebuild?index=memory_hnsw` rebuild it from redb.)
//!
//! They are the single implementation shared by two callers:
//!
//! - the **boot recovery** path (`spawn_shard`), which rebuilds each
//!   index once at shard startup, and
//! - the **on-demand admin** path (`ShardRequest::RebuildIndex`, driven
//!   by `POST /v1/rebuild`), which rebuilds a chosen index while the
//!   shard keeps serving.
//!
//! Because the HNSW indexes live behind an `Arc<RwLock<…>>` shared with
//! the live retrievers, `rebuild()` swaps the underlying `hnsw_rs::Hnsw`
//! in place under the write lock — a rebuild is immediately visible on
//! the serve path with no handle swap, and a rebuild that fails leaves
//! the prior index intact (the write lock is only taken to install the
//! finished replacement).

use std::sync::Arc;

use brain_core::EntityId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::entity_hnsw::EntityHnswIndex;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use futures_lite::future::block_on;
use parking_lot::RwLock;
use tracing::{debug, warn};

/// The entity snapshot shares a checkpoint bundle with the memory graph.
pub const ENTITY_SNAPSHOT_BASENAME: &str = "entity_hnsw";

/// The entity graph the shard snapshots beside its memory graph.
#[derive(Clone)]
pub struct DerivedIndexes {
    pub entity: Arc<RwLock<EntityHnswIndex>>,
}

impl DerivedIndexes {
    /// Build an empty entity graph for a snapshot-source fixture.
    #[cfg(test)]
    pub fn empty() -> Self {
        Self {
            entity: Arc::new(RwLock::new(
                EntityHnswIndex::new(brain_index::entity_hnsw::EntityHnswParams::default())
                    .expect("default entity HNSW parameters"),
            )),
        }
    }
}

/// The per-namespace stores a derived index is built from.
///
/// Every derived index on a shard is **shard-wide** while every tenant row
/// lives in the per-namespace store under `ns/<id>/` — the shard store holds
/// the namespace registry and no tenant row. So an index is current only when
/// it holds every namespace's rows at once: a rebuild gathers across this whole
/// set and publishes ONCE, and a currency proof digests the same set.
/// The rows are gathered one store at a time.
///
/// The production implementor is [`NamespaceSweep`], which is the only way to
/// obtain one outside tests — a bare store handle does not implement this
/// trait in a non-test build, so the shard store cannot reach a rebuild by
/// being passed where a tenant store belongs.
pub trait TenantStores {
    /// Calls `visit` with each namespace and its store, in ascending namespace
    /// order, holding one store at a time. Each handle is released before the
    /// next store opens, so a sweep needs one store slot whatever the shard's
    /// namespace count. Answers the namespaces skipped because they are
    /// quarantined. Refuses with the first store that will not open, or the
    /// first error `visit` returns.
    fn visit(
        &self,
        visit: &mut dyn FnMut(brain_core::NamespaceId, &SharedMetadataDb) -> Result<(), String>,
    ) -> Result<Swept, String>;
}

/// What one visit covered: the namespaces it left out because their key custody
/// is lost.
#[derive(Debug, Default)]
pub struct Swept {
    quarantined: Vec<brain_core::NamespaceId>,
}

impl Swept {
    pub fn quarantined(&self) -> &[brain_core::NamespaceId] {
        &self.quarantined
    }
}

/// Whether `ns_root` holds a directory named by a namespace address.
///
/// Entries that are not addresses, such as a reserved dot-prefixed name, are
/// not namespaces and do not count.
fn holds_namespace_directory(ns_root: &std::path::Path) -> bool {
    std::fs::read_dir(ns_root).is_ok_and(|entries| {
        entries.filter_map(Result::ok).any(|entry| {
            entry.path().is_dir()
                && entry
                    .file_name()
                    .to_str()
                    .and_then(brain_storage::NamespaceUuid::parse_dir_name)
                    .is_some()
        })
    })
}

/// Every per-namespace store under the shard's `ns/`, or a refusal naming the
/// namespace whose store would not open.
///
/// **Complete or refused.** A background sweep may skip a namespace it cannot
/// open, because a missed pass is cheaper than an aborted one. A rebuild may
/// not: the index it publishes replaces the live one, so a set missing one
/// tenant publishes that tenant's entities as absent. This is the one caller
/// for which partial coverage is worse than no rebuild at all.
/// A quarantined namespace (its key custody is lost) is the one exception:
/// it is left out and named in the visit's `Swept`, because it refuses every read
/// until its quarantine lifts and the lift rebuilds over a sweep that admits it.
///
/// **Bounded.** The sweep holds no store: it names the namespaces to cover,
/// and a visit opens one store at a time and releases it before opening the
/// next. So a shard with more namespaces than its store capacity is swept
/// within that capacity. A namespace whose store cannot be admitted, because
/// every slot is held by a live handle, refuses the sweep like any other
/// store that will not open.
#[derive(Debug)]
pub struct NamespaceSweep {
    stores: NamespaceStores,
    namespaces: Vec<brain_core::NamespaceId>,
}

impl NamespaceSweep {
    /// Names every namespace directory the shard holds, in ascending namespace
    /// order; opens nothing.
    ///
    /// The shard's `namespaces.catalog` is what names those directories: each
    /// is named by an address, and the interned id is not recoverable from
    /// that name. A rebuild that cannot read the catalog cannot prove it
    /// covered every namespace, so it refuses rather than publishing an index
    /// that reports a tenant's rows as absent.
    pub fn complete(
        stores: &NamespaceStores,
        shard_root: &std::path::Path,
    ) -> Result<Self, String> {
        let ns_root = brain_storage::ShardPaths::at(shard_root).ns_root();
        let mut ids: Vec<u32> = match brain_storage::load_catalog(shard_root) {
            Ok(entries) => entries
                .into_iter()
                .filter(|entry| ns_root.join(entry.uuid.to_string()).is_dir())
                .map(|entry| entry.id)
                .collect(),
            // A shard that has provisioned no namespace has no catalog yet,
            // and an index over no rows is empty rather than unknown. A
            // missing catalog over namespace directories is the opposite: the
            // directories name tenants whose ids cannot be recovered, so the
            // set would be empty only because the map to them is gone.
            Err(brain_storage::NamespaceCatalogError::Io(error))
                if error.kind() == std::io::ErrorKind::NotFound =>
            {
                if holds_namespace_directory(&ns_root) {
                    return Err(format!(
                        "namespaces.catalog for {} is missing while namespace directories \
                         exist; a rebuild cannot prove it covered every namespace",
                        ns_root.display()
                    ));
                }
                Vec::new()
            }
            Err(error) => {
                return Err(format!(
                    "namespace catalog for {} unreadable: {error}; a rebuild cannot prove it \
                     covered every namespace",
                    ns_root.display()
                ))
            }
        };
        ids.sort_unstable();
        Ok(Self {
            stores: stores.clone(),
            namespaces: ids.into_iter().map(brain_core::NamespaceId::from).collect(),
        })
    }

    /// The namespaces the sweep covers, ascending.
    pub fn namespaces(&self) -> &[brain_core::NamespaceId] {
        &self.namespaces
    }

    /// Opens one covered namespace's store. `None`: the namespace is quarantined.
    /// The caller releases the handle before opening the next. This is the
    /// visiting form for a caller that awaits between namespaces.
    pub fn open(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<Option<SharedMetadataDb>, String> {
        match self.stores.get(namespace) {
            Ok(store) => Ok(Some(store)),
            Err(brain_metadata::MetadataDbError::KeyCustodyLost { .. }) => Ok(None),
            Err(error) => Err(format!(
                "namespace {}'s store will not open: {error}; refusing to publish a \
                 derived index that would report its rows as absent",
                namespace.raw()
            )),
        }
    }
}

impl NamespaceSweep {
    pub fn try_visit<E>(
        &self,
        mut visit: impl FnMut(brain_core::NamespaceId, &SharedMetadataDb) -> Result<(), E>,
        open_error: impl Fn(String) -> E,
    ) -> Result<Swept, E> {
        let mut swept = Swept::default();
        for &namespace in &self.namespaces {
            match self.open(namespace).map_err(&open_error)? {
                Some(store) => visit(namespace, &store)?,
                None => swept.quarantined.push(namespace),
            }
        }
        Ok(swept)
    }
}

impl TenantStores for NamespaceSweep {
    fn visit(
        &self,
        visit: &mut dyn FnMut(brain_core::NamespaceId, &SharedMetadataDb) -> Result<(), String>,
    ) -> Result<Swept, String> {
        self.try_visit(visit, std::convert::identity)
    }
}

/// A single store standing in for the sweep, for tests that seed one namespace.
///
/// Test-only: in a non-test build no `SharedMetadataDb` implements
/// [`TenantStores`], so no bare store handle — the shard store included —
/// satisfies a rebuild's store argument.
#[cfg(test)]
impl TenantStores for SharedMetadataDb {
    fn visit(
        &self,
        visit: &mut dyn FnMut(brain_core::NamespaceId, &SharedMetadataDb) -> Result<(), String>,
    ) -> Result<Swept, String> {
        visit(brain_core::NamespaceId::from(1), self)?;
        Ok(Swept::default())
    }
}

/// Encode a fixed-width embedding into the byte representation used by a
/// source digest.
fn vector_bytes(v: &[f32; VECTOR_DIM]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// The currency proof and the sorted authoritative keys used to validate a
/// derived-index snapshot.
type Currency<K> = Result<Option<([u8; 32], Vec<K>)>, String>;

/// One gathered entity: its id, the name its earliest readable mention spells
/// (empty when no mention opens), and its durable vector when it has one.
type EntityRow = (EntityId, String, Option<[f32; VECTOR_DIM]>);

/// Every live entity in every namespace, with its durable vector, in one list
/// sorted by entity id.
///
/// The sort is what makes the gather order-independent: a digest absorbs rows
/// in list order, so two stores visited in either order must produce the same
/// digest or a snapshot taken on one boot would be refused on the next.
///
/// An entity's name lives on a mention sealed under the writing subject's data
/// key, so a store with no key material can read no name. That refuses the
/// whole gather rather than contributing a namespace's rows as unnamed: an
/// index published over a readable subset is indistinguishable from a complete
/// one, which is the failure this gather exists to prevent.
fn entity_rows(stores: &dyn TenantStores) -> Result<(Vec<EntityRow>, Swept), String> {
    let mut rows = Vec::new();
    let swept = stores.visit(&mut |_, store| {
        let entity_keys = store
            .entity_key_source()
            .ok_or_else(|| format!("no entity key source for {}", store.path().display()))?;
        let rtxn = store
            .read_txn()
            .map_err(|e| format!("read_txn failed for {}: {e}", store.path().display()))?;
        rows.extend(
            brain_metadata::entity::ops::entity_iter_all_live_with_vectors(
                &rtxn,
                entity_keys.as_ref(),
            )
            .map_err(|e| format!("metadata scan failed for {}: {e:?}", store.path().display()))?,
        );
        Ok(())
    })?;
    rows.sort_by_key(|(id, _, _)| id.to_bytes());
    Ok((rows, swept))
}

/// Digest every live entity and its durable vector across every namespace,
/// returning the same sorted entity keys the digest absorbed. The digest and
/// key list come from one gather, so a save and a later load agree exactly, and
/// the sorted keys can be compared with an index's `live_keys()`. Returns
/// `None` when any live entity lacks a durable vector: the index is then
/// ineligible because rebuilding it would re-embed that entity's canonical
/// name, which a snapshot cannot prove it reproduced. Also `None` when the
/// visit left out a quarantined namespace. A proof over a set missing a tenant
/// cannot show a snapshot current.
pub fn entity_currency(stores: &dyn TenantStores) -> Currency<[u8; 16]> {
    let (rows, swept) = entity_rows(stores).map_err(|e| format!("entity currency: {e}"))?;
    if !swept.quarantined().is_empty() {
        return Ok(None);
    }
    let mut digest = brain_index::persistence::SourceDigest::new("brain.entity_hnsw");
    let mut keys = Vec::with_capacity(rows.len());
    for (id, _name, vector) in rows {
        let Some(vector) = vector else {
            return Ok(None);
        };
        let key = id.to_bytes();
        digest.absorb_row(&key, &vector_bytes(&vector));
        keys.push(key);
    }
    Ok(Some((digest.finish(), keys)))
}

/// Which derived index to rebuild.
///
/// The HNSW targets rebuild in place under their write lock, so the
/// rebuild is immediately visible on the serve path (see the per-target
/// helpers below). The tantivy targets rebuild live too, via the shard's
/// quiesce → rebuild → swap dance (`Shard::do_rebuild_tantivy`): the
/// running indexers drop their writers to release tantivy's exclusive
/// per-directory lock, the on-disk indexes are rebuilt from authoritative
/// redb and atomically swapped, the space is released from the lexical
/// registry, and the retriever's cached readers + the indexer writers move
/// onto the rebuilt indexes on their next use — without a read ever observing a partial or stale-mixed index
/// (invariant #7). Tantivy is also rebuilt from authoritative redb at boot
/// when a directory is missing or stale (see `tantivy_recovery`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildTarget {
    /// The memory HNSW (semantic recall). Rebuilt from the redb-backed
    /// vector snapshot and the shard's pending memory index.
    MemoryHnsw,
    /// The entity HNSW (resolver tier-3 embedding tie-break). Rebuilt
    /// from `ENTITIES_TABLE`, preferring the durable per-entity vector
    /// and re-embedding the canonical name only as a fallback.
    EntityHnsw,
    /// Rebuild every HNSW target above, in turn. The report aggregates
    /// the per-target entry counts (sum) and the total elapsed time.
    /// Excludes the tantivy targets, which have their own live dance
    /// (`Shard::do_rebuild_tantivy`); request them explicitly.
    All,
    /// Every space's memory-text lexical index. Rebuilt live from
    /// authoritative redb via the shard's per-space quiesce → rebuild →
    /// release → resume dance (`Shard::do_rebuild_tantivy`), which
    /// reconstructs both of a space's lexical indexes before moving to the
    /// next space.
    TantivyMemory,
    /// Every space's statement-text lexical index. Rebuilt alongside
    /// [`TantivyMemory`](Self::TantivyMemory) by the same dance.
    TantivyStatement,
}

/// Rebuild the entity HNSW from `ENTITIES_TABLE` in every namespace.
///
/// Gathers across the whole store set and publishes **once**: the index is
/// shard-wide, so a publish per namespace would leave only the namespace
/// published last. Prefers the durable per-entity vector written at
/// entity-create time; rows without one fall back to re-embedding the
/// canonical name. Returns the number of entities inserted into the new index.
///
/// A row whose every mention is unreadable is **unnamed**, not named the
/// empty string: it contributes no re-embed, because embedding `""` would put
/// a point in the resolver's index that every cue is equally near. A store
/// with no key material can read no name at all and the rebuild is refused.
pub fn rebuild_entity_hnsw(
    index: &Arc<RwLock<EntityHnswIndex>>,
    stores: &dyn TenantStores,
    dispatcher: &dyn Dispatcher,
) -> Result<usize, String> {
    rebuild_entity_hnsw_rows(index, stores, dispatcher).map(|(indexed, _)| indexed)
}

fn rebuild_entity_hnsw_rows(
    index: &Arc<RwLock<EntityHnswIndex>>,
    stores: &dyn TenantStores,
    dispatcher: &dyn Dispatcher,
) -> Result<(usize, usize), String> {
    let (entities, _) = entity_rows(stores).map_err(|e| format!("entity HNSW rebuild: {e}"))?;

    if entities.is_empty() {
        // Publish an empty index so a rebuild after every entity was
        // forgotten converges to empty rather than leaving stale nodes.
        index
            .write()
            .rebuild(Vec::<(EntityId, [f32; VECTOR_DIM])>::new())
            .map_err(|e| format!("entity HNSW rebuild: {e:?}"))?;
        debug!("no entities to rebuild; entity HNSW is empty");
        return Ok((0, 0));
    }

    let count = entities.len();
    let mut pairs: Vec<(EntityId, [f32; VECTOR_DIM])> = Vec::with_capacity(count);
    let mut from_stored = 0usize;
    let mut from_reembed = 0usize;
    let mut embed_failures = 0usize;
    let mut unnamed = 0usize;
    for (id, name, stored) in entities {
        if let Some(v) = stored {
            pairs.push((id, v));
            from_stored += 1;
        } else if name.is_empty() {
            // No readable mention: the row is unnamed. The vector lane has
            // nothing to index it by, so it is left out and counted — the
            // resolver's other tiers still reach it by id and by citation.
            unnamed += 1;
        } else {
            match block_on(dispatcher.embed(&name)) {
                Ok(v) => {
                    pairs.push((id, v));
                    from_reembed += 1;
                }
                Err(_) => embed_failures += 1,
            }
        }
    }
    let report = index
        .write()
        .rebuild(pairs)
        .map_err(|e| format!("entity HNSW rebuild: {e:?}"))?;
    debug!(
        rebuilt = count,
        inserted = report.inserted,
        from_stored,
        from_reembed,
        embed_failures,
        unnamed,
        "entity HNSW rebuilt from metadata"
    );
    Ok((report.inserted, count))
}

/// Save the derived entity index when it matches authoritative rows.
pub fn save_derived_snapshots(
    dir: &std::path::Path,
    shard_uuid: [u8; 16],
    taken_at_lsn: u64,
    stores: &dyn TenantStores,
    derived: &DerivedIndexes,
) {
    match entity_currency(stores) {
        Ok(Some((digest, keys))) => {
            let guard = derived.entity.read();
            if guard.live_keys() == keys {
                match guard.save_snapshot(
                    dir,
                    ENTITY_SNAPSHOT_BASENAME,
                    taken_at_lsn,
                    shard_uuid,
                    &digest,
                ) {
                    Ok(true) => debug!(
                        index = ENTITY_SNAPSHOT_BASENAME,
                        nodes = guard.len(),
                        "derived HNSW snapshot saved"
                    ),
                    Ok(false) => {}
                    Err(e) => {
                        warn!(index = ENTITY_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot save failed")
                    }
                }
            } else {
                debug!(index = ENTITY_SNAPSHOT_BASENAME, "derived HNSW snapshot skipped: in-memory index drifted from authoritative rows");
            }
        }
        Ok(None) => debug!(
            index = ENTITY_SNAPSHOT_BASENAME,
            "derived HNSW snapshot skipped: authoritative rows are not eligible"
        ),
        Err(e) => {
            debug!(index = ENTITY_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot skipped: currency proof failed")
        }
    }
}

/// Serve a current entity snapshot when authoritative rows prove it current;
/// otherwise rebuild from those rows. The return value is the number of
/// indexed entities, whether loaded or rebuilt.
pub fn load_or_rebuild_entity_hnsw(
    index: &Arc<RwLock<EntityHnswIndex>>,
    stores: &dyn TenantStores,
    dispatcher: &dyn Dispatcher,
    shard_uuid: [u8; 16],
    snapshot_dir: Option<&std::path::Path>,
) -> Result<usize, String> {
    let rebuild = |reason: &dyn std::fmt::Display| {
        let (indexed, rows) = rebuild_entity_hnsw_rows(index, stores, dispatcher)?;
        super::ShardBootSummary::log_index_recovery("entity HNSW", rows as u64, reason);
        Ok(indexed)
    };
    let Some(dir) = snapshot_dir else {
        return rebuild(&"snapshot unavailable");
    };
    let (digest, keys) = match entity_currency(stores) {
        Ok(Some(proof)) => proof,
        Ok(None) => return rebuild(&"could not prove snapshot current"),
        Err(reason) => return rebuild(&reason),
    };
    let (loaded, taken_at_lsn) = match EntityHnswIndex::load_snapshot(
        dir,
        ENTITY_SNAPSHOT_BASENAME,
        shard_uuid,
        brain_index::entity_hnsw::EntityHnswParams::default(),
        &digest,
    ) {
        Ok(value) => value,
        Err(reason) => return rebuild(&reason),
    };
    if loaded.live_keys() != keys {
        return rebuild(&"snapshot live keys drifted");
    }
    let count = loaded.len();
    *index.write() = loaded;
    debug!(loaded = count, taken_at_lsn, snap_dir = %dir.display(), "entity HNSW: loaded snapshot");
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, SessionId};
    use brain_index::entity_hnsw::EntityHnswParams;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::MetadataDb;
    use brain_metadata::{InMemorySpaceKeys, MentionWrite, RowScope};
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// A distinct near-orthogonal unit vector per `axis` so cosine
    /// search can pick out an individual seeded item.
    fn onehot(axis: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0f32; VECTOR_DIM];
        v[axis % VECTOR_DIM] = 1.0;
        v
    }

    struct StubDispatcher;
    impl Dispatcher for StubDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok(onehot(0)) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![onehot(0); texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// A store with fixture key sources attached.
    ///
    /// An entity's name lives on a mention sealed under the writing subject's
    /// data key, so a store with no key source writes no entity and renders no
    /// name. The fixture pair is a test fixture and not a key source: the
    /// material is held in process, so a destruction here proves nothing. What
    /// it buys these tests is a FIXED tag key, which a random one would not —
    /// a tag computed in one transaction has to match one computed in the next.
    fn open_db() -> (TempDir, SharedMetadataDb) {
        let dir = TempDir::new().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .expect("open")
            .with_entity_keys(Arc::new(fixture_entity_keys()))
            .with_space_keys(Arc::new(InMemorySpaceKeys::new()))
            // The aid cache is a sibling file the production opener attaches
            // (`NamespaceStores::get`), and the aid rebuilds read it, so a
            // fixture without one would make every aid assertion here read an
            // empty cache and pass for the wrong reason.
            .with_aids(Arc::new(
                brain_metadata::AidsCache::open(
                    dir.path().join(brain_metadata::AIDS_CACHE_FILE),
                )
                .expect("aids.cache"),
            ));
        (dir, Arc::new(db))
    }

    /// A second keyed store, so a test can prove a rebuild covers more than
    /// one namespace. Two stores stand in for two `ns/<id>/` directories; the
    /// rebuild reads the set it is handed, and `NamespaceSweep` is what turns
    /// the directories into that set in production.
    fn open_two_dbs() -> (TempDir, TempDir, TenantSet) {
        let (a_dir, a) = open_db();
        let (b_dir, b) = open_db();
        (a_dir, b_dir, TenantSet(vec![a, b]))
    }

    /// An explicit store set, for the tests that seed two namespaces.
    struct TenantSet(Vec<SharedMetadataDb>);
    impl TenantStores for TenantSet {
        fn visit(
            &self,
            visit: &mut dyn FnMut(brain_core::NamespaceId, &SharedMetadataDb) -> Result<(), String>,
        ) -> Result<Swept, String> {
            for (index, store) in self.0.iter().enumerate() {
                visit(brain_core::NamespaceId::from(index as u32 + 1), store)?;
            }
            Ok(Swept::default())
        }
    }

    /// The fixture space's keys from the source `open_db` attached, for a
    /// call that takes them directly.
    fn keys(db: &MetadataDb) -> brain_metadata::SpaceEntityKeys {
        db.entity_keys(scope())
            .expect("the fixture store has key sources")
    }

    /// One mention of `spelling`, by the fixture subject.
    fn mention(spelling: &str, memory: u128) -> MentionWrite {
        MentionWrite::named(
            FIXTURE_SUBJECT,
            SessionId::NONE,
            MemoryId::from_raw(memory),
            NOW,
            spelling,
        )
    }

    /// Create one entity named `spelling`, returning its id.
    fn put_entity(
        wtxn: &redb::WriteTransaction,
        db: &MetadataDb,
        spelling: &str,
        memory: u128,
    ) -> EntityId {
        let id = EntityId::new();
        let [person, ..] = brain_metadata::test_support::fixture_entity_types(
            wtxn,
            brain_core::NamespaceId::SYSTEM.raw(),
        );
        brain_metadata::entity_put(
            wtxn,
            &*keys(db),
            scope(),
            id,
            person,
            &mention(spelling, memory),
        )
        .unwrap();
        id
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn seed_entities(db: &MetadataDb, n: usize) -> Vec<EntityId> {
        let wtxn = db.write_txn().unwrap();
        let mut ids = Vec::new();
        for i in 0..n {
            let id = put_entity(&wtxn, db, &format!("Person {i}"), i as u128 + 1);
            ids.push(id);
            brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(i + 1)).unwrap();
        }
        wtxn.commit().unwrap();
        ids
    }

    fn seed_one_entity(db: &MetadataDb, label: &str, vector: usize) -> EntityId {
        let wtxn = db.write_txn().unwrap();
        let id = put_entity(&wtxn, db, label, vector as u128 + 100);
        brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(vector)).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn empty_derived() -> DerivedIndexes {
        DerivedIndexes::empty()
    }

    fn save_all(db: &SharedMetadataDb, dir: &std::path::Path, derived: &DerivedIndexes) {
        save_derived_snapshots(dir, [7; 16], 42, db, derived);
    }

    fn entity_index() -> Arc<RwLock<EntityHnswIndex>> {
        Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default()).unwrap(),
        ))
    }

    fn prepared_entity_snapshot() -> (TempDir, SharedMetadataDb, DerivedIndexes, Vec<EntityId>) {
        let (dbdir, db) = open_db();
        let ids = seed_entities(&db, 3);
        let derived = empty_derived();
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher).unwrap();
        (dbdir, db, derived, ids)
    }

    fn assert_entity_matches(index: &Arc<RwLock<EntityHnswIndex>>, n: usize) {
        assert_eq!(index.read().len(), n);
        assert_eq!(index.read().live_keys().len(), n);
    }

    // ----- entity HNSW ---------------------------------------------------

    #[test]
    fn entity_currency_is_none_when_a_live_entity_has_no_vector() {
        let (_dir, db) = open_db();
        let wtxn = db.write_txn().unwrap();
        for i in 0..2u8 {
            let id = put_entity(&wtxn, &db, &format!("Person {i}"), u128::from(i) + 1);
            if i == 0 {
                brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(1)).unwrap();
            }
        }
        wtxn.commit().unwrap();
        assert_eq!(entity_currency(&db).unwrap(), None);
    }

    #[test]
    fn entity_currency_tracks_the_rows() {
        let (_dir, db) = open_db();
        let mut ids = Vec::new();
        let wtxn = db.write_txn().unwrap();
        for i in 0..2u8 {
            let id = put_entity(&wtxn, &db, &format!("Person {i}"), u128::from(i) + 1);
            ids.push(id);
            brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(i as usize + 1))
                .unwrap();
        }
        wtxn.commit().unwrap();
        let first = entity_currency(&db).unwrap().unwrap();
        ids.sort_by_key(|id| id.to_bytes());
        assert_eq!(
            first.1,
            ids.iter().map(|id| id.to_bytes()).collect::<Vec<_>>()
        );
        let wtxn = db.write_txn().unwrap();
        let id = put_entity(&wtxn, &db, "Person 2", 3);
        brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(3)).unwrap();
        wtxn.commit().unwrap();
        let second = entity_currency(&db).unwrap().unwrap();
        assert_ne!(first.0, second.0);
    }

    #[test]
    fn entity_snapshot_round_trips_through_a_bundle_directory() {
        let (_dbdir, db, derived, ids) = prepared_entity_snapshot();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(bundle.path().join("entity_hnsw.brain").exists());
        let fresh = entity_index();
        assert_eq!(
            load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], Some(bundle.path()))
                .unwrap(),
            3
        );
        assert_entity_matches(&fresh, 3);
        assert_eq!(fresh.read().search(&onehot(2), 1).unwrap()[0].0, ids[1]);
        for suffix in ["brain", "hnsw.graph", "hnsw.data"] {
            std::fs::remove_file(bundle.path().join(format!("entity_hnsw.{suffix}"))).unwrap();
        }
        assert_eq!(
            load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], Some(bundle.path()))
                .unwrap(),
            3
        );
        assert_entity_matches(&fresh, 3);
    }

    #[test]
    fn a_stale_entity_snapshot_is_refused_and_the_index_is_rebuilt() {
        let (_dbdir, db, derived, _ids) = prepared_entity_snapshot();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        let new_id = seed_one_entity(&db, "Fourth", 4);
        let fresh = entity_index();
        assert_eq!(
            load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], Some(bundle.path()))
                .unwrap(),
            4
        );
        assert_entity_matches(&fresh, 4);
        assert_eq!(fresh.read().search(&onehot(4), 1).unwrap()[0].0, new_id);
    }

    #[test]
    fn boot_rebuild_with_rows_warns_with_the_snapshot_reason() {
        let (_dbdir, db, _derived, _ids) = prepared_entity_snapshot();
        let events = crate::logging::capture_json(|| {
            let count =
                load_or_rebuild_entity_hnsw(&entity_index(), &db, &StubDispatcher, [7; 16], None)
                    .expect("rebuild succeeds");
            assert_eq!(count, 3);
        });
        let event = events
            .iter()
            .find(|event| event["fields"]["message"] == "index recovery applied")
            .expect("rebuild emits its outcome");
        assert_eq!(event["level"], "WARN");
        assert_eq!(event["fields"]["index"], "entity HNSW");
        assert_eq!(event["fields"]["rows"], 3);
        assert_eq!(event["fields"]["reason"], "snapshot unavailable");
    }

    #[test]
    fn a_missing_bundle_rebuilds_the_entity_index() {
        let (_dbdir, db, _derived, _ids) = prepared_entity_snapshot();
        for dir in [None, Some(TempDir::new().unwrap())] {
            let fresh = entity_index();
            let path = dir.as_ref().map(|d| d.path());
            assert_eq!(
                load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], path).unwrap(),
                3
            );
            assert_entity_matches(&fresh, 3);
        }
    }

    #[test]
    fn a_corrupt_entity_snapshot_is_refused_and_the_index_is_rebuilt() {
        let (_dbdir, db, derived, _ids) = prepared_entity_snapshot();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        let p = bundle.path().join("entity_hnsw.brain");
        let mut b = std::fs::read(&p).unwrap();
        b[0] ^= 1;
        std::fs::write(p, b).unwrap();
        let fresh = entity_index();
        load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], Some(bundle.path()))
            .unwrap();
        assert_entity_matches(&fresh, 3);
    }

    #[test]
    fn a_half_written_entity_snapshot_is_refused_and_the_index_is_rebuilt() {
        let (_dbdir, db, derived, _ids) = prepared_entity_snapshot();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        std::fs::remove_file(bundle.path().join("entity_hnsw.brain")).unwrap();
        let fresh = entity_index();
        load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, [7; 16], Some(bundle.path()))
            .unwrap();
        assert_entity_matches(&fresh, 3);
    }

    #[test]
    fn an_entity_index_that_drifted_from_redb_is_not_snapshotted() {
        let (_dbdir, db, derived, _ids) = prepared_entity_snapshot();
        seed_one_entity(&db, "Fourth", 4);
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(!bundle.path().join("entity_hnsw.brain").exists());
    }

    /// An entity with no readable mention is **unnamed**, and the rebuild
    /// acts on that rather than on a blank name.
    ///
    /// `entity_iter_all_live_with_vectors` flattens "unnamed" to the empty
    /// string, so the distinction has to be recovered here — and it matters:
    /// embedding `""` would put a point in the resolver's index that every
    /// cue is equally near, which is worse than having no point at all. This
    /// is the shape §9a phase 1 leaves behind once a subject's data key is
    /// destroyed and none of its mentions opens.
    #[test]
    fn a_row_with_no_readable_mention_is_left_unnamed_rather_than_embedded_as_the_empty_string() {
        use brain_metadata::tables::entity_mention::{InMemoryEntityKeys, KEY_LEN};

        /// Records every text it was asked to embed, so the assertion is
        /// about what the rebuild *did*, not about what it returned.
        struct RecordingDispatcher {
            seen: std::sync::Mutex<Vec<String>>,
        }
        impl Dispatcher for RecordingDispatcher {
            fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
                self.seen.lock().unwrap().push(text.to_string());
                Box::pin(async move { Ok(onehot(0)) })
            }
            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                for t in texts {
                    self.seen.lock().unwrap().push((*t).to_string());
                }
                Box::pin(async move { Ok(vec![onehot(0); texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }

        let (_dir, db) = open_db();
        // Two named rows, neither with a durable vector, so both would be
        // re-embedded from their rendered name.
        let wtxn = db.write_txn().unwrap();
        put_entity(&wtxn, &db, "Priya Raman", 1);
        put_entity(&wtxn, &db, "Devi Narayan", 2);
        wtxn.commit().unwrap();

        // The same fixed tag key with no subject admitted: the tags still
        // compute, so the rows are still found, and no mention opens — which
        // is exactly what an erased subject leaves behind.
        let mut db = db;
        Arc::get_mut(&mut db)
            .expect("the test holds the only handle")
            .set_entity_keys(Arc::new(InMemoryEntityKeys::new([0x5A; KEY_LEN])));

        let dispatcher = RecordingDispatcher {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let index = entity_index();
        let inserted = rebuild_entity_hnsw(&index, &db, &dispatcher).unwrap();

        let seen = dispatcher.seen.lock().unwrap().clone();
        assert!(
            seen.is_empty(),
            "an unnamed row has no name to embed; the rebuild asked for {seen:?}"
        );
        assert_eq!(
            inserted, 0,
            "and it indexes no point, rather than two points at the empty string"
        );

        // The control: with the writing key source back, the same two rows
        // have names and both are embedded. Without this the assertion above
        // would also pass if the rebuild had simply stopped working.
        Arc::get_mut(&mut db)
            .expect("the test holds the only handle")
            .set_entity_keys(Arc::new(fixture_entity_keys()));
        let dispatcher = RecordingDispatcher {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let index = entity_index();
        assert_eq!(rebuild_entity_hnsw(&index, &db, &dispatcher).unwrap(), 2);
        let mut seen = dispatcher.seen.lock().unwrap().clone();
        seen.sort();
        assert_eq!(
            seen,
            vec!["Devi Narayan".to_string(), "Priya Raman".to_string()]
        );
    }

    /// A store with no key material takes no entity or statement snapshot,
    /// and does not take one over names nothing could read.
    #[test]
    fn a_keyless_store_refuses_the_entity_rebuild_and_snapshots_naming_the_cause() {
        let (_dir, db) = open_db();
        seed_entities(&db, 2);
        let derived = empty_derived();
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher).unwrap();

        let keyless_dir = TempDir::new().unwrap();
        let keyless: SharedMetadataDb =
            Arc::new(MetadataDb::open(keyless_dir.path().join("meta.redb")).unwrap());
        let err = rebuild_entity_hnsw(&derived.entity, &keyless, &StubDispatcher)
            .expect_err("a rebuild over unreadable names is refused");
        assert!(
            err.contains("no entity key source"),
            "the refusal names the cause rather than reporting an empty index: {err}"
        );

        // The snapshot path is infallible by design — these are caches over
        // rows already captured — so the evidence is that it wrote nothing.
        let bundle = TempDir::new().unwrap();
        save_derived_snapshots(bundle.path(), [7; 16], 42, &keyless, &derived);
        assert!(!bundle.path().join("entity_hnsw.brain").exists());
        assert!(!bundle.path().join("statement_hnsw.brain").exists());
    }

    #[test]
    fn an_entity_index_is_not_snapshotted_while_an_entity_has_no_vector() {
        let (_dbdir, db) = open_db();
        let wtxn = db.write_txn().unwrap();
        for i in 0..2u8 {
            let id = put_entity(&wtxn, &db, &format!("P{i}"), u128::from(i) + 1);
            if i == 0 {
                brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(1)).unwrap();
            }
        }
        wtxn.commit().unwrap();
        let derived = empty_derived();
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher).unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(!bundle.path().join("entity_hnsw.brain").exists());
    }

    #[test]
    fn rebuild_entity_hnsw_matches_redb_and_is_searchable() {
        let (_dir, db) = open_db();
        // Seed three live entities, each with a distinct durable vector.
        let mut ids = Vec::new();
        {
            let wtxn = db.write_txn().unwrap();
            for i in 0..3u8 {
                let id = put_entity(&wtxn, &db, &format!("Person {i}"), u128::from(i) + 1);
                brain_metadata::entity::ops::entity_vector_put(&wtxn, id, &onehot(i as usize + 1))
                    .unwrap();
                ids.push(id);
            }
            wtxn.commit().unwrap();
        }

        let index = Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default()).unwrap(),
        ));
        let entries = rebuild_entity_hnsw(&index, &db, &StubDispatcher).unwrap();
        assert_eq!(entries, 3, "report entries match redb rows");
        assert_eq!(index.read().len(), 3);

        // The rebuilt index answers a search for a seeded entity.
        let hits = index.read().search(&onehot(2), 1).unwrap();
        assert_eq!(hits[0].0, ids[1], "search returns the seeded entity");

        // Idempotent: a second rebuild converges to the same count.
        let again = rebuild_entity_hnsw(&index, &db, &StubDispatcher).unwrap();
        assert_eq!(again, 3);
        assert_eq!(index.read().len(), 3);
    }

    /// Boot recovery rebuilds from the PER-NAMESPACE stores.
    ///
    /// This is the restart path: `NamespaceSweep::complete` is what boot hands
    /// the rebuild, so this test exercises the same resolution boot does. The
    /// assertion is on the rows — the two tenant entities are in the index and
    /// the shard store's decoy is not — because "an index exists" is exactly
    /// what was true while the entity HNSW came up empty after every restart.
    /// The resolver keeps the default capacity of one open namespace store,
    /// so the sweep covers both tenants only by visiting them one at a time.
    #[test]
    fn a_boot_rebuild_indexes_tenant_namespace_rows_and_never_the_shard_store() {
        use brain_planner::executor::context::FixtureKeySources;

        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(root.path()).metadata_db())
                .expect("open")
                .with_entity_keys(Arc::new(fixture_entity_keys()))
                .with_space_keys(Arc::new(InMemorySpaceKeys::new())),
        );
        let resolver = NamespaceStores::new(shard_store.clone(), root.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        // Two tenants under two names. Key material is addressed by the name,
        // and a namespace with no registry row opens keyless and refuses every
        // entity write.
        let (tenant_a, tenant_b) = {
            let wtxn = shard_store.write_txn().expect("registry txn");
            let a = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant-a", 1)
                .expect("intern tenant-a");
            let b = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant-b", 1)
                .expect("intern tenant-b");
            wtxn.commit().expect("registry commit");
            (a, b)
        };
        assert_ne!(tenant_a, tenant_b, "two tenants hold two namespaces");
        let a = {
            let ns_a = resolver.get(tenant_a).expect("tenant-a's store opens");
            seed_one_entity(&ns_a, "Tenant A", 1)
        };
        let b = {
            let ns_b = resolver.get(tenant_b).expect("tenant-b's store opens");
            seed_one_entity(&ns_b, "Tenant B", 2)
        };
        // The shard store holds the namespace registry and no tenant row, so
        // an index carrying this row was built from the wrong file.
        let decoy = seed_one_entity(&shard_store, "Shard Store Decoy", 3);

        let stores = NamespaceSweep::complete(&resolver, root.path()).expect("sweep");
        let index = entity_index();
        let inserted = rebuild_entity_hnsw(&index, &stores, &StubDispatcher).unwrap();

        assert_eq!(inserted, 2, "both tenants' entities, and nothing else");
        let live = index.read().live_keys();
        assert!(
            live.contains(&a.to_bytes()),
            "tenant-a's entity is in the rebuilt index"
        );
        assert!(
            live.contains(&b.to_bytes()),
            "tenant-b's entity is in the rebuilt index"
        );
        assert!(
            !live.contains(&decoy.to_bytes()),
            "a row in the shard store is not rebuild input",
        );
    }

    fn seed_sweep_tenants<const N: usize>(
        root: &std::path::Path,
        names: [&str; N],
    ) -> (NamespaceStores, [(brain_core::NamespaceId, EntityId); N]) {
        use brain_planner::executor::context::FixtureKeySources;

        let shard_store =
            Arc::new(MetadataDb::open(brain_storage::ShardPaths::at(root).metadata_db()).unwrap());
        let resolver = NamespaceStores::new(shard_store.clone(), root.to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        let txn = shard_store.write_txn().unwrap();
        let namespaces = names
            .map(|name| brain_metadata::namespace::namespace_intern_or_get(&txn, name, 1).unwrap());
        txn.commit().unwrap();
        let tenants = std::array::from_fn(|i| {
            let store = resolver.get(namespaces[i]).unwrap();
            (namespaces[i], seed_one_entity(&store, names[i], i + 1))
        });
        (resolver, tenants)
    }

    #[test]
    fn a_sweep_visits_more_namespaces_than_the_store_capacity_one_at_a_time() {
        use brain_metadata::{db::StoreAdmission, MetadataDbError};

        let root = TempDir::new().unwrap();
        let (resolver, tenants) =
            seed_sweep_tenants(root.path(), ["tenant-a", "tenant-b", "tenant-c"]);
        let held = resolver.get(tenants[0].0).unwrap();
        assert!(matches!(
            resolver.get(tenants[1].0),
            Err(MetadataDbError::Admission(StoreAdmission::Saturated { capacity }))
                if capacity.get() == 1
        ));
        drop(held);

        let sweep = NamespaceSweep::complete(&resolver, root.path()).unwrap();
        let index = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&index, &sweep, &StubDispatcher).unwrap(),
            3
        );
        let keys = index.read().live_keys();
        assert_eq!(keys.len(), 3);
        for (_, entity) in tenants {
            assert!(keys.contains(&entity.to_bytes()));
        }
    }

    #[test]
    fn a_sweep_that_cannot_admit_a_namespace_refuses_naming_it() {
        let root = TempDir::new().unwrap();
        let (resolver, [(first, _), (second, _)]) =
            seed_sweep_tenants(root.path(), ["tenant-a", "tenant-b"]);
        let sweep = NamespaceSweep::complete(&resolver, root.path()).unwrap();
        let index = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&index, &sweep, &StubDispatcher).unwrap(),
            2
        );
        let before = index.read().live_keys();
        let held = resolver.get(second).unwrap();

        let sweep = NamespaceSweep::complete(&resolver, root.path()).unwrap();
        let error = rebuild_entity_hnsw(&index, &sweep, &StubDispatcher)
            .expect_err("a sweep cannot publish an incomplete index");
        assert!(
            error.contains(&format!("namespace {}'s store", first.raw())),
            "{error}"
        );
        assert!(error.contains("saturated"), "{error}");
        assert_eq!(index.read().live_keys(), before);
        drop(held);
    }

    /// A rebuild over two namespaces keeps BOTH, for every index kind.
    ///
    /// Each publish replaces the index rather than adding to it, so a rebuild
    /// that published per namespace kept only the one published last. One
    /// namespace proves nothing about that, which is why both are asserted.
    #[test]
    fn an_entity_rebuild_across_two_namespaces_keeps_both() {
        let (_a_dir, _b_dir, stores) = open_two_dbs();
        let (a, b) = (stores.0[0].clone(), stores.0[1].clone());

        let entity_a = seed_one_entity(&a, "Tenant A", 1);
        let entity_b = seed_one_entity(&b, "Tenant B", 2);

        let entity = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&entity, &stores, &StubDispatcher).unwrap(),
            2
        );
        let live = entity.read().live_keys();
        assert!(live.contains(&entity_a.to_bytes()) && live.contains(&entity_b.to_bytes()));
    }

    /// A currency proof spans every namespace too, so adding a row in the
    /// SECOND namespace moves the digest. Without this a snapshot taken when
    /// one namespace was current would be served after another changed.
    #[test]
    fn a_currency_proof_moves_when_any_namespace_changes() {
        let (_a_dir, _b_dir, stores) = open_two_dbs();
        let (a, b) = (stores.0[0].clone(), stores.0[1].clone());
        seed_one_entity(&a, "Tenant A", 1);
        let first = entity_currency(&stores).unwrap().unwrap();
        seed_one_entity(&b, "Tenant B", 2);
        let second = entity_currency(&stores).unwrap().unwrap();
        assert_ne!(first.0, second.0, "the digest covers every namespace");
        assert_eq!(second.1.len(), 2);
        assert!(second.1.windows(2).all(|w| w[0] <= w[1]), "keys are sorted");
    }

    /// The gather is order-independent: the digest is the same whichever order
    /// the namespace stores are visited in. `sweep_targets()` reads a directory
    /// and a directory has no promised order, so a digest that depended on it
    /// would refuse its own snapshot on the next boot.
    #[test]
    fn a_currency_proof_does_not_depend_on_the_order_the_stores_are_visited() {
        let (_a_dir, _b_dir, stores) = open_two_dbs();
        seed_one_entity(&stores.0[0], "Tenant A", 1);
        seed_one_entity(&stores.0[1], "Tenant B", 2);
        let forward = entity_currency(&stores).unwrap().unwrap();
        let reversed = TenantSet(vec![stores.0[1].clone(), stores.0[0].clone()]);
        assert_eq!(forward.0, entity_currency(&reversed).unwrap().unwrap().0);
    }

    /// A namespace whose store will not open REFUSES the sweep rather than
    /// yielding the others.
    ///
    /// A background sweep may skip a namespace, because a missed pass costs a
    /// pass. A rebuild may not: it replaces the live index, so a set missing
    /// one tenant publishes that tenant's rows as absent.
    #[test]
    fn a_namespace_store_that_will_not_open_refuses_the_sweep_naming_it() {
        use brain_core::NamespaceId;
        use brain_planner::executor::context::FixtureKeySources;

        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(root.path()).metadata_db())
                .expect("open"),
        );
        let resolver = NamespaceStores::new(shard_store, root.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        resolver
            .get(NamespaceId::from(1))
            .expect("namespace 1 opens");
        // Namespace 7's store path is a DIRECTORY, so redb cannot open it.
        let unopenable = resolver
            .namespace_paths(NamespaceId::from(7))
            .expect("namespace address")
            .metadata_db();
        std::fs::create_dir_all(&unopenable).unwrap();

        let sweep = NamespaceSweep::complete(&resolver, root.path()).expect("the catalog reads");
        let err = TenantStores::visit(&sweep, &mut |_, _| Ok(()))
            .expect_err("an unopenable namespace store refuses the sweep");
        assert!(
            err.contains("namespace 7"),
            "the refusal names the namespace: {err}"
        );
    }

    /// A catalog that vanishes over namespace directories refuses the sweep.
    ///
    /// Reading it as "no namespaces" would publish empty indexes over tenants
    /// whose rows are still on disk and report the rebuild a success.
    #[test]
    fn a_missing_catalog_over_namespace_directories_refuses_the_sweep() {
        use brain_core::NamespaceId;
        use brain_planner::executor::context::FixtureKeySources;

        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(root.path()).metadata_db())
                .expect("open"),
        );
        let resolver = NamespaceStores::new(shard_store, root.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        resolver.get(NamespaceId::from(1)).expect("namespace opens");
        std::fs::remove_file(brain_storage::ShardPaths::at(root.path()).namespace_catalog())
            .expect("the catalog was written");

        let err = NamespaceSweep::complete(&resolver, root.path())
            .expect_err("a missing catalog over namespace directories must refuse");
        assert!(err.contains("namespaces.catalog"), "{err}");
    }

    /// A shard with no `ns/` directory has provisioned no namespace, and an
    /// index over no rows is empty rather than unknown.
    #[test]
    fn a_shard_with_no_namespace_directory_sweeps_to_an_empty_set() {
        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb =
            Arc::new(MetadataDb::open(root.path().join("metadata.redb")).expect("open"));
        let resolver = NamespaceStores::new(shard_store, root.path().to_path_buf());
        let stores = NamespaceSweep::complete(&resolver, root.path()).expect("sweep");
        assert!(stores.namespaces().is_empty());
        let index = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&index, &stores, &StubDispatcher).unwrap(),
            0
        );
    }

    #[test]
    fn rebuild_entity_hnsw_empty_converges_to_empty() {
        let (_dir, db) = open_db();
        let index = Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default()).unwrap(),
        ));
        let entries = rebuild_entity_hnsw(&index, &db, &StubDispatcher).unwrap();
        assert_eq!(entries, 0);
        assert_eq!(index.read().len(), 0);
    }
}
