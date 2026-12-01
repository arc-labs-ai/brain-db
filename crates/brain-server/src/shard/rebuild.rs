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

use brain_core::{EntityId, ShardId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::entity_hnsw::EntityHnswIndex;
use brain_index::hype_hnsw::HypeHnswIndex;
use brain_index::statement_hnsw::{StatementHnswIndex, StatementHnswParams};
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use futures_lite::future::block_on;
use parking_lot::RwLock;
use redb::ReadableTable;
use tracing::{debug, error, info, warn};

/// Basenames for the four derived-index snapshot triples. All four triples
/// share a checkpoint bundle with the memory graph's snapshot.
pub(crate) const ENTITY_SNAPSHOT_BASENAME: &str = "entity_hnsw";
pub(crate) const HYPE_SNAPSHOT_BASENAME: &str = "hype_hnsw";
pub(crate) const STATEMENT_SNAPSHOT_BASENAME: &str = "statement_hnsw";
pub(crate) const STATEMENT_QUESTION_SNAPSHOT_BASENAME: &str = "statement_question_hnsw";

/// The four derived HNSW indexes a shard snapshots beside the memory graph,
/// with the embedding model whose vectors the statement index holds.
#[derive(Clone)]
pub(crate) struct DerivedIndexes {
    pub(crate) entity: Arc<RwLock<EntityHnswIndex>>,
    pub(crate) hype: Arc<RwLock<HypeHnswIndex>>,
    pub(crate) statement: Arc<RwLock<StatementHnswIndex>>,
    pub(crate) statement_question: Arc<RwLock<StatementQuestionHnswIndex>>,
    pub(crate) embedding_model_fp: [u8; 16],
}

impl DerivedIndexes {
    /// Build the four indexes empty so a snapshot-source fixture can be
    /// constructed without a live shard.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            entity: Arc::new(RwLock::new(
                EntityHnswIndex::new(brain_index::entity_hnsw::EntityHnswParams::default_v1())
                    .expect("default entity HNSW parameters"),
            )),
            hype: Arc::new(RwLock::new(
                HypeHnswIndex::new(brain_index::hype_hnsw::hype_default_params())
                    .expect("default HyPE HNSW parameters"),
            )),
            statement: Arc::new(RwLock::new(
                StatementHnswIndex::new(StatementHnswParams::default_v1())
                    .expect("default statement HNSW parameters"),
            )),
            statement_question: Arc::new(RwLock::new(
                StatementQuestionHnswIndex::new(
                    brain_index::statement_question_hnsw::statement_question_default_params(),
                )
                .expect("default statement question HNSW parameters"),
            )),
            embedding_model_fp: [0; 16],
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
///
/// The production implementor is [`NamespaceSweep`], which is the only way to
/// obtain one outside tests — a bare store handle does not implement this
/// trait in a non-test build, so the shard store cannot reach a rebuild by
/// being passed where a tenant store belongs.
pub(crate) trait TenantStores {
    /// The stores to read, in a stable order.
    fn tenant_stores(&self) -> &[SharedMetadataDb];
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
#[derive(Debug)]
pub(crate) struct NamespaceSweep {
    namespaces: Vec<brain_core::NamespaceId>,
    stores: Vec<SharedMetadataDb>,
}

impl NamespaceSweep {
    /// Open the store for every namespace directory the shard holds, in
    /// ascending namespace order.
    ///
    /// The shard's `namespaces.catalog` is what names those directories: each
    /// is named by an address, and the interned id is not recoverable from
    /// that name. A rebuild that cannot read the catalog cannot prove it
    /// covered every namespace, so it refuses rather than publishing an index
    /// that reports a tenant's rows as absent.
    pub(crate) fn complete(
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
        let mut namespaces = Vec::with_capacity(ids.len());
        let mut stores_opened = Vec::with_capacity(ids.len());
        for id in ids {
            let namespace = brain_core::NamespaceId::from(id);
            let store = stores.get(namespace).map_err(|error| {
                format!(
                    "namespace {id}'s store will not open: {error}; refusing to publish a \
                     derived index that would report its rows as absent"
                )
            })?;
            namespaces.push(namespace);
            stores_opened.push(store);
        }
        Ok(Self {
            namespaces,
            stores: stores_opened,
        })
    }

    /// Each namespace with the store its rows live in, in ascending namespace
    /// order.
    ///
    /// A per-namespace derived index — either lexical index — is addressed by
    /// namespace, so a caller rebuilding one needs the id as well as the
    /// store. A shard-wide index does not, which is what
    /// [`TenantStores::tenant_stores`] still answers.
    pub(crate) fn pairs(
        &self,
    ) -> impl Iterator<Item = (brain_core::NamespaceId, &SharedMetadataDb)> {
        self.namespaces.iter().copied().zip(self.stores.iter())
    }
}

impl TenantStores for NamespaceSweep {
    fn tenant_stores(&self) -> &[SharedMetadataDb] {
        &self.stores
    }
}

/// A single store standing in for the sweep, for tests that seed one namespace.
///
/// Test-only: in a non-test build no `SharedMetadataDb` implements
/// [`TenantStores`], so no bare store handle — the shard store included —
/// satisfies a rebuild's store argument.
#[cfg(test)]
impl TenantStores for SharedMetadataDb {
    fn tenant_stores(&self) -> &[SharedMetadataDb] {
        std::slice::from_ref(self)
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

/// One gathered HyPE question vector, with the key the digest absorbs it under.
type HypeRow = ([u8; 16], brain_core::MemoryId, [f32; VECTOR_DIM]);

/// One gathered statement-question vector, with its digest key.
type StatementQuestionRow = (
    [u8; 17],
    brain_core::StatementId,
    brain_core::Slot,
    [f32; VECTOR_DIM],
);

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
fn entity_rows(stores: &dyn TenantStores) -> Result<Vec<EntityRow>, String> {
    let mut rows = Vec::new();
    for store in stores.tenant_stores() {
        let entity_keys = store
            .entity_keys()
            .map_err(|e| format!("no entity key source for {}: {e}", store.path().display()))?;
        let rtxn = store
            .read_txn()
            .map_err(|e| format!("read_txn failed for {}: {e}", store.path().display()))?;
        rows.extend(
            brain_metadata::entity::ops::entity_iter_all_live_with_vectors(&rtxn, entity_keys)
                .map_err(|e| {
                    format!("metadata scan failed for {}: {e:?}", store.path().display())
                })?,
        );
    }
    rows.sort_by_key(|(id, _, _)| id.to_bytes());
    Ok(rows)
}

/// Digest every live entity and its durable vector across every namespace,
/// returning the same sorted entity keys the digest absorbed. The digest and
/// key list come from one gather, so a save and a later load agree exactly, and
/// the sorted keys can be compared with an index's `live_keys()`. Returns
/// `None` when any live entity lacks a durable vector: the index is then
/// ineligible because rebuilding it would re-embed that entity's canonical
/// name, which a snapshot cannot prove it reproduced.
pub(crate) fn entity_currency(stores: &dyn TenantStores) -> Currency<[u8; 16]> {
    let rows = entity_rows(stores).map_err(|e| format!("entity currency: {e}"))?;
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

/// Every HyPE question vector in every namespace's `aids.cache` WHOSE MEMORY
/// IS STILL THERE, sorted by key.
///
/// A store with no aid cache reads as empty, which is the state a namespace
/// that has derived no question — or whose cache was dropped — is in. That is
/// the one error this gather swallows, and it is swallowed per store rather
/// than for the set.
///
/// **The liveness filter is load-bearing, not hygiene.** The aid cache is a
/// separate file from the row store (§2), so the row store's own retirement
/// paths cannot delete an aid inside their own transaction: a FORGET, a
/// reclamation or a crash between the two commits can leave an aid whose
/// memory is gone. Inserting it would make the rebuilt pool a probe target for
/// a memory that no longer exists. Read-time filtering catches the same case
/// for a live index; this is the half that keeps a REBUILT one honest, and
/// between them they are the whole cover for the deletes that moved out of the
/// row store.
fn hype_rows(stores: &dyn TenantStores) -> Result<Vec<HypeRow>, String> {
    let mut rows = Vec::new();
    for store in stores.tenant_stores() {
        let Some(aids) = store.aids() else {
            continue;
        };
        let aid_rtxn = match aids.read_txn() {
            Ok(rtxn) => rtxn,
            Err(error) => {
                // Skipping one namespace publishes its aids as ABSENT with
                // success, which is the shape §13a names as the thing not to
                // do — and it is named here rather than hidden. It is
                // acceptable for this lane and only this lane: §4a's aids are
                // never authoritative and cannot raise recall below the
                // brute-force tier, so a namespace with a cold pool is
                // worse-ORDERED and not less complete. The sibling sweep over
                // the row store refuses instead, because there a missing
                // namespace means missing rows.
                tracing::warn!(
                    store = %store.path().display(),
                    %error,
                    "aid cache unreadable in this namespace; its HyPE pool starts cold, so \
                     ranking in it is degraded until the derivation workers refill",
                );
                continue;
            }
        };
        let rtxn = store
            .read_txn()
            .map_err(|e| format!("read_txn failed for {}: {e}", store.path().display()))?;
        let memories = rtxn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .map_err(|e| format!("open memories for {}: {e}", store.path().display()))?;
        match brain_metadata::hype_iter_all_vectors(&aid_rtxn) {
            Ok(points) => {
                let mut stale = 0usize;
                for (id, vector) in points {
                    let live = memories
                        .get(&id.to_be_bytes())
                        .map_err(|e| format!("memories get: {e}"))?
                        .is_some();
                    if live {
                        rows.push((id.to_be_bytes(), id, vector));
                    } else {
                        stale += 1;
                    }
                }
                if stale > 0 {
                    info!(
                        store = %store.path().display(),
                        stale,
                        "dropped HyPE aid rows whose memory is gone rather than rebuilding them \
                         into the pool",
                    );
                }
            }
            Err(e) => info!(
                store = %store.path().display(),
                error = ?e,
                "HyPE pool empty or table absent in this namespace",
            ),
        }
    }
    rows.sort_by_key(|(key, _, _)| *key);
    Ok(rows)
}

/// Digest every durable HyPE question vector across every namespace and return
/// the same sorted keys the digest absorbed.
pub(crate) fn hype_currency(stores: &dyn TenantStores) -> Currency<[u8; 16]> {
    let rows = hype_rows(stores).map_err(|e| format!("HyPE currency: {e}"))?;
    let mut digest = brain_index::persistence::SourceDigest::new("brain.hype_hnsw");
    let mut keys = Vec::with_capacity(rows.len());
    for (key, _id, vector) in rows {
        digest.absorb_row(&key, &vector_bytes(&vector));
        keys.push(key);
    }
    Ok(Some((digest.finish(), keys)))
}

/// Every statement-question vector in every namespace's `aids.cache` WHOSE
/// STATEMENT IS STILL CURRENT, sorted by `(statement id, slot)`. Same per-store
/// cold-cache rule, and the same load-bearing liveness filter, as
/// [`hype_rows`] — here it also drops a statement that is present but
/// tombstoned or superseded, because such a row is no longer answerable and a
/// probe slot spent on it is a probe slot taken from a claim that is.
#[allow(clippy::type_complexity)]
fn statement_rows_question(stores: &dyn TenantStores) -> Result<Vec<StatementQuestionRow>, String> {
    let mut rows = Vec::new();
    for store in stores.tenant_stores() {
        let Some(aids) = store.aids() else {
            continue;
        };
        let aid_rtxn = match aids.read_txn() {
            Ok(rtxn) => rtxn,
            Err(error) => {
                // Same scope note as `hype_rows`: a cold aid lane in one
                // namespace is degraded ordering, not a missing tenant.
                tracing::warn!(
                    store = %store.path().display(),
                    %error,
                    "aid cache unreadable in this namespace; its question bridge starts cold, \
                     so ranking in it is degraded until the embed worker refills",
                );
                continue;
            }
        };
        let rtxn = store
            .read_txn()
            .map_err(|e| format!("read_txn failed for {}: {e}", store.path().display()))?;
        match brain_metadata::statement_question_iter_all(&aid_rtxn) {
            Ok(points) => {
                let mut stale = 0usize;
                for (id, slot, vector) in points {
                    let current = brain_metadata::statement_get(&rtxn, id)
                        .map_err(|e| format!("statement_get: {e}"))?
                        .is_some_and(|row| !row.tombstoned && row.superseded_by.is_none());
                    if !current {
                        stale += 1;
                        continue;
                    }
                    let mut key = [0u8; 17];
                    key[..16].copy_from_slice(&id.to_bytes());
                    key[16] = slot.as_u8();
                    rows.push((key, id, slot, vector));
                }
                if stale > 0 {
                    info!(
                        store = %store.path().display(),
                        stale,
                        "dropped question-bridge aid rows whose statement is gone or no longer \
                         current rather than rebuilding them into the bridge",
                    );
                }
            }
            Err(e) => info!(
                store = %store.path().display(),
                error = ?e,
                "statement question-bridge empty or table absent in this namespace",
            ),
        }
    }
    rows.sort_by_key(|(key, _, _, _)| *key);
    Ok(rows)
}

/// Digest every durable statement-question vector across every namespace and
/// return the same sorted keys the digest absorbed.
pub(crate) fn statement_question_currency(stores: &dyn TenantStores) -> Currency<[u8; 17]> {
    let rows =
        statement_rows_question(stores).map_err(|e| format!("statement question currency: {e}"))?;
    let mut digest = brain_index::persistence::SourceDigest::new("brain.statement_question_hnsw");
    let mut keys = Vec::with_capacity(rows.len());
    for (key, _id, _slot, vector) in rows {
        digest.absorb_row(&key, &vector_bytes(&vector));
        keys.push(key);
    }
    Ok(Some((digest.finish(), keys)))
}

/// Digest the embedding model and, per live statement, the exact text the embed
/// worker renders for it, so a change that does not change any statement's
/// embed input leaves the snapshot current. A statement that is not current or
/// does not render contributes an absent marker, so moving in or out of the
/// embeddable set refuses the snapshot. The digest and returned sorted
/// statement keys come from the same iteration, so a save and a later load
/// agree exactly, and the keys can be compared with an index's `live_keys()`.
/// Returns `None` when any namespace's embed queue is non-empty because the
/// worker still has statements to embed and the index is known incomplete.
///
/// A store's entity key source renders the names: the embed text names the
/// statement's subject and object entities, and those names live on mentions
/// sealed under the writing subject's data key. A store with none refuses the
/// proof for the set rather than digesting a namespace's statements as
/// unrenderable.
pub(crate) fn statement_currency(
    stores: &dyn TenantStores,
    embedding_model_fp: [u8; 16],
) -> Currency<[u8; 16]> {
    let mut rows: Vec<([u8; 16], Vec<u8>)> = Vec::new();
    for store in stores.tenant_stores() {
        let entity_keys = store.entity_keys().map_err(|e| {
            format!(
                "statement currency: no entity key source for {}: {e}",
                store.path().display()
            )
        })?;
        let rtxn = store.read_txn().map_err(|e| {
            format!(
                "statement currency: read_txn failed for {}: {e}",
                store.path().display()
            )
        })?;
        if brain_metadata::statement::statement_embed_queue_len(&rtxn)
            .map_err(|e| format!("statement embed queue scan failed: {e:?}"))?
            != 0
        {
            return Ok(None);
        }
        let table = rtxn
            .open_table(brain_metadata::tables::statement::STATEMENTS_TABLE)
            .map_err(|e| format!("statement table open failed: {e:?}"))?;
        for row in table
            .iter()
            .map_err(|e| format!("statement table scan failed: {e:?}"))?
        {
            let (key, value) = row.map_err(|e| format!("statement row read failed: {e:?}"))?;
            let key = key.value();
            let value = value.value();
            if value.is_tombstoned() {
                continue;
            }
            let statement = brain_metadata::tables::statement::statement_from_metadata(&value);
            // A statement contributes a vector only while it is current and renders; any
            // other row contributes the absent marker, so a statement that stops being
            // embeddable still moves the digest.
            let payload = match statement {
                Some(statement) if statement.superseded_by.is_none() => {
                    match brain_metadata::render_embed_text(&rtxn, entity_keys, &statement) {
                        Ok(text) => {
                            let mut payload = Vec::with_capacity(text.len() + 1);
                            payload.push(1u8);
                            payload.extend_from_slice(text.as_bytes());
                            payload
                        }
                        Err(_) => vec![0u8],
                    }
                }
                _ => vec![0u8],
            };
            rows.push((key, payload));
        }
    }
    rows.sort_by_key(|row| row.0);
    let mut digest = brain_index::persistence::SourceDigest::new("brain.statement_hnsw");
    digest.absorb_field(&embedding_model_fp);
    let mut keys = Vec::with_capacity(rows.len());
    for (key, payload) in rows {
        digest.absorb_row(&key, &payload);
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
/// redb and atomically swapped, the shard is reopened, and the retriever's
/// cached readers + the indexer writers are live-swapped onto the rebuilt
/// indexes — without a read ever observing a partial or stale-mixed index
/// (invariant #7). Tantivy is also rebuilt from authoritative redb at boot
/// when a directory is missing or stale (see `tantivy_recovery`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildTarget {
    /// The memory HNSW (semantic recall). Rebuilt from the redb-backed
    /// vector snapshot via `SharedHnsw::flush_with_rebuild`.
    MemoryHnsw,
    /// The entity HNSW (resolver tier-3 embedding tie-break). Rebuilt
    /// from `ENTITIES_TABLE`, preferring the durable per-entity vector
    /// and re-embedding the canonical name only as a fallback.
    EntityHnsw,
    /// The HyPE pool (hypothetical-question embeddings). Rebuilt from
    /// the durable `hype_question_vectors` rows.
    HypeHnsw,
    /// The per-statement question-bridge pool. Rebuilt from the durable
    /// `statement_question_vectors` rows.
    StatementQuestionHnsw,
    /// Rebuild every HNSW target above, in turn. The report aggregates
    /// the per-target entry counts (sum) and the total elapsed time.
    /// Excludes the tantivy targets, which have their own live dance
    /// (`Shard::do_rebuild_tantivy`); request them explicitly.
    All,
    /// Every namespace's memory-text lexical index. Rebuilt live from
    /// authoritative redb via the shard's per-namespace quiesce → rebuild →
    /// reopen → resume dance (`Shard::do_rebuild_tantivy`), which
    /// reconstructs both of a namespace's lexical indexes before moving to
    /// the next namespace.
    TantivyMemory,
    /// Every namespace's statement-text lexical index. Rebuilt alongside
    /// [`TantivyMemory`](Self::TantivyMemory) by the same dance.
    TantivyStatement,
}

impl RebuildTarget {
    /// Parse the `?index=` admin query value. Returns `None` for an
    /// unknown target so the route can answer `400`.
    pub(crate) fn from_query(s: &str) -> Option<Self> {
        match s {
            "memory_hnsw" | "memory" | "ann" => Some(Self::MemoryHnsw),
            "entity_hnsw" | "entity" => Some(Self::EntityHnsw),
            "hype_hnsw" | "hype" => Some(Self::HypeHnsw),
            "statement_question_hnsw" | "statement_question" | "question_bridge" => {
                Some(Self::StatementQuestionHnsw)
            }
            "all" => Some(Self::All),
            "tantivy_memory" | "memory_text" | "lexical_memory" => Some(Self::TantivyMemory),
            "tantivy_statement" | "statement_text" | "lexical_statement" => {
                Some(Self::TantivyStatement)
            }
            _ => None,
        }
    }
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
pub(crate) fn rebuild_entity_hnsw(
    index: &Arc<RwLock<EntityHnswIndex>>,
    stores: &dyn TenantStores,
    dispatcher: &dyn Dispatcher,
    shard_id: ShardId,
) -> Result<usize, String> {
    let entities = entity_rows(stores).map_err(|e| format!("entity HNSW rebuild: {e}"))?;

    if entities.is_empty() {
        // Publish an empty index so a rebuild after every entity was
        // forgotten converges to empty rather than leaving stale nodes.
        index
            .write()
            .rebuild(Vec::<(EntityId, [f32; VECTOR_DIM])>::new())
            .map_err(|e| format!("entity HNSW rebuild: {e:?}"))?;
        info!(shard_id, "no entities to rebuild; entity HNSW is empty");
        return Ok(0);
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
    info!(
        shard_id,
        rebuilt = count,
        inserted = report.inserted,
        from_stored,
        from_reembed,
        embed_failures,
        unnamed,
        "entity HNSW rebuilt from metadata"
    );
    Ok(report.inserted)
}

/// Rebuild the HyPE pool from the durable `hype_question_vectors` rows in
/// every namespace, publishing **once** over the gathered set.
///
/// The vectors are the source of truth (no re-embed fallback); a
/// missing/empty table just means that namespace holds no questions.
pub(crate) fn rebuild_hype_hnsw(
    index: &Arc<RwLock<HypeHnswIndex>>,
    stores: &dyn TenantStores,
    shard_id: ShardId,
) -> Result<usize, String> {
    let points: Vec<brain_metadata::HypeRebuildRow> = hype_rows(stores)
        .map_err(|e| format!("HyPE HNSW rebuild: {e}"))?
        .into_iter()
        .map(|(_key, id, vector)| (id, vector))
        .collect();
    let report = index.write().rebuild(points);
    info!(
        shard_id,
        inserted = report.inserted,
        memories = report.memories,
        "HyPE HNSW rebuilt from metadata"
    );
    Ok(report.inserted)
}

/// Rebuild the per-statement question-bridge pool from the durable
/// `statement_question_vectors` rows in every namespace, publishing **once**
/// over the gathered set. Same durable-source model as HyPE.
pub(crate) fn rebuild_statement_question_hnsw(
    index: &Arc<RwLock<StatementQuestionHnswIndex>>,
    stores: &dyn TenantStores,
    shard_id: ShardId,
) -> Result<usize, String> {
    let points: Vec<brain_metadata::StatementQuestionRebuildRow> = statement_rows_question(stores)
        .map_err(|e| format!("statement question-bridge rebuild: {e}"))?
        .into_iter()
        .map(|(_key, id, slot, vector)| (id, slot, vector))
        .collect();
    let report = index.write().rebuild(points);
    info!(
        shard_id,
        inserted = report.inserted,
        statements = report.statements,
        "statement question-bridge rebuilt from metadata"
    );
    Ok(report.inserted)
}

/// Save each derived index only when authoritative rows prove its domain
/// guarantees. The three vector-backed indexes require their live points to
/// equal the authoritative rows. The statement index requires an empty embed
/// queue and requires every indexed statement to be live in redb; it may omit
/// statements that the embed worker cannot render. Snapshots are refused for
/// ineligible or drifted indexes, while a save failure leaves the checkpoint
/// successful because these snapshots are caches over rows already captured.
pub(crate) fn save_derived_snapshots(
    dir: &std::path::Path,
    shard_uuid: [u8; 16],
    taken_at_lsn: u64,
    stores: &dyn TenantStores,
    derived: &DerivedIndexes,
) {
    // A currency proof over entity names needs each store's key source: both
    // the entity digest and the statement digest render names that live on
    // sealed mentions. A store with no key material therefore takes neither
    // snapshot, and the proof refuses naming the cause rather than being saved
    // over names nothing could read.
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
    match hype_currency(stores) {
        Ok(Some((digest, keys))) => {
            let guard = derived.hype.read();
            if guard.live_keys() == keys {
                match guard.save_snapshot(
                    dir,
                    HYPE_SNAPSHOT_BASENAME,
                    taken_at_lsn,
                    shard_uuid,
                    &digest,
                ) {
                    Ok(true) => debug!(
                        index = HYPE_SNAPSHOT_BASENAME,
                        nodes = guard.len(),
                        "derived HNSW snapshot saved"
                    ),
                    Ok(false) => {}
                    Err(e) => {
                        warn!(index = HYPE_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot save failed")
                    }
                }
            } else {
                debug!(index = HYPE_SNAPSHOT_BASENAME, "derived HNSW snapshot skipped: in-memory index drifted from authoritative rows");
            }
        }
        Ok(None) => debug!(
            index = HYPE_SNAPSHOT_BASENAME,
            "derived HNSW snapshot skipped: authoritative rows are not eligible"
        ),
        Err(e) => {
            debug!(index = HYPE_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot skipped: currency proof failed")
        }
    }
    match statement_question_currency(stores) {
        Ok(Some((digest, keys))) => {
            let guard = derived.statement_question.read();
            if guard.live_keys() == keys {
                match guard.save_snapshot(
                    dir,
                    STATEMENT_QUESTION_SNAPSHOT_BASENAME,
                    taken_at_lsn,
                    shard_uuid,
                    &digest,
                ) {
                    Ok(true) => debug!(
                        index = STATEMENT_QUESTION_SNAPSHOT_BASENAME,
                        nodes = guard.len(),
                        "derived HNSW snapshot saved"
                    ),
                    Ok(false) => {}
                    Err(e) => {
                        warn!(index = STATEMENT_QUESTION_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot save failed")
                    }
                }
            } else {
                debug!(index = STATEMENT_QUESTION_SNAPSHOT_BASENAME, "derived HNSW snapshot skipped: in-memory index drifted from authoritative rows");
            }
        }
        Ok(None) => debug!(
            index = STATEMENT_QUESTION_SNAPSHOT_BASENAME,
            "derived HNSW snapshot skipped: authoritative rows are not eligible"
        ),
        Err(e) => {
            debug!(index = STATEMENT_QUESTION_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot skipped: currency proof failed")
        }
    }
    match statement_currency(stores, derived.embedding_model_fp) {
        Ok(Some((digest, keys))) => {
            let guard = derived.statement.read();
            if guard
                .live_keys()
                .iter()
                .all(|key| keys.binary_search(key).is_ok())
            {
                match guard.save_snapshot(
                    dir,
                    STATEMENT_SNAPSHOT_BASENAME,
                    taken_at_lsn,
                    shard_uuid,
                    &digest,
                ) {
                    Ok(true) => debug!(
                        index = STATEMENT_SNAPSHOT_BASENAME,
                        nodes = guard.len(),
                        "derived HNSW snapshot saved"
                    ),
                    Ok(false) => {}
                    Err(e) => {
                        warn!(index = STATEMENT_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot save failed")
                    }
                }
            } else {
                debug!(index = STATEMENT_SNAPSHOT_BASENAME, "derived HNSW snapshot skipped: in-memory index drifted from authoritative rows");
            }
        }
        Ok(None) => debug!(
            index = STATEMENT_SNAPSHOT_BASENAME,
            "derived HNSW snapshot skipped: authoritative rows are not eligible"
        ),
        Err(e) => {
            debug!(index = STATEMENT_SNAPSHOT_BASENAME, error = %e, "derived HNSW snapshot skipped: currency proof failed")
        }
    }
}

/// Serve a current entity snapshot when authoritative rows prove it current;
/// otherwise rebuild from those rows. The return value is the number of
/// indexed entities, whether loaded or rebuilt.
pub(crate) fn load_or_rebuild_entity_hnsw(
    index: &Arc<RwLock<EntityHnswIndex>>,
    stores: &dyn TenantStores,
    dispatcher: &dyn Dispatcher,
    shard_id: ShardId,
    shard_uuid: [u8; 16],
    snapshot_dir: Option<&std::path::Path>,
) -> Result<usize, String> {
    let Some(dir) = snapshot_dir else {
        return rebuild_entity_hnsw(index, stores, dispatcher, shard_id);
    };
    let Some((digest, keys)) = entity_currency(stores)
        .map_err(|e| {
            info!(shard_id, error = %e, "entity HNSW snapshot currency unavailable; rebuilding");
            e
        })
        .ok()
        .flatten()
    else {
        return rebuild_entity_hnsw(index, stores, dispatcher, shard_id);
    };
    let (loaded, taken_at_lsn) = match EntityHnswIndex::load_snapshot(
        dir,
        ENTITY_SNAPSHOT_BASENAME,
        shard_uuid,
        brain_index::entity_hnsw::EntityHnswParams::default_v1(),
        &digest,
    ) {
        Ok(value) => value,
        Err(e) => {
            info!(shard_id, reason = %e, "entity HNSW snapshot refused; rebuilding");
            return rebuild_entity_hnsw(index, stores, dispatcher, shard_id);
        }
    };
    if loaded.live_keys() != keys {
        warn!(
            shard_id,
            "entity HNSW snapshot live keys drifted; rebuilding"
        );
        return rebuild_entity_hnsw(index, stores, dispatcher, shard_id);
    }
    let count = loaded.len();
    *index.write() = loaded;
    info!(shard_id, loaded = count, taken_at_lsn, snap_dir = %dir.display(), "entity HNSW: loaded snapshot");
    Ok(count)
}

/// Serve a current HyPE snapshot when authoritative rows prove it current;
/// otherwise rebuild from those rows. The return value is the number of
/// indexed questions, whether loaded or rebuilt.
pub(crate) fn load_or_rebuild_hype_hnsw(
    index: &Arc<RwLock<HypeHnswIndex>>,
    stores: &dyn TenantStores,
    shard_id: ShardId,
    shard_uuid: [u8; 16],
    snapshot_dir: Option<&std::path::Path>,
) -> Result<usize, String> {
    let Some(dir) = snapshot_dir else {
        return rebuild_hype_hnsw(index, stores, shard_id);
    };
    let Some((digest, keys)) = hype_currency(stores)
        .map_err(|e| {
            info!(shard_id, error = %e, "HyPE snapshot currency unavailable; rebuilding");
            e
        })
        .ok()
        .flatten()
    else {
        return rebuild_hype_hnsw(index, stores, shard_id);
    };
    let (loaded, taken_at_lsn) = match HypeHnswIndex::load_snapshot(
        dir,
        HYPE_SNAPSHOT_BASENAME,
        shard_uuid,
        brain_index::hype_hnsw::hype_default_params(),
        &digest,
    ) {
        Ok(value) => value,
        Err(e) => {
            info!(shard_id, reason = %e, "HyPE HNSW snapshot refused; rebuilding");
            return rebuild_hype_hnsw(index, stores, shard_id);
        }
    };
    if loaded.live_keys() != keys {
        warn!(shard_id, "HyPE HNSW snapshot live keys drifted; rebuilding");
        return rebuild_hype_hnsw(index, stores, shard_id);
    }
    let count = loaded.len();
    *index.write() = loaded;
    info!(shard_id, loaded = count, taken_at_lsn, snap_dir = %dir.display(), "HyPE HNSW: loaded snapshot");
    Ok(count)
}

/// Serve a current statement-question snapshot when authoritative rows prove
/// it current; otherwise rebuild from those rows. The return value is the
/// number of indexed statement-question vectors, whether loaded or rebuilt.
pub(crate) fn load_or_rebuild_statement_question_hnsw(
    index: &Arc<RwLock<StatementQuestionHnswIndex>>,
    stores: &dyn TenantStores,
    shard_id: ShardId,
    shard_uuid: [u8; 16],
    snapshot_dir: Option<&std::path::Path>,
) -> Result<usize, String> {
    let Some(dir) = snapshot_dir else {
        return rebuild_statement_question_hnsw(index, stores, shard_id);
    };
    let Some((digest, keys)) = statement_question_currency(stores)
        .map_err(|e| {
            info!(shard_id, error = %e, "statement question snapshot currency unavailable; rebuilding");
            e
        })
        .ok()
        .flatten()
    else {
        return rebuild_statement_question_hnsw(index, stores, shard_id);
    };
    let (loaded, taken_at_lsn) = match StatementQuestionHnswIndex::load_snapshot(
        dir,
        STATEMENT_QUESTION_SNAPSHOT_BASENAME,
        shard_uuid,
        brain_index::statement_question_hnsw::statement_question_default_params(),
        &digest,
    ) {
        Ok(value) => value,
        Err(e) => {
            info!(shard_id, reason = %e, "statement question HNSW snapshot refused; rebuilding");
            return rebuild_statement_question_hnsw(index, stores, shard_id);
        }
    };
    if loaded.live_keys() != keys {
        warn!(
            shard_id,
            "statement question HNSW snapshot live keys drifted; rebuilding"
        );
        return rebuild_statement_question_hnsw(index, stores, shard_id);
    }
    let count = loaded.len();
    *index.write() = loaded;
    info!(shard_id, loaded = count, taken_at_lsn, snap_dir = %dir.display(), "statement question HNSW: loaded snapshot");
    Ok(count)
}

/// Serve the statement snapshot only when the authoritative rows prove an
/// empty embed queue and every indexed statement live in redb. The snapshot
/// may omit statements the embed worker cannot render, but it never serves a
/// node for a statement outside redb's live set. Returning `true` loads and
/// installs the snapshot; returning `false` leaves the caller to rebuild the
/// statement index from authoritative rows.
pub(crate) fn load_statement_hnsw(
    index: &Arc<RwLock<StatementHnswIndex>>,
    stores: &dyn TenantStores,
    shard_id: ShardId,
    shard_uuid: [u8; 16],
    embedding_model_fp: [u8; 16],
    snapshot_dir: Option<&std::path::Path>,
) -> bool {
    let Some(dir) = snapshot_dir else {
        info!(
            shard_id,
            "statement HNSW snapshot unavailable; embed queue will be seeded"
        );
        return false;
    };
    let proof = statement_currency(stores, embedding_model_fp);
    if let Err(reason) = &proof {
        info!(
            shard_id,
            %reason,
            "statement HNSW snapshot currency unavailable; embed queue will be seeded"
        );
    }
    let Ok(Some((digest, keys))) = proof else {
        info!(
            shard_id,
            "statement HNSW snapshot is not current; embed queue will be seeded"
        );
        return false;
    };
    let (loaded, taken_at_lsn) = match StatementHnswIndex::load_snapshot(
        dir,
        STATEMENT_SNAPSHOT_BASENAME,
        shard_uuid,
        StatementHnswParams::default_v1(),
        &digest,
    ) {
        Ok(value) => value,
        Err(e) => {
            info!(shard_id, reason = %e, "statement HNSW snapshot refused; embed queue will be seeded");
            return false;
        }
    };
    if !loaded
        .live_keys()
        .iter()
        .all(|key| keys.binary_search(key).is_ok())
    {
        warn!(
            shard_id,
            "statement HNSW snapshot live keys drifted; embed queue will be seeded"
        );
        return false;
    }
    let count = loaded.len();
    *index.write() = loaded;
    info!(shard_id, loaded = count, taken_at_lsn, snap_dir = %dir.display(), "statement HNSW: loaded snapshot");
    true
}

/// Seed every namespace's statement embed queue from its live statements, so
/// the embed worker rebuilds the statement vectors no snapshot restored.
///
/// The queue is a table in each per-namespace store, so there is one queue per
/// namespace and seeding the shard store seeds nothing: it holds no statement.
/// A store that cannot be seeded is reported and the rest still are — a
/// namespace left unseeded loses statement semantic search, which is a
/// degradation of that namespace and not of the shard.
pub(crate) fn seed_statement_embed_queues(shard_id: ShardId, stores: &dyn TenantStores) {
    for store in stores.tenant_stores() {
        let path = store.path().display().to_string();
        let wtxn = match store.write_txn() {
            Ok(wtxn) => wtxn,
            Err(e) => {
                error!(shard_id, store = %path, error = ?e, "statement embed queue seed: write_txn failed");
                continue;
            }
        };
        match brain_metadata::statement::statement_embed_queue_seed_all_live(&wtxn) {
            Ok(seeded) => match wtxn.commit() {
                Ok(()) => info!(
                    shard_id,
                    store = %path,
                    seeded,
                    "statement embed queue seeded from live statements on startup"
                ),
                Err(e) => error!(
                    shard_id,
                    store = %path,
                    error = ?e,
                    "statement embed queue seed commit failed"
                ),
            },
            Err(e) => error!(
                shard_id,
                store = %path,
                error = ?e,
                "statement embed queue seed failed; statement semantic search degraded"
            ),
        }
    }
}

/// Boot-path adapter: run a rebuild helper and, on failure, log at
/// ERROR and continue (a degraded index is better than a shard that
/// refuses to start). Keeps the boot call sites terse while the helpers
/// stay `Result`-typed for the on-demand path.
pub(crate) fn log_boot_result(shard_id: ShardId, what: &str, result: Result<usize, String>) {
    if let Err(e) = result {
        error!(shard_id, error = %e, "{what} startup rebuild failed; capability degraded");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{
        EntityType, EvidenceRef, ExtractorId, MemoryId, Polarity, SessionId, Slot, Statement,
        StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason,
        TrustTier, WriterChannel,
    };
    use brain_index::entity_hnsw::EntityHnswParams;
    use brain_index::hype_hnsw::hype_default_params;
    use brain_index::statement_question_hnsw::statement_question_default_params;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::MetadataDb;
    use brain_metadata::{InMemorySpaceKeys, MentionWrite, RowScope};
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;
    const SHARD: ShardId = 0;

    /// The aid cache a store in these tests derives into.
    ///
    /// `open_db` attaches one, because the production opener does: a store
    /// without one has a cold cache and every aid rebuild reads empty.
    fn aids(db: &MetadataDb) -> &brain_metadata::AidsCache {
        db.aids().expect("the fixture store attaches an aid cache")
    }

    /// Write one HyPE aid vector, and the memory row that owns it.
    ///
    /// The row is not decoration: the boot rebuild drops an aid whose memory
    /// is gone rather than inserting it, so an aid seeded without one reads
    /// back as nothing. That filter is the cover for the retirement that moved
    /// out of the row store, and a fixture that bypassed it would hide its
    /// removal.
    fn seed_hype(db: &MetadataDb, memory: MemoryId, index: u8, vector: &[f32; VECTOR_DIM]) {
        put_memory_row(db, memory);
        let wtxn = aids(db).write_txn().unwrap();
        brain_metadata::hype_vector_put(&wtxn, memory, index, vector).unwrap();
        wtxn.commit().unwrap();
    }

    /// Write one question-bridge aid vector, and the current statement row that
    /// owns it. Same reason as [`seed_hype`], plus: the rebuild also drops a
    /// row whose statement is present but tombstoned or superseded.
    fn seed_question(
        db: &MetadataDb,
        statement: StatementId,
        index: u8,
        slot: Slot,
        vector: &[f32; VECTOR_DIM],
    ) {
        put_statement_row(db, statement);
        let wtxn = aids(db).write_txn().unwrap();
        brain_metadata::statement_question_put(&wtxn, statement, index, slot, vector).unwrap();
        wtxn.commit().unwrap();
    }

    /// The memory every statement fixture in this module names as its subject.
    fn subject_memory() -> MemoryId {
        MemoryId::from_raw(9_999)
    }

    /// The subject memory row, written in `scope()`. A statement naming a
    /// subject memory that does not reside in the statement's scope is
    /// refused, so this row exists before any statement fixture.
    fn put_subject_memory_row(db: &MetadataDb) {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        let memory = subject_memory();
        let wtxn = db.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            if t.get(&memory.to_be_bytes()).unwrap().is_none() {
                let row = MemoryMetadata::new_active(
                    memory,
                    brain_core::NamespaceId::SYSTEM,
                    brain_core::SpaceId::from([0xAB; 16]),
                    brain_core::SessionId::DEFAULT,
                    memory.slot(),
                    memory.version(),
                    None,
                    TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0u8; 16],
                    0.5,
                    4,
                    NOW,
                );
                t.insert(&memory.to_be_bytes(), &row).unwrap();
            }
        }
        wtxn.commit().unwrap();
    }

    /// A minimal ACTIVE memory row, enough for the rebuild's liveness filter.
    fn put_memory_row(db: &MetadataDb, memory: MemoryId) {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        let wtxn = db.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            if t.get(&memory.to_be_bytes()).unwrap().is_none() {
                let row = MemoryMetadata::new_active(
                    memory,
                    memory.namespace(),
                    brain_core::SpaceId::from([0u8; 16]),
                    brain_core::SessionId::DEFAULT,
                    memory.slot(),
                    memory.version(),
                    None,
                    TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0u8; 16],
                    0.5,
                    4,
                    NOW,
                );
                t.insert(&memory.to_be_bytes(), &row).unwrap();
            }
        }
        wtxn.commit().unwrap();
    }

    /// A CURRENT statement row, enough for the rebuild's liveness filter: not
    /// tombstoned and superseded by nothing. Created through the real
    /// `statement_create`, so the row is the shape the read path expects
    /// rather than a hand-built stand-in.
    fn put_statement_row(db: &MetadataDb, statement: StatementId) {
        use brain_metadata::tables::statement::STATEMENTS_TABLE;
        {
            let rtxn = db.read_txn().unwrap();
            if rtxn
                .open_table(STATEMENTS_TABLE)
                .unwrap()
                .get(&statement.to_bytes())
                .unwrap()
                .is_some()
            {
                return;
            }
        }
        // A MEMORY subject, not an entity one. `statement_create` checks an
        // Entity subject against the entity index and refuses an unknown one,
        // so an entity-subject fixture would mint an entity per aid and move
        // every entity-index count in this module.
        //
        // A statement's subject memory must reside in the statement's own
        // scope, so the subject row is written there first.
        put_subject_memory_row(db);
        let wtxn = db.write_txn().unwrap();
        let predicate = brain_metadata::predicate_intern(
            &wtxn,
            brain_metadata::DeclScope::base("rebuild_tests"),
            "aid_owner",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        let row = Statement::new_root(
            statement,
            StatementKind::Fact,
            SubjectRef::Memory(subject_memory()),
            predicate,
            StatementObject::Value(StatementValue::Text("aid owner".into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        );
        brain_metadata::statement_create(&wtxn, scope(), SessionId::DEFAULT, &row, NOW).unwrap();
        wtxn.commit().unwrap();
    }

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
        fn tenant_stores(&self) -> &[SharedMetadataDb] {
            &self.0
        }
    }

    /// The key source `open_db` attached, for a call that takes it directly.
    fn keys(db: &MetadataDb) -> &(dyn brain_metadata::EntityKeys + Send + Sync) {
        db.entity_keys().expect("the fixture store has key sources")
    }

    /// One mention of `spelling`, by the fixture subject.
    fn mention(spelling: &str, memory: u128) -> MentionWrite {
        MentionWrite::named(
            FIXTURE_SUBJECT,
            SessionId::DEFAULT,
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
        brain_metadata::entity_put(
            wtxn,
            keys(db),
            scope(),
            id,
            EntityType::PERSON_ID,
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

    fn predicate_and_entity(db: &MetadataDb) -> (EntityId, brain_core::PredicateId) {
        let wtxn = db.write_txn().unwrap();
        let entity = put_entity(&wtxn, db, "Subject", 7);
        brain_metadata::entity::ops::entity_vector_put(&wtxn, entity, &onehot(1)).unwrap();
        let predicate = brain_metadata::predicate_intern(
            &wtxn,
            brain_metadata::DeclScope::base("rebuild_tests"),
            "likes",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        (entity, predicate)
    }

    fn make_statement(
        id: StatementId,
        entity: EntityId,
        predicate: brain_core::PredicateId,
        text: &str,
    ) -> Statement {
        Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(entity),
            predicate,
            StatementObject::Value(StatementValue::Text(text.into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            NOW,
            1,
        )
    }

    fn drain_statement_queue(db: &MetadataDb, ids: &[StatementId]) {
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement::statement_embed_queue_remove_many(&wtxn, ids).unwrap();
        wtxn.commit().unwrap();
    }

    fn empty_derived() -> DerivedIndexes {
        DerivedIndexes::empty()
    }

    fn save_all(db: &SharedMetadataDb, dir: &std::path::Path, derived: &DerivedIndexes) {
        save_derived_snapshots(dir, [7; 16], 42, db, derived);
    }

    fn entity_index() -> Arc<RwLock<EntityHnswIndex>> {
        Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ))
    }

    fn prepared_entity_snapshot() -> (TempDir, SharedMetadataDb, DerivedIndexes, Vec<EntityId>) {
        let (dbdir, db) = open_db();
        let ids = seed_entities(&db, 3);
        let derived = empty_derived();
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher, SHARD).unwrap();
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
    fn hype_currency_counts_every_stored_point() {
        let (_dir, db) = open_db();
        let mids = [MemoryId::from_raw(1), MemoryId::from_raw(2)];
        seed_hype(&db, mids[0], 0, &onehot(1));
        seed_hype(&db, mids[0], 1, &onehot(2));
        seed_hype(&db, mids[1], 0, &onehot(3));
        let first = hype_currency(&db).unwrap().unwrap();
        assert_eq!(first.1.len(), 3);
        assert!(first.1.windows(2).all(|w| w[0] <= w[1]));
        seed_hype(&db, mids[0], 1, &onehot(4));
        let second = hype_currency(&db).unwrap().unwrap();
        assert_ne!(first.0, second.0);
    }

    #[test]
    fn statement_question_currency_tracks_slot_and_vector() {
        let (_dir, db) = open_db();
        let sid = StatementId::new();
        seed_question(&db, sid, 0, Slot::Subject, &onehot(1));
        seed_question(&db, sid, 1, Slot::Object, &onehot(2));
        let first = statement_question_currency(&db).unwrap().unwrap();
        assert_eq!(first.1.len(), 2);
        assert!(first.1.windows(2).all(|w| w[0] <= w[1]));
        seed_question(&db, sid, 1, Slot::Object, &onehot(3));
        assert_ne!(
            first.0,
            statement_question_currency(&db).unwrap().unwrap().0
        );
    }

    #[test]
    fn statement_currency_is_none_while_the_embed_queue_is_not_empty() {
        let (_dir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let sid = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid, entity, predicate, "queued"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(statement_currency(&db, [0; 16]).unwrap(), None);
        drain_statement_queue(&db, &[sid]);
        let proof = statement_currency(&db, [0; 16]).unwrap().unwrap();
        assert!(proof.1.contains(&sid.to_bytes()));
    }

    /// A rename re-spells the name an entity renders by, and the digest has
    /// to move with it or a snapshot would be served for an index whose
    /// statement vectors were embedded from the old spelling.
    ///
    /// The rename is recorded EARLIER than the mention that created the
    /// entity, because a read renders an entity by the **earliest** surviving
    /// mention: a later spelling is an alias and changes no rendered name,
    /// so a later-stamped mention would leave this digest rightly unmoved.
    #[test]
    fn statement_currency_changes_when_an_entitys_rendered_name_changes() {
        let (_dir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let sid = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid, entity, predicate, "x"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &[sid]);
        let first = statement_currency(&db, [0; 16]).unwrap().unwrap().0;
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity_rename(
            &wtxn,
            keys(&db),
            entity,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                MemoryId::from_raw(900),
                NOW - 1,
                "Renamed",
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_ne!(first, statement_currency(&db, [0; 16]).unwrap().unwrap().0);
    }

    #[test]
    fn statement_currency_ignores_a_rename_no_live_statement_references() {
        let (_dir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let bystander = seed_one_entity(&db, "Bystander", 5);
        let sid = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid, entity, predicate, "x"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &[sid]);
        let first = statement_currency(&db, [0; 16]).unwrap().unwrap().0;
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity_rename(
            &wtxn,
            keys(&db),
            bystander,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::DEFAULT,
                MemoryId::from_raw(901),
                NOW - 1,
                "Renamed Bystander",
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(first, statement_currency(&db, [0; 16]).unwrap().unwrap().0);
    }

    #[test]
    fn statement_currency_changes_when_the_embedding_model_changes() {
        let (_dir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let sid = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid, entity, predicate, "x"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &[sid]);
        let a = statement_currency(&db, [1; 16]).unwrap().unwrap().0;
        let b = statement_currency(&db, [2; 16]).unwrap().unwrap().0;
        assert_ne!(a, b);
    }

    #[test]
    fn statement_currency_excludes_a_tombstoned_statement() {
        let (_dir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let ids = [StatementId::new(), StatementId::new()];
        let wtxn = db.write_txn().unwrap();
        for (i, id) in ids.iter().enumerate() {
            brain_metadata::statement_create(
                &wtxn,
                scope(),
                SessionId::DEFAULT,
                &make_statement(*id, entity, predicate, &format!("x{i}")),
                NOW,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &ids);
        let first = statement_currency(&db, [0; 16]).unwrap().unwrap();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_tombstone(&wtxn, ids[0], TombstoneReason::UserRequest, NOW + 1)
            .unwrap();
        wtxn.commit().unwrap();
        let second = statement_currency(&db, [0; 16]).unwrap().unwrap();
        assert_ne!(first.0, second.0);
        assert!(!second.1.contains(&ids[0].to_bytes()));
    }

    #[test]
    fn entity_snapshot_round_trips_through_a_bundle_directory() {
        let (_dbdir, db, derived, ids) = prepared_entity_snapshot();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(bundle.path().join("entity_hnsw.brain").exists());
        let fresh = entity_index();
        assert_eq!(
            load_or_rebuild_entity_hnsw(
                &fresh,
                &db,
                &StubDispatcher,
                SHARD,
                [7; 16],
                Some(bundle.path())
            )
            .unwrap(),
            3
        );
        assert_entity_matches(&fresh, 3);
        assert_eq!(fresh.read().search(&onehot(2), 1).unwrap()[0].0, ids[1]);
        for suffix in ["brain", "hnsw.graph", "hnsw.data"] {
            std::fs::remove_file(bundle.path().join(format!("entity_hnsw.{suffix}"))).unwrap();
        }
        assert_eq!(
            load_or_rebuild_entity_hnsw(
                &fresh,
                &db,
                &StubDispatcher,
                SHARD,
                [7; 16],
                Some(bundle.path())
            )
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
            load_or_rebuild_entity_hnsw(
                &fresh,
                &db,
                &StubDispatcher,
                SHARD,
                [7; 16],
                Some(bundle.path())
            )
            .unwrap(),
            4
        );
        assert_entity_matches(&fresh, 4);
        assert_eq!(fresh.read().search(&onehot(4), 1).unwrap()[0].0, new_id);
    }

    #[test]
    fn a_missing_bundle_rebuilds_the_entity_index() {
        let (_dbdir, db, _derived, _ids) = prepared_entity_snapshot();
        for dir in [None, Some(TempDir::new().unwrap())] {
            let fresh = entity_index();
            let path = dir.as_ref().map(|d| d.path());
            assert_eq!(
                load_or_rebuild_entity_hnsw(&fresh, &db, &StubDispatcher, SHARD, [7; 16], path)
                    .unwrap(),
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
        load_or_rebuild_entity_hnsw(
            &fresh,
            &db,
            &StubDispatcher,
            SHARD,
            [7; 16],
            Some(bundle.path()),
        )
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
        load_or_rebuild_entity_hnsw(
            &fresh,
            &db,
            &StubDispatcher,
            SHARD,
            [7; 16],
            Some(bundle.path()),
        )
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
        let inserted = rebuild_entity_hnsw(&index, &db, &dispatcher, SHARD).unwrap();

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
        assert_eq!(
            rebuild_entity_hnsw(&index, &db, &dispatcher, SHARD).unwrap(),
            2
        );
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
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher, SHARD).unwrap();

        let keyless_dir = TempDir::new().unwrap();
        let keyless: SharedMetadataDb =
            Arc::new(MetadataDb::open(keyless_dir.path().join("meta.redb")).unwrap());
        let err = rebuild_entity_hnsw(&derived.entity, &keyless, &StubDispatcher, SHARD)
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
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher, SHARD).unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(!bundle.path().join("entity_hnsw.brain").exists());
    }

    #[test]
    fn hype_snapshot_round_trips_and_a_stale_one_is_refused() {
        let (_dbdir, db) = open_db();
        let mids = [MemoryId::from_raw(11), MemoryId::from_raw(12)];
        for (i, mid) in mids.iter().enumerate() {
            seed_hype(&db, *mid, 0, &onehot(i + 1));
        }
        let derived = empty_derived();
        rebuild_hype_hnsw(&derived.hype, &db, SHARD).unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        let fresh = Arc::new(RwLock::new(
            HypeHnswIndex::new(hype_default_params()).unwrap(),
        ));
        assert_eq!(
            load_or_rebuild_hype_hnsw(&fresh, &db, SHARD, [7; 16], Some(bundle.path())).unwrap(),
            2
        );
        assert_eq!(fresh.read().search(&onehot(1), 1).unwrap()[0].0, mids[0]);
        seed_hype(&db, MemoryId::from_raw(13), 0, &onehot(3));
        assert_eq!(
            load_or_rebuild_hype_hnsw(&fresh, &db, SHARD, [7; 16], Some(bundle.path())).unwrap(),
            3
        );
        assert_eq!(fresh.read().len(), 3);
    }

    #[test]
    fn statement_question_snapshot_round_trips_and_a_stale_one_is_refused() {
        let (_dbdir, db) = open_db();
        let sid = StatementId::new();
        seed_question(&db, sid, 0, Slot::Subject, &onehot(1));
        let derived = empty_derived();
        rebuild_statement_question_hnsw(&derived.statement_question, &db, SHARD).unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        let fresh = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        assert_eq!(
            load_or_rebuild_statement_question_hnsw(
                &fresh,
                &db,
                SHARD,
                [7; 16],
                Some(bundle.path())
            )
            .unwrap(),
            1
        );
        let hit = fresh.read().search(&onehot(1), 1).unwrap()[0];
        assert_eq!(hit.0, sid);
        assert_eq!(hit.1, Slot::Subject);
        let sid2 = StatementId::new();
        seed_question(&db, sid2, 0, Slot::Object, &onehot(2));
        assert_eq!(
            load_or_rebuild_statement_question_hnsw(
                &fresh,
                &db,
                SHARD,
                [7; 16],
                Some(bundle.path())
            )
            .unwrap(),
            2
        );
    }

    #[test]
    fn statement_snapshot_round_trips_and_a_stale_one_is_refused() {
        let (_dbdir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let ids = [StatementId::new(), StatementId::new()];
        let wtxn = db.write_txn().unwrap();
        for (i, id) in ids.iter().enumerate() {
            brain_metadata::statement_create(
                &wtxn,
                scope(),
                SessionId::DEFAULT,
                &make_statement(*id, entity, predicate, &format!("s{i}")),
                NOW,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &ids);
        let derived = empty_derived();
        {
            let mut ix = derived.statement.write();
            ix.insert(ids[0], &onehot(1)).unwrap();
            ix.insert(ids[1], &onehot(2)).unwrap();
        }
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        let fresh = Arc::new(RwLock::new(
            StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap(),
        ));
        assert!(load_statement_hnsw(
            &fresh,
            &db,
            SHARD,
            [7; 16],
            [0; 16],
            Some(bundle.path())
        ));
        assert_eq!(fresh.read().len(), 2);
        assert_eq!(fresh.read().search(&onehot(1), 1).unwrap()[0].0, ids[0]);
        let sid3 = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid3, entity, predicate, "new"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let empty = Arc::new(RwLock::new(
            StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap(),
        ));
        assert!(!load_statement_hnsw(
            &empty,
            &db,
            SHARD,
            [7; 16],
            [0; 16],
            Some(bundle.path())
        ));
        assert_eq!(empty.read().len(), 0);
    }

    #[test]
    fn a_statement_index_holding_a_tombstoned_statement_is_not_snapshotted() {
        let (_dbdir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let ids = [StatementId::new(), StatementId::new()];
        let wtxn = db.write_txn().unwrap();
        for (i, id) in ids.iter().enumerate() {
            brain_metadata::statement_create(
                &wtxn,
                scope(),
                SessionId::DEFAULT,
                &make_statement(*id, entity, predicate, &format!("s{i}")),
                NOW,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_tombstone(&wtxn, ids[0], TombstoneReason::UserRequest, NOW + 1)
            .unwrap();
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &ids);
        let derived = empty_derived();
        {
            let mut ix = derived.statement.write();
            ix.insert(ids[0], &onehot(1)).unwrap();
            ix.insert(ids[1], &onehot(2)).unwrap();
        }
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(!bundle.path().join("statement_hnsw.brain").exists());
    }

    #[test]
    fn a_statement_index_missing_an_unrenderable_statement_is_still_snapshotted() {
        let (_dbdir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let ids = [StatementId::new(), StatementId::new()];
        let wtxn = db.write_txn().unwrap();
        for (i, id) in ids.iter().enumerate() {
            brain_metadata::statement_create(
                &wtxn,
                scope(),
                SessionId::DEFAULT,
                &make_statement(*id, entity, predicate, &format!("s{i}")),
                NOW,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &ids);
        let derived = empty_derived();
        derived
            .statement
            .write()
            .insert(ids[0], &onehot(1))
            .unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(bundle.path().join("statement_hnsw.brain").exists());

        let fresh = Arc::new(RwLock::new(
            StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap(),
        ));
        assert!(load_statement_hnsw(
            &fresh,
            &db,
            SHARD,
            [7; 16],
            [0; 16],
            Some(bundle.path())
        ));
        assert_eq!(fresh.read().len(), 1);
        assert_eq!(fresh.read().search(&onehot(1), 1).unwrap()[0].0, ids[0]);
    }

    #[test]
    fn a_statement_index_holding_an_unknown_statement_is_not_snapshotted() {
        let (_dbdir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let live_id = StatementId::new();
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(live_id, entity, predicate, "live"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        drain_statement_queue(&db, &[live_id]);
        let derived = empty_derived();
        let unknown_id = StatementId::new();
        {
            let mut ix = derived.statement.write();
            ix.insert(live_id, &onehot(1)).unwrap();
            ix.insert(unknown_id, &onehot(2)).unwrap();
        }
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        assert!(!bundle.path().join("statement_hnsw.brain").exists());
    }

    #[test]
    fn save_derived_snapshots_writes_every_eligible_index_in_one_bundle() {
        let (_dbdir, db) = open_db();
        let (entity, predicate) = predicate_and_entity(&db);
        let sid = StatementId::new();
        seed_hype(&db, MemoryId::from_raw(1), 0, &onehot(1));
        let wtxn = db.write_txn().unwrap();
        brain_metadata::statement_create(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            &make_statement(sid, entity, predicate, "all"),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        // The aid goes in AFTER its statement exists: `seed_question` creates
        // an owner row only when there is none, and the boot rebuild drops an
        // aid whose statement is absent.
        seed_question(&db, sid, 0, Slot::Object, &onehot(2));
        drain_statement_queue(&db, &[sid]);
        let derived = empty_derived();
        rebuild_entity_hnsw(&derived.entity, &db, &StubDispatcher, SHARD).unwrap();
        rebuild_hype_hnsw(&derived.hype, &db, SHARD).unwrap();
        rebuild_statement_question_hnsw(&derived.statement_question, &db, SHARD).unwrap();
        derived.statement.write().insert(sid, &onehot(3)).unwrap();
        let bundle = TempDir::new().unwrap();
        save_all(&db, bundle.path(), &derived);
        for base in [
            ENTITY_SNAPSHOT_BASENAME,
            HYPE_SNAPSHOT_BASENAME,
            STATEMENT_QUESTION_SNAPSHOT_BASENAME,
            STATEMENT_SNAPSHOT_BASENAME,
        ] {
            assert!(
                bundle.path().join(format!("{base}.brain")).exists(),
                "missing snapshot {base}"
            );
            for suffix in ["hnsw.graph", "hnsw.data"] {
                assert!(bundle.path().join(format!("{base}.{suffix}")).exists());
            }
        }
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
            EntityHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ));
        let entries = rebuild_entity_hnsw(&index, &db, &StubDispatcher, SHARD).unwrap();
        assert_eq!(entries, 3, "report entries match redb rows");
        assert_eq!(index.read().len(), 3);

        // The rebuilt index answers a search for a seeded entity.
        let hits = index.read().search(&onehot(2), 1).unwrap();
        assert_eq!(hits[0].0, ids[1], "search returns the seeded entity");

        // Idempotent: a second rebuild converges to the same count.
        let again = rebuild_entity_hnsw(&index, &db, &StubDispatcher, SHARD).unwrap();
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
        let ns_a = resolver.get(tenant_a).expect("tenant-a's store opens");
        let ns_b = resolver.get(tenant_b).expect("tenant-b's store opens");
        let a = seed_one_entity(&ns_a, "Tenant A", 1);
        let b = seed_one_entity(&ns_b, "Tenant B", 2);
        // The shard store holds the namespace registry and no tenant row, so
        // an index carrying this row was built from the wrong file.
        let decoy = seed_one_entity(&shard_store, "Shard Store Decoy", 3);

        let stores = NamespaceSweep::complete(&resolver, root.path()).expect("sweep");
        let index = entity_index();
        let inserted = rebuild_entity_hnsw(&index, &stores, &StubDispatcher, SHARD).unwrap();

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

    /// A rebuild over two namespaces keeps BOTH, for every index kind.
    ///
    /// Each publish replaces the index rather than adding to it, so a rebuild
    /// that published per namespace kept only the one published last. One
    /// namespace proves nothing about that, which is why both are asserted —
    /// and all three kinds are asserted because they shared the shape.
    #[test]
    fn a_rebuild_across_two_namespaces_keeps_both_in_all_three_index_kinds() {
        let (_a_dir, _b_dir, stores) = open_two_dbs();
        let (a, b) = (stores.0[0].clone(), stores.0[1].clone());

        let entity_a = seed_one_entity(&a, "Tenant A", 1);
        let entity_b = seed_one_entity(&b, "Tenant B", 2);

        let (mem_a, mem_b) = (MemoryId::from_raw(11), MemoryId::from_raw(12));
        for (db, mem, axis) in [(&a, mem_a, 1usize), (&b, mem_b, 2)] {
            seed_hype(db, mem, 0, &onehot(axis));
        }

        let (stmt_a, stmt_b) = (StatementId::new(), StatementId::new());
        for (db, stmt, axis) in [(&a, stmt_a, 1usize), (&b, stmt_b, 2)] {
            seed_question(db, stmt, 0, Slot::Subject, &onehot(axis));
        }

        let entity = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&entity, &stores, &StubDispatcher, SHARD).unwrap(),
            2
        );
        let live = entity.read().live_keys();
        assert!(live.contains(&entity_a.to_bytes()) && live.contains(&entity_b.to_bytes()));

        let hype = Arc::new(RwLock::new(
            HypeHnswIndex::new(hype_default_params()).unwrap(),
        ));
        assert_eq!(rebuild_hype_hnsw(&hype, &stores, SHARD).unwrap(), 2);
        assert_eq!(hype.read().search(&onehot(1), 1).unwrap()[0].0, mem_a);
        assert_eq!(hype.read().search(&onehot(2), 1).unwrap()[0].0, mem_b);

        let questions = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        assert_eq!(
            rebuild_statement_question_hnsw(&questions, &stores, SHARD).unwrap(),
            2
        );
        assert_eq!(questions.read().search(&onehot(1), 1).unwrap()[0].0, stmt_a);
        assert_eq!(questions.read().search(&onehot(2), 1).unwrap()[0].0, stmt_b);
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
        let unopenable = brain_storage::NamespacePaths::resolve(root.path(), NamespaceId::from(7))
            .expect("namespace address")
            .metadata_db();
        std::fs::create_dir_all(&unopenable).unwrap();

        let err = NamespaceSweep::complete(&resolver, root.path())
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
        assert!(stores.tenant_stores().is_empty());
        let index = entity_index();
        assert_eq!(
            rebuild_entity_hnsw(&index, &stores, &StubDispatcher, SHARD).unwrap(),
            0
        );
    }

    #[test]
    fn rebuild_entity_hnsw_empty_converges_to_empty() {
        let (_dir, db) = open_db();
        let index = Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ));
        let entries = rebuild_entity_hnsw(&index, &db, &StubDispatcher, SHARD).unwrap();
        assert_eq!(entries, 0);
        assert_eq!(index.read().len(), 0);
    }

    // ----- HyPE HNSW -----------------------------------------------------

    #[test]
    fn rebuild_hype_hnsw_matches_redb_and_is_searchable() {
        let (_dir, db) = open_db();
        let mids: Vec<MemoryId> = (1..=3u128).map(MemoryId::from_raw).collect();
        for (i, mid) in mids.iter().enumerate() {
            seed_hype(&db, *mid, 0, &onehot(i + 1));
        }

        let index = Arc::new(RwLock::new(
            HypeHnswIndex::new(hype_default_params()).unwrap(),
        ));
        let entries = rebuild_hype_hnsw(&index, &db, SHARD).unwrap();
        assert_eq!(entries, 3);
        assert_eq!(index.read().len(), 3);

        let hits = index.read().search(&onehot(1), 1).unwrap();
        assert_eq!(hits[0].0, mids[0]);

        let again = rebuild_hype_hnsw(&index, &db, SHARD).unwrap();
        assert_eq!(again, 3);
        assert_eq!(index.read().len(), 3);
    }

    // ----- statement question-bridge HNSW --------------------------------

    #[test]
    fn rebuild_statement_question_hnsw_matches_redb_and_is_searchable() {
        let (_dir, db) = open_db();
        let sids: Vec<StatementId> = (0..3)
            .map(|i| {
                let mut b = [0u8; 16];
                b[0] = i + 1;
                StatementId::from_bytes(b)
            })
            .collect();
        for (i, sid) in sids.iter().enumerate() {
            seed_question(&db, *sid, 0, Slot::Object, &onehot(i + 1));
        }

        let index = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        let entries = rebuild_statement_question_hnsw(&index, &db, SHARD).unwrap();
        assert_eq!(entries, 3);
        assert_eq!(index.read().len(), 3);

        let hits = index.read().search(&onehot(2), 1).unwrap();
        assert_eq!(hits[0].0, sids[1]);
        assert_eq!(hits[0].1, Slot::Object);

        let again = rebuild_statement_question_hnsw(&index, &db, SHARD).unwrap();
        assert_eq!(again, 3);
    }

    /// The slot-projection probe asks the question bridge for a fixed
    /// SLOT_PROJECTION_PROBE_K = 8 hits and only then discards tombstoned
    /// statements, so a tombstoned statement that stays in the bridge spends
    /// a probe slot a live statement could have used.
    #[test]
    fn tombstoned_statements_free_probe_slots_for_live_ones() {
        // This mirrors SLOT_PROJECTION_PROBE_K in crates/brain-ops/src/handlers/recall.rs.
        const PROBE_K: usize = 8;
        let (_dir, db) = open_db();
        let cue = onehot(0);
        let mut dead_ids = Vec::new();
        let mut live_ids = Vec::new();
        let magnitudes: Vec<f32> = (1..=12).map(|i| i as f32 / 100.0).collect();
        {
            let wtxn = db.write_txn().unwrap();
            let predicate = brain_metadata::predicate_intern(
                &wtxn,
                brain_metadata::DeclScope::base("question_probe_test"),
                "question-probe-predicate",
                Some(StatementKind::Fact),
                2,
                1,
                "",
                false,
                NOW,
            )
            .unwrap();
            for (index, magnitude) in magnitudes.iter().enumerate() {
                let subject = put_entity(
                    &wtxn,
                    &db,
                    &format!("question-probe-{index}"),
                    index as u128 + 500,
                );
                let statement = Statement::new_root(
                    StatementId::new(),
                    StatementKind::Fact,
                    SubjectRef::Entity(subject),
                    predicate,
                    StatementObject::Value(StatementValue::Text(format!("value-{index}"))),
                    Polarity::Affirmed,
                    TrustTier::Asserted,
                    WriterChannel::first_party(1),
                    0.9,
                    EvidenceRef::default(),
                    ExtractorId::from(0),
                    NOW,
                    1,
                );
                brain_metadata::statement_create(
                    &wtxn,
                    scope(),
                    SessionId::DEFAULT,
                    &statement,
                    NOW,
                )
                .unwrap();
                let mut vector = cue;
                vector[1] = *magnitude;
                // The aid vector goes into `aids.cache`, in its own
                // transaction: it is a different file from the row this loop
                // just created.
                let aid_wtxn = aids(&db).write_txn().unwrap();
                brain_metadata::statement_question_put(
                    &aid_wtxn,
                    statement.id,
                    0,
                    Slot::Object,
                    &vector,
                )
                .unwrap();
                aid_wtxn.commit().unwrap();
                if index < 4 {
                    dead_ids.push(statement.id);
                } else {
                    live_ids.push(statement.id);
                }
            }
            wtxn.commit().unwrap();
        }

        let index = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        rebuild_statement_question_hnsw(&index, &db, SHARD).unwrap();
        let premise_hits = index.read().search(&cue, PROBE_K).unwrap();
        for dead_id in &dead_ids {
            assert!(
                premise_hits.iter().any(|hit| hit.0 == *dead_id),
                "premise: the statements about to be tombstoned are the cue's \
                 nearest, so they really do occupy probe slots",
            );
        }

        {
            let wtxn = db.write_txn().unwrap();
            for dead_id in &dead_ids {
                brain_metadata::statement_tombstone(
                    &wtxn,
                    *dead_id,
                    TombstoneReason::UserRequest,
                    NOW + 1,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }
        rebuild_statement_question_hnsw(&index, &db, SHARD).unwrap();
        let hits = index.read().search(&cue, PROBE_K).unwrap();
        assert_eq!(hits.len(), PROBE_K, "the probe window is still full");
        assert!(
            hits.iter().all(|hit| !dead_ids.contains(&hit.0)),
            "a tombstoned statement must not be a probe target",
        );
        for live_id in &live_ids {
            assert!(
                hits.iter().any(|hit| hit.0 == *live_id),
                "every live statement reaches the probe window once the \
                 tombstoned ones release their slots",
            );
        }
        assert_eq!(
            index.read().len(),
            live_ids.len(),
            "the bridge holds points for live statements only",
        );
    }

    // ----- target parsing ------------------------------------------------

    #[test]
    fn rebuild_target_from_query_parses_known_and_rejects_unknown() {
        assert_eq!(
            RebuildTarget::from_query("memory_hnsw"),
            Some(RebuildTarget::MemoryHnsw)
        );
        assert_eq!(
            RebuildTarget::from_query("entity_hnsw"),
            Some(RebuildTarget::EntityHnsw)
        );
        assert_eq!(
            RebuildTarget::from_query("hype_hnsw"),
            Some(RebuildTarget::HypeHnsw)
        );
        assert_eq!(
            RebuildTarget::from_query("statement_question_hnsw"),
            Some(RebuildTarget::StatementQuestionHnsw)
        );
        assert_eq!(RebuildTarget::from_query("all"), Some(RebuildTarget::All));
        assert_eq!(
            RebuildTarget::from_query("tantivy_memory"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            RebuildTarget::from_query("memory_text"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            RebuildTarget::from_query("tantivy_statement"),
            Some(RebuildTarget::TantivyStatement)
        );
        assert_eq!(
            RebuildTarget::from_query("statement_text"),
            Some(RebuildTarget::TantivyStatement)
        );
        // Bare "tantivy" is ambiguous (which lexical index?) → unknown.
        assert_eq!(RebuildTarget::from_query("tantivy"), None);
        assert_eq!(RebuildTarget::from_query(""), None);
    }
}
