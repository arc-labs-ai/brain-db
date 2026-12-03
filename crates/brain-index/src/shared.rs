//! Two-tier lock-free wrapper for the memory HNSW.
//!
//! - An immutable `MainEpoch` swapped via `ArcSwap` holds the
//!   published full-precision graph.
//! - A mutable `PendingBuffer` protected by `RwLock` holds recent
//!   inserts and tombstones that haven't been folded into main yet.
//!
//! Both tiers score with exact cosine similarity: main via the
//! full-precision HNSW graph, pending via brute-force over the
//! buffered vectors. Search merges the two, deduping by `MemoryId`
//! with pending winning on collision (its vector is the latest write).

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use brain_core::MemoryId;
use parking_lot::RwLock;

use crate::hnsw::{HnswError, HnswIndex};
use crate::params::{IndexParams, VECTOR_DIM};

impl SharedHnsw {
    /// Build an empty [`SharedHnsw`] / [`Writer`] pair.
    ///
    /// Errors:
    /// - [`HnswError::InvalidParams`] if `params` doesn't validate.
    pub fn new(params: IndexParams) -> Result<(Self, Writer), HnswError> {
        let idx = HnswIndex::new(params)?;
        Ok(Self::from_index(idx))
    }

    /// Persist the published main to a directory at the given basename.
    /// Writes three files:
    /// `<basename>.hnsw.graph`, `<basename>.hnsw.data`, and
    /// `<basename>.brain` (the wrapper, written **last** so its presence
    /// marks "snapshot complete"). The wrapper carries BLAKE3 hashes of
    /// the two sibling files so cross-file integrity is verifiable from
    /// the wrapper alone.
    ///
    /// `taken_at_lsn` is recorded in the wrapper header so recovery
    /// knows the WAL position to replay past. Pending-buffer state is
    /// **not** included; the convention is that the snapshot worker
    /// runs after a checkpoint, so any pending entry at that point
    /// either landed in the arena (will be replayed on load) or hadn't
    /// reached durable state yet (no WAL record → not visible at all).
    ///
    /// `dir` must already exist (matches `hnsw_rs::Hnsw::file_dump`).
    pub fn save_snapshot(
        &self,
        dir: &std::path::Path,
        basename: &str,
        taken_at_lsn: u64,
        shard_uuid: [u8; 16],
    ) -> Result<(), HnswError> {
        use crate::persistence::{compute_footer, Body, Header};

        // 1. Snapshot the published main. ArcSwap → no writer locking.
        let epoch = self.main.load();
        let idx = &epoch.index;
        let params = idx.params();

        // 2. Empty-main guard: `hnsw_rs::Hnsw::file_dump` errors on an
        //    empty graph. An empty snapshot has no value over the arena-
        //    rebuild fallback (no nodes to load), so skip the write
        //    silently. Recovery's `find_latest_snapshot_dir` won't find a
        //    `<basename>.brain` here and will run the rebuild path.
        if idx.is_empty() {
            return Ok(());
        }

        // 3. Dump the inner graph: hnsw_rs writes
        //    <basename>.hnsw.graph + <basename>.hnsw.data into `dir`.
        let _basename_used = idx.file_dump(dir, basename)?;

        // 4. BLAKE3 each sibling file. Read-once, no streaming — the
        //    largest will be the graph file; load time will repeat the
        //    same hash before trusting the load (see load_snapshot).
        let graph_hash = blake3_file(&dir.join(format!("{basename}.hnsw.graph")))?;
        let data_hash = blake3_file(&dir.join(format!("{basename}.hnsw.data")))?;

        // 5. Build the wrapper. Header.encode → 64 bytes; Body.encode →
        //    variable; Footer = BLAKE3(header || body) truncated.
        let header = Header::new::<{ crate::params::VECTOR_DIM }>(
            shard_uuid,
            taken_at_lsn,
            idx.id_map().len() as u64,
            params,
        );
        let body = Body::encode(
            idx.id_map(),
            idx.id_map().next_id(),
            idx.tombstones(),
            graph_hash,
            data_hash,
        );

        let mut wrapper = Vec::with_capacity(
            crate::persistence::HEADER_LEN + body.bytes.len() + crate::persistence::FOOTER_LEN,
        );
        wrapper.extend_from_slice(&header.encode());
        wrapper.extend_from_slice(&body.bytes);
        let footer = compute_footer(&wrapper);
        wrapper.extend_from_slice(&footer);

        // 6. `.brain` is the snapshot-complete marker. Write last so a
        //    partial directory (only graph + data written before crash)
        //    fails the "load .brain first" probe and the caller cleanly
        //    falls back to arena rebuild.
        std::fs::write(dir.join(format!("{basename}.brain")), &wrapper)?;
        Ok(())
    }

    /// Reload a snapshot triple+wrapper into `(HnswIndex, taken_at_lsn)`.
    /// Verifies the wrapper's magic + version + header CRC + footer
    /// BLAKE3, refuses on a `shard_uuid` mismatch, then verifies each
    /// sibling file's BLAKE3 matches the wrapper body. Any failure
    /// returns a clear error so the caller can fall back to a fresh
    /// rebuild.
    ///
    /// Returns the bare index rather than a wrapped `(Self, Writer)`
    /// so the caller (`spawn_shard`) can `swap()` the loaded index into
    /// an already-constructed `SharedHnsw` without disturbing the
    /// writer it has already wired into the rest of the stack.
    pub fn load_snapshot(
        dir: &std::path::Path,
        basename: &str,
        expected_shard_uuid: [u8; 16],
    ) -> Result<(HnswIndex, u64), HnswError> {
        use crate::persistence::{
            read_brain_file, verify_footer, BodyError, Header, HeaderError, ParsedBody, FOOTER_LEN,
            HEADER_LEN,
        };

        // 1. Wrapper.
        let wrapper_path = dir.join(format!("{basename}.brain"));
        let wrapper = read_brain_file(&wrapper_path)?;
        if !verify_footer(&wrapper) {
            return Err(HnswError::SnapshotCorrupt(
                "wrapper footer BLAKE3 mismatch".into(),
            ));
        }
        if wrapper.len() < HEADER_LEN + FOOTER_LEN {
            return Err(HnswError::SnapshotCorrupt(
                "wrapper smaller than header+footer".into(),
            ));
        }
        let header = Header::parse(&wrapper[..HEADER_LEN]).map_err(|e: HeaderError| {
            HnswError::SnapshotCorrupt(format!("wrapper header: {e:?}"))
        })?;
        if header.shard_uuid != expected_shard_uuid {
            return Err(HnswError::SnapshotCorrupt(format!(
                "shard_uuid mismatch: expected {:?}, got {:?}",
                expected_shard_uuid, header.shard_uuid
            )));
        }
        let body_bytes = &wrapper[HEADER_LEN..wrapper.len() - FOOTER_LEN];
        let body = ParsedBody::parse(body_bytes)
            .map_err(|e: BodyError| HnswError::SnapshotCorrupt(format!("wrapper body: {e:?}")))?;

        // 2. Graph + data sibling-hash verification.
        let graph_path = dir.join(format!("{basename}.hnsw.graph"));
        let data_path = dir.join(format!("{basename}.hnsw.data"));
        let graph_hash = blake3_file(&graph_path)?;
        if graph_hash != body.graph_hash {
            return Err(HnswError::SnapshotCorrupt("graph BLAKE3 mismatch".into()));
        }
        let data_hash = blake3_file(&data_path)?;
        if data_hash != body.data_hash {
            return Err(HnswError::SnapshotCorrupt("data BLAKE3 mismatch".into()));
        }

        // 3. hnsw_rs reload as the full-precision cosine graph.
        //    `load_hnsw` returns `Hnsw<'b, ...>` where `'b` is bounded by
        //    the `HnswIo`'s lifetime. Brain stores the inner Hnsw as
        //    `'static` (the `HnswIndex` contract), so we leak the io. The
        //    leaked struct is small and the leak is bounded by
        //    `O(shard restarts)`, freed at process exit. The graph itself
        //    is owned by `Hnsw` after `load_hnsw` returns, so we're not
        //    leaking the graph bytes — only the small handle.
        let io_ref: &'static mut hnsw_rs::hnswio::HnswIo =
            Box::leak(Box::new(hnsw_rs::hnswio::HnswIo::new(dir, basename)));
        let inner = io_ref
            .load_hnsw::<f32, hnsw_rs::prelude::DistCosine>()
            .map_err(|e| HnswError::SnapshotCorrupt(format!("hnsw_rs load: {e}")))?;

        // 4. Rebuild IdMap + TombstoneBitmap + params.
        let id_map = crate::idmap::IdMap::from_snapshot(body.id_map_entries, body.next_internal_id);
        let tombstones = crate::tombstones::TombstoneBitmap::from_snapshot(
            body.tombstone_words,
            body.tombstone_set_count as usize,
        );
        let params = crate::params::IndexParams::default_v1();

        // 5. Assemble. Caller decides whether to wrap with `from_index`
        //    (standalone usage / tests) or `swap` into an existing
        //    SharedHnsw (recovery in spawn_shard).
        let idx = HnswIndex::from_persisted_parts(params, inner, id_map, tombstones);
        Ok((idx, header.taken_at_lsn))
    }
}

/// Stream BLAKE3 over a file. Used at save+load time to verify
/// cross-file integrity in the snapshot triple.
fn blake3_file(path: &std::path::Path) -> Result<[u8; 32], HnswError> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// An immutable HNSW snapshot for a single published epoch.
struct MainEpoch {
    index: HnswIndex,
    epoch_id: u64,
}

/// Recent inserts and tombstones that haven't yet been folded into
/// the main HNSW. Full-precision vectors live here so pending inserts
/// are visible at exact cosine immediately.
struct PendingBuffer {
    entries: Vec<PendingEntry>,
    tombstoned: HashSet<MemoryId>,
}

impl PendingBuffer {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            tombstoned: HashSet::new(),
        }
    }
}

/// A full-precision vector buffered until the next flush rebuild folds
/// it into the main HNSW. The `vector` field is kept verbatim so
/// pending search uses exact cosine.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingEntry {
    pub memory_id: MemoryId,
    pub vector: [f32; VECTOR_DIM],
    pub tombstoned: bool,
}

/// Report returned by [`SharedHnsw::flush_with_rebuild`].
#[derive(Debug, Clone)]
pub struct FlushReport {
    pub entries_flushed: usize,
    pub new_epoch: u64,
    pub main_len_after: usize,
}

/// Cloneable reader handle for the shared memory index.
#[derive(Clone)]
pub struct SharedHnsw {
    main: Arc<ArcSwap<MainEpoch>>,
    pending: Arc<RwLock<PendingBuffer>>,
}

/// Single-writer handle. Not `Clone` — enforces single-writer-per-shard
/// at the type level.
pub struct Writer {
    /// Kept so the published main outlives the writer regardless of
    /// reader cloning patterns; never read directly.
    _main: Arc<ArcSwap<MainEpoch>>,
    pending: Arc<RwLock<PendingBuffer>>,
}

impl SharedHnsw {
    /// Wrap an existing [`HnswIndex`], returning the reader/writer pair.
    #[must_use]
    pub fn from_index(idx: HnswIndex) -> (Self, Writer) {
        let epoch = Arc::new(MainEpoch {
            index: idx,
            epoch_id: 0,
        });
        let main = Arc::new(ArcSwap::new(epoch));
        let pending = Arc::new(RwLock::new(PendingBuffer::new()));
        let reader = Self {
            main: main.clone(),
            pending: pending.clone(),
        };
        let writer = Writer {
            _main: main,
            pending,
        };
        (reader, writer)
    }

    // ----- Reader methods --------------------------------------------------

    /// Top-`k` nearest neighbours of `query`. Returns
    /// `(MemoryId, cosine_similarity)` pairs sorted descending by
    /// similarity. The main graph scores exact cosine directly; the
    /// pending buffer is brute-forced at exact cosine. Tombstoned
    /// candidates (in either tier) are dropped; `filter` runs as an
    /// extra predicate alongside the always-on tombstone filter.
    #[must_use]
    pub fn search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        if k == 0 {
            return Vec::new();
        }

        // Pending tombstone overlay wins everywhere.
        let pending_tombstones: HashSet<MemoryId> = self.pending.read().tombstoned.clone();

        // 1. Main: exact-cosine top-k from the full-precision graph.
        let epoch = self.main.load();
        let main_hits = epoch.index.search(query, k, ef, |id| {
            !pending_tombstones.contains(&id) && filter(id)
        });

        // 2. Pending: brute-force exact cosine. Tombstoned overlay
        //    already excluded above.
        let pending_hits = self.pending_search(query, k, &filter);

        // 3. Merge + dedupe by MemoryId, prefer pending's score on
        //    collision (latest vector wins). Both tiers are cosine
        //    similarity, so the merge is a plain descending sort.
        merge_dedupe_descending(main_hits, pending_hits, k)
    }

    /// Search with bounded candidate storage and admission calls.
    /// Exact pending scoring still scans the overlay. Admission runs outside
    /// the pending read guard and may return fewer than `k` hits on exhaustion.
    #[must_use]
    pub fn search_scoped<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        if k == 0 {
            return Vec::new();
        }

        let (epoch, pending_tombstones, ceiling, pending_live, candidates) = {
            let pending = self.pending.read();
            let epoch = self.main.load();
            let ceiling = epoch.index.params().ef_search_max;
            let mut candidates = BinaryHeap::with_capacity(ceiling.min(pending.entries.len()));
            let mut pending_live = 0;
            for entry in pending
                .entries
                .iter()
                .filter(|e| !e.tombstoned && !pending.tombstoned.contains(&e.memory_id))
            {
                pending_live += 1;
                let candidate = RankedHit((entry.memory_id, dot(query, &entry.vector)));
                if candidates.len() < ceiling {
                    candidates.push(candidate);
                } else if let Some(mut worst) = candidates.peek_mut() {
                    if candidate < *worst {
                        *worst = candidate;
                    }
                }
            }
            (
                epoch,
                pending.tombstoned.clone(),
                ceiling,
                pending_live,
                candidates,
            )
        };

        let published_admission_checks = Cell::new(0_usize);
        let main_hits = epoch.index.search_scoped(query, k, ef, |id| {
            if pending_tombstones.contains(&id) {
                return false;
            }
            published_admission_checks.set(published_admission_checks.get() + 1);
            filter(id)
        });
        let published_admission_checks = published_admission_checks.get();
        let pending_budget = ceiling.min(
            ceiling
                .saturating_mul(2)
                .saturating_sub(published_admission_checks),
        );
        let pending_window = candidates.len();
        let mut pending_hits = Vec::with_capacity(k.min(pending_window).min(pending_budget));
        let mut pending_admission_checks = 0;
        let ranked = candidates.into_sorted_vec();
        for RankedHit((id, score)) in ranked.into_iter().take(pending_budget) {
            pending_admission_checks += 1;
            if filter(id) {
                pending_hits.push((id, score));
                if pending_hits.len() == k {
                    break;
                }
            }
        }
        if pending_hits.len() < k
            && pending_live > pending_admission_checks
            && pending_admission_checks == pending_budget
        {
            tracing::debug!(
                pending_live,
                pending_window,
                pending_admission_checks,
                published_admission_checks,
                "hnsw scoped search exhausted its pending admission budget"
            );
        }
        merge_dedupe_descending(main_hits, pending_hits, k)
    }

    /// Top-`k` nearest neighbours, excluding tombstoned memories.
    /// Convenience for the common case.
    #[must_use]
    pub fn search_active(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
    ) -> Vec<(MemoryId, f32)> {
        self.search(query, k, ef, |_| true)
    }

    /// Is `memory_id` present (and not tombstoned) in either tier?
    #[must_use]
    pub fn contains(&self, memory_id: MemoryId) -> bool {
        let pending = self.pending.read();
        if pending.tombstoned.contains(&memory_id) {
            return false;
        }
        if pending
            .entries
            .iter()
            .any(|e| e.memory_id == memory_id && !e.tombstoned)
        {
            return true;
        }
        drop(pending);
        let epoch = self.main.load();
        epoch.index.contains(memory_id) && !epoch.index.is_tombstoned(memory_id)
    }

    /// Is `memory_id` tombstoned in either tier?
    #[must_use]
    pub fn is_tombstoned(&self, memory_id: MemoryId) -> bool {
        if self.pending.read().tombstoned.contains(&memory_id) {
            return true;
        }
        self.main.load().index.is_tombstoned(memory_id)
    }

    /// Approximate combined size: published main plus pending entries.
    #[must_use]
    pub fn len(&self) -> usize {
        let pending = self.pending.read();
        let pending_extra = pending.entries.iter().filter(|e| !e.tombstoned).count();
        self.main.load().index.len() + pending_extra
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        let pending = self.pending.read();
        if pending.entries.iter().any(|e| !e.tombstoned) {
            return false;
        }
        drop(pending);
        self.main.load().index.is_empty()
    }

    /// Combined tombstone count: main's bitmap plus pending overlay
    /// entries not already counted in main.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        let epoch = self.main.load();
        let pending = self.pending.read();
        let mut count = epoch.index.tombstone_count();
        for id in &pending.tombstoned {
            if !epoch.index.is_tombstoned(*id) {
                count += 1;
            }
        }
        count
    }

    /// Index params of the published main.
    #[must_use]
    pub fn params(&self) -> IndexParams {
        self.main.load().index.params()
    }

    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.main.load().epoch_id
    }

    /// Recovery-only: insert a `(memory_id, vector)` pair directly
    /// into the pending buffer, bypassing the [`Writer`].
    ///
    /// Used by `spawn_shard`'s snapshot-load → tail-replay path. The
    /// snapshot captures the memory HNSW at `taken_at_lsn`; arena
    /// records whose `encoded_at_lsn > taken_at_lsn` aren't in the
    /// loaded main and must be brought forward so the rebuilt index
    /// reflects every durable write. The writer has already been
    /// moved into `RealWriterHandle` by the time recovery runs in the
    /// current shard layout — exposing a direct pending insert avoids
    /// the alternative of reordering writer construction or holding
    /// two writers. Boot is single-threaded, so this is safe.
    ///
    /// Production write paths must continue to go through
    /// [`Writer::insert`].
    pub fn insert_recovery(&self, memory_id: MemoryId, vector: &[f32; crate::params::VECTOR_DIM]) {
        let mut pending = self.pending.write();
        pending.tombstoned.remove(&memory_id);
        if let Some(slot) = pending
            .entries
            .iter_mut()
            .find(|e| e.memory_id == memory_id)
        {
            slot.vector = *vector;
            slot.tombstoned = false;
        } else {
            pending.entries.push(PendingEntry {
                memory_id,
                vector: *vector,
                tombstoned: false,
            });
        }
    }

    /// Recovery-only: mark `memory_id` tombstoned directly in the
    /// pending overlay, bypassing the [`Writer`].
    ///
    /// The mirror of [`Self::insert_recovery`] for the snapshot-load →
    /// tail-reconciliation path. A snapshot captures the memory HNSW at
    /// `taken_at_lsn`; a `FORGET` that landed *after* the snapshot marks
    /// the memory inactive in redb but leaves the loaded main graph
    /// holding the node active. Without re-applying that delete the node
    /// becomes a ghost — an active top-k slot that diverges from redb
    /// indefinitely (the tombstone-ratio rebuild trigger may never fire
    /// on a freshly-loaded snapshot). Calling this for every memory whose
    /// redb row is inactive/tombstoned as of the recovered tail makes the
    /// HNSW active set converge to the redb active set.
    ///
    /// Boot is single-threaded, so bypassing the writer is safe.
    /// Production tombstone paths must go through
    /// [`Writer::mark_tombstoned`].
    pub fn tombstone_recovery(&self, memory_id: MemoryId) {
        let mut pending = self.pending.write();
        pending.tombstoned.insert(memory_id);
        if let Some(slot) = pending
            .entries
            .iter_mut()
            .find(|e| e.memory_id == memory_id)
        {
            slot.tombstoned = true;
        }
    }

    /// Atomically replace the published main with `new_index` and
    /// clear pending. Used for bootstrap and snapshot-load paths
    /// where main was rebuilt from a source of truth that already
    /// reflects all writes.
    pub fn swap(&self, new_index: HnswIndex) {
        let prev = self.main.load();
        let next = Arc::new(MainEpoch {
            index: new_index,
            epoch_id: prev.epoch_id.wrapping_add(1),
        });
        self.main.store(next);
        let mut pending = self.pending.write();
        pending.entries.clear();
        pending.tombstoned.clear();
    }

    /// Snapshot pending entries, pass them to `build` to produce a new
    /// main, then atomically publish + drain the flushed ids.
    pub fn flush_with_rebuild<F>(&self, build: F) -> Result<FlushReport, HnswError>
    where
        F: FnOnce(&[PendingEntry]) -> Result<HnswIndex, HnswError>,
    {
        let snapshot: Vec<PendingEntry> = self.pending.read().entries.clone();
        let snapshot_count = snapshot.len();

        let new_index = build(&snapshot)?;

        let mut pending = self.pending.write();
        let prev_epoch = self.main.load();
        let new_epoch_id = prev_epoch.epoch_id.wrapping_add(1);
        let main_len_after = new_index.len();
        let new_epoch = Arc::new(MainEpoch {
            index: new_index,
            epoch_id: new_epoch_id,
        });
        self.main.store(new_epoch);

        // Reconcile pending against exactly what was folded into the new
        // main — by *identity*, not by id. The build closure ran with no
        // lock held (snapshot cloned above, write-lock re-acquired here),
        // so a re-insert (updated vector) or a fresh tombstone for an id in
        // the snapshot may have landed during the build. Retaining by id
        // would drop that newer pending entry while the freshly-published
        // main still carries the *old* snapshot vector — losing the update
        // from both tiers. Retaining by identity keeps any entry that no
        // longer byte-matches its folded snapshot version.
        //
        // (Not reachable under today's single-threaded Glommio model — the
        // build is synchronous with no `.await`, so no foreground insert
        // interleaves — but hardened so it stays correct if that changes.)
        use std::collections::HashMap;
        let folded: HashMap<MemoryId, &PendingEntry> =
            snapshot.iter().map(|e| (e.memory_id, e)).collect();
        pending.entries.retain(|e| {
            folded
                .get(&e.memory_id)
                .is_none_or(|folded_e| *folded_e != e)
        });
        // Drop only tombstone-overlay ids whose folded snapshot entry was
        // itself tombstoned (build already excluded them from main). A
        // tombstone that arrived after the snapshot for an id folded as
        // active is preserved by the entries retain above.
        let folded_tombstones: HashSet<MemoryId> = snapshot
            .iter()
            .filter(|e| e.tombstoned)
            .map(|e| e.memory_id)
            .collect();
        pending
            .tombstoned
            .retain(|id| !folded_tombstones.contains(id));

        Ok(FlushReport {
            entries_flushed: snapshot_count,
            new_epoch: new_epoch_id,
            main_len_after,
        })
    }

    /// Clone the current pending entries — used by the maintenance
    /// worker's flush prep.
    #[must_use]
    pub fn pending_snapshot(&self) -> Vec<PendingEntry> {
        self.pending.read().entries.clone()
    }

    /// Count of live (non-tombstoned) pending entries.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending
            .read()
            .entries
            .iter()
            .filter(|e| !e.tombstoned)
            .count()
    }

    // ----- Private helpers -------------------------------------------------

    /// Brute-force exact-cosine over the pending buffer. Pending holds
    /// full-precision vectors, so the score matches main's scale.
    fn pending_search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        filter: &F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        let pending = self.pending.read();
        if pending.entries.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(MemoryId, f32)> = pending
            .entries
            .iter()
            .filter(|e| !e.tombstoned && filter(e.memory_id))
            .map(|e| (e.memory_id, dot(query, &e.vector)))
            .collect();
        // Same total order as the merge below: without the id tie-break,
        // `truncate(k)` would keep whichever equal-scoring entries happen to
        // sit earlier in the pending buffer, so the surviving tie members
        // would depend on insert order rather than on index content.
        sort_and_truncate(&mut scored, k);
        scored
    }
}

impl Writer {
    /// Insert a full-precision vector. It lives in pending and reads
    /// at exact cosine until the next flush folds it into main.
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), HnswError> {
        let mut pending = self.pending.write();
        // Re-insert after tombstone resurrects the entry.
        pending.tombstoned.remove(&memory_id);
        if let Some(slot) = pending
            .entries
            .iter_mut()
            .find(|e| e.memory_id == memory_id)
        {
            slot.vector = *vector;
            slot.tombstoned = false;
        } else {
            pending.entries.push(PendingEntry {
                memory_id,
                vector: *vector,
                tombstoned: false,
            });
        }
        Ok(())
    }

    /// Mark a memory tombstoned. Visible immediately via
    /// [`SharedHnsw::is_tombstoned`].
    pub fn mark_tombstoned(&mut self, memory_id: MemoryId) -> Result<(), HnswError> {
        let mut pending = self.pending.write();
        pending.tombstoned.insert(memory_id);
        if let Some(slot) = pending
            .entries
            .iter_mut()
            .find(|e| e.memory_id == memory_id)
        {
            slot.tombstoned = true;
        }
        Ok(())
    }
}

// ===== Helpers =============================================================

/// Dot product of two equal-length `f32` vectors. With L2-normalised
/// inputs (the embedder's outputs) this equals cosine similarity.
fn dot(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..VECTOR_DIM {
        sum += a[i] * b[i];
    }
    sum
}

/// Merge main and pending hit lists, dedupe by `MemoryId` (pending
/// wins on collision), sort descending by similarity, truncate to `k`.
///
/// The ordering is a *total* order: score descending, then `MemoryId`
/// ascending. The id tie-break is load-bearing, not cosmetic. The
/// dedupe runs through a `HashMap`, so `into_iter` hands back an
/// arbitrary order; a score-only comparator leaves equal-scoring
/// entries in that arbitrary relative order, and `truncate(k)` then
/// keeps an arbitrary subset of any tie group straddling the cut. Two
/// identical searches over one unchanged index could disagree. Same
/// convention as `HypeHnswIndex::search_with_ef`.
fn merge_dedupe_descending(
    main: Vec<(MemoryId, f32)>,
    pending: Vec<(MemoryId, f32)>,
    k: usize,
) -> Vec<(MemoryId, f32)> {
    use std::collections::HashMap;
    let mut by_id: HashMap<MemoryId, f32> = HashMap::with_capacity(main.len() + pending.len());
    for (id, score) in main {
        by_id.insert(id, score);
    }
    for (id, score) in pending {
        // Pending overrides main if both present.
        by_id.insert(id, score);
    }
    let mut merged: Vec<(MemoryId, f32)> = by_id.into_iter().collect();
    sort_and_truncate(&mut merged, k);
    merged
}

fn sort_and_truncate(scored: &mut Vec<(MemoryId, f32)>, k: usize) {
    scored.sort_by(compare_hits);
    scored.truncate(k);
}

fn compare_hits(a: &(MemoryId, f32), b: &(MemoryId, f32)) -> Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or_else(|| b.1.total_cmp(&a.1))
        .then_with(|| a.0.raw().cmp(&b.0.raw()))
}

struct RankedHit((MemoryId, f32));

impl Ord for RankedHit {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_hits(&self.0, &other.0)
    }
}

impl PartialOrd for RankedHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RankedHit {}

#[cfg(test)]
mod tests {
    use super::*;

    fn mid(slot: u8) -> MemoryId {
        MemoryId::pack(1, slot as u64, 1)
    }

    fn unit_at_angle(angle_radians: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[0] = angle_radians.cos();
        v[1] = angle_radians.sin();
        v
    }

    fn build_shared() -> (SharedHnsw, Writer) {
        let idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
        SharedHnsw::from_index(idx)
    }

    #[test]
    fn bounded_published_search_limits_sparse_admission() {
        use std::cell::Cell;

        const CEILING: usize = 18;
        const K: usize = 2;
        let query = unit_at_angle(0.0);
        let allowed = mid(5);
        let mut absent_checks = Vec::new();
        for size in [32_u8, 64] {
            let params = IndexParams {
                m: 64,
                ef_search: 10,
                ef_search_max: CEILING,
                ..IndexParams::default_v1()
            };
            let mut index = HnswIndex::with_capacity_hint(params, usize::from(size)).unwrap();
            for slot in 1..=size {
                let angle = match slot {
                    1..=4 => 0.05 * f32::from(slot),
                    5 => 0.3,
                    _ => 0.5 + 0.01 * f32::from(slot),
                };
                index.insert(mid(slot), &unit_at_angle(angle)).unwrap();
            }
            let (reader, _writer) = SharedHnsw::from_index(index);
            let unscoped = reader.search_active(&query, K, None);
            assert_eq!(unscoped.len(), K);
            let stronger = [mid(1), mid(2), mid(3), mid(4)];
            assert!(unscoped.iter().all(|(id, _)| stronger.contains(id)));

            for (k, eligible) in [(K, Some(allowed)), (K, None), (usize::MAX, None)] {
                let checks = Cell::new(0);
                let hits = reader.search_scoped(&query, k, Some(usize::MAX), |id| {
                    checks.set(checks.get() + 1);
                    Some(id) == eligible
                });
                assert!(checks.get() <= 2 * CEILING);
                if let Some(id) = eligible {
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].0, id);
                } else {
                    assert!(hits.is_empty());
                    if k == K {
                        absent_checks.push(checks.get());
                    } else {
                        assert!(checks.get() <= CEILING);
                    }
                }
            }
        }
        assert_eq!(absent_checks, [4 + 8 + CEILING; 2]);
    }

    #[test]
    fn bounded_pending_search_admits_outside_read_guard() {
        const CEILING: usize = 18;
        const K: usize = 2;
        let query = unit_at_angle(0.0);
        let allowed = mid(4);
        let tombstoned = mid(3);
        let params = IndexParams {
            m: 64,
            ef_search: 10,
            ef_search_max: CEILING,
            ..IndexParams::default_v1()
        };
        for size in [32_u8, 64] {
            let (reader, mut writer) = SharedHnsw::new(params).unwrap();
            for slot in (1..=size).rev() {
                let angle = match slot {
                    1..=4 => 0.1 * f32::from(slot),
                    _ => 0.5,
                };
                writer.insert(mid(slot), &unit_at_angle(angle)).unwrap();
            }
            writer.mark_tombstoned(tombstoned).unwrap();

            let unscoped = reader.search_active(&query, K, None);
            assert_eq!(unscoped[0].0, mid(1));
            assert_eq!(unscoped[1].0, mid(2));

            let checks = Cell::new(0);
            let hits = reader.search_scoped(&query, 1, None, |id| {
                assert!(reader.pending.try_write().is_some());
                checks.set(checks.get() + 1);
                id == allowed || id == tombstoned
            });
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, allowed);
            assert_eq!(checks.get(), 3);

            for (k, expected_checks) in [(0, 0), (K, CEILING), (usize::MAX, CEILING)] {
                checks.set(0);
                let hits = reader.search_scoped(&query, k, None, |_| {
                    checks.set(checks.get() + 1);
                    false
                });
                assert!(hits.is_empty());
                assert_eq!(checks.get(), expected_checks);
            }

            let hits = reader.search_scoped(&query, usize::MAX, None, |_| true);
            let expected: Vec<_> = (1..=19).filter(|&slot| slot != 3).map(mid).collect();
            assert_eq!(hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(), expected);
        }

        let mut index = HnswIndex::with_capacity_hint(params, 32).unwrap();
        for slot in 1..=32 {
            index
                .insert(mid(slot), &unit_at_angle(0.01 * f32::from(slot)))
                .unwrap();
        }
        let (reader, mut writer) = SharedHnsw::from_index(index);
        for slot in 33..=64 {
            writer.insert(mid(slot), &unit_at_angle(0.5)).unwrap();
        }
        let published_checks = Cell::new(0);
        let pending_checks = Cell::new(0);
        let hits = reader.search_scoped(&query, K, Some(usize::MAX), |id| {
            assert!(reader.pending.try_write().is_some());
            if id.raw() <= mid(32).raw() {
                assert_eq!(pending_checks.get(), 0);
                published_checks.set(published_checks.get() + 1);
            } else {
                pending_checks.set(pending_checks.get() + 1);
            }
            false
        });
        assert!(hits.is_empty());
        assert_eq!(published_checks.get(), 4 + 8 + CEILING);
        assert_eq!(pending_checks.get(), 6);
        assert_eq!(published_checks.get() + pending_checks.get(), 2 * CEILING);
    }

    #[test]
    fn empty_search_returns_empty() {
        let (reader, _writer) = build_shared();
        let results = reader.search_active(&unit_at_angle(0.0), 5, None);
        assert!(results.is_empty());
    }

    #[test]
    fn pending_insert_visible_to_reader_before_flush() {
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(1), &v).unwrap();
        assert!(reader.contains(mid(1)));
        assert_eq!(reader.pending_len(), 1);

        // Pending hit ranks via exact cosine (1.0 against itself).
        let results = reader.search_active(&v, 1, None);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, mid(1));
        assert!((results[0].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn pending_tombstone_hides_from_reader() {
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(2), &v).unwrap();
        writer.mark_tombstoned(mid(2)).unwrap();
        assert!(!reader.contains(mid(2)));
        assert!(reader.is_tombstoned(mid(2)));

        let results = reader.search_active(&v, 5, None);
        assert!(results.iter().all(|(id, _)| *id != mid(2)));
    }

    #[test]
    fn swap_clears_pending_and_bumps_epoch() {
        let (reader, mut writer) = build_shared();
        writer.insert(mid(1), &unit_at_angle(0.0)).unwrap();
        assert_eq!(reader.pending_len(), 1);
        let before = reader.epoch();

        let replacement = HnswIndex::new(IndexParams::default_v1()).unwrap();
        reader.swap(replacement);

        assert_eq!(reader.epoch(), before.wrapping_add(1));
        assert_eq!(reader.pending_len(), 0);
        // The swapped main is empty; the inserted memory is gone.
        assert!(!reader.contains(mid(1)));
    }

    #[test]
    fn flush_folds_pending_into_main() {
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(1), &v).unwrap();
        writer.insert(mid(2), &v).unwrap();
        assert_eq!(reader.pending_len(), 2);

        let report = reader
            .flush_with_rebuild(|snapshot| {
                let mut new_idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
                for entry in snapshot {
                    if !entry.tombstoned {
                        new_idx.insert(entry.memory_id, &entry.vector).unwrap();
                    }
                }
                Ok(new_idx)
            })
            .unwrap();
        assert_eq!(report.entries_flushed, 2);
        assert_eq!(report.main_len_after, 2);
        assert_eq!(reader.pending_len(), 0);
        assert!(reader.contains(mid(1)));
        assert!(reader.contains(mid(2)));
    }

    #[test]
    fn tombstone_recovery_hides_snapshot_memory() {
        // Simulate a memory folded into the loaded main (an active
        // snapshot node) that a post-snapshot FORGET marked inactive in
        // redb. The recovery reconciliation must re-apply the delete so the
        // node stops surfacing.
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(5), &v).unwrap();
        reader
            .flush_with_rebuild(|snapshot| {
                let mut idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
                for e in snapshot {
                    idx.insert(e.memory_id, &e.vector).unwrap();
                }
                Ok(idx)
            })
            .unwrap();
        assert!(reader.contains(mid(5)), "memory should be active in main");

        reader.tombstone_recovery(mid(5));
        assert!(reader.is_tombstoned(mid(5)));
        assert!(!reader.contains(mid(5)));
        let results = reader.search_active(&v, 5, None);
        assert!(
            results.iter().all(|(id, _)| *id != mid(5)),
            "ghost node still surfaced after recovery tombstone"
        );
    }

    #[test]
    fn flush_preserves_reinsert_during_build_window() {
        // Simulate a re-insert (updated vector) for a snapshot id landing
        // during the lock-free build window. Identity-based retain must keep the
        // newer pending entry rather than dropping it (which would leave the
        // old snapshot vector in main and lose the update from both tiers).
        let (reader, mut writer) = build_shared();
        let v_old = unit_at_angle(0.0);
        writer.insert(mid(1), &v_old).unwrap();
        let v_new = unit_at_angle(1.0);
        let reader2 = reader.clone();

        reader
            .flush_with_rebuild(|snapshot| {
                let mut idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
                for e in snapshot {
                    if !e.tombstoned {
                        idx.insert(e.memory_id, &e.vector).unwrap();
                    }
                }
                // Interleaved re-insert during the build window (no lock held).
                reader2.insert_recovery(mid(1), &v_new);
                Ok(idx)
            })
            .unwrap();

        assert_eq!(
            reader.pending_len(),
            1,
            "updated re-insert must survive the flush reconciliation"
        );
        // Querying the NEW vector must score ~1.0: the pending entry (v_new)
        // wins on collision. If the entry had been dropped, main's v_old
        // would score cos(0,1) ≈ 0.54 instead.
        let results = reader.search_active(&v_new, 1, None);
        assert_eq!(results[0].0, mid(1));
        assert!(
            (results[0].1 - 1.0).abs() < 1e-5,
            "new vector must win, got {}",
            results[0].1
        );
    }

    #[test]
    fn merge_dedupe_prefers_pending_on_collision() {
        let main = vec![(mid(1), 0.5), (mid(2), 0.7)];
        let pending = vec![(mid(1), 0.95), (mid(3), 0.6)];
        let merged = merge_dedupe_descending(main, pending, 5);

        // mid(1) appears once with pending's 0.95, not main's 0.5.
        let m1 = merged.iter().find(|(id, _)| *id == mid(1)).unwrap();
        assert!((m1.1 - 0.95).abs() < 1e-6);
        // Sorted descending.
        for w in merged.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    /// Equal scores must not leave the kept set or its order up to
    /// `HashMap` iteration order. The dedupe round-trips through a
    /// `HashMap`, so without an id tie-break the relative order of a
    /// tie group is whatever `into_iter` yields, and `truncate(k)`
    /// keeps an arbitrary subset of a tie group that straddles `k`.
    /// Rust reseeds each `HashMap`'s hasher, so repeating the call in
    /// one process is enough to expose it.
    #[test]
    fn merge_dedupe_ties_break_on_id_not_hash_order() {
        // One tie group of six, all at the same score, cut at k = 3.
        let main: Vec<(MemoryId, f32)> = (1..=3).map(|i| (mid(i), 0.75)).collect();
        let pending: Vec<(MemoryId, f32)> = (4..=6).map(|i| (mid(i), 0.75)).collect();
        let expected = merge_dedupe_descending(main.clone(), pending.clone(), 3);

        // The total order is score descending, then id ascending.
        assert_eq!(
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![mid(1), mid(2), mid(3)]
        );

        for i in 0..1000 {
            let got = merge_dedupe_descending(main.clone(), pending.clone(), 3);
            assert_eq!(got, expected, "merge order diverged on iteration {i}");
        }
    }

    /// The same guarantee as seen by a caller: identical reads over an
    /// unchanged index return the identical list, ties included. Covers
    /// the whole `search` path (main HNSW + pending brute force + merge),
    /// not just the merge helper.
    #[test]
    fn repeated_search_over_fixed_index_is_byte_identical() {
        // Six memories on one vector, so every hit scores cosine 1.0 and
        // the entire result is one tie group. Three live in main, three in
        // pending, so the tie group straddles the merge as well as `k`.
        let v = unit_at_angle(0.0);
        let mut idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
        for i in 1..=3 {
            idx.insert(mid(i), &v).unwrap();
        }
        let (reader, mut writer) = SharedHnsw::from_index(idx);
        for i in 4..=6 {
            writer.insert(mid(i), &v).unwrap();
        }

        let expected = reader.search_active(&v, 3, None);
        assert_eq!(
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![mid(1), mid(2), mid(3)],
            "a tie must resolve to the lowest ids, ascending"
        );

        for i in 0..1000 {
            let got = reader.search_active(&v, 3, None);
            assert_eq!(got, expected, "search diverged on iteration {i}");
        }
    }

    // ----- Snapshot persistence ------------------------------------------

    fn unit_vec(seed: u64) -> [f32; crate::params::VECTOR_DIM] {
        // Build a deterministic non-zero vector so the HNSW has actual
        // structure to dump. L2-normalise so cosine distances behave.
        use crate::params::VECTOR_DIM;
        let mut v = [0.0_f32; VECTOR_DIM];
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut norm_sq = 0.0_f32;
        for slot in &mut v {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = (((x >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;
            *slot = f;
            norm_sq += f * f;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for slot in &mut v {
            *slot *= inv;
        }
        v
    }

    fn fixture_with_writes(n: usize) -> (SharedHnsw, Writer, Vec<MemoryId>) {
        let (shared, mut writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let id = MemoryId::pack(0, (i + 1) as u64, 1);
            writer.insert(id, &unit_vec(i as u64 + 1)).unwrap();
            ids.push(id);
        }
        // Move pending into main: rebuild yields a freshly-published
        // epoch the snapshot can capture from.
        shared
            .flush_with_rebuild(|pending| {
                let params = shared.params();
                let pairs: Vec<(MemoryId, [f32; crate::params::VECTOR_DIM])> =
                    pending.iter().map(|e| (e.memory_id, e.vector)).collect();
                let (idx, _) = crate::rebuild::rebuild_impl(params, pairs)?;
                Ok(idx)
            })
            .unwrap();
        (shared, writer, ids)
    }

    #[test]
    fn save_load_round_trips_epoch_and_lsn() {
        let dir = tempfile::tempdir().unwrap();
        let basename = "hnsw";
        let shard_uuid: [u8; 16] = [0xAA; 16];
        let taken_at_lsn = 12345_u64;

        let (shared, _writer, ids) = fixture_with_writes(5);
        let len_before = shared.len();

        // Pre-snapshot search baseline. Query against one of the inserted
        // vectors so the expected top-1 is deterministic: the inserted
        // memory itself. We compare against this baseline post-load to
        // prove the graph round-tripped semantically, not just that
        // node_count matches.
        let query = unit_vec(1);
        let pre_results = shared.search_active(&query, 5, None);
        let pre_top1 = *pre_results
            .first()
            .expect("pre-snapshot search returned no results");

        shared
            .save_snapshot(dir.path(), basename, taken_at_lsn, shard_uuid)
            .expect("save_snapshot");

        let (loaded_idx, lsn) =
            SharedHnsw::load_snapshot(dir.path(), basename, shard_uuid).expect("load_snapshot");
        assert_eq!(lsn, taken_at_lsn);
        assert_eq!(loaded_idx.len(), len_before);
        // Every inserted id is in the rehydrated index.
        for id in &ids {
            assert!(
                loaded_idx.contains(*id),
                "memory {:?} missing after reload",
                id
            );
        }

        let (loaded_shared, _loaded_writer) = SharedHnsw::from_index(loaded_idx);
        let post_results = loaded_shared.search_active(&query, 5, None);
        let post_top1 = *post_results
            .first()
            .expect("post-load search returned no results");

        // The top-1 memory id and its exact-cosine score must match
        // across the round-trip: full-precision vectors round-trip
        // losslessly through the graph dump.
        assert_eq!(
            pre_top1.0, post_top1.0,
            "top-1 id changed across snapshot round-trip: pre={:?} post={:?}",
            pre_top1.0, post_top1.0
        );
        assert!(
            (pre_top1.1 - post_top1.1).abs() < 1e-4,
            "top-1 score drifted: pre={} post={}",
            pre_top1.1,
            post_top1.1
        );
    }

    #[test]
    fn load_rejects_shard_uuid_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xBB; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => assert!(msg.contains("shard_uuid")),
            Err(other) => panic!("expected SnapshotCorrupt(shard_uuid), got {other:?}"),
            Ok(_) => panic!("expected error on uuid mismatch"),
        }
    }

    #[test]
    fn load_rejects_corrupted_graph_file() {
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();

        // Flip a byte in the graph file. The wrapper's BLAKE3 over the
        // graph won't match → SnapshotCorrupt.
        let graph_path = dir.path().join("hnsw.hnsw.graph");
        let mut bytes = std::fs::read(&graph_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&graph_path, bytes).unwrap();

        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => {
                assert!(
                    msg.contains("graph") || msg.contains("BLAKE3"),
                    "msg: {msg}"
                );
            }
            Err(other) => panic!("expected SnapshotCorrupt(graph), got {other:?}"),
            Ok(_) => panic!("expected error on graph corruption"),
        }
    }

    #[test]
    fn load_rejects_missing_wrapper() {
        let dir = tempfile::tempdir().unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotIo(_)) => {}
            Err(other) => panic!("expected SnapshotIo(missing), got {other:?}"),
            Ok(_) => panic!("expected error on missing wrapper"),
        }
    }

    // ----- Chaos: partial-write / corruption scenarios -------------------
    //
    // Simulates each plausible kill-during-snapshot state by manually
    // mutating the on-disk snapshot. The invariant we're protecting
    // ("no silent corruption") is: any load failure
    // surfaces as `Err(_)` — never a panic, never a silently-wrong load.
    // Recovery's contract is that a bad snapshot triggers the arena-
    // rebuild fallback; these tests check the "bad snapshot" detection
    // side of that contract.

    #[test]
    fn load_rejects_truncated_brain_wrapper() {
        // Crash mid-write of the .brain wrapper: bytes are present but
        // the footer or trailing body fields are missing.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        let wrapper_path = dir.path().join("hnsw.brain");
        let mut bytes = std::fs::read(&wrapper_path).unwrap();
        // Chop the last 16 bytes — strips the footer and bites into the
        // trailing data_hash field.
        bytes.truncate(bytes.len() - 16);
        std::fs::write(&wrapper_path, bytes).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(_)) => {}
            Err(other) => panic!("expected SnapshotCorrupt(truncated), got {other:?}"),
            Ok(_) => panic!("truncated wrapper must not load"),
        }
    }

    #[test]
    fn load_rejects_missing_data_file() {
        // Crash between graph-dump and wrapper write leaves a sibling
        // file missing; .brain present (we simulate by writing then
        // removing the data file). The I/O error fires when the missing
        // sibling is hashed.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        std::fs::remove_file(dir.path().join("hnsw.hnsw.data")).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotIo(_)) => {}
            Err(HnswError::SnapshotCorrupt(_)) => {} // also acceptable
            Err(other) => panic!("expected SnapshotIo|SnapshotCorrupt, got {other:?}"),
            Ok(_) => panic!("missing data file must not load"),
        }
    }

    #[test]
    fn load_rejects_corrupted_data_file() {
        // The .hnsw.data file's BLAKE3 must match the wrapper body. Flip
        // a byte well past hnsw_rs's own magic prefix.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        let data_path = dir.path().join("hnsw.hnsw.data");
        let mut bytes = std::fs::read(&data_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&data_path, bytes).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => {
                assert!(msg.contains("data") || msg.contains("BLAKE3"), "msg: {msg}");
            }
            Err(other) => panic!("expected SnapshotCorrupt(data), got {other:?}"),
            Ok(_) => panic!("corrupted data file must not load"),
        }
    }
}
