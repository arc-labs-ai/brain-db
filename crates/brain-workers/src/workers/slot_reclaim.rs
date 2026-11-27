//! Slot reclamation worker.
//!
//! Scans for memories whose `tombstoned_at_unix_nanos + grace_period`
//! is past, and reclaims them: delete the MEMORIES row + adjacent
//! edges + the plaintext (TEXTS) + the write-artifact bundle (embedding
//! vector + derived graph) that a soft FORGET deferred to grace expiry —
//! one wtxn per memory keeps lock duration small.
//!
//! The reclaimed memory also leaves its space's membership index, so no
//! index entry outlives the row it addresses: a tombstone keeps a memory
//! inside the space it belongs to, and reclamation is where the space stops
//! holding it.
//!
//! ## v1 deviations (documented)
//!
//! - **No arena / free-list push.** Reclamation wants the slot id
//!   pushed back onto the arena free list. v1 has no arena and never
//!   reuses slots (each ENCODE mints a fresh slot from a monotonic
//!   counter), so the push is a no-op for now.
//! - **The vacated slot is retired, not freed.** Reclamation records the
//!   slot's next version in SLOT_VERSIONS, in the same transaction that
//!   removes the memory row. That row is what forces a version above the one
//!   just reclaimed if the slot is ever minted again; without it the next
//!   ENCODE at that slot is handed the exact `MemoryId` of the reclaimed
//!   memory, and the references reclamation deliberately leaves behind —
//!   dangling forward edges, the tombstoned HNSW node, any id a client still
//!   holds — resolve to a different memory.
//!
//!   The retirement lands in the store the memory row left, which is the
//!   store the id minter reads. One store holds both halves because the two
//!   must commit together: a removal without its retirement frees the
//!   identifier for re-issue.
//! - **Adjacent edges only.**: we delete `EDGES_OUT` where
//!   `source = id` and `EDGES_IN` where `target = id`. Other-direction
//!   dangling edges (`EDGES_OUT` where `target = id`) survive — the
//!   edge-scrub worker cleans those up.
//! - **HNSW node: tombstoned at forget, dropped at rebuild.** The
//!   memory's HNSW node is marked tombstoned when the FORGET commits
//!   (the writer's `Tombstone(Memory)` side-effect), so the semantic
//!   lane already excludes it; the tombstoned node itself is dropped
//!   from the graph on the next HNSW maintenance rebuild. Reclamation
//!   does not touch the HNSW.
//! - **HyPE question-vectors purged here as a backstop.** FORGET
//!   removes a memory's durable HyPE rows promptly, but reclamation
//!   re-runs the same idempotent delete so a memory tombstoned before
//!   that path existed (or via a code path that skipped it) can't leave
//!   the redb rows around past grace. The delete is a no-op when the
//!   memory owns no HyPE rows. The tiny `(memory_id -> neighborhood
//!   hash)` gate row is left behind — it's only ever read by the HyPE
//!   refresh worker, which never runs on a gone memory.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::MemoryId;
use brain_metadata::tables::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
use brain_metadata::tables::forget_undo::FORGET_UNDO_LOG_TABLE;
use brain_metadata::tables::memory::{memory_scope_index_remove, MEMORIES_TABLE};
use brain_metadata::tables::slot_version::{retire_slot, SLOT_VERSIONS_TABLE};
use brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
use brain_metadata::tables::text::TEXTS_TABLE;
use redb::ReadableTable;
use tracing::{trace, warn};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// — default 7-day FORGET grace window. Configurable per
/// worker via [`SlotReclamationWorker::with_grace_period`].
pub const DEFAULT_FORGET_GRACE: Duration = Duration::from_secs(7 * 24 * 3600);

pub struct SlotReclamationWorker {
    config: WorkerConfig,
    grace_period: Duration,
}

impl SlotReclamationWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::SlotReclamation),
            grace_period: DEFAULT_FORGET_GRACE,
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_grace_period(mut self, d: Duration) -> Self {
        self.grace_period = d;
        self
    }

    #[must_use]
    pub fn grace_period(&self) -> Duration {
        self.grace_period
    }
}

impl Default for SlotReclamationWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for SlotReclamationWorker {
    fn name(&self) -> &'static str {
        WorkerKind::SlotReclamation.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::SlotReclamation
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_reclaim_cycle(self, ctx))
    }
}

async fn do_reclaim_cycle(
    worker: &SlotReclamationWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 {
        return Ok(0);
    }
    let grace_nanos = u64::try_from(worker.grace_period.as_nanos()).unwrap_or(u64::MAX);
    let now_nanos = now_unix_nanos();
    let cutoff_nanos = now_nanos.saturating_sub(grace_nanos);
    let started = Instant::now();
    let mut total_reclaimed = 0usize;
    for metadata in ctx.ops.executor.stores.sweep_targets() {
        // ── Scan phase: collect candidates above the cutoff. Bounded by
        //    batch_size + max_runtime. Reads run inside one read txn
        //    with the mutex held; no .await crosses the lock. ─────────
        let candidates: Vec<MemoryId> = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Ops(format!("reclaim read_txn: {e:?}")))?;
            let table = rtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
            let mut out = Vec::with_capacity(cfg.batch_size.min(1024));
            for entry in table
                .iter()
                .map_err(|e| WorkerError::Ops(format!("iter MEMORIES: {e:?}")))?
            {
                let (key, value) = entry.map_err(|e| WorkerError::Ops(format!("row: {e:?}")))?;
                let meta = value.value();
                let Some(ts) = meta.tombstoned_at_unix_nanos else {
                    continue;
                };
                if ts >= cutoff_nanos {
                    continue;
                }
                out.push(MemoryId::from_be_bytes(key.value()));
                if out.len() >= cfg.batch_size {
                    break;
                }
            }
            out
        };

        if candidates.is_empty() {
            continue;
        }

        // ── Reclaim phase: one wtxn per memory. ────────────
        let mut reclaimed = 0usize;
        for id in candidates {
            if started.elapsed() >= cfg.max_runtime {
                break;
            }
            if ctx.is_shutdown() {
                break;
            }
            if reclaim_one(&metadata, id, cutoff_nanos)? {
                reclaimed += 1;
            }
            // Yield between reclamations so we don't monopolise the mutex.
            glommio::executor().yield_if_needed().await;
        }

        trace!(
            reclaimed,
            cycle_ms = started.elapsed().as_millis() as u64,
            "slot reclamation cycle"
        );
        total_reclaimed = total_reclaimed.saturating_add(reclaimed);
    }
    Ok(total_reclaimed)
}

/// Atomically delete one tombstoned memory + its adjacent edges.
/// Returns `true` if the row was reclaimed; `false` if the race-guard
/// rejected it (row gone, no longer tombstoned, or no longer past
/// cutoff). All in one wtxn.
fn reclaim_one(
    metadata: &brain_planner::SharedMetadataDb,
    id: MemoryId,
    cutoff_nanos: u64,
) -> Result<bool, WorkerError> {
    // A slot whose version field is already at its ceiling can name no
    // further distinct memory. Freeing it would hand the next ENCODE an
    // identifier this memory already used, so the slot stays occupied: the
    // memory row is left in place and the slot is retired for good.
    if id.version() == u32::MAX {
        warn!(
            slot = id.slot(),
            "slot version exhausted; the memory row stays in place to keep the slot occupied"
        );
        return Ok(false);
    }

    let wtxn = metadata
        .write_txn()
        .map_err(|e| WorkerError::Ops(format!("reclaim_one write_txn: {e:?}")))?;
    // Scope of the reclaimed memory, captured before the row is
    // removed so the residual reverse-index sweep can range-scan the
    // memory's `(namespace, space)` prefix. `Some` iff the row was
    // reclaimed.
    let reclaimed_scope = {
        let mut memories = wtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
        let key = id.to_be_bytes();
        let row = memories
            .get(key)
            .map_err(|e| WorkerError::Ops(format!("memories get: {e:?}")))?
            .map(|a| a.value());
        // Race guards:
        //   - row gone (vanished between scan and reclaim) → false.
        //   - tombstoned_at unset (defensive; covers a future
        //     ADMIN_RESTORE) → false.
        //   - tombstoned_at >= cutoff (set-once but defensive) → false.
        let scope = row.as_ref().and_then(|m| {
            (matches!(m.tombstoned_at_unix_nanos, Some(ts) if ts < cutoff_nanos))
                .then_some((m.namespace_id, m.space_id_bytes))
        });
        if scope.is_some() {
            memories
                .remove(key)
                .map_err(|e| WorkerError::Ops(format!("memories remove: {e:?}")))?;
        }
        scope
    };
    let did_remove = reclaimed_scope.is_some();

    if let Some((namespace_id, space_id_bytes)) = reclaimed_scope {
        // The space holds a memory until the memory's row is gone, so the
        // membership entry is dropped in the same transaction that removes
        // the row: no index entry outlives the row it addresses, and the
        // space erase enumerates exactly the memories whose rows it can
        // still reach.
        memory_scope_index_remove(&wtxn, namespace_id, space_id_bytes, id.to_be_bytes())
            .map_err(|e| WorkerError::Ops(format!("memory scope index remove: {e}")))?;

        // The slot is retired in the same transaction that removes the row,
        // and in the same store: this is where the memory row lived and where
        // the id minter reads a slot's version. The stored version is what the
        // next memory minted here carries, and it sits above the version just
        // reclaimed, so the two can never share a `MemoryId`.
        {
            let mut versions = wtxn
                .open_table(SLOT_VERSIONS_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open SLOT_VERSIONS: {e:?}")))?;
            retire_slot(&mut versions, id.slot(), id.version())
                .map_err(|e| WorkerError::Ops(format!("retire slot {}: {e}", id.slot())))?;
        }

        purge_adjacent_edges(&wtxn, id)?;

        // Defensive backstop for the STATEMENTS_BY_EVIDENCE reverse
        // index. FORGET's cascade strips a soft-forgotten memory's rows
        // at tombstone time, but a hard FORGET (immediate reclaim) and
        // any pre-existing orphan can leave rows whose primary memory is
        // now gone. Range-scan the memory's `(scope, memory)` prefix and
        // delete every residual row so a dangling reverse-index entry
        // can never point at a reclaimed memory.
        strip_evidence_rows(&wtxn, namespace_id, space_id_bytes, id)?;

        // Soft FORGET deliberately keeps the plaintext + write-artifact
        // bundle recoverable during the grace window (only a hard FORGET
        // purges them at tombstone time). Reclamation is the grace-expiry
        // path, so it must purge that recoverable data now — otherwise a
        // default (soft) FORGET would leave plaintext in TEXTS_TABLE and the
        // embedding + derived graph in MEMORY_ARTIFACTS/MEMORY_VECTORS
        // forever (breaks invariant #6, grows unbounded, and keeps the
        // vector resolvable via get_artifact_vector). All in this same wtxn
        // as the row + edge deletes so the memory disappears atomically.
        {
            let mut texts = wtxn
                .open_table(TEXTS_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open TEXTS: {e:?}")))?;
            let _ = texts
                .remove(&id.to_be_bytes())
                .map_err(|e| WorkerError::Ops(format!("TEXTS remove: {e:?}")))?;
        }
        // Removes the MEMORY_ARTIFACTS bundle AND the raw MEMORY_VECTORS row,
        // so get_artifact_vector returns None after reclamation.
        brain_ops::memory_artifact::delete_memory_artifact(&wtxn, id.to_be_bytes())
            .map_err(|e| WorkerError::Ops(format!("reclaim artifact delete: {e}")))?;

        // The HyPE rows are NOT reclaimed inside this transaction, because
        // they are not in this file: they are rows in §2's `aids.cache`, and
        // the backstop runs against it below, after this transaction commits.

        // Grace has expired for this memory, so its soft-FORGET cascade is
        // now irreversible: drop every undo-log row keyed on it. This is the
        // one place the undo journal is reaped, so a memory that is never
        // restored can't leak undo rows, and a restore attempted after grace
        // finds nothing to replay. Idempotent (removes 0) for a hard FORGET,
        // which wrote no undo rows.
        strip_undo_rows(&wtxn, id)?;
    }

    wtxn.commit()
        .map_err(|e| WorkerError::Ops(format!("reclaim commit: {e:?}")))?;

    // Idempotent backstop against the AID CACHE, after the row store's commit:
    // FORGET already dropped these at tombstone time, but re-run the delete so
    // a memory tombstoned before that path existed cannot leave an orphan HyPE
    // row past grace. Removes 0 when the memory owns none, and does nothing at
    // all when the cache is cold.
    //
    // After the commit rather than before it, and that ordering is the safe
    // one: a crash in between leaves an aid for a reclaimed memory, which the
    // read path filters against the absent row and the boot rebuild drops. The
    // other order would drop an aid for a memory that is still there, which
    // costs ranking until the worker regenerates it.
    if did_remove {
        if let Some(aids) = metadata.aids() {
            let aid_wtxn = aids
                .write_txn()
                .map_err(|e| WorkerError::Ops(format!("reclaim aid write_txn: {e}")))?;
            brain_metadata::hype_vectors_delete_memory(&aid_wtxn, id)
                .map_err(|e| WorkerError::Ops(format!("reclaim hype delete: {e:?}")))?;
            aid_wtxn
                .commit()
                .map_err(|e| WorkerError::Ops(format!("reclaim aid commit: {e}")))?;
        }
    }
    Ok(did_remove)
}

/// Remove all rows from `EDGES_OUT` keyed by `(id, *, *)` and from
/// `EDGES_IN` keyed by `(id, *, *)` — "adjacent" edges only;
/// dangling edges from other memories pointing to `id` are left for
/// the edge-scrub worker.
fn purge_adjacent_edges(wtxn: &redb::WriteTransaction, id: MemoryId) -> Result<(), WorkerError> {
    let prefix = brain_core::NodeRef::Memory(id).to_bytes();
    // Range upper bound: prefix + saturated 0xFF tail covering every
    // possible (kind, to, disambiguator) suffix.
    let mut hi = prefix.to_vec();
    hi.extend_from_slice(&[0xFFu8; brain_core::EdgeKindRef::MAX_BYTES + 17 + 16]);

    // Forward edges anchored at `id`.
    {
        let mut out = wtxn
            .open_table(EDGES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open EDGES: {e:?}")))?;
        let victims: Vec<Vec<u8>> = out
            .range::<&[u8]>(prefix.as_slice()..=hi.as_slice())
            .map_err(|e| WorkerError::Ops(format!("EDGES range: {e:?}")))?
            .map(|entry| match entry {
                Ok((k, _)) => Ok(k.value().to_vec()),
                Err(e) => Err(WorkerError::Ops(format!("EDGES row: {e:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        for k in victims {
            out.remove(k.as_slice())
                .map_err(|e| WorkerError::Ops(format!("EDGES remove: {e:?}")))?;
        }
    }

    // Reverse rows anchored at `id`. The forward-table mirror lives
    // on the OTHER memory's `(from=other, kind, to=id)` row — that
    // row points AT the reclaimed slot but is keyed at `other`, not
    // `id`. Leaving the forward mirror dangling is intentional:
    // slot reclamation only purges rows adjacent to the slot; the
    // edge-scrub worker reaps dangling forward rows on its own
    // schedule.
    {
        let mut rev = wtxn
            .open_table(EDGES_REVERSE_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open EDGES_REVERSE: {e:?}")))?;
        let victims: Vec<Vec<u8>> = rev
            .range::<&[u8]>(prefix.as_slice()..=hi.as_slice())
            .map_err(|e| WorkerError::Ops(format!("EDGES_REVERSE range: {e:?}")))?
            .map(|entry| match entry {
                Ok((k, _)) => Ok(k.value().to_vec()),
                Err(e) => Err(WorkerError::Ops(format!("EDGES_REVERSE row: {e:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        for k_bytes in victims {
            rev.remove(k_bytes.as_slice())
                .map_err(|e| WorkerError::Ops(format!("EDGES_REVERSE remove: {e:?}")))?;
        }
    }

    Ok(())
}

/// Remove every residual `STATEMENTS_BY_EVIDENCE` row keyed on the
/// reclaimed memory — `(namespace_id, space_id_bytes, memory, *)`.
///
/// The FORGET cascade already strips these when a soft-forgotten
/// memory's statements are updated, so this is a defensive backstop: it
/// covers a hard FORGET (which reclaims immediately, bypassing the
/// grace-window cascade for orphaning) and any pre-existing orphan rows
/// left by earlier code paths. `remove` on the collected keys is a
/// no-op if the row is already gone, so it never double-errors.
fn strip_evidence_rows(
    wtxn: &redb::WriteTransaction,
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    id: MemoryId,
) -> Result<(), WorkerError> {
    let mem = id.to_be_bytes();
    let lo = (namespace_id, space_id_bytes, mem, [0u8; 16]);
    let hi = (namespace_id, space_id_bytes, mem, [0xFFu8; 16]);
    let mut by_evidence = wtxn
        .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open STATEMENTS_BY_EVIDENCE: {e:?}")))?;
    // Only the trailing statement-id varies across the prefix; collect
    // it and rebuild the full key on removal.
    let victims: Vec<[u8; 16]> = by_evidence
        .range(lo..=hi)
        .map_err(|e| WorkerError::Ops(format!("STATEMENTS_BY_EVIDENCE range: {e:?}")))?
        .map(|entry| match entry {
            Ok((k, _)) => Ok(k.value().3),
            Err(e) => Err(WorkerError::Ops(format!(
                "STATEMENTS_BY_EVIDENCE row: {e:?}"
            ))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    for stmt in victims {
        by_evidence
            .remove(&(namespace_id, space_id_bytes, mem, stmt))
            .map_err(|e| WorkerError::Ops(format!("STATEMENTS_BY_EVIDENCE remove: {e:?}")))?;
    }
    Ok(())
}

/// Remove every `FORGET_UNDO_LOG` row keyed on the reclaimed memory —
/// `(memory, *)`. Called at grace expiry so a soft FORGET becomes
/// irreversible and its undo journal can't leak. Idempotent (removes 0)
/// for a hard FORGET, which wrote no undo rows.
fn strip_undo_rows(wtxn: &redb::WriteTransaction, id: MemoryId) -> Result<(), WorkerError> {
    let mem = id.to_be_bytes();
    let lo = (mem, [0u8; 16]);
    let hi = (mem, [0xFFu8; 16]);
    let mut undo = wtxn
        .open_table(FORGET_UNDO_LOG_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open FORGET_UNDO_LOG: {e:?}")))?;
    // Only the trailing dependent-id varies across the prefix; collect it
    // and rebuild the full key on removal.
    let victims: Vec<[u8; 16]> = undo
        .range(lo..=hi)
        .map_err(|e| WorkerError::Ops(format!("FORGET_UNDO_LOG range: {e:?}")))?
        .map(|entry| match entry {
            Ok((k, _)) => Ok(k.value().1),
            Err(e) => Err(WorkerError::Ops(format!("FORGET_UNDO_LOG row: {e:?}"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    for dep in victims {
        undo.remove(&(mem, dep))
            .map_err(|e| WorkerError::Ops(format!("FORGET_UNDO_LOG remove: {e:?}")))?;
    }
    Ok(())
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_metadata::tables::memory::{
        flags, memory_scope_index_put, MemoryMetadata, MEMORIES_BY_SCOPE_TABLE,
    };
    use brain_metadata::MetadataDb;

    /// A fixture store with key material attached.
    ///
    /// Every per-memory payload is sealed, so a store with no key source
    /// writes none — which is the state to be in, and the wrong state for a
    /// reclamation fixture whose whole subject is payload rows that exist and
    /// then do not.
    fn open_shared() -> (tempfile::TempDir, Arc<MetadataDb>) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        (dir, Arc::new(db))
    }

    /// Seed a tombstoned (soft-forgotten) memory: the MEMORIES row (inactive,
    /// tombstoned_at stamped), its space's membership entry, its plaintext
    /// (TEXTS), and its write-artifact bundle (MEMORY_ARTIFACTS + raw
    /// MEMORY_VECTORS). This mirrors the state a default soft FORGET leaves
    /// behind — the membership entry survives a tombstone, and the
    /// text/artifact are deferred to reclamation, not purged at tombstone
    /// time.
    fn seed_soft_forgotten(db: &MetadataDb, id: MemoryId, tombstoned_at: u64) {
        let mut row = MemoryMetadata::new_active(
            id,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            SessionId(1),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            0.5,
            11,
            1_000,
        );
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(tombstoned_at);

        let key = id.to_be_bytes();
        let wtxn = db.write_txn().unwrap();
        {
            let mut m = wtxn.open_table(MEMORIES_TABLE).unwrap();
            m.insert(&key, &row).unwrap();
        }
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            db.subject_keys(),
            id,
            b"hello world",
        )
        .unwrap();
        memory_scope_index_put(&wtxn, row.namespace_id, row.space_id_bytes, key).unwrap();
        wtxn.commit().unwrap();

        // Write the artifact bundle + raw by-id vector through the ops helper
        // so get_artifact_vector resolves the seeded memory pre-reclaim.
        let wtxn = db.write_txn().unwrap();
        let dim = brain_embed::VECTOR_DIM;
        let record = brain_ops::memory_artifact::sync_record(key, 0, 0.5, 1_000, 0, dim as u32, 11);
        brain_ops::memory_artifact::put_sync_artifact(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
            &brain_metadata::tables::memory_payload::keying_of_row_in_write(&wtxn, id).unwrap(),
            key,
            vec![0.1_f32; dim],
            record,
            Vec::new(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    /// A soft FORGET defers plaintext + artifact purge to grace expiry, so
    /// reclamation (the grace path) must remove the MEMORIES row, the TEXTS
    /// row, and the whole artifact bundle (leaving get_artifact_vector at
    /// None and the raw MEMORY_VECTORS row gone). Otherwise invariant #6 is
    /// violated and a forgotten memory's vector stays id-resolvable forever.
    #[test]
    fn reclaim_purges_text_and_artifact_after_grace() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 5, 0);
        let key = id.to_be_bytes();
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // Pre-reclaim: everything is present.
        {
            let rtxn = db.read_txn().unwrap();
            assert!(rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_some());
            assert!(rtxn
                .open_table(TEXTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_some());
            assert!(
                brain_ops::memory_artifact::get_artifact_vector(&rtxn, db.subject_keys(), key)
                    .expect("the vector opens")
                    .is_some()
            );
        }

        // Grace has expired: cutoff sits strictly after tombstoned_at.
        let reclaimed = reclaim_one(&db, id, tombstoned_at + 1).unwrap();
        assert!(reclaimed, "an eligible tombstone must be reclaimed");

        // Post-reclaim: row, text, artifact, and raw vector are all gone.
        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none(),
            "MEMORIES row must be reclaimed"
        );
        assert!(
            rtxn.open_table(TEXTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none(),
            "plaintext must be purged after grace"
        );
        assert!(
            brain_ops::memory_artifact::get_artifact_vector(&rtxn, db.subject_keys(), key)
                .expect("the read does not fault")
                .is_none(),
            "artifact vector must be unresolvable after grace"
        );
        // The raw by-id vector row underlying get_artifact_vector is gone.
        use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
        assert!(
            rtxn.open_table(MEMORY_VECTORS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none(),
            "raw memory-vector row must be purged after grace"
        );
    }

    /// Regression: reclamation must strip any residual
    /// STATEMENTS_BY_EVIDENCE rows keyed on the reclaimed memory, so a
    /// hard-forgotten memory (immediate reclaim) or a pre-existing
    /// orphan can never leave a dangling reverse-index entry whose
    /// primary memory is gone. Mirrors the RELATION_BY_EVIDENCE cleanup.
    #[test]
    fn reclaim_strips_residual_statement_evidence_rows() {
        use brain_metadata::tables::scope::RowScope;

        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 7, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // The seeded memory carries the SYSTEM/default scope. Plant two
        // residual evidence rows keyed on it (as if a cascade had been
        // skipped), plus a row for an UNRELATED memory that must survive.
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let other = MemoryId::pack(2, 8, 0);
        let stmt_a = [0x11u8; 16];
        let stmt_b = [0x22u8; 16];
        {
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        id.to_be_bytes(),
                        stmt_a,
                    ),
                    &(),
                )
                .unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        id.to_be_bytes(),
                        stmt_b,
                    ),
                    &(),
                )
                .unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        other.to_be_bytes(),
                        stmt_a,
                    ),
                    &(),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let reclaimed = reclaim_one(&db, id, tombstoned_at + 1).unwrap();
        assert!(reclaimed, "an eligible tombstone must be reclaimed");

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        // No residual rows remain for the reclaimed memory.
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
            [0xFFu8; 16],
        );
        assert_eq!(
            t.range(lo..=hi).unwrap().count(),
            0,
            "reclaim must strip residual evidence rows for the reclaimed memory"
        );
        // The unrelated memory's row is untouched.
        assert!(t
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                other.to_be_bytes(),
                stmt_a
            ))
            .unwrap()
            .is_some());
    }

    /// A space holds a forgotten memory for as long as the memory's row
    /// exists, and stops holding it when reclamation removes that row. The
    /// space erase enumerates the space through this index, so an entry left
    /// behind would name a memory the erase can no longer reach, and an entry
    /// dropped at tombstone time would hide a forgotten memory from the erase
    /// altogether.
    #[test]
    fn reclaim_drops_the_space_membership_entry_a_tombstone_keeps() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 11, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // A second memory in the same space, never forgotten: the reclaim
        // must leave its membership entry alone.
        let sibling = MemoryId::pack(1, 12, 0);
        let namespace_id = NamespaceId::SYSTEM.raw();
        let space_id_bytes: [u8; 16] = SpaceId::default().into();
        {
            let wtxn = db.write_txn().unwrap();
            memory_scope_index_put(&wtxn, namespace_id, space_id_bytes, sibling.to_be_bytes())
                .unwrap();
            wtxn.commit().unwrap();
        }

        let names = |memory: MemoryId| {
            let rtxn = db.read_txn().unwrap();
            rtxn.open_table(MEMORIES_BY_SCOPE_TABLE)
                .unwrap()
                .get(&(namespace_id, space_id_bytes, memory.to_be_bytes()))
                .unwrap()
                .is_some()
        };

        // The tombstone alone does not end membership: reclamation declines
        // before grace, and the entry is still there.
        assert!(
            !reclaim_one(&db, id, tombstoned_at).unwrap(),
            "must not reclaim before grace expiry"
        );
        assert!(
            names(id),
            "a tombstoned memory is still a memory the space holds"
        );

        // Past grace the row goes, and the entry goes with it.
        assert!(reclaim_one(&db, id, tombstoned_at + 1).unwrap());
        assert!(
            !names(id),
            "no membership entry may outlive the memory row it addresses"
        );
        assert!(
            names(sibling),
            "reclaiming one memory must not unname the space's others"
        );
    }

    /// Reclamation is not eligible before grace expires (cutoff <= tombstoned).
    #[test]
    fn reclaim_skips_before_grace() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 6, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // cutoff == tombstoned_at → not strictly past grace → skip.
        let reclaimed = reclaim_one(&db, id, tombstoned_at).unwrap();
        assert!(!reclaimed, "must not reclaim before grace expiry");

        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_some());
    }

    /// Grace-expiry reclamation must also reap the memory's soft-FORGET
    /// undo-log rows, so a post-grace forget is irreversible and the undo
    /// journal never leaks.
    #[test]
    fn reclaim_reaps_forget_undo_rows_after_grace() {
        use brain_metadata::tables::forget_undo::{
            outcome, record_kind, ForgetUndoRecord, FORGET_UNDO_LOG_TABLE,
        };
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 7, 0);
        let mem = id.to_be_bytes();
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // Seed two undo rows keyed on this memory (a statement + a relation).
        let dep_a = [0x11u8; 16];
        let dep_b = [0x22u8; 16];
        {
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
                let rec = ForgetUndoRecord {
                    record_kind: record_kind::STATEMENT,
                    dropped_memory_id_bytes: mem,
                    dropped_writer_key_id: 1,
                    dropped_confidence_milli: 900,
                    dropped_timestamp_unix_nanos: 1_000,
                    dropped_extractor_id: 0,
                    prior_confidence: 0.9,
                    prior_is_current: 1,
                    prior_tombstone_reason: 0,
                    prior_overflow_id_bytes: None,
                    outcome: outcome::TOMBSTONED,
                    grace_expiry_unix_nanos: tombstoned_at + 100,
                };
                t.insert(&(mem, dep_a), &rec).unwrap();
                let mut rel = rec.clone();
                rel.record_kind = record_kind::RELATION;
                t.insert(&(mem, dep_b), &rel).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Grace expired → reclaim.
        let reclaimed = reclaim_one(&db, id, tombstoned_at + 1).unwrap();
        assert!(reclaimed);

        // Undo rows for this memory are gone.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        assert!(t.get(&(mem, dep_a)).unwrap().is_none());
        assert!(t.get(&(mem, dep_b)).unwrap().is_none());
    }

    /// Reclamation must retire the slot it frees: the version row outlives the
    /// memory row, and its next occupant is minted one version higher.
    #[test]
    fn reclaim_retires_the_vacated_slot() {
        use brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE;

        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        assert!(reclaim_one(&db, id, tombstoned_at + 1).unwrap());

        let rtxn = db.read_txn().unwrap();
        let versions = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(
            versions.get(&id.slot()).unwrap().unwrap().value(),
            id.version() + 1,
            "the freed slot must carry the version its next occupant is minted with"
        );
    }

    /// Reclaiming a memory leaves its slot below the persistent arena cursor,
    /// so a later allocation receives a distinct slot.
    #[test]
    fn reclaimed_memory_id_is_not_reminted_after_restart() {
        use brain_metadata::tables::id_cursor::{reserve_arena_slot_run, ARENA_SLOT_CURSOR_TABLE};
        use brain_metadata::tables::slot_version::version_for_next_occupant;

        let (_dir, db) = open_shared();
        // The highest-slot memory on the shard, soft-forgotten and past grace.
        let reclaimed = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, reclaimed, tombstoned_at);
        {
            let wtxn = db.write_txn().unwrap();
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .insert(&(), &reclaimed.slot())
                .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(reclaim_one(&db, reclaimed, tombstoned_at + 1).unwrap());

        let next_slot = {
            let wtxn = db.write_txn().unwrap();
            let (first, _) = reserve_arena_slot_run(&wtxn, 1).unwrap();
            wtxn.commit().unwrap();
            first
        };
        assert!(
            next_slot > reclaimed.slot(),
            "the freed slot must stay below the arena slot cursor"
        );
        let rtxn = db.read_txn().unwrap();
        // The minter's own read, not a stand-in for it: a test that packs its
        // own version cannot tell whether the writer reads the same rows.
        let mint = |slot: u64| {
            let version = version_for_next_occupant(&rtxn, reclaimed.namespace(), slot).unwrap();
            MemoryId::pack(reclaimed.namespace().raw(), slot, version)
        };
        assert_ne!(
            mint(next_slot),
            reclaimed,
            "the slot the counter seeds to must not reproduce the reclaimed id"
        );
        assert_ne!(
            mint(reclaimed.slot()),
            reclaimed,
            "even minting on the freed slot must not reproduce the reclaimed id"
        );
    }

    /// The removal and the retirement share one store, and it is the store the
    /// id minter reads. Asserted through the minter's own read rather than
    /// inferred from a version number: a retirement filed anywhere else is a
    /// guard that never engages, and the mint it was meant to raise comes back
    /// at version 1.
    #[test]
    fn the_retirement_and_the_removed_row_share_the_store_the_minter_reads() {
        use brain_metadata::tables::slot_version::version_for_next_occupant;

        let (_dir, db) = open_shared();
        let reclaimed = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, reclaimed, tombstoned_at);
        assert!(reclaim_one(&db, reclaimed, tombstoned_at + 1).unwrap());

        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&reclaimed.to_be_bytes())
                .unwrap()
                .is_none(),
            "the row left this store",
        );
        assert_eq!(
            version_for_next_occupant(&rtxn, reclaimed.namespace(), reclaimed.slot()).unwrap(),
            reclaimed.version() + 1,
            "and the retirement the minter reads is in the same store",
        );
    }
}
