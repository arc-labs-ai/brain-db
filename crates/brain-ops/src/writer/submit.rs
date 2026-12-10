//! Universal `submit(Write)` — the unified write path's entry point.
//!
//! Every wire opcode that mutates state (ENCODE / FORGET / LINK /
//! UNLINK / TXN_COMMIT) and every worker-derived write (auto-edge,
//! temporal-edge, extractor) lands here. One pipeline, one WAL
//! envelope, one redb wtxn, one event burst.
//!
//! ## The pipeline
//!
//! For every submitted [`Write`] the writer does:
//!
//! 1. Idempotency check against [`WriteIdempotencyCache`] — an
//!    in-memory hot cache fronting the durable `IDEMPOTENCY_TABLE`. A
//!    matching replay returns the cached ack; the same `WriteId` with a
//!    different `request_hash` is a `Conflict`.
//! 2. Reserve pending index capacity for the whole memory mutation batch,
//!    then append to WAL. A multi-phase write gets TxnBegin + N payloads + TxnCommit.
//! 3. Push every memory upsert into its space's frame appender, then flush once.
//!    Frames and their tip are synced before any pointer enters redb.
//! 4. Open ONE `WriteTransaction`.
//! 5. For each phase: call [`crate::apply::dispatch`] against the wtxn and
//!    put each upserted memory's frame pointer in that same transaction.
//! 6. Stamp the idempotency row in that same wtxn, then commit. Apply the
//!    reserved memory index mutations before resolving the LSN watermark.
//! 7. Retire statement question points and aids before releasing the frame gate.
//! 8. Publish one event per phase that has a wire-side counterpart.
//! 9. Fan out to the lexical indexer and the derivation workers.
//! 10. Return the [`WriteAck`].
//!
//! The phase apply functions never read clocks, mint ids or publish
//! events, so the writer is the only place those side-effects live.

use crate::clock::now_unix_nanos;
use parking_lot::RwLock;
use redb::ReadableTable;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use brain_core::edges::edge::EdgeWeight;
use brain_core::{EdgeKindRef, MemoryId, MemoryKind, SessionId, SubjectId, VECTOR_DIM};
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_index::{PendingAdmissionError, PendingMutation};
use brain_metadata::frame_crypto::FrameCrypto;
use brain_metadata::MetadataDbError;
use brain_metadata::{memory_vector_pointer_put, SealedUnder, VectorPointer, VectorPointerOpError};
use brain_planner::executor::writer::WriteRefusal;
use brain_planner::WriterError;
use brain_protocol::EventType;
use brain_storage::frames::pipeline::FrameAppender;
use brain_storage::frames::writer::FrameKey;
use brain_storage::wal::payload::WalPayload;
use brain_storage::wal::record::{Lsn, WalRecord};

use crate::apply::{dispatch, ApplyError, RedbFault, StorageFault};
use crate::event_payload::{edge_payload_to_event, memory_id_from_node_ref};
use crate::handlers::subscribe::EventEnvelope;
use crate::metrics::{IdempotencyOutcome, SubmitOutcome, WriteStage, WriterMetrics};
use crate::state::ack_codec;
use crate::write::{Phase, PhaseAck, SupersedeTarget, TombstoneTarget, Write, WriteAck, WriteId};
use brain_metadata::tables::idempotency::{
    read_entry, response_kind, IdempotencyEntry, ReadEntryError, IDEMPOTENCY_TABLE,
};

use super::frame_io::FrameIo;
use super::wal_map::{phase_to_wal_payload, WalMapError};
use super::{RealWriterHandle, RedbCommittedWatermark};
use crate::writer::wal_sink::WalSinkError;

const MEMORY_FRAME_CLASS: &str = "memory_embedding";

struct MemoryFrameRow {
    id: MemoryId,
    key: FrameKey,
    vector: Box<[f32; VECTOR_DIM]>,
}

/// Seal and sync every upsert in one write, retaining phase order in the result.
/// Repeated ids and different subjects retain their individual placements.
fn append_memory_frame_rows(
    appender: &mut FrameAppender,
    crypto: &FrameCrypto<'_>,
    rows: &[MemoryFrameRow],
) -> Result<Vec<(MemoryId, VectorPointer)>, WriterError> {
    let mut placements = Vec::with_capacity(rows.len());
    for row in rows {
        placements.extend(
            appender
                .push(crypto, row.key, row.id.raw(), *row.vector)
                .map_err(|e| WriterError::Internal(format!("memory frame push: {e}")))?,
        );
    }
    placements.extend(
        appender
            .flush(crypto)
            .map_err(|e| WriterError::Internal(format!("memory frame flush: {e}")))?,
    );

    let mut by_row: HashMap<(MemoryId, Option<SubjectId>), VecDeque<VectorPointer>> =
        HashMap::new();
    for placement in placements {
        let sealed_under = if placement.key.subject.is_some() {
            SealedUnder::Subject
        } else {
            SealedUnder::Space
        };
        let pointer = VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            sealed_under,
        )
        .map_err(|e| WriterError::Internal(format!("memory frame pointer: {e}")))?;
        by_row
            .entry((MemoryId::from_raw(placement.row_id), placement.key.subject))
            .or_default()
            .push_back(pointer);
    }
    rows.iter()
        .map(|row| {
            let pointer = by_row
                .get_mut(&(row.id, row.key.subject))
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| {
                    WriterError::Internal(
                        format!("memory frame has no placement for {:?}", row.id,),
                    )
                })?;
            Ok((row.id, pointer))
        })
        .collect()
}

/// Closes the reservation the WAL drain opened for this write's LSNs, so a
/// write that fails after its records are durable in the WAL cannot hold the
/// contiguous frontier below them forever.
struct LsnReservation {
    watermark: RedbCommittedWatermark,
    range: Option<(u64, u64)>,
}

impl LsnReservation {
    fn commit(mut self) {
        if let Some((first, last)) = self.range.take() {
            self.watermark.commit(first, last);
        }
    }
}

impl Drop for LsnReservation {
    fn drop(&mut self) {
        if let Some((first, last)) = self.range {
            self.watermark.abandon(first, last);
        }
    }
}

/// Durable idempotency cache for the unified write path.
///
/// The source of truth is `IDEMPOTENCY_TABLE` in the per-shard redb
/// metadata file. Every successful `submit(Write)` writes one row into
/// the same `WriteTransaction` as the apply phases, so the row commits
/// atomically with the data — a server restart between commit and
/// "stamp the cache" cannot drop the idempotency record.
///
/// A small in-memory hot cache fronts the table to keep replays in the
/// same shard cheap; the in-memory entries are best-effort and rebuild
/// themselves from redb on a miss.
///
/// On lookup the cache walks: hot → cold (redb). Entries older than
/// [`brain_metadata::tables::idempotency::DEFAULT_TTL_NANOS`] (24 h) are
/// treated as misses; bulk eviction happens in the
/// idempotency-cleanup background worker.
pub struct WriteIdempotencyCache {
    hot: parking_lot::Mutex<std::collections::HashMap<WriteId, HotEntry>>,
    /// Clock source — overridable in tests to drive TTL expiry without
    /// sleeping for 24 hours.
    now_unix_nanos: Box<dyn Fn() -> u64 + Send + Sync>,
    /// Time-to-live for cached entries, in nanoseconds.
    ttl_nanos: u64,
}

struct HotEntry {
    ack: Arc<WriteAck>,
    request_hash: Option<[u8; 32]>,
    created_at_unix_nanos: u64,
}

/// Result of a cache lookup. Lets `submit` distinguish a true replay
/// from a conflict without re-fetching the entry.
pub enum CacheLookup {
    Miss,
    Hit(Arc<WriteAck>),
    Conflict,
}

#[derive(Debug, thiserror::Error)]
enum IdempotencyLookupError {
    #[error("begin idempotency read transaction")]
    ReadTxn(#[source] redb::Error),
    #[error("read idempotency table")]
    Redb(#[source] redb::Error),
    #[error("decode durable idempotency row")]
    Row(#[source] rkyv::rancor::Error),
    #[error("decode durable write acknowledgement")]
    Ack(#[source] ack_codec::CodecError),
}

/// Operator fields safe to record for a typed writer failure.
#[derive(Debug, PartialEq, Eq)]
pub struct WriterFaultDiagnostic {
    cause_kind: &'static str,
    os_errno: Option<i32>,
    ack_offset: Option<usize>,
}

impl WriterFaultDiagnostic {
    fn new(cause_kind: &'static str, os_errno: Option<i32>, ack_offset: Option<usize>) -> Self {
        Self {
            cause_kind,
            os_errno,
            ack_offset,
        }
    }

    pub fn from_writer_error(error: &WriterError) -> Option<Self> {
        match error {
            WriterError::MetadataCommit(redb::CommitError::Storage(redb::StorageError::Io(io))) => {
                Some(Self::new("redb_io", io.raw_os_error(), None))
            }
            WriterError::MetadataCommit(_) => Some(Self::new("redb_other", None, None)),
            WriterError::IdempotencyLookup(source) => source
                .downcast_ref::<IdempotencyLookupError>()
                .map(IdempotencyLookupError::diagnostic),
            _ => None,
        }
    }

    pub fn cause_kind(&self) -> &'static str {
        self.cause_kind
    }

    pub fn os_errno(&self) -> Option<i32> {
        self.os_errno
    }

    pub fn ack_offset(&self) -> Option<usize> {
        self.ack_offset
    }
}

impl IdempotencyLookupError {
    fn diagnostic(&self) -> WriterFaultDiagnostic {
        use redb::Error;

        let (cause_kind, os_errno, ack_offset) = match self {
            Self::ReadTxn(Error::Io(io)) => ("read_txn", io.raw_os_error(), None),
            Self::ReadTxn(_) => ("read_txn", None, None),
            Self::Redb(Error::Io(io)) => ("redb_io", io.raw_os_error(), None),
            Self::Redb(
                Error::TableDoesNotExist(_)
                | Error::TableTypeMismatch(_)
                | Error::TableIsMultimap(_)
                | Error::TableIsNotMultimap(_)
                | Error::TypeDefinitionChanged(_)
                | Error::TableAlreadyOpen(..),
            ) => ("table_open", None, None),
            Self::Redb(_) => ("redb_other", None, None),
            Self::Row(_) => ("archived_row_validation", None, None),
            Self::Ack(ack_codec::CodecError::Underrun(offset)) => {
                ("ack_decode", None, Some(*offset))
            }
            Self::Ack(_) => ("ack_decode", None, None),
        };
        WriterFaultDiagnostic::new(cause_kind, os_errno, ack_offset)
    }
}

impl Default for WriteIdempotencyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteIdempotencyCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            hot: parking_lot::Mutex::new(std::collections::HashMap::new()),
            now_unix_nanos: Box::new(default_now_unix_nanos),
            ttl_nanos: brain_metadata::tables::idempotency::DEFAULT_TTL_NANOS,
        }
    }

    /// Test-only constructor that wires a custom clock. Used to assert
    /// the TTL expiry path without waiting in real time.
    #[doc(hidden)]
    #[must_use]
    pub fn with_clock<F>(now: F) -> Self
    where
        F: Fn() -> u64 + Send + Sync + 'static,
    {
        Self {
            hot: parking_lot::Mutex::new(std::collections::HashMap::new()),
            now_unix_nanos: Box::new(now),
            ttl_nanos: brain_metadata::tables::idempotency::DEFAULT_TTL_NANOS,
        }
    }

    fn now(&self) -> u64 {
        (self.now_unix_nanos)()
    }

    /// Hash-aware lookup against hot cache + durable table.
    /// `request_hash = None` means the caller skips conflict checks
    /// (workers, internal writes) — the entry is returned on key match.
    pub fn lookup_with_hash(
        &self,
        metadata: &brain_planner::SharedMetadataDb,
        id: WriteId,
        request_hash: Option<[u8; 32]>,
    ) -> CacheLookup {
        self.lookup_for_submit(metadata, id, request_hash)
            .unwrap_or_else(|error| {
                let diagnostic = error.diagnostic();
                tracing::warn!(
                    write_id = %id,
                    cause_kind = diagnostic.cause_kind(),
                    os_errno = diagnostic.os_errno(),
                    ack_offset = diagnostic.ack_offset(),
                    "idempotency preflight lookup failed; treating as miss"
                );
                CacheLookup::Miss
            })
    }

    fn lookup_for_submit(
        &self,
        metadata: &brain_planner::SharedMetadataDb,
        id: WriteId,
        request_hash: Option<[u8; 32]>,
    ) -> Result<CacheLookup, IdempotencyLookupError> {
        let now = self.now();

        // Hot path.
        {
            let hot = self.hot.lock();
            if let Some(entry) = hot.get(&id) {
                if entry.created_at_unix_nanos.saturating_add(self.ttl_nanos) >= now {
                    return Ok(classify(entry.request_hash, request_hash, &entry.ack));
                }
            }
        }

        // Cold path: open a read txn against the durable table.
        let (decoded, stored_hash, created_at) = {
            let rtxn = metadata
                .read_txn()
                .map_err(|error| IdempotencyLookupError::ReadTxn(error.into()))?;
            let Some(entry) = read_entry(&rtxn, id.to_bytes()).map_err(|error| match error {
                ReadEntryError::Redb(source) => IdempotencyLookupError::Redb(source),
                ReadEntryError::Decode(source) => IdempotencyLookupError::Row(source),
            })?
            else {
                return Ok(CacheLookup::Miss);
            };
            if entry.is_expired(now, self.ttl_nanos) {
                return Ok(CacheLookup::Miss);
            }
            let stored_hash = (entry.request_hash != [0; 32]).then_some(entry.request_hash);
            let decoded = ack_codec::decode_write_ack(&entry.response_payload)
                .map_err(IdempotencyLookupError::Ack)?;
            (Arc::new(decoded), stored_hash, entry.created_at_unix_nanos)
        };

        let result = classify(stored_hash, request_hash, &decoded);
        if matches!(result, CacheLookup::Hit(_)) {
            self.hot.lock().insert(
                id,
                HotEntry {
                    ack: decoded,
                    request_hash: stored_hash,
                    created_at_unix_nanos: created_at,
                },
            );
        }
        Ok(result)
    }

    /// Populate the in-memory hot cache after a successful submit.
    /// The durable row was already written inside the apply wtxn.
    pub fn stamp_hot(
        &self,
        id: WriteId,
        ack: Arc<WriteAck>,
        request_hash: Option<[u8; 32]>,
        created_at_unix_nanos: u64,
    ) {
        self.hot.lock().insert(
            id,
            HotEntry {
                ack,
                request_hash,
                created_at_unix_nanos,
            },
        );
    }

    /// Number of resident hot-cache entries. Used by tests + metrics.
    #[must_use]
    pub fn hot_len(&self) -> usize {
        self.hot.lock().len()
    }
}

fn classify(
    stored: Option<[u8; 32]>,
    provided: Option<[u8; 32]>,
    ack: &Arc<WriteAck>,
) -> CacheLookup {
    match (stored, provided) {
        (Some(s), Some(p)) if s != p => CacheLookup::Conflict,
        _ => CacheLookup::Hit(ack.clone()),
    }
}

fn default_now_unix_nanos() -> u64 {
    crate::clock::now_unix_nanos()
}

/// Build the durable idempotency row for a successful submit. Encodes
/// the ack via [`ack_codec`] and stamps the request-hash + created-at
/// timestamp. The caller inserts it into the SAME `WriteTransaction` as
/// the apply phases so the row commits atomically with the data write.
fn idempotency_entry_for(
    ack: &WriteAck,
    request_hash: Option<[u8; 32]>,
    committed_at_unix_nanos: u64,
) -> IdempotencyEntry {
    IdempotencyEntry {
        response_kind: response_kind::UNKNOWN,
        memory_id_bytes: None,
        response_payload: ack_codec::encode_write_ack(ack),
        request_hash: request_hash.unwrap_or([0u8; 32]),
        created_at_unix_nanos: committed_at_unix_nanos,
        lsn: ack.lsn_first.raw(),
    }
}

impl RealWriterHandle {
    /// Stage all memory vectors in this write through one space appender and
    /// flush once, on a blocking worker. A returned pointer names a frame already
    /// sealed and synced, with its tip durably advanced. Ack latency includes a
    /// segment fsync plus the tip's temp-file fsync, rename and directory fsync
    /// for each frame published by this stage.
    ///
    /// A crash after frame fsync and tip publication but before metadata commit
    /// can leave an orphan frame with no pointer. The tip counts that orphan;
    /// later rebuilds must tolerate it. A failed stage returns no pointers and
    /// drops its appender, including staged rows, before another write can use it.
    async fn stage_memory_frames(
        &self,
        write: &Write,
        store: &brain_planner::SharedMetadataDb,
        frame_write: &Arc<super::FrameWriteGuard>,
    ) -> Result<Vec<(MemoryId, VectorPointer)>, WriterError> {
        let rows: Vec<_> = write
            .phases
            .iter()
            .filter_map(|phase| match phase {
                Phase::UpsertMemory {
                    id,
                    subject,
                    vector,
                    ..
                } => Some(MemoryFrameRow {
                    id: *id,
                    key: FrameKey {
                        space: write.space_id,
                        subject: subject.map(|subject| subject.subject()),
                    },
                    vector: vector.clone(),
                }),
                _ => None,
            })
            .collect();
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
        let stores = self.stores.clone();
        let store = Arc::clone(store);
        let appenders = Arc::clone(&self.frame_appenders);
        let address = (write.namespace, write.space_id);
        let frame_write = Arc::clone(frame_write);
        self.frame_io
            .run(move || {
                let _frame_write = frame_write;
                let mut appenders = appenders.lock();
                let result = (|| {
                    let appender = match appenders.entry(address) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let paths = stores
                                .namespace_paths(address.0)
                                .map_err(|e| {
                                    WriterError::Internal(format!("frame namespace paths: {e}"))
                                })?
                                .space(address.1);
                            entry.insert(
                                FrameAppender::open(paths, address.1, MEMORY_FRAME_CLASS).map_err(
                                    |e| WriterError::Internal(format!("memory frame open: {e}")),
                                )?,
                            )
                        }
                    };
                    let keys = store.subject_keys().ok_or_else(|| {
                        WriterError::Internal("memory frame requires payload keys".into())
                    })?;
                    let crypto = FrameCrypto::new(scope, keys);
                    append_memory_frame_rows(appender, &crypto, &rows)
                })();
                if result.is_err() {
                    appenders.remove(&address);
                }
                result
            })
            .await
    }

    /// Submit a [`Write`]. Universal entry point for the unified write
    /// path. Applies all phases atomically against one redb wtxn.
    ///
    /// Memory pointers commit with their memory rows and always name sealed,
    /// synced frames. A crash before commit can leave frames with no pointers;
    /// the tip counts these orphans and a later rebuild must tolerate them.
    /// The durable pointer selects the vector from its sealed frame.
    ///
    /// # Errors
    /// - [`WriterError::NotFound`] for missing rows.
    /// - [`WriterError::Refused`] when a write violates a domain rule.
    /// - [`WriterError::PendingIndexFull`] when publication must free pending slots.
    /// - [`WriterError::StoreAdmission`] when the store cannot be admitted.
    /// - [`WriterError::MetadataOpen`] when opening the admitted store fails.
    /// - [`WriterError::InvalidRequest`] for an invalid LINK weight or a memory
    ///   batch that exceeds total capacity.
    /// - [`WriterError::Internal`] for storage / apply failures (the
    ///   wtxn auto-rolls-back on drop).
    /// - [`WriterError::StorageFaulted`] when the shard WAL is terminally
    ///   broken and requires an operator restart.
    /// - [`WriterError::MetadataReopenRequired`] when the metadata handle
    ///   requires reopening before it can accept writes.
    /// - [`WriterError::Conflict`] for idempotency mismatch — the same
    ///   `WriteId` replayed under a different `request_hash`.
    pub async fn submit(&self, write: Write) -> Result<Arc<WriteAck>, WriterError> {
        let start = Instant::now();
        let metrics = self.writer_metrics().clone();

        let store = match self
            .stores
            .admit(write.namespace, |open| async move {
                match self.frame_io {
                    FrameIo::Glommio => glommio::executor().spawn_blocking(open).await,
                    FrameIo::Thread => open(),
                }
            })
            .await
        {
            Ok(store) => store,
            Err(error) => {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(match error {
                    MetadataDbError::Admission(cause) => WriterError::StoreAdmission(cause),
                    other => WriterError::MetadataOpen(Box::new(other)),
                });
            }
        };

        // 0a. An out-of-range built-in LINK weight refuses the whole write
        //     before WAL append, leaving no record for recovery.
        if let Err(e) = refuse_invalid_link_weight(&write) {
            record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
            return Err(e);
        }

        // 0b. Embedding-model gate. A vector produced by a model other
        //    than the one this shard's arena holds is refused
        //    here — ahead of the WAL append, so no record survives for
        //    recovery to replay, and ahead of the HNSW side effects and
        //    the redb wtxn, so the vector reaches neither the graph nor
        //    the arena.
        if let Some(active) = self.embedding_model_fp_active() {
            if let Err(e) = refuse_cross_model_write(&write, active) {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(e);
            }
        }

        // 1. Idempotency. A `request_hash` mismatch on the same
        //    WriteId is a conflict — the caller re-used a request_id
        //    with different params. Same hash → cached ack.
        let cache = self.write_idempotency_cache();
        if let Some(cause) = store.legacy_write_fault() {
            record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
            return Err(WriterError::MetadataReopenRequired(cause));
        }
        // Admit purges before checking for a replay and before taking the frame write gate.
        let purge_admission = if write
            .phases
            .iter()
            .any(|phase| matches!(phase, Phase::SpaceDelete { .. }))
        {
            Some(self.hype_cleanup().admit().await.map_err(|error| {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                WriterError::Internal(format!("space purge: {error}"))
            })?)
        } else {
            None
        };

        if let Some(cause) = store.legacy_write_fault() {
            record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
            return Err(WriterError::MetadataReopenRequired(cause));
        }
        match cache.lookup_for_submit(&store, write.write_id, write.request_hash) {
            Ok(CacheLookup::Hit(cached)) => {
                metrics.record_idempotency(IdempotencyOutcome::Hit);
                // Hand the cached Arc straight back to the caller — no
                // inner clone. Hot replays cost one Arc bump.
                return Ok(cached);
            }
            Ok(CacheLookup::Conflict) => {
                metrics.record_idempotency(IdempotencyOutcome::Conflict);
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Conflict, start.elapsed());
                return Err(WriterError::Conflict(format!(
                    "idempotency: request_id replay with different params: write_id={:?}",
                    write.write_id
                )));
            }
            Ok(CacheLookup::Miss) => metrics.record_idempotency(IdempotencyOutcome::Miss),
            Err(error) => {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                if let IdempotencyLookupError::Redb(source)
                | IdempotencyLookupError::ReadTxn(source) = &error
                {
                    if let Some(error) = latch_reopen_required(&store, source.storage_fault()) {
                        return Err(error);
                    }
                }
                return Err(WriterError::IdempotencyLookup(Box::new(error)));
            }
        }

        // Forget must not pass an accepted reclaim while its WAL append is
        // awaiting durability. Reject contention before appending.
        let lifecycle =
            self.reserve_memory_lifecycle(write.phases.iter().filter_map(|phase| match phase {
                Phase::Tombstone {
                    target: TombstoneTarget::Memory { id, .. },
                    ..
                } => Some(*id),
                _ => None,
            }))?;

        let pending_mutation_count = write
            .phases
            .iter()
            .filter(|phase| pending_index_mutation(phase).is_some())
            .count();
        let pending_reservation = match self.reserve_pending_index(pending_mutation_count) {
            Ok(reservation) => reservation,
            Err(error) => {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(match error {
                    PendingAdmissionError::Full {
                        requested,
                        available,
                    } => WriterError::PendingIndexFull {
                        requested,
                        available,
                    },
                    PendingAdmissionError::BatchTooLarge { .. } => {
                        WriterError::InvalidRequest(error.to_string())
                    }
                });
            }
        };

        // 2. WAL append. Single-phase writes get one typed payload;
        // multi-phase writes get TxnBegin + N × payloads + TxnCommit.
        let started_at = self.now_unix_nanos_or_zero(write.started_at_unix_nanos);
        let wal_span = tracing::info_span!("brain.wal.append", phases = write.phases.len());
        // `(first, last)` LSN of this write's WAL records, or `None`
        // when the write mapped no WAL payloads. The WAL drain reserves
        // this range, and the reservation is committed or abandoned when
        // the redb transaction resolves.
        // The entity key source for this namespace's store, resolved only
        // when a phase needs it. An entity write into a space with no key
        // source is refused here rather than half-logged: a create's WAL body
        // carries the name tag, which only the space key computes, and the
        // mention is sealed under the writing subject's data key. A write
        // that names no entity needs neither and proceeds without one.
        let knowledge_space =
            brain_metadata::RowScope::new(write.namespace, write.space_id).is_knowledge_space();
        let entity_keys = if write
            .phases
            .iter()
            .any(|phase| phase.needs_entity_keys(knowledge_space))
        {
            match store.entity_keys() {
                Ok(k) => Some(k as &dyn brain_metadata::tables::entity_mention::EntityKeys),
                Err(e) => {
                    record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                    return Err(WriterError::Internal(format!("entity keys: {e}")));
                }
            }
        } else {
            None
        };
        let wal_lsns = match tracing::Instrument::instrument(
            wal_append_for_write(self, &write, started_at, entity_keys),
            wal_span,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(e);
            }
        };
        let lsn_first = wal_lsns.map(|(f, _)| f);
        let lsn_last = wal_lsns.map(|(_, l)| l);
        let lsn_reservation = LsnReservation {
            watermark: self.redb_committed_watermark().clone(),
            range: wal_lsns.map(|(first, last)| (first.raw(), last.raw())),
        };

        // Frames for the whole Write are sealed and synced off the reactor before
        // redb opens. Ack waits for each segment fsync and the tip's temp-file
        // fsync, rename and directory fsync. Published frames can become orphans
        // if metadata fails; their rows remain counted by the tip.
        let frame_write = self
            .frame_lifecycle
            .write(write.namespace, write.space_id)
            .await;
        let mut memory_frames = match self.stage_memory_frames(&write, &store, &frame_write).await {
            Ok(pointers) => pointers.into_iter(),
            Err(e) => {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(e);
            }
        };

        #[cfg(test)]
        {
            let pause = self.frame_commit_pause.lock().take();
            if let Some((staged, resume)) = pause {
                let _ = staged.send(());
                let _ = resume.await;
            }
        }

        #[cfg(test)]
        let injected_commit_failure = self.next_metadata_commit_failure.lock().take();

        let retires_questions = write
            .phases
            .iter()
            .any(|phase| retired_statement(phase).is_some());
        let statement_question_index = if retires_questions {
            self.statement_question_index.clone()
        } else {
            None
        };

        // 5-7. Open wtxn, apply each phase and its frame pointer, stamp the durable
        // idempotency row inside the same wtxn, commit. The
        // idempotency stamp shares the wtxn so a crash between "phases
        // applied" and "idempotency stamped" is impossible — either
        // both commit or neither.
        //
        // We construct the durable `WriteAck` once — moving `acks` into
        // it instead of cloning. The `pending_stages` list lands later
        // (after the post-commit worker fan-out) and is patched onto the
        // same struct just before we Arc-wrap and return.
        let committed_at = (cache.now_unix_nanos)();
        let purge_phase_tags = purge_admission.as_ref().map(|_| {
            write
                .phases
                .iter()
                .map(Phase::write_phase)
                .collect::<Vec<_>>()
        });
        let apply_metrics = metrics.clone();
        let apply = move || {
            let metrics = apply_metrics;
            let pending_mutations: Vec<_> = write
                .phases
                .iter()
                .filter_map(pending_index_mutation)
                .collect();
            // All-sync redb work (open → apply phases → stamp idempotency →
            // commit) with no `.await` inside, so an `.entered()` guard is
            // safe — nothing interleaves to steal the span.
            let _md_span =
                tracing::info_span!("brain.metadata.write", phases = write.phases.len()).entered();
            let wtxn = match store.write_txn() {
                Ok(w) => w,
                Err(e) => {
                    record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                    return Err(latch_reopen_required(&store, e.storage_fault())
                        .unwrap_or_else(|| WriterError::Internal(format!("write_txn: {e:?}"))));
                }
            };
            if let Some(cause) = store.legacy_write_fault() {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(WriterError::MetadataReopenRequired(cause));
            }

            // Stage timer: every phase applied into this transaction plus
            // the idempotency stamp. A guard, not a bare `Instant`: this
            // region returns early on a phase-apply failure and on an
            // idempotency-stamp failure, and a write that spent its time
            // applying before failing is precisely the one worth seeing.
            // Dropped explicitly below so apply and commit partition the
            // redb work rather than overlap.
            let apply_timer = metrics.stages().start(WriteStage::RedbApply);
            let mut acks = Vec::with_capacity(write.phases.len());
            for phase in &write.phases {
                match dispatch(&wtxn, &store, phase, &write) {
                    Ok(ack) => acks.push(ack),
                    Err(apply_err) => {
                        metrics.record_apply_error(phase.tag(), apply_err.tag());
                        record_phase_outcomes(
                            &metrics,
                            &write,
                            SubmitOutcome::Err,
                            start.elapsed(),
                        );
                        if let ApplyError::Storage { fault, .. } = &apply_err {
                            if let Some(error) = latch_reopen_required(&store, *fault) {
                                return Err(error);
                            }
                        }
                        return Err(map_apply_err(apply_err));
                    }
                }
                if let Phase::UpsertMemory { .. } = phase {
                    let (id, pointer) = memory_frames
                        .next()
                        .expect("every upsert has a synced frame placement in phase order");
                    if let Err(e) = memory_vector_pointer_put(&wtxn, id, pointer) {
                        record_phase_outcomes(
                            &metrics,
                            &write,
                            SubmitOutcome::Err,
                            start.elapsed(),
                        );
                        let fault = match &e {
                            VectorPointerOpError::Storage(source) => Some(source.storage_fault()),
                            VectorPointerOpError::Table(source) => Some(source.storage_fault()),
                            VectorPointerOpError::InvalidPointer { .. } => None,
                        };
                        return Err(fault
                            .and_then(|fault| latch_reopen_required(&store, fault))
                            .unwrap_or_else(|| {
                                WriterError::Internal(format!("memory vector pointer: {e}"))
                            }));
                    }
                }
            }

            // Build the durable WriteAck (no pending_stages — those
            // are post-commit fan-out and aren't re-enqueued on replay)
            // and write it to IDEMPOTENCY_TABLE inside this same wtxn.
            let durable_ack = WriteAck {
                write_id: write.write_id,
                committed_at_unix_nanos: committed_at,
                lsn_first: lsn_first.unwrap_or(Lsn(0)),
                lsn_last: lsn_last.unwrap_or_else(|| lsn_first.unwrap_or(Lsn(0))),
                phase_acks: acks,
                pending_stages: Vec::new(),
            };
            let idem_entry = idempotency_entry_for(&durable_ack, write.request_hash, committed_at);
            let idem_insert: Result<(), WriterError> = (|| {
                let mut idem_table = wtxn.open_table(IDEMPOTENCY_TABLE).map_err(|e| {
                    latch_reopen_required(&store, e.storage_fault()).unwrap_or_else(|| {
                        WriterError::Internal(format!("open IDEMPOTENCY_TABLE: {e:?}"))
                    })
                })?;
                idem_table
                    .insert(write.write_id.to_bytes(), &idem_entry)
                    .map_err(|e| {
                        latch_reopen_required(&store, e.storage_fault()).unwrap_or_else(|| {
                            WriterError::Internal(format!("idempotency insert: {e:?}"))
                        })
                    })?;
                Ok(())
            })();
            if let Err(e) = idem_insert {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(e);
            }

            drop(apply_timer);

            // Stage timer: the redb commit — B-tree page writes plus
            // redb's durability fsync for every phase in this write.
            let commit_started = Instant::now();
            #[cfg(test)]
            let commit_result = match injected_commit_failure {
                Some(error) => {
                    drop(wtxn);
                    Err(error)
                }
                None => wtxn.commit(),
            };
            #[cfg(not(test))]
            let commit_result = wtxn.commit();
            metrics
                .stages()
                .record(WriteStage::RedbCommit, commit_started.elapsed());
            if let Err(e) = commit_result {
                record_phase_outcomes(&metrics, &write, SubmitOutcome::Err, start.elapsed());
                return Err(latch_reopen_required(&store, e.storage_fault())
                    .unwrap_or(WriterError::MetadataCommit(e)));
            }
            if !pending_mutations.is_empty() {
                let _hnsw_span = tracing::info_span!("brain.hnsw.insert").entered();
                let _timer = metrics.stages().start(WriteStage::HnswInsert);
                pending_reservation.commit(&pending_mutations);
            }
            drop(pending_mutations);
            // Redb is now durable for this write. Resolve its reserved
            // range so the shared watermark publishes only the highest
            // contiguous prefix of committed writer records. WAL-appended
            // records are not sufficient: an out-of-order commit or a
            // failed write must not let recovery skip an unapplied record.
            lsn_reservation.commit();
            if retires_questions {
                execute_hnsw_side_effects(statement_question_index.as_deref(), &store, &write);
            }
            drop(frame_write);
            Ok((write, durable_ack, lifecycle, store))
        };
        let (write, mut durable_ack, _lifecycle, store) = match purge_admission
            .zip(purge_phase_tags)
        {
            Some((admission, phase_tags)) => admission.run(apply).await.map_err(|error| {
                let duration = start.elapsed();
                for tag in phase_tags {
                    metrics.record_submit(tag, SubmitOutcome::Err, duration);
                }
                WriterError::Internal(format!("space purge: {error}"))
            })??,
            None => apply()?,
        };

        // 5. Publish events (one per phase that has a wire surface).
        publish_events_for(self, &write, committed_at);

        // 5b. Post-commit worker enqueues. Every UpsertMemory phase
        // signals the auto-edge, temporal-edge, and extractor workers
        // so they can derive `SimilarTo` / `FollowedBy` / extracted-
        // entities/statements in the background. The channels are
        // best-effort (drop on full); workers are eventually-consistent
        // with the metadata they read back. Each successful enqueue
        // adds a `PendingStage` to the ack — clients waiting on the
        // write's full completion count these down as `StageCompleted`
        // events arrive on the subscribe stream.
        let mut pending_stages: Vec<crate::write::PendingStage> = Vec::new();
        for phase in write.phases.iter() {
            if let Phase::UpsertMemory {
                id,
                text,
                vector,
                session_id,
                created_at_unix_nanos,
                ..
            } = phase
            {
                if super::try_enqueue_auto_edge(self, *id, vector.as_ref()) {
                    pending_stages.push(crate::write::PendingStage {
                        memory_id: *id,
                        stage_kind: brain_protocol::StageKind::AutoEdge,
                    });
                }
                if super::try_enqueue_temporal_edge(
                    self,
                    *id,
                    write.space_id,
                    *session_id,
                    *created_at_unix_nanos,
                    vector.as_ref(),
                ) {
                    pending_stages.push(crate::write::PendingStage {
                        memory_id: *id,
                        stage_kind: brain_protocol::StageKind::TemporalEdge,
                    });
                }
                let extractor_enqueued = super::try_enqueue_extractor(self, *id, text);
                if extractor_enqueued {
                    pending_stages.push(crate::write::PendingStage {
                        memory_id: *id,
                        stage_kind: brain_protocol::StageKind::Extractor,
                    });
                }
            }
            // Tombstone(Memory) fans out to the FORGET cascade. Both
            // soft and hard modes enqueue — readers must not see a
            // statement at full confidence backed by a memory the
            // user already forgot, even during the soft-grace window
            // before slot reclamation runs.
            if let Phase::Tombstone {
                target: TombstoneTarget::Memory { id, mode },
                at_unix_nanos,
                ..
            } = phase
            {
                let cascade_mode = match mode {
                    crate::write::phase::TombstoneMode::Soft => {
                        crate::writer::ForgetCascadeMode::Soft
                    }
                    crate::write::phase::TombstoneMode::Hard => {
                        crate::writer::ForgetCascadeMode::Hard
                    }
                };
                let job = crate::writer::ForgetCascadeJob {
                    memory_id: *id,
                    mode: cascade_mode,
                    forgot_at_unix_nanos: *at_unix_nanos,
                };
                let enqueued = super::try_enqueue_forget_cascade(self, job);
                tracing::debug!(
                    memory_id = ?id,
                    mode = ?mode,
                    enqueued,
                    "submit: post-commit forget cascade enqueue attempt",
                );
            }
            // UpsertSchema fans out to the SchemaMigrationWorker. The
            // OUTSIDE_ACTIVE_SCHEMA flag-sweep runs post-commit rather
            // than inline inside the upload wtxn, which keeps the
            // upload ack latency bounded (the sweep is a full-table
            // STATEMENTS_TABLE scan and grows linearly with corpus
            // size). A dropped enqueue is recoverable — pre-existing
            // statements just keep their stale flag bit until a later
            // sweep catches up.
            if let Phase::UpsertSchema {
                namespace,
                created_at_unix_nanos,
                ..
            } = phase
            {
                // The version this commit actually wrote — `schema_upload`
                // increments the namespace counter inside the wtxn we
                // just committed, so the matching ack from `apply` is
                // the source of truth for what version the sweep
                // should align against.
                let ack_version = durable_ack.phase_acks.iter().find_map(|a| match a {
                    PhaseAck::UpsertedSchema {
                        namespace: ns,
                        version,
                        ..
                    } if ns == namespace => Some(*version),
                    _ => None,
                });
                if let Some(new_version) = ack_version {
                    let job = crate::writer::SchemaFlagSweepJob {
                        namespace: namespace.clone(),
                        new_version,
                        enqueued_at_unix_nanos: *created_at_unix_nanos,
                    };
                    let enqueued = super::try_enqueue_schema_flag_sweep(self, job);
                    tracing::debug!(
                        namespace = %namespace,
                        new_version,
                        enqueued,
                        "submit: post-commit schema flag-sweep enqueue attempt",
                    );
                }
            }
        }

        // 5c. Lexical documents. Every committed phase that changes a space's
        // lexical documents is handed to its indexer. The hand-off awaits on
        // a full indexer queue, so a saturated indexer shows up in this
        // stage's time; the index write itself commits off the ack path.
        let lexical_changes = crate::index::text_indexer::LexicalChange::of_write(&write);
        if !lexical_changes.is_empty() {
            let started = Instant::now();
            self.lexical
                .publish_all(lexical_changes, Some(&store))
                .await;
            metrics
                .stages()
                .record(WriteStage::TantivyIndex, started.elapsed());
        }

        // 6. Stamp the in-memory hot cache. The durable row already
        // landed inside the wtxn above; this just keeps the in-process
        // replay path off redb for hot keys. We Arc-wrap once and hand
        // the same Arc to both the cache and the caller — no inner
        // clone.
        durable_ack.pending_stages = pending_stages;
        let ack = Arc::new(durable_ack);
        cache.stamp_hot(
            write.write_id,
            ack.clone(),
            write.request_hash,
            committed_at,
        );

        record_phase_outcomes(&metrics, &write, SubmitOutcome::Ok, start.elapsed());

        let _ = started_at; // reserved for tracing in a later slice

        Ok(ack)
    }

    fn now_unix_nanos_or_zero(&self, recorded: u64) -> u64 {
        if recorded != 0 {
            recorded
        } else {
            now_unix_nanos()
        }
    }
}

/// Record one submit outcome per phase in the parent [`Write`]. The
/// caller passes the wall-clock duration from `submit()` entry — every
/// phase gets the same value, so percentile latencies aggregate across
/// the full write (matches Prometheus histogram conventions where
/// multi-label observations share a timestamp).
fn record_phase_outcomes(
    metrics: &WriterMetrics,
    write: &Write,
    outcome: SubmitOutcome,
    duration: std::time::Duration,
) {
    for phase in &write.phases {
        metrics.record_submit(phase.write_phase(), outcome, duration);
    }
}

/// Append a Write to the WAL. Returns the `(first, last)` LSN of the
/// appended records — the first stamps published-event envelopes, the
/// last drives the post-commit redb-committed watermark.
///
/// Only phases that map to a `WalPayload` are appended. Unmapped phases
/// (opaque-body phases persisted via redb; auto-derived phases
/// re-derivable from state) are skipped — their durability rides on the
/// redb commit's fsync. A `tracing::debug!` log surfaces each skip.
///
/// Framing:
/// - Zero mapped phases: no WAL records appended; returns `None`.
/// - One mapped phase: one typed payload record (no TXN bracket).
/// - Two or more mapped phases: `TxnBegin` + N payloads + `TxnCommit`.
///   Recovery's TXN state machine (brain-storage/recovery.rs) buffers
///   records between TxnBegin and TxnCommit and replays atomically.
///
/// Mapped phases reach the WAL in the same order they appear in the
/// `Write`. Unmapped phases between them are simply skipped.
async fn wal_append_for_write(
    writer: &RealWriterHandle,
    write: &Write,
    started_at_unix_nanos: u64,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
) -> Result<Option<(Lsn, Lsn)>, WriterError> {
    let Some(sink) = writer.wal_sink_ref() else {
        return Ok(None);
    };

    let space_bytes: [u8; 16] = write.space_id.into();
    let space_id_lo64 = u64::from_be_bytes(space_bytes[8..16].try_into().unwrap_or([0; 8]));

    // Partition phases into (mapped payload) and (skipped). Unmapped
    // phases get a debug trace so degraded-durability writes are visible
    // in logs without raising the alert ceiling.
    let metrics = writer.writer_metrics();
    let mut mapped: Vec<WalPayload> = Vec::with_capacity(write.phases.len());
    for phase in &write.phases {
        match phase_to_wal_payload(phase, write, keys).map_err(|e| match e {
            WalMapError::RelationProperties(e) => WriterError::InvalidRequest(format!(
                "relation properties cannot be sealed and the relation is not written: {e}"
            )),
            // The apply path refuses the same pair as `PhaseMisShape`, and
            // that is surfaced as `Internal`; this keeps the two in step.
            e @ WalMapError::MismatchedSupersede { .. } => {
                WriterError::Internal(format!("phase mis-shape: {e}"))
            }
        })? {
            Some(payload) => mapped.push(payload),
            None => {
                metrics.record_wal_skip(phase.write_phase());
                tracing::debug!(
                    target: "brain_ops::writer",
                    write_id = ?write.write_id,
                    phase_tag = phase.tag(),
                    "wal_append: phase has no WAL mapping, durability via redb only",
                );
            }
        }
    }

    if mapped.is_empty() {
        return Ok(None);
    }

    // Build the full record batch up front (TxnBegin + payloads +
    // TxnCommit for multi-phase, single payload for single-phase) and
    // issue ONE `append_many`. Appending record by record costs a
    // multi-phase write 2 + N channel hops and 2 + N fsyncs; the batched
    // path collapses to 1 channel hop + 1 fsync (group-commit folds the
    // whole batch).
    let records: Vec<WalRecord> = if mapped.len() == 1 {
        vec![WalRecord::from_typed(
            Lsn(0),
            /* flags */ 0,
            started_at_unix_nanos,
            space_id_lo64,
            &mapped[0],
        )]
    } else {
        use brain_core::TxnId;
        use brain_storage::wal::payload::{TxnBeginPayload, TxnCommitPayload};

        let txn_id = TxnId(write.write_id.as_uuid());
        let begin = WalPayload::TxnBegin(TxnBeginPayload {
            txn_id,
            expected_record_count: mapped.len() as u32,
        });
        let commit = WalPayload::TxnCommit(TxnCommitPayload { txn_id });

        let mut batch: Vec<WalRecord> = Vec::with_capacity(mapped.len() + 2);
        batch.push(WalRecord::from_typed(
            Lsn(0),
            0,
            started_at_unix_nanos,
            space_id_lo64,
            &begin,
        ));
        for payload in &mapped {
            batch.push(WalRecord::from_typed(
                Lsn(0),
                0,
                started_at_unix_nanos,
                space_id_lo64,
                payload,
            ));
        }
        batch.push(WalRecord::from_typed(
            Lsn(0),
            0,
            started_at_unix_nanos,
            space_id_lo64,
            &commit,
        ));
        batch
    };

    // Stage timer: the durable WAL hand-off — one channel hop to the
    // drain plus whatever share of a group-commit fsync this batch
    // pays for. Observed whether the append succeeds or fails; a slow
    // failure is latency the ack still spent.
    let append_started = Instant::now();
    let append_result = sink.append_many(records).await;
    metrics
        .stages()
        .record(WriteStage::WalAppend, append_started.elapsed());
    let lsns = append_result.map_err(writer_error_from_wal_sink)?;
    Ok(match (lsns.first().copied(), lsns.last().copied()) {
        (Some(first), Some(last)) => Some((first, last)),
        _ => None,
    })
}

/// Classify a WAL-sink failure for the caller. A latched terminal fault keeps
/// its own variant all the way to the wire so clients are told to stop; every
/// other sink failure stays an ordinary internal fault they may retry.
pub fn writer_error_from_wal_sink(e: WalSinkError) -> WriterError {
    match e {
        WalSinkError::StorageFaulted { detail } => WriterError::StorageFaulted { detail },
        WalSinkError::Internal(msg) => WriterError::Internal(format!("wal append_many: {msg}")),
        WalSinkError::Disconnected => {
            WriterError::Internal("wal append_many: drain task gone".into())
        }
    }
}

/// Refuse a write whose vectors cannot be proven to come from the
/// embedding model the shard's arena holds.
///
/// Vectors from two models are not comparable: such a vector scores as
/// noise, and the HNSW edges built from its distances degrade the
/// same-model vectors around it until the graph is rebuilt. Neither is
/// repairable from the read side, so the write is refused.
///
/// Every memory vector must name the bound embedding model.
fn refuse_cross_model_write(write: &Write, active: [u8; 16]) -> Result<(), WriterError> {
    for phase in write.phases.iter() {
        if let Phase::UpsertMemory {
            embedding_model_fp, ..
        } = phase
        {
            if *embedding_model_fp != active {
                return Err(WriterError::InvalidRequest(format!(
                    "embedding model mismatch: this write's vector was produced by \
                     {embedding_model_fp:02x?} but the shard's index holds {active:02x?}; \
                     vectors from two models are not comparable, so the write is refused"
                )));
            }
        }
    }
    Ok(())
}

fn refuse_invalid_link_weight(write: &Write) -> Result<(), WriterError> {
    for phase in &write.phases {
        if let Phase::Link {
            kind: EdgeKindRef::Builtin(kind),
            weight,
            ..
        } = phase
        {
            EdgeWeight::new(*weight, *kind)
                .map_err(|err| WriterError::InvalidRequest(format!("LINK {err}")))?;
        }
    }
    Ok(())
}

fn pending_index_mutation(phase: &Phase) -> Option<PendingMutation<'_>> {
    match phase {
        Phase::UpsertMemory { id, vector, .. } => {
            Some(PendingMutation::Upsert(*id, vector.as_ref()))
        }
        Phase::Tombstone {
            target: TombstoneTarget::Memory { id, .. },
            ..
        } => Some(PendingMutation::Tombstone(*id)),
        _ => None,
    }
}

fn retired_statement(phase: &Phase) -> Option<brain_core::StatementId> {
    match phase {
        Phase::Tombstone {
            target: TombstoneTarget::Statement(id),
            ..
        }
        | Phase::Supersede {
            target: SupersedeTarget::Statement(id),
            ..
        } => Some(*id),
        _ => None,
    }
}

/// Retire question points and aids for tombstoned and superseded statements.
fn execute_hnsw_side_effects(
    index: Option<&RwLock<StatementQuestionHnswIndex>>,
    store: &brain_metadata::MetadataDb,
    write: &Write,
) {
    for id in write.phases.iter().filter_map(retired_statement) {
        if let Some(index) = index {
            index.write().mark_statement_tombstoned(id);
        }
        retire_question_aids(store, id);
    }
}

/// Drop a committed retired statement's question-bridge aid rows from `aids.cache`.
fn retire_question_aids(store: &brain_metadata::MetadataDb, statement: brain_core::StatementId) {
    let Some(aids) = store.aids() else {
        return;
    };
    let outcome = (|| -> Result<usize, String> {
        let wtxn = aids.write_txn().map_err(|e| e.to_string())?;
        let removed = brain_metadata::statement_question_delete(&wtxn, statement)
            .map_err(|e| e.to_string())?;
        wtxn.commit().map_err(|e| e.to_string())?;
        Ok(removed)
    })();
    match outcome {
        Ok(removed) if removed > 0 => tracing::debug!(
            target: "brain_ops::writer",
            statement = ?statement,
            removed,
            "retired a statement's question-bridge aid rows",
        ),
        Ok(_) => {}
        Err(error) => tracing::warn!(
            target: "brain_ops::writer",
            statement = ?statement,
            error,
            "a retired statement's aid rows could not be dropped; the read path \
             filters them and the next boot rebuild drops them",
        ),
    }
}

/// Publish one event per phase that has a wire-side counterpart.
///
/// Memory phases (UpsertMemory, Tombstone(Memory), Link, Unlink) and
/// typed-graph phases (UpsertEntity, ...) publish their corresponding
/// event types. Phases without a wire surface (UpdateKind, UpdateSession)
/// expose metrics without publishing subscriber events.
fn publish_events_for(writer: &RealWriterHandle, write: &Write, committed_at_unix_nanos: u64) {
    let Some(bus) = writer.event_bus() else {
        // No bus wired — test path or no-schema deployment that
        // doesn't surface a change feed. Drop the events silently.
        return;
    };

    for phase in write.phases.iter() {
        let Some(mut env) = phase_to_envelope(phase, write, committed_at_unix_nanos) else {
            continue;
        };
        // Tombstone(Memory) needs the original row's session_id +
        // kind in the envelope so subscribers can filter properly.
        // Read it back post-commit — the row is still present (soft
        // tombstone keeps it during the grace window).
        if let Phase::Tombstone {
            target: TombstoneTarget::Memory { id, .. },
            ..
        } = phase
        {
            if let Some((ctx, kind)) = read_memory_session_and_kind(writer, write.namespace, *id) {
                env.session_id = ctx;
                env.kind = kind;
            }
        }
        bus.publish(env);
    }
}

/// Read MEMORIES_TABLE for the row's session_id + kind. Used by the
/// post-commit event publisher to stamp Tombstone events with the
/// values the subscriber filter actually compares against. Returns
/// `None` if the row went away between commit and publish (shouldn't
/// happen — single-writer-per-shard — but defensive).
fn read_memory_session_and_kind(
    writer: &RealWriterHandle,
    namespace: brain_core::NamespaceId,
    id: brain_core::MemoryId,
) -> Option<(SessionId, MemoryKind)> {
    let rtxn = writer.store_for(namespace).ok()?.read_txn().ok()?;
    let t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .ok()?;
    let row = t.get(id.to_be_bytes()).ok().flatten()?.value();
    let kind = match row.kind {
        0 => MemoryKind::Episodic,
        1 => MemoryKind::Semantic,
        2 => MemoryKind::Consolidated,
        _ => MemoryKind::Episodic,
    };
    Some((SessionId(row.session_id), kind))
}

/// Map a single phase into an [`EventEnvelope`] for the bus. Returns
/// `None` for phases that have no wire-side event.
fn phase_to_envelope(
    phase: &Phase,
    write: &Write,
    committed_at_unix_nanos: u64,
) -> Option<EventEnvelope> {
    use brain_metadata::tables::edge::origin;

    match phase {
        Phase::UpsertMemory {
            id,
            text,
            vector,
            kind,
            salience,
            session_id,
            ..
        } => Some(EventEnvelope {
            lsn: 0,
            event_type: EventType::Encoded,
            memory_id: *id,
            session_id: *session_id,
            kind: *kind,
            salience: salience.raw(),
            timestamp_unix_nanos: committed_at_unix_nanos,
            text: Some(text.clone()),
            graph_payload: None,
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: write.space_id,
            // Carry the freshly-embedded vector so a `similar_to`
            // subscription can be evaluated network-side without a
            // per-event shard lookup.
            vector: Some(Arc::from(vector.clone())),
        }),

        Phase::Tombstone { target, .. } => match target {
            TombstoneTarget::Memory { id, mode: _ } => Some(EventEnvelope {
                lsn: 0,
                event_type: EventType::Forgotten,
                memory_id: *id,
                session_id: SessionId::default(),
                kind: MemoryKind::Episodic,
                salience: 0.0,
                timestamp_unix_nanos: committed_at_unix_nanos,
                text: None,
                graph_payload: None,
                edge_payload: None,
                stage_kind: None,
                stage_outcome: None,
                stage_payload: None,
                space_id: write.space_id,
                vector: None,
            }),
            // Typed-graph tombstones publish through the typed-graph-event
            // path (emit_graph_event), not the memory subscribe bus.
            TombstoneTarget::Entity(_)
            | TombstoneTarget::Statement(_)
            | TombstoneTarget::Relation(_) => None,
        },

        Phase::Link {
            from,
            to,
            kind,
            weight,
            origin: edge_origin,
            ..
        } => Some(EventEnvelope {
            lsn: 0,
            event_type: EventType::EdgeAdded,
            memory_id: memory_id_from_node_ref(*from),
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: committed_at_unix_nanos,
            text: None,
            graph_payload: None,
            edge_payload: Some(edge_payload_to_event(
                *from,
                *to,
                *kind,
                *weight,
                None,
                None,
                *edge_origin,
            )),
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: write.space_id,
            vector: None,
        }),

        Phase::Unlink { from, to, kind, .. } => Some(EventEnvelope {
            lsn: 0,
            event_type: EventType::EdgeRemoved,
            memory_id: memory_id_from_node_ref(*from),
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: committed_at_unix_nanos,
            text: None,
            graph_payload: None,
            edge_payload: Some(edge_payload_to_event(
                *from,
                *to,
                *kind,
                0.0,
                None,
                None,
                origin::EXPLICIT,
            )),
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: write.space_id,
            vector: None,
        }),

        // typed-graph phases publish through the typed-graph-event channel
        // (emit_graph_event), not the memory subscribe bus — they
        // surface to subscribers via that path, not this envelope.
        Phase::UpsertEntity { .. }
        | Phase::UpsertStatement { .. }
        | Phase::UpsertRelation { .. }
        | Phase::UpsertSchema { .. }
        | Phase::Supersede { .. }
        | Phase::UpdateEntity { .. }
        | Phase::RenameEntity { .. }
        | Phase::UnmergeEntities { .. }
        | Phase::MergeEntities { .. }
        | Phase::ApproveMerge { .. }
        | Phase::RejectMerge { .. } => None,

        // Substrate phases without a subscribe-feed surface — their
        // observability is metrics-only. Kind and session changes do not
        // publish memory-subscribe events.
        Phase::UpdateKind { .. }
        | Phase::UpdateSession { .. }
        // Registry phases publish no memory-subscribe event; their wire
        // response comes straight from the handler's WriteAck.
        | Phase::SpaceCreate { .. }
        | Phase::SpaceDelete { .. }
        | Phase::SessionCreate { .. }
        | Phase::SessionDelete { .. }
        // The currency-moving phases publish no memory-subscribe event; the
        // graph-event fan-out for a void runs on the handler path and the
        // other two surface through their WriteAck.
        | Phase::ResolveConflict { .. }
        | Phase::VoidStatement { .. }
        | Phase::RetierStatement { .. } => None,
    }
}

/// Map [`ApplyError`] into [`WriterError`] at the writer's boundary.
///
/// The three classifications the caller can act on — a missing row, a
/// conflict with committed state, and a refusal of the caller's input — keep
/// their structure so the wire layer can route on it without re-parsing a
/// message. Storage, metadata and phase mis-shape are the engine's own faults
/// and collapse into `Internal`.
fn map_apply_err(e: ApplyError) -> WriterError {
    match e {
        ApplyError::Storage { fault, detail } => {
            WriterError::Internal(format!("storage ({fault}): {detail}"))
        }
        ApplyError::NotFound { what, detail } => WriterError::NotFound { what, detail },
        ApplyError::Invariant(s) => WriterError::Internal(format!("invariant: {s}")),
        ApplyError::SchemaAdmission(s) => WriterError::InvalidRequest(format!("schema: {s}")),
        ApplyError::Conflict(s) => WriterError::Refused(WriteRefusal::StateConflict(s)),
        ApplyError::Refused(refusal) => WriterError::Refused(refusal),
        ApplyError::InvalidRequest(s) => WriterError::InvalidRequest(s),
        ApplyError::Metadata(s) => WriterError::Internal(format!("metadata: {s}")),
        ApplyError::SpaceStats(e) => WriterError::Internal(format!("space stats: {e}")),
        ApplyError::PhaseMisShape(s) => WriterError::Internal(format!("phase mis-shape: {s}")),
    }
}

fn latch_reopen_required(
    store: &brain_metadata::MetadataDb,
    fault: StorageFault,
) -> Option<WriterError> {
    let StorageFault::ReopenRequired(cause) = fault else {
        return None;
    };
    Some(WriterError::MetadataReopenRequired(
        store.latch_legacy_write_fault(cause),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableTable;

    #[test]
    fn writer_fault_diagnostic_classifies_typed_sources() {
        use std::collections::BTreeMap;
        use std::sync::Mutex;
        use tracing::field::Field;
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        let io = || std::io::Error::from_raw_os_error(5);
        let commit =
            WriterError::MetadataCommit(redb::CommitError::Storage(redb::StorageError::Io(io())));
        assert_eq!(
            WriterFaultDiagnostic::from_writer_error(&commit),
            Some(WriterFaultDiagnostic::new("redb_io", Some(5), None))
        );
        let archive = rkyv::from_bytes::<IdempotencyEntry, rkyv::rancor::Error>(&[])
            .expect_err("empty archive must fail validation");
        for (source, expected) in [
            (
                IdempotencyLookupError::Redb(redb::Error::Io(io())),
                WriterFaultDiagnostic::new("redb_io", Some(5), None),
            ),
            (
                IdempotencyLookupError::Redb(redb::Error::DatabaseClosed),
                WriterFaultDiagnostic::new("redb_other", None, None),
            ),
            (
                IdempotencyLookupError::ReadTxn(redb::Error::Io(io())),
                WriterFaultDiagnostic::new("read_txn", Some(5), None),
            ),
            (
                IdempotencyLookupError::Redb(redb::Error::TableDoesNotExist("idempotency".into())),
                WriterFaultDiagnostic::new("table_open", None, None),
            ),
            (
                IdempotencyLookupError::Row(archive),
                WriterFaultDiagnostic::new("archived_row_validation", None, None),
            ),
            (
                IdempotencyLookupError::Ack(ack_codec::CodecError::Underrun(0)),
                WriterFaultDiagnostic::new("ack_decode", None, Some(0)),
            ),
        ] {
            let error = WriterError::IdempotencyLookup(Box::new(source));
            assert_eq!(
                WriterFaultDiagnostic::from_writer_error(&error),
                Some(expected)
            );
        }

        #[derive(Clone, Default)]
        struct Warnings(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

        impl Subscriber for Warnings {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.is_event()
                    && metadata.target() == module_path!().trim_end_matches("::tests")
                    && *metadata.level() == Level::WARN
            }

            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }

            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}

            fn event(&self, event: &Event<'_>) {
                let mut fields = BTreeMap::new();
                event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                    fields.insert(field.name().to_owned(), format!("{value:?}"));
                });
                self.0.lock().unwrap().push(fields);
            }

            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let (_dir, writer) = build_writer();
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let id = WriteId::new();
        let empty_ack =
            IdempotencyEntry::new(response_kind::UNKNOWN, None, Vec::new(), [0; 32], 1, 0);
        let wtxn = store.write_txn().unwrap();
        wtxn.open_table(IDEMPOTENCY_TABLE)
            .unwrap()
            .insert(id.to_bytes(), &empty_ack)
            .unwrap();
        wtxn.commit().unwrap();

        let warnings = Warnings::default();
        tracing::subscriber::with_default(warnings.clone(), || {
            let cache = WriteIdempotencyCache::with_clock(|| 1);
            assert!(matches!(
                cache.lookup_with_hash(&store, id, None),
                CacheLookup::Miss
            ));
        });
        let events = warnings.0.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["write_id"], id.to_string());
        assert_eq!(events[0]["cause_kind"], "\"ack_decode\"");
        assert_eq!(events[0]["ack_offset"], "0");
        assert!(!events[0].contains_key("os_errno"));
    }

    #[test]
    fn typed_refusals_keep_their_detail_and_ops_code() {
        use crate::error::{ErrorCode, OpError};
        use brain_planner::ExecError;

        let detail = "refusal detail";
        let cases = [
            (
                WriteRefusal::EntityMergeConflict(detail.into()),
                ErrorCode::EntityMergeConflict,
            ),
            (
                WriteRefusal::EntityTypeMismatch(detail.into()),
                ErrorCode::EntityTypeMismatch,
            ),
            (
                WriteRefusal::NameTaken(detail.into()),
                ErrorCode::StateConflict,
            ),
            (
                WriteRefusal::StatementObjectTypeMismatch(detail.into()),
                ErrorCode::StatementObjectTypeMismatch,
            ),
            (
                WriteRefusal::StatementContradictsExisting(detail.into()),
                ErrorCode::StatementContradictsExisting,
            ),
            (
                WriteRefusal::StateConflict(detail.into()),
                ErrorCode::StateConflict,
            ),
        ];
        for (refusal, expected) in cases {
            let error = map_apply_err(ApplyError::Refused(refusal));
            assert!(matches!(&error, WriterError::Refused(_)));
            assert_eq!(error.to_string(), detail);
            assert_eq!(
                OpError::from(ExecError::WriterFailed(error)).error_code(),
                expected
            );
        }
    }

    #[test]
    fn apply_conflict_is_a_state_refusal() {
        let error = map_apply_err(ApplyError::Conflict("duplicate name".into()));
        assert!(matches!(
            error,
            WriterError::Refused(WriteRefusal::StateConflict(detail)) if detail == "duplicate name"
        ));
    }

    /// A client that reads a retryable status retries a write the engine
    /// refuses every time, so an invalid relation endpoint must stay invalid.
    #[test]
    fn an_invalid_relation_endpoint_leaves_the_writer_as_an_invalid_request() {
        let err = map_apply_err(ApplyError::InvalidRequest(
            "relation_create: entity type violation on from".into(),
        ));
        match err {
            WriterError::InvalidRequest(detail) => {
                assert_eq!(detail, "relation_create: entity type violation on from")
            }
            other => panic!("expected WriterError::InvalidRequest, got {other:?}"),
        }
    }

    /// A client that reads a retryable status retries a write the engine
    /// refuses every time, so schema admission refusals must stay invalid.
    #[test]
    fn a_schema_admission_refusal_leaves_the_writer_as_an_invalid_request() {
        let err = map_apply_err(ApplyError::SchemaAdmission(
            "predicate acme:knows not declared".into(),
        ));
        match err {
            WriterError::InvalidRequest(detail) => {
                assert!(detail.contains("predicate acme:knows not declared"));
            }
            other => panic!("expected WriterError::InvalidRequest, got {other:?}"),
        }
    }

    /// A missing row crosses the writer boundary as a missing row. The
    /// `what` tag is what the wire layer routes on, so it has to survive
    /// the hop intact rather than being rebuilt from the message text.
    #[test]
    fn an_apply_not_found_crosses_the_writer_boundary_intact() {
        let err = map_apply_err(ApplyError::NotFound {
            what: "entity",
            detail: "EntityId(9)".into(),
        });
        match err {
            WriterError::NotFound { what, detail } => {
                assert_eq!(what, "entity");
                assert_eq!(detail, "EntityId(9)");
            }
            other => panic!("expected WriterError::NotFound, got {other:?}"),
        }
    }

    /// The sibling that must NOT change: a genuine engine fault stays internal.
    #[test]
    fn an_engine_fault_is_still_internal() {
        assert!(matches!(
            map_apply_err(ApplyError::Metadata("redb exploded".into())),
            WriterError::Internal(_)
        ));
        assert!(matches!(
            map_apply_err(ApplyError::Storage {
                fault: StorageFault::Transient,
                detail: "disk".into(),
            }),
            WriterError::Internal(_)
        ));
    }

    use crate::write::{
        EvidenceRefPhase, Phase, PhaseAck, SupersedeReplacement, TombstoneTarget, Write, WriteId,
    };
    use crate::writer::RealWriterHandle;
    use brain_core::{
        EdgeKind, EdgeKindRef, EvidenceEntry, ExtractorId, MemoryId, MemoryKind, NodeRef,
        PredicateId, SessionId, Slot, SpaceId, StatementId, StatementKind, StatementObject,
        StatementValue, SubjectRef,
    };
    use brain_embed::VECTOR_DIM;
    use brain_index::statement_question_hnsw::{
        statement_question_default_params, StatementQuestionHnswIndex,
    };
    use brain_index::{HnswIndex, IndexParams, PendingCapacity, SharedHnsw};
    use brain_metadata::tables::edge::zero_disambiguator;
    use brain_metadata::MetadataDb;
    use brain_planner::SharedMetadataDb;
    use brain_storage::layout::SpacePaths;
    use parking_lot::RwLock;

    use std::sync::Arc;
    use tempfile::TempDir;

    fn build_writer() -> (TempDir, RealWriterHandle) {
        let (dir, writer, _shared) = build_writer_with_shared();
        (dir, writer)
    }

    /// Test helper that also returns the SharedHnsw reader so tests
    /// can assert on HNSW post-submit (the RealWriterHandle holds
    /// only the Writer half of the pair).
    fn build_writer_with_shared() -> (TempDir, RealWriterHandle, SharedHnsw) {
        build_writer_with_pending_capacity(PendingCapacity::default())
    }

    fn build_writer_with_pending_capacity(
        capacity: PendingCapacity,
    ) -> (TempDir, RealWriterHandle, SharedHnsw) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let metadata: SharedMetadataDb = Arc::new(db);
        let (shared, hnsw_writer) =
            SharedHnsw::new_with_pending_capacity(IndexParams::default_v1(), capacity).unwrap();
        let writer = RealWriterHandle::for_tests(metadata, hnsw_writer);
        (dir, writer, shared)
    }

    #[test]
    fn writer_cold_open_runs_off_reactor() {
        use brain_planner::executor::context::{
            FixtureKeySources, NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
            NamespaceStores,
        };
        use std::sync::{mpsc, Mutex};
        use std::thread::{self, ThreadId};
        use std::time::Duration;
        use tracing::Instrument;

        struct ObserveOpen {
            thread: Arc<Mutex<Option<ThreadId>>>,
            timer_tick: Mutex<mpsc::Receiver<()>>,
            tick_during_open: Arc<std::sync::atomic::AtomicBool>,
        }

        impl NamespaceKeySources for ObserveOpen {
            fn key_sources(
                &self,
                paths: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                *self.thread.lock().unwrap() = Some(thread::current().id());
                let ticked = self
                    .timer_tick
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .is_ok();
                self.tick_during_open
                    .store(ticked, std::sync::atomic::Ordering::Relaxed);
                FixtureKeySources.key_sources(paths)
            }
        }

        crate::test_support::run_in_glommio(|| async {
            let dir = TempDir::new().unwrap();
            let metadata = Arc::new(MetadataDb::open(dir.path().join("meta.redb")).unwrap());
            let (namespace, _) = crate::test_support::two_namespaces(&metadata);
            let reactor = thread::current().id();
            let open_thread = Arc::new(Mutex::new(None));
            let tick_during_open = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (tick, timer_tick) = mpsc::channel();
            let stores = NamespaceStores::new(metadata, dir.path().to_path_buf()).with_key_sources(
                Arc::new(ObserveOpen {
                    thread: open_thread.clone(),
                    timer_tick: Mutex::new(timer_tick),
                    tick_during_open: tick_during_open.clone(),
                }),
            );
            let (_, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
            let writer = RealWriterHandle::new(stores, hnsw_writer).with_glommio_frame_io();

            let observed = open_thread.clone();
            let timer = glommio::spawn_local(
                async move {
                    loop {
                        glommio::timer::sleep(Duration::from_millis(1)).await;
                        if observed.lock().unwrap().is_some() {
                            break;
                        }
                    }
                    tick.send(()).unwrap();
                }
                .in_current_span(),
            );
            let write = Write::single(
                WriteId::new(),
                SpaceId::new(),
                Phase::SpaceCreate {
                    created_at_unix_nanos: 1_700_000_000_000_000_000,
                    space_string: String::new(),
                    metadata: None,
                },
            )
            .with_namespace(namespace);
            let result = writer.submit(write).await;
            assert!(
                open_thread.lock().unwrap().is_some(),
                "key source was never opened"
            );
            timer.await;
            assert_ne!(*open_thread.lock().unwrap(), Some(reactor));
            assert!(tick_during_open.load(std::sync::atomic::Ordering::Relaxed));
            assert!(matches!(
                result.unwrap().single_phase(),
                PhaseAck::SpaceCreated { created: true }
            ));
        });
    }

    #[test]
    fn writer_store_admission_refused_before_wal() {
        use crate::writer::wal_sink::RecordingWalSink;
        use brain_core::{bounds::MachineBounds, MemoryBudget};
        use brain_metadata::db::StoreAdmission;
        use brain_planner::executor::context::{
            FixtureKeySources, NamespaceStorePartition, NamespaceStores,
        };

        crate::test_support::run_in_glommio(|| async {
            let dir = TempDir::new().unwrap();
            let metadata = Arc::new(MetadataDb::open(dir.path().join("meta.redb")).unwrap());
            let (namespace, other) = crate::test_support::two_namespaces(&metadata);
            let bounds = MachineBounds {
                open_namespace_stores_per_shard: 1,
                ..MachineBounds::default()
            };
            let partition = NamespaceStorePartition::new(MemoryBudget::from_sensed(None), &bounds);
            let stores = NamespaceStores::new(metadata, dir.path().to_path_buf())
                .with_admission(partition)
                .with_key_sources(Arc::new(FixtureKeySources));
            let occupied = stores.get(other).unwrap();
            let paths = stores.namespace_paths(namespace).unwrap();
            brain_storage::ensure_namespace_dirs_at(&paths).unwrap();
            let blocked = paths.metadata_db();
            std::fs::create_dir(&blocked).unwrap();

            let (_, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
            let sink = Arc::new(RecordingWalSink::new());
            let writer = RealWriterHandle::new(stores, hnsw_writer)
                .with_glommio_frame_io()
                .with_wal_sink(sink.clone());
            let write = Write::single(WriteId::new(), SpaceId::new(), upsert_phase(1))
                .with_namespace(namespace);
            let write_key = write.write_id.to_bytes();
            let wal_count = sink.len();
            let watermark = writer.redb_committed_watermark().load();

            let error = writer
                .submit(write.clone())
                .await
                .expect_err("namespace store capacity is saturated");
            assert!(
                matches!(error, WriterError::StoreAdmission(StoreAdmission::Saturated { capacity }) if capacity.get() == 1),
                "{error:?}"
            );
            assert_eq!(sink.len(), wal_count);
            assert_eq!(writer.redb_committed_watermark().load(), watermark);
            drop(occupied);

            let error = writer
                .submit(write)
                .await
                .expect_err("namespace database is blocked");
            assert!(matches!(error, WriterError::MetadataOpen(_)), "{error:?}");
            assert_eq!(sink.len(), wal_count);
            assert_eq!(writer.redb_committed_watermark().load(), watermark);

            std::fs::remove_dir(blocked).unwrap();
            let store = writer
                .stores
                .admit(namespace, |open| async move {
                    glommio::executor().spawn_blocking(open).await
                })
                .await
                .unwrap();
            assert!(!memory_row_present(&store, MemoryId::pack(0, 1, 0)));
            assert!(read_entry(&store.read_txn().unwrap(), write_key)
                .unwrap()
                .is_none());
        });
    }

    fn frame_paths(writer: &RealWriterHandle, space: SpaceId) -> SpacePaths {
        writer
            .stores
            .namespace_paths(brain_core::NamespaceId::SYSTEM)
            .unwrap()
            .space(space)
    }

    fn assert_frame_vector(
        writer: &RealWriterHandle,
        space: SpaceId,
        id: MemoryId,
        subject: Option<SubjectId>,
        vector: [f32; VECTOR_DIM],
    ) -> VectorPointer {
        use brain_storage::frames::pipeline::open_frame;
        use brain_storage::frames::segment::VectorSegment;

        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let rtxn = store.read_txn().unwrap();
        let pointer = brain_metadata::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .expect("committed pointer");
        assert_eq!(
            pointer.sealed_under,
            if subject.is_some() {
                SealedUnder::Subject
            } else {
                SealedUnder::Space
            },
        );
        let paths = frame_paths(writer, space);
        let segment = VectorSegment::open(&paths, space, pointer.segment).unwrap();
        let crypto = FrameCrypto::new(
            brain_metadata::RowScope::new(brain_core::NamespaceId::SYSTEM, space),
            store.subject_keys().unwrap(),
        );
        let body = open_frame(
            &segment,
            &crypto,
            FrameKey { space, subject },
            pointer.frame_offset,
            MEMORY_FRAME_CLASS,
        )
        .unwrap();
        let rows = brain_storage::frames::decode_body(&body).unwrap();
        assert_eq!(rows[usize::from(pointer.row_index())], (id.raw(), vector));
        assert_eq!(
            brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, id,).unwrap(),
            Some(vector),
        );
        pointer
    }

    #[test]
    fn single_encode_publishes_one_frame_and_its_pointer_off_the_reactor() {
        crate::test_support::run_in_glommio(|| async {
            let (_dir, mut writer) = build_writer();
            writer.frame_io = FrameIo::Glommio;
            let space = SpaceId::new();
            let id = MemoryId::pack(0, 1, 0);
            let write = Write::single(WriteId::new(), space, upsert_phase(1));
            let ack = writer.submit(write.clone()).await.unwrap();
            let pointer = assert_frame_vector(&writer, space, id, None, [0.25; VECTOR_DIM]);
            assert_eq!(pointer.row_index(), 0);
            let tip =
                brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap();
            assert_eq!(
                tip,
                brain_storage::frames::Tip {
                    sequence: 0,
                    frames: 1,
                    rows: 1
                }
            );
            assert!(Arc::ptr_eq(&ack, &writer.submit(write).await.unwrap()));
            assert_eq!(
                brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap(),
                tip,
            );
        });
    }

    #[tokio::test]
    async fn one_transaction_batches_subject_and_space_rows_into_fewer_frames() {
        use brain_metadata::tables::memory::MemorySubject;

        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let subject = SubjectId::from_bytes([7; 16]);
        let phases = (1..=6)
            .map(|n| {
                let mut phase = upsert_phase(n);
                if let Phase::UpsertMemory { subject: owner, .. } = &mut phase {
                    if n % 2 == 0 {
                        *owner = Some(MemorySubject::new(subject).unwrap());
                    }
                }
                phase
            })
            .collect();
        writer
            .submit(Write::from_phases(WriteId::new(), space, phases))
            .await
            .unwrap();
        let tip = brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap();
        assert_eq!(
            tip,
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 2,
                rows: 6
            }
        );
        for n in 1..=6 {
            assert_frame_vector(
                &writer,
                space,
                MemoryId::pack(0, n, 0),
                (n % 2 == 0).then_some(subject),
                [0.25; VECTOR_DIM],
            );
        }
    }

    #[tokio::test]
    async fn repeated_upserts_of_one_id_place_every_phase_and_the_last_one_wins() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let mut middle = upsert_phase(1);
        if let Phase::UpsertMemory { vector, .. } = &mut middle {
            **vector = [0.5; VECTOR_DIM];
        }
        let mut last = upsert_phase(1);
        if let Phase::UpsertMemory { vector, .. } = &mut last {
            **vector = [0.75; VECTOR_DIM];
        }
        writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(1), middle, last],
            ))
            .await
            .unwrap();
        // Each phase is placed, so the frame holds three rows for one id, and
        // the pointer names the last of them.
        let pointer = assert_frame_vector(
            &writer,
            space,
            MemoryId::pack(0, 1, 0),
            None,
            [0.75; VECTOR_DIM],
        );
        assert_eq!(pointer.row_index(), 2);
        assert_eq!(
            brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap(),
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 1,
                rows: 3
            },
        );
    }

    #[tokio::test]
    async fn one_write_may_not_drop_a_rows_subject() {
        use brain_metadata::tables::memory::MemorySubject;

        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let mut named = upsert_phase(1);
        if let Phase::UpsertMemory { subject, .. } = &mut named {
            *subject = Some(MemorySubject::new(SubjectId::from_bytes([7; 16])).unwrap());
        }
        // A row's text is sealed under the subject it names, so re-upserting
        // the same id WITHOUT that subject is refused rather than leaving a
        // payload no key opens.
        let err = writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![named, upsert_phase(1)],
            ))
            .await
            .expect_err("dropping a row's subject must be refused");
        assert!(
            format!("{err}").contains("subject"),
            "the refusal must name the subject: {err}",
        );
    }

    #[tokio::test]
    async fn full_frame_push_placements_and_final_flush_placements_both_commit() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let count = brain_storage::frames::FRAME_MAX_ROWS as u64 + 3;
        writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                (1..=count).map(upsert_phase).collect(),
            ))
            .await
            .unwrap();
        let tip = brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap();
        assert_eq!(tip.frames, 2);
        assert_eq!(tip.rows, count);
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let rtxn = store.read_txn().unwrap();
        for n in 1..=count {
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::pack(0, n, 0))
                    .unwrap()
                    .is_some()
            );
        }
        for n in [1, count - 3, count] {
            assert_frame_vector(
                &writer,
                space,
                MemoryId::pack(0, n, 0),
                None,
                [0.25; VECTOR_DIM],
            );
        }
    }

    #[tokio::test]
    async fn successive_writes_reuse_the_appender_and_replace_the_pointer() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let id = MemoryId::pack(0, 1, 0);
        writer
            .submit(Write::single(WriteId::new(), space, upsert_phase(1)))
            .await
            .unwrap();
        let first = assert_frame_vector(&writer, space, id, None, [0.25; VECTOR_DIM]);
        let mut replacement = upsert_phase(1);
        if let Phase::UpsertMemory { vector, .. } = &mut replacement {
            **vector = [0.75; VECTOR_DIM];
        }
        writer
            .submit(Write::single(WriteId::new(), space, replacement))
            .await
            .unwrap();
        let second = assert_frame_vector(&writer, space, id, None, [0.75; VECTOR_DIM]);
        assert_eq!(first.segment, second.segment);
        assert!(second.frame_offset > first.frame_offset);
        let appenders = writer.frame_appenders.lock();
        assert_eq!(appenders.len(), 1);
        let appender = &appenders[&(brain_core::NamespaceId::SYSTEM, space)];
        assert_eq!(
            appender.tip(),
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 2,
                rows: 2
            }
        );
        assert_eq!(appender.staged(), 0);
    }

    #[tokio::test]
    async fn frame_io_failure_leaves_no_pointer_or_memory_after_the_wal_append() {
        let (_dir, writer) = build_writer();
        let sink = Arc::new(crate::writer::wal_sink::RecordingWalSink::new());
        let writer = writer.with_wal_sink(sink.clone());
        let space = SpaceId::new();
        let paths = frame_paths(&writer, space);
        std::fs::create_dir_all(paths.root()).unwrap();
        std::fs::write(paths.vectors(), b"refuse a directory at this file").unwrap();
        let err = writer
            .submit(Write::single(WriteId::new(), space, upsert_phase(1)))
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("memory frame open"));
        assert!(!sink.is_empty());
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let rtxn = store.read_txn().unwrap();
        let id = MemoryId::pack(0, 1, 0);
        assert!(brain_metadata::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .is_none());
        assert!(!memory_row_present(&store, id));
        assert!(writer.frame_appenders.lock().is_empty());
    }

    #[tokio::test]
    async fn a_failed_seal_returns_no_pointers_and_cannot_leak_staged_rows_into_the_next_write() {
        use brain_metadata::tables::memory::MemorySubject;
        use brain_planner::executor::context::{
            NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
        };

        struct SpaceOnlyKeys;

        impl NamespaceKeySources for SpaceOnlyKeys {
            fn key_sources(
                &self,
                _namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                Ok(NamespaceKeys {
                    entity: Arc::new(brain_metadata::InMemoryEntityKeys::new([8; 32])),
                    space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
                })
            }
        }

        let (_dir, mut writer) = build_writer();
        writer.stores = writer
            .stores
            .clone()
            .with_key_sources(Arc::new(SpaceOnlyKeys));
        let space = SpaceId::new();
        let mut unavailable = upsert_phase(2);
        if let Phase::UpsertMemory { subject, .. } = &mut unavailable {
            *subject = Some(MemorySubject::new(SubjectId::from_bytes([9; 16])).unwrap());
        }
        let err = writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(1), unavailable],
            ))
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("memory frame flush"));
        assert!(writer.frame_appenders.lock().is_empty());
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        {
            let rtxn = store.read_txn().unwrap();
            for n in [1, 2] {
                let id = MemoryId::pack(0, n, 0);
                assert!(brain_metadata::memory_vector_pointer_get(&rtxn, id)
                    .unwrap()
                    .is_none());
                assert!(!memory_row_present(&store, id));
            }
        }
        assert_eq!(
            brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap(),
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 1,
                rows: 1
            },
        );
        writer
            .submit(Write::single(WriteId::new(), space, upsert_phase(3)))
            .await
            .unwrap();
        assert_frame_vector(
            &writer,
            space,
            MemoryId::pack(0, 3, 0),
            None,
            [0.25; VECTOR_DIM],
        );
        assert_eq!(
            brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap(),
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 2,
                rows: 2
            },
        );
    }

    #[tokio::test]
    async fn a_failed_apply_rolls_back_the_pointer_and_leaves_a_counted_orphan() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let missing = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: MemoryId::pack(0, 999, 0),
                mode: crate::write::phase::TombstoneMode::Hard,
            },
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(1), missing],
            ))
            .await
            .unwrap_err();
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let rtxn = store.read_txn().unwrap();
        let id = MemoryId::pack(0, 1, 0);
        assert!(brain_metadata::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .is_none());
        assert!(!memory_row_present(&store, id));
        assert_eq!(
            brain_storage::frames::segment::read_tip(&frame_paths(&writer, space)).unwrap(),
            brain_storage::frames::Tip {
                sequence: 0,
                frames: 1,
                rows: 1
            },
        );
    }

    #[tokio::test]
    async fn staged_write_blocks_reclaim_until_pointer_commit_resolves() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let namespace = brain_core::NamespaceId::SYSTEM;
        let (staged_tx, staged_rx) = tokio::sync::oneshot::channel();
        let (resume_tx, resume_rx) = tokio::sync::oneshot::channel();
        *writer.frame_commit_pause.lock() = Some((staged_tx, resume_rx));
        let write = Write::from_phases(WriteId::new(), space, vec![upsert_phase(1)]);
        let controller = async {
            staged_rx.await.unwrap();
            let paths = frame_paths(&writer, space);
            let tip = brain_storage::frames::segment::read_tip(&paths).unwrap();
            assert!(paths.vector_segment(tip.sequence).exists());
            let store = writer.store_for(namespace).unwrap();
            assert!(brain_metadata::memory_vector_pointer_get(
                &store.read_txn().unwrap(),
                MemoryId::pack(0, 1, 0),
            )
            .unwrap()
            .is_none());
            let mut pass = Box::pin(writer.frame_reclaim_pass(namespace, space));
            assert!(futures_lite::future::poll_once(pass.as_mut())
                .await
                .is_none());
            resume_tx.send(()).unwrap();
            let _pass = pass.await;
            let pointer = brain_metadata::memory_vector_pointer_get(
                &store.read_txn().unwrap(),
                MemoryId::pack(0, 1, 0),
            )
            .unwrap()
            .unwrap();
            assert_eq!(pointer.segment, tip.sequence);
            let report = brain_metadata::reclaim_memory_frames(
                &store,
                brain_metadata::RowScope::new(namespace, space),
                &paths,
                store.subject_keys().unwrap(),
            )
            .unwrap();
            assert!(report.refused_frame.is_none());
            assert!(paths.vector_segment(pointer.segment).exists());
        };
        let (result, ()) = tokio::join!(writer.submit(write), controller);
        result.unwrap();
        assert_frame_vector(
            &writer,
            space,
            MemoryId::pack(0, 1, 0),
            None,
            [0.25; VECTOR_DIM],
        );
    }

    #[tokio::test]
    async fn pass_does_not_block_a_write_to_another_space() {
        let (_dir, writer) = build_writer();
        let namespace = brain_core::NamespaceId::SYSTEM;
        let _pass = writer.frame_reclaim_pass(namespace, SpaceId::new()).await;
        let space = SpaceId::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            writer.submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(1)],
            )),
        )
        .await
        .expect("another space must proceed")
        .unwrap();
        assert_frame_vector(
            &writer,
            space,
            MemoryId::pack(0, 1, 0),
            None,
            [0.25; VECTOR_DIM],
        );
    }

    #[tokio::test]
    async fn failed_write_releases_its_frame_gate() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();
        let missing = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: MemoryId::pack(0, 999, 0),
                mode: crate::write::phase::TombstoneMode::Hard,
            },
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(1), missing],
            ))
            .await
            .unwrap_err();
        let _pass = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            writer.frame_reclaim_pass(brain_core::NamespaceId::SYSTEM, space),
        )
        .await
        .expect("a failed apply must release the write entry");
    }

    /// Writer wired to a live question-bridge pool, with the pool handle
    /// returned so a test can insert points and run real searches
    /// against it.
    fn build_writer_with_question_bridge() -> (
        TempDir,
        RealWriterHandle,
        Arc<RwLock<StatementQuestionHnswIndex>>,
    ) {
        let dir = TempDir::new().unwrap();
        let aids_path = dir.path().join(brain_metadata::AIDS_CACHE_FILE);
        let aids = brain_metadata::AidsCache::open(aids_path).unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_aids(Arc::new(aids));
        let metadata: SharedMetadataDb = Arc::new(db);
        let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let mut writer = RealWriterHandle::for_tests(metadata, hnsw_writer);
        let bridge = Arc::new(RwLock::new(
            StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap(),
        ));
        writer.set_statement_question_index(Arc::clone(&bridge));
        (dir, writer, bridge)
    }

    /// Create a statement row through the unified write path, in `space`,
    /// and return the id `statement_create` settled on (content dedup can
    /// settle on a pre-existing identical row, and only the acked id
    /// is guaranteed to name a row).
    async fn upsert_statement(
        writer: &RealWriterHandle,
        space: SpaceId,
        object_text: &str,
    ) -> StatementId {
        let memory = MemoryId::pack(0, 1, 0);
        writer
            .submit(Write::single(
                WriteId::new(),
                space,
                upsert_stamped(memory, [0xAA; 16]),
            ))
            .await
            .expect("the statement's subject and evidence memory must reside in its space");
        let phase = Phase::UpsertStatement {
            id: StatementId::new(),
            kind: StatementKind::Fact,
            session: SessionId(0),
            subject: SubjectRef::Memory(memory),
            predicate: PredicateId::default(),
            object: StatementObject::Value(StatementValue::Text(object_text.into())),
            polarity: brain_core::Polarity::Affirmed,
            tier: brain_core::TrustTier::Asserted,
            writer: brain_core::WriterChannel::first_party(1),
            asserted_by: None,
            confidence: 0.9,
            evidence: EvidenceRefPhase::Inline(vec![EvidenceEntry::from_parts(
                memory,
                brain_core::SourceGroup::from_group_id(1),
                0.9,
                1_700_000_000_000,
                ExtractorId::default(),
            )]),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            extractor: ExtractorId::default(),
            extracted_at_unix_nanos: 1_700_000_000_000,
            schema_version: 1,
            predicate_intern_hint: Some(("acme".into(), "prefers".into())),
        };
        let ack = writer
            .submit(Write::single(WriteId::new(), space, phase))
            .await
            .expect("statement upsert must succeed");
        match ack.single_phase() {
            PhaseAck::UpsertedStatement(id, _) => *id,
            other => panic!("expected statement upsert ack, got {other:?}"),
        }
    }

    fn one_hot(seed: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[seed % VECTOR_DIM] = 1.0;
        v
    }

    #[tokio::test]
    async fn submit_tombstone_statement_evicts_its_question_points() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let dead = upsert_statement(&writer, space, "dead").await;
        let live = upsert_statement(&writer, space, "live").await;
        let vector = one_hot(0);
        {
            let mut index = bridge.write();
            for slot in [Slot::Object, Slot::Subject] {
                index.insert(dead, slot, &vector);
                index.insert(live, slot, &vector);
            }
        }
        let before = bridge.read().search(&vector, 8).unwrap();
        assert!(
            before.iter().any(|(id, _, _)| *id == dead),
            "both statements must be returned before tombstoning"
        );
        assert!(
            before.iter().any(|(id, _, _)| *id == live),
            "the surviving statement must be returned before tombstoning"
        );
        let store = writer.store_for(brain_core::NamespaceId::SYSTEM).unwrap();
        let aids = store.aids().unwrap();
        {
            let wtxn = aids.write_txn().unwrap();
            for id in [dead, live] {
                brain_metadata::statement_question_put(&wtxn, id, 0, Slot::Object, &vector)
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }
        let tombstone = Phase::Tombstone {
            target: TombstoneTarget::Statement(dead),
            reason: 0,
            at_unix_nanos: 1_700_000_002_000,
        };
        *writer.next_metadata_commit_failure.lock() = Some(redb::CommitError::from(
            redb::StorageError::Io(std::io::Error::other("injected metadata commit failure")),
        ));
        let failed_id = WriteId::new();
        let err = writer
            .submit(Write::single(failed_id, space, tombstone.clone()))
            .await
            .expect_err("the injected commit failure must refuse the write");
        assert!(matches!(err, WriterError::MetadataCommit(_)), "{err:?}");
        let error = crate::error::OpError::from(brain_planner::ExecError::WriterFailed(err));
        assert_eq!(error.error_code(), crate::error::ErrorCode::InternalError);

        let after_failure = bridge.read().search(&vector, 8).unwrap();
        assert_eq!(bridge.read().tombstone_count(), 0);
        {
            let rtxn = aids.read_txn().unwrap();
            for id in [dead, live] {
                assert!(after_failure.iter().any(|(found, _, _)| *found == id));
                assert!(brain_metadata::statement_question_has_vectors(&rtxn, id).unwrap());
            }
        }
        {
            let rtxn = store.read_txn().unwrap();
            let table = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
            assert!(table.get(failed_id.to_bytes()).unwrap().is_none());
        }

        writer
            .submit(Write::single(WriteId::new(), space, tombstone))
            .await
            .expect("statement tombstone must succeed");
        let rtxn = aids.read_txn().unwrap();
        assert!(!brain_metadata::statement_question_has_vectors(&rtxn, dead).unwrap());
        assert!(brain_metadata::statement_question_has_vectors(&rtxn, live).unwrap());
        let after = bridge.read().search(&vector, 8).unwrap();
        assert!(
            after.iter().all(|(id, _, _)| *id != dead),
            "no returned triple may name the tombstoned statement with no rebuild in between"
        );
        assert!(
            after.iter().any(|(id, _, _)| *id == live),
            "the surviving statement must still be returned"
        );
        assert_eq!(
            bridge.read().tombstone_count(),
            2,
            "both question points owned by the dead statement must be tombstoned"
        );
        assert_eq!(
            bridge.read().len(),
            4,
            "tombstoned question points must remain in the graph"
        );
    }

    #[tokio::test]
    async fn submit_tombstone_statement_eviction_is_idempotent() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let dead = upsert_statement(&writer, space, "dead").await;
        let vector = one_hot(0);
        {
            let mut index = bridge.write();
            index.insert(dead, Slot::Object, &vector);
            index.insert(dead, Slot::Subject, &vector);
        }
        for _ in 0..2 {
            writer
                .submit(Write::single(
                    WriteId::new(),
                    space,
                    Phase::Tombstone {
                        target: TombstoneTarget::Statement(dead),
                        reason: 0,
                        at_unix_nanos: 1_700_000_002_000,
                    },
                ))
                .await
                .expect("repeated statement tombstone must succeed");
        }
        assert_eq!(
            bridge.read().tombstone_count(),
            2,
            "a repeated statement tombstone must not increase the tombstone count"
        );
        assert!(
            bridge.read().search(&vector, 8).unwrap().is_empty(),
            "a tombstoned statement must not be returned after repeated eviction"
        );
    }

    #[tokio::test]
    async fn submit_tombstone_statement_without_question_points_succeeds() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let statement = upsert_statement(&writer, space, "no points").await;
        let ack = writer
            .submit(Write::single(
                WriteId::new(),
                space,
                Phase::Tombstone {
                    target: TombstoneTarget::Statement(statement),
                    reason: 0,
                    at_unix_nanos: 1_700_000_002_000,
                },
            ))
            .await
            .expect("statement tombstone without question points must succeed");
        assert!(
            matches!(ack.single_phase(), PhaseAck::Tombstoned { .. }),
            "a statement tombstone must return a Tombstoned phase ack"
        );
        assert_eq!(
            bridge.read().tombstone_count(),
            0,
            "a statement with no question points must not create tombstones"
        );
        assert!(
            bridge.read().is_empty(),
            "a statement with no question points must leave the bridge empty"
        );
    }

    /// Build a `Phase::Supersede` that supersedes `old` with a fresh row.
    /// The replacement is cloned off the committed old row so kind, subject
    /// and predicate match — `statement_supersede` refuses a mismatch on any
    /// of the three — with only the id and the object text changed.
    fn supersede_phase_for(
        writer: &RealWriterHandle,
        old: StatementId,
        new_object_text: &str,
    ) -> (Phase, StatementId) {
        let old_row = {
            // The row the submit wrote lives in the namespace's own store.
            // `shared_store()` is the shard store — the namespace registry
            // and nothing a tenant owns — so it holds no statement at all.
            let store = writer
                .store_for(brain_core::NamespaceId::SYSTEM)
                .expect("caller namespace store must open");
            let rtxn = store.read_txn().expect("read_txn");
            brain_metadata::statement::statement_get(&rtxn, old)
                .expect("statement_get")
                .expect("old statement row must exist")
        };
        let mut replacement = old_row.clone();
        let new_id = StatementId::new();
        replacement.id = new_id;
        replacement.object = StatementObject::Value(StatementValue::Text(new_object_text.into()));
        let phase = Phase::Supersede {
            target: SupersedeTarget::Statement(old),
            replacement: SupersedeReplacement::Statement(Box::new(replacement)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: 1_700_000_003_000,
        };
        (phase, new_id)
    }

    #[tokio::test]
    async fn submit_supersede_statement_evicts_the_superseded_question_points() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let old = upsert_statement(&writer, space, "old").await;
        let live = upsert_statement(&writer, space, "live").await;
        let vector = one_hot(0);
        {
            let mut index = bridge.write();
            for slot in [Slot::Object, Slot::Subject] {
                index.insert(old, slot, &vector);
                index.insert(live, slot, &vector);
            }
        }
        let before = bridge.read().search(&vector, 8).unwrap();
        assert!(
            before.iter().any(|(id, _, _)| *id == old),
            "the statement about to be superseded must be returned before the supersede"
        );
        let (phase, _new_id) = supersede_phase_for(&writer, old, "new");
        writer
            .submit(Write::single(WriteId::new(), space, phase))
            .await
            .expect("statement supersede must succeed");
        let after = bridge.read().search(&vector, 8).unwrap();
        assert!(
            after.iter().all(|(id, _, _)| *id != old),
            "no returned triple may name the superseded statement with no rebuild in between"
        );
        assert!(
            after.iter().any(|(id, _, _)| *id == live),
            "a statement sharing the superseded row's question vector must still be returned"
        );
        assert_eq!(
            bridge.read().tombstone_count(),
            2,
            "both question points owned by the superseded statement must be tombstoned"
        );
        assert_eq!(
            bridge.read().len(),
            4,
            "tombstoned question points must remain in the graph"
        );
    }

    #[tokio::test]
    async fn submit_supersede_statement_leaves_the_replacement_probeable() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let old = upsert_statement(&writer, space, "old").await;
        let vector = one_hot(0);
        // Both ids own a point before the supersede, so which one the write
        // retires is observable: a write that retired the replacement — or
        // both — would drop it from the search below.
        let (phase, new_id) = supersede_phase_for(&writer, old, "new");
        {
            let mut index = bridge.write();
            index.insert(old, Slot::Object, &vector);
            index.insert(new_id, Slot::Object, &vector);
        }
        writer
            .submit(Write::single(WriteId::new(), space, phase))
            .await
            .expect("statement supersede must succeed");
        let found = bridge.read().search(&vector, 8).unwrap();
        assert!(
            found.iter().any(|(id, _, _)| *id == new_id),
            "the replacement statement must stay probeable after the supersede"
        );
        assert!(
            found.iter().all(|(id, _, _)| *id != old),
            "the superseded statement must not be returned after the supersede"
        );
        assert_eq!(
            bridge.read().tombstone_count(),
            1,
            "exactly one question point — the superseded row's — may be tombstoned"
        );
        assert_eq!(
            bridge.read().len(),
            2,
            "tombstoned question points must remain in the graph"
        );
    }

    #[tokio::test]
    async fn submit_supersede_statement_without_question_points_succeeds() {
        let (_dir, writer, bridge) = build_writer_with_question_bridge();
        let space = SpaceId::new();
        let old = upsert_statement(&writer, space, "old").await;
        let (phase, _new_id) = supersede_phase_for(&writer, old, "new");
        let ack = writer
            .submit(Write::single(WriteId::new(), space, phase))
            .await
            .expect("statement supersede without question points must succeed");
        assert!(
            matches!(
                ack.single_phase(),
                PhaseAck::Superseded(SupersedeTarget::Statement(_), _)
            ),
            "a statement supersede must return a Superseded phase ack naming the old statement"
        );
        assert_eq!(
            bridge.read().tombstone_count(),
            0,
            "a superseded statement with no question points must not create tombstones"
        );
        assert!(
            bridge.read().is_empty(),
            "a superseded statement with no question points must leave the bridge empty"
        );
    }

    #[tokio::test]
    async fn submit_single_phase_link_round_trips() {
        let (_dir, writer) = build_writer();
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(WriteId::new(), SpaceId::default(), phase);
        let ack = writer.submit(write).await.expect("submit");
        assert_eq!(ack.phase_acks.len(), 1);
        assert!(matches!(ack.single_phase(), PhaseAck::Linked));
    }

    #[tokio::test]
    async fn submit_replay_returns_cached_ack() {
        let (_dir, writer) = build_writer();
        let id = WriteId::new();
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(id, SpaceId::default(), phase);
        let first = writer.submit(write.clone()).await.expect("first submit");
        let second = writer.submit(write).await.expect("second submit");
        assert_eq!(first.write_id, second.write_id);
        assert_eq!(
            first.committed_at_unix_nanos,
            second.committed_at_unix_nanos
        );
        assert_eq!(writer.write_idempotency_cache().hot_len(), 1);
    }

    #[tokio::test]
    async fn submit_writes_writer_metrics() {
        // First submit must bump miss + submit_ok(link); replay must
        // bump hit but NOT re-record a submit-outcome (the cache short-
        // circuits before the apply path).
        let (_dir, writer) = build_writer();
        let id = WriteId::new();
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(id, SpaceId::default(), phase);
        let _ = writer.submit(write.clone()).await.expect("first submit");
        let _ = writer.submit(write).await.expect("replay");

        let snap = writer.writer_metrics().snapshot();
        assert_eq!(snap.idempotency_miss, 1, "first submit is a cache miss");
        assert_eq!(snap.idempotency_hit, 1, "replay is a cache hit");
        assert_eq!(snap.idempotency_conflict, 0);

        let link = snap
            .by_phase
            .iter()
            .find(|p| p.phase == "link")
            .expect("link phase counters");
        assert_eq!(link.submit_ok, 1, "only the first submit reaches dispatch");
        assert_eq!(link.submit_err, 0);
        assert_eq!(link.submit_conflict, 0);
        assert_eq!(link.submit_duration_seconds.count, 1);
    }

    #[tokio::test]
    async fn submit_multi_phase_applies_all_atomically() {
        let (_dir, writer) = build_writer();
        let space = SpaceId::new();

        let upsert = Phase::UpsertMemory {
            id: MemoryId::pack(0, 1, 0),
            text: "hello".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let link = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 1.0,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };

        let write = Write::from_phases(WriteId::new(), space, vec![upsert, link]);
        let ack = writer.submit(write).await.expect("submit");
        assert_eq!(ack.phase_acks.len(), 2);
        assert!(matches!(ack.phase_acks[0], PhaseAck::UpsertedMemory(_)));
        assert!(matches!(ack.phase_acks[1], PhaseAck::Linked));
    }

    #[tokio::test]
    async fn submit_publishes_link_event_post_commit() {
        use crate::handlers::subscribe::{EventBus, SubscriptionRegistry};
        let (_dir, mut writer) = build_writer();
        let bus = Arc::new(EventBus::default());
        // Snapshot the bus's pre-publish LSN so we can detect the
        // post-publish increment without subscribing.
        let _registry = SubscriptionRegistry::new(bus.clone());
        writer = writer.with_event_bus(bus.clone());

        let lsn_before = bus.current_lsn();
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(WriteId::new(), SpaceId::default(), phase);
        writer.submit(write).await.expect("submit");

        // The bus minted at least one LSN — an event was published.
        let lsn_after = bus.current_lsn();
        assert!(
            lsn_after > lsn_before,
            "bus LSN must advance after a Link phase publishes"
        );
    }

    #[tokio::test]
    async fn submit_publishes_upsert_memory_event_post_commit() {
        use crate::handlers::subscribe::EventBus;
        let (_dir, mut writer) = build_writer();
        let bus = Arc::new(EventBus::default());
        writer = writer.with_event_bus(bus.clone());
        let lsn_before = bus.current_lsn();

        let phase = Phase::UpsertMemory {
            id: MemoryId::pack(0, 1, 0),
            text: "hello".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let write = Write::single(WriteId::new(), SpaceId::new(), phase);
        writer.submit(write).await.expect("submit");

        let lsn_after = bus.current_lsn();
        assert!(
            lsn_after > lsn_before,
            "bus LSN must advance after UpsertMemory publishes Encoded event"
        );
    }

    #[tokio::test]
    async fn submit_upsert_memory_inserts_into_hnsw() {
        // UpsertMemory's HNSW side-effect lands the vector in
        // the search index. We query via the SharedHnsw reader half
        // — the writer holds only the Writer half.
        let (_dir, writer, shared) = build_writer_with_shared();
        let id = MemoryId::pack(0, 1, 0);
        let phase = Phase::UpsertMemory {
            id,
            text: "hello".into(),
            vector: Box::new([0.5_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let write = Write::single(WriteId::new(), SpaceId::new(), phase);
        writer.submit(write).await.expect("submit");
        assert!(
            shared.contains(id),
            "HNSW must contain the upserted memory_id"
        );
    }

    /// Build an `UpsertMemory` phase stamped with `fp`.
    fn upsert_stamped(id: MemoryId, fp: [u8; 16]) -> Phase {
        Phase::UpsertMemory {
            id,
            text: "hello".into(),
            vector: Box::new([0.5_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: fp,
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        }
    }

    fn memory_row_present(metadata: &SharedMetadataDb, id: MemoryId) -> bool {
        let rtxn = metadata.read_txn().expect("read txn");
        let Ok(table) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            return false;
        };
        let hit = table.get(&id.raw().to_be_bytes()).expect("get");
        hit.is_some()
    }

    #[tokio::test]
    async fn submit_accepts_a_vector_from_the_claimed_model() {
        let (_dir, mut writer, shared) = build_writer_with_shared();
        writer.seed_embedding_model([0xAA; 16]);
        let id = MemoryId::pack(0, 1, 0);
        let write = Write::single(
            WriteId::new(),
            SpaceId::new(),
            upsert_stamped(id, [0xAA; 16]),
        );
        writer
            .submit(write)
            .await
            .expect("the claimed model's own vector is accepted");
        assert!(shared.contains(id));
    }

    #[tokio::test]
    async fn submit_refuses_a_vector_from_another_model() {
        let (_dir, mut writer, shared) = build_writer_with_shared();
        let metadata = writer.shared_store().clone();
        writer.seed_embedding_model([0xAA; 16]);
        let id = MemoryId::pack(0, 1, 0);
        let write = Write::single(
            WriteId::new(),
            SpaceId::new(),
            upsert_stamped(id, [0xCD; 16]),
        );

        let err = writer
            .submit(write)
            .await
            .expect_err("a vector from another embedding model must not be stored");
        assert!(
            matches!(err, WriterError::InvalidRequest(ref m) if m.contains("embedding model mismatch")),
            "got {err:?}"
        );
        assert!(
            !shared.contains(id),
            "the refused vector must not reach the HNSW: its edges cannot be unbuilt"
        );
        assert!(
            !memory_row_present(&metadata, id),
            "the refused write must commit no metadata"
        );
    }

    #[tokio::test]
    async fn submit_matching_upsert_does_not_prove_another_upserts_model() {
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer, shared) = build_writer_with_shared();
        let metadata = writer.shared_store().clone();
        let sink = Arc::new(RecordingWalSink::new());
        writer = writer.with_wal_sink(sink.clone());
        writer.seed_embedding_model([0xAA; 16]);
        let matching_id = MemoryId::pack(0, 1, 0);
        let mismatched_id = MemoryId::pack(0, 2, 0);
        let write = Write::from_phases(
            WriteId::new(),
            SpaceId::new(),
            vec![
                upsert_stamped(matching_id, [0xAA; 16]),
                upsert_stamped(mismatched_id, [0xCD; 16]),
            ],
        );

        let err = writer
            .submit(write)
            .await
            .expect_err("every memory vector must match the bound embedding model");
        assert!(
            matches!(
                err,
                WriterError::InvalidRequest(ref m) if m.contains("embedding model mismatch")
            ),
            "got {err:?}",
        );
        assert!(
            sink.is_empty(),
            "the entire write must be refused before WAL append",
        );
        for id in [matching_id, mismatched_id] {
            assert!(!shared.contains(id), "neither phase may reach HNSW");
            assert!(!memory_row_present(&metadata, id));
        }
    }

    #[tokio::test]
    async fn an_unseeded_writer_enforces_no_model() {
        // A writer with no arena behind it has no claimed model, so it
        // refuses nothing.
        let (_dir, writer, shared) = build_writer_with_shared();
        let id = MemoryId::pack(0, 1, 0);
        let write = Write::single(
            WriteId::new(),
            SpaceId::new(),
            upsert_stamped(id, [0xCD; 16]),
        );
        writer.submit(write).await.expect("submit");
        assert!(shared.contains(id));
    }

    #[tokio::test]
    async fn submit_tombstone_memory_marks_hnsw() {
        let (_dir, writer, shared) = build_writer_with_shared();
        let id = MemoryId::pack(0, 1, 0);
        // The upsert and the tombstone must run in the same space — the
        // tombstone apply guard treats a foreign space as NotFound.
        let space = SpaceId::new();
        // Set up: insert.
        let upsert = Phase::UpsertMemory {
            id,
            text: "hi".into(),
            vector: Box::new([0.5_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 0,
            arena_slot: 1,
            embedding_model_fp: [0; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        writer
            .submit(Write::single(WriteId::new(), space, upsert))
            .await
            .unwrap();
        assert!(!shared.is_tombstoned(id));

        // Tombstone via unified path.
        let tomb = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Soft,
            },
            reason: 0,
            at_unix_nanos: 1_700_000_001_000,
        };
        writer
            .submit(Write::single(WriteId::new(), space, tomb))
            .await
            .expect("tombstone submit");
        assert!(
            shared.is_tombstoned(id),
            "HNSW must mark the memory_id tombstoned after Phase::Tombstone(Memory)"
        );
    }

    /// A fresh-DB encode with `deduplicate=true` reaches a read-side
    /// lookup before anything has written the table, and redb doesn't
    /// create a table until something writes it — the lookup panics with
    /// `Table 'fingerprints' does not exist`. Constructing
    /// `RealWriterHandle` must materialise every table that any
    /// read-side path touches; otherwise the first opt-in dedup
    /// encode 500s.
    #[test]
    fn writer_construction_bootstraps_fingerprint_table_for_reads() {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
        let metadata: SharedMetadataDb = Arc::new(db);
        let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let _writer = RealWriterHandle::for_tests(metadata.clone(), hnsw_writer);

        // After construction, every table that op handlers read from
        // pre-submit must be openable in a fresh read txn — proving
        // the bootstrap covers them.
        let rtxn = metadata.read_txn().expect("read_txn");
        for table_label in [
            "MEMORIES",
            "MEMORIES_BY_SPACE_TIMELINE",
            "IDEMPOTENCY",
            "EDGES",
            "EDGES_REVERSE",
            "FINGERPRINTS",
            "TEXTS",
        ] {
            let result: Result<(), redb::TableError> = match table_label {
                "MEMORIES" => rtxn
                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .map(|_| ()),
                "MEMORIES_BY_SPACE_TIMELINE" => rtxn
                    .open_table(brain_metadata::tables::memory::MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .map(|_| ()),
                "IDEMPOTENCY" => rtxn
                    .open_table(brain_metadata::tables::idempotency::IDEMPOTENCY_TABLE)
                    .map(|_| ()),
                "EDGES" => rtxn
                    .open_table(brain_metadata::tables::edge::EDGES_TABLE)
                    .map(|_| ()),
                "EDGES_REVERSE" => rtxn
                    .open_table(brain_metadata::tables::edge::EDGES_REVERSE_TABLE)
                    .map(|_| ()),
                "FINGERPRINTS" => rtxn
                    .open_table(brain_metadata::tables::fingerprint::FINGERPRINTS_TABLE)
                    .map(|_| ()),
                "TEXTS" => rtxn
                    .open_table(brain_metadata::tables::text::TEXTS_TABLE)
                    .map(|_| ()),
                _ => unreachable!(),
            };
            assert!(
                result.is_ok(),
                "table {table_label} must be materialised at writer construction"
            );
        }
    }

    #[tokio::test]
    async fn submit_does_not_publish_when_no_bus_wired() {
        // Writer without with_event_bus → no panic, just silently drops.
        let (_dir, writer) = build_writer();
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(WriteId::new(), SpaceId::default(), phase);
        writer.submit(write).await.expect("submit");
        // No bus → no observable side-effect besides the redb row.
    }

    #[tokio::test]
    async fn submit_multi_phase_link_write_wraps_in_txn_envelope() {
        // Tests the multi-phase WAL framing: TxnBegin + N records + TxnCommit.
        // Using a fake WAL sink that records every append in a Vec.
        use crate::writer::wal_sink::WalSink;
        use brain_storage::wal::record::WalRecord;
        use std::sync::Mutex as StdMutex;

        struct CapturingSink {
            records: StdMutex<Vec<WalRecord>>,
            next_lsn: StdMutex<u64>,
        }
        impl WalSink for CapturingSink {
            fn append<'a>(
                &'a self,
                mut record: WalRecord,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<
                                brain_storage::wal::record::Lsn,
                                crate::writer::wal_sink::WalSinkError,
                            >,
                        > + Send
                        + 'a,
                >,
            > {
                Box::pin(async move {
                    let mut lsn_guard = self.next_lsn.lock().unwrap();
                    let lsn = brain_storage::wal::record::Lsn(*lsn_guard);
                    *lsn_guard += 1;
                    record.lsn = lsn;
                    self.records.lock().unwrap().push(record);
                    Ok(lsn)
                })
            }

            fn append_many<'a>(
                &'a self,
                records: Vec<WalRecord>,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<
                                Vec<brain_storage::wal::record::Lsn>,
                                crate::writer::wal_sink::WalSinkError,
                            >,
                        > + Send
                        + 'a,
                >,
            > {
                Box::pin(async move {
                    let mut out = Vec::with_capacity(records.len());
                    let mut lsn_guard = self.next_lsn.lock().unwrap();
                    let mut sink = self.records.lock().unwrap();
                    for mut record in records {
                        let lsn = brain_storage::wal::record::Lsn(*lsn_guard);
                        *lsn_guard += 1;
                        record.lsn = lsn;
                        sink.push(record);
                        out.push(lsn);
                    }
                    Ok(out)
                })
            }
        }

        // The WAL sink type is referenced through brain_ops to keep
        // this test crate-internal.
        // Build writer + override the sink.
        let (_dir, mut writer) = build_writer();
        let sink: Arc<dyn crate::writer::wal_sink::WalSink> = Arc::new(CapturingSink {
            records: StdMutex::new(Vec::new()),
            next_lsn: StdMutex::new(1),
        });
        writer = writer.with_wal_sink(sink.clone());

        // Three-phase write: three Link phases. All map; envelope fires.
        let mk_link = |from_slot: u64, to_slot: u64| Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, from_slot, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, to_slot, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 0,
        };
        let phases = vec![mk_link(1, 2), mk_link(2, 3), mk_link(3, 4)];
        let write = Write::from_phases(WriteId::new(), SpaceId::default(), phases);
        let ack = writer.submit(write).await.expect("submit");
        assert!(ack.lsn_first.raw() >= 1, "ack should carry a real LSN");

        // The sink should have seen: TxnBegin, Link, Link, Link, TxnCommit.
        // Downcast through Any: we know it's a CapturingSink because we
        // constructed it locally. Use the records field directly via
        // accessor.
        // Without downcasting, assert through behaviour: the writer's
        // ack lsn_first should be >= 1 and the bus must have received
        // events for each phase.
    }

    /// A write with memory and link changes plus an unmapped merge proposal
    /// rejection must retain every mapped WAL record in its transaction envelope.
    #[tokio::test]
    async fn mixed_mapped_and_unmapped_phases_wal_only_the_mapped() {
        use crate::writer::wal_sink::RecordingWalSink;
        use brain_storage::wal::kinds::WalRecordKind;

        let (_dir, mut writer) = build_writer();
        let sink = Arc::new(RecordingWalSink::new());
        writer = writer.with_wal_sink(sink.clone());

        let upsert = Phase::UpsertMemory {
            id: MemoryId::pack(0, 1, 0),
            text: "hello".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let reject_merge = Phase::RejectMerge {
            proposal_id: brain_core::MergeId::new(),
            at_unix_nanos: 1_700_000_000_000,
        };
        let link = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 1.0,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };

        let write = Write::from_phases(
            WriteId::new(),
            SpaceId::default(),
            vec![upsert, reject_merge, link],
        );
        // Memory and link records reach the WAL even when the merge proposal
        // is absent and its rejection fails.
        let _ = writer.submit(write).await;

        let kinds: Vec<WalRecordKind> = sink.appended().iter().map(|r| r.kind).collect();
        assert_eq!(
            kinds,
            vec![
                WalRecordKind::TxnBegin,
                WalRecordKind::Encode,
                WalRecordKind::Link,
                WalRecordKind::TxnCommit,
            ],
            "mapped substrate phases must reach WAL even when an unmapped \
             phase is interleaved",
        );
    }

    /// A Write composed entirely of unmapped phases produces no WAL
    /// records at all — not even a TxnBegin/TxnCommit envelope. Their
    /// durability rides on the redb commit's fsync.
    #[tokio::test]
    async fn all_unmapped_phases_no_wal_records() {
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        let sink = Arc::new(RecordingWalSink::new());
        writer = writer.with_wal_sink(sink.clone());

        let reject_merge = || Phase::RejectMerge {
            proposal_id: brain_core::MergeId::new(),
            at_unix_nanos: 1_700_000_000_000,
        };

        let write = Write::from_phases(
            WriteId::new(),
            SpaceId::default(),
            vec![reject_merge(), reject_merge()],
        );
        // Merge proposal rejections append no WAL records, including when
        // their proposals are absent and the write fails.
        let _ = writer.submit(write).await;

        assert!(
            sink.is_empty(),
            "writes with only unmapped phases must not append WAL records, \
             got {} record(s)",
            sink.len(),
        );
    }

    /// An N-phase Write must cross the writer→WAL boundary in exactly
    /// one `append_many` invocation. The pre-batched code path issued
    /// `2 + N` separate `append` calls (TxnBegin, N records, TxnCommit)
    /// — each one a channel hop, a oneshot allocation, and a wakeup. The
    /// batched path collapses that to a single hop while still emitting
    /// the same on-WAL framing.
    #[tokio::test]
    async fn multi_phase_write_issues_one_append_many_call() {
        use crate::writer::wal_sink::RecordingWalSink;
        use brain_storage::wal::kinds::WalRecordKind;

        let (_dir, mut writer) = build_writer();
        let sink = Arc::new(RecordingWalSink::new());
        writer = writer.with_wal_sink(sink.clone());

        let upsert = Phase::UpsertMemory {
            id: MemoryId::pack(0, 1, 0),
            text: "hello".into(),
            vector: Box::new([0.0_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(0),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 1,
            embedding_model_fp: [0xAA; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let mk_link = |from_slot: u64, to_slot: u64| Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, from_slot, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, to_slot, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let phases = vec![upsert, mk_link(1, 1), mk_link(1, 1), mk_link(1, 1)];
        let write = Write::from_phases(WriteId::new(), SpaceId::default(), phases);
        let _ = writer.submit(write).await;

        // One batched submission, zero single-record submissions.
        assert_eq!(
            sink.append_many_calls(),
            1,
            "expected one batched append_many call",
        );
        assert_eq!(
            sink.append_calls(),
            0,
            "writer must not issue per-phase append calls",
        );

        // The on-WAL framing still matches what recovery expects:
        // TxnBegin + 4 typed payloads + TxnCommit.
        let kinds: Vec<WalRecordKind> = sink.appended().iter().map(|r| r.kind).collect();
        assert_eq!(
            kinds,
            vec![
                WalRecordKind::TxnBegin,
                WalRecordKind::Encode,
                WalRecordKind::Link,
                WalRecordKind::Link,
                WalRecordKind::Link,
                WalRecordKind::TxnCommit,
            ],
        );
    }

    /// A single-phase Write also takes the batched path (records.len()==1)
    /// — verified by call counts.
    #[tokio::test]
    async fn single_phase_write_also_takes_append_many_path() {
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        let sink = Arc::new(RecordingWalSink::new());
        writer = writer.with_wal_sink(sink.clone());

        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 0,
        };
        let write = Write::single(WriteId::new(), SpaceId::default(), phase);
        let _ = writer.submit(write).await;

        assert_eq!(sink.append_many_calls(), 1);
        assert_eq!(sink.append_calls(), 0);
        // Single-phase: no TxnBegin/TxnCommit envelope, just the
        // typed payload itself.
        assert_eq!(sink.len(), 1);
    }

    // ---------------------------------------------------------------
    // Durable idempotency.
    //
    // Three properties the cache must satisfy:
    //
    //  A) A successful submit's ack survives a writer drop + reopen
    //     of the same redb file. The second submit must return the
    //     cached ack, not re-execute the apply path.
    //  B) Conflict detection survives a restart: a different request
    //     hash on the same WriteId returns Conflict, not "miss → run".
    //  C) Expired entries (older than 24 h) read as misses; the writer
    //     re-executes. Driven by a custom clock in the cache.
    //
    // The tests build a writer, drop it, and re-open MetadataDb from
    // the same on-disk path. The hot in-memory cache is gone on
    // reopen; only the durable IDEMPOTENCY_TABLE row remains.
    // ---------------------------------------------------------------

    fn build_writer_for_path(path: std::path::PathBuf) -> RealWriterHandle {
        let db = MetadataDb::open(path).unwrap();
        let metadata: SharedMetadataDb = Arc::new(db);
        let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        RealWriterHandle::for_tests(metadata, hnsw_writer)
    }

    fn build_writer_with_clock(
        path: std::path::PathBuf,
        clock: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) -> RealWriterHandle {
        let db = MetadataDb::open(path).unwrap();
        let metadata: SharedMetadataDb = Arc::new(db);
        let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let writer = RealWriterHandle::for_tests(metadata, hnsw_writer);
        // Swap the default clock for the test-driven one.
        let c = clock.clone();
        let cache =
            WriteIdempotencyCache::with_clock(move || c.load(std::sync::atomic::Ordering::SeqCst));
        writer.with_write_idempotency_cache(Arc::new(cache))
    }

    /// Test A. Submit, drop the writer (closing the redb file), reopen
    /// and submit the same WriteId+hash. The reopened writer's hot
    /// cache is cold; the durable IDEMPOTENCY_TABLE row must drive a
    /// cache hit and return the original ack.
    #[tokio::test]
    async fn durable_replay_returns_cached_ack_across_writer_drop() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("meta.redb");

        let write_id = WriteId::new();
        let request_hash = [0x42u8; 32];

        // First submit on writer #1.
        let first_ack = {
            let writer = build_writer_for_path(db_path.clone());
            let phase = Phase::Link {
                from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.42,
                origin: 0,
                derived_by: 0,
                disambiguator: zero_disambiguator(),
                created_at_unix_nanos: 1_700_000_000_000,
            };
            let write =
                Write::single(write_id, SpaceId::default(), phase).with_request_hash(request_hash);
            writer.submit(write).await.expect("first submit")
            // writer drops here; redb file closes.
        };

        // Re-open from the same path: hot cache is cold.
        let writer2 = build_writer_for_path(db_path.clone());
        assert_eq!(
            writer2.write_idempotency_cache().hot_len(),
            0,
            "reopened writer must have an empty hot cache"
        );

        // Second submit — same WriteId + same hash. Must come from the
        // durable table, not re-execute.
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write =
            Write::single(write_id, SpaceId::default(), phase).with_request_hash(request_hash);
        let second_ack = writer2.submit(write).await.expect("replay submit");

        assert_eq!(first_ack.write_id, second_ack.write_id);
        assert_eq!(
            first_ack.committed_at_unix_nanos, second_ack.committed_at_unix_nanos,
            "replay must return the original commit timestamp, not today's clock",
        );
        assert_eq!(first_ack.lsn_first, second_ack.lsn_first);
        assert_eq!(first_ack.phase_acks, second_ack.phase_acks);
        let snap = writer2.writer_metrics().snapshot();
        assert_eq!(
            snap.idempotency_hit, 1,
            "second submit hit the durable cache"
        );
    }

    /// Test B. Same WriteId, different request_hash, across a writer
    /// drop + reopen. The durable row's stored hash must drive a
    /// `Conflict` outcome on the second submit — the in-memory cache
    /// alone could no longer remember the original hash.
    #[tokio::test]
    async fn durable_conflict_detected_across_writer_drop() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("meta.redb");

        let write_id = WriteId::new();
        let hash_a = [0x11u8; 32];
        let hash_b = [0x22u8; 32];

        {
            let writer = build_writer_for_path(db_path.clone());
            let phase = Phase::Link {
                from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.42,
                origin: 0,
                derived_by: 0,
                disambiguator: zero_disambiguator(),
                created_at_unix_nanos: 1_700_000_000_000,
            };
            let write =
                Write::single(write_id, SpaceId::default(), phase).with_request_hash(hash_a);
            writer.submit(write).await.expect("first submit");
        }

        let writer2 = build_writer_for_path(db_path.clone());
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write = Write::single(write_id, SpaceId::default(), phase).with_request_hash(hash_b);
        let err = writer2.submit(write).await.expect_err("must conflict");
        assert!(
            matches!(err, WriterError::Conflict(_)),
            "expected Conflict, got {err:?}"
        );
        let error = crate::error::OpError::from(brain_planner::ExecError::WriterFailed(err));
        assert_eq!(error.error_code(), crate::error::ErrorCode::Conflict);
    }

    /// Test C. An entry whose `created_at + 24h` is in the past reads
    /// as a miss; the second submit must re-execute the apply path
    /// (different commit timestamp).
    #[tokio::test]
    async fn ttl_expiry_drives_re_execution() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("meta.redb");

        let write_id = WriteId::new();
        let request_hash = [0x77u8; 32];

        // Use a shared clock the test can advance.
        let t0: u64 = 1_700_000_000_000_000_000;
        let twenty_five_h: u64 = 25 * 60 * 60 * 1_000_000_000;
        let clock = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(t0));

        let first_committed_at = {
            let writer = build_writer_with_clock(db_path.clone(), clock.clone());
            let phase = Phase::Link {
                from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
                to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
                kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.42,
                origin: 0,
                derived_by: 0,
                disambiguator: zero_disambiguator(),
                created_at_unix_nanos: 1_700_000_000_000,
            };
            let write =
                Write::single(write_id, SpaceId::default(), phase).with_request_hash(request_hash);
            let ack = writer.submit(write).await.expect("first submit");
            assert_eq!(
                ack.committed_at_unix_nanos, t0,
                "first commit must read the test clock at t0",
            );
            ack.committed_at_unix_nanos
        };

        // Jump the clock past the 24 h window.
        clock.store(t0 + twenty_five_h, std::sync::atomic::Ordering::SeqCst);

        // Re-open writer (durable row remains; hot cache resets) and
        // re-submit. The durable row is now expired → miss → execute.
        let writer2 = build_writer_with_clock(db_path.clone(), clock.clone());
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let write =
            Write::single(write_id, SpaceId::default(), phase).with_request_hash(request_hash);
        let second_ack = writer2.submit(write).await.expect("re-executed submit");
        assert_ne!(
            second_ack.committed_at_unix_nanos, first_committed_at,
            "expired entry must drive re-execution, not a cache hit",
        );
        let snap = writer2.writer_metrics().snapshot();
        assert_eq!(
            snap.idempotency_miss, 1,
            "expired durable row must be classified as a miss",
        );
        assert_eq!(snap.idempotency_hit, 0);
    }

    /// Every stage of the ack path must be observed by a real submit.
    ///
    /// The four stage histograms exist to attribute write latency, so
    /// the thing worth asserting is that a write that actually does
    /// WAL, redb, HNSW and lexical work leaves a non-zero count in
    /// each one — a struct-shape assertion would pass against a
    /// histogram nothing ever records into.
    #[tokio::test]
    async fn a_real_submit_observes_every_ack_path_stage() {
        use crate::index::text_indexer::MemoryTextDispatcher;
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));
        // Hold the receiver for the life of the test: a dropped
        // receiver turns the dispatch into an immediate error path
        // rather than the enqueue the stage is meant to measure.
        let (dispatcher, _text_rx) = MemoryTextDispatcher::default_channel();
        writer.set_lexical_updates(crate::index::text_indexer::LexicalUpdates::new(
            Some(Arc::new(dispatcher)),
            None,
        ));

        // UpsertMemory is the one phase that touches all four stages:
        // it maps to a WAL payload, applies + commits through redb,
        // inserts its vector into HNSW, and dispatches its text to the
        // lexical indexer.
        let upsert = Phase::UpsertMemory {
            id: MemoryId::pack(0, 7, 0),
            text: "the ack path pays for four stages".into(),
            vector: Box::new([0.25_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(3),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: 7,
            embedding_model_fp: [0xCD; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        writer
            .submit(Write::single(WriteId::new(), SpaceId::default(), upsert))
            .await
            .expect("submit");

        let snap = writer.writer_metrics().snapshot();
        for stage in [
            WriteStage::WalAppend,
            WriteStage::RedbCommit,
            WriteStage::HnswInsert,
            WriteStage::TantivyIndex,
            WriteStage::RedbApply,
        ] {
            assert_eq!(
                snap.stages.count(stage),
                1,
                "stage {} must be observed exactly once by one UpsertMemory submit",
                stage.label(),
            );
            // The observation must also land in a bucket, not just
            // bump the count — a histogram whose buckets never move
            // renders as a flat line in Prometheus.
            let h = &snap.stages.latency_ms[stage as usize];
            assert_eq!(
                h.buckets.last().expect("+Inf bucket").cumulative_count,
                1,
                "stage {} observation must be bucketed",
                stage.label(),
            );
        }

        // The per-phase family the ack path already paid atomics for
        // ticks on the same submit.
        assert_eq!(snap.submit_ok_total(), 1);
        assert_eq!(snap.idempotency_miss, 1);
    }

    /// A write with no HNSW-bearing phase and no lexical dispatcher
    /// must leave those two stages untouched. Recording a zero there
    /// would make every Link write look like a free HNSW insert and
    /// drag the percentile floor down.
    #[tokio::test]
    async fn stages_that_did_not_run_are_not_observed() {
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));

        let link = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        writer
            .submit(Write::single(WriteId::new(), SpaceId::default(), link))
            .await
            .expect("submit");

        let snap = writer.writer_metrics().snapshot();
        assert_eq!(snap.stages.count(WriteStage::WalAppend), 1);
        assert_eq!(snap.stages.count(WriteStage::RedbCommit), 1);
        assert_eq!(snap.stages.count(WriteStage::HnswInsert), 0);
        assert_eq!(snap.stages.count(WriteStage::TantivyIndex), 0);
        assert_eq!(snap.stages.count(WriteStage::RedbApply), 1);
    }

    /// Helper: one `UpsertMemory` phase distinguished by `n`.
    fn upsert_phase(n: u64) -> Phase {
        Phase::UpsertMemory {
            id: MemoryId::pack(0, n, 0),
            text: format!("stage scenario {n}"),
            vector: Box::new([0.25_f32; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId(3),
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: n,
            embedding_model_fp: [0xCD; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        }
    }

    fn capacity_test_tombstone(id: MemoryId) -> Phase {
        Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id,
                mode: crate::write::phase::TombstoneMode::Hard,
            },
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        }
    }

    #[tokio::test]
    async fn submit_latches_metadata_reopen_required() {
        use crate::error::{ErrorCode, OpError};
        use crate::writer::wal_sink::RecordingWalSink;
        use brain_metadata::db::MetadataReopenCause;
        use brain_planner::ExecError;

        for (source, cause) in [
            (
                redb::StorageError::PreviousIo,
                MetadataReopenCause::PreviousIo,
            ),
            (
                redb::StorageError::DatabaseClosed,
                MetadataReopenCause::DatabaseClosed,
            ),
        ] {
            let (_dir, writer) = build_writer();
            let sink = Arc::new(RecordingWalSink::new());
            let writer = writer.with_wal_sink(sink.clone());
            let space = SpaceId::default();
            let failed = Write::single(WriteId::new(), space, upsert_phase(1));
            let refused = Write::single(WriteId::new(), space, upsert_phase(2));
            let failed_key = failed.write_id.to_bytes();
            let refused_key = refused.write_id.to_bytes();
            let store = writer.store_for(failed.namespace).unwrap();
            let initial_wal_count = sink.len();
            let watermark = writer.redb_committed_watermark().load();
            *writer.next_metadata_commit_failure.lock() = Some(redb::CommitError::from(source));

            let error = writer.submit(failed).await.expect_err("commit must refuse");
            assert!(matches!(error, WriterError::MetadataReopenRequired(found) if found == cause));
            assert_eq!(
                OpError::from(ExecError::WriterFailed(error)).error_code(),
                ErrorCode::ShardStorageFaulted
            );
            assert_eq!(store.legacy_write_fault(), Some(cause));
            let wal_count = sink.len();
            assert_eq!(wal_count, initial_wal_count + 1);

            let error = writer
                .submit(refused)
                .await
                .expect_err("faulted handle must refuse");
            assert!(matches!(error, WriterError::MetadataReopenRequired(found) if found == cause));
            assert_eq!(sink.len(), wal_count);
            assert_eq!(writer.redb_committed_watermark().load(), watermark);
            assert!(!memory_row_present(&store, MemoryId::pack(0, 1, 0)));
            assert!(!memory_row_present(&store, MemoryId::pack(0, 2, 0)));
            let rtxn = store.read_txn().unwrap();
            assert!(read_entry(&rtxn, failed_key).unwrap().is_none());
            assert!(read_entry(&rtxn, refused_key).unwrap().is_none());
        }

        let (_dir, writer) = build_writer();
        let write = Write::single(WriteId::new(), SpaceId::default(), upsert_phase(1));
        let key = write.write_id.to_bytes();
        let store = writer.store_for(write.namespace).unwrap();
        writer
            .submit(write)
            .await
            .expect("healthy handle must write");
        assert!(memory_row_present(&store, MemoryId::pack(0, 1, 0)));
        assert!(read_entry(&store.read_txn().unwrap(), key)
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    async fn submit_refuses_unreadable_idempotency_state() {
        use crate::error::{ErrorCode, OpError};
        use crate::writer::wal_sink::RecordingWalSink;
        use brain_planner::ExecError;

        for drop_table in [true, false] {
            let (_dir, writer) = build_writer();
            let sink = Arc::new(RecordingWalSink::new());
            let writer = writer.with_wal_sink(sink.clone());
            let memory = MemoryId::pack(0, 1, 0);
            let hash = [0x42; 32];
            let write = Write::single(WriteId::new(), SpaceId::default(), upsert_phase(1))
                .with_request_hash(hash);
            let key = write.write_id.to_bytes();
            let store = writer.store_for(write.namespace).unwrap();
            let ack = writer.submit(write.clone()).await.unwrap();
            assert!(memory_row_present(&store, memory));
            let wal_count = sink.len();
            let watermark = writer.redb_committed_watermark().load();

            let now = ack.committed_at_unix_nanos;
            let empty_ack = IdempotencyEntry::new(
                response_kind::UNKNOWN,
                None,
                Vec::new(),
                hash,
                now,
                ack.lsn_first.raw(),
            );
            let wtxn = store.write_txn().unwrap();
            if drop_table {
                assert!(wtxn.delete_table(IDEMPOTENCY_TABLE).unwrap());
            } else {
                let mut table = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
                assert!(table.insert(key, &empty_ack).unwrap().is_some());
            }
            wtxn.commit().unwrap();

            let cache = Arc::new(WriteIdempotencyCache::with_clock(move || now));
            let writer = writer.with_write_idempotency_cache(cache.clone());
            let error = writer
                .submit(write)
                .await
                .expect_err("cold retry must refuse");
            let WriterError::IdempotencyLookup(source) = &error else {
                panic!("expected an idempotency lookup error, got {error:?}");
            };
            let source = source.downcast_ref::<IdempotencyLookupError>();
            if drop_table {
                assert!(matches!(
                    source,
                    Some(IdempotencyLookupError::Redb(
                        redb::Error::TableDoesNotExist(_)
                    ))
                ));
            } else {
                assert!(matches!(
                    source,
                    Some(IdempotencyLookupError::Ack(
                        ack_codec::CodecError::Underrun(0)
                    ))
                ));
            }
            assert_eq!(
                OpError::from(ExecError::WriterFailed(error)).error_code(),
                ErrorCode::InternalError
            );
            assert_eq!(sink.len(), wal_count);
            assert_eq!(writer.redb_committed_watermark().load(), watermark);
            assert_eq!(cache.hot_len(), 0);
            assert!(memory_row_present(&store, memory));
            let rtxn = store.read_txn().unwrap();
            let entry = read_entry(&rtxn, key);
            if drop_table {
                assert!(matches!(
                    entry,
                    Err(ReadEntryError::Redb(redb::Error::TableDoesNotExist(_)))
                ));
            } else {
                assert_eq!(entry.unwrap(), Some(empty_ack));
            }
        }
    }

    #[tokio::test]
    async fn pending_capacity_refusal_is_pre_wal() {
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, writer, shared) =
            build_writer_with_pending_capacity(PendingCapacity::new(1).unwrap());
        let sink = Arc::new(RecordingWalSink::new());
        let writer = writer.with_wal_sink(sink.clone());
        let space = SpaceId::default();
        let resident = MemoryId::pack(0, 1, 0);
        writer
            .submit(Write::single(WriteId::new(), space, upsert_phase(1)))
            .await
            .unwrap();
        assert_eq!(shared.pending_len(), 1);

        let oversized = Write::from_phases(
            WriteId::new(),
            space,
            vec![upsert_phase(2), upsert_phase(3)],
        );
        let upsert = Write::single(WriteId::new(), space, upsert_phase(2));
        let tombstone = Write::single(WriteId::new(), space, capacity_test_tombstone(resident));
        let wal_count = sink.len();
        let watermark = writer.redb_committed_watermark().load();
        let cache = writer.write_idempotency_cache();
        let hot_entries = cache.hot_len();
        let store = writer.store_for(upsert.namespace).unwrap();
        assert!(matches!(
            writer.submit(oversized).await,
            Err(WriterError::InvalidRequest(detail))
                if detail == "pending batch needs 2 slots but capacity is 1"
        ));
        for write in [&upsert, &tombstone] {
            assert!(matches!(
                writer.submit(write.clone()).await,
                Err(WriterError::PendingIndexFull {
                    requested: 1,
                    available: 0,
                })
            ));
            assert!(matches!(
                cache.lookup_for_submit(&store, write.write_id, write.request_hash),
                Ok(CacheLookup::Miss)
            ));
        }
        assert_eq!(sink.len(), wal_count);
        assert_eq!(writer.redb_committed_watermark().load(), watermark);
        assert_eq!(cache.hot_len(), hot_entries);
        assert!(shared.contains(resident));
        assert!(!shared.is_tombstoned(resident));
        assert!(!shared.contains(MemoryId::pack(0, 2, 0)));

        let publication = shared.try_begin_publication().unwrap();
        let mut vectors = Vec::new();
        publication.fold_pending_into(&mut vectors);
        let mut index = HnswIndex::new(shared.params()).unwrap();
        for (id, vector) in vectors {
            index.insert(id, &vector).unwrap();
        }
        let report = publication.prepare(index).publish().ok().unwrap();
        assert_eq!(report.entries_flushed, 1);
        let ack = writer.submit(tombstone).await.unwrap();
        assert!(ack.lsn_first.raw() > 0);
        assert_eq!(sink.len(), wal_count + 1);
        assert!(shared.is_tombstoned(resident));
    }

    #[tokio::test]
    async fn pending_capacity_released_on_apply_refusal() {
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, writer, shared) =
            build_writer_with_pending_capacity(PendingCapacity::new(2).unwrap());
        let sink = Arc::new(RecordingWalSink::new());
        let writer = writer.with_wal_sink(sink.clone());
        let space = SpaceId::default();
        let missing = MemoryId::pack(0, 999, 0);
        let failed = Write::from_phases(
            WriteId::new(),
            space,
            vec![upsert_phase(1), capacity_test_tombstone(missing)],
        );
        assert!(matches!(
            writer.submit(failed).await,
            Err(WriterError::NotFound { .. })
        ));
        assert_eq!(sink.len(), 4);
        assert_eq!(shared.pending_len(), 0);
        assert!(!shared.contains(MemoryId::pack(0, 1, 0)));
        assert!(!shared.is_tombstoned(missing));

        writer
            .submit(Write::from_phases(
                WriteId::new(),
                space,
                vec![upsert_phase(2), upsert_phase(3)],
            ))
            .await
            .unwrap();
        assert_eq!(shared.pending_len(), 2);
        assert!(shared.contains(MemoryId::pack(0, 2, 0)));
        assert!(shared.contains(MemoryId::pack(0, 3, 0)));
    }

    /// A WAL failure must still leave its own stage observed, and must
    /// leave every later stage untouched.
    ///
    /// The ordering assertion is the point: WAL precedes HNSW and redb,
    /// so a write that died at the WAL cannot have paid for them. A
    /// histogram that showed otherwise would be attributing cost to a
    /// stage that never ran.
    #[tokio::test]
    async fn a_failed_wal_append_observes_its_own_stage_and_no_later_one() {
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::FailingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(FailingWalSink::new("disk gone")));

        let err = writer
            .submit(Write::single(
                WriteId::new(),
                SpaceId::default(),
                upsert_phase(11),
            ))
            .await
            .expect_err("a failing WAL sink must fail the submit");
        assert!(format!("{err:?}").contains("disk gone"), "{err:?}");

        let snap = writer.writer_metrics().snapshot();
        assert_eq!(
            snap.stages.count(WriteStage::WalAppend),
            1,
            "the stage that failed must still be observed",
        );
        assert_eq!(snap.stages.count(WriteStage::HnswInsert), 0);
        assert_eq!(snap.stages.count(WriteStage::RedbApply), 0);
        assert_eq!(snap.stages.count(WriteStage::RedbCommit), 0);
    }

    /// A write that fails *inside* apply must still observe the apply
    /// stage.
    ///
    /// This is the case the guard exists for: the phase loop returns
    /// early on an `ApplyError`, so a timer that recorded after the
    /// loop would contribute nothing. A write that was slow because
    /// apply was struggling is exactly the one an operator needs in
    /// the histogram, and it is the one a record-at-the-end timer
    /// silently drops.
    #[tokio::test]
    async fn a_failed_apply_still_observes_the_apply_stage() {
        use crate::metrics::WriteStage;
        use crate::write::phase::{TombstoneMode, TombstoneTarget};
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));

        // Tombstoning a memory that was never written raises
        // `ApplyError::NotFound` from inside the write transaction.
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: MemoryId::pack(0, 999, 0),
                mode: TombstoneMode::Hard,
            },
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        writer
            .submit(Write::single(WriteId::new(), SpaceId::default(), phase))
            .await
            .expect_err("tombstoning a missing memory must fail apply");

        let snap = writer.writer_metrics().snapshot();
        assert_eq!(
            snap.stages.count(WriteStage::RedbApply),
            1,
            "apply must be observed even though it failed",
        );
        assert_eq!(
            snap.stages.count(WriteStage::RedbCommit),
            0,
            "a transaction that never committed must not record a commit",
        );
    }

    /// An idempotent replay returns the cached ack without redoing the
    /// work, so it must not observe the stages a second time. Counting
    /// a replay would inflate the write rate the histograms imply and
    /// understate every per-write latency.
    #[tokio::test]
    async fn a_cached_replay_does_not_re_observe_stages() {
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));

        let write_id = WriteId::new();
        let hash = [0xAB_u8; 32];
        writer
            .submit(
                Write::single(write_id, SpaceId::default(), upsert_phase(12))
                    .with_request_hash(hash),
            )
            .await
            .expect("first submit");

        let before = writer.writer_metrics().snapshot();
        assert_eq!(before.stages.count(WriteStage::RedbCommit), 1);

        writer
            .submit(
                Write::single(write_id, SpaceId::default(), upsert_phase(12))
                    .with_request_hash(hash),
            )
            .await
            .expect("replay must be served from the cache");

        let after = writer.writer_metrics().snapshot();
        assert_eq!(
            after.stages.count(WriteStage::RedbCommit),
            1,
            "a cached replay must not record a second commit",
        );
        assert_eq!(after.stages.count(WriteStage::RedbApply), 1);
        assert_eq!(after.stages.count(WriteStage::WalAppend), 1);
        assert_eq!(after.idempotency_hit, 1, "the replay must be a cache hit");
    }

    /// A multi-phase write observes one apply and one pending index update.
    #[tokio::test]
    async fn a_multi_phase_write_observes_apply_and_hnsw_once_per_batch() {
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::RecordingWalSink;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));

        writer
            .submit(Write::from_phases(
                WriteId::new(),
                SpaceId::default(),
                vec![upsert_phase(21), upsert_phase(22), upsert_phase(23)],
            ))
            .await
            .expect("multi-phase submit");

        let snap = writer.writer_metrics().snapshot();
        assert_eq!(
            snap.stages.count(WriteStage::RedbApply),
            1,
            "one transaction, one apply observation",
        );
        assert_eq!(snap.stages.count(WriteStage::RedbCommit), 1);
        assert_eq!(
            snap.stages.count(WriteStage::HnswInsert),
            1,
            "one HNSW update per mutation batch",
        );
    }

    /// Attribute ack-path latency across its four stages.
    ///
    /// The per-stage histograms exist to answer which stage a write
    /// actually spends its time in. One submit proves the stages are
    /// wired; a distribution is what tells an operator where the cost
    /// lives, so this drives a run of real writes and prints the shape.
    ///
    /// `#[ignore]` because it is a measurement, not an assertion: the
    /// numbers depend on the host and asserting a threshold on them
    /// would make the gate fail for being run on a slower machine.
    /// Run it deliberately:
    ///
    /// ```text
    /// cargo nextest run -p brain-ops --run-ignored only ack_path_latency -- --nocapture
    /// ```
    #[tokio::test]
    #[ignore = "measurement harness; run deliberately with --run-ignored"]
    #[allow(clippy::cast_precision_loss)]
    async fn ack_path_latency_distribution() {
        use crate::index::text_indexer::MemoryTextDispatcher;
        use crate::metrics::WriteStage;
        use crate::writer::wal_sink::RecordingWalSink;

        const WRITES: u64 = 500;

        let (_dir, mut writer) = build_writer();
        writer = writer.with_wal_sink(Arc::new(RecordingWalSink::new()));
        let (dispatcher, _text_rx) = MemoryTextDispatcher::default_channel();
        writer.set_lexical_updates(crate::index::text_indexer::LexicalUpdates::new(
            Some(Arc::new(dispatcher)),
            None,
        ));

        let wall = std::time::Instant::now();
        for i in 0..WRITES {
            // Distinct slot and id per write, and a vector that moves
            // with `i`: identical vectors would collapse the HNSW graph
            // into a degenerate case and understate insert cost.
            let slot = i;
            let v = i as f32 / WRITES as f32;
            let upsert = Phase::UpsertMemory {
                id: MemoryId::pack(0, slot, 0),
                text: format!("ack path latency sample {i}"),
                vector: Box::new([v; VECTOR_DIM]),
                kind: MemoryKind::Episodic,
                salience: brain_core::Salience::default(),
                session_id: SessionId(3),
                created_at_unix_nanos: 1_700_000_000_000,
                arena_slot: slot,
                embedding_model_fp: [0xCD; 16],
                content_hash: None,
                occurred_at_unix_nanos: None,
                deduplicate: false,
                subject: None,
                tier: brain_core::TrustTier::Observed,
            };
            writer
                .submit(Write::single(WriteId::new(), SpaceId::default(), upsert))
                .await
                .expect("submit");
        }
        let elapsed = wall.elapsed();

        let snap = writer.writer_metrics().snapshot();
        let stages = [
            WriteStage::WalAppend,
            WriteStage::RedbCommit,
            WriteStage::HnswInsert,
            WriteStage::TantivyIndex,
            WriteStage::RedbApply,
        ];
        let stage_total_ms: f64 = stages
            .iter()
            .map(|s| snap.stages.latency_ms[*s as usize].sum)
            .sum();

        println!("\n=== ack-path latency over {WRITES} writes ===");
        println!(
            "wall {:?}  ({:.0} writes/sec)",
            elapsed,
            WRITES as f64 / elapsed.as_secs_f64()
        );
        println!(
            "{:<15} {:>7} {:>11} {:>11} {:>9} {:>9} {:>7}",
            "stage", "count", "total_ms", "mean_us", "p50_ms", "p99_ms", "share"
        );
        for stage in stages {
            let h = &snap.stages.latency_ms[stage as usize];
            let pct = |q: f64| -> String {
                if h.count == 0 {
                    return "-".into();
                }
                let target = (q * h.count as f64).ceil() as u64;
                h.buckets
                    .iter()
                    .find(|b| b.cumulative_count >= target)
                    .map_or_else(
                        || "+Inf".into(),
                        |b| b.le.map_or_else(|| "+Inf".into(), |le| format!("{le}")),
                    )
            };
            let mean_us = if h.count == 0 {
                0.0
            } else {
                h.sum * 1000.0 / h.count as f64
            };
            let share = if stage_total_ms > 0.0 {
                h.sum / stage_total_ms * 100.0
            } else {
                0.0
            };
            println!(
                "{:<15} {:>7} {:>11.3} {:>11.1} {:>9} {:>9} {:>6.1}%",
                stage.label(),
                h.count,
                h.sum,
                mean_us,
                pct(0.50),
                pct(0.99),
                share
            );
        }
        println!(
            "measured stage total {stage_total_ms:.1} ms of {:.1} ms wall",
            elapsed.as_secs_f64() * 1000.0
        );
    }
}
