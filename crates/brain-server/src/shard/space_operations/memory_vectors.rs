//! Memory embeddings of an exact space, written after the ENCODE
//! acknowledgement: the queue read the embedding task loads from, and the
//! background lane write that commits a batch of vectors as one WAL record.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, RequestId, VECTOR_DIM};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{
    check_space_memory_vectors, commit_space_memory_vectors, memory_embed_queue, MemoryVectorEntry,
    MemoryVectorSettlement, SealedSpaceMemoryVectors, SpaceEntityVectorsCorruption,
    SpaceEntityVectorsError, SpaceEntityVectorsOutcome, SpaceMemoryVectors,
    SpaceMemoryVectorsApplied, SpaceWork,
};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_storage::wal::payload::SpaceEntityVectorsPayload;
use brain_storage::wal::Lsn;
use brain_workers::workers::space_memory_vectors::{
    EmbeddedMemory, MemoryEmbedJob, MemoryEmbedLoad,
};
use brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget};
use redb::ReadableTable;

use super::derivation::HintClear;
use super::errors::{port_error, port_unavailable, unavailable};
use super::registry::{JobClass, SlotKey};
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, SpaceOperations};

/// 1..=[`brain_metadata::MAX_MEMORY_VECTORS_PER_RECORD`] queued memories'
/// vectors or withdrawals, committed as one record.
pub struct MemoryVectorsWrite {
    entries: Vec<MemoryVectorEntry>,
}

/// A sealed memory vector record waiting for its WAL record's disposition.
pub struct PendingMemoryVectors {
    record: SealedSpaceMemoryVectors,
}

impl MemoryVectorsWrite {
    pub fn stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Stage<SpaceMemoryVectorsApplied, PendingMemoryVectors> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<SpaceMemoryVectorsApplied, PendingMemoryVectors>, StageError> {
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let derived_at = now_unix_nanos()?;
        let members: Vec<MemoryId> = self.entries.iter().map(MemoryVectorEntry::memory).collect();
        let batch = SpaceMemoryVectors::batch_id(identity, derived_at, &members);
        let record = SpaceMemoryVectors::new(identity, namespace, batch, derived_at, self.entries)
            .map_err(memory_vectors_error)?;
        let sealed = record.seal(ctx.keys()).map_err(memory_vectors_error)?;
        let checked = ctx.records().check_usage(unavailable, |txn| {
            check_space_memory_vectors(txn, &sealed).map_err(memory_vectors_error)
        })?;
        if matches!(checked.outcome(), SpaceEntityVectorsOutcome::ExactRepeat(_)) {
            return Ok(Stage::Answer(Ok(checked)));
        }
        if checked.stored() > 0 {
            ctx.mark_links()?;
        }
        let payload = SpaceEntityVectorsPayload::new(
            identity,
            namespace,
            batch,
            derived_at,
            sealed.body().to_vec(),
        )
        .map_err(|error| OpError::InvalidRequest(format!("memory vector record: {error}")))?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingMemoryVectors { record: sealed },
        })
    }
}

impl PendingMemoryVectors {
    /// Apply the record at its synced LSN. An unresolved append or a failed
    /// apply faults the space; replay reconciles it.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceMemoryVectorsApplied, OpError>) {
        let request_id = RequestId(uuid::Uuid::from_bytes(self.record.record().batch()));
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space memory vectors", request_id, error),
        };
        let committed =
            ctx.records()
                .commit_with_records(ctx.placement(), unavailable, |_, txn| {
                    commit_space_memory_vectors(
                        txn,
                        &self.record,
                        ctx.keys(),
                        ctx.records().memory_frames(),
                        lsn,
                    )
                    .map_err(memory_vectors_error)
                });
        match committed {
            Ok(applied) => {
                ctx.measure_backlog();
                ctx.vectors()
                    .memory_ann()
                    .admit(stored_vectors(&applied, &self.record));
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space memory vectors need replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

impl SpaceOperations {
    /// The spaces with memories awaiting a vector, resident spaces first.
    pub async fn memory_vector_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        self.hinted_targets(SpaceWork::MemoryVectors, limit).await
    }

    /// At most `limit` queued memories of the target's published generation
    /// with their texts, and the queued memories that are no longer active.
    /// An empty queue clears the space's hint. Waits for the space's lane end
    /// at `deadline`.
    pub async fn memory_embed_load(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
        deadline: Instant,
    ) -> Result<MemoryEmbedLoad, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let read = match self
            .registry
            .acquire_read(
                key,
                JobClass::Background,
                self.wait_until(Some(deadline)),
                None,
            )
            .await
        {
            Ok((_published, read)) => read,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let operations = Arc::clone(&self);
        let span = tracing::Span::current();
        let load = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let name = operations
                    .namespace_name(target.namespace())
                    .map_err(port_error)?;
                read.records()
                    .with_scoped_snapshot(port_unavailable, |txn, scope| {
                        let queued =
                            memory_embed_queue(txn, limit.get()).map_err(port_unavailable)?;
                        let memories = txn.open_table(MEMORIES_TABLE).map_err(port_unavailable)?;
                        let mut jobs = Vec::with_capacity(queued.len());
                        let mut withdrawn = Vec::new();
                        for memory in queued {
                            let row = memories
                                .get(memory.to_be_bytes())
                                .map_err(port_unavailable)?
                                .map(|row| row.value())
                                .filter(|row| {
                                    row.is_active()
                                        && scope.owns(row.namespace_id, row.space_id_bytes)
                                });
                            let Some(row) = row else {
                                withdrawn.push(memory);
                                continue;
                            };
                            let meaning = read.keys().payload_key(row.subject()).ok().and_then(
                                |payload_key| meaning_text(txn, scope, &row, payload_key.as_ref()),
                            );
                            match meaning {
                                Some(meaning) => {
                                    jobs.push(MemoryEmbedJob::new(memory, meaning, row.subject()))
                                }
                                None => withdrawn.push(memory),
                            }
                        }
                        Ok(MemoryEmbedLoad::new(Arc::from(name), jobs, withdrawn))
                    })
            })
        })
        .await?;
        if load.is_empty() {
            if let Err(error) = self
                .submit(
                    key,
                    HintClear::of(SpaceWork::MemoryVectors),
                    JobClass::Background,
                    Some(deadline),
                )
                .await
            {
                return Err(self.port_refusal(target, error).await);
            }
        }
        Ok(load)
    }

    /// Commit embedded memories and withdrawn ones as one record; answers how
    /// many vectors were stored. The write waits for the space's lane until
    /// `deadline`.
    pub async fn store_memory_vectors(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        model_fp: [u8; 16],
        vectors: Vec<EmbeddedMemory>,
        withdrawn: Vec<MemoryId>,
        deadline: Instant,
    ) -> Result<usize, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let mut entries = Vec::with_capacity(vectors.len() + withdrawn.len());
        for vector in vectors {
            let values: Box<[f32; VECTOR_DIM]> = Box::new(*vector.vector());
            entries.push(
                MemoryVectorEntry::new(vector.memory(), vector.sealed_under(), model_fp, values)
                    .map_err(|error| port_error(OpError::InvalidRequest(error.to_string())))?,
            );
        }
        entries.extend(withdrawn.into_iter().map(MemoryVectorEntry::withdrawn));
        if entries.is_empty() {
            return Ok(0);
        }
        let applied = self
            .submit(
                key,
                MemoryVectorsWrite { entries },
                JobClass::Background,
                Some(deadline),
            )
            .await
            .map_err(port_error)?;
        Ok(applied.stored())
    }
}

/// The text a memory's meaning is embedded from: its stored text paired with
/// its speaker's name ([`brain_core::nodes::SourceContext::meaning_text`]),
/// or the stored text alone when no speaker is declared. `None` when the
/// text or its source context cannot be opened; the memory is not embedded.
fn meaning_text(
    txn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    row: &brain_metadata::tables::memory::MemoryMetadata,
    key: &brain_metadata::GenerationPayloadKey,
) -> Option<String> {
    let text = brain_metadata::TextReader::open(txn, Some(key), scope)
        .and_then(|reader| reader.get_string_of_row(row))
        .ok()
        .flatten()?;
    match row.open_source_context(Some(key), &text).ok()? {
        Some(source) => Some(source.meaning_text(&text).into_owned()),
        None => Some(text),
    }
}

/// The vectors a committed record stored, each with its memory: the rows a
/// building or ready memory index of the generation must hold. Settlements
/// follow the record's entry order.
fn stored_vectors<'r>(
    applied: &'r SpaceMemoryVectorsApplied,
    record: &'r SealedSpaceMemoryVectors,
) -> impl Iterator<Item = (MemoryId, &'r [f32; VECTOR_DIM])> + Clone {
    applied
        .settlements()
        .iter()
        .zip(record.record().entries())
        .filter(|((memory, settlement), entry)| {
            *settlement == MemoryVectorSettlement::Stored && *memory == entry.memory()
        })
        .filter_map(|(_, entry)| entry.vector().map(|vector| (entry.memory(), vector)))
}

fn memory_vectors_error(error: SpaceEntityVectorsError) -> OpError {
    match error {
        SpaceEntityVectorsError::Invalid(error) => {
            OpError::InvalidRequest(format!("memory vectors: {error}"))
        }
        SpaceEntityVectorsError::Corruption(
            error @ (SpaceEntityVectorsCorruption::ConflictingRepeat
            | SpaceEntityVectorsCorruption::WrongOwner),
        ) => OpError::Conflict(format!("memory vectors: {error}")),
        other => unavailable(other),
    }
}
