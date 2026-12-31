//! Warm in-memory vector indexes of one resident space generation.
//!
//! A [`ResidentSpaceVectors`] belongs to exactly one space generation and is
//! shared by `Arc` among that generation's readers. The memory and entity
//! indexes use exact cosine scoring for similarity linking and entity
//! resolution. The statement set holds quantised vectors for statement recall.
//! Snapshot-based operations require a [`SpaceVectorSnapshot`] of the same
//! generation.
//!
//! The memory and entity indexes start cold and warm in steps of
//! [`WARM_ROWS_PER_STEP`] rows
//! read and decrypted from one snapshot outside the index lock; the lock is
//! held only to insert or query in memory. Each of those indexes holds at most
//! [`SlotStoreBounds::warm_vector_rows`] rows; a generation with more is
//! `OverCapacity` and its index is dropped. Plaintext vectors live only in
//! memory and are never persisted.
//!
//! Memory index mutations require the revision captured before the planning
//! snapshot. The lane removes retired vectors before publishing its next
//! revision. Callers re-check hits against their snapshot.
//!
//! [`MemoryAnn`] is the generation's approximate memory index for recall,
//! built on demand and charged to the shard's [`super::VectorBudget`].
//!
//! [`DiskIvf`] holds the generation's published disk-tier view. The driver
//! supplies one batch of manifest reads, and probes keep the decoded view
//! and its budget reservation alive through their shared pin.

use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::bounds::SlotStoreBounds;
use brain_core::{EntityId, MemoryId, NamespaceId, SubjectId, VECTOR_DIM};
use brain_index::{FlatVectorIndex, IndexParams, SpaceVectorIndex, VectorTag};
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::query_access::MemoryRead;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    entity_vector_rows, MemoryPayloadError, RowScope, SpaceEntityVectorsError, SpaceLinkInvalid,
    SubjectDataKeys,
};
use brain_storage::layout::SpacePaths;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata};

use super::{
    PinnedRecordsSnapshot, RecordsPhaseSnapshot, ResidentSpaceRead, ResidentSpaceRecordsError,
};

mod disk_ivf;
mod disk_ivf_build;
#[cfg(test)]
pub mod disk_ivf_fixture;
mod disk_ivf_keys;
mod disk_ivf_pending;
mod disk_ivf_recentre;
mod disk_ivf_rows;
mod disk_ivf_tail;
mod hype;
mod memory_ann;
mod recall_costs;
mod statements;
mod warm_readiness;

pub use disk_ivf::{
    open_chunk, ChunkEntry, ChunkKeys, ChunkLevel, ChunkOpen, ChunkOpenRefused, CorruptCause,
    DiskIvf, DiskIvfState, DiskIvfView, IndexCorrupt, KeyDomain, PinnedBytes, PinnedIvf,
    ViewBudget, ViewLoadError,
};
#[expect(
    unused_imports,
    reason = "the executor facade exposes these when disk IVF is wired"
)]
pub use disk_ivf::{
    Calibration, DiskIvfList, L0Range, ListRow, ListUpdate, LoadTicket, ManifestOpenRefused,
    ManifestOpener, ManifestPayload, PayloadError, PayloadRefusal,
};
pub use disk_ivf_build::{
    base_lists, build_base, BaseRows, BaseSummary, BuildError, BuiltBase, IvfCalibration,
    DISK_IVF_CODE_BITS,
};
pub use disk_ivf_keys::{FramedSeal, SealRefused, SpaceIvfKeys};

pub use disk_ivf_pending::{SnapshotPendingError, SnapshotPendingRows};
pub use disk_ivf_rows::{RowOpenError, SnapshotRerankRows, ROW_READ_BYTES};

pub use disk_ivf_tail::{BacklogBound, DiskIvfTails, PendingTier, TailError};
#[expect(
    unused_imports,
    reason = "the executor facade exposes these when disk IVF tail maintenance is wired"
)]
pub use disk_ivf_tail::{
    BacklogCandidate, BacklogOutcome, BacklogScan, EncodeWatermark, L0Cap, PendingBatch,
    PendingRows, PendingVectorRow, PointerPosition, TailScoreError,
};

use recall_costs::SpaceRecallCosts;

pub use hype::{HypeAdmission, HypeHit, HypeRow, ResidentHypeVectors, SampledQuestion};
pub use memory_ann::{
    ann_bytes_per_node, AnnBuildStart, AnnBuildStep, AnnGraph, AnnStepRead, MemoryAnn, PinnedAnn,
};
pub use statements::{
    ResidentStatementVectors, StatementSetState, StatementVectorAdmission, StatementVectorHits,
    StatementVectorRow, StatementVisibility, StatementWarmStep,
};
pub use warm_readiness::{
    ready_vector_sets, ResidentVectorSet, VectorSetReadiness, VectorWarmWait,
};

/// Rows one warming step reads and decrypts.
pub const WARM_ROWS_PER_STEP: usize = 512;

/// Bytes of decoded frame rows one snapshot's memory frame reader retains:
/// one warming step's worth, so each frame of a step decodes once.
const WARM_FRAME_CACHE_BYTES: usize =
    WARM_ROWS_PER_STEP * std::mem::size_of::<(u128, [f32; VECTOR_DIM])>();

/// The subject partition of a vector sealed under the space key.
const SPACE_PARTITION: VectorTag = [0; 16];

/// Why a warm vector operation failed.
#[derive(Debug, thiserror::Error)]
pub enum SpaceVectorsError {
    /// The snapshot belongs to another space or generation than the index.
    #[error("snapshot belongs to another space generation than the warm vectors")]
    ForeignGeneration,
    /// The snapshot's memory revision is no longer current.
    #[error("the memory index changed while planning links")]
    MemoryRevisionChanged,
    /// A memory row of the snapshot names another namespace or space.
    #[error("memory row owner differs from the snapshot's space")]
    MemoryOwnerMismatch,
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error(transparent)]
    Payload(#[from] MemoryPayloadError),
    #[error(transparent)]
    EntityVectors(#[from] SpaceEntityVectorsError),
    #[error(transparent)]
    Link(#[from] SpaceLinkInvalid),
    #[error(transparent)]
    Calibration(#[from] brain_metadata::SimilarityCalibrationError),
    #[error("memory table: {0}")]
    Table(#[from] redb::TableError),
    #[error("memory storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// The memory rows of one read snapshot of a space generation, without its
/// frame reader: reading them never holds the generation's segment handles.
#[derive(Clone, Copy)]
pub struct SpaceRows<'s> {
    identity: SpaceIdentity,
    scope: RowScope,
    txn: &'s ReadTransaction,
}

impl<'s> SpaceRows<'s> {
    /// The rows of generation `identity` in local namespace `namespace`
    /// that `txn`, one of that generation's read transactions, holds.
    pub fn new(identity: SpaceIdentity, namespace: NamespaceId, txn: &'s ReadTransaction) -> Self {
        Self {
            identity,
            scope: RowScope::new(namespace, identity.space()),
            txn,
        }
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn scope(&self) -> RowScope {
        self.scope
    }

    pub fn txn(&self) -> &'s ReadTransaction {
        self.txn
    }

    /// The memory row `id` of this snapshot, `None` when absent.
    ///
    /// # Errors
    /// [`SpaceVectorsError::MemoryOwnerMismatch`] for a row stored under
    /// another key or owned by another namespace or space.
    pub fn memory(&self, id: MemoryId) -> Result<Option<MemoryMetadata>, SpaceVectorsError> {
        if id.namespace() != self.scope.namespace() {
            return Ok(None);
        }
        let table = self.txn.open_table(MEMORIES_TABLE)?;
        let Some(row) = table.get(id.to_be_bytes())? else {
            return Ok(None);
        };
        let row = row.value();
        if !owns_memory(self.scope, id, &row) {
            return Err(SpaceVectorsError::MemoryOwnerMismatch);
        }
        Ok(Some(row))
    }

    fn require(&self, identity: SpaceIdentity) -> Result<(), SpaceVectorsError> {
        if self.identity == identity {
            Ok(())
        } else {
            Err(SpaceVectorsError::ForeignGeneration)
        }
    }
}

/// One read snapshot of a space generation, its memory frame reader, its
/// entity frame directory and the keys that open them.
pub struct SpaceVectorSnapshot<'s, 'a, 'h> {
    identity: SpaceIdentity,
    scope: RowScope,
    txn: &'s ReadTransaction,
    memory_frames: &'s mut GenerationFrameReader<'a, 'h>,
    entity_frames: &'s SpacePaths,
    keys: &'s dyn SubjectDataKeys,
    #[cfg(test)]
    before_memory_publish: Option<Box<dyn FnOnce()>>,
}

impl<'s, 'a, 'h> SpaceVectorSnapshot<'s, 'a, 'h> {
    /// A snapshot of generation `identity` in local namespace `namespace`.
    /// `txn`, `memory_frames` and `entity_frames` must all be that
    /// generation's; [`with_vector_snapshot`] builds them from a resident
    /// read.
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        txn: &'s ReadTransaction,
        memory_frames: &'s mut GenerationFrameReader<'a, 'h>,
        entity_frames: &'s SpacePaths,
        keys: &'s dyn SubjectDataKeys,
    ) -> Self {
        Self {
            identity,
            scope: RowScope::new(namespace, identity.space()),
            txn,
            memory_frames,
            entity_frames,
            keys,
            #[cfg(test)]
            before_memory_publish: None,
        }
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn scope(&self) -> RowScope {
        self.scope
    }

    pub fn txn(&self) -> &ReadTransaction {
        self.txn
    }

    pub fn keys(&self) -> &dyn SubjectDataKeys {
        self.keys
    }

    /// The memory row `id` of this snapshot, `None` when absent.
    ///
    /// # Errors
    /// [`SpaceVectorsError::MemoryOwnerMismatch`] for a row stored under
    /// another key or owned by another namespace or space.
    pub fn memory(&self, id: MemoryId) -> Result<Option<MemoryMetadata>, SpaceVectorsError> {
        self.rows().memory(id)
    }

    /// The snapshot's memory rows, readable once its frame reader is released.
    pub fn rows(&self) -> SpaceRows<'s> {
        SpaceRows {
            identity: self.identity,
            scope: self.scope,
            txn: self.txn,
        }
    }

    fn check_owner(&self, id: MemoryId, row: &MemoryMetadata) -> Result<(), SpaceVectorsError> {
        if !owns_memory(self.scope, id, row) {
            return Err(SpaceVectorsError::MemoryOwnerMismatch);
        }
        Ok(())
    }

    /// The memory's vector when it has one that can be scored. A vector
    /// whose sealing key was destroyed, a zero vector and an absent vector
    /// are all `None`.
    ///
    /// # Errors
    /// A frame that cannot be read for any other reason.
    pub fn memory_vector(
        &mut self,
        row: &MemoryMetadata,
    ) -> Result<Option<[f32; VECTOR_DIM]>, SpaceVectorsError> {
        match self.memory_frames.read(row, self.keys) {
            Ok(Some(vector)) if brain_index::cosine(&vector, &vector).is_some() => Ok(Some(vector)),
            Ok(_) | Err(MemoryPayloadError::NoSubjectKey | MemoryPayloadError::NoSpaceKey) => {
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn require(&self, identity: SpaceIdentity) -> Result<(), SpaceVectorsError> {
        if self.identity == identity {
            Ok(())
        } else {
            Err(SpaceVectorsError::ForeignGeneration)
        }
    }
}

fn owns_memory(scope: RowScope, id: MemoryId, row: &MemoryMetadata) -> bool {
    row.memory_id() == id
        && id.namespace() == scope.namespace()
        && row.namespace_id == scope.namespace_id
        && row.space_id_bytes == scope.space_id_bytes
}

impl ResidentSpaceRead {
    /// The disk probe's candidate `keys` the vector lane may score on `snapshot`, ascending:
    /// each row present in the snapshot, owned by this generation, admitted by the read
    /// (active, or restorable when `restorable_tombstones`) and embedded by the cue's
    /// `model`. `keys` must be ascending. The recall re-checks the read's predicates on the
    /// same snapshot when it scores the lane's candidates.
    pub fn admit_probe_keys(
        &self,
        snapshot: &PinnedRecordsSnapshot,
        keys: &[MemoryId],
        model: [u8; 16],
        restorable_tombstones: bool,
    ) -> Result<Vec<MemoryId>, super::QueryExecutionError> {
        snapshot.check_identity(self.identity())?;
        let phase = snapshot.phase();
        let reads = MemoryRead::open(phase.transaction(), phase.scope(), None)
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut admitted = Vec::with_capacity(keys.len());
        for &id in keys {
            if reads
                .source(id, restorable_tombstones)
                .map_err(ResidentSpaceRecordsError::from)?
                .is_some_and(|row| row.embedding_model_fp == model)
            {
                admitted.push(id);
            }
        }
        Ok(admitted)
    }
}

/// Run `body` over one snapshot of `read`'s generation, opened with `keys`.
/// The generation's segment handles are held for the call; warm index locks
/// are taken only inside it, never around it.
///
/// # Errors
/// The snapshot or frame directory cannot be opened, or `body` fails.
pub fn with_vector_snapshot<T, E: From<SpaceVectorsError>>(
    read: &ResidentSpaceRead,
    keys: &dyn SubjectDataKeys,
    body: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> Result<T, E>,
) -> Result<T, E> {
    let identity = read.identity();
    let paths = read.frame_paths().map_err(|error| E::from(error.into()))?;
    read.with_scoped_snapshot(
        |error| E::from(error.into()),
        |txn, scope| {
            let (result, _work) = read.with_frame_reader(txn, WARM_FRAME_CACHE_BYTES, |frames| {
                body(&mut SpaceVectorSnapshot::new(
                    identity,
                    scope.namespace(),
                    txn,
                    frames,
                    &paths,
                    keys,
                ))
            });
            result
        },
    )
}

/// Run `body` over the caller's records snapshot `phase` of `read`'s generation, opened with
/// `keys`, so a multi-step read sees one snapshot throughout. The generation's segment
/// handles are held for the call.
///
/// # Errors
/// The snapshot belongs to another generation, the frame directory cannot be opened, or
/// `body` fails.
pub fn with_vector_snapshot_on<T, E: From<SpaceVectorsError>>(
    read: &ResidentSpaceRead,
    phase: &RecordsPhaseSnapshot<'_>,
    keys: &dyn SubjectDataKeys,
    body: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> Result<T, E>,
) -> Result<T, E> {
    let identity = read.identity();
    let scope = phase.scope();
    if scope != RowScope::new(scope.namespace(), identity.space()) {
        return Err(E::from(SpaceVectorsError::ForeignGeneration));
    }
    let paths = read.frame_paths().map_err(|error| E::from(error.into()))?;
    let txn = phase.transaction();
    let (result, _work) = read.with_frame_reader(txn, WARM_FRAME_CACHE_BYTES, |frames| {
        body(&mut SpaceVectorSnapshot::new(
            identity,
            scope.namespace(),
            txn,
            frames,
            &paths,
            keys,
        ))
    });
    result
}

/// Run `framed` over one snapshot of `read`'s generation, opened with `keys`,
/// then `rows` over the same snapshot's rows once the frame reader is
/// released: the generation's segment handles are held only for `framed`,
/// so a recall that reads frames while `rows` runs never waits for it.
///
/// # Errors
/// The snapshot or frame directory cannot be opened, or either body fails.
pub fn with_vector_snapshot_then_rows<A, T, E: From<SpaceVectorsError>>(
    read: &ResidentSpaceRead,
    keys: &dyn SubjectDataKeys,
    framed: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> Result<A, E>,
    rows: impl FnOnce(A, &SpaceRows<'_>) -> Result<T, E>,
) -> Result<T, E> {
    let identity = read.identity();
    let paths = read.frame_paths().map_err(|error| E::from(error.into()))?;
    read.with_scoped_snapshot(
        |error| E::from(error.into()),
        |txn, scope| {
            let (framed, _work) = read.with_frame_reader(txn, WARM_FRAME_CACHE_BYTES, |frames| {
                framed(&mut SpaceVectorSnapshot::new(
                    identity,
                    scope.namespace(),
                    txn,
                    frames,
                    &paths,
                    keys,
                ))
            });
            rows(framed?, &SpaceRows::new(identity, scope.namespace(), txn))
        },
    )
}

/// Where one warm index stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmState {
    Cold,
    Warming { rows: usize },
    Warm { rows: usize },
    OverCapacity,
}

/// What one warming step left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmStep {
    /// More rows remain; this step visited `rows` stored rows.
    Warming { rows: u32 },
    /// Every stored row was visited.
    Warm,
    /// The generation holds more vectors than the index admits.
    OverCapacity,
}

/// The nearest entity vectors of one embedding model.
#[derive(Clone, Debug, PartialEq)]
pub enum EntityHits {
    /// `(entity, cosine)`, highest first, ties by entity.
    Hits(Vec<(EntityId, f32)>),
    /// The index did not finish warming within the call's steps.
    Warming,
    /// The generation holds more entity vectors than the index admits.
    OverCapacity,
}

enum WarmIndex<K> {
    Cold,
    Warming {
        after: Option<K>,
        index: FlatVectorIndex<K>,
    },
    Warm(FlatVectorIndex<K>),
    OverCapacity,
}

impl<K: Copy + Ord> WarmIndex<K> {
    fn state(&self) -> WarmState {
        match self {
            Self::Cold => WarmState::Cold,
            Self::Warming { index, .. } => WarmState::Warming { rows: index.len() },
            Self::Warm(index) => WarmState::Warm { rows: index.len() },
            Self::OverCapacity => WarmState::OverCapacity,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Warming { index, .. } | Self::Warm(index) => index.bytes(),
            Self::Cold | Self::OverCapacity => 0,
        }
    }

    fn index_mut(&mut self) -> Option<&mut FlatVectorIndex<K>> {
        match self {
            Self::Warming { index, .. } | Self::Warm(index) => Some(index),
            Self::Cold | Self::OverCapacity => None,
        }
    }

    /// The cursor a step starts from, or the step's answer when the index
    /// needs none.
    fn cursor(&self) -> Result<Option<K>, WarmStep> {
        match self {
            Self::Cold => Ok(None),
            Self::Warming { after, .. } => Ok(*after),
            Self::Warm(_) => Err(WarmStep::Warm),
            Self::OverCapacity => Err(WarmStep::OverCapacity),
        }
    }

    /// Insert one step's `rows`, read from the cursor the step started at
    /// through `last`, and advance the cursor; `done` when the step reached
    /// the end. Every row before that starting cursor was inserted by an
    /// earlier step, so a step that reached the end leaves the index warm. A
    /// step that overlaps a concurrent one only re-inserts rows it holds.
    fn absorb(
        &mut self,
        capacity: NonZeroUsize,
        last: Option<K>,
        done: bool,
        rows: &[WarmVector<K>],
    ) -> WarmStep {
        let (after, mut index) = match std::mem::replace(self, Self::OverCapacity) {
            Self::Cold => (None, new_index(capacity)),
            Self::Warming { after, index } => (after, index),
            Self::Warm(index) => {
                *self = Self::Warm(index);
                return WarmStep::Warm;
            }
            Self::OverCapacity => return WarmStep::OverCapacity,
        };
        for row in rows {
            let partition = subject_partition(row.subject);
            if index
                .insert(row.key, partition, row.model, &row.vector)
                .is_err()
            {
                return WarmStep::OverCapacity;
            }
        }
        if done {
            *self = Self::Warm(index);
            return WarmStep::Warm;
        }
        *self = Self::Warming {
            after: after.max(last),
            index,
        };
        WarmStep::Warming {
            rows: u32::try_from(rows.len()).unwrap_or(u32::MAX),
        }
    }

    /// Insert rows written after the index started warming. A cold index
    /// starts warming with them; the full read still follows.
    fn admit(&mut self, capacity: NonZeroUsize, rows: &[WarmVector<K>]) -> bool {
        if matches!(self, Self::Cold) {
            *self = Self::Warming {
                after: None,
                index: new_index(capacity),
            };
        }
        let Some(index) = self.index_mut() else {
            return false;
        };
        for row in rows {
            let partition = subject_partition(row.subject);
            if index
                .insert(row.key, partition, row.model, &row.vector)
                .is_err()
            {
                *self = Self::OverCapacity;
                return false;
            }
        }
        true
    }
}

fn new_index<K: Copy + Ord>(capacity: NonZeroUsize) -> FlatVectorIndex<K> {
    FlatVectorIndex::with_capacity(capacity.get())
}

/// One vector a warm index holds: its key, the subject whose key seals it
/// (`None` for the space key) and the embedding model that produced it.
#[derive(Clone, Copy)]
pub struct WarmVector<K> {
    key: K,
    subject: Option<SubjectId>,
    model: [u8; 16],
    vector: [f32; VECTOR_DIM],
}

impl<K> WarmVector<K> {
    pub fn new(
        key: K,
        subject: Option<SubjectId>,
        model: [u8; 16],
        vector: [f32; VECTOR_DIM],
    ) -> Self {
        Self {
            key,
            subject,
            model,
            vector,
        }
    }
}

impl<K: std::fmt::Debug> std::fmt::Debug for WarmVector<K> {
    /// Prints shape only; a vector reconstructs the text it embeds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarmVector")
            .field("key", &self.key)
            .field("subject", &self.subject)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// The partition a vector sealed under `subject` is filed under.
pub fn subject_partition(subject: Option<SubjectId>) -> VectorTag {
    subject.map_or(SPACE_PARTITION, SubjectId::to_bytes)
}

/// The revision of one resident memory index.
#[derive(Clone, Debug)]
pub struct MemoryRevision {
    resident: Arc<()>,
    revision: u64,
}

impl PartialEq for MemoryRevision {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.resident, &other.resident) && self.revision == other.revision
    }
}

impl Eq for MemoryRevision {}

struct ResidentMemoryIndex {
    index: WarmIndex<MemoryId>,
    revision: u64,
    changing: bool,
}

impl ResidentMemoryIndex {
    fn advance(&mut self) {
        self.revision = self
            .revision
            .checked_add(1)
            .expect("memory revision exhausted");
    }
}

/// A lane apply that can change the set of active memory vectors.
#[must_use]
pub struct MemoryChange<'a> {
    vectors: &'a ResidentSpaceVectors,
    completed: bool,
}

impl MemoryChange<'_> {
    /// Reconcile the applied write and publish its memory revision.
    /// Retired memories are tombstoned in the ANN index; an invalidating
    /// write drops it.
    pub fn finish(mut self, retired: impl Iterator<Item = MemoryId>, invalidate: bool) {
        let retired: Vec<MemoryId> = retired.collect();
        {
            let mut memories = self.vectors.memories.lock();
            if invalidate || !retired.is_empty() {
                if let Some(index) = memories.index.index_mut() {
                    for id in &retired {
                        index.remove(*id);
                    }
                }
                memories.advance();
            }
            memories.changing = false;
        }
        if invalidate {
            self.vectors.memory_ann.invalidate();
        } else {
            self.vectors.memory_ann.retire(&retired);
        }
        self.completed = true;
    }
}

impl Drop for MemoryChange<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let discarded = {
                let mut memories = self.vectors.memories.lock();
                let discarded = std::mem::replace(&mut memories.index, WarmIndex::Cold);
                memories.advance();
                memories.changing = false;
                discarded
            };
            drop(discarded);
            self.vectors.memory_ann.invalidate();
        }
    }
}

/// The rows and heap bytes the warm vector sets of one space generation
/// hold. Bytes count each set's reserved capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VectorFootprint {
    memories: Option<usize>,
    memory_bytes: usize,
    entity_bytes: usize,
    statement_bytes: usize,
    hype_bytes: usize,
    memory_ann_bytes: usize,
}

impl VectorFootprint {
    /// The active memories a warm memory index holds; `None` while the index
    /// is cold, warming or over capacity, when it holds no exact count.
    pub fn memories(&self) -> Option<usize> {
        self.memories
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    pub fn entity_bytes(&self) -> usize {
        self.entity_bytes
    }

    pub fn statement_bytes(&self) -> usize {
        self.statement_bytes
    }

    pub fn hype_bytes(&self) -> usize {
        self.hype_bytes
    }

    /// Budget bytes the ANN memory index holds.
    pub fn memory_ann_bytes(&self) -> usize {
        self.memory_ann_bytes
    }

    /// Heap bytes of all four sets and the ANN memory index.
    pub fn bytes(&self) -> usize {
        self.memory_bytes
            + self.entity_bytes
            + self.statement_bytes
            + self.hype_bytes
            + self.memory_ann_bytes
    }
}

/// The warm memory, entity and statement vector indexes of one space generation.
pub struct ResidentSpaceVectors {
    identity: SpaceIdentity,
    capacity: NonZeroUsize,
    memory_resident: Arc<()>,
    memories: Mutex<ResidentMemoryIndex>,
    entities: Mutex<WarmIndex<EntityId>>,
    statements: ResidentStatementVectors,
    hype: ResidentHypeVectors,
    memory_ann: MemoryAnn,
    disk_ivf: DiskIvf,
    recall_costs: SpaceRecallCosts,
}

impl ResidentSpaceVectors {
    /// Cold indexes for generation `identity`. The memory and entity indexes
    /// each hold at most the slot's [`SlotStoreBounds::warm_vector_rows`].
    #[must_use]
    pub fn new(identity: SpaceIdentity, store: SlotStoreBounds) -> Arc<Self> {
        Arc::new(Self {
            identity,
            capacity: store.warm_vector_rows(),
            memory_resident: Arc::new(()),
            memories: Mutex::new(ResidentMemoryIndex {
                index: WarmIndex::Cold,
                revision: 0,
                changing: false,
            }),
            entities: Mutex::new(WarmIndex::Cold),
            statements: ResidentStatementVectors::cold(),
            hype: ResidentHypeVectors::cold(),
            memory_ann: MemoryAnn::new(identity, IndexParams::default())
                .expect("the default index parameters are in range"),
            disk_ivf: DiskIvf::new(),
            recall_costs: SpaceRecallCosts::default(),
        })
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// Row limit for the memory and entity indexes.
    pub fn capacity(&self) -> NonZeroUsize {
        self.capacity
    }

    pub fn statements(&self) -> &ResidentStatementVectors {
        &self.statements
    }

    /// The generation's answered-question vectors.
    pub fn hype(&self) -> &ResidentHypeVectors {
        &self.hype
    }

    /// The generation's approximate memory index for recall.
    pub fn memory_ann(&self) -> &MemoryAnn {
        &self.memory_ann
    }

    /// The generation's published disk-tier memory index.
    pub fn disk_ivf(&self) -> &DiskIvf {
        &self.disk_ivf
    }

    /// The generation's measured recall costs outside the memory-vector lane.
    pub fn recall_costs(&self) -> &SpaceRecallCosts {
        &self.recall_costs
    }

    /// Whether `set` is ready for a recall; `None` while a change holds it.
    pub fn try_readiness(&self, set: ResidentVectorSet) -> Option<VectorSetReadiness> {
        match set {
            ResidentVectorSet::Statements => self.statements.try_readiness(),
            ResidentVectorSet::AnsweredQuestions => self.hype.try_readiness(),
        }
    }

    /// Whether `set` is ready for a recall, waiting for its lock while a
    /// change holds it; on an executor thread use [`Self::try_readiness`].
    pub fn readiness(&self, set: ResidentVectorSet) -> VectorSetReadiness {
        match set {
            ResidentVectorSet::Statements => self.statements.readiness(),
            ResidentVectorSet::AnsweredQuestions => self.hype.readiness(),
        }
    }

    /// Heap bytes all four sets and the ANN memory index hold now.
    pub fn bytes(&self) -> usize {
        self.footprint().bytes()
    }

    /// What the four sets hold now, read from their lengths and reserved
    /// capacities; never visits a row.
    pub fn footprint(&self) -> VectorFootprint {
        let (memories, memory_bytes) = {
            let memories = self.memories.lock();
            let warm = match &memories.index {
                WarmIndex::Warm(index) => Some(index.len()),
                WarmIndex::Cold | WarmIndex::Warming { .. } | WarmIndex::OverCapacity => None,
            };
            (warm, memories.index.bytes())
        };
        VectorFootprint {
            memories,
            memory_bytes,
            entity_bytes: self.entities.lock().bytes(),
            statement_bytes: self.statements.bytes(),
            hype_bytes: self.hype.bytes(),
            memory_ann_bytes: usize::try_from(self.memory_ann.bytes()).unwrap_or(usize::MAX),
        }
    }

    pub fn memory_state(&self) -> WarmState {
        self.memories.lock().index.state()
    }

    pub fn entity_state(&self) -> WarmState {
        self.entities.lock().state()
    }

    /// Capture the memory revision before opening a storage snapshot.
    pub fn memory_revision(&self) -> Option<MemoryRevision> {
        let memories = self.memories.lock();
        (!memories.changing).then(|| MemoryRevision {
            resident: Arc::clone(&self.memory_resident),
            revision: memories.revision,
        })
    }

    pub fn memory_revision_is_current(&self, revision: &MemoryRevision) -> bool {
        self.lock_memory_revision(revision).is_ok()
    }

    fn lock_memory_revision(
        &self,
        revision: &MemoryRevision,
    ) -> Result<parking_lot::MutexGuard<'_, ResidentMemoryIndex>, SpaceVectorsError> {
        let memories = self.memories.lock();
        if memories.changing
            || memories.revision != revision.revision
            || !Arc::ptr_eq(&self.memory_resident, &revision.resident)
        {
            return Err(SpaceVectorsError::MemoryRevisionChanged);
        }
        Ok(memories)
    }

    /// Reserve the memory transition before a serialized lane apply.
    pub fn begin_memory_change(&self) -> MemoryChange<'_> {
        let mut memories = self.memories.lock();
        assert!(!memories.changing, "overlapping memory lane applies");
        memories.changing = true;
        MemoryChange {
            vectors: self,
            completed: false,
        }
    }

    /// Read and insert the next [`WARM_ROWS_PER_STEP`] memory rows of
    /// `snapshot`. Inactive rows and rows without a usable vector are
    /// skipped. A generation with more memory rows than the index admits is
    /// `OverCapacity` without reading any.
    ///
    /// # Errors
    /// A foreign snapshot or a superseded revision, or a row or frame that cannot be read.
    pub fn warm_memories(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
        revision: &MemoryRevision,
    ) -> Result<WarmStep, SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let from = match self.lock_memory_revision(revision)?.index.cursor() {
            Ok(from) => from,
            Err(step) => return Ok(step),
        };
        let table = snapshot.txn.open_table(MEMORIES_TABLE)?;
        if table.len()? > self.capacity.get() as u64 {
            self.lock_memory_revision(revision)?.index = WarmIndex::OverCapacity;
            return Ok(WarmStep::OverCapacity);
        }
        let lower = from.map_or(std::ops::Bound::Unbounded, |id| {
            std::ops::Bound::Excluded(id.to_be_bytes())
        });
        let mut rows = Vec::new();
        let mut last = from;
        let mut visited = 0;
        let mut done = true;
        let upper: std::ops::Bound<[u8; 16]> = std::ops::Bound::Unbounded;
        for entry in table.range((lower, upper))? {
            if visited == WARM_ROWS_PER_STEP {
                done = false;
                break;
            }
            let (key, row) = entry?;
            let id = MemoryId::from_be_bytes(key.value());
            let row = row.value();
            snapshot.check_owner(id, &row)?;
            visited += 1;
            last = Some(id);
            if !row.is_active() {
                continue;
            }
            if let Some(vector) = snapshot.memory_vector(&row)? {
                rows.push(WarmVector::new(
                    id,
                    row.subject(),
                    row.embedding_model_fp,
                    vector,
                ));
            }
        }
        drop(table);
        #[cfg(test)]
        if let Some(before_publish) = snapshot.before_memory_publish.take() {
            before_publish();
        }
        let step =
            self.lock_memory_revision(revision)?
                .index
                .absorb(self.capacity, last, done, &rows);
        Ok(match step {
            WarmStep::Warming { .. } => WarmStep::Warming {
                rows: u32::try_from(visited).unwrap_or(u32::MAX),
            },
            other => other,
        })
    }

    /// Insert memories read from `snapshot` into a warm or warming index.
    /// Returns `false` when the index is cold or over capacity, or became
    /// over capacity on this insert.
    ///
    /// # Errors
    /// A foreign snapshot or a superseded revision.
    pub fn admit_memories(
        &self,
        snapshot: &SpaceVectorSnapshot<'_, '_, '_>,
        revision: &MemoryRevision,
        rows: &[WarmVector<MemoryId>],
    ) -> Result<bool, SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let mut memories = self.lock_memory_revision(revision)?;
        if matches!(memories.index, WarmIndex::Cold) {
            return Ok(false);
        }
        Ok(memories.index.admit(self.capacity, rows))
    }

    /// The `k` nearest memories to `query` filed under `partition` and
    /// embedded by `model`, from a warm index; `None` unless warm.
    ///
    /// # Errors
    /// A foreign snapshot.
    pub fn memory_neighbours(
        &self,
        snapshot: &SpaceRows<'_>,
        query: &[f32; VECTOR_DIM],
        partition: VectorTag,
        model: [u8; 16],
        k: usize,
    ) -> Result<Option<Vec<(MemoryId, f32)>>, SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let index = self.memories.lock();
        let WarmIndex::Warm(index) = &index.index else {
            return Ok(None);
        };
        Ok(Some(
            index.top_k(query, k, |p, m| *p == partition && *m == model),
        ))
    }

    /// Drop memories `snapshot` shows retired.
    ///
    /// # Errors
    /// A foreign snapshot or a superseded revision.
    pub fn forget_memories(
        &self,
        snapshot: &SpaceRows<'_>,
        revision: &MemoryRevision,
        ids: &[MemoryId],
    ) -> Result<(), SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let mut memories = self.lock_memory_revision(revision)?;
        if let Some(index) = memories.index.index_mut() {
            for id in ids {
                index.remove(*id);
            }
        }
        Ok(())
    }

    /// Read and insert the next page of the generation's stored entity
    /// vectors. Vectors of retired entities and vectors whose sealing key was
    /// destroyed are skipped.
    ///
    /// # Errors
    /// A foreign snapshot, or a pointer row or frame that cannot be read.
    pub fn warm_entities(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    ) -> Result<WarmStep, SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let from = match self.entities.lock().cursor() {
            Ok(from) => from,
            Err(step) => return Ok(step),
        };
        let page = entity_vector_rows(
            snapshot.txn,
            snapshot.entity_frames,
            snapshot.scope,
            snapshot.keys,
            from,
            WARM_ROWS_PER_STEP,
        )?;
        let visited = page.rows.len();
        let last = page.resume_after;
        let done = last.is_none();
        let rows: Vec<_> = page
            .rows
            .iter()
            .map(|row| WarmVector::new(row.entity, row.sealed_under, row.model_fp, row.vector))
            .collect();
        drop(page);
        let step = self
            .entities
            .lock()
            .absorb(self.capacity, last, done, &rows);
        Ok(match step {
            WarmStep::Warming { .. } => WarmStep::Warming {
                rows: u32::try_from(visited).unwrap_or(u32::MAX),
            },
            other => other,
        })
    }

    /// Insert entity vectors a write lane committed after the index started
    /// warming, replacing any row of the same entity.
    ///
    /// # Errors
    /// [`SpaceVectorsError::ForeignGeneration`] for another generation's
    /// vectors.
    pub fn admit_entities(
        &self,
        identity: SpaceIdentity,
        rows: &[WarmVector<EntityId>],
    ) -> Result<bool, SpaceVectorsError> {
        if identity != self.identity {
            return Err(SpaceVectorsError::ForeignGeneration);
        }
        Ok(self.entities.lock().admit(self.capacity, rows))
    }

    /// Drop entity vectors whose stored rows generation `identity` dropped.
    /// A warming read that began before the drop may insert a dropped row
    /// again; callers re-check every hit.
    ///
    /// # Errors
    /// [`SpaceVectorsError::ForeignGeneration`] for another generation's
    /// entities.
    pub fn forget_entities(
        &self,
        identity: SpaceIdentity,
        ids: &[EntityId],
    ) -> Result<(), SpaceVectorsError> {
        if identity != self.identity {
            return Err(SpaceVectorsError::ForeignGeneration);
        }
        if let Some(index) = self.entities.lock().index_mut() {
            for id in ids {
                index.remove(*id);
            }
        }
        Ok(())
    }

    /// The `k` nearest entity vectors to `query` among vectors of embedding
    /// model `model` alone, warming the index first for at most as many
    /// steps as a full index takes.
    ///
    /// # Errors
    /// A foreign snapshot, or a warming read that fails.
    pub fn entity_hits(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
        model: [u8; 16],
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Result<EntityHits, SpaceVectorsError> {
        let steps = self.capacity.get().div_ceil(WARM_ROWS_PER_STEP) + 1;
        let mut step = self.warm_entities(snapshot)?;
        for _ in 1..steps {
            if !matches!(step, WarmStep::Warming { .. }) {
                break;
            }
            step = self.warm_entities(snapshot)?;
        }
        match step {
            WarmStep::Warming { .. } => return Ok(EntityHits::Warming),
            WarmStep::OverCapacity => return Ok(EntityHits::OverCapacity),
            WarmStep::Warm => {}
        }
        let index = self.entities.lock();
        let WarmIndex::Warm(index) = &*index else {
            return Ok(match index.state() {
                WarmState::OverCapacity => EntityHits::OverCapacity,
                _ => EntityHits::Warming,
            });
        };
        Ok(EntityHits::Hits(index.top_k(query, k, |_, m| *m == model)))
    }
}

/// One space generation on disk with memories, their timeline rows and
/// sealed vector frames, and entity vectors, for warm-index tests.
#[cfg(test)]
pub mod fixture {
    use brain_core::bounds::SlotStoreBounds;
    use brain_core::{
        EntityId, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId, TrustTier,
        VECTOR_DIM,
    };
    use brain_metadata::memory_frames::GenerationFrameReader;
    use brain_metadata::tables::memory::{
        flags, set_timeline_posting, space_timeline_key, MemoryMetadata, MemorySubject,
        MEMORIES_TABLE,
    };
    use brain_metadata::{
        commit_space_derivation, commit_space_entity_vectors, entity_embed_queue,
        memory_vector_pointer_put, DerivationOrigin, DerivationSettlement, DerivedEntity,
        DerivedGraph, EmbedCandidate, FrameCrypto, InMemoryEntityKeys, MetadataDb, QualifiedName,
        RowScope, SealedUnder, SpaceDerivation, SpaceEntityVectors, SubjectDataKeys, VectorPointer,
    };
    use brain_storage::frames::pipeline::FrameAppender;
    use brain_storage::frames::writer::FrameKey;
    use brain_storage::frames::SegmentHandles;
    use brain_storage::layout::SpacePaths;
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use parking_lot::Mutex;
    use redb::ReadableTable;

    use super::SpaceVectorSnapshot;

    pub const NAMESPACE: NamespaceId = NamespaceId(7);
    pub const MODEL: [u8; 16] = [0x4D; 16];
    pub const OTHER_MODEL: [u8; 16] = [0x4E; 16];
    pub const ALICE: SubjectId = SubjectId::from_bytes([0x22; 16]);
    pub const BOB: SubjectId = SubjectId::from_bytes([0x23; 16]);
    pub const AT: u64 = 1_700_000_000_000_000_000;
    pub const SECOND: u64 = 1_000_000_000;

    pub fn space() -> SpaceId {
        SpaceId::from([8; 16])
    }

    /// Generation `generation` of the one test space.
    pub fn identity(generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            space(),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    pub fn keys() -> InMemoryEntityKeys {
        let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
        keys.admit_subject(ALICE, [0x33; 32]);
        keys.admit_subject(BOB, [0x34; 32]);
        keys
    }

    pub fn id(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    pub fn entity(id: u8) -> EntityId {
        EntityId::from_bytes([id; 16])
    }

    /// A unit vector along `lane`.
    pub fn axis(lane: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[lane] = 1.0;
        v
    }

    /// `cos` of the angle to `axis(a)`, the rest along `axis(b)`.
    pub fn toward(a: usize, b: usize, cos: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0; VECTOR_DIM];
        v[a] = cos;
        v[b] = (1.0 - cos * cos).sqrt();
        v
    }

    /// Deterministic pseudo-random vector, lanes in [-1, 1).
    pub fn random(seed: u64) -> [f32; VECTOR_DIM] {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = [0.0f32; VECTOR_DIM];
        for lane in &mut v {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *lane = f32::from(u16::try_from(state >> 48).unwrap()) / 32768.0 - 1.0;
        }
        v
    }

    #[derive(Clone, Copy)]
    pub struct Memory {
        pub slot: u64,
        pub subject: Option<SubjectId>,
        pub session: u64,
        pub at: u64,
        pub model: [u8; 16],
        pub vector: Option<[f32; VECTOR_DIM]>,
    }

    impl Memory {
        /// Session 1, no subject, `slot` seconds after [`AT`], [`MODEL`].
        pub fn new(slot: u64, vector: [f32; VECTOR_DIM]) -> Self {
            Self {
                slot,
                subject: None,
                session: 1,
                at: AT + slot * SECOND,
                model: MODEL,
                vector: Some(vector),
            }
        }
    }

    pub struct Generation {
        _dir: tempfile::TempDir,
        pub identity: SpaceIdentity,
        pub db: MetadataDb,
        pub frames: SpacePaths,
        next_lsn: Mutex<u64>,
    }

    impl Generation {
        pub fn new(generation: u8) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
            let txn = db.write_txn().unwrap();
            brain_metadata::test_support::fixture_entity_types(&txn, NAMESPACE.raw());
            txn.commit().unwrap();
            let frames = SpacePaths::at(dir.path().join("ns"), space());
            std::fs::create_dir_all(frames.vectors()).unwrap();
            Self {
                _dir: dir,
                identity: identity(generation),
                db,
                frames,
                next_lsn: Mutex::new(2),
            }
        }

        /// Publish a generation with sealed vectors and open its resident records.
        pub fn resident(
            memories: &[Memory],
            text: &str,
        ) -> (crate::executor::ResidentSpaceRecords, tempfile::TempDir) {
            Self::resident_in_frames(memories, text, memories.len().max(1))
        }

        /// [`Self::resident`] with the vectors sealed `frame_rows` to a frame, the way writes
        /// committed in small batches seal them.
        pub fn resident_in_frames(
            memories: &[Memory],
            text: &str,
            frame_rows: usize,
        ) -> (crate::executor::ResidentSpaceRecords, tempfile::TempDir) {
            use std::num::NonZeroU64;
            use std::sync::Arc;

            use brain_crypto::{
                generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica,
            };
            use brain_metadata::{
                test_support::write_memory_text, GenerationKeyState, GenerationRootKeys,
                PublishedSpaceRecords, SpacePlacements, SpaceProvisionOutcome,
                SpacePublicationContinuation, StagedSpaceRegistration,
            };
            use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};

            use crate::executor::{ResidentSpaceRecords, SpaceReadCapacity};

            let dir = tempfile::tempdir().unwrap();
            let catalog =
                NamespaceCatalog::reconcile(dir.path(), &[(NAMESPACE.raw(), "fixture".into())])
                    .unwrap();
            let namespace = catalog.lookup(NAMESPACE).unwrap();
            std::fs::create_dir_all(namespace.root()).unwrap();
            let control = MetadataDb::open(namespace.metadata_db()).unwrap();
            let placement_limit = NonZeroU64::MIN;
            SpacePlacements::new(control.db(), namespace.uuid(), placement_limit)
                .unwrap()
                .initialize()
                .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let signer = LogSigner::generate().unwrap();
            let mut custody = GenerationKeystore::create(
                &dir.path().join("custody"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let store = SlotStoreBounds::default();
            let placement = {
                let mut publication = SpacePublicationContinuation::new(
                    &control,
                    &catalog,
                    NAMESPACE,
                    &mut custody,
                    &ring,
                    store.page_cache_bytes(),
                    placement_limit,
                )
                .unwrap();
                let registration = StagedSpaceRegistration::new(
                    namespace.uuid(),
                    space(),
                    [4; 16],
                    AT,
                    "fixture".into(),
                    None,
                )
                .unwrap();
                let SpaceProvisionOutcome::Published(receipt) =
                    publication.provision_first(registration).unwrap()
                else {
                    panic!("fresh fixture must publish its generation");
                };
                publication
                    .active_after_publication(receipt)
                    .unwrap()
                    .placement()
            };

            let identity = placement.intent().identity();
            let paths = SpaceGenerationPaths::new(dir.path(), &namespace, identity).unwrap();
            let GenerationKeyState::Live(key) =
                GenerationRootKeys::new(identity, &mut custody, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("published fixture must hold a generation key");
            };
            let (db, pin) = PublishedSpaceRecords::pin(&paths, placement, key)
                .unwrap()
                .open_clean_pinned(store.page_cache_bytes())
                .unwrap();
            let generation = Self {
                _dir: dir,
                identity,
                db,
                frames: pin.generation().frame_paths().unwrap(),
                next_lsn: Mutex::new(2),
            };
            for batch in memories.chunks(frame_rows) {
                generation.add(batch);
            }
            let txn = generation.db.write_txn().unwrap();
            for memory in memories {
                write_memory_text(&txn, id(memory.slot), text);
            }
            {
                let rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut writer =
                    brain_metadata::VersionWriter::open(&txn, generation.scope()).unwrap();
                let stamp = brain_metadata::RecordStamp::new(AT, generation.lsn(), 0);
                for memory in memories {
                    let row = rows
                        .get(id(memory.slot).to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value();
                    brain_metadata::tables::memory::MemoryVersion::publish(
                        &mut writer,
                        stamp,
                        &row,
                    )
                    .unwrap();
                }
            }
            txn.commit().unwrap();
            let Self { db, _dir, .. } = generation;
            drop(db);
            let resident = ResidentSpaceRecords::open_with_readers(
                pin,
                NAMESPACE,
                &catalog,
                store,
                SpaceReadCapacity::DEFAULT,
            )
            .unwrap();
            (resident, _dir)
        }

        fn scope(&self) -> RowScope {
            RowScope::new(NAMESPACE, space())
        }

        /// Store `memories` as active rows with timeline rows and, for those
        /// with a vector, sealed frames under their subject's key.
        pub fn add(&self, memories: &[Memory]) {
            let keys = keys();
            let crypto = FrameCrypto::new(self.scope(), &keys);
            let mut appender =
                FrameAppender::open(self.frames.clone(), space(), "memory_embedding").unwrap();
            let mut placements = Vec::new();
            for m in memories {
                if let Some(vector) = m.vector {
                    let key = FrameKey {
                        space: space(),
                        subject: m.subject,
                    };
                    placements.extend(
                        appender
                            .push(&crypto, key, id(m.slot).raw(), vector)
                            .unwrap(),
                    );
                }
            }
            placements.extend(appender.flush(&crypto).unwrap());
            let txn = self.db.write_txn().unwrap();
            {
                let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut writer = brain_metadata::VersionWriter::open(&txn, self.scope()).unwrap();
                let stamp = brain_metadata::RecordStamp::new(AT, self.lsn(), 0);
                for m in memories {
                    let row = MemoryMetadata::new_active(
                        id(m.slot),
                        NAMESPACE,
                        space(),
                        SessionId(m.session),
                        m.slot,
                        1,
                        m.subject.map(|s| MemorySubject::new(s).unwrap()),
                        TrustTier::Observed,
                        MemoryKind::Episodic,
                        m.model,
                        0.5,
                        0,
                        m.at,
                    );
                    rows.insert(id(m.slot).to_be_bytes(), &row).unwrap();
                    brain_metadata::tables::memory::MemoryVersion::publish(
                        &mut writer,
                        stamp,
                        &row,
                    )
                    .unwrap();
                    let key = space_timeline_key(
                        NAMESPACE.raw(),
                        space().into(),
                        m.at,
                        m.session,
                        id(m.slot).to_be_bytes(),
                    );
                    set_timeline_posting(&txn, &key, true).unwrap();
                }
            }
            for placement in placements {
                let subject = memories
                    .iter()
                    .find(|m| id(m.slot).raw() == placement.row_id)
                    .and_then(|m| m.subject);
                let pointer = VectorPointer::new(
                    placement.segment,
                    placement.frame_offset,
                    placement.row_index,
                    if subject.is_some() {
                        SealedUnder::Subject
                    } else {
                        SealedUnder::Space
                    },
                )
                .unwrap();
                memory_vector_pointer_put(&txn, MemoryId::from_raw(placement.row_id), pointer)
                    .unwrap();
            }
            txn.commit().unwrap();
        }

        /// Store a full [`brain_core::similarity_calibration::SAMPLE`] of
        /// memory-text pairs under `model` whose bar lies just below
        /// `least_related`, so exactly the cosines at or above it are related.
        pub fn calibrate(&self, model: [u8; 16], least_related: f32) {
            use brain_core::similarity_calibration::{SimilarityPopulation, SAMPLE};
            let bar = f32::from_bits(least_related.to_bits() - 1);
            let samples: Vec<_> = (0..SAMPLE as u64)
                .map(|draw| brain_metadata::PairSample::new(bar, draw))
                .collect();
            let txn = self.db.write_txn().unwrap();
            brain_metadata::observe_calibration(
                &txn,
                model,
                SimilarityPopulation::MemoryText,
                &samples,
            )
            .unwrap();
            txn.commit().unwrap();
        }

        /// Mark memory `slot` forgotten, leaving its row and timeline entry.
        pub fn forget(&self, slot: u64) {
            self.set_active(slot, false);
        }

        pub fn restore(&self, slot: u64) {
            self.set_active(slot, true);
        }

        fn set_active(&self, slot: u64, active: bool) {
            let txn = self.db.write_txn().unwrap();
            {
                let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut row = rows.get(id(slot).to_be_bytes()).unwrap().unwrap().value();
                if active {
                    row.flags |= flags::ACTIVE;
                } else {
                    row.flags &= !flags::ACTIVE;
                }
                rows.insert(id(slot).to_be_bytes(), &row).unwrap();
                let mut writer = brain_metadata::VersionWriter::open(&txn, self.scope()).unwrap();
                let stamp = brain_metadata::RecordStamp::new(AT, self.lsn(), 0);
                brain_metadata::tables::memory::MemoryVersion::publish(&mut writer, stamp, &row)
                    .unwrap();
            }
            txn.commit().unwrap();
        }

        fn lsn(&self) -> u64 {
            let mut next = self.next_lsn.lock();
            *next += 1;
            *next
        }

        /// Create entities `(id, name, subject)` and store each one's vector
        /// of `model`.
        pub fn add_entities(
            &self,
            model: [u8; 16],
            entities: &[(u8, &str, Option<SubjectId>, [f32; VECTOR_DIM])],
        ) {
            let keys = keys();
            for (id, name, subject, _) in entities {
                let lsn = self.lsn();
                let graph = DerivedGraph::new(
                    vec![DerivedEntity::new(
                        entity(*id),
                        QualifiedName::parse("acme:Organization").unwrap(),
                        (*name).into(),
                        Vec::new(),
                        0.9,
                    )
                    .unwrap()],
                    vec![],
                    vec![],
                )
                .unwrap();
                let derivation = {
                    let settlement = DerivationSettlement::Graph(graph);
                    SpaceDerivation::new(
                        self.identity,
                        NAMESPACE,
                        DerivationOrigin::Request {
                            request_id: brain_core::RequestId(uuid::Uuid::from_bytes(
                                [lsn as u8; 16],
                            )),
                            request_digest: [lsn as u8; 32],
                        },
                        *subject,
                        SessionId(4),
                        brain_core::derivation_order::DerivationStamp::new(
                            brain_core::derivation_order::OriginKey::new(
                                settlement.source_revision().unwrap_or(1),
                            )
                            .unwrap(),
                            AT + lsn,
                        )
                        .unwrap(),
                        settlement,
                    )
                }
                .unwrap();
                commit_space_derivation(
                    self.db.statement_write_txn().unwrap(),
                    &derivation,
                    &keys,
                    Lsn(lsn),
                )
                .unwrap();
            }
            let queued =
                entity_embed_queue(&self.db.read_txn().unwrap(), &keys, usize::MAX).unwrap();
            for chunk in queued.chunks(brain_metadata::MAX_ENTITY_VECTORS_PER_RECORD) {
                let entries: Vec<_> = chunk
                    .iter()
                    .map(|candidate| {
                        let EmbedCandidate::Embed(request) = candidate.clone() else {
                            panic!("every test entity is named");
                        };
                        let vector = entities
                            .iter()
                            .find(|(id, ..)| entity(*id) == request.entity())
                            .map(|(.., v)| *v)
                            .unwrap();
                        request.into_entry(model, &vector).unwrap()
                    })
                    .collect();
                let lsn = self.lsn();
                let record = SpaceEntityVectors::new(
                    self.identity,
                    NAMESPACE,
                    [lsn as u8; 16],
                    AT + lsn,
                    entries,
                )
                .unwrap()
                .seal(&keys)
                .unwrap();
                commit_space_entity_vectors(
                    self.db.write_txn().unwrap(),
                    &record,
                    &keys,
                    &self.frames,
                    Lsn(lsn),
                )
                .unwrap();
            }
        }

        /// Run `body` over one snapshot of this generation read as
        /// `as_generation`.
        pub fn snapshot_as<T>(
            &self,
            as_generation: SpaceIdentity,
            keys: &dyn SubjectDataKeys,
            body: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> T,
        ) -> T {
            let txn = self.db.read_txn().unwrap();
            let store = SlotStoreBounds::default();
            let mut handles = SegmentHandles::new(
                self.frames.clone(),
                space(),
                store.segment_handles().get(),
                store.segment_index_bytes().get(),
            );
            let mut scan = handles.scan();
            let mut reader = GenerationFrameReader::new(
                &mut scan,
                &txn,
                self.scope(),
                super::WARM_FRAME_CACHE_BYTES,
            );
            body(&mut SpaceVectorSnapshot::new(
                as_generation,
                NAMESPACE,
                &txn,
                &mut reader,
                &self.frames,
                keys,
            ))
        }

        pub fn snapshot<T>(
            &self,
            body: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> T,
        ) -> T {
            self.snapshot_as(self.identity, &keys(), body)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use brain_core::bounds::{SlotStoreBounds, MIN_WARM_VECTOR_ROWS, WARM_VECTOR_ROW_BYTES};
    use brain_core::{EntityId, MemoryId};
    use brain_index::FlatVectorIndex;

    use super::fixture::*;
    use super::*;

    /// The bounds of a slot whose page cache pays for full-size indexes.
    fn large_slot() -> SlotStoreBounds {
        SlotStoreBounds::for_machine(&brain_core::bounds::MachineBounds {
            space_records_cache_share_bytes: 1 << 40,
            ..brain_core::bounds::MachineBounds::default()
        })
    }

    fn vectors(generation: &Generation) -> Arc<ResidentSpaceVectors> {
        ResidentSpaceVectors::new(generation.identity, large_slot())
    }

    /// Indexes of the smallest slot: one warming step's rows.
    fn small_vectors(generation: &Generation) -> Arc<ResidentSpaceVectors> {
        ResidentSpaceVectors::new(generation.identity, SlotStoreBounds::default())
    }

    fn warm_memories_fully(g: &Generation, v: &ResidentSpaceVectors) -> Vec<WarmStep> {
        let mut steps = Vec::new();
        loop {
            let revision = v.memory_revision().unwrap();
            let step = g.snapshot(|s| v.warm_memories(s, &revision)).unwrap();
            steps.push(step);
            if !matches!(step, WarmStep::Warming { .. }) {
                return steps;
            }
        }
    }

    #[test]
    fn warm_index_revision_rejects_a_page_retired_after_its_scan() {
        use super::super::{plan_space_links, SpaceLinkPlan};
        use brain_metadata::{AutoEdgePolicy, SpaceLinkPolicy};

        let g = Arc::new(Generation::new(1));
        g.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0))]);
        let v = vectors(&g);
        let policy = SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None);
        let revision = v.memory_revision().unwrap();

        let stale = g.snapshot(|snapshot| {
            let generation = Arc::clone(&g);
            let vectors = Arc::clone(&v);
            snapshot.before_memory_publish = Some(Box::new(move || {
                let change = vectors.begin_memory_change();
                assert!(vectors.memory_revision().is_none());
                generation.forget(1);
                change.finish(std::iter::once(id(1)), false);
            }));
            plan_space_links(snapshot, &v, &revision, &policy, &[id(2)], [1; 16], AT).unwrap()
        });
        assert_eq!(stale, SpaceLinkPlan::Warming { rows: 0 });
        assert_eq!(v.memory_state(), WarmState::Cold);

        let revision = v.memory_revision().unwrap();
        let fresh = g.snapshot(|snapshot| {
            plan_space_links(snapshot, &v, &revision, &policy, &[id(2)], [2; 16], AT).unwrap()
        });
        assert!(matches!(fresh, SpaceLinkPlan::Planned(_)));
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });
    }

    #[test]
    fn warm_index_revision_rejects_admission_after_retirement() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0))]);
        let v = vectors(&g);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::Warm]);
        let revision = v.memory_revision().unwrap();

        g.snapshot(|snapshot| {
            let row = snapshot.memory(id(1)).unwrap().unwrap();
            assert!(row.is_active());
            let vector = snapshot.memory_vector(&row).unwrap().unwrap();
            let model = row.embedding_model_fp;
            let partition = subject_partition(row.subject());
            let source = WarmVector::new(id(1), row.subject(), model, vector);

            let change = v.begin_memory_change();
            g.forget(1);
            change.finish(std::iter::once(id(1)), false);

            let result = v.admit_memories(snapshot, &revision, &[source]);
            let hits = v
                .memory_neighbours(&snapshot.rows(), &vector, partition, model, 2)
                .unwrap()
                .unwrap();
            let resident: Vec<_> = hits.into_iter().map(|(id, _)| id).collect();
            assert_eq!(resident, [id(2)]);
            assert!(matches!(
                result,
                Err(SpaceVectorsError::MemoryRevisionChanged)
            ));
        });
    }

    #[test]
    fn warm_index_revision_rejects_a_snapshot_between_forget_and_restore() {
        use super::super::{plan_space_links, SpaceLinkPlan};
        use brain_metadata::{AutoEdgePolicy, SpaceLinkPolicy};

        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0))]);
        g.calibrate(MODEL, 0.8);
        let v = vectors(&g);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::Warm]);

        let change = v.begin_memory_change();
        g.forget(1);
        change.finish(std::iter::once(id(1)), false);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });

        let old_revision = v.memory_revision().unwrap();
        let policy = SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3).unwrap()), None);
        g.snapshot(|stale| {
            assert!(!stale.memory(id(1)).unwrap().unwrap().is_active());
            let change = v.begin_memory_change();
            g.restore(1);
            change.finish(std::iter::empty(), true);

            let current = v.memory_revision().unwrap();
            let fresh = g.snapshot(|snapshot| {
                plan_space_links(snapshot, &v, &current, &policy, &[id(1)], [2; 16], AT).unwrap()
            });
            let SpaceLinkPlan::Planned(fresh) = fresh else {
                panic!("restored source should be admitted");
            };
            assert_eq!(fresh.batch().sources()[0].similar()[0].peer(), id(2));

            assert!(matches!(
                v.forget_memories(&stale.rows(), &old_revision, &[id(1)]),
                Err(SpaceVectorsError::MemoryRevisionChanged)
            ));
            assert_eq!(
                plan_space_links(stale, &v, &old_revision, &policy, &[id(2)], [3; 16], AT).unwrap(),
                SpaceLinkPlan::Warming { rows: 0 }
            );
            assert_eq!(v.memory_state(), WarmState::Warm { rows: 2 });
        });
    }

    #[test]
    fn warm_index_revision_cannot_match_a_reopened_instance() {
        let g = Generation::new(1);
        let revision = vectors(&g).memory_revision().unwrap();
        assert!(!vectors(&g).memory_revision_is_current(&revision));
    }

    #[test]
    fn warm_index_revision_discards_an_incomplete_transition() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(0))]);
        let v = vectors(&g);
        warm_memories_fully(&g, &v);
        let original = v.memory_revision().unwrap();

        v.begin_memory_change().finish(std::iter::empty(), false);
        assert!(v.memory_revision_is_current(&original));
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });

        drop(v.begin_memory_change());
        assert!(!v.memory_revision_is_current(&original));
        assert!(v.memory_revision().is_some());
        assert_eq!(v.memory_state(), WarmState::Cold);
    }

    #[test]
    fn resident_space_vectors_bounds_match_the_flat_index() {
        assert_eq!(
            WARM_VECTOR_ROW_BYTES as usize,
            FlatVectorIndex::<MemoryId>::ROW_BYTES
        );
        assert_eq!(
            WARM_VECTOR_ROW_BYTES as usize,
            FlatVectorIndex::<EntityId>::ROW_BYTES
        );
        assert_eq!(MIN_WARM_VECTOR_ROWS, WARM_ROWS_PER_STEP);
    }

    #[test]
    fn resident_space_vectors_warm_in_steps_of_512_rows() {
        let g = Generation::new(1);
        let memories: Vec<_> = (1..=1100).map(|s| Memory::new(s, random(s))).collect();
        g.add(&memories);
        let v = vectors(&g);
        assert_eq!(v.memory_state(), WarmState::Cold);
        let steps = warm_memories_fully(&g, &v);
        assert_eq!(
            steps,
            [
                WarmStep::Warming { rows: 512 },
                WarmStep::Warming { rows: 512 },
                WarmStep::Warm
            ]
        );
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1100 });
        assert!(v.bytes() >= 1100 * FlatVectorIndex::<MemoryId>::ROW_BYTES);
        let hits = g
            .snapshot(|s| v.memory_neighbours(&s.rows(), &random(77), [0; 16], MODEL, 1))
            .unwrap()
            .unwrap();
        assert_eq!(hits[0].0, id(77));
    }

    #[test]
    fn resident_space_vectors_warming_skips_retired_and_vectorless_rows() {
        let g = Generation::new(1);
        let mut no_vector = Memory::new(3, axis(3));
        no_vector.vector = None;
        g.add(&[Memory::new(1, axis(1)), Memory::new(2, axis(2)), no_vector]);
        g.forget(2);
        let v = vectors(&g);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::Warm]);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });
    }

    #[test]
    fn resident_space_vectors_retirement_leaves_absent_rows_alone() {
        let g = Generation::new(1);
        let v = vectors(&g);
        let resident = id(1);
        let absent = id(2);
        assert_eq!(v.memory_state(), WarmState::Cold);
        v.begin_memory_change()
            .finish(std::iter::once(absent), false);
        assert_eq!(v.memory_state(), WarmState::Cold);

        g.add(&[Memory::new(1, axis(1))]);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::Warm]);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });
        v.begin_memory_change()
            .finish(std::iter::once(absent), false);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });

        v.begin_memory_change()
            .finish(std::iter::once(resident), false);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 0 });
        v.begin_memory_change()
            .finish(std::iter::once(resident), false);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 0 });
    }

    #[test]
    fn resident_space_vectors_over_capacity_drops_the_index() {
        let g = Generation::new(1);
        let rows = SlotStoreBounds::default().warm_vector_rows().get() as u64;
        let memories: Vec<_> = (1..=rows + 1).map(|s| Memory::new(s, axis(0))).collect();
        g.add(&memories);
        let v = small_vectors(&g);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::OverCapacity]);
        assert_eq!(v.memory_state(), WarmState::OverCapacity);
        assert_eq!(v.bytes(), 0);
        assert_eq!(
            g.snapshot(|s| v.memory_neighbours(&s.rows(), &axis(0), [0; 16], MODEL, 1))
                .unwrap(),
            None
        );
    }

    #[test]
    fn resident_space_vectors_admit_past_capacity_is_over_capacity() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(1))]);
        let v = small_vectors(&g);
        warm_memories_fully(&g, &v);
        let capacity = v.capacity().get() as u64;
        let extra: Vec<_> = (2..=capacity + 1)
            .map(|s| WarmVector::new(id(s), None, MODEL, random(s)))
            .collect();
        let revision = v.memory_revision().unwrap();
        assert!(!g
            .snapshot(|s| v.admit_memories(s, &revision, &extra))
            .unwrap());
        assert_eq!(v.memory_state(), WarmState::OverCapacity);
    }

    #[test]
    fn resident_space_vectors_neighbours_keep_to_partition_and_model() {
        let g = Generation::new(1);
        let mut alice = Memory::new(2, toward(0, 1, 0.99));
        alice.subject = Some(ALICE);
        let mut other_model = Memory::new(3, toward(0, 1, 0.98));
        other_model.model = OTHER_MODEL;
        g.add(&[
            Memory::new(1, axis(0)),
            alice,
            other_model,
            Memory::new(4, toward(0, 1, 0.5)),
        ]);
        let v = vectors(&g);
        warm_memories_fully(&g, &v);
        let near = |partition, model| {
            g.snapshot(|s| v.memory_neighbours(&s.rows(), &axis(0), partition, model, 8))
                .unwrap()
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
        };
        assert_eq!(near([0; 16], MODEL), [id(1), id(4)]);
        assert_eq!(near(ALICE.to_bytes(), MODEL), [id(2)]);
        assert_eq!(near([0; 16], OTHER_MODEL), [id(3)]);
    }

    #[test]
    fn resident_space_vectors_refuse_a_sibling_generation() {
        let g = Generation::new(1);
        let sibling = Generation::new(2);
        g.add(&[Memory::new(1, axis(0))]);
        sibling.add(&[Memory::new(1, axis(0)), Memory::new(2, axis(0))]);
        let v = vectors(&g);
        let revision = v.memory_revision().unwrap();
        assert!(matches!(
            sibling.snapshot(|s| v.warm_memories(s, &revision)),
            Err(SpaceVectorsError::ForeignGeneration)
        ));
        assert!(matches!(
            sibling.snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 5)),
            Err(SpaceVectorsError::ForeignGeneration)
        ));
        assert!(matches!(
            v.admit_entities(
                sibling.identity,
                &[WarmVector::new(entity(1), None, MODEL, axis(0))]
            ),
            Err(SpaceVectorsError::ForeignGeneration)
        ));
        assert_eq!(v.memory_state(), WarmState::Cold);
        assert_eq!(warm_memories_fully(&g, &v), [WarmStep::Warm]);
        assert_eq!(v.memory_state(), WarmState::Warm { rows: 1 });
    }

    #[test]
    fn resident_space_vectors_entity_hits_are_of_the_query_model_only() {
        let g = Generation::new(1);
        g.add_entities(
            MODEL,
            &[
                (0x41, "Acme Corporation", None, axis(0)),
                (0x42, "Alice Johnson", Some(ALICE), toward(0, 1, 0.9)),
            ],
        );
        g.add_entities(OTHER_MODEL, &[(0x43, "Initech", None, axis(0))]);
        let v = vectors(&g);
        let hits = g
            .snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 5))
            .unwrap();
        let EntityHits::Hits(hits) = hits else {
            panic!("expected hits, got {hits:?}");
        };
        assert_eq!(
            hits.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
            [entity(0x41), entity(0x42)]
        );
        assert!((hits[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(v.entity_state(), WarmState::Warm { rows: 3 });
        let other = g
            .snapshot(|s| v.entity_hits(s, OTHER_MODEL, &axis(0), 5))
            .unwrap();
        assert_eq!(other, EntityHits::Hits(vec![(entity(0x43), 1.0)]));
    }

    #[test]
    fn resident_space_vectors_entity_hits_skip_destroyed_keys_and_admit_later_rows() {
        let g = Generation::new(1);
        g.add_entities(
            MODEL,
            &[
                (0x41, "Acme Corporation", None, axis(0)),
                (0x42, "Alice Johnson", Some(ALICE), axis(0)),
            ],
        );
        let v = vectors(&g);
        let mut erased = keys();
        erased.destroy_subject(ALICE);
        let hits = g
            .snapshot_as(g.identity, &erased, |s| {
                v.entity_hits(s, MODEL, &axis(0), 5)
            })
            .unwrap();
        assert_eq!(hits, EntityHits::Hits(vec![(entity(0x41), 1.0)]));
        assert!(v
            .admit_entities(
                g.identity,
                &[WarmVector::new(
                    entity(0x44),
                    None,
                    MODEL,
                    toward(0, 1, 0.8)
                )]
            )
            .unwrap());
        let EntityHits::Hits(hits) = g
            .snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 5))
            .unwrap()
        else {
            panic!("expected hits");
        };
        assert_eq!(
            hits.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
            [entity(0x41), entity(0x44)]
        );
    }

    #[test]
    fn resident_space_vectors_forget_entities_drops_them_from_the_warm_index() {
        let g = Generation::new(1);
        g.add_entities(
            MODEL,
            &[
                (0x41, "Acme Corporation", None, axis(0)),
                (0x42, "Alice Johnson", Some(ALICE), toward(0, 1, 0.9)),
            ],
        );
        let v = vectors(&g);
        assert!(matches!(
            g.snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 5)).unwrap(),
            EntityHits::Hits(hits) if hits.len() == 2
        ));
        assert!(matches!(
            v.forget_entities(identity(2), &[entity(0x42)]),
            Err(SpaceVectorsError::ForeignGeneration)
        ));
        v.forget_entities(g.identity, &[entity(0x42)]).unwrap();
        assert_eq!(v.entity_state(), WarmState::Warm { rows: 1 });
        let hits = g
            .snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 5))
            .unwrap();
        assert_eq!(hits, EntityHits::Hits(vec![(entity(0x41), 1.0)]));

        let cold = vectors(&g);
        cold.forget_entities(g.identity, &[entity(0x42)]).unwrap();
        assert_eq!(cold.entity_state(), WarmState::Cold);
    }

    #[test]
    fn resident_space_vectors_cold_entity_admission_still_warms_stored_rows() {
        let g = Generation::new(1);
        g.add_entities(MODEL, &[(0x41, "Acme Corporation", None, axis(0))]);
        let v = vectors(&g);
        assert!(v
            .admit_entities(
                g.identity,
                &[WarmVector::new(entity(0x44), None, MODEL, axis(1))]
            )
            .unwrap());
        assert_eq!(v.entity_state(), WarmState::Warming { rows: 1 });
        let EntityHits::Hits(hits) = g
            .snapshot(|s| v.entity_hits(s, MODEL, &axis(0), 1))
            .unwrap()
        else {
            panic!("expected hits");
        };
        assert_eq!(hits, [(entity(0x41), 1.0)]);
    }

    #[test]
    fn resident_space_vectors_capacity_comes_from_the_slot_bounds() {
        let g = Generation::new(1);
        let small = small_vectors(&g);
        assert_eq!(
            small.capacity(),
            SlotStoreBounds::default().warm_vector_rows()
        );
        assert_eq!(
            small.capacity(),
            NonZeroUsize::new(WARM_ROWS_PER_STEP).unwrap()
        );
        let large = large_slot();
        assert_eq!(vectors(&g).capacity(), large.warm_vector_rows());
        assert!(large.warm_vector_rows() > small.capacity());
        assert!(large.warm_vector_bytes() <= large.page_cache_bytes().get() as u64);
    }

    /// Build time and resident bytes for 10 000 stored memory vectors: the
    /// index warms to its cap and refuses the rest. Run with `--ignored
    /// --nocapture`.
    #[test]
    #[ignore = "measurement"]
    fn resident_space_vectors_measure_10k() {
        fn rss_kib() -> u64 {
            let out = std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                .output()
                .unwrap();
            String::from_utf8(out.stdout)
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        }
        for count in [4096u64, 10_000] {
            let g = Generation::new(1);
            let memories: Vec<_> = (1..=count).map(|s| Memory::new(s, random(s))).collect();
            g.add(&memories);
            drop(memories);
            let v = ResidentSpaceVectors::new(g.identity, large_slot());
            let before = rss_kib();
            let started = std::time::Instant::now();
            let steps = warm_memories_fully(&g, &v);
            let elapsed = started.elapsed();
            let after = rss_kib();
            let query = std::time::Instant::now();
            let _ = g.snapshot(|s| v.memory_neighbours(&s.rows(), &random(5), [0; 16], MODEL, 9));
            println!(
                "count={count} cap={} steps={} state={:?} build_ms={} query_us={} index_bytes={} rss_before_kib={before} rss_after_kib={after} rss_delta_kib={}",
                v.capacity(),
                steps.len(),
                v.memory_state(),
                elapsed.as_millis(),
                query.elapsed().as_micros(),
                v.bytes(),
                after.saturating_sub(before),
            );
        }
    }
}
