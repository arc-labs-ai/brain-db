//! The pending rows of a published IVF view, split by the tail encode watermark.

use std::collections::{hash_map::Entry, HashMap};
use std::error::Error;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::time::Duration;

use std::sync::Arc;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::ivf::squared_distance;
use brain_index::rabitq::{
    write_block, CodeBits, CodeBlock, CodeFactors, DistanceBounds, ListQuery, RabitqCode,
    RabitqEncoder, RabitqError, RabitqQuery, RotatedCentroid, Rotation, BLOCK_CODES,
};
use brain_metadata::tables::vector_pointer::VectorPointer;

use super::disk_ivf::{DiskIvfView, KeyDomain, PinnedBytes, ViewBudget};
use crate::executor::VectorBudget;

/// A vector pointer's position in append order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PointerPosition(u64, u64, u16);

impl From<VectorPointer> for PointerPosition {
    fn from(pointer: VectorPointer) -> Self {
        Self(pointer.segment, pointer.frame_offset, pointer.row_index())
    }
}

impl PointerPosition {
    /// Segment, frame offset and row index, in order.
    pub fn components(self) -> (u64, u64, u16) {
        (self.0, self.1, self.2)
    }
}

/// The exclusive position from which to read pending rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodeWatermark {
    NothingEncoded,
    After(PointerPosition),
}

impl EncodeWatermark {
    pub fn position(self) -> Option<PointerPosition> {
        match self {
            Self::NothingEncoded => None,
            Self::After(position) => Some(position),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingVectorRow {
    memory: MemoryId,
    domain: KeyDomain,
    position: PointerPosition,
}

impl PendingVectorRow {
    pub fn new(memory: MemoryId, domain: KeyDomain, position: PointerPosition) -> Self {
        Self {
            memory,
            domain,
            position,
        }
    }

    pub fn memory(self) -> MemoryId {
        self.memory
    }

    pub fn domain(self) -> KeyDomain {
        self.domain
    }

    pub fn position(self) -> PointerPosition {
        self.position
    }
}

/// A bounded prefix and the exact count beyond that prefix in the same snapshot.
pub struct PendingBatch {
    rows: Vec<PendingVectorRow>,
    rows_left: u64,
}

impl PendingBatch {
    pub fn new(rows: Vec<PendingVectorRow>, rows_left: u64) -> Self {
        Self { rows, rows_left }
    }

    pub fn rows(&self) -> &[PendingVectorRow] {
        &self.rows
    }

    pub fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn follows(&self, after: EncodeWatermark, limit: usize) -> bool {
        let mut previous = after.position();
        self.rows.len() <= limit
            && (self.rows_left == 0 || self.rows.len() == limit)
            && self.rows.iter().all(|row| {
                let position = Some(row.position());
                let advances = position > previous;
                previous = position;
                advances
            })
    }

    fn watermark(&self, after: EncodeWatermark) -> EncodeWatermark {
        self.rows
            .last()
            .map_or(after, |row| EncodeWatermark::After(row.position()))
    }
}

/// Pending pointers and vector reads from one records snapshot.
pub trait PendingRows {
    type Error: Error + 'static;

    /// Return the first `limit` committed rows strictly after `after`, in pointer order.
    /// A row is pending if it has no placement at or below `manifest_sequence`. This
    /// includes placements at a newer sequence. The remaining count covers the same
    /// range and sequence, even when the limit is zero. The adapter must obtain
    /// the count without walking the placed rows or enumerating the omitted suffix.
    fn pending(
        &self,
        manifest_sequence: u64,
        after: EncodeWatermark,
        limit: usize,
    ) -> Result<PendingBatch, Self::Error>;

    /// Read one vector batch, returning exactly one vector per row in input order.
    fn read_vectors(
        &self,
        rows: &[PendingVectorRow],
    ) -> Result<Vec<[f32; VECTOR_DIM]>, Self::Error>;

    /// Read the exact suffix in input order. A confirmed erased row has no
    /// vector and still consumes its place in the scanned prefix.
    fn read_exact_vectors(
        &self,
        rows: &[PendingVectorRow],
    ) -> Result<Vec<Option<[f32; VECTOR_DIM]>>, Self::Error> {
        self.read_vectors(rows)
            .map(|vectors| vectors.into_iter().map(Some).collect())
    }
}

/// The most L0 codes that fit the measured probe estimate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the tail encode job checkpoints and compacts by this cap"
    )
)]
pub struct L0Cap(u64);

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the tail encode job checkpoints and compacts by this cap"
    )
)]
impl L0Cap {
    /// A missing or zero estimate or code cost provides no cap.
    pub fn from_costs(
        ivf_estimate: Option<Duration>,
        code_score: Option<Duration>,
    ) -> Option<Self> {
        let estimate = ivf_estimate?.as_nanos();
        if estimate == 0 {
            return None;
        }
        let codes = estimate.checked_div(code_score?.as_nanos())?;
        Some(Self(u64::try_from(codes).unwrap_or(u64::MAX)))
    }

    pub fn codes(self) -> u64 {
        self.0
    }

    pub fn checkpoint_due(self, tail_codes: u64) -> bool {
        tail_codes >= self.0
    }

    pub fn compaction_due(self, l0_codes: u64) -> bool {
        l0_codes > self.0
    }
}

/// The number of exact rows the lane share can pay for after the IVF probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BacklogBound(usize);

impl BacklogBound {
    /// A missing estimate or a missing or zero exact-row cost promises no rows.
    pub fn from_costs(
        lane_share: Duration,
        ivf_estimate: Option<Duration>,
        exact_row: Option<Duration>,
    ) -> Option<Self> {
        let remaining = lane_share.saturating_sub(ivf_estimate?).as_nanos();
        let rows = remaining.checked_div(exact_row?.as_nanos())?;
        Some(Self(usize::try_from(rows).unwrap_or(usize::MAX)))
    }

    pub fn rows(self) -> usize {
        self.0
    }

    /// Work already included in a probe's cost also fits in its share.
    pub fn including_estimated(self, rows: u64) -> Self {
        Self(
            self.0
                .saturating_add(usize::try_from(rows).unwrap_or(usize::MAX)),
        )
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TailError<E: Error + 'static> {
    #[error("cannot enumerate pending vector rows: {0}")]
    Pending(#[source] E),
    #[error("cannot read pending vector batch: {0}")]
    Vectors(#[source] E),
    #[error("pending rows are not a bounded, strictly ascending prefix after the watermark")]
    InvalidPrefix,
    #[error("pending vector batch returned {actual} vectors for {expected} rows")]
    VectorCount { expected: usize, actual: usize },
    #[error("cannot encode a pending vector without a live IVF centroid")]
    NoLiveCentroid,
    #[error("cannot score a finite squared distance for memory {memory:?}")]
    NonFiniteDistance { memory: MemoryId },
    #[error("cannot encode a pending vector: {0}")]
    Code(#[from] RabitqError),
    #[error("IVF tails cannot pin {bytes} workspace bytes")]
    WorkspaceUnavailable { bytes: u64 },
    #[error("tail code bytes exceed the budget counter's range")]
    ByteCountOverflow,
    #[error("IVF tails cannot pin {bytes} bytes for {domain:?}")]
    OverBudget { domain: KeyDomain, bytes: u64 },
}

#[derive(Debug, thiserror::Error)]
pub enum TailScoreError {
    #[error("tail manifest {expected} differs from probe manifest {actual}")]
    ManifestSequence { expected: u64, actual: u64 },
    #[error("tail list {list} is unavailable in the probe view")]
    ListUnavailable { list: usize },
    #[error(transparent)]
    Code(#[from] RabitqError),
}

/// An exact candidate from the pending rows past the watermark.
pub struct BacklogCandidate {
    row: PendingVectorRow,
    squared_distance: f32,
    similarity: f32,
}

impl BacklogCandidate {
    pub fn row(&self) -> PendingVectorRow {
        self.row
    }

    pub fn squared_distance(&self) -> f32 {
        self.squared_distance
    }

    /// The row's cosine similarity to the query, as the exact scan scores it.
    pub fn similarity(&self) -> f32 {
        self.similarity
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BacklogOutcome {
    #[default]
    Complete,
    /// `rows_left` pending rows lie strictly after the returned continuation.
    Partial {
        after: EncodeWatermark,
        rows_left: NonZeroU64,
    },
}

pub struct BacklogScan {
    candidates: Vec<BacklogCandidate>,
    outcome: BacklogOutcome,
}

impl BacklogScan {
    pub fn into_parts(self) -> (Vec<BacklogCandidate>, BacklogOutcome) {
        (self.candidates, self.outcome)
    }
}

/// Tail codes and an exact scan of the pending suffix after their watermark.
pub struct PendingTier<'t> {
    tails: &'t DiskIvfTails,
    backlog: BacklogScan,
}

impl<'t> PendingTier<'t> {
    /// Read on the blocking pool using the probe's records snapshot and query vector.
    pub fn read<P: PendingRows>(
        tails: &'t DiskIvfTails,
        pending: &P,
        bound: Option<BacklogBound>,
        query: &[f32; VECTOR_DIM],
    ) -> Result<Self, TailError<P::Error>> {
        let backlog = tails.scan_backlog(pending, bound, query)?;
        Ok(Self { tails, backlog })
    }

    pub fn into_parts(self) -> (&'t DiskIvfTails, BacklogScan) {
        (self.tails, self.backlog)
    }
}

/// A packed code, its four f32 factors, and a 16-byte memory ID. The
/// per-entry budget includes the owned code's pointer, width and padding.
struct TailEntry {
    id: [u8; size_of::<MemoryId>()],
    code: RabitqCode,
}

impl TailEntry {
    fn bytes(bits: CodeBits) -> u64 {
        (size_of::<Self>() + bits.code_bytes()) as u64
    }

    fn factors(&self) -> Result<CodeFactors, RabitqError> {
        CodeFactors::new(
            self.code.residual_length(),
            self.code.alignment(),
            self.code.xbar_rc(),
            self.code.code_norm(),
        )
    }
}

type ListTails<C> = HashMap<usize, HashMap<KeyDomain, C>>;

/// Pinned tail codes for one view of one resident generation.
#[derive(Clone)]
pub struct DiskIvfTails {
    sequence: u64,
    watermark: EncodeWatermark,
    bits: CodeBits,
    len: usize,
    lists: ListTails<Arc<[TailEntry]>>,
    reservations: HashMap<KeyDomain, Arc<PinnedBytes>>,
}

impl DiskIvfTails {
    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    /// Limit the prefix by the shard's room for a new code and its workspace.
    pub fn reserve_rebuild<E: Error + 'static>(
        budget: &VectorBudget,
        bound: Option<BacklogBound>,
        pending_count: u64,
        bits: CodeBits,
    ) -> Result<Option<(BacklogBound, PinnedBytes)>, TailError<E>> {
        let wanted = pending_count.min(bound.map_or(0, |bound| bound.rows() as u64));
        if wanted == 0 {
            return Ok(None);
        }
        // One input vector, at most one rotated centroid and a row descriptor.
        let workspace_row = (2 * size_of::<[f32; VECTOR_DIM]>()
            + size_of::<PendingVectorRow>()
            + size_of::<RotatedCentroid>()) as u64;
        // The rotation owns three sign vectors (H D3 H D2 H D1).
        let rotation = (3 * size_of::<[f32; VECTOR_DIM]>()) as u64;
        let room =
            budget.unpinned().saturating_sub(rotation) / (workspace_row + TailEntry::bytes(bits));
        let rows = wanted.min(room);
        let bytes = rotation + rows.max(1) * workspace_row;
        if rows == 0 {
            return Err(TailError::WorkspaceUnavailable { bytes });
        }
        let pin = budget
            .pin(bytes)
            .ok_or(TailError::WorkspaceUnavailable { bytes })?;
        Ok(Some((BacklogBound(rows as usize), pin)))
    }

    /// Rebuild the bounded pending prefix in one vector batch. The snapshot
    /// belongs to the view's generation and has reconciled published placements
    /// through its sequence. A missing bound admits zero tail rows.
    pub fn rebuild<P: PendingRows>(
        view: &DiskIvfView,
        pending: &P,
        budget: &dyn ViewBudget,
        bound: Option<BacklogBound>,
        bits: CodeBits,
    ) -> Result<Self, TailError<P::Error>> {
        Self::read_rebuild(view, pending, budget, bound, bits)?.encode()
    }

    pub fn read_rebuild<'v, P: PendingRows>(
        view: &'v DiskIvfView,
        pending: &P,
        budget: &dyn ViewBudget,
        bound: Option<BacklogBound>,
        bits: CodeBits,
    ) -> Result<TailEncoding<'v>, TailError<P::Error>> {
        let mut tails = Self::empty(view, bits);
        let limit = bound.map_or(0, BacklogBound::rows);
        let batch = if limit == 0 {
            PendingBatch::new(Vec::new(), 0)
        } else {
            pending_batch(pending, tails.sequence, tails.watermark, limit)?
        };
        if !batch.rows().is_empty() && view.lists() == 0 {
            return Err(TailError::NoLiveCentroid);
        }
        tails.reservations = pin_domains::<P::Error>(budget, bits, &batch.rows)?;
        let vectors = read_vectors(pending, &batch.rows)?;
        Ok(TailEncoding {
            view,
            tails,
            batch,
            vectors,
        })
    }

    /// Tails holding no code: every pending row of `view`'s sequence is backlog.
    pub fn empty(view: &DiskIvfView, bits: CodeBits) -> Self {
        Self {
            sequence: view.sequence(),
            watermark: EncodeWatermark::NothingEncoded,
            bits,
            len: 0,
            lists: HashMap::new(),
            reservations: HashMap::new(),
        }
    }

    pub fn watermark(&self) -> EncodeWatermark {
        self.watermark
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Score the tails of the selected lists and return the number of codes scored.
    /// The probe supplies the same view, rotation and query used for chunks.
    pub fn score(
        &self,
        view: &DiskIvfView,
        rotation: &Rotation,
        query: &RabitqQuery,
        selected_lists: &[u32],
        mut can_score: impl FnMut(KeyDomain) -> bool,
        mut push: impl FnMut(DistanceBounds, MemoryId),
    ) -> Result<usize, TailScoreError> {
        if view.sequence() != self.sequence {
            return Err(TailScoreError::ManifestSequence {
                expected: self.sequence,
                actual: view.sequence(),
            });
        }
        if rotation.seed() != view.rotation_seed() {
            return Err(RabitqError::RotationMismatch {
                code: view.rotation_seed(),
                query: rotation.seed(),
            }
            .into());
        }
        let mut bytes = Vec::new();
        let mut scored = 0;
        for &list in selected_lists {
            let list = list as usize;
            let Some(domains) = self.lists.get(&list) else {
                continue;
            };
            let centroid = view
                .centroids()
                .get(list)
                .zip(view.list_metadata().get(list))
                .filter(|(_, metadata)| !metadata.removed())
                .map(|(centroid, _)| centroid)
                .ok_or(TailScoreError::ListUnavailable { list })?;
            let centroid = RotatedCentroid::new(rotation, centroid)?;
            let scorer = ListQuery::new(query, &centroid)?;
            for (&domain, entries) in domains {
                if !can_score(domain) {
                    continue;
                }
                for entries in entries.chunks(BLOCK_CODES) {
                    let mut codes = [&entries[0].code; BLOCK_CODES];
                    for (slot, entry) in codes.iter_mut().zip(entries) {
                        *slot = &entry.code;
                    }
                    bytes.clear();
                    write_block(self.bits, &codes[..entries.len()], &mut bytes)?;
                    let block = CodeBlock::new(self.bits, &bytes, entries.len())?;
                    for (slot, entry) in entries.iter().enumerate() {
                        let code = block.code(slot, entry.factors()?)?;
                        push(scorer.score(&code), MemoryId::from_be_bytes(entry.id));
                    }
                    scored += entries.len();
                }
            }
        }
        Ok(scored)
    }

    /// Remove a domain from the encoded prefix and keep its watermark.
    /// Old pins share surviving code buffers and their reservations.
    pub fn without_domain(&self, domain: KeyDomain) -> Option<Self> {
        if !self.reservations.contains_key(&domain) {
            return None;
        }
        let mut filtered = self.clone();
        let mut removed = 0;
        filtered.lists.retain(|_, domains| {
            removed += domains.remove(&domain).map_or(0, |entries| entries.len());
            !domains.is_empty()
        });
        filtered.len -= removed;
        filtered.reservations.remove(&domain);
        Some(filtered)
    }

    /// The exact number of pending rows the planner charges as backlog.
    /// The snapshot counts after the bounded tail prefix without reading vectors.
    pub fn backlog_rows<P: PendingRows>(&self, pending: &P) -> Result<u64, TailError<P::Error>> {
        Ok(pending_batch(pending, self.sequence, self.watermark, 0)?.rows_left())
    }

    /// Scan the pending suffix using the current recall's bound. A missing
    /// bound reads no vectors and reports partial whenever the suffix contains rows.
    pub fn scan_backlog<P: PendingRows>(
        &self,
        pending: &P,
        bound: Option<BacklogBound>,
        query: &[f32; VECTOR_DIM],
    ) -> Result<BacklogScan, TailError<P::Error>> {
        let limit = bound.map_or(0, BacklogBound::rows);
        let batch = pending_batch(pending, self.sequence, self.watermark, limit)?;
        let outcome = match NonZeroU64::new(batch.rows_left()) {
            None => BacklogOutcome::Complete,
            Some(rows_left) => BacklogOutcome::Partial {
                after: batch.watermark(self.watermark),
                rows_left,
            },
        };
        let mut candidates = Vec::with_capacity(batch.rows.len());
        if !batch.rows.is_empty() {
            let vectors = pending
                .read_exact_vectors(&batch.rows)
                .map_err(TailError::Vectors)?;
            if vectors.len() != batch.rows.len() {
                return Err(TailError::VectorCount {
                    expected: batch.rows.len(),
                    actual: vectors.len(),
                });
            }
            for (row, vector) in batch.rows.into_iter().zip(&vectors) {
                let Some(vector) = vector else {
                    continue;
                };
                let squared_distance = squared_distance(query, vector);
                if !squared_distance.is_finite() {
                    return Err(TailError::NonFiniteDistance {
                        memory: row.memory(),
                    });
                }
                candidates.push(BacklogCandidate {
                    row,
                    squared_distance,
                    similarity: crate::vsa::cosine(&query[..], &vector[..]),
                });
            }
        }
        Ok(BacklogScan {
            candidates,
            outcome,
        })
    }
}

/// Workspace loaded from the pinned snapshot. Encoding does not hold the frame reader.
pub struct TailEncoding<'v> {
    view: &'v DiskIvfView,
    tails: DiskIvfTails,
    batch: PendingBatch,
    vectors: Vec<[f32; VECTOR_DIM]>,
}

impl TailEncoding<'_> {
    pub fn encode<E: Error + 'static>(self) -> Result<DiskIvfTails, TailError<E>> {
        let Self {
            view,
            mut tails,
            batch,
            vectors,
        } = self;
        if vectors.is_empty() {
            return Ok(tails);
        }
        let encoder = RabitqEncoder::new(Rotation::from_seed(view.rotation_seed()), tails.bits);
        let mut rotated = HashMap::new();
        let mut lists: ListTails<Vec<TailEntry>> = HashMap::new();
        for (row, vector) in batch.rows.iter().zip(&vectors) {
            let (list, centroid, distance) =
                nearest_live_list(view, vector).ok_or(TailError::NoLiveCentroid)?;
            if !distance.is_finite() {
                return Err(TailError::NonFiniteDistance {
                    memory: row.memory(),
                });
            }
            let rotated = match rotated.entry(list) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    entry.insert(RotatedCentroid::new(encoder.rotation(), centroid)?)
                }
            };
            let code = encoder.encode(vector, rotated)?;
            lists
                .entry(list)
                .or_default()
                .entry(row.domain())
                .or_default()
                .push(TailEntry {
                    id: row.memory().to_be_bytes(),
                    code,
                });
        }
        tails.lists = lists
            .into_iter()
            .map(|(list, domains)| {
                (
                    list,
                    domains
                        .into_iter()
                        .map(|(domain, rows)| (domain, Arc::<[TailEntry]>::from(rows)))
                        .collect(),
                )
            })
            .collect();
        tails.watermark = batch.watermark(tails.watermark);
        tails.len = batch.rows.len();
        Ok(tails)
    }
}

fn pending_batch<P: PendingRows>(
    pending: &P,
    sequence: u64,
    after: EncodeWatermark,
    limit: usize,
) -> Result<PendingBatch, TailError<P::Error>> {
    let batch = pending
        .pending(sequence, after, limit)
        .map_err(TailError::Pending)?;
    if !batch.follows(after, limit) {
        return Err(TailError::InvalidPrefix);
    }
    Ok(batch)
}

fn read_vectors<P: PendingRows>(
    pending: &P,
    rows: &[PendingVectorRow],
) -> Result<Vec<[f32; VECTOR_DIM]>, TailError<P::Error>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let vectors = pending.read_vectors(rows).map_err(TailError::Vectors)?;
    if vectors.len() != rows.len() {
        return Err(TailError::VectorCount {
            expected: rows.len(),
            actual: vectors.len(),
        });
    }
    Ok(vectors)
}

fn pin_domains<E: Error + 'static>(
    budget: &dyn ViewBudget,
    bits: CodeBits,
    rows: &[PendingVectorRow],
) -> Result<HashMap<KeyDomain, Arc<PinnedBytes>>, TailError<E>> {
    let mut counts = HashMap::<_, u64>::new();
    for row in rows {
        *counts.entry(row.domain()).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(domain, count)| {
            let bytes = count
                .checked_mul(TailEntry::bytes(bits))
                .ok_or(TailError::ByteCountOverflow)?;
            let pin = budget
                .pin(bytes)
                .ok_or(TailError::OverBudget { domain, bytes })?;
            Ok((domain, Arc::new(pin)))
        })
        .collect()
}

fn nearest_live_list<'a>(
    view: &'a DiskIvfView,
    vector: &[f32; VECTOR_DIM],
) -> Option<(usize, &'a [f32; VECTOR_DIM], f32)> {
    view.centroids()
        .iter()
        .zip(view.list_metadata())
        .enumerate()
        .filter(|(_, (_, metadata))| !metadata.removed())
        .map(|(list, (centroid, _))| (list, centroid, squared_distance(vector, centroid)))
        .min_by(|(_, _, a), (_, _, b)| a.total_cmp(b))
}

#[cfg(test)]
mod tests;
