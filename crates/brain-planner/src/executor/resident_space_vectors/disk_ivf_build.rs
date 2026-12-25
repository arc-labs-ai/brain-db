//! The one-shot base build of a generation's disk IVF index.
//!
//! The build reads every active memory row with a scoreable vector from one
//! snapshot, trains the list centroids over all of them, assigns each row to
//! its nearest centroid and writes one sealed L1 chunk per (list, key domain).
//! The base manifest carries the centroids, the chunk directory and the depth
//! calibration curve; the placement commit names every row's list. Nothing is
//! visible until the caller publishes the manifest with its placements.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::num::{NonZeroU64, NonZeroUsize};

use brain_core::{MemoryId, SubjectId, VECTOR_DIM};
use brain_index::ivf::chunk::{self, ChunkError as LayoutError, ChunkRow};
use brain_index::ivf::{squared_distance, Centroids, IvfError};
use brain_index::rabitq::{CodeBits, RabitqEncoder, RabitqError, RotatedCentroid, Rotation};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_ivf_list::{erasure_epoch, MemoryIvfListError, PlacementCommit};
use brain_storage::vector_index::{
    ChunkError, ChunkPointer, Manifest, ManifestDraft, ManifestError, VectorIndexError,
    VectorIndexStore,
};
use brain_storage::SpaceIdentity;
use redb::ReadableTable;

use super::disk_ivf::{
    Calibration, ChunkEntry, ChunkLevel, KeyDomain, ListRow, ManifestPayload, PayloadError,
};
use super::disk_ivf_keys::{SealRefused, SpaceIvfKeys};
use super::{SpaceVectorSnapshot, SpaceVectorsError};
use crate::query::{lists_for_target, RecallTarget};

/// Code width of the disk tier: 1-bit RaBitQ codes (disk-tier design D7,
/// §4.2.1). M0 measured no recall lost to the bound at 1, 2 and 4 bits, so
/// the narrowest code reads the fewest bytes per probe.
pub const DISK_IVF_CODE_BITS: u8 = 1;

/// The two-sided 95 % standard normal quantile z₀.₉₇₅.
const NORMAL_95: f64 = 1.959_964;

/// Why a base build stopped. Nothing it wrote is published.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error("the generation holds no scoreable memory vector")]
    NoVectors,
    #[error("the generation's vectors come from more than one embedding model")]
    MixedModels,
    #[error("the store, keys or rows belong to another space generation")]
    ForeignGeneration,
    #[error("a list holds more codes than a chunk counts")]
    TooManyCodes,
    #[error(transparent)]
    Rows(#[from] SpaceVectorsError),
    #[error("cannot read the erasure epoch: {0}")]
    Epoch(#[from] MemoryIvfListError),
    #[error("memory table: {0}")]
    Table(#[from] redb::TableError),
    #[error("memory storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("cannot train centroids: {0}")]
    Ivf(#[from] IvfError),
    #[error("cannot encode a code: {0}")]
    Code(#[from] RabitqError),
    #[error("cannot lay out a chunk: {0}")]
    Layout(#[from] LayoutError),
    #[error("cannot seal: {0}")]
    Seal(#[from] SealRefused),
    #[error("cannot write a chunk segment: {0}")]
    Segment(#[from] ChunkError),
    #[error("vector index: {0}")]
    Store(#[from] VectorIndexError),
    #[error("cannot lay out the manifest: {0}")]
    Manifest(#[from] ManifestError),
    #[error("cannot encode the manifest payload: {0}")]
    Payload(#[from] PayloadError),
}

/// The recall target and result depth a base build calibrates its probe
/// depth for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IvfCalibration {
    target: RecallTarget,
    depth: NonZeroUsize,
}

impl IvfCalibration {
    /// Calibrate for recall `target` of each query's `depth` nearest rows.
    pub fn new(target: RecallTarget, depth: NonZeroUsize) -> Self {
        Self { target, depth }
    }

    /// The leave-one-out queries the curve needs among `rows` rows: the
    /// fewest whose binomial 95 % interval on recall@depth at the target has a
    /// half-width of at most (1 − t) ÷ 2, z·√(t(1 − t) ÷ (Q·k)) ≤ (1 − t) ÷ 2,
    /// so Q = ⌈4z²·t ÷ ((1 − t)·k)⌉, at most every row and at least one.
    fn queries(self, rows: NonZeroUsize) -> NonZeroUsize {
        let t = f64::from(self.target.fraction());
        if t >= 1.0 {
            return rows;
        }
        let k = self.depth.get() as f64;
        let queries = (4.0 * NORMAL_95 * NORMAL_95 * t / ((1.0 - t) * k)).ceil();
        let queries = if queries >= rows.get() as f64 {
            rows.get()
        } else {
            queries as usize
        };
        NonZeroUsize::new(queries).unwrap_or(NonZeroUsize::MIN)
    }
}

/// Every active memory row with a scoreable vector in one snapshot of a
/// generation, in memory-id order.
pub struct BaseRows {
    identity: SpaceIdentity,
    model: [u8; 16],
    erasure_epoch: u64,
    rows: Vec<(MemoryId, KeyDomain)>,
    vectors: Vec<[f32; VECTOR_DIM]>,
}

impl BaseRows {
    /// Read the rows of `snapshot`. A row sealed under a subject's key is in
    /// that subject's key domain, every other row in the space's.
    ///
    /// # Errors
    /// A row or frame cannot be read, the generation holds no scoreable
    /// vector, or its vectors come from more than one embedding model.
    pub fn read(snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>) -> Result<Self, BuildError> {
        let txn = snapshot.txn;
        let erasure_epoch = erasure_epoch(txn)?;
        let table = txn.open_table(MEMORIES_TABLE)?;
        let mut model = None;
        let mut rows = Vec::new();
        let mut vectors = Vec::new();
        for entry in table.iter()? {
            let (key, row) = entry?;
            let id = MemoryId::from_be_bytes(key.value());
            let row = row.value();
            snapshot.check_owner(id, &row)?;
            if !row.is_active() {
                continue;
            }
            let Some(vector) = snapshot.memory_vector(&row)? else {
                continue;
            };
            if *model.get_or_insert(row.embedding_model_fp) != row.embedding_model_fp {
                return Err(BuildError::MixedModels);
            }
            let domain = row.subject().map_or(KeyDomain::Space, KeyDomain::Subject);
            rows.push((id, domain));
            vectors.push(vector);
        }
        Ok(Self {
            identity: snapshot.identity,
            model: model.ok_or(BuildError::NoVectors)?,
            erasure_epoch,
            rows,
            vectors,
        })
    }

    /// The embedding model whose vectors these are.
    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// What one base build wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSummary {
    lists: u64,
    codes: u64,
    chunks: u64,
    chunk_bytes: u64,
    calibration_queries: u64,
    calibrated_depth: Option<NonZeroU64>,
}

impl BaseSummary {
    pub fn lists(&self) -> u64 {
        self.lists
    }

    pub fn codes(&self) -> u64 {
        self.codes
    }

    pub fn chunks(&self) -> u64 {
        self.chunks
    }

    /// Sealed bytes of every chunk written.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    pub fn calibration_queries(&self) -> u64 {
        self.calibration_queries
    }

    /// The lists a probe reads to reach the calibration target, `None` when
    /// no query had a neighbour to find.
    pub fn calibrated_depth(&self) -> Option<NonZeroU64> {
        self.calibrated_depth
    }
}

/// A sealed base manifest, not yet published, and the placements its
/// publication commits.
pub struct BuiltBase {
    manifest: Manifest,
    commit: PlacementCommit,
    summary: BaseSummary,
}

impl BuiltBase {
    pub fn into_parts(self) -> (Manifest, PlacementCommit, BaseSummary) {
        (self.manifest, self.commit, self.summary)
    }
}

/// Lists for `rows` rows: the FAISS guideline of 4·√N to 16·√N lists
/// (<https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index>)
/// at its lower end, ⌈4·√N⌉ = ⌈√(16·N)⌉, and at most one list per row.
pub fn base_lists(rows: NonZeroUsize) -> NonZeroUsize {
    let square = 16 * rows.get() as u128;
    let mut lists = (square as f64).sqrt() as u128;
    while lists * lists < square {
        lists += 1;
    }
    while lists > 1 && (lists - 1) * (lists - 1) >= square {
        lists -= 1;
    }
    let lists = usize::try_from(lists).unwrap_or(usize::MAX).min(rows.get());
    NonZeroUsize::new(lists).unwrap_or(NonZeroUsize::MIN)
}

/// Write the base manifest of sequence `sequence` for `rows` into `store`'s
/// new chunk segment, sealing with `keys`, and calibrate its probe depth for
/// `calibration`. The chunks are written but nothing is published.
///
/// # Errors
/// The store or keys belong to another generation, a step of training,
/// encoding or sealing fails, or a chunk cannot be written.
pub fn build_base(
    rows: BaseRows,
    store: &mut VectorIndexStore,
    keys: &SpaceIvfKeys<'_>,
    sequence: u64,
    calibration: IvfCalibration,
) -> Result<BuiltBase, BuildError> {
    if store.binding().identity() != rows.identity || keys.identity() != rows.identity {
        return Err(BuildError::ForeignGeneration);
    }
    let count = NonZeroUsize::new(rows.len()).ok_or(BuildError::NoVectors)?;
    let seed = generation_seed(rows.identity);
    let centroids = Centroids::train(&rows.vectors, base_lists(count), seed)?;
    let assigned: Vec<u32> = rows
        .vectors
        .iter()
        .map(|vector| centroids.nearest(vector).get())
        .collect();

    // Space first, then subjects by id, within each list.
    let mut members: BTreeMap<(u32, Option<[u8; 16]>), Vec<usize>> = BTreeMap::new();
    for (row, (&list, &(_, domain))) in assigned.iter().zip(&rows.rows).enumerate() {
        let subject = match domain {
            KeyDomain::Space => None,
            KeyDomain::Subject(subject) => Some(subject.to_bytes()),
        };
        members.entry((list, subject)).or_default().push(row);
    }

    let bits = CodeBits::new(DISK_IVF_CODE_BITS)?;
    let encoder = RabitqEncoder::new(Rotation::from_seed(seed), bits);
    let mut list_codes = vec![0_u64; centroids.len()];
    let mut radii = vec![0_f32; centroids.len()];
    let mut commit = PlacementCommit::new(sequence);
    let mut writer = store.chunk_writer()?;
    let mut pointers: Vec<ChunkPointer> = Vec::with_capacity(members.len());
    let mut entries = Vec::with_capacity(members.len());
    let mut chunk_bytes = 0_u64;
    let mut rotated: Option<(u32, RotatedCentroid)> = None;
    for ((list, subject), members) in &members {
        let centroid = &centroids.rows()[*list as usize];
        if rotated.as_ref().is_none_or(|(at, _)| at != list) {
            rotated = Some((*list, RotatedCentroid::new(encoder.rotation(), centroid)?));
        }
        let (_, center) = rotated
            .as_ref()
            .expect("the list's centroid was rotated above");
        let mut chunk_rows = Vec::with_capacity(members.len());
        for &row in members {
            let vector = &rows.vectors[row];
            let memory = rows.rows[row].0;
            radii[*list as usize] =
                radii[*list as usize].max(squared_distance(vector, centroid).sqrt());
            chunk_rows.push(ChunkRow {
                key: memory.to_be_bytes(),
                code: encoder.encode(vector, center)?,
            });
            commit.place(memory, *list);
        }
        let codes = u32::try_from(chunk_rows.len()).map_err(|_| BuildError::TooManyCodes)?;
        list_codes[*list as usize] += u64::from(codes);
        let plaintext = chunk::encode(bits, &chunk_rows)?;
        drop(chunk_rows);
        let domain = subject.map_or(KeyDomain::Space, |bytes| {
            KeyDomain::Subject(SubjectId::from_bytes(bytes))
        });
        let seal = keys.seal_chunk(domain, writer.sequence(), writer.next_offset(), &plaintext)?;
        let pointer = writer.append(seal.nonce(), seal.sealed())?;
        chunk_bytes += u64::from(pointer.sealed_len());
        pointers.push(pointer);
        entries.push(ChunkEntry::new(
            domain,
            ChunkLevel::L1 { list: *list },
            codes,
        )?);
    }
    drop(writer);

    let queries = calibration.queries(count);
    let curve = calibrate(&rows.vectors, &centroids, &assigned, calibration, queries)?;
    let lists = NonZeroU64::new(centroids.len() as u64).unwrap_or(NonZeroU64::MIN);
    let summary = BaseSummary {
        lists: lists.get(),
        codes: rows.len() as u64,
        chunks: pointers.len() as u64,
        chunk_bytes,
        calibration_queries: queries.get() as u64,
        calibrated_depth: lists_for_target(curve.points(), calibration.target, lists),
    };
    let lists = centroids
        .rows()
        .iter()
        .zip(radii.iter().zip(&list_codes))
        .map(|(centroid, (&radius, &codes))| ListRow::new(*centroid, radius, codes, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let payload = ManifestPayload::Base {
        erasure_epoch: rows.erasure_epoch,
        rotation_seed: seed,
        lists,
        calibration: curve,
        chunks: entries,
    };
    let draft = ManifestDraft::base(sequence, *store.binding(), pointers)?;
    let plaintext = payload.encode()?;
    drop(payload);
    let seal = keys.seal_manifest(&draft, &plaintext)?;
    let manifest = draft.finish(seal.nonce(), seal.sealed())?;
    Ok(BuiltBase {
        manifest,
        commit,
        summary,
    })
}

/// The training and rotation seed of a generation: its identity's bytes
/// folded to 64 bits.
fn generation_seed(identity: SpaceIdentity) -> u64 {
    let bytes = identity.generation().into_bytes();
    let (low, high) = bytes.split_at(size_of::<u64>());
    u64::from_le_bytes(low.try_into().expect("a uuid holds two u64 halves"))
        ^ u64::from_le_bytes(high.try_into().expect("a uuid holds two u64 halves"))
}

/// The depth → recall curve of leave-one-out queries: `queries` rows spread
/// evenly over memory-id order, each one's own row excluded from its exact
/// nearest rows. The point at depth d is the mean fraction of each query's
/// nearest rows whose list is among the d lists nearest the query; a point
/// is kept at each depth where that fraction grows.
fn calibrate(
    vectors: &[[f32; VECTOR_DIM]],
    centroids: &Centroids,
    assigned: &[u32],
    calibration: IvfCalibration,
    queries: NonZeroUsize,
) -> Result<Calibration, BuildError> {
    let rows = vectors.len();
    let depth = calibration.depth.get().min(rows - 1);
    if depth == 0 {
        return Ok(Calibration::default());
    }
    let mut found_at = vec![0_u64; centroids.len()];
    let mut rank = vec![0_usize; centroids.len()];
    let mut distances: Vec<(f32, usize)> = Vec::with_capacity(rows - 1);
    for query in (0..queries.get()).map(|i| i * rows / queries) {
        let vector = &vectors[query];
        distances.clear();
        distances.extend(
            vectors
                .iter()
                .enumerate()
                .filter(|(row, _)| *row != query)
                .map(|(row, other)| (squared_distance(vector, other), row)),
        );
        distances.select_nth_unstable_by(depth - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (position, (list, _)) in centroids.ranked(vector).into_iter().enumerate() {
            rank[list.get() as usize] = position;
        }
        for &(_, row) in &distances[..depth] {
            found_at[rank[assigned[row] as usize]] += 1;
        }
    }
    let truth = (queries.get() * depth) as f64;
    let mut found = 0_u64;
    let mut points = Vec::new();
    for (position, &count) in found_at.iter().enumerate() {
        if count == 0 {
            continue;
        }
        found += count;
        let recall = (found as f64 / truth).min(1.0) as f32;
        points.push((u32::try_from(position + 1).unwrap_or(u32::MAX), recall));
    }
    Ok(Calibration::new(points.into_boxed_slice())?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_list_count_is_the_ceiling_of_four_root_n_and_at_most_one_per_row() {
        for (rows, lists) in [
            (1, 1),
            (2, 2),
            (16, 16),
            (17, 17),
            (100, 40),
            (200, 57),
            (256, 64),
        ] {
            assert_eq!(
                base_lists(NonZeroUsize::new(rows).unwrap()).get(),
                lists,
                "rows {rows}"
            );
        }
        for rows in 1..5_000_usize {
            let lists = base_lists(NonZeroUsize::new(rows).unwrap()).get();
            let exact = (4.0 * (rows as f64).sqrt()).ceil() as usize;
            assert_eq!(lists, exact.min(rows), "rows {rows}");
        }
    }

    #[test]
    fn calibration_queries_meet_the_binomial_interval_at_the_target() {
        let calibration = |target| {
            IvfCalibration::new(
                RecallTarget::new(target).unwrap(),
                NonZeroUsize::new(10).unwrap(),
            )
        };
        let rows = NonZeroUsize::new(1_000).unwrap();
        assert_eq!(calibration(0.95).queries(rows).get(), 30);
        assert_eq!(calibration(1.0).queries(rows), rows);
        assert_eq!(
            calibration(0.95)
                .queries(NonZeroUsize::new(7).unwrap())
                .get(),
            7
        );
    }
}
