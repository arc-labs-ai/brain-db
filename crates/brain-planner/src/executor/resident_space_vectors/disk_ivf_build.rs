//! The one-shot base build of a generation's disk IVF index.
//!
//! The build samples active vectors in frame order, trains the centroids
//! from that reservoir, then streams the same snapshot into sealed L1 chunks
//! and measures the calibration queries' exact neighbours.
//! The base manifest carries the centroids, the chunk directory and the depth
//! calibration curve; the placement commit names every row's list. Nothing is
//! visible until the caller publishes the manifest with its placements.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::mem::size_of;
use std::num::{NonZeroU64, NonZeroUsize};

use brain_core::{MemoryId, SubjectId, VECTOR_DIM};
use brain_index::ivf::chunk::{self, ChunkError as LayoutError, ChunkRow};
use brain_index::ivf::maintain::{ListMean, ListRadius};
use brain_index::ivf::{squared_distance, Centroids, IvfError};
use brain_index::rabitq::{CodeBits, RabitqEncoder, RabitqError, RotatedCentroid, Rotation};
use brain_index::SeededStream;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_ivf_list::{erasure_epoch, MemoryIvfListError, PlacementCommit};
use brain_metadata::tables::vector_pointer::{PlacementReader, VectorPointerOpError};
use brain_storage::vector_index::{
    ChunkError, ChunkPointer, Manifest, ManifestDraft, ManifestError, VectorIndexError,
    VectorIndexStore,
};
use brain_storage::SpaceIdentity;
use redb::ReadableTableMetadata;

use super::disk_ivf::{
    Calibration, ChunkEntry, ChunkLevel, KeyDomain, ListRow, ManifestPayload, PayloadError,
};
use super::disk_ivf_keys::{SealRefused, SpaceIvfKeys};
use super::{PinnedBytes, SpaceVectorSnapshot, SpaceVectorsError, ViewBudget};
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
    #[error("the shard vector budget cannot hold the base build workspace")]
    OverBudget,
    #[error("the vector rows changed between base build passes")]
    ChangedSnapshot,
    #[error(transparent)]
    Placement(#[from] VectorPointerOpError),
    #[error("the index has no matching published view to re-centre")]
    RecentreSource,
    #[error("the build snapshot is ahead of the active list checkpoint")]
    RecentreCheckpoint,
    #[error("chunk {pointer:?} cannot be opened: {source}")]
    ChunkOpen {
        pointer: ChunkPointer,
        #[source]
        source: super::ChunkOpenRefused,
    },
    #[error("chunk {0:?} does not match its directory")]
    ChunkDirectory(ChunkPointer),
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

type Vector = [f32; VECTOR_DIM];

/// One shard reservation covers the reservoir, calibration, and output buffers.
struct BuildWorkspace {
    reservation: PinnedBytes,
    sample_rows: usize,
    batch_rows: usize,
    directory_entries: usize,
}

impl BuildWorkspace {
    fn reserve(
        budget: &crate::executor::VectorBudget,
        upper: usize,
        calibration: IvfCalibration,
    ) -> Result<Self, BuildError> {
        let available = usize::try_from(budget.capacity().saturating_sub(budget.reserved()))
            .unwrap_or(usize::MAX);
        // The placement batch grows geometrically and lives through publication.
        let placements = upper.saturating_mul(2 * size_of::<(MemoryId, u32)>());
        let depth = calibration.depth.get().min(upper.saturating_sub(1));
        let sampled_row = size_of::<Vector>() + size_of::<MemoryId>();
        let training =
            2 * size_of::<Vector>() + size_of::<[f64; VECTOR_DIM]>() + 2 * size_of::<usize>();
        let truth = size_of::<CalibrationQuery>()
            .saturating_add(depth.saturating_mul(size_of::<Neighbour>()));
        let assign_list =
            (3 * size_of::<Vector>() + size_of::<RotatedCentroid>() + size_of::<ListRadius<'_>>())
                .max(size_of::<ListMean>() + 2 * size_of::<Vector>());
        // The reservoir is dropped before list rows and their manifest are serialized.
        let list_output = size_of::<ListRow>() + 6 * size_of::<Vector>();
        let sample_bytes = |rows: NonZeroUsize| {
            let lists = base_lists(rows).get();
            let reservoir = rows.get().saturating_mul(sampled_row);
            let train = reservoir.saturating_add(lists.saturating_mul(training));
            let assign = reservoir
                .saturating_add(lists.saturating_mul(assign_list))
                .saturating_add(calibration.queries(rows).get().saturating_mul(truth));
            train.max(assign).max(lists.saturating_mul(list_output))
        };

        // A batch holds owned packed codes and one group being laid out and sealed.
        let bits = CodeBits::new(DISK_IVF_CODE_BITS)?;
        let code = size_of::<EncodedRow>()
            + size_of::<ChunkRow>()
            + bits.code_bytes()
            + 2 * chunk::row_bytes(bits);
        let padding = 2 * (bits.block_bytes() + chunk::CHUNK_HEADER_BYTES);
        // A directory entry can be in the writer's vectors, the manifest's
        // authenticated header and payload, and their serialized copies.
        let entry = 8 * (size_of::<ChunkEntry>() + size_of::<ChunkPointer>());
        let output_need = upper
            .saturating_mul(code)
            .saturating_add(padding)
            .max(upper.saturating_mul(entry))
            .saturating_mul(2);
        let upper = NonZeroUsize::new(upper).ok_or(BuildError::NoVectors)?;
        let sample_need = sample_bytes(upper);
        let useful = placements.saturating_add(sample_need.max(output_need).saturating_mul(2));
        let reservation_bytes = available.min(useful);
        let room = reservation_bytes.saturating_sub(placements);
        // When both sides need more space, each may use half. Output only
        // needs space for at most one code and one directory entry per row.
        let output_room = (room / 2).min(output_need);
        let sample_room = room - output_room;
        let mut sample_rows = 0;
        let mut high = upper.get();
        while sample_rows < high {
            let middle = high - (high - sample_rows) / 2;
            if sample_bytes(NonZeroUsize::new(middle).expect("middle is above the lower bound"))
                <= sample_room
            {
                sample_rows = middle;
            } else {
                high = middle - 1;
            }
        }
        let batch_room = output_room / 2;
        let batch_rows = upper
            .get()
            .min(batch_room.saturating_sub(padding) / code)
            .min(u32::MAX as usize);
        let directory_entries = upper.get().min((output_room - batch_room) / entry);
        if sample_rows == 0 || batch_rows == 0 || directory_entries == 0 {
            return Err(BuildError::OverBudget);
        }
        let reservation = budget
            .pin(reservation_bytes as u64)
            .ok_or(BuildError::OverBudget)?;
        Ok(Self {
            reservation,
            sample_rows,
            batch_rows,
            directory_entries,
        })
    }
}

struct Reservoir {
    ids: Vec<MemoryId>,
    vectors: Vec<Vector>,
    seen: usize,
    limit: usize,
    stream: SeededStream,
}

impl Reservoir {
    fn new(limit: usize, seed: u64) -> Self {
        Self {
            ids: Vec::with_capacity(limit),
            vectors: Vec::with_capacity(limit),
            seen: 0,
            limit,
            stream: SeededStream::new("brain disk ivf base reservoir", seed),
        }
    }

    fn observe(&mut self, id: MemoryId, vector: Vector) {
        self.seen += 1;
        if self.vectors.len() < self.limit {
            self.ids.push(id);
            self.vectors.push(vector);
        } else {
            let slot = self.stream.next_index(self.seen);
            if slot < self.limit {
                self.ids[slot] = id;
                self.vectors[slot] = vector;
            }
        }
    }

    fn bytes(&self) -> usize {
        self.ids.capacity() * size_of::<MemoryId>() + self.vectors.capacity() * size_of::<Vector>()
    }
}

/// The budgeted sample and the source identity of a base build.
pub struct BaseRows {
    identity: SpaceIdentity,
    model: [u8; 16],
    erasure_epoch: u64,
    reservoir: Reservoir,
    workspace: BuildWorkspace,
}

impl BaseRows {
    /// Sample the active vectors from this snapshot in placement order.
    pub fn read(
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
        budget: &crate::executor::VectorBudget,
        calibration: IvfCalibration,
    ) -> Result<Self, BuildError> {
        let txn = snapshot.txn();
        let erasure_epoch = erasure_epoch(txn)?;
        let upper = txn.open_table(MEMORIES_TABLE)?.len()?;
        if upper == 0 {
            return Err(BuildError::NoVectors);
        }
        let upper = usize::try_from(upper).map_err(|_| BuildError::OverBudget)?;
        let workspace = BuildWorkspace::reserve(budget, upper, calibration)?;
        let identity = snapshot.identity();
        let mut reservoir = Reservoir::new(workspace.sample_rows, generation_seed(identity));
        let mut model = None;
        visit_vectors(snapshot, |id, _, fingerprint, vector| {
            if *model.get_or_insert(fingerprint) != fingerprint {
                return Err(BuildError::MixedModels);
            }
            reservoir.observe(id, vector);
            Ok(())
        })?;
        Ok(Self {
            identity,
            model: model.ok_or(BuildError::NoVectors)?,
            erasure_epoch,
            reservoir,
            workspace,
        })
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model
    }

    /// Train from the reservoir after the sampling pass releases its frame reader.
    pub fn train(self) -> Result<TrainedBase, BuildError> {
        let count = NonZeroUsize::new(self.reservoir.seen).ok_or(BuildError::NoVectors)?;
        let sample =
            NonZeroUsize::new(self.reservoir.vectors.len()).ok_or(BuildError::NoVectors)?;
        let seed = generation_seed(self.identity);
        let lists = base_lists(sample);
        let centroids = Centroids::train(&self.reservoir.vectors, lists, seed)?;
        Ok(TrainedBase {
            rows: self,
            count,
            sample,
            seed,
            centroids,
        })
    }
}

/// Base training and sampling from one generation snapshot.
pub struct TrainedBase {
    rows: BaseRows,
    count: NonZeroUsize,
    sample: NonZeroUsize,
    seed: u64,
    centroids: Centroids,
}

fn visit_vectors(
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    mut visit: impl FnMut(MemoryId, KeyDomain, [u8; 16], Vector) -> Result<(), BuildError>,
) -> Result<(), BuildError> {
    let placements = PlacementReader::open(snapshot.txn, snapshot.scope())?;
    placements.visit_rows(|row| {
        let id = row.memory_id();
        snapshot.check_owner(id, &row)?;
        if row.is_active() {
            if let Some(vector) = snapshot.memory_vector(&row)? {
                let domain = row.subject().map_or(KeyDomain::Space, KeyDomain::Subject);
                visit(id, domain, row.embedding_model_fp, vector)?;
            }
        }
        Ok(())
    })
}

/// What one base build wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSummary {
    lists: u64,
    codes: u64,
    chunks: u64,
    chunk_bytes: u64,
    calibration_queries: u64,
    sample_vectors: u64,
    sample_bytes: u64,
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

    pub fn sample_vectors(&self) -> u64 {
        self.sample_vectors
    }

    pub fn sample_bytes(&self) -> u64 {
        self.sample_bytes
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
    reservation: PinnedBytes,
}

impl BuiltBase {
    pub fn into_parts(self) -> (Manifest, PlacementCommit, BaseSummary, PinnedBytes) {
        (self.manifest, self.commit, self.summary, self.reservation)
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
    trained: TrainedBase,
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    store: &mut VectorIndexStore,
    keys: &SpaceIvfKeys<'_>,
    sequence: u64,
    calibration: IvfCalibration,
) -> Result<BuiltBase, BuildError> {
    let TrainedBase {
        rows,
        count,
        sample,
        seed,
        centroids,
    } = trained;
    if store.binding().identity() != rows.identity
        || keys.identity() != rows.identity
        || snapshot.identity() != rows.identity
    {
        return Err(BuildError::ForeignGeneration);
    }
    // The trained centres decide list membership. Published geometry is
    // computed from precisely those memberships, including when training
    // kept an empty centre or a sample row changed its tie-broken list.
    let mut means: Vec<_> = (0..centroids.len()).map(|_| ListMean::new()).collect();
    visit_vectors(snapshot, |_, _, model, vector| {
        if model != rows.model {
            return Err(BuildError::ChangedSnapshot);
        }
        means[centroids.nearest(&vector).get() as usize].push(&vector);
        Ok(())
    })?;
    let geometry = Centroids::from_rows(
        means
            .into_iter()
            .map(|mean| mean.finish().unwrap_or([0.0; VECTOR_DIM]))
            .collect(),
    )?;
    let queries = calibration.queries(sample);
    let mut truth = CalibrationTruth::new(&rows.reservoir, calibration, count, queries);

    let bits = CodeBits::new(DISK_IVF_CODE_BITS)?;
    let encoder = RabitqEncoder::new(Rotation::from_seed(seed), bits);
    let centers = geometry
        .rows()
        .iter()
        .map(|centroid| RotatedCentroid::new(encoder.rotation(), centroid))
        .collect::<Result<Vec<_>, _>>()?;
    let mut list_codes = vec![0_u64; centroids.len()];
    let mut radii: Vec<_> = geometry.rows().iter().map(ListRadius::new).collect();
    let mut commit = PlacementCommit::for_member_geometry(sequence);
    let mut writer = store.chunk_writer()?;
    let mut output = Chunks::new(rows.workspace.batch_rows, rows.workspace.directory_entries);
    let mut assigned = 0;
    visit_vectors(snapshot, |memory, domain, model, vector| {
        if model != rows.model || assigned == count.get() {
            return Err(BuildError::ChangedSnapshot);
        }
        assigned += 1;
        let list = centroids.nearest(&vector).get();
        let center = &centers[list as usize];
        radii[list as usize].add(&vector);
        list_codes[list as usize] += 1;
        truth.observe(&rows.reservoir, memory, list, &vector);
        commit.place(memory, list);
        output.batch.push(EncodedRow {
            list,
            subject: match domain {
                KeyDomain::Space => None,
                KeyDomain::Subject(subject) => Some(subject.to_bytes()),
            },
            row: ChunkRow {
                key: memory.to_be_bytes(),
                code: encoder.encode(&vector, center)?,
            },
        });
        if output.batch.len() == rows.workspace.batch_rows {
            output.flush(bits, keys, &mut writer)?;
        }
        Ok(())
    })?;
    if assigned != count.get() {
        return Err(BuildError::ChangedSnapshot);
    }
    output.flush(bits, keys, &mut writer)?;
    drop(writer);
    drop(centers);

    let curve = truth.curve(&rows.reservoir, &geometry)?;
    let lists = NonZeroU64::new(centroids.len() as u64).unwrap_or(NonZeroU64::MIN);
    let summary = BaseSummary {
        lists: lists.get(),
        codes: count.get() as u64,
        chunks: output.pointers.len() as u64,
        chunk_bytes: output.bytes,
        calibration_queries: queries.get() as u64,
        sample_vectors: sample.get() as u64,
        sample_bytes: rows.reservoir.bytes() as u64,
        calibrated_depth: lists_for_target(curve.points(), calibration.target, lists),
    };
    drop(rows.reservoir);
    let lists = geometry
        .rows()
        .iter()
        .zip(radii.into_iter().zip(&list_codes))
        .map(|(centroid, (radius, &codes))| ListRow::new(*centroid, radius.finish(), codes, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let payload = ManifestPayload::Base {
        erasure_epoch: rows.erasure_epoch,
        rotation_seed: seed,
        lists,
        calibration: curve,
        chunks: output.entries,
    };
    let draft = ManifestDraft::base(sequence, *store.binding(), output.pointers)?;
    let plaintext = payload.encode()?;
    drop(payload);
    let seal = keys.seal_manifest(&draft, &plaintext)?;
    let manifest = draft.finish(seal.nonce(), seal.sealed())?;
    Ok(BuiltBase {
        manifest,
        commit,
        summary,
        reservation: rows.workspace.reservation,
    })
}

struct EncodedRow {
    list: u32,
    subject: Option<[u8; 16]>,
    row: ChunkRow,
}

struct Chunks {
    batch: Vec<EncodedRow>,
    group: Vec<ChunkRow>,
    pointers: Vec<ChunkPointer>,
    entries: Vec<ChunkEntry>,
    bytes: u64,
    entry_limit: usize,
}

impl Chunks {
    fn new(batch_rows: usize, entry_limit: usize) -> Self {
        Self {
            batch: Vec::with_capacity(batch_rows),
            group: Vec::with_capacity(batch_rows),
            pointers: Vec::new(),
            entries: Vec::new(),
            bytes: 0,
            entry_limit,
        }
    }

    fn flush(
        &mut self,
        bits: CodeBits,
        keys: &SpaceIvfKeys<'_>,
        writer: &mut brain_storage::vector_index::ChunkSegmentWriter,
    ) -> Result<(), BuildError> {
        self.batch
            .sort_unstable_by_key(|row| (row.list, row.subject));
        let mut rows = self.batch.drain(..).peekable();
        while let Some(first) = rows.next() {
            if self.entries.len() == self.entry_limit {
                return Err(BuildError::OverBudget);
            }
            let list = first.list;
            let subject = first.subject;
            self.group.push(first.row);
            while let Some(row) = rows.next_if(|row| (row.list, row.subject) == (list, subject)) {
                self.group.push(row.row);
            }
            let codes = u32::try_from(self.group.len()).map_err(|_| BuildError::TooManyCodes)?;
            let plaintext = chunk::encode(bits, &self.group)?;
            self.group.clear();
            let domain = subject.map_or(KeyDomain::Space, |bytes| {
                KeyDomain::Subject(SubjectId::from_bytes(bytes))
            });
            let seal =
                keys.seal_chunk(domain, writer.sequence(), writer.next_offset(), &plaintext)?;
            let pointer = writer.append(seal.nonce(), seal.sealed())?;
            self.bytes += u64::from(pointer.sealed_len());
            self.pointers.push(pointer);
            self.entries
                .push(ChunkEntry::new(domain, ChunkLevel::L1 { list }, codes)?);
        }
        Ok(())
    }
}

/// The training and rotation seed of a generation: its identity's bytes
/// folded to 64 bits.
fn generation_seed(identity: SpaceIdentity) -> u64 {
    let bytes = identity.generation().into_bytes();
    let (low, high) = bytes.split_at(size_of::<u64>());
    u64::from_le_bytes(low.try_into().expect("a uuid holds two u64 halves"))
        ^ u64::from_le_bytes(high.try_into().expect("a uuid holds two u64 halves"))
}

/// The least useful of a query's retained neighbours is at the heap root.
#[derive(Clone, Copy)]
struct Neighbour {
    distance: f32,
    memory: MemoryId,
    list: u32,
}

impl Ord for Neighbour {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.memory.cmp(&other.memory))
    }
}

impl PartialOrd for Neighbour {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Neighbour {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Neighbour {}

struct CalibrationQuery {
    sample: usize,
    nearest: BinaryHeap<Neighbour>,
}

struct CalibrationTruth {
    queries: Vec<CalibrationQuery>,
    depth: usize,
}

impl CalibrationTruth {
    fn new(
        sample: &Reservoir,
        calibration: IvfCalibration,
        count: NonZeroUsize,
        queries: NonZeroUsize,
    ) -> Self {
        let depth = calibration.depth.get().min(count.get() - 1);
        let queries = (0..queries.get())
            .map(|i| CalibrationQuery {
                sample: i * sample.vectors.len() / queries,
                nearest: BinaryHeap::with_capacity(depth),
            })
            .collect();
        Self { queries, depth }
    }

    fn observe(&mut self, sample: &Reservoir, memory: MemoryId, list: u32, vector: &Vector) {
        if self.depth == 0 {
            return;
        }
        for query in &mut self.queries {
            if sample.ids[query.sample] == memory {
                continue;
            }
            let neighbour = Neighbour {
                distance: squared_distance(&sample.vectors[query.sample], vector),
                memory,
                list,
            };
            if query.nearest.len() < self.depth {
                query.nearest.push(neighbour);
            } else if let Some(mut worst) = query.nearest.peek_mut() {
                if neighbour < *worst {
                    *worst = neighbour;
                }
            }
        }
    }

    fn curve(self, sample: &Reservoir, centroids: &Centroids) -> Result<Calibration, BuildError> {
        if self.depth == 0 {
            return Ok(Calibration::default());
        }
        let mut found_at = vec![0_u64; centroids.len()];
        let mut rank = vec![0_usize; centroids.len()];
        let total = self.queries.len() as f64 * self.depth as f64;
        for query in self.queries {
            for (position, (list, _)) in centroids
                .ranked(&sample.vectors[query.sample])
                .into_iter()
                .enumerate()
            {
                rank[list.get() as usize] = position;
            }
            for neighbour in query.nearest {
                found_at[rank[neighbour.list as usize]] += 1;
            }
        }
        let mut found = 0_u64;
        let mut points = Vec::new();
        for (position, count) in found_at.into_iter().enumerate() {
            if count != 0 {
                found += count;
                let recall = (found as f64 / total).min(1.0);
                let recall = if sample.vectors.len() < sample.seen {
                    sampled_recall_floor(recall, total)
                } else {
                    recall
                };
                points.push((
                    u32::try_from(position + 1).unwrap_or(u32::MAX),
                    recall as f32,
                ));
            }
        }
        Ok(Calibration::new(points.into_boxed_slice())?)
    }
}

/// Lower end of the 95% Wilson score interval over the calibration truth slots.
fn sampled_recall_floor(observed: f64, slots: f64) -> f64 {
    let scaled = NORMAL_95 * NORMAL_95 / slots;
    let radius = (scaled * (observed * (1.0 - observed) + scaled / 4.0)).sqrt();
    ((observed + scaled / 2.0 - radius) / (1.0 + scaled)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_calibration_evidence_requires_a_wider_probe() {
        let target = RecallTarget::new(0.95).unwrap();
        let lists = NonZeroU64::new(12).unwrap();
        let points = |slots| [(3, sampled_recall_floor(1.0, slots) as f32)];
        assert_eq!(lists_for_target(&points(10.0), target, lists), Some(lists));
        assert_eq!(
            lists_for_target(&points(300.0), target, lists),
            NonZeroU64::new(3)
        );
    }

    #[test]
    fn the_base_reservoir_keeps_late_vectors_inside_its_reserved_bytes() {
        let total = VECTOR_DIM;
        let vector_bytes = size_of::<Vector>();
        let budget = crate::executor::VectorBudget::new((total * vector_bytes) as u64 / 2);
        let calibration = IvfCalibration::new(
            RecallTarget::new(0.95).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        );
        let workspace = BuildWorkspace::reserve(&budget, total, calibration).unwrap();
        let mut sample = Reservoir::new(workspace.sample_rows, 0);
        for row in 0..total {
            let id = MemoryId::pack(1, row as u64, 1);
            sample.observe(id, [row as f32; VECTOR_DIM]);
        }

        assert_eq!(sample.seen, total);
        assert!(sample.vectors.len() < total);
        assert_eq!(sample.vectors.len(), workspace.sample_rows);
        assert!(sample
            .ids
            .iter()
            .any(|id| id.slot() as usize >= workspace.sample_rows));
        for (id, vector) in sample.ids.iter().zip(&sample.vectors) {
            assert_eq!(vector[0], id.slot() as f32);
        }
        // Measure the former base collector's capacities for the same input.
        let mut all_vectors = Vec::new();
        let mut all_keys = Vec::new();
        for row in 0..total {
            all_vectors.push([row as f32; VECTOR_DIM]);
            all_keys.push((MemoryId::pack(1, row as u64, 1), KeyDomain::Space));
        }
        let before = all_vectors.capacity() * vector_bytes
            + all_keys.capacity() * size_of::<(MemoryId, KeyDomain)>();
        let after = sample.bytes();
        assert!(after < before && after as u64 <= budget.pinned());
        eprintln!(
            "rows={total} sample_rows={} before_vector_and_key_capacity_bytes={before} after_reservoir_capacity_bytes={after} pinned_bytes={}",
            sample.vectors.len(),
            budget.pinned(),
        );
        drop(workspace);
        assert_eq!(budget.pinned(), 0);
    }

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
