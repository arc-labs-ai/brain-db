//! Blocking CPU stages of a disk IVF probe over one pinned view and records snapshot.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::ivf::{chunk::DecodedChunk, squared_distance};
use brain_index::rabitq::{
    DistanceBounds, ListQuery, RabitqError, RabitqQuery, RerankSet, RotatedCentroid, Rotation,
    BLOCK_CODES, BOUND_EPSILON0,
};
use brain_metadata::{SubjectKeyState, VectorPointer};
use brain_storage::page_source::Extent;
use brain_storage::vector_index::{ChunkError, ChunkPointer};

use super::resident_space_vectors::{
    open_chunk, BacklogCandidate, BacklogOutcome, ChunkEntry, ChunkKeys, ChunkLevel, ChunkOpen,
    CorruptCause, DiskIvfView, IndexCorrupt, KeyDomain, PendingTier, TailScoreError,
    ROW_READ_BYTES,
};
use super::{ChunkKey, VectorBudget};

/// The C7 interval uses the two-sided 0.1% normal tail, z₀.₉₉₉₅ = 3.2905
/// (M1). RaBitQ §3.3, <https://arxiv.org/abs/2405.12497>, gives the normal
/// interval whose inner-product width scales with this quantile.
const BOUND_EPSILON_TAIL: f32 = 3.2905;

/// A nanosecond expressed in picoseconds.
const PICOS_PER_NANO: u128 = 1_000;

/// A candidate's row location in the probe's records snapshot: the extent
/// of its frame's head (the frame key's wrap) and the extent of its sealed
/// record, read together in one batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowRead {
    memory: MemoryId,
    pointer: VectorPointer,
    head: Extent,
    record: Extent,
}

impl RowRead {
    pub const fn new(
        memory: MemoryId,
        pointer: VectorPointer,
        head: Extent,
        record: Extent,
    ) -> Self {
        Self {
            memory,
            pointer,
            head,
            record,
        }
    }

    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    pub const fn pointer(self) -> VectorPointer {
        self.pointer
    }

    /// The frame head's extent.
    pub const fn head(self) -> Extent {
        self.head
    }

    /// The row record's extent.
    pub const fn record(self) -> Extent {
        self.record
    }
}

/// Locates and opens rows using the snapshot on which the probe was planned.
pub trait RerankRows {
    /// Returns the extent to read, or `None` if the snapshot holds no vector row.
    fn locate(&self, memory: MemoryId) -> Result<Option<RowRead>, RowRefused>;

    /// Authenticates the row and checks its sealed id against `read.memory()`.
    /// `page` holds the frame head's bytes followed by the record's bytes.
    /// Any other frame metadata needed to open them belongs to the adapter.
    fn open(
        &self,
        read: &RowRead,
        page: &[u8],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<(), RowRefused>;
}

#[derive(Debug, thiserror::Error)]
pub enum RowRefused {
    #[error("expected row {expected:?}, found {found:?}")]
    IdMismatch { expected: MemoryId, found: MemoryId },
    #[error("rerank row refused: {0}")]
    Storage(#[source] Box<dyn std::error::Error + Send + Sync>),
}

#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    #[error(transparent)]
    IndexCorrupt(#[from] IndexCorrupt),
    #[error("chunk extent refused: {0}")]
    ChunkExtent(#[from] ChunkError),
    #[error("chunk {pointer:?} has {actual} codes, expected {expected} from the manifest")]
    ChunkRows {
        pointer: ChunkPointer,
        expected: usize,
        actual: usize,
    },
    #[error("received {actual} chunk reads, expected {expected}")]
    ChunkReadCount { expected: usize, actual: usize },
    #[error("received {actual} row reads, expected {expected}")]
    RowReadCount { expected: usize, actual: usize },
    #[error("admitted records must be an ascending subset of the requested keys")]
    RecordVerdict,
    #[error("rerank row {memory:?}: {source}")]
    Row {
        memory: MemoryId,
        #[source]
        source: RowRefused,
    },
    #[error(transparent)]
    Rabitq(#[from] RabitqError),
    #[error(transparent)]
    TailScore(#[from] TailScoreError),
}

/// The driver's elapsed lane time and measurements for one round.
#[derive(Clone, Copy, Debug)]
pub struct RoundTiming {
    lane_elapsed: Duration,
    io_wait: Duration,
    hop: Option<Duration>,
}

impl RoundTiming {
    /// `hop` is the measured spawn-to-run and wake latency, when observed.
    pub const fn new(lane_elapsed: Duration, io_wait: Duration, hop: Option<Duration>) -> Self {
        Self {
            lane_elapsed,
            io_wait,
            hop,
        }
    }
}

/// One cold chunk read, identified within the pinned IVF directory.
#[derive(Clone, Copy, Debug)]
pub struct ChunkRead {
    pointer: ChunkPointer,
    extent: Extent,
}

impl ChunkRead {
    pub const fn pointer(self) -> ChunkPointer {
        self.pointer
    }

    pub const fn extent(self) -> Extent {
        self.extent
    }
}

/// The round-one requests. Each transition consumes its input state.
pub struct Planned {
    view: Arc<DiskIvfView>,
    query: Box<[f32; VECTOR_DIM]>,
    lists: Vec<u32>,
    k: NonZeroUsize,
    share: Duration,
    reads: Vec<ChunkRead>,
    cached: Vec<(ChunkPointer, Arc<DecodedChunk>)>,
    outcome: ProbeOutcome,
}

/// The result of opening and scoring the first batch.
pub enum ListStep {
    ListsRead(ListsRead),
    Done(Done),
}

/// The round-two row reads and concurrent records re-read keys.
pub struct ListsRead {
    query: Box<[f32; VECTOR_DIM]>,
    k: NonZeroUsize,
    share: Duration,
    row_reads: Vec<RowRead>,
    record_keys: Arc<[MemoryId]>,
    candidates: Vec<RowCandidate>,
    backlog: Vec<BacklogCandidate>,
    outcome: ProbeOutcome,
}

struct RowCandidate {
    memory: MemoryId,
    read_index: usize,
    estimate: f32,
    remaining_lower: f32,
}

/// The exact rerank in progress: the next batch of rows to read, the snapshot's admission
/// verdict once known, and the nearest rows scored so far.
///
/// Rows are read and scored in batches in lower-bound order, so the row pages one probe holds
/// never exceed one batch, whatever the probed lists hold. A batch skips rows the snapshot
/// refused, and the rerank ends once no unscored candidate's lower bound can enter the `k`
/// nearest, reading no further rows.
pub struct Reranking {
    query: Box<[f32; VECTOR_DIM]>,
    k: NonZeroUsize,
    share: Duration,
    located: Vec<RowRead>,
    record_keys: Arc<[MemoryId]>,
    candidates: Vec<RowCandidate>,
    backlog: Vec<BacklogCandidate>,
    outcome: ProbeOutcome,
    batch_rows: NonZeroUsize,
    next: usize,
    /// The batch's candidates as (candidate index, page index), in lower-bound order.
    batch: Vec<(usize, usize)>,
    batch_reads: Vec<RowRead>,
    admitted: Option<Vec<MemoryId>>,
    nearest: BinaryHeap<Ranked<MemoryId>>,
    similarities: HashMap<MemoryId, f32>,
    row_time: Duration,
    scored: bool,
}

/// What one batch of the rerank left: another batch to read, or the finished round.
pub enum RerankStep {
    Batch(Box<Reranking>),
    Read(Box<RowsRead>),
}

/// Round two's bounded result, ready to return in distance order.
pub struct RowsRead {
    nearest: BinaryHeap<Ranked<MemoryId>>,
    similarities: HashMap<MemoryId, f32>,
    exact: bool,
    outcome: ProbeOutcome,
}

#[derive(Debug)]
pub struct Done {
    candidates: ProbeCandidates,
    similarities: ExactSimilarities,
    outcome: ProbeOutcome,
}

/// The cosine similarity of each exact candidate to the query, computed by
/// [`crate::vsa::cosine`] on the vector the probe opened from the planning
/// snapshot: the function the exact scan scores rows with.
#[derive(Debug, Default)]
pub struct ExactSimilarities(HashMap<MemoryId, f32>);

impl ExactSimilarities {
    /// The candidate's similarity; `None` for a memory the probe did not score exactly.
    #[must_use]
    pub fn get(&self, memory: MemoryId) -> Option<f32> {
        self.0.get(&memory).copied()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Squared distances, ordered ascending with ties by memory id.
#[derive(Debug)]
pub enum ProbeCandidates {
    Exact(Vec<(MemoryId, f32)>),
    /// Index estimates and exact backlog distances. The caller must still
    /// re-read and admit all these records on the planning snapshot.
    EstimatedNeedsSnapshotCheck(Vec<(MemoryId, f32)>),
}

impl Done {
    pub fn into_parts(self) -> (ProbeCandidates, ProbeOutcome) {
        (self.candidates, self.outcome)
    }

    /// The candidates, the exact candidates' similarities (empty unless the
    /// candidates are exact), and the outcome.
    pub fn into_scored_parts(self) -> (ProbeCandidates, ExactSimilarities, ProbeOutcome) {
        (self.candidates, self.similarities, self.outcome)
    }

    pub fn outcome(&self) -> &ProbeOutcome {
        &self.outcome
    }

    /// Record a worker handoff measured after the probe step returns.
    pub fn record_worker_hop(&mut self, elapsed: Duration) {
        self.outcome.hop = self.outcome.hop.saturating_add(elapsed);
    }
}

/// Work performed by the lane, including reads returned before share expiry.
#[derive(Debug, Default)]
pub struct ProbeOutcome {
    planned_lists: usize,
    lists_probed: usize,
    chunks_read: usize,
    chunks_from_cache: usize,
    chunk_cache_misses: usize,
    chunks_opened: usize,
    chunks_erased: usize,
    codes_scored: usize,
    tail_codes_scored: usize,
    backlog_rows_scanned: usize,
    backlog: BacklogOutcome,
    rows_located: usize,
    rows_missing: usize,
    rows_reranked: usize,
    rows_opened: usize,
    chunk_bytes_read: u64,
    row_bytes_read: u64,
    io_wait: Duration,
    hop: Duration,
    round_two_finished: bool,
    samples: ProbeSamples,
}

/// IVF cost samples. Byte rates are measured in picoseconds per framed byte.
#[derive(Debug, Default)]
pub struct ProbeSamples {
    io_round: [Option<Duration>; 2],
    chunk_byte_cached: Option<u64>,
    chunk_byte_cold: Option<u64>,
    seal_open: Option<Duration>,
    code_score: Option<Duration>,
    row_random: Option<Duration>,
    record_row: Option<Duration>,
}

impl Planned {
    /// Plan the requested IVF depth using exact distances to the live centroids.
    pub fn new(
        view: Arc<DiskIvfView>,
        query: [f32; VECTOR_DIM],
        lists: NonZeroUsize,
        k: NonZeroUsize,
        share: Duration,
        budget: &VectorBudget,
    ) -> Result<Self, ProbeError> {
        let mut nearest = BinaryHeap::new();
        for (list, (centroid, stats)) in view
            .centroids()
            .iter()
            .zip(view.list_metadata())
            .enumerate()
        {
            if !stats.removed() {
                keep_best(
                    &mut nearest,
                    lists,
                    list as u32,
                    squared_distance(&query, centroid),
                );
            }
        }
        let mut selected: Vec<_> = nearest.into_iter().map(|rank| rank.key).collect();
        selected.sort_unstable();

        let mut pointers = Vec::new();
        for &list in &selected {
            pointers.extend_from_slice(view.l1_chunks(list));
        }
        pointers.extend(view.l0_chunks().iter().copied().filter(|&pointer| {
            matches!(entry(&view, pointer).level(), ChunkLevel::L0(ranges) if ranges
                .iter()
                .any(|range| selected.binary_search(&range.list).is_ok()))
        }));
        pointers.sort_unstable();
        pointers.dedup();

        let mut reads = Vec::new();
        let mut cached = Vec::new();
        let mut cached_time = Duration::ZERO;
        let mut cached_bytes = 0_u64;
        for pointer in pointers {
            let key = ChunkKey::new(view.identity(), pointer, entry(&view, pointer).domain());
            let started = Instant::now();
            if let Some(chunk) = budget.chunk(&key) {
                cached_time += started.elapsed();
                cached_bytes += pointer.framed_len();
                cached.push((pointer, chunk));
            } else {
                reads.push(ChunkRead {
                    pointer,
                    extent: pointer.extent()?,
                });
            }
        }

        let outcome = ProbeOutcome {
            planned_lists: lists.get(),
            chunks_from_cache: cached.len(),
            chunk_cache_misses: reads.len(),
            samples: ProbeSamples {
                chunk_byte_cached: picoseconds_per_byte(cached_time, cached_bytes),
                ..ProbeSamples::default()
            },
            ..ProbeOutcome::default()
        };
        Ok(Self {
            view,
            query: Box::new(query),
            lists: selected,
            k,
            share,
            reads,
            cached,
            outcome,
        })
    }

    /// Cold chunks in (segment, offset) order, once per pointer.
    pub fn chunk_reads(&self) -> &[ChunkRead] {
        &self.reads
    }

    /// The query vector the probe scores against.
    pub fn query(&self) -> &[f32; VECTOR_DIM] {
        &self.query
    }

    /// Open and score the first batch, then locate rows on the records snapshot.
    pub fn read_lists(
        self,
        pages: &[&[u8]],
        pending: PendingTier<'_>,
        keys: &dyn ChunkKeys,
        rows: &dyn RerankRows,
        budget: &VectorBudget,
        timing: RoundTiming,
    ) -> Result<ListStep, ProbeError> {
        let expired = timing.lane_elapsed >= self.share;
        let Self {
            view,
            query,
            lists,
            k,
            share,
            reads,
            cached,
            mut outcome,
        } = self;
        let (tails, scan) = pending.into_parts();
        let (backlog, backlog_outcome) = scan.into_parts();
        outcome.backlog_rows_scanned = backlog.len();
        outcome.backlog = backlog_outcome;
        outcome.chunks_read = pages.len();
        outcome.chunk_bytes_read = bytes_read(pages);
        outcome.record_round(0, timing);
        outcome.samples.chunk_byte_cold =
            picoseconds_per_byte(timing.io_wait, outcome.chunk_bytes_read);
        if expired {
            return Ok(ListStep::Done(Done {
                candidates: ProbeCandidates::Exact(Vec::new()),
                similarities: ExactSimilarities::default(),
                outcome,
            }));
        }
        if pages.len() != reads.len() {
            return Err(ProbeError::ChunkReadCount {
                expected: reads.len(),
                actual: pages.len(),
            });
        }

        let rotation = Rotation::from_seed(view.rotation_seed());
        let rabitq = RabitqQuery::new(&query, &rotation)?;
        let mut list_queries = HashMap::with_capacity(lists.len());
        for &list in &lists {
            let centroid = RotatedCentroid::new(&rotation, &view.centroids()[list as usize])?;
            list_queries.insert(list, ListQuery::new(&rabitq, &centroid)?);
        }
        outcome.lists_probed = lists.len();

        let backlog_keys = backlog
            .iter()
            .map(|candidate| candidate.row().memory())
            .collect();
        let mut scorer = ChunkScorer::new(k, list_queries, &backlog_keys);
        let mut open_time = Duration::ZERO;
        for (read, page) in reads.into_iter().zip(pages) {
            let pointer = read.pointer;
            let entry = entry(&view, pointer);
            let load = budget.begin_chunk_load();
            let started = Instant::now();
            match open_chunk(keys, pointer, entry, page)? {
                ChunkOpen::Erased => outcome.chunks_erased += 1,
                ChunkOpen::Codes(chunk) => {
                    let elapsed = started.elapsed();
                    open_time += elapsed;
                    outcome.chunks_opened += 1;
                    check_chunk_rows(pointer, entry, &chunk)?;
                    let chunk = load.admit(
                        ChunkKey::new(view.identity(), pointer, entry.domain()),
                        chunk,
                        elapsed,
                    );
                    check_chunk_rows(pointer, entry, &chunk)?;
                    scorer.score_chunk(entry, &chunk)?;
                }
            }
        }
        for (pointer, chunk) in cached {
            let entry = entry(&view, pointer);
            match keys.state(entry.domain()) {
                SubjectKeyState::Erased => outcome.chunks_erased += 1,
                SubjectKeyState::Live => {
                    check_chunk_rows(pointer, entry, &chunk)?;
                    scorer.score_chunk(entry, &chunk)?;
                }
                SubjectKeyState::Unknown => {
                    return Err(IndexCorrupt {
                        segment: pointer.segment(),
                        offset: pointer.offset(),
                        cause: CorruptCause::UnknownKeyState,
                    }
                    .into());
                }
            }
        }

        outcome.codes_scored = scorer.codes;
        outcome.samples.seal_open = time_per_unit(open_time, outcome.chunks_opened);
        outcome.samples.code_score = time_per_unit(scorer.elapsed, scorer.codes);
        outcome.tail_codes_scored = tails.score(
            &view,
            &rotation,
            &rabitq,
            &lists,
            |domain| {
                matches!(domain, KeyDomain::Space) || keys.state(domain) != SubjectKeyState::Erased
            },
            |bounds, memory| scorer.candidates.push(bounds, memory),
        )?;
        ListsRead::locate(
            query,
            k,
            share,
            outcome,
            scorer.candidates.rerank.finish(),
            backlog,
            rows,
        )
        .map(ListStep::ListsRead)
    }
}

fn entry(view: &DiskIvfView, pointer: ChunkPointer) -> &ChunkEntry {
    view.chunk(pointer)
        .expect("probe pointers come from the view's directory")
}

fn check_chunk_rows(
    pointer: ChunkPointer,
    entry: &ChunkEntry,
    chunk: &DecodedChunk,
) -> Result<(), ProbeError> {
    let expected = entry.codes() as usize;
    let actual = chunk.rows();
    if expected != actual {
        return Err(ProbeError::ChunkRows {
            pointer,
            expected,
            actual,
        });
    }
    Ok(())
}

struct ChunkScorer<'q> {
    queries: HashMap<u32, ListQuery<'q>>,
    block: [DistanceBounds; BLOCK_CODES],
    candidates: IndexCandidates<'q>,
    codes: usize,
    elapsed: Duration,
}

struct IndexCandidates<'a> {
    backlog_keys: &'a HashSet<MemoryId>,
    rerank: RerankSet<MemoryId>,
}

impl IndexCandidates<'_> {
    fn push(&mut self, bounds: DistanceBounds, memory: MemoryId) {
        // A row represented by its exact backlog distance contributes no index bound.
        if !self.backlog_keys.contains(&memory) {
            self.rerank.push(bounds, memory);
        }
    }
}

impl<'q> ChunkScorer<'q> {
    fn new(
        k: NonZeroUsize,
        queries: HashMap<u32, ListQuery<'q>>,
        backlog_keys: &'q HashSet<MemoryId>,
    ) -> Self {
        let zero = DistanceBounds {
            estimate: 0.0,
            lower: 0.0,
            upper: 0.0,
        };
        Self {
            queries,
            block: [zero; BLOCK_CODES],
            candidates: IndexCandidates {
                backlog_keys,
                rerank: RerankSet::new(k),
            },
            codes: 0,
            elapsed: Duration::ZERO,
        }
    }

    fn score_chunk(&mut self, entry: &ChunkEntry, chunk: &DecodedChunk) -> Result<(), RabitqError> {
        let started = Instant::now();
        match entry.level() {
            ChunkLevel::L1 { list } => self.score_range(chunk, *list, 0..chunk.rows())?,
            ChunkLevel::L0(ranges) => {
                for range in ranges {
                    let first = range.first_code as usize;
                    self.score_range(chunk, range.list, first..first + range.codes as usize)?;
                }
            }
        }
        self.elapsed += started.elapsed();
        Ok(())
    }

    fn score_range(
        &mut self,
        chunk: &DecodedChunk,
        list: u32,
        range: Range<usize>,
    ) -> Result<(), RabitqError> {
        let Some(query) = self.queries.get(&list) else {
            return Ok(());
        };
        if range.is_empty() {
            return Ok(());
        }
        let first_block = range.start / BLOCK_CODES;
        let blocks = range.end.div_ceil(BLOCK_CODES) - first_block;
        for (block, first) in chunk.blocks().skip(first_block).take(blocks) {
            query.score_block_from_columns(block, &chunk.block_factors(first), &mut self.block)?;
            // A packed block may straddle lists. Only the range's slots belong to this query.
            let start = range.start.max(first);
            let end = range.end.min(first + block.live());
            for row in start..end {
                self.candidates
                    .push(self.block[row - first], memory_key(chunk, row));
            }
        }
        self.codes += range.len();
        Ok(())
    }
}

/// Chunk ids are the 16-byte big-endian keys used by the memory vector pointer table.
fn memory_key(chunk: &DecodedChunk, row: usize) -> MemoryId {
    MemoryId::from_be_bytes(*chunk.key(row))
}

impl ListsRead {
    fn locate(
        query: Box<[f32; VECTOR_DIM]>,
        k: NonZeroUsize,
        share: Duration,
        mut outcome: ProbeOutcome,
        rerank: Vec<(MemoryId, DistanceBounds)>,
        backlog: Vec<BacklogCandidate>,
        rows: &dyn RerankRows,
    ) -> Result<Self, ProbeError> {
        let mut candidates = Vec::with_capacity(rerank.len());
        let mut located = Vec::with_capacity(rerank.len());
        let mut seen = HashSet::with_capacity(rerank.len());
        for (memory, bounds) in rerank {
            if !seen.insert(memory) {
                continue;
            }
            let Some(read) = rows
                .locate(memory)
                .map_err(|source| ProbeError::Row { memory, source })?
            else {
                outcome.rows_missing += 1;
                continue;
            };
            if read.memory() != memory {
                return Err(ProbeError::Row {
                    memory,
                    source: RowRefused::IdMismatch {
                        expected: memory,
                        found: read.memory(),
                    },
                });
            }
            located.push((read, candidates.len()));
            candidates.push(RowCandidate {
                memory,
                read_index: 0,
                estimate: bounds.estimate,
                remaining_lower: tail_lower(bounds),
            });
        }
        outcome.rows_located = located.len();

        let mut remaining_lower = f32::INFINITY;
        for candidate in candidates.iter_mut().rev() {
            // Wider intervals can reorder lower bounds. A stop must cover the entire suffix.
            remaining_lower = remaining_lower.min(candidate.remaining_lower);
            candidate.remaining_lower = remaining_lower;
        }

        let mut record_keys: Vec<_> = candidates
            .iter()
            .map(|candidate| candidate.memory)
            .chain(backlog.iter().map(|candidate| candidate.row().memory()))
            .collect();
        record_keys.sort_unstable();
        located.sort_unstable_by_key(|(read, _)| {
            (
                read.pointer().segment,
                read.record().offset(),
                read.memory(),
            )
        });
        let row_reads = located
            .into_iter()
            .enumerate()
            .map(|(index, (read, candidate))| {
                candidates[candidate].read_index = index;
                read
            })
            .collect();
        Ok(Self {
            query,
            k,
            share,
            row_reads,
            record_keys: record_keys.into(),
            candidates,
            backlog,
            outcome,
        })
    }

    /// Every located row in (segment, offset) order; [`Self::rerank`] reads them in batches.
    pub fn row_reads(&self) -> &[RowRead] {
        &self.row_reads
    }

    /// Index and backlog keys in ascending order, shared with the concurrent snapshot re-read.
    pub fn record_keys(&self) -> Arc<[MemoryId]> {
        Arc::clone(&self.record_keys)
    }

    /// Start the exact rerank. Each batch reads at most `batch_bytes` of rows, and at least
    /// one row.
    pub fn rerank(self, batch_bytes: NonZeroUsize) -> Reranking {
        let batch_rows =
            NonZeroUsize::new(batch_bytes.get() / ROW_READ_BYTES).unwrap_or(NonZeroUsize::MIN);
        let mut reranking = Reranking {
            query: self.query,
            k: self.k,
            share: self.share,
            located: self.row_reads,
            record_keys: self.record_keys,
            candidates: self.candidates,
            backlog: self.backlog,
            outcome: self.outcome,
            batch_rows,
            next: 0,
            batch: Vec::new(),
            batch_reads: Vec::new(),
            admitted: None,
            nearest: BinaryHeap::new(),
            similarities: HashMap::new(),
            row_time: Duration::ZERO,
            scored: false,
        };
        reranking.next_batch();
        reranking
    }
}

impl Reranking {
    /// Index and backlog keys in ascending order, shared with the concurrent snapshot re-read.
    pub fn record_keys(&self) -> Arc<[MemoryId]> {
        Arc::clone(&self.record_keys)
    }

    /// The batch's rows in (segment, offset) order; each row's head and record extents are
    /// read in the same batch. Empty when no row is left to read.
    pub fn row_reads(&self) -> &[RowRead] {
        &self.batch_reads
    }

    /// Take the snapshot's verdict: the record keys it admits, ascending, and how long the
    /// re-read took. Scoring a batch within the share requires it.
    pub fn admit(
        &mut self,
        admitted: Vec<MemoryId>,
        records_elapsed: Option<Duration>,
    ) -> Result<(), ProbeError> {
        if !admitted.is_sorted_by(|left, right| left < right)
            || !admitted
                .iter()
                .all(|key| self.record_keys.binary_search(key).is_ok())
        {
            return Err(ProbeError::RecordVerdict);
        }
        self.outcome.samples.record_row =
            records_elapsed.and_then(|elapsed| time_per_unit(elapsed, self.record_keys.len()));
        self.admitted = Some(admitted);
        Ok(())
    }

    /// Score the batch read as `pages`, one per row of [`Self::row_reads`], in ε₀ lower-bound
    /// order. On share expiry the round ends: with the rows scored so far, or, before any batch
    /// was scored, with index estimates and exact backlog distances for the caller to admit.
    pub fn read_rows(
        mut self,
        pages: &[&[u8]],
        rows: &dyn RerankRows,
        timing: RoundTiming,
    ) -> Result<RerankStep, ProbeError> {
        let expired = timing.lane_elapsed >= self.share;
        self.outcome.rows_reranked += pages.len();
        self.outcome.row_bytes_read += bytes_read(pages);
        self.outcome.record_round(1, timing);
        if expired {
            return Ok(RerankStep::Read(Box::new(self.finish_expired())));
        }
        if pages.len() != self.batch_reads.len() {
            return Err(ProbeError::RowReadCount {
                expected: self.batch_reads.len(),
                actual: pages.len(),
            });
        }
        let admitted = self.admitted.take().ok_or(ProbeError::RecordVerdict)?;
        if !self.scored {
            self.scored = true;
            for candidate in std::mem::take(&mut self.backlog) {
                let memory = candidate.row().memory();
                if admitted.binary_search(&memory).is_ok() {
                    self.similarities.insert(memory, candidate.similarity());
                    keep_best(
                        &mut self.nearest,
                        self.k,
                        memory,
                        candidate.squared_distance(),
                    );
                }
            }
        }
        self.row_time = self.row_time.saturating_add(timing.io_wait);
        let batch = std::mem::take(&mut self.batch);
        let mut vector = [0.0; VECTOR_DIM];
        for &(index, page) in &batch {
            let candidate = &self.candidates[index];
            if self.ends_before(candidate) {
                self.next = self.candidates.len();
                break;
            }
            if admitted.binary_search(&candidate.memory).is_err() {
                continue;
            }
            let started = Instant::now();
            rows.open(&self.batch_reads[page], pages[page], &mut vector)
                .map_err(|source| ProbeError::Row {
                    memory: candidate.memory,
                    source,
                })?;
            let distance = squared_distance(&self.query, &vector);
            self.similarities.insert(
                candidate.memory,
                crate::vsa::cosine(&self.query[..], &vector[..]),
            );
            self.row_time = self.row_time.saturating_add(started.elapsed());
            self.outcome.rows_opened += 1;
            keep_best(&mut self.nearest, self.k, candidate.memory, distance);
        }
        self.batch = batch;
        self.admitted = Some(admitted);
        self.next_batch();
        if !self.batch.is_empty() {
            return Ok(RerankStep::Batch(Box::new(self)));
        }
        self.outcome.samples.row_random = time_per_unit(self.row_time, self.outcome.rows_opened);
        self.outcome.round_two_finished = true;
        Ok(RerankStep::Read(Box::new(RowsRead {
            nearest: self.nearest,
            similarities: self.similarities,
            exact: true,
            outcome: self.outcome,
        })))
    }

    /// Whether `candidate` and every candidate after it lie past the `k` nearest scored rows.
    fn ends_before(&self, candidate: &RowCandidate) -> bool {
        // Wider intervals can reorder lower bounds; each candidate's bound covers its suffix.
        self.nearest.len() == self.k.get()
            && candidate.remaining_lower > self.nearest.peek().expect("heap holds k rows").distance
    }

    /// Gather the next batch: up to `batch_rows` admitted candidates in lower-bound order,
    /// none once the rerank ends, read in (segment, offset) order.
    fn next_batch(&mut self) {
        self.batch.clear();
        self.batch_reads.clear();
        while self.batch.len() < self.batch_rows.get() && self.next < self.candidates.len() {
            let index = self.next;
            let candidate = &self.candidates[index];
            if self.ends_before(candidate) {
                self.next = self.candidates.len();
                break;
            }
            self.next += 1;
            let refused = self
                .admitted
                .as_ref()
                .is_some_and(|admitted| admitted.binary_search(&candidate.memory).is_err());
            if !refused {
                self.batch.push((index, 0));
            }
        }
        let mut order: Vec<usize> = (0..self.batch.len()).collect();
        order.sort_unstable_by_key(|&slot| self.candidates[self.batch[slot].0].read_index);
        for (page, slot) in order.into_iter().enumerate() {
            let (index, _) = self.batch[slot];
            self.batch[slot].1 = page;
            self.batch_reads
                .push(self.located[self.candidates[index].read_index]);
        }
    }

    /// The round ended by the share: the rows scored so far, or the estimates before any were.
    fn finish_expired(self) -> RowsRead {
        if self.scored {
            return RowsRead {
                nearest: self.nearest,
                similarities: self.similarities,
                exact: true,
                outcome: self.outcome,
            };
        }
        let mut nearest = BinaryHeap::new();
        for candidate in self.candidates {
            keep_best(&mut nearest, self.k, candidate.memory, candidate.estimate);
        }
        for candidate in self.backlog {
            keep_best(
                &mut nearest,
                self.k,
                candidate.row().memory(),
                candidate.squared_distance(),
            );
        }
        RowsRead {
            nearest,
            similarities: HashMap::new(),
            exact: false,
            outcome: self.outcome,
        }
    }
}

fn tail_lower(bounds: DistanceBounds) -> f32 {
    (bounds.estimate - (bounds.estimate - bounds.lower) * (BOUND_EPSILON_TAIL / BOUND_EPSILON0))
        .max(0.0)
}

impl RowsRead {
    pub fn finish(self) -> Done {
        let ranked: Vec<(MemoryId, f32)> = self
            .nearest
            .into_sorted_vec()
            .into_iter()
            .map(|rank| (rank.key, rank.distance))
            .collect();
        let (candidates, similarities) = if self.exact {
            // Only the kept candidates carry a similarity.
            let kept = ranked
                .iter()
                .filter_map(|&(memory, _)| {
                    self.similarities
                        .get(&memory)
                        .map(|&similarity| (memory, similarity))
                })
                .collect();
            (ProbeCandidates::Exact(ranked), ExactSimilarities(kept))
        } else {
            (
                ProbeCandidates::EstimatedNeedsSnapshotCheck(ranked),
                ExactSimilarities::default(),
            )
        };
        Done {
            candidates,
            similarities,
            outcome: self.outcome,
        }
    }
}

#[derive(Debug)]
struct Ranked<K> {
    distance: f32,
    key: K,
}

impl<K: Ord> Ord for Ranked<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.key.cmp(&other.key))
    }
}

impl<K: Ord> PartialOrd for Ranked<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord> PartialEq for Ranked<K> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl<K: Ord> Eq for Ranked<K> {}

fn keep_best<K: Ord>(heap: &mut BinaryHeap<Ranked<K>>, k: NonZeroUsize, key: K, distance: f32) {
    let candidate = Ranked { distance, key };
    if heap.len() < k.get() {
        heap.push(candidate);
        return;
    }
    let mut worst = heap.peek_mut().expect("a full heap holds k candidates");
    if candidate < *worst {
        *worst = candidate;
    }
}

fn bytes_read(pages: &[&[u8]]) -> u64 {
    pages.iter().map(|page| page.len() as u64).sum()
}

fn time_per_unit(elapsed: Duration, count: usize) -> Option<Duration> {
    let nanos = elapsed.as_nanos().checked_div(count as u128)?;
    Some(Duration::from_nanos(
        u64::try_from(nanos).unwrap_or(u64::MAX),
    ))
}

fn picoseconds_per_byte(elapsed: Duration, bytes: u64) -> Option<u64> {
    let picoseconds = (elapsed.as_nanos() * PICOS_PER_NANO).checked_div(u128::from(bytes))?;
    Some(u64::try_from(picoseconds).unwrap_or(u64::MAX))
}

impl ProbeOutcome {
    fn record_round(&mut self, index: usize, timing: RoundTiming) {
        self.io_wait = self.io_wait.saturating_add(timing.io_wait);
        self.hop = self.hop.saturating_add(timing.hop.unwrap_or_default());
        if timing.hop.is_some() {
            self.samples.io_round[index] = timing.hop;
        }
    }
}

impl ProbeOutcome {
    pub const fn planned_lists(&self) -> usize {
        self.planned_lists
    }

    pub const fn lists_probed(&self) -> usize {
        self.lists_probed
    }

    pub const fn chunks_read(&self) -> usize {
        self.chunks_read
    }

    pub const fn chunks_from_cache(&self) -> usize {
        self.chunks_from_cache
    }

    pub const fn chunk_cache_misses(&self) -> usize {
        self.chunk_cache_misses
    }

    pub const fn chunks_opened(&self) -> usize {
        self.chunks_opened
    }

    pub const fn chunks_erased(&self) -> usize {
        self.chunks_erased
    }

    /// Codes scored from published L1 and L0 chunks.
    pub const fn codes_scored(&self) -> usize {
        self.codes_scored
    }

    pub const fn tail_codes_scored(&self) -> usize {
        self.tail_codes_scored
    }

    pub const fn backlog_rows_scanned(&self) -> usize {
        self.backlog_rows_scanned
    }

    pub const fn backlog(&self) -> BacklogOutcome {
        self.backlog
    }

    pub const fn rows_located(&self) -> usize {
        self.rows_located
    }

    pub const fn rows_missing(&self) -> usize {
        self.rows_missing
    }

    pub const fn rows_reranked(&self) -> usize {
        self.rows_reranked
    }

    pub const fn rows_opened(&self) -> usize {
        self.rows_opened
    }

    pub const fn chunk_bytes_read(&self) -> u64 {
        self.chunk_bytes_read
    }

    pub const fn row_bytes_read(&self) -> u64 {
        self.row_bytes_read
    }

    pub const fn io_wait(&self) -> Duration {
        self.io_wait
    }

    pub const fn hop(&self) -> Duration {
        self.hop
    }

    pub const fn complete(&self) -> bool {
        self.round_two_finished && matches!(self.backlog, BacklogOutcome::Complete)
    }

    pub const fn samples(&self) -> &ProbeSamples {
        &self.samples
    }
}

impl ProbeSamples {
    /// These samples with one rerank row read measured at `row`: the random read of a row's
    /// frame head and record and its exact score.
    #[must_use]
    pub const fn with_row_random(self, row: Duration) -> Self {
        Self {
            row_random: Some(row),
            ..self
        }
    }

    pub const fn io_round(&self) -> [Option<Duration>; 2] {
        self.io_round
    }

    pub const fn chunk_byte_cached(&self) -> Option<u64> {
        self.chunk_byte_cached
    }

    pub const fn chunk_byte_cold(&self) -> Option<u64> {
        self.chunk_byte_cold
    }

    pub const fn seal_open(&self) -> Option<Duration> {
        self.seal_open
    }

    pub const fn code_score(&self) -> Option<Duration> {
        self.code_score
    }

    pub const fn row_random(&self) -> Option<Duration> {
        self.row_random
    }

    pub const fn record_row(&self) -> Option<Duration> {
        self.record_row
    }
}

#[cfg(test)]
#[path = "ivf_probe_tests.rs"]
mod tests;
