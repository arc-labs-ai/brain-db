//! Disk IVF rerank depth: the rows one probe reranks, its latency and its peak heap when the
//! probe keeps a page (`k` = 10) and when it keeps the vector lane's candidate depth
//! (`k` = 65,536), over 100k and 1M rows of `VECTOR_DIM` floats in ⌈4·√N⌉ lists.
//!
//! Each query runs the probe's CPU stages in the probe's order: the nearest `nprobe`
//! centroids, one rotated centroid and list query per probed list, fast-scan scoring into a
//! [`RerankSet`] of `k`, and the exact rerank in lower-bound order that stops once no
//! remaining tail lower bound can enter the `k` nearest. The rerank reads its row pages either
//! all at once or in batches of one resident space's record page cache. A row page is the
//! sealed row's frame head and record; filling it stands in for the read, and no AEAD open is
//! timed.
//!
//! Besides criterion's timing, the bench prints one line per configuration with p50 and
//! p99 latency over repeated queries, the rows reranked and opened, the row bytes read,
//! and the peak heap one query allocates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BinaryHeap;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use brain_core::bounds::{resolve, Overrides, Probe, SlotStoreBounds};
use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk};
use brain_index::ivf::squared_distance;
use brain_index::rabitq::BOUND_EPSILON0;
use brain_index::{
    CodeBits, DistanceBounds, ListQuery, RabitqEncoder, RabitqQuery, RerankSet, RotatedCentroid,
    Rotation, BLOCK_CODES, VECTOR_DIM,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

/// Allocated bytes now and at their peak since the last reset.
struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to the system allocator; the counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grow(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(pointer, layout, size) };
        if !moved.is_null() {
            CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
            grow(size);
        }
        moved
    }
}

fn grow(size: usize) {
    let now = CURRENT.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The disk IVF code width.
const CODE_BITS: u8 = 1;
/// One row read: the 80-byte frame head and the sealed record (id, vector, GCM tag).
const ROW_READ_BYTES: usize = 80 + 16 + VECTOR_DIM * 4 + 16;
/// The probe's two-sided 0.1% tail quantile for its stop bound.
const BOUND_EPSILON_TAIL: f32 = 3.2905;
/// Distinct queries per space; each repeats [`REPEATS`] times for the percentiles.
const QUERIES: usize = 8;
const REPEATS: usize = 8;
/// Shared noise vectors that offset each row from its list's centroid.
const NOISE_POOL: usize = 4096;
/// The page a recall asks for and the vector lane's candidate depth.
const PAGE: usize = 10;
const LANE_CANDIDATES: usize = 65_536;

struct Space {
    rows: usize,
    rotation: Rotation,
    centroids: Vec<[f32; VECTOR_DIM]>,
    noise: Vec<[f32; VECTOR_DIM]>,
    list_rows: usize,
    /// One decoded chunk per materialised list; `None` for lists no query probes.
    chunks: Vec<Option<DecodedChunk>>,
    queries: Vec<[f32; VECTOR_DIM]>,
}

fn sample(random: &mut blake3::OutputReader, scale: f32) -> [f32; VECTOR_DIM] {
    let mut bytes = [0; VECTOR_DIM];
    random.fill(&mut bytes);
    bytes.map(|byte| (f32::from(byte) / f32::from(u8::MAX) - 0.5) * scale)
}

impl Space {
    fn new(rows: usize, max_probe: usize) -> Self {
        let lists = (4.0 * (rows as f64).sqrt()).ceil() as usize;
        let mut seed = blake3::Hasher::new();
        seed.update(&(rows as u64).to_le_bytes());
        let mut random = seed.finalize_xof();
        let centroids: Vec<_> = (0..lists).map(|_| sample(&mut random, 1.0)).collect();
        let noise: Vec<_> = (0..NOISE_POOL).map(|_| sample(&mut random, 1.0)).collect();
        let queries: Vec<_> = (0..QUERIES)
            .map(|query| {
                let offset = sample(&mut random, 1.0);
                let home = &centroids[(query * 7919) % lists];
                std::array::from_fn(|lane| home[lane] + offset[lane])
            })
            .collect();
        let mut space = Self {
            rows,
            rotation: Rotation::from_seed(rows as u64),
            centroids,
            noise,
            list_rows: rows.div_ceil(lists),
            chunks: (0..lists).map(|_| None).collect(),
            queries,
        };
        let encoder = RabitqEncoder::new(space.rotation.clone(), CodeBits::new(CODE_BITS).unwrap());
        for query in space.queries.clone() {
            for list in space.nearest(&query, max_probe) {
                if space.chunks[list].is_none() {
                    space.chunks[list] = Some(space.encode(list, &encoder));
                }
            }
        }
        space
    }

    fn lists(&self) -> usize {
        self.centroids.len()
    }

    fn row(&self, list: usize, index: usize) -> [f32; VECTOR_DIM] {
        let noise = &self.noise[(list * 7919 + index * 104_729) % NOISE_POOL];
        let centroid = &self.centroids[list];
        std::array::from_fn(|lane| centroid[lane] + noise[lane])
    }

    fn encode(&self, list: usize, encoder: &RabitqEncoder) -> DecodedChunk {
        let centroid = RotatedCentroid::new(&self.rotation, &self.centroids[list]).unwrap();
        let rows: Vec<_> = (0..self.list_rows)
            .map(|index| ChunkRow {
                key: key(list, index).to_be_bytes(),
                code: encoder.encode(&self.row(list, index), &centroid).unwrap(),
            })
            .collect();
        let bits = CodeBits::new(CODE_BITS).unwrap();
        DecodedChunk::from_plaintext(chunk::encode(bits, &rows).unwrap()).unwrap()
    }

    fn nearest(&self, query: &[f32; VECTOR_DIM], probe: usize) -> Vec<usize> {
        let mut ranked: Vec<(f32, usize)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(list, centroid)| (squared_distance(query, centroid), list))
            .collect();
        let probe = probe.min(ranked.len());
        ranked.select_nth_unstable_by(probe - 1, |a, b| a.0.total_cmp(&b.0));
        let mut lists: Vec<_> = ranked[..probe].iter().map(|&(_, list)| list).collect();
        lists.sort_unstable();
        lists
    }
}

fn key(list: usize, index: usize) -> u128 {
    ((list as u128) << 32) | index as u128
}

fn unkey(key: u128) -> (usize, usize) {
    ((key >> 32) as usize, (key & u128::from(u32::MAX)) as usize)
}

/// How the exact rerank reads rows: every page at once, or in batches of a fixed row count.
#[derive(Clone, Copy)]
enum Round {
    Whole,
    Batched(NonZeroUsize),
}

impl Round {
    fn name(self) -> String {
        match self {
            Self::Whole => "whole".to_owned(),
            Self::Batched(rows) => format!("batch{rows}"),
        }
    }
}

/// What one probe did.
#[derive(Clone, Copy, Default)]
struct Probed {
    codes: usize,
    reranked: usize,
    opened: usize,
    row_bytes: usize,
}

fn tail_lower(bounds: DistanceBounds) -> f32 {
    (bounds.estimate - (bounds.estimate - bounds.lower) * (BOUND_EPSILON_TAIL / BOUND_EPSILON0))
        .max(0.0)
}

struct Ranked(f32, u128);

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

fn probe(
    space: &Space,
    query: &[f32; VECTOR_DIM],
    probe: usize,
    k: NonZeroUsize,
    round: Round,
) -> Probed {
    let lists = space.nearest(query, probe);
    let rabitq = RabitqQuery::new(query, &space.rotation).unwrap();
    let mut rerank = RerankSet::new(k);
    let mut out = [DistanceBounds {
        estimate: 0.0,
        lower: 0.0,
        upper: 0.0,
    }; BLOCK_CODES];
    let mut probed = Probed::default();
    for &list in &lists {
        let centroid = RotatedCentroid::new(&space.rotation, &space.centroids[list]).unwrap();
        let list_query = ListQuery::new(&rabitq, &centroid).unwrap();
        let chunk = space.chunks[list]
            .as_ref()
            .expect("probed lists are materialised");
        for (block, first) in chunk.blocks() {
            list_query
                .score_block_from_columns(block, &chunk.block_factors(first), &mut out)
                .unwrap();
            for (slot, &bounds) in out.iter().enumerate().take(block.live()) {
                rerank.push(bounds, u128::from_be_bytes(*chunk.key(first + slot)));
            }
        }
        probed.codes += chunk.rows();
    }
    let candidates = rerank.finish();
    let mut remaining = vec![f32::INFINITY; candidates.len()];
    let mut lowest = f32::INFINITY;
    for (index, (_, bounds)) in candidates.iter().enumerate().rev() {
        lowest = lowest.min(tail_lower(*bounds));
        remaining[index] = lowest;
    }
    // A whole round reads every candidate's page before the rerank opens any; a batched
    // round reads and scores `batch` rows at a time and reads no batch past the stop.
    let batch = match round {
        Round::Whole => candidates.len().max(1),
        Round::Batched(rows) => rows.get(),
    };
    let mut pages: Vec<u8> = Vec::new();
    let mut nearest = BinaryHeap::with_capacity(k.get().min(candidates.len()));
    let mut vector = [0.0_f32; VECTOR_DIM];
    let full_past = |nearest: &BinaryHeap<Ranked>, lower: f32| {
        nearest.len() == k.get() && lower > nearest.peek().map_or(f32::INFINITY, |r| r.0)
    };
    'batches: for (keys, lowers) in candidates.chunks(batch).zip(remaining.chunks(batch)) {
        if full_past(&nearest, lowers[0]) {
            break;
        }
        pages.clear();
        pages.resize(keys.len() * ROW_READ_BYTES, 0);
        for (page, (key, _)) in pages
            .as_chunks_mut::<ROW_READ_BYTES>()
            .0
            .iter_mut()
            .zip(keys)
        {
            let (list, index) = unkey(*key);
            let row = space.row(list, index);
            for (bytes, value) in page[96..96 + VECTOR_DIM * 4]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(row)
            {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
        }
        probed.reranked += keys.len();
        probed.row_bytes += pages.len();
        for ((page, (key, _)), &lower) in pages
            .as_chunks::<ROW_READ_BYTES>()
            .0
            .iter()
            .zip(keys)
            .zip(lowers)
        {
            if full_past(&nearest, lower) {
                break 'batches;
            }
            for (value, bytes) in vector
                .iter_mut()
                .zip(page[96..96 + VECTOR_DIM * 4].as_chunks::<4>().0)
            {
                *value = f32::from_le_bytes(*bytes);
            }
            let distance = squared_distance(query, &vector);
            probed.opened += 1;
            if nearest.len() < k.get() {
                nearest.push(Ranked(distance, *key));
            } else if let Some(mut worst) = nearest.peek_mut() {
                if distance < worst.0 {
                    *worst = Ranked(distance, *key);
                }
            }
        }
    }
    black_box(nearest.into_sorted_vec());
    probed
}

fn percentile(sorted: &[Duration], fraction: f64) -> Duration {
    let index = ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len()) - 1;
    sorted[index]
}

fn summarise(space: &Space, nprobe: usize, k: NonZeroUsize, round: Round) {
    let mut times = Vec::with_capacity(QUERIES * REPEATS);
    let mut peaks = Vec::with_capacity(QUERIES * REPEATS);
    let mut totals = Probed::default();
    for _ in 0..REPEATS {
        for query in &space.queries {
            let base = CURRENT.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let started = Instant::now();
            let probed = probe(space, query, nprobe, k, round);
            times.push(started.elapsed());
            peaks.push(PEAK.load(Ordering::Relaxed) - base);
            totals.codes += probed.codes;
            totals.reranked += probed.reranked;
            totals.opened += probed.opened;
            totals.row_bytes += probed.row_bytes;
        }
    }
    times.sort_unstable();
    peaks.sort_unstable();
    let runs = times.len();
    eprintln!(
        "ivf_rerank_depth rows={} lists={} nprobe={nprobe} k={k} round={} codes={} reranked={} opened={} row_bytes={} p50_us={} p99_us={} peak_heap_p99_bytes={}",
        space.rows,
        space.lists(),
        round.name(),
        totals.codes / runs,
        totals.reranked / runs,
        totals.opened / runs,
        totals.row_bytes / runs,
        percentile(&times, 0.5).as_micros(),
        percentile(&times, 0.99).as_micros(),
        peaks[((runs as f64 * 0.99).ceil() as usize).clamp(1, runs) - 1],
    );
}

/// The rows one batched round reads: the record page cache of one resident space on the
/// machine benchmarks resolve against.
fn batch_rows() -> NonZeroUsize {
    let machine = resolve(&Probe::unconfigured(), &Overrides::default());
    let bytes = SlotStoreBounds::for_machine(&machine).page_cache_bytes();
    NonZeroUsize::new(bytes.get() / ROW_READ_BYTES).unwrap_or(NonZeroUsize::MIN)
}

fn depth(c: &mut Criterion) {
    const PROBES: [usize; 2] = [32, 128];
    let mut group = c.benchmark_group("ivf_rerank_depth");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    let rounds = [Round::Whole, Round::Batched(batch_rows())];
    for rows in [100_000, 1_000_000] {
        let space = Space::new(rows, PROBES[PROBES.len() - 1]);
        for nprobe in PROBES {
            for k in [PAGE, LANE_CANDIDATES] {
                let k = NonZeroUsize::new(k).unwrap();
                for round in rounds {
                    summarise(&space, nprobe, k, round);
                    let id = format!("rows{rows}_nprobe{nprobe}_k{k}_{}", round.name());
                    group.bench_function(BenchmarkId::from_parameter(id), |b| {
                        b.iter(|| {
                            for query in &space.queries {
                                black_box(probe(&space, query, nprobe, k, round));
                            }
                        });
                    });
                }
            }
        }
    }
    group.finish();
}

criterion_group!(benches, depth);
criterion_main!(benches);
