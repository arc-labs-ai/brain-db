//! Compare three plaintext vector scans without an engine or store.
//!
//! `per_row_owned` visits shuffled, separately allocated row buffers, copies
//! each into an owned buffer, decodes an array, and computes its cosine.
//! `frame_decode` materialises arrays from contiguous frame bodies before
//! scoring. `frame_score` scores those same bodies in place without building
//! per-row arrays. All fixture construction and shuffling are outside timing.
//!
//! The per-row arm cannot model the two random point gets and the AEAD open
//! per candidate. The real lane is strictly slower than this model, so the
//! real gap is larger than the bench shows. Frame arms consume plaintext;
//! frame reads and AEAD opens are outside this measurement too.

use brain_core::VECTOR_DIM;
use brain_storage::frames::{decode_body, encode_body, score_body, FrameError, FRAME_MAX_ROWS};
use criterion::{
    black_box, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion, Throughput,
};

struct Xorshift64(u64);

impl Xorshift64 {
    fn new() -> Self {
        Self(0x4d59_5df4_d0f3_3173)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn normalised_vector(&mut self) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0_f32; VECTOR_DIM];
        for lane in &mut vector {
            *lane = ((self.next() >> 40) as f32 + 0.5) / 8_388_608.0 - 1.0;
        }
        let norm = vector
            .iter()
            .map(|&lane| f64::from(lane) * f64::from(lane))
            .sum::<f64>()
            .sqrt();
        for lane in &mut vector {
            *lane = (f64::from(*lane) / norm) as f32;
        }
        vector
    }

    fn shuffle(&mut self, rows: &mut [Vec<u8>]) {
        for upper in (1..rows.len()).rev() {
            let bound = upper.saturating_add(1) as u64;
            let selected = (self.next() % bound) as usize;
            rows.swap(upper, selected);
        }
    }
}

struct Fixtures {
    query: [f32; VECTOR_DIM],
    owned_rows: Vec<Vec<u8>>,
    frames: Vec<Vec<u8>>,
}

impl Fixtures {
    fn new(row_count: usize) -> Result<Self, FrameError> {
        let mut random = Xorshift64::new();
        let query = random.normalised_vector();
        let rows: Vec<_> = (0_u128..)
            .take(row_count)
            .map(|row_id| (row_id, random.normalised_vector()))
            .collect();
        let frames = rows
            .chunks(FRAME_MAX_ROWS)
            .map(encode_body)
            .collect::<Result<Vec<_>, _>>()?;
        let mut owned_rows: Vec<Vec<u8>> = rows
            .iter()
            .map(|(_, vector)| vector.iter().flat_map(|lane| lane.to_le_bytes()).collect())
            .collect();
        random.shuffle(&mut owned_rows);
        Ok(Self {
            query,
            owned_rows,
            frames,
        })
    }
}

#[must_use]
fn dot(vector: &[f32; VECTOR_DIM], query: &[f32; VECTOR_DIM]) -> f32 {
    vector.iter().zip(query).map(|(lane, q)| lane * q).sum()
}

#[must_use]
fn per_row_owned(rows: &[Vec<u8>], query: &[f32; VECTOR_DIM]) -> f32 {
    let mut total = 0.0;
    for row in rows {
        // Each candidate owns its resolved bytes before decoding its vector.
        let owned_bytes = black_box(row.clone());
        let mut vector = [0.0_f32; VECTOR_DIM];
        #[allow(
            clippy::chunks_exact_to_as_chunks,
            reason = "this arm models the incumbent lane's byte-at-a-time \
                      decode; a wider chunking would measure a different \
                      thing than the code it stands in for"
        )]
        for (bytes, lane) in owned_bytes.chunks_exact(4).zip(vector.iter_mut()) {
            *lane = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        total += dot(&vector, query);
    }
    total
}

fn frame_decode(frames: &[Vec<u8>], query: &[f32; VECTOR_DIM]) -> Result<f32, FrameError> {
    let mut total = 0.0;
    for body in frames {
        for (_, vector) in decode_body(body)? {
            total += dot(&vector, query);
        }
    }
    Ok(total)
}

fn frame_score(frames: &[Vec<u8>], query: &[f32; VECTOR_DIM]) -> Result<f32, FrameError> {
    let mut total = 0.0;
    for body in frames {
        for (_, score) in score_body(body, query)? {
            total += score;
        }
    }
    Ok(total)
}

fn benchmark_scan(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    row_count: u32,
    mut scan: impl FnMut() -> Result<f32, FrameError>,
) -> Result<(), FrameError> {
    let mut failure = None;
    group.bench_function(BenchmarkId::new(name, row_count), |bencher| {
        bencher.iter(|| match scan() {
            Ok(total) => {
                black_box(total);
            }
            Err(error) => failure = Some(error),
        });
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

fn main() -> Result<(), FrameError> {
    let mut criterion = Criterion::default().configure_from_args();
    let mut group = criterion.benchmark_group("space_scan");
    for row_count in [208_u32, 500, 20_000] {
        let fixtures = Fixtures::new(row_count as usize)?;
        group.throughput(Throughput::Elements(u64::from(row_count)));
        benchmark_scan(&mut group, "per_row_owned", row_count, || {
            Ok(per_row_owned(
                black_box(&fixtures.owned_rows),
                black_box(&fixtures.query),
            ))
        })?;
        benchmark_scan(&mut group, "frame_decode", row_count, || {
            frame_decode(black_box(&fixtures.frames), black_box(&fixtures.query))
        })?;
        benchmark_scan(&mut group, "frame_score", row_count, || {
            frame_score(black_box(&fixtures.frames), black_box(&fixtures.query))
        })?;
    }
    group.finish();
    criterion.final_summary();
    Ok(())
}
