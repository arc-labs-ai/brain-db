use std::hint::black_box;

use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk};
use brain_index::{
    CodeBits, DistanceBounds, ListQuery, RabitqEncoder, RabitqQuery, RotatedCentroid, Rotation,
    BLOCK_CODES, VECTOR_DIM,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

// Rows per benchmark chunk, with no padding in the final block.
const ROWS: usize = 4096;
const _: () = assert!(ROWS.is_multiple_of(BLOCK_CODES));

fn sample(random: &mut blake3::OutputReader) -> [f32; VECTOR_DIM] {
    let mut bytes = [0; VECTOR_DIM];
    random.fill(&mut bytes);
    bytes.map(|byte| f32::from(byte) / f32::from(u8::MAX) - 0.5)
}

fn scan(c: &mut Criterion) {
    let mut seed = blake3::Hasher::new();
    seed.update(&0_u64.to_le_bytes());
    let mut random = seed.finalize_xof();
    let center = sample(&mut random);
    let query = sample(&mut random);
    let rotation = Rotation::from_seed(0);
    let centroid = RotatedCentroid::new(&rotation, &center).unwrap();
    let query = RabitqQuery::new(&query, &rotation).unwrap();
    let list = ListQuery::new(&query, &centroid).unwrap();
    let mut group = c.benchmark_group("rabitq_scan");

    for width in [1, 4] {
        let bits = CodeBits::new(width).unwrap();
        let encoder = RabitqEncoder::new(rotation.clone(), bits);
        let mut random = random.clone();
        let rows: Vec<_> = (0..ROWS)
            .map(|i| {
                let noise = sample(&mut random);
                let vector = std::array::from_fn(|lane| center[lane] + noise[lane]);
                ChunkRow {
                    key: (i as u128).to_le_bytes(),
                    code: encoder.encode(&vector, &centroid).unwrap(),
                }
            })
            .collect();
        let chunk = DecodedChunk::from_plaintext(chunk::encode(bits, &rows).unwrap()).unwrap();
        group.throughput(Throughput::Elements(chunk.rows() as u64));
        group.bench_function(BenchmarkId::new("scalar", width), |b| {
            b.iter(|| {
                for (_, code) in chunk.codes() {
                    black_box(list.score(&code));
                }
            });
        });
        group.bench_function(BenchmarkId::new("fastscan", width), |b| {
            let mut out = [DistanceBounds {
                estimate: 0.0,
                lower: 0.0,
                upper: 0.0,
            }; BLOCK_CODES];
            b.iter(|| {
                for (block, first) in chunk.blocks() {
                    let factors = chunk.block_factors(first);
                    list.score_block_from_columns(block, &factors, &mut out)
                        .unwrap();
                    black_box(&out);
                }
            });
        });
    }
    group.finish();
}

criterion_group!(benches, scan);
criterion_main!(benches);
