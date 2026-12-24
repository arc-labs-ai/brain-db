//! Wall time to build a `CompactHnsw` over `rows` memory vectors at the default index
//! parameters, the way a resident generation's ANN build inserts them: steps of
//! `STEP_ROWS` rows, each inserted as one batch by `workers` threads.
//!
//! Counts are pinned on the command line so runs compare like with like:
//! `cargo bench -p brain-index --bench compact_hnsw_build -- <rows,...> <workers,...>`
//! (default `10000,50000` rows and `1` worker). Half the rows crowd ten clusters of noise
//! length 0.5 around random centres and the rest are uniform directions, the shape of the
//! crate's clustered recall tests. One line per run: rows, workers and build ms.

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::Instant;

use brain_core::MemoryId;
use brain_index::{CompactHnsw, IndexParams, VECTOR_DIM};

/// Rows one resident build step reads and inserts (`WARM_ROWS_PER_STEP` in brain-planner).
const STEP_ROWS: usize = 512;

/// A deterministic stream of standard normal draws (splitmix64, Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
    }

    fn draw(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }

    fn unit(&mut self) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v.iter_mut().for_each(|x| *x = self.draw());
        normalise(v)
    }

    fn near(&mut self, center: &[f32; VECTOR_DIM], spread: f32) -> [f32; VECTOR_DIM] {
        let scale = spread / (VECTOR_DIM as f32).sqrt();
        let mut v = *center;
        v.iter_mut().for_each(|x| *x += scale * self.draw());
        normalise(v)
    }
}

fn normalise(mut v: [f32; VECTOR_DIM]) -> [f32; VECTOR_DIM] {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn rows(count: usize) -> Vec<(MemoryId, [f32; VECTOR_DIM])> {
    let mut normal = Normal(0x5EED);
    let centers: Vec<_> = (0..10).map(|_| normal.unit()).collect();
    (0..count)
        .map(|n| {
            let vector = if n % 2 == 0 {
                normal.near(&centers[n / 2 % 10], 0.5)
            } else {
                normal.unit()
            };
            (MemoryId::from_be_bytes((n as u128).to_be_bytes()), vector)
        })
        .collect()
}

fn list(arg: Option<String>, default: &[usize]) -> Vec<usize> {
    arg.filter(|a| !a.starts_with('-'))
        .map(|a| {
            a.split(',')
                .map(|n| n.trim().parse().expect("a count"))
                .collect()
        })
        .unwrap_or_else(|| default.to_vec())
}

fn main() {
    let mut args = std::env::args().skip(1).filter(|a| a != "--bench");
    let sizes = list(args.next(), &[10_000, 50_000]);
    let workers = list(args.next(), &[1]);
    for &size in &sizes {
        let rows = rows(size);
        for &threads in &workers {
            let threads = NonZeroUsize::new(threads).expect("at least one worker");
            let mut graph = CompactHnsw::new(IndexParams::default(), 7).unwrap();
            let started = Instant::now();
            for step in rows.chunks(STEP_ROWS) {
                let batch: Vec<_> = step.iter().map(|(id, v)| (*id, v)).collect();
                for result in graph.insert_batch(&batch, threads) {
                    result.unwrap();
                }
            }
            let build_ms = started.elapsed().as_secs_f64() * 1e3;
            black_box(&graph);
            println!(
                "compact_hnsw_build rows={size} workers={threads} build_ms={build_ms:.0} ms_per_1k_rows={:.1}",
                build_ms / size as f64 * 1e3
            );
        }
    }
}
