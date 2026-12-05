//! Cost-estimate error, measured on the planner's dominant read term —
//! §15's `cost-estimate error bound` row (ratio of actual to estimated, p95).
//!
//! §15 sets that row from "the spread of actual against estimated over a real
//! cue mix". A whole-plan ratio needs the recall path; this harness measures
//! the one term that scales with the corpus, which is the term a caller's
//! refusal turns on: `brain_planner::cost::ann_search_cost`.
//!
//! The formula is reproduced here rather than imported, because this crate is
//! below `brain-planner` and a measurement harness must not add a dependency
//! edge to the thing it measures. Transcribed from
//! `crates/brain-planner/src/cost.rs` at the revision measured:
//!
//! ```text
//! ANN_SEARCH_BASELINE_MS    = 0.05
//! ANN_SEARCH_PER_EF_LOGN_MS = 0.001
//! ann_search_cost(n, ef)    = 0.05 + ef * log2(n) * 0.001   // milliseconds
//! ```
//!
//! `ef` is the planner's `pick_ef`, which at the shipped defaults
//! (`default_ef_search = 64`) returns 64 for any `k <= 50` on a corpus under
//! 1M rows with no tombstones and no filter.
//!
//! One asymmetry the harness reports because the cost model does not price
//! it: `HnswIndex::search` widens the beam to `max(ef, k * OVER_FACTOR)` with
//! `OVER_FACTOR = 2` (`crates/brain-index/src/hnsw.rs:27`), so the planner
//! charges for `ef` while the index may search wider.
//!
//! Run:
//!
//! ```bash
//! cargo test --release -p brain-index --bench cost_model_error \
//!   -- --ignored --nocapture --test-threads=1
//! ```

use std::time::Instant;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::{HnswIndex, IndexParams};

const SAMPLES: usize = 1_000;
const WARMUP: usize = 100;
const K: usize = 10;
/// `pick_ef(K, 1.0, default ctx)` at the shipped `default_ef_search`.
const PLANNER_EF: usize = 64;

const ANN_BASELINE_MS: f64 = 0.05;
const ANN_PER_EF_LOGN_MS: f64 = 0.001;

fn estimated_ms(n: usize, ef: usize) -> f64 {
    let log_n = if n <= 1 { 0.0 } else { (n as f64).log2() };
    ANN_BASELINE_MS + (ef as f64) * log_n * ANN_PER_EF_LOGN_MS
}

/// Deterministic pseudo-random unit vector. A fixed seed keeps the graph the
/// same across runs, so the ratio is comparable between repetitions.
fn vector(seed: u64) -> [f32; VECTOR_DIM] {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = [0.0f32; VECTOR_DIM];
    let mut norm = 0.0f32;
    for slot in v.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let x = ((s >> 11) as f32 / (1u64 << 53) as f32) - 0.5;
        *slot = x;
        norm += x * x;
    }
    let norm = norm.sqrt().max(f32::MIN_POSITIVE);
    for slot in v.iter_mut() {
        *slot /= norm;
    }
    v
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

#[test]
#[ignore = "measurement harness; release-only, builds HNSW graphs"]
fn ann_search_cost_actual_over_estimated() {
    println!(
        "k={K}, planner ef={PLANNER_EF}; index widens to max(ef, k*OVER_FACTOR) = \
         {}",
        PLANNER_EF.max(K * 2)
    );
    for n in [1_000usize, 10_000, 40_000] {
        let params = IndexParams::default();
        let mut index = HnswIndex::with_capacity_hint(params, n).expect("index");
        let build = Instant::now();
        for i in 0..n {
            index
                .insert(MemoryId::pack(1, (i + 1) as u64, 0), &vector(i as u64))
                .expect("insert");
        }
        let build = build.elapsed();

        let queries: Vec<_> = (0..SAMPLES)
            .map(|i| vector(0xFFFF_0000 + i as u64))
            .collect();
        for q in queries.iter().take(WARMUP) {
            let _ = index.search(q, K, Some(PLANNER_EF), |_| true);
        }
        let mut us = Vec::with_capacity(SAMPLES);
        for q in &queries {
            let t0 = Instant::now();
            let hits = index.search(q, K, Some(PLANNER_EF), |_| true);
            us.push(t0.elapsed().as_secs_f64() * 1e6);
            assert_eq!(hits.len(), K, "search must return k hits on a full graph");
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let est_us = estimated_ms(n, PLANNER_EF) * 1000.0;
        let p50 = percentile(&us, 0.50);
        let p95 = percentile(&us, 0.95);
        let p99 = percentile(&us, 0.99);
        println!(
            "N={n:<7} build={:>6.1}s  estimated={est_us:>8.1}us  \
             actual p50={p50:>8.1}us p95={p95:>8.1}us p99={p99:>8.1}us  \
             RATIO actual/estimated p50={:>5.3} p95={:>5.3} p99={:>5.3}",
            build.as_secs_f64(),
            p50 / est_us,
            p95 / est_us,
            p99 / est_us,
        );
    }
    println!("MEASUREMENT-COMPLETE ann_search_cost_actual_over_estimated");
}
