use std::cell::Cell;
use std::time::Instant;

use super::{
    IndexParams, MemoryId, PendingAdmissionError, PendingCapacity, SharedHnsw, VECTOR_DIM,
};

thread_local! {
    static PENDING_SCORES: Cell<usize> = const { Cell::new(0) };
}

pub fn record_pending_score() {
    PENDING_SCORES.with(|scores| scores.set(scores.get() + 1));
}

#[test]
fn pending_cost_measurement() {
    const CAPACITY: usize = 512;
    const WARMUP_QUERIES: usize = 100;
    const QUERIES_PER_SAMPLE: usize = 1_000;
    const SAMPLES: usize = 5;
    const K: usize = 2;

    let mut query = [0.0; VECTOR_DIM];
    query[0] = 1.0;

    for offered in [800, 1_600] {
        let (reader, mut writer) = SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(CAPACITY).unwrap(),
        )
        .unwrap();
        let mut admitted = 0;
        for slot in 1..=offered {
            let angle = slot as f32 * 0.001;
            let mut vector = [0.0; VECTOR_DIM];
            vector[0] = angle.cos();
            vector[1] = angle.sin();
            let result = writer.insert(MemoryId::pack(1, slot as u64, 1), &vector);
            if slot <= CAPACITY {
                result.unwrap();
                admitted += 1;
            } else {
                assert!(matches!(
                    result,
                    Err(PendingAdmissionError::Full {
                        requested: 1,
                        available: 0
                    })
                ));
            }
        }
        assert_eq!(admitted, CAPACITY);
        let pending_live = reader.pending_len();
        assert_eq!(pending_live, admitted);

        let search_absent_scope = || {
            assert!(reader.search_scoped(&query, K, None, |_| false).is_empty());
        };
        for _ in 0..WARMUP_QUERIES {
            search_absent_scope();
        }

        let mut scores_per_query = 0;
        let mut sample_ns_per_query = [0; SAMPLES];
        for sample in &mut sample_ns_per_query {
            PENDING_SCORES.with(|scores| scores.set(0));
            let start = Instant::now();
            for _ in 0..QUERIES_PER_SAMPLE {
                search_absent_scope();
            }
            *sample = start.elapsed().as_nanos() / QUERIES_PER_SAMPLE as u128;
            let scores = PENDING_SCORES.with(Cell::get);
            assert_eq!(scores, pending_live * QUERIES_PER_SAMPLE);
            scores_per_query = scores / QUERIES_PER_SAMPLE;
        }

        let mut sorted_samples = sample_ns_per_query;
        sorted_samples.sort_unstable();
        let median_ns_per_query = sorted_samples[SAMPLES / 2];
        println!(
            "offered={offered} admitted={admitted} pending_live={pending_live} \
             scores_per_query={scores_per_query} median_ns_per_query={median_ns_per_query} \
             sample_ns_per_query={sample_ns_per_query:?}"
        );
    }
}
