use std::hint::black_box;

use brain_core::MemoryId;
use brain_index::{
    HnswIndex, IndexParams, PendingCapacity, PendingMutation, SharedHnsw, Writer, VECTOR_DIM,
};
use criterion::{criterion_group, criterion_main, BatchSize, Criterion};

const N: usize = 1024;

fn bench_tier(c: &mut Criterion, tier: &str, ids: &[MemoryId], setup: impl Fn() -> Writer) {
    let mut group = c.benchmark_group(tier);
    group.bench_function("erase_loop", |b| {
        b.iter_batched_ref(
            &setup,
            |writer| {
                for &id in black_box(ids) {
                    black_box(writer.erase(id));
                }
            },
            BatchSize::PerIteration,
        );
    });
    group.bench_function("erase_batch", |b| {
        b.iter_batched_ref(
            &setup,
            |writer| {
                black_box(writer.erase_batch(black_box(ids)));
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

fn erase(c: &mut Criterion) {
    let ids: Vec<_> = (1..=N)
        .map(|slot| MemoryId::pack(1, slot as u64, 1))
        .collect();
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 1.0;
    let batch: Vec<_> = ids
        .iter()
        .map(|&id| PendingMutation::Upsert(id, &vector))
        .collect();

    bench_tier(c, "pending_1024", &ids, || {
        let (_, writer) = SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(N).unwrap(),
        )
        .unwrap();
        writer.try_reserve(N).unwrap().commit(&batch);
        writer
    });
    bench_tier(c, "published_1024", &ids, || {
        let mut index = HnswIndex::new(IndexParams::default_v1()).unwrap();
        for &id in &ids {
            index.insert(id, &vector).unwrap();
        }
        let (_, writer) = SharedHnsw::from_index(index);
        writer
    });
}

criterion_group!(benches, erase);
criterion_main!(benches);
