//! Covered memory searches use exact cosine and break ties by id.

use brain_core::MemoryId;
use brain_index::{HnswIndex, IndexParams, SharedHnsw, VECTOR_DIM};

const GROUP: u64 = 40;

fn tied(n: u64, lanes: (f32, f32)) -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = lanes.0;
    vector[n as usize] = lanes.1;
    vector
}

fn one_hot_query() -> [f32; VECTOR_DIM] {
    let mut query = [0.0; VECTOR_DIM];
    query[0] = 1.0;
    query
}

fn mid(n: u64) -> MemoryId {
    MemoryId::pack(1, n, 1)
}

fn orders() -> [Vec<u64>; 2] {
    [(1..=GROUP).collect(), (1..=GROUP).rev().collect()]
}

fn assert_ranking(search: impl Fn(usize) -> Vec<(MemoryId, f32)>, first: u64) {
    for k in [3, GROUP as usize] {
        let hits = search(k);
        let ids: Vec<_> = hits.iter().map(|(id, _)| *id).collect();
        let expected: Vec<_> = (1..=k as u64).map(mid).collect();
        assert_eq!(ids, expected, "first={first}, k={k}");
        let score = hits[0].1.to_bits();
        assert!(hits.iter().all(|(_, s)| s.to_bits() == score));
    }
}

#[test]
fn published_covered_search() {
    let query = one_hot_query();
    for order in orders() {
        let mut index = HnswIndex::new(IndexParams::default()).unwrap();
        for &n in &order {
            index.insert(mid(n), &tied(n, (0.8, 0.6))).unwrap();
        }
        assert_ranking(|k| index.search_all(&query, k, None), order[0]);
    }
}

#[test]
fn shared_covered_search_with_half_pending() {
    let query = one_hot_query();
    // The second pair changes the score by one ulp when re-normalised.
    for lanes in [(0.8, 0.6), (0.912_932_93, -0.666_893_1)] {
        for order in orders() {
            let (published, pending) = order.split_at(order.len() / 2);
            let mut index = HnswIndex::new(IndexParams::default()).unwrap();
            for &n in published {
                index.insert(mid(n), &tied(n, lanes)).unwrap();
            }
            let (reader, mut writer) = SharedHnsw::from_index(index);
            for &n in pending {
                writer.insert(mid(n), &tied(n, lanes)).unwrap();
            }
            assert_ranking(|k| reader.search_active(&query, k, None), order[0]);
        }
    }
}

#[test]
fn wide_tie_widens_in_both_insertion_orders() {
    let query = one_hot_query();
    for order in [(1..=300).collect::<Vec<_>>(), (1..=300).rev().collect()] {
        let mut index = HnswIndex::new(IndexParams::default()).unwrap();
        for &n in &order {
            index.insert(mid(n), &tied(n, (0.8, 0.6))).unwrap();
        }
        let ids: Vec<_> = index
            .search_all(&query, 3, None)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, [mid(1), mid(2), mid(3)], "first={}", order[0]);
    }
}

fn graded(n: u64) -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    let t = n as f32 / 128.0;
    vector[0] = (1.0 - t * t).sqrt();
    vector[1 + n as usize] = t;
    vector
}

fn narrow_published_index() -> HnswIndex {
    let mut index = HnswIndex::new(IndexParams {
        ef_search: 10,
        ef_search_max: 10,
        ..IndexParams::default()
    })
    .unwrap();
    for n in (0..25).rev() {
        index.insert(mid(n), &graded(n)).unwrap();
    }
    index
}

fn assert_nearest_visible(hits: Vec<(MemoryId, f32)>) {
    let ids: Vec<_> = hits.into_iter().map(|(id, _)| id).collect();
    assert_eq!(ids, (11..=20).map(mid).collect::<Vec<_>>());
}

#[test]
fn covered_admission_with_overestimated_hidden_count() {
    assert_nearest_visible(narrow_published_index().search_live(
        &one_hot_query(),
        10,
        None,
        15,
        |id| (0..=10).any(|n| mid(n) == id),
        |_| true,
    ));
}

#[test]
fn shared_covered_admission_with_far_pending_inserts() {
    let (reader, mut writer) = SharedHnsw::from_index(narrow_published_index());
    for n in 0..=10 {
        writer.mark_tombstoned(mid(n)).unwrap();
    }
    for n in 100..104 {
        writer.insert(mid(n), &graded(n)).unwrap();
    }
    assert_nearest_visible(reader.search_active(&one_hot_query(), 10, None));
}
