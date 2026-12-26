//! The exact index ranks rows by direction alone, whatever the scale of the
//! row's or the query's lanes: rows whose squared lanes overflow or underflow
//! f32 are found, score as their direction at an ordinary scale does, and rank
//! in the same order.

use brain_index::params::VECTOR_DIM;
use brain_index::{cosine, FlatVectorIndex, SpaceVectorIndex, VectorTag};

const TAG: VectorTag = [0; 16];

/// A direction that is not an axis, so every lane carries weight.
fn pattern(shift: usize) -> [f32; VECTOR_DIM] {
    std::array::from_fn(|lane| ((lane + shift) % 7) as f32 - 3.0)
}

fn scaled(vector: &[f32; VECTOR_DIM], scale: f32) -> [f32; VECTOR_DIM] {
    vector.map(|lane| lane * scale)
}

/// Scales whose squared lanes overflow f32 (large) or underflow it (small).
const EXTREME_SCALES: [f32; 6] = [1e20, 1e30, f32::MAX / 3.0, 1e-20, 1e-30, f32::MIN_POSITIVE];

#[test]
fn rows_at_any_finite_scale_score_as_their_direction() {
    let query = pattern(0);
    let directions = [pattern(0), pattern(1), pattern(3)];
    for scale in EXTREME_SCALES {
        let mut index = FlatVectorIndex::with_capacity(directions.len());
        for (key, direction) in (0u32..).zip(&directions) {
            index
                .insert(key, TAG, TAG, &scaled(direction, scale))
                .unwrap();
        }
        let got = index.top_k(&query, directions.len(), |_, _| true);
        assert_eq!(
            got.len(),
            directions.len(),
            "scale {scale}: every row scores"
        );
        let mut want: Vec<(u32, f32)> = (0u32..)
            .zip(&directions)
            .map(|(key, direction)| (key, cosine(&query, direction).unwrap()))
            .collect();
        want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.0, w.0, "scale {scale}: rank order is the direction's");
            assert!((g.1 - w.1).abs() < 1e-5, "scale {scale}: {g:?} vs {w:?}");
        }
    }
}

#[test]
fn a_query_at_any_finite_scale_ranks_as_its_direction() {
    let rows = [pattern(0), pattern(2), pattern(5)];
    let mut index = FlatVectorIndex::with_capacity(rows.len());
    for (key, row) in (0u32..).zip(&rows) {
        index.insert(key, TAG, TAG, row).unwrap();
    }
    let ordinary = index.top_k(&pattern(0), rows.len(), |_, _| true);
    assert_eq!(ordinary.len(), rows.len());
    for scale in EXTREME_SCALES {
        let got = index.top_k(&scaled(&pattern(0), scale), rows.len(), |_, _| true);
        assert_eq!(got.len(), rows.len(), "scale {scale}");
        for (g, o) in got.iter().zip(&ordinary) {
            assert_eq!(g.0, o.0, "scale {scale}");
            assert!((g.1 - o.1).abs() < 1e-5, "scale {scale}: {g:?} vs {o:?}");
        }
    }
}

#[test]
fn rows_of_largest_finite_lanes_score_one_against_their_own_direction() {
    let mut index = FlatVectorIndex::with_capacity(2);
    index
        .insert(1u32, TAG, TAG, &[f32::MAX; VECTOR_DIM])
        .unwrap();
    index
        .insert(2u32, TAG, TAG, &[-f32::MAX; VECTOR_DIM])
        .unwrap();
    let got = index.top_k(&[1.0; VECTOR_DIM], 2, |_, _| true);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].0, 1);
    assert!((got[0].1 - 1.0).abs() < 1e-5, "{got:?}");
    assert_eq!(got[1].0, 2);
    assert!((got[1].1 + 1.0).abs() < 1e-5, "{got:?}");
}

#[test]
fn a_row_of_one_smallest_subnormal_lane_scores_one_against_its_axis() {
    let mut row = [0.0_f32; VECTOR_DIM];
    row[9] = f32::from_bits(1);
    let mut axis = [0.0_f32; VECTOR_DIM];
    axis[9] = 1.0;
    let mut index = FlatVectorIndex::with_capacity(1);
    index.insert(7u32, TAG, TAG, &row).unwrap();
    assert_eq!(index.top_k(&axis, 1, |_, _| true), vec![(7, 1.0)]);
    assert_eq!(index.top_k(&row, 1, |_, _| true), vec![(7, 1.0)]);
}

#[test]
fn replacing_a_row_with_a_vector_without_direction_withdraws_it() {
    let mut index = FlatVectorIndex::with_capacity(2);
    index.insert(1u32, TAG, TAG, &pattern(0)).unwrap();
    index.insert(2u32, TAG, TAG, &pattern(1)).unwrap();
    let mut infinite = pattern(0);
    infinite[3] = f32::INFINITY;
    index.insert(1u32, TAG, TAG, &infinite).unwrap();
    let got = index.top_k(&pattern(0), 2, |_, _| true);
    assert_eq!(got.iter().map(|hit| hit.0).collect::<Vec<_>>(), vec![2]);
    index
        .insert(1u32, TAG, TAG, &scaled(&pattern(0), 1e30))
        .unwrap();
    let got = index.top_k(&pattern(0), 2, |_, _| true);
    assert_eq!(got.iter().map(|hit| hit.0).collect::<Vec<_>>(), vec![1, 2]);
}
