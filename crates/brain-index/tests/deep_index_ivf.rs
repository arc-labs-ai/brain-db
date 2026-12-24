//! Edge-case guarantees of the IVF centroids, the list-maintenance kernels and
//! RaBitQ codes, proven through the crate's public API.
//!
//! - `empty`: the maintenance kernels over zero members return nothing, a
//!   rerank set fed nothing selects nothing, and an empty chunk is a bare
//!   header that opens to no rows.
//! - `single_centroid`: one centroid takes every vector and has no neighbour,
//!   coinciding centroids resolve ties to the lower list, one-list training
//!   yields the sample mean, surplus lists collapse to one centroid per
//!   distinct row, and a non-finite lane or an absent list is refused by name.
//! - `split_threshold`: the band splits a list only above twice the target and
//!   merges it only below half, and a split of an overfull list yields two
//!   non-empty sides whose members are each nearest their own side.
//! - `degenerate_split`: identical members never split, an outlier splits off
//!   alone while the identical members stay together, and members one ulp
//!   apart are distinct and do split.
//! - `rabitq_bounds`: at every code width the bounds are ordered and inside the
//!   triangle-inequality limits, the exact distance lies inside them at the
//!   rate the probabilistic bound allows, a self-query and a zero residual are
//!   exact, and a top-k member leaves the rerank set only when a bound failed.
//! - `seeded_determinism`: the same seed yields bit-identical rotations,
//!   codes, chunks, centroids, splits and reassignments; a different seed
//!   yields a different rotation and different codes.
//!
//! The RaBitQ bound holds except with probability `2 exp(-c0 EPSILON0^2)` per
//! pair (brain-index/src/rabitq.rs), so containment is asserted as a rate, and
//! exactly only where the bound is exact by construction.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;

use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk, CHUNK_HEADER_BYTES, CHUNK_KEY_BYTES};
use brain_index::ivf::maintain::{
    boundary_lists, merge, nearest_neighbour, reassign, recentre, split,
};
use brain_index::rabitq::BOUND_EPSILON0;
use brain_index::{
    squared_distance, Band, Boundary, Centroids, CodeBits, CodeFactors, DistanceBounds, IvfError,
    ListId, ListQuery, RabitqEncoder, RabitqQuery, RerankSet, RotatedCentroid, Rotation, SplitPlan,
    VECTOR_DIM,
};

type Vector = [f32; VECTOR_DIM];

/// Deterministic xorshift64* stream; the seed fixes every vector a test uses.
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)` from the top 24 bits of a draw.
    fn lane(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }
}

fn normalise(mut v: Vector) -> Vector {
    let length = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
    v.iter_mut().for_each(|x| *x /= length);
    v
}

fn unit_vectors(seed: u64, count: usize) -> Vec<Vector> {
    let mut rng = XorShift::new(seed);
    let rows: Vec<Vector> = (0..count)
        .map(|_| normalise(std::array::from_fn(|_| rng.lane())))
        .collect();
    let distinct: HashSet<Vec<u32>> = rows.iter().map(lane_bits).collect();
    assert_eq!(distinct.len(), count, "fixture vectors must be distinct");
    rows
}

/// Unit vectors around four anchors, as embeddings cluster.
fn clustered(seed: u64, count: usize) -> Vec<Vector> {
    let mut rng = XorShift::new(seed);
    let anchors: Vec<Vector> = (0..4)
        .map(|_| std::array::from_fn(|_| rng.lane()))
        .collect();
    (0..count)
        .map(|row| {
            let mut v = anchors[row % anchors.len()];
            v.iter_mut().for_each(|lane| *lane += rng.lane() * 0.6);
            normalise(v)
        })
        .collect()
}

fn mean(rows: &[Vector]) -> Vector {
    let mut sums = [0.0_f64; VECTOR_DIM];
    for row in rows {
        sums.iter_mut()
            .zip(row)
            .for_each(|(s, x)| *s += f64::from(*x));
    }
    std::array::from_fn(|lane| (sums[lane] / rows.len() as f64) as f32)
}

fn exact(a: &Vector, b: &Vector) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum()
}

fn lane_bits(v: &Vector) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn target(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// Members keyed by their row index.
fn members(rows: &[Vector]) -> Vec<(u32, &Vector)> {
    rows.iter()
        .enumerate()
        .map(|(key, row)| (key as u32, row))
        .collect()
}

/// A radius bounds every member's distance from its centroid, up to the
/// rounding of the radius to `f32`.
fn assert_radius_bounds(centroid: &Vector, radius: f32, vectors: &[&Vector]) {
    for vector in vectors {
        let distance = exact(centroid, vector).sqrt();
        assert!(
            distance <= f64::from(radius) * (1.0 + 1e-6),
            "radius {radius} under member distance {distance}"
        );
    }
}

/// Both sides of a split hold members, every member is on exactly one side,
/// each member is at least as near its own side's centroid as the other's,
/// and each side's radius bounds its members.
fn assert_split_consistent(plan: &SplitPlan<u32>, members: &[(u32, &Vector)]) {
    let added: HashSet<u32> = plan.added_keys.iter().copied().collect();
    assert_eq!(added.len(), plan.added_keys.len(), "a key is added twice");
    assert!(
        !added.is_empty() && added.len() < members.len(),
        "a side is empty: {} of {}",
        added.len(),
        members.len()
    );
    let all: HashSet<u32> = members.iter().map(|m| m.0).collect();
    assert!(added.is_subset(&all), "an added key is not a member");
    for &(key, vector) in members {
        let (own, other) = if added.contains(&key) {
            (&plan.added, &plan.kept)
        } else {
            (&plan.kept, &plan.added)
        };
        assert!(
            squared_distance(&own.centroid, vector) <= squared_distance(&other.centroid, vector),
            "key {key} is nearer the other side"
        );
        assert_radius_bounds(&own.centroid, own.radius, &[vector]);
    }
}

/// The codes of `rows` against `centroid`, opened from their chunk with keys
/// `[i; 16]`.
fn coded(encoder: &RabitqEncoder, rows: &[Vector], centroid: &RotatedCentroid) -> DecodedChunk {
    let rows: Vec<ChunkRow> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| ChunkRow {
            key: [i as u8; CHUNK_KEY_BYTES],
            code: encoder.encode(r, centroid).unwrap(),
        })
        .collect();
    DecodedChunk::from_plaintext(chunk::encode(encoder.bits(), &rows).unwrap()).unwrap()
}

/// The keys a rerank set keeps after every bound is pushed in order.
fn reranked(bounds: &[DistanceBounds], k: NonZeroUsize) -> Vec<usize> {
    let mut set = RerankSet::new(k);
    for (key, b) in bounds.iter().enumerate() {
        set.push(*b, key);
    }
    set.finish().into_iter().map(|(key, _)| key).collect()
}

mod empty {
    use super::*;

    #[test]
    fn the_maintenance_kernels_over_no_members_return_nothing() {
        let none: [(u32, &Vector); 0] = [];
        let centroid = unit_vectors(1, 1)[0];
        assert_eq!(recentre(&none), None);
        assert_eq!(merge(&none, &none), None);
        assert_eq!(split(&centroid, &none), None);
        assert_eq!(reassign::<u32>(&[centroid], &[]), Ok(vec![]));
        assert_eq!(
            boundary_lists(&[&centroid], &[], usize::MAX),
            Boundary {
                lists: vec![],
                qualifying: 0,
                examined_rows: 0,
                excluded_rows: 0,
            }
        );
    }

    #[test]
    fn a_rerank_set_fed_nothing_selects_nothing() {
        for k in [1, 5] {
            let set: RerankSet<usize> = RerankSet::new(target(k));
            assert_eq!(set.kth_upper(), f32::INFINITY);
            assert!(set.finish().is_empty());
        }
    }

    #[test]
    fn an_empty_chunk_is_a_bare_header_and_opens_to_no_rows_at_every_width() {
        for bits in 1..=CodeBits::MAX {
            let width = CodeBits::new(bits).unwrap();
            let bytes = chunk::encode(width, &[]).unwrap();
            assert_eq!(bytes.len(), CHUNK_HEADER_BYTES, "{bits} bits");
            assert_eq!(bytes[0], bits);
            assert_eq!(&bytes[1..], &0_u32.to_le_bytes());
            let opened = DecodedChunk::from_plaintext(bytes).unwrap();
            assert_eq!(opened.bits(), width);
            assert_eq!(opened.rows(), 0, "{bits} bits");
            assert_eq!(opened.codes().count(), 0, "{bits} bits");
            assert_eq!(opened.blocks().count(), 0, "{bits} bits");
        }
    }
}

mod single_centroid {
    use super::*;

    #[test]
    fn one_centroid_is_nearest_to_every_vector_ranks_alone_and_has_no_neighbour() {
        let rows = unit_vectors(4, 20);
        let centroids = Centroids::from_rows(vec![rows[0]]).unwrap();
        for row in &rows {
            assert_eq!(centroids.nearest(row), ListId::new(0));
            let ranked = centroids.ranked(row);
            assert_eq!(ranked.len(), 1);
            assert_eq!(ranked[0], (ListId::new(0), squared_distance(&rows[0], row)));
        }
        assert_eq!(nearest_neighbour(centroids.rows(), ListId::new(0)), None);
        let filed: Vec<(u32, ListId, &Vector)> = rows
            .iter()
            .enumerate()
            .map(|(key, row)| (key as u32, ListId::new(0), row))
            .collect();
        assert_eq!(reassign(centroids.rows(), &filed), Ok(vec![]));
    }

    #[test]
    fn training_one_list_yields_the_sample_mean() {
        let rows = unit_vectors(5, 40);
        let centroids = Centroids::train(&rows, NonZeroUsize::MIN, 11).unwrap();
        assert_eq!(centroids.len(), 1);
        let expected = mean(&rows);
        for (lane, (got, want)) in centroids.rows()[0].iter().zip(&expected).enumerate() {
            assert!((got - want).abs() <= 1e-6, "lane {lane}: {got} != {want}");
        }
    }

    #[test]
    fn coinciding_centroids_resolve_ties_to_the_lower_list() {
        let rows = unit_vectors(6, 10);
        let shared = rows[0];
        let centroids = Centroids::from_rows(vec![shared, shared]).unwrap();
        for row in &rows {
            assert_eq!(centroids.nearest(row), ListId::new(0));
            let order: Vec<ListId> = centroids.ranked(row).iter().map(|r| r.0).collect();
            assert_eq!(order, vec![ListId::new(0), ListId::new(1)]);
        }
        assert_eq!(
            nearest_neighbour(centroids.rows(), ListId::new(1)),
            Some(ListId::new(0))
        );
        // Filed under the higher list, every row moves to the lower one; filed
        // under the lower list, none moves.
        let under = |list: u32| -> Vec<(u32, ListId, &Vector)> {
            rows.iter()
                .enumerate()
                .map(|(key, row)| (key as u32, ListId::new(list), row))
                .collect()
        };
        assert_eq!(reassign(centroids.rows(), &under(0)), Ok(vec![]));
        let moves = reassign(centroids.rows(), &under(1)).unwrap();
        assert_eq!(moves.len(), rows.len());
        assert!(moves
            .iter()
            .all(|m| m.from == ListId::new(1) && m.to == ListId::new(0)));
    }

    #[test]
    fn training_more_lists_than_distinct_rows_yields_each_distinct_row_once() {
        let distinct = unit_vectors(7, 3);
        let sample: Vec<Vector> = (0..12).map(|i| distinct[i % 3]).collect();
        let centroids = Centroids::train(&sample, target(8), 3).unwrap();
        assert_eq!(centroids.len(), 3);
        let got: HashSet<Vec<u32>> = centroids.rows().iter().map(lane_bits).collect();
        let want: HashSet<Vec<u32>> = distinct.iter().map(lane_bits).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_non_finite_lane_and_an_absent_list_are_refused_by_name() {
        let rows = unit_vectors(8, 2);
        let mut poisoned = rows[1];
        poisoned[17] = f32::NAN;
        assert_eq!(
            Centroids::train(&[rows[0], poisoned], target(2), 1),
            Err(IvfError::NonFiniteLane { lane: 17 })
        );
        assert_eq!(
            Centroids::from_rows(vec![rows[0], poisoned]),
            Err(IvfError::NonFiniteLane { lane: 17 })
        );
        assert_eq!(
            reassign(&[rows[0]], &[(7_u32, ListId::new(1), &rows[1])]),
            Err(IvfError::UnknownList {
                list: ListId::new(1)
            })
        );
    }
}

mod split_threshold {
    use super::*;

    #[test]
    fn the_band_splits_only_above_twice_the_target_and_merges_only_below_half() {
        for t in [1_usize, 2, 3, 7, 1_000] {
            let band = Band::new(target(t));
            assert_eq!(band.target(), target(t));
            assert!(!band.splits(0), "target {t}");
            assert!(!band.splits(2 * t), "target {t}: split at exactly twice");
            assert!(
                band.splits(2 * t + 1),
                "target {t}: no split one past twice"
            );
            let half = t.div_ceil(2);
            assert!(band.merges(half - 1), "target {t}: no merge below half");
            assert!(!band.merges(half), "target {t}: merge at half");
        }
        let widest = Band::new(target(usize::MAX));
        assert!(!widest.splits(usize::MAX), "twice the target saturates");
    }

    #[test]
    fn one_member_past_twice_the_target_splits_into_two_nearest_sides() {
        let rows = unit_vectors(11, 7);
        assert!(Band::new(target(3)).splits(rows.len()));
        let members = members(&rows);
        let list = recentre(&members).unwrap();
        assert_radius_bounds(
            &list.centroid,
            list.radius,
            &rows.iter().collect::<Vec<_>>(),
        );

        let plan = split(&list.centroid, &members).unwrap();
        assert_split_consistent(&plan, &members);
        let added: HashSet<u32> = plan.added_keys.iter().copied().collect();
        for side in [added.len(), rows.len() - added.len()] {
            assert!((1..=6).contains(&side), "side of {side}");
        }

        // Installed as lists 0 (kept) and 1 (added), no member moves.
        let installed = [plan.kept.centroid, plan.added.centroid];
        let filed: Vec<(u32, ListId, &Vector)> = members
            .iter()
            .map(|&(key, v)| (key, ListId::new(u32::from(added.contains(&key))), v))
            .collect();
        assert_eq!(reassign(&installed, &filed), Ok(vec![]));
    }
}

mod degenerate_split {
    use super::*;

    #[test]
    fn identical_members_stay_together_and_an_outlier_splits_off_alone() {
        let pair = unit_vectors(13, 2);
        let (same, outlier) = (pair[0], pair[1]);
        let identical: Vec<Vector> = vec![same; 4];
        let together = members(&identical);
        let list = recentre(&together).unwrap();
        assert_eq!(
            split(&list.centroid, &together),
            None,
            "identical members split"
        );

        let mut rows = identical.clone();
        rows.push(outlier);
        let with_outlier = members(&rows);
        let list = recentre(&with_outlier).unwrap();
        let plan = split(&list.centroid, &with_outlier).unwrap();
        assert_split_consistent(&plan, &with_outlier);
        let added: HashSet<u32> = plan.added_keys.iter().copied().collect();
        let alone: HashSet<u32> = HashSet::from([4]);
        let rest: HashSet<u32> = (0..4).collect();
        assert!(
            added == alone || added == rest,
            "the outlier did not split off alone: {added:?}"
        );

        // The identical side, with one more identical member, never splits.
        let side = if added == rest {
            &plan.added
        } else {
            &plan.kept
        };
        let more: Vec<Vector> = vec![same; 5];
        assert_eq!(split(&side.centroid, &members(&more)), None);
    }

    #[test]
    fn members_one_ulp_apart_are_distinct_and_split() {
        let rows: Vec<Vector> = (0..3_u32)
            .map(|key| {
                let mut v = [1.0_f32; VECTOR_DIM];
                v[0] = f32::from_bits(1.0_f32.to_bits() + key);
                v
            })
            .collect();
        let members = members(&rows);
        let list = recentre(&members).unwrap();
        let plan = split(&list.centroid, &members).expect("ulp-distinct members split");
        assert_split_consistent(&plan, &members);
        assert!(plan.added_keys.len() <= 2);
    }
}

mod rabitq_bounds {
    use super::*;

    fn encoder(seed: u64, bits: u8) -> RabitqEncoder {
        RabitqEncoder::new(Rotation::from_seed(seed), CodeBits::new(bits).unwrap())
    }

    struct Fixture {
        rows: Vec<Vector>,
        queries: Vec<Vector>,
        centroid: Vector,
    }

    fn fixture() -> Fixture {
        let rows = clustered(21, 64);
        let queries = clustered(22, 16);
        let centroid = mean(&rows);
        Fixture {
            rows,
            queries,
            centroid,
        }
    }

    /// Per query, every row's bounds and exact distance.
    fn scored(f: &Fixture, encoder: &RabitqEncoder) -> Vec<(Vec<DistanceBounds>, Vec<f64>)> {
        let centroid = RotatedCentroid::new(encoder.rotation(), &f.centroid).unwrap();
        let chunk = coded(encoder, &f.rows, &centroid);
        f.queries
            .iter()
            .map(|q| {
                let query = RabitqQuery::new(q, encoder.rotation()).unwrap();
                let list = ListQuery::new(&query, &centroid).unwrap();
                let bounds = (0..chunk.rows())
                    .map(|i| list.score(&chunk.code(i)))
                    .collect();
                let truth = f.rows.iter().map(|r| exact(r, q)).collect();
                (bounds, truth)
            })
            .collect()
    }

    /// `P(|Z| > EPSILON0)` for a standard normal `Z`, by Simpson's rule.
    fn two_sided_tail() -> f64 {
        let end = f64::from(BOUND_EPSILON0);
        let steps = 2000;
        let h = end / f64::from(steps);
        let pdf = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
        let mut sum = pdf(0.0) + pdf(end);
        for i in 1..steps {
            sum += pdf(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        1.0 - 2.0 * sum * h / 3.0
    }

    #[test]
    fn at_every_width_bounds_are_ordered_and_inside_the_triangle_limits() {
        let f = fixture();
        for bits in 1..=CodeBits::MAX {
            let encoder = encoder(31, bits);
            let centroid = RotatedCentroid::new(encoder.rotation(), &f.centroid).unwrap();
            let chunk = coded(&encoder, &f.rows, &centroid);
            let queries: Vec<RabitqQuery> = f
                .queries
                .iter()
                .map(|q| RabitqQuery::new(q, encoder.rotation()).unwrap())
                .collect();
            for i in 0..chunk.rows() {
                let code = chunk.code(i);
                let r_o = f64::from(chunk.factors(i).residual_length());
                for query in &queries {
                    let side = ListQuery::new(query, &centroid).unwrap();
                    let r_q = f64::from(side.residual_length());
                    let b = side.score(&code);
                    assert!(
                        0.0 <= b.lower && b.lower <= b.estimate && b.estimate <= b.upper,
                        "{bits} bits: {b:?}"
                    );
                    let slack = 1e-5 * (r_o + r_q).powi(2);
                    assert!(
                        f64::from(b.lower) >= (r_o - r_q).powi(2) - slack,
                        "{bits} bits: lower {} under (r_o - r_q)^2",
                        b.lower
                    );
                    assert!(
                        f64::from(b.upper) <= (r_o + r_q).powi(2) + slack,
                        "{bits} bits: upper {} over (r_o + r_q)^2",
                        b.upper
                    );
                }
            }
        }
    }

    #[test]
    fn at_every_width_the_exact_distance_lies_inside_the_bound_at_the_allowed_rate() {
        let f = fixture();
        for bits in 1..=CodeBits::MAX {
            let mut outside = 0_usize;
            let mut trials = 0_usize;
            for (bounds, truth) in scored(&f, &encoder(32, bits)) {
                for (b, t) in bounds.iter().zip(&truth) {
                    trials += 1;
                    if *t < f64::from(b.lower) || *t > f64::from(b.upper) {
                        outside += 1;
                    }
                }
            }
            // Hoeffding's allowance at a one-in-a-million false-alarm rate.
            let allowance = ((1e6_f64).ln() / (2.0 * trials as f64)).sqrt();
            let rate = outside as f64 / trials as f64;
            assert!(
                rate <= two_sided_tail() + allowance,
                "{bits} bits: {outside} of {trials} exact distances outside the bound"
            );
        }
    }

    #[test]
    /// The query is quantised to 4-bit lanes and the interval is a per-code
    /// confidence interval, so a self-query's zero distance lies inside it at
    /// the rate the bound allows, not for every row.
    fn at_every_width_a_vector_queried_by_itself_has_a_zero_lower_bound_at_the_allowed_rate() {
        let f = fixture();
        let rows = &f.rows;
        let allowance = ((1e6_f64).ln() / (2.0 * rows.len() as f64)).sqrt();
        for bits in 1..=CodeBits::MAX {
            let encoder = encoder(33, bits);
            let centroid = RotatedCentroid::new(encoder.rotation(), &f.centroid).unwrap();
            let chunk = coded(&encoder, rows, &centroid);
            let mut outside = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                let query = RabitqQuery::new(row, encoder.rotation()).unwrap();
                let b = ListQuery::new(&query, &centroid)
                    .unwrap()
                    .score(&chunk.code(i));
                let base = 2.0 * chunk.factors(i).residual_length().powi(2);
                if b.lower > base * 1e-6 {
                    outside.push(b.lower);
                }
            }
            let rate = outside.len() as f64 / rows.len() as f64;
            assert!(
                rate <= two_sided_tail() + allowance,
                "{bits} bits: self distance 0 below the lower bound for {} of {} rows: {outside:?}",
                outside.len(),
                rows.len()
            );
        }
    }

    #[test]
    fn at_every_width_a_zero_residual_estimates_exactly() {
        let f = fixture();
        let (vector, centroid) = (f.rows[0], f.centroid);
        let truth = exact(&vector, &centroid) as f32;
        for bits in 1..=CodeBits::MAX {
            let encoder = encoder(34, bits);
            let rotated = RotatedCentroid::new(encoder.rotation(), &centroid).unwrap();
            let chunk = coded(&encoder, &[centroid, vector], &rotated);
            assert_eq!(chunk.factors(0).residual_length(), 0.0);

            let at_vector = RabitqQuery::new(&vector, encoder.rotation()).unwrap();
            let b = ListQuery::new(&at_vector, &rotated)
                .unwrap()
                .score(&chunk.code(0));
            assert!(
                b.lower == b.estimate && b.estimate == b.upper,
                "{bits} bits"
            );
            assert!((b.estimate - truth).abs() <= truth * 1e-5, "{bits} bits");

            let at_centroid = RabitqQuery::new(&centroid, encoder.rotation()).unwrap();
            let side = ListQuery::new(&at_centroid, &rotated).unwrap();
            assert_eq!(side.residual_length(), 0.0, "{bits} bits");
            let b = side.score(&chunk.code(1));
            assert!(
                b.lower == b.estimate && b.estimate == b.upper,
                "{bits} bits"
            );
            assert!((b.estimate - truth).abs() <= truth * 1e-5, "{bits} bits");
        }
    }

    #[test]
    fn a_true_top_k_member_leaves_the_rerank_set_only_when_a_bound_failed() {
        let f = fixture();
        for bits in 1..=CodeBits::MAX {
            for (bounds, truth) in scored(&f, &encoder(35, bits)) {
                let mut order: Vec<usize> = (0..truth.len()).collect();
                order.sort_by(|&a, &b| truth[a].total_cmp(&truth[b]).then(a.cmp(&b)));
                for k in [1, 3, 8] {
                    let kept: HashSet<usize> = reranked(&bounds, target(k)).into_iter().collect();
                    for &j in &order[..k] {
                        if kept.contains(&j) {
                            continue;
                        }
                        let own_lower_failed = f64::from(bounds[j].lower) > truth[j];
                        let undercut_by_failed_upper = bounds
                            .iter()
                            .zip(&truth)
                            .any(|(b, t)| f64::from(b.upper) < *t && f64::from(b.upper) < truth[j]);
                        assert!(
                            own_lower_failed || undercut_by_failed_upper,
                            "{bits} bits, k {k}: top-k row {j} left rerank with every bound holding"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn equal_bounds_at_the_kth_upper_are_all_kept() {
        let same = DistanceBounds {
            estimate: 0.5,
            lower: 0.4,
            upper: 0.6,
        };
        let mut bounds = vec![same; 5];
        bounds.push(DistanceBounds {
            estimate: 0.7,
            lower: 0.6,
            upper: 0.9,
        });
        bounds.push(DistanceBounds {
            estimate: 0.8,
            lower: 0.61,
            upper: 0.9,
        });
        assert_eq!(reranked(&bounds, NonZeroUsize::MIN), vec![0, 1, 2, 3, 4, 5]);
    }
}

mod seeded_determinism {
    use super::*;

    fn rotated(seed: u64, v: &Vector) -> Vec<u32> {
        let mut out = *v;
        Rotation::from_seed(seed).apply(&mut out);
        lane_bits(&out)
    }

    fn chunk_bytes(seed: u64, bits: u8, rows: &[Vector], centroid: &Vector) -> Vec<u8> {
        let width = CodeBits::new(bits).unwrap();
        let encoder = RabitqEncoder::new(Rotation::from_seed(seed), width);
        let centroid = RotatedCentroid::new(encoder.rotation(), centroid).unwrap();
        let rows: Vec<ChunkRow> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| ChunkRow {
                key: [i as u8; CHUNK_KEY_BYTES],
                code: encoder.encode(r, &centroid).unwrap(),
            })
            .collect();
        chunk::encode(width, &rows).unwrap()
    }

    #[test]
    fn the_same_seed_rotates_every_vector_bit_identically() {
        for v in unit_vectors(41, 8) {
            assert_eq!(rotated(0xDEAD_BEEF, &v), rotated(0xDEAD_BEEF, &v));
        }
        assert_eq!(Rotation::from_seed(0xDEAD_BEEF).seed(), 0xDEAD_BEEF);
    }

    #[test]
    fn a_different_seed_rotates_differently() {
        for v in unit_vectors(42, 8) {
            assert_ne!(rotated(1, &v), rotated(2, &v));
            assert_ne!(rotated(0, &v), rotated(u64::MAX, &v));
        }
    }

    #[test]
    fn the_same_seed_codes_byte_identically_at_every_width() {
        let rows = clustered(43, 6);
        let centroid = mean(&rows);
        for bits in 1..=CodeBits::MAX {
            let a = chunk_bytes(7, bits, &rows, &centroid);
            assert_eq!(a, chunk_bytes(7, bits, &rows, &centroid), "{bits} bits");
            let opened = DecodedChunk::from_plaintext(a).unwrap();
            assert_eq!(opened.rows(), rows.len());
            let encoder = RabitqEncoder::new(Rotation::from_seed(7), CodeBits::new(bits).unwrap());
            let rotated = RotatedCentroid::new(encoder.rotation(), &centroid).unwrap();
            for (i, vector) in rows.iter().enumerate() {
                let code = encoder.encode(vector, &rotated).unwrap();
                assert_eq!(opened.key(i), &[i as u8; CHUNK_KEY_BYTES]);
                assert_eq!(
                    opened.factors(i),
                    CodeFactors::new(
                        code.residual_length(),
                        code.alignment(),
                        code.xbar_rc(),
                        code.code_norm()
                    )
                    .unwrap(),
                    "{bits} bits, row {i}"
                );
            }
        }
    }

    #[test]
    fn a_different_seed_codes_differently_at_every_width() {
        let rows = clustered(44, 6);
        let centroid = mean(&rows);
        for bits in 1..=CodeBits::MAX {
            let width = CodeBits::new(bits).unwrap();
            let one = RabitqEncoder::new(Rotation::from_seed(7), width);
            let two = RabitqEncoder::new(Rotation::from_seed(8), width);
            let at_one = RotatedCentroid::new(one.rotation(), &centroid).unwrap();
            let at_two = RotatedCentroid::new(two.rotation(), &centroid).unwrap();
            for row in &rows {
                assert_ne!(
                    one.encode(row, &at_one).unwrap().planes(),
                    two.encode(row, &at_two).unwrap().planes(),
                    "{bits} bits"
                );
            }
        }
    }

    #[test]
    fn the_same_seed_trains_identical_centroids_and_seeds_change_the_order() {
        let sample = unit_vectors(45, 16);
        let lists = target(16);
        let mut orders = HashSet::new();
        for seed in 0..8_u64 {
            let a = Centroids::train(&sample, lists, seed).unwrap();
            let b = Centroids::train(&sample, lists, seed).unwrap();
            let rows_a: Vec<Vec<u32>> = a.rows().iter().map(lane_bits).collect();
            let rows_b: Vec<Vec<u32>> = b.rows().iter().map(lane_bits).collect();
            assert_eq!(rows_a, rows_b, "seed {seed} trained twice differs");
            let got: HashSet<Vec<u32>> = rows_a.iter().cloned().collect();
            let want: HashSet<Vec<u32>> = sample.iter().map(lane_bits).collect();
            assert_eq!(got, want, "seed {seed}: one centroid per distinct row");
            orders.insert(rows_a);
        }
        assert!(orders.len() > 1, "eight seeds seeded k-means++ identically");
    }

    #[test]
    fn the_same_members_split_and_reassign_identically() {
        let rows = clustered(46, 120);
        let centroids = Centroids::train(&rows[..60], target(4), 99).unwrap();
        let mut by_list: HashMap<ListId, Vec<(u32, &Vector)>> = HashMap::new();
        for (key, row) in rows.iter().enumerate() {
            by_list
                .entry(centroids.nearest(row))
                .or_default()
                .push((key as u32, row));
        }
        let (&largest, members) = by_list
            .iter()
            .max_by_key(|(id, members)| (members.len(), std::cmp::Reverse(**id)))
            .unwrap();
        assert!(members.len() > 2, "the fixture has no list to split");
        let centroid = &centroids.rows()[largest.get() as usize];

        let plan = || {
            let plan = split(centroid, members).expect("the largest list splits");
            let mut installed = centroids.rows().to_vec();
            installed[largest.get() as usize] = plan.kept.centroid;
            installed.push(plan.added.centroid);
            let filed: Vec<(u32, ListId, &Vector)> = rows
                .iter()
                .enumerate()
                .map(|(key, row)| (key as u32, centroids.nearest(row), row))
                .collect();
            let moves = reassign(&installed, &filed).unwrap();
            (plan, moves)
        };
        let ((a, moves_a), (b, moves_b)) = (plan(), plan());
        assert_eq!(lane_bits(&a.kept.centroid), lane_bits(&b.kept.centroid));
        assert_eq!(lane_bits(&a.added.centroid), lane_bits(&b.added.centroid));
        assert_eq!(a.kept.radius.to_bits(), b.kept.radius.to_bits());
        assert_eq!(a.added.radius.to_bits(), b.added.radius.to_bits());
        assert_eq!(a.added_keys, b.added_keys);
        assert_eq!(moves_a, moves_b);
        assert!(
            !moves_a.is_empty(),
            "the split moved no row to the added list"
        );
    }
}
