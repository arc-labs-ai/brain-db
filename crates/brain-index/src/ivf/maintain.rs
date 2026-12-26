//! IVF list maintenance over the bounded member sets supplied by the caller.
//!
//! To split an overfull list, call [`split`] and install the two centroids.
//! The kept side retains the list id and the added side takes the next id.
//! Use [`boundary_lists`] around the two installed centroids to select other
//! lists within the build reservation, then read their members.
//! Call [`reassign`] on the split sides' and boundary lists' members against
//! the new centroid set.

use std::num::NonZeroUsize;

use super::{nearer, squared_distance, IvfError, ListId, Move, DISTANCE_ROUNDING};
use crate::params::VECTOR_DIM as D;

/// Split above twice the target and merge below half of it. The fourfold
/// band keeps maintenance amortised O(1) per change: a list must gain or lose
/// a constant fraction of its rows before crossing the band again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Band {
    target: NonZeroUsize,
}

impl Band {
    pub fn new(target: NonZeroUsize) -> Self {
        Self { target }
    }

    pub fn splits(&self, rows: usize) -> bool {
        rows > self.target.get().saturating_mul(2)
    }

    pub fn merges(&self, rows: usize) -> bool {
        // An integer is below half the target exactly when below its ceiling.
        rows < self.target.get().div_ceil(2)
    }

    pub fn target(&self) -> NonZeroUsize {
        self.target
    }
}

/// A list's mean and its largest Euclidean member distance from that mean.
#[derive(Debug, Clone, PartialEq)]
pub struct Recentred {
    pub centroid: [f32; D],
    pub radius: f32,
}

impl Recentred {
    fn around<'a>(centroid: [f32; D], vectors: impl Iterator<Item = &'a [f32; D]>) -> Self {
        let mut radius = ListRadius::new(&centroid);
        for vector in vectors {
            radius.add(vector);
        }
        let radius = radius.finish();
        Self { centroid, radius }
    }
}

/// Accumulates a list's exact member radius around its published f32 centre.
pub struct ListRadius<'a> {
    centroid: &'a [f32; D],
    squared: f64,
}

impl<'a> ListRadius<'a> {
    pub fn new(centroid: &'a [f32; D]) -> Self {
        Self {
            centroid,
            squared: 0.0,
        }
    }

    pub fn add(&mut self, vector: &[f32; D]) {
        let squared = vector
            .iter()
            .zip(self.centroid)
            .map(|(&x, &y)| {
                let delta = f64::from(x) - f64::from(y);
                delta * delta
            })
            .sum::<f64>();
        self.squared = self.squared.max(squared);
    }

    pub fn finish(self) -> f32 {
        self.squared.sqrt() as f32
    }
}

/// Accumulates a centroid without retaining the list's member vectors.
pub struct ListMean {
    sums: [f64; D],
    rows: usize,
}

impl Default for ListMean {
    fn default() -> Self {
        Self::new()
    }
}

impl ListMean {
    pub fn new() -> Self {
        Self {
            sums: [0.0; D],
            rows: 0,
        }
    }

    pub fn push(&mut self, vector: &[f32; D]) {
        for (sum, &lane) in self.sums.iter_mut().zip(vector) {
            *sum += f64::from(lane);
        }
        self.rows += 1;
    }

    pub fn finish(self) -> Option<[f32; D]> {
        if self.rows == 0 {
            return None;
        }
        Some(self.sums.map(|sum| (sum / self.rows as f64) as f32))
    }
}

fn summarise<'a>(vectors: impl Iterator<Item = &'a [f32; D]> + Clone) -> Option<Recentred> {
    let mut mean = ListMean::new();
    for vector in vectors.clone() {
        mean.push(vector);
    }
    Some(Recentred::around(mean.finish()?, vectors))
}

/// Computes the mean and exact radius from the supplied members, or returns
/// `None` for an empty list. After erasing a subject, pass the surviving
/// members to re-centre the list.
pub fn recentre<K: Copy + Eq>(members: &[(K, &[f32; D])]) -> Option<Recentred> {
    summarise(members.iter().map(|&(_, vector)| vector))
}

/// The two sides of a split and the keys that take the new list id.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitPlan<K> {
    pub kept: Recentred,
    pub added: Recentred,
    pub added_keys: Vec<K>,
}

/// Splits a list by 2-means, seeded from the member farthest from the old
/// centroid and then the member farthest from that seed. Returns `None`
/// when the members coincide or a side empties.
pub fn split<K: Copy + Eq>(
    centroid: &[f32; D],
    members: &[(K, &[f32; D])],
) -> Option<SplitPlan<K>> {
    let ([kept, added], sides) = two_means(centroid, members)?;
    let side_vectors = |side| {
        members
            .iter()
            .zip(&sides)
            .filter_map(move |(&(_, vector), &is_added)| (is_added == side).then_some(vector))
    };
    let added_keys = members
        .iter()
        .zip(&sides)
        .filter_map(|(&(key, _), &is_added)| is_added.then_some(key))
        .collect();
    Some(SplitPlan {
        kept: Recentred::around(kept, side_vectors(false)),
        added: Recentred::around(added, side_vectors(true)),
        added_keys,
    })
}

fn two_means<K>(
    centroid: &[f32; D],
    members: &[(K, &[f32; D])],
) -> Option<([[f32; D]; 2], Vec<bool>)> {
    let farthest = |from: &[f32; D]| {
        members
            .iter()
            .map(|&(_, vector)| (squared_distance(from, vector), vector))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, vector)| *vector)
    };
    let mut centroids = [farthest(centroid)?, [0.0; D]];
    centroids[1] = farthest(&centroids[0])?;
    if squared_distance(&centroids[0], &centroids[1]) == 0.0 {
        return None;
    }

    let mut sides: Vec<bool> = members
        .iter()
        .map(|&(_, vector)| {
            squared_distance(&centroids[1], vector) < squared_distance(&centroids[0], vector)
        })
        .collect();
    loop {
        let [mut kept, mut added] = [ListMean::new(), ListMean::new()];
        for (&(_, vector), &is_added) in members.iter().zip(&sides) {
            let mean = if is_added { &mut added } else { &mut kept };
            mean.push(vector);
        }
        centroids = [kept.finish()?, added.finish()?];

        let mut changed = false;
        for (&(_, vector), side) in members.iter().zip(&mut sides) {
            let current = usize::from(*side);
            let other = usize::from(!*side);
            // A member stays on its side when the distances tie.
            if squared_distance(&centroids[other], vector)
                < squared_distance(&centroids[current], vector)
            {
                *side = !*side;
                changed = true;
            }
        }
        if !changed {
            return Some((centroids, sides));
        }
    }
}

/// Computes the mean and exact radius of the two lists together, borrowing
/// their vectors. Returns `None` when both lists are empty.
pub fn merge<K: Copy + Eq>(a: &[(K, &[f32; D])], b: &[(K, &[f32; D])]) -> Option<Recentred> {
    summarise(a.iter().chain(b).map(|&(_, vector)| vector))
}

/// The nearest other list, breaking ties by lower id. Returns `None` when
/// the list is absent or has no neighbour.
pub fn nearest_neighbour(centroids: &[[f32; D]], list: ListId) -> Option<ListId> {
    let centroid = centroids.get(list.index())?;
    centroids
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != list.index())
        .map(|(index, other)| (squared_distance(centroid, other), ListId::new(index as u32)))
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, id)| id)
}

/// A list's centroid, bounding radius, and member count.
#[derive(Debug, Clone, Copy)]
pub struct ListSummary<'a> {
    pub id: ListId,
    pub centroid: &'a [f32; D],
    pub radius: f32,
    pub rows: usize,
}

/// The qualifying list prefix that fits the reservation and its row coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Boundary {
    pub lists: Vec<ListId>,
    pub qualifying: usize,
    pub examined_rows: usize,
    pub excluded_rows: usize,
}

/// By the triangle inequality, a centroid can be as near as the list's own
/// centroid only within twice the member distance (or the list radius).
fn reach(radius: f32) -> f32 {
    2.0 * radius * (1.0 + DISTANCE_ROUNDING)
}

/// Selects nonempty lists that could hold rows nearer a changed centroid.
/// Pass the other lists with radii covering their members. Lists are ordered
/// by their nearest changed centroid, with ties to the lower list id.
/// The prefix ends at the first list that would exceed `reservation_rows`
/// (the caller's reservation bytes divided by row bytes).
///
/// The boundary search is exact when the reservation covers all qualifying
/// rows. A binding reservation relaxes SPFresh's neighbourhood (Xu et al.,
/// SOSP'23, [arXiv 2410.14452, §4 LIRE](https://arxiv.org/abs/2410.14452)).
pub fn boundary_lists(
    changed: &[&[f32; D]],
    lists: &[ListSummary<'_>],
    reservation_rows: usize,
) -> Boundary {
    let mut candidates: Vec<_> = lists
        .iter()
        .filter(|list| list.rows > 0)
        .filter_map(|list| {
            let distance = changed
                .iter()
                .map(|centroid| squared_distance(list.centroid, centroid))
                .min_by(f32::total_cmp)?;
            (distance.sqrt() <= reach(list.radius)).then_some((distance, list))
        })
        .collect();
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.id.cmp(&b.1.id)));

    let mut examined_rows = 0;
    let lists: Vec<_> = candidates
        .iter()
        .take_while(|(_, list)| {
            if list.rows > reservation_rows - examined_rows {
                return false;
            }
            examined_rows += list.rows;
            true
        })
        .map(|(_, list)| list.id)
        .collect();
    let excluded_rows = candidates[lists.len()..]
        .iter()
        .map(|(_, list)| list.rows)
        .sum();
    Boundary {
        lists,
        qualifying: candidates.len(),
        examined_rows,
        excluded_rows,
    }
}

/// Moves rows to their nearest centroid, breaking ties by lower id. A row
/// only needs to score centroids within twice its distance to its own
/// centroid. A row naming an absent list yields [`IvfError::UnknownList`].
pub fn reassign<K: Copy + Eq>(
    centroids: &[[f32; D]],
    rows: &[(K, ListId, &[f32; D])],
) -> Result<Vec<Move<K>>, IvfError> {
    let mut by_list: Vec<_> = rows.iter().collect();
    by_list.sort_unstable_by_key(|row| row.1);
    let mut ordered = Vec::new();
    let mut moves = Vec::new();
    for group in by_list.chunk_by(|a, b| a.1 == b.1) {
        let from = group[0].1;
        let own = centroids
            .get(from.index())
            .ok_or(IvfError::UnknownList { list: from })?;
        ordered.clear();
        ordered.extend(
            centroids
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != from.index())
                .map(|(index, centroid)| {
                    (
                        squared_distance(own, centroid).sqrt(),
                        ListId::new(index as u32),
                    )
                }),
        );
        ordered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        for &&(key, _, vector) in group {
            let distance = squared_distance(own, vector);
            let limit = reach(distance.sqrt());
            let mut best = (distance, from);
            for &(_, to) in ordered.iter().take_while(|(gap, _)| *gap <= limit) {
                let candidate = (squared_distance(&centroids[to.index()], vector), to);
                if nearer(candidate, best) {
                    best = candidate;
                }
            }
            if best.1 != from {
                moves.push(Move {
                    key,
                    from,
                    to: best.1,
                });
            }
        }
    }
    Ok(moves)
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use proptest::prelude::*;

    use super::*;
    use crate::ivf::{lists_for, skewed, Centroids};
    use crate::seeded::SeededStream;

    fn brute_nearest(centroids: &[[f32; D]], row: &[f32; D], excluding: Option<ListId>) -> ListId {
        let mut best = None;
        for (index, centroid) in centroids.iter().enumerate() {
            let id = ListId::new(index as u32);
            if Some(id) == excluding {
                continue;
            }
            let distance = squared_distance(row, centroid);
            if best.is_none_or(|(gap, _)| distance < gap) {
                best = Some((distance, id));
            }
        }
        best.unwrap().1
    }

    fn assert_summary(summary: &Recentred, members: &[(usize, &[f32; D])]) {
        // One part per million for comparisons of f32 results.
        let tolerance = 1e-6;
        let mut expected_mean = [0.0; D];
        for (index, want) in expected_mean.iter_mut().enumerate() {
            let total: f64 = members.iter().map(|(_, row)| f64::from(row[index])).sum();
            *want = (total / members.len() as f64) as f32;
            assert!((summary.centroid[index] - *want).abs() <= tolerance);
        }
        let max_distance = members
            .iter()
            .map(|(_, row)| {
                row.iter()
                    .zip(expected_mean)
                    .fold(0.0_f64, |norm, (&x, y)| {
                        norm.hypot(f64::from(x) - f64::from(y))
                    })
            })
            .fold(0.0, f64::max);
        assert!(
            (f64::from(summary.radius) - max_distance).abs() <= max_distance * f64::from(tolerance)
        );
    }

    fn on_axis(x: f32) -> [f32; D] {
        let mut row = [0.0; D];
        row[0] = x;
        row
    }

    proptest! {
        // Each case exercises the full sequence on a new seed.
        #![proptest_config(ProptestConfig::with_cases(4))]

        #[test]
        fn a_split_reassigns_only_rows_whose_nearest_centroid_changed(seed in any::<u64>()) {
            let mut stream = SeededStream::new("ivf split test", seed);
            // A half-size training sample leaves 120 held-out rows for assignment.
            let vectors = skewed(&mut stream, 240);
            let sample = &vectors[..vectors.len() / 2];
            // The existing skewed fixture trains one list per six sample rows.
            let target = NonZeroUsize::new(6).unwrap();
            let trained = Centroids::train(sample, lists_for(sample.len(), target), seed).unwrap();
            let mut members = vec![Vec::new(); trained.len()];
            let mut held = Vec::new();
            for (key, vector) in vectors.iter().enumerate() {
                let list = trained.nearest(vector);
                members[list.index()].push((key, vector));
                held.push(list);
            }

            let (index, overfull) = members.iter().enumerate().max_by_key(|(_, list)| list.len()).unwrap();
            let kept = ListId::new(index as u32);
            let added = ListId::new(trained.len() as u32);
            let coinciding = [(0, overfull[0].1), (1, overfull[0].1)];
            prop_assert_eq!(split(&trained.rows()[index], &coinciding), None);
            // Require a split in every case so the property cannot pass without one.
            let plan = split(&trained.rows()[index], overfull).expect("the largest list must split");
            let added_keys: HashSet<_> = plan.added_keys.iter().copied().collect();
            prop_assert_eq!(added_keys.len(), plan.added_keys.len());
            let (to_added, to_kept): (Vec<_>, Vec<_>) = overfull
                .iter()
                .copied()
                .partition(|(key, _)| added_keys.contains(key));
            prop_assert_eq!(to_added.len(), added_keys.len());
            prop_assert!(!to_added.is_empty() && !to_kept.is_empty());
            assert_summary(&plan.kept, &to_kept);
            assert_summary(&plan.added, &to_added);
            for &key in &plan.added_keys {
                held[key] = added;
            }

            let mut centroids = trained.rows().to_vec();
            centroids[index] = plan.kept.centroid;
            centroids.push(plan.added.centroid);
            let summaries: Vec<_> = members.iter().enumerate().filter(|(i, _)| *i != index).map(|(i, list)| {
                let centroid = &centroids[i];
                let radius = list
                    .iter()
                    .map(|(_, vector)| squared_distance(centroid, vector).sqrt())
                    .fold(0.0, f32::max);
                ListSummary { id: ListId::new(i as u32), centroid, radius, rows: list.len() }
            }).collect();
            let boundary = boundary_lists(&[&centroids[index], &centroids[added.index()]], &summaries, usize::MAX);
            let boundary_ids: HashSet<_> = boundary.lists.into_iter().collect();
            let input: Vec<_> = vectors.iter().enumerate().filter_map(|(key, vector)| {
                let list = held[key];
                (list == kept || list == added || boundary_ids.contains(&list)).then_some((key, list, vector))
            }).collect();
            let moves = reassign(&centroids, &input).unwrap();
            let by_key: HashMap<_, _> = moves.iter().map(|m| (m.key, m)).collect();
            prop_assert_eq!(by_key.len(), moves.len());
            let expected: Vec<_> = vectors.iter().map(|vector| brute_nearest(&centroids, vector, None)).collect();
            for (key, (&from, &to)) in held.iter().zip(&expected).enumerate() {
                let actual = by_key.get(&key).map(|m| **m);
                prop_assert_eq!(actual, (from != to).then_some(Move { key, from, to }));
            }
            for m in moves {
                held[m.key] = m.to;
            }
            prop_assert_eq!(held, expected);
        }

        #[test]
        fn a_capped_boundary_examines_the_nearest_lists_first(
            first_rows in 2_usize..=6,
            reservation in 0_usize..=12,
        ) {
            // Lists at +/-2 reach the changed centroid with radius 1, and
            // lists at +/-3 reach with radius 2. The far list and the empty
            // list do not qualify. List 1's rows tie between lists 0 and 1.
            let centroids = [0.0, -2.0, 2.0, -3.0, 3.0, 8.0, 0.5].map(on_axis);
            let summaries: Vec<_> = [(1.0, first_rows), (1.0, 3), (2.0, 1), (2.0, 1), (1.0, 1), (1.0, 0)]
                .into_iter().enumerate().map(|(index, (radius, rows))| ListSummary {
                    id: ListId::new((index + 1) as u32),
                    centroid: &centroids[index + 1],
                    radius,
                    rows,
                }).collect();
            let changed = [&centroids[0]];
            // Reverse the source order so equal distances exercise the id tie-break.
            let unsorted: Vec<_> = summaries.iter().rev().copied().collect();
            let full = boundary_lists(&changed, &unsorted, usize::MAX);
            prop_assert_eq!(&full.lists, &[1, 2, 3, 4].map(ListId::new));
            prop_assert_eq!(full.examined_rows, first_rows + 3 + 1 + 1);
            prop_assert_eq!(full.excluded_rows, 0);

            // Always cover a cap that cannot fit the first list and one that
            // fits it exactly, alongside a generated reservation.
            for cap in [first_rows - 1, first_rows, reservation] {
                let capped = boundary_lists(&changed, &unsorted, cap);
                prop_assert!(full.lists.starts_with(&capped.lists));
                prop_assert_eq!(capped.qualifying, full.lists.len());
                let examined: usize = capped.lists.iter().map(|id| summaries[id.index() - 1].rows).sum();
                prop_assert_eq!(capped.examined_rows, examined);
                prop_assert!(examined <= cap);
                prop_assert_eq!(examined + capped.excluded_rows, full.examined_rows);
                if let Some(next) = full.lists.get(capped.lists.len()) {
                    prop_assert!(summaries[next.index() - 1].rows > cap - examined);
                }
                let vectors = [-1.0, 1.0, -5.0, 5.0].map(on_axis);
                let input: Vec<_> = capped.lists.iter().flat_map(|&id| {
                    let index = id.index() - 1;
                    let vector = &vectors[index];
                    (0..summaries[index].rows).map(move |row| ((id, row), id, vector))
                }).collect();
                let moves = reassign(&centroids, &input).unwrap();
                if cap >= first_rows {
                    // The first list's equal-distance rows move to the lower id.
                    prop_assert_eq!(moves.iter().filter(|m| m.from == ListId::new(1)).count(), first_rows);
                }
                for m in moves {
                    let vector = &vectors[m.from.index() - 1];
                    let before = squared_distance(&centroids[m.from.index()], vector);
                    let after = squared_distance(&centroids[m.to.index()], vector);
                    prop_assert!(after < before || (after == before && m.to < m.from));
                    prop_assert_eq!(m.to, brute_nearest(&centroids, vector, None));
                }
            }
        }

        #[test]
        fn a_recentred_list_depends_only_on_its_remaining_members(
            seed in any::<u64>(),
            keep in proptest::collection::vec(any::<bool>(), 24),
        ) {
            let mut stream = SeededStream::new("ivf erasure test", seed);
            let vectors = skewed(&mut stream, keep.len());
            let mut remaining: Vec<_> = vectors.iter().enumerate().zip(keep).filter_map(|(member, keep)| {
                keep.then_some(member)
            }).collect();

            if let Some(result) = recentre(&remaining) {
                assert_summary(&result, &remaining);
                remaining.reverse();
                let reversed = recentre(&remaining).unwrap();
                assert_summary(&reversed, &remaining);
                // One part per million per f32 centroid lane.
                for (a, b) in result.centroid.iter().zip(&reversed.centroid) {
                    prop_assert!((a - b).abs() <= 1e-6);
                }
            } else {
                prop_assert!(remaining.is_empty());
            }
            prop_assert_eq!(recentre::<usize>(&[]), None);
        }
    }

    #[test]
    fn a_list_below_half_its_target_merges_into_its_nearest_neighbour() {
        // A target of ten gives exact half and double boundaries of five and twenty.
        let target = NonZeroUsize::new(10).unwrap();
        let band = Band::new(target);
        assert_eq!(band.target(), target);
        assert!(band.merges(3));
        assert!(band.merges(4));
        assert!(!band.merges(5));
        assert!(band.splits(21));
        assert!(!band.splits(20));
        // With an odd target, two rows are below half of five.
        let odd = Band::new(NonZeroUsize::new(5).unwrap());
        assert!(odd.merges(2));
        assert!(!odd.merges(3));
        assert!(!Band::new(NonZeroUsize::MAX).splits(usize::MAX));

        // The two neighbours are equidistant, so the lower list id wins.
        let centroids = [0.0, 4.0, -4.0].map(on_axis);
        let list = ListId::new(0);
        assert_eq!(nearest_neighbour(&centroids[..1], list), None);
        assert_eq!(
            nearest_neighbour(&centroids, list),
            Some(brute_nearest(&centroids, &centroids[0], Some(list)))
        );
        let vectors = [-1.0, 0.0, 1.0, 3.0, 5.0].map(on_axis);
        let members: Vec<_> = vectors.iter().enumerate().collect();
        let (a, b) = members.split_at(3);
        let merged = merge(a, b).unwrap();
        assert_eq!(merged, recentre(&members).unwrap());
        assert_summary(&merged, &members);
        assert_eq!(merge(a, &[]), recentre(a));
        assert_eq!(merge::<usize>(&[], &[]), None);
    }

    #[test]
    fn reassigning_a_row_of_an_unknown_list_is_refused() {
        let centroid = on_axis(0.0);
        let list = ListId::new(1);
        assert_eq!(
            reassign(&[centroid], &[(0, list, &centroid)]),
            Err(IvfError::UnknownList { list })
        );
    }
}
