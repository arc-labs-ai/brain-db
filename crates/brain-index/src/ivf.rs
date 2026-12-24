//! IVF centroids and nearest-centroid assignment by squared Euclidean distance.
//! For unit vectors, nearest by distance is also nearest by cosine.
//! List maintenance is provided by the pure kernels in [`maintain`].
//! The IVF centroid set owns only centroids. Membership and member vectors
//! are supplied by the caller for each maintenance operation.

use std::num::NonZeroUsize;

use crate::params::VECTOR_DIM;
use crate::seeded::SeededStream;

pub mod chunk;
pub mod maintain;

/// The derivation context of k-means++ seeding draws.
const TRAINING_CONTEXT: &str = "brain-index ivf k-means++ seeding";

/// Relative rounding allowance of a computed distance: a `VECTOR_DIM`-term
/// `f32` sum carries a relative error of at most `D * eps` (Higham, Accuracy
/// and Stability of Numerical Algorithms, §4.2). A pruning test widened by it
/// never drops a list that holds a strictly nearer centroid.
const DISTANCE_ROUNDING: f32 = VECTOR_DIM as f32 * f32::EPSILON;

/// Refusals of IVF training, assignment, and maintenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IvfError {
    #[error("centroids are trained on at least one sample row")]
    EmptySample,
    #[error("an IVF holds at least one centroid")]
    NoCentroids,
    #[error("vector lane {lane} is not finite")]
    NonFiniteLane { lane: usize },
    #[error("an IVF holds at most {max} lists")]
    TooManyLists { max: usize },
    #[error("unknown IVF list {}", list.get())]
    UnknownList { list: ListId },
}

/// One list of an IVF; ids are dense from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ListId(u32);

impl ListId {
    pub fn new(index: u32) -> Self {
        Self(index)
    }

    pub fn get(self) -> u32 {
        self.0
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// The squared Euclidean distance between two vectors.
pub fn squared_distance(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Lists for `rows` rows at `target` rows per list: `ceil(rows / target)`, at
/// least one.
pub fn lists_for(rows: usize, target: NonZeroUsize) -> NonZeroUsize {
    NonZeroUsize::new(rows.div_ceil(target.get())).unwrap_or(NonZeroUsize::MIN)
}

fn check_finite(vector: &[f32; VECTOR_DIM]) -> Result<(), IvfError> {
    match vector.iter().position(|lane| !lane.is_finite()) {
        Some(lane) => Err(IvfError::NonFiniteLane { lane }),
        None => Ok(()),
    }
}

/// The nearer of two (distance, list) pairs: smaller distance, then lower id.
fn nearer(a: (f32, ListId), b: (f32, ListId)) -> bool {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).is_lt()
}

fn nearest_of(rows: &[[f32; VECTOR_DIM]], vector: &[f32; VECTOR_DIM]) -> (f32, ListId) {
    let mut best = (f32::INFINITY, ListId(u32::MAX));
    for (index, row) in rows.iter().enumerate() {
        let candidate = (squared_distance(row, vector), ListId(index as u32));
        if nearer(candidate, best) {
            best = candidate;
        }
    }
    best
}

/// The centroids of an IVF's lists.
#[derive(Debug, Clone, PartialEq)]
pub struct Centroids {
    rows: Vec<[f32; VECTOR_DIM]>,
}

impl Centroids {
    /// Centroids from stored rows, refusing an empty or non-finite set.
    pub fn from_rows(rows: Vec<[f32; VECTOR_DIM]>) -> Result<Self, IvfError> {
        if rows.is_empty() {
            return Err(IvfError::NoCentroids);
        }
        if u32::try_from(rows.len()).is_err() {
            return Err(IvfError::TooManyLists {
                max: u32::MAX as usize,
            });
        }
        rows.iter().try_for_each(check_finite)?;
        Ok(Self { rows })
    }

    /// `lists` centroids fitted to `sample`: k-means++ seeding from `seed`,
    /// then Lloyd iterations until no row changes list. A row moves only to a
    /// strictly nearer centroid, so the within-list sum of squares strictly
    /// falls with every change and the iterations end. A sample with fewer
    /// distinct rows than `lists` yields one centroid per distinct row.
    ///
    /// Cost: O(sample * lists * D) per iteration.
    pub fn train(
        sample: &[[f32; VECTOR_DIM]],
        lists: NonZeroUsize,
        seed: u64,
    ) -> Result<Self, IvfError> {
        if sample.is_empty() {
            return Err(IvfError::EmptySample);
        }
        sample.iter().try_for_each(check_finite)?;
        let mut rows = seed_centroids(sample, lists.get(), seed);
        let mut assigned: Vec<usize> = sample
            .iter()
            .map(|v| nearest_of(&rows, v).1.index())
            .collect();
        loop {
            recompute_means(sample, &assigned, &mut rows);
            let mut changed = false;
            for (vector, list) in sample.iter().zip(assigned.iter_mut()) {
                let current = squared_distance(&rows[*list], vector);
                let (distance, best) = nearest_of(&rows, vector);
                if distance < current {
                    *list = best.index();
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self::from_rows(rows)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn rows(&self) -> &[[f32; VECTOR_DIM]] {
        &self.rows
    }

    /// The list whose centroid is nearest `vector` (ties to the lower id).
    pub fn nearest(&self, vector: &[f32; VECTOR_DIM]) -> ListId {
        nearest_of(&self.rows, vector).1
    }

    /// Every list with its centroid's squared distance to `query`, nearest
    /// first (ties to the lower id): the order a probe reads lists in.
    pub fn ranked(&self, query: &[f32; VECTOR_DIM]) -> Vec<(ListId, f32)> {
        let mut ranked: Vec<(ListId, f32)> = self
            .rows
            .iter()
            .enumerate()
            .map(|(index, row)| (ListId(index as u32), squared_distance(row, query)))
            .collect();
        ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        ranked
    }
}

/// k-means++ seeding: the first centroid uniformly, each next one with
/// probability proportional to its squared distance from the nearest chosen
/// (Arthur & Vassilvitskii, SODA'07). Stops early when every row coincides
/// with a chosen centroid.
fn seed_centroids(sample: &[[f32; VECTOR_DIM]], lists: usize, seed: u64) -> Vec<[f32; VECTOR_DIM]> {
    let mut stream = SeededStream::new(TRAINING_CONTEXT, seed);
    let mut rows = vec![sample[stream.next_index(sample.len())]];
    let mut nearest: Vec<f64> = sample
        .iter()
        .map(|v| f64::from(squared_distance(&rows[0], v)))
        .collect();
    while rows.len() < lists {
        let total: f64 = nearest.iter().sum();
        if total <= 0.0 {
            break;
        }
        let mut target = stream.next_unit() * total;
        let mut chosen = nearest.iter().rposition(|d| *d > 0.0).unwrap_or(0);
        for (index, distance) in nearest.iter().enumerate() {
            if *distance > 0.0 && target < *distance {
                chosen = index;
                break;
            }
            target -= distance;
        }
        let centroid = sample[chosen];
        for (distance, v) in nearest.iter_mut().zip(sample) {
            *distance = distance.min(f64::from(squared_distance(&centroid, v)));
        }
        rows.push(centroid);
    }
    rows
}

/// Each centroid becomes the mean of its assigned rows; a centroid with no
/// rows keeps its place.
fn recompute_means(
    sample: &[[f32; VECTOR_DIM]],
    assigned: &[usize],
    rows: &mut [[f32; VECTOR_DIM]],
) {
    let mut sums = vec![[0.0_f64; VECTOR_DIM]; rows.len()];
    let mut counts = vec![0_usize; rows.len()];
    for (vector, &list) in sample.iter().zip(assigned) {
        counts[list] += 1;
        for (sum, lane) in sums[list].iter_mut().zip(vector) {
            *sum += f64::from(*lane);
        }
    }
    for ((row, sum), count) in rows.iter_mut().zip(&sums).zip(&counts) {
        if *count > 0 {
            let count = *count as f64;
            for (lane, total) in row.iter_mut().zip(sum) {
                *lane = (total / count) as f32;
            }
        }
    }
}

/// A member that changed list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move<K> {
    pub key: K,
    pub from: ListId,
    pub to: ListId,
}

#[cfg(test)]
fn normal(stream: &mut SeededStream) -> f32 {
    let u = 1.0 - stream.next_unit();
    let v = stream.next_unit();
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

/// Unit vectors around a few anchors, the first anchor holding most rows,
/// so lists start unbalanced and must split.
#[cfg(test)]
fn skewed(stream: &mut SeededStream, rows: usize) -> Vec<[f32; VECTOR_DIM]> {
    // Four source clusters, with two out of every three rows from the first.
    let anchors: Vec<[f32; VECTOR_DIM]> = (0..4)
        .map(|_| std::array::from_fn(|_| normal(stream)))
        .collect();
    (0..rows)
        .map(|row| {
            let anchor = if row % 3 == 0 { row % anchors.len() } else { 0 };
            let mut v = anchors[anchor];
            // Noise has half the anchors' per-lane standard deviation.
            v.iter_mut().for_each(|lane| *lane += normal(stream) * 0.5);
            let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|lane| *lane /= length);
            v
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(4))]

        #[test]
        fn the_assignment_is_the_nearest_centroid(seed in any::<u64>()) {
            let mut stream = SeededStream::new("ivf assign test", seed);
            let rows = skewed(&mut stream, 120);
            let centroids = Centroids::train(&rows, NonZeroUsize::new(8).unwrap(), seed).unwrap();
            for row in &rows {
                let chosen = centroids.nearest(row);
                let ranked = centroids.ranked(row);
                prop_assert_eq!(ranked[0].0, chosen);
                for (id, distance) in &ranked {
                    let exact = squared_distance(&centroids.rows()[id.index()], row);
                    prop_assert!(exact >= ranked[0].1 && *distance == exact);
                }
            }
        }
    }

    #[test]
    fn training_refuses_an_empty_or_non_finite_sample() {
        let one = NonZeroUsize::MIN;
        assert_eq!(Centroids::train(&[], one, 0), Err(IvfError::EmptySample));
        let mut row = [0.0; VECTOR_DIM];
        row[3] = f32::INFINITY;
        assert_eq!(
            Centroids::train(&[row], one, 0),
            Err(IvfError::NonFiniteLane { lane: 3 })
        );
        assert_eq!(Centroids::from_rows(Vec::new()), Err(IvfError::NoCentroids));
    }

    #[test]
    fn a_sample_of_coinciding_rows_trains_one_centroid() {
        let rows = vec![[0.5; VECTOR_DIM]; 10];
        let centroids = Centroids::train(&rows, NonZeroUsize::new(4).unwrap(), 9).unwrap();
        assert_eq!(centroids.len(), 1);
    }

    #[test]
    fn lists_for_rounds_up_and_never_reaches_zero() {
        let ten = NonZeroUsize::new(10).unwrap();
        assert_eq!(lists_for(0, ten).get(), 1);
        assert_eq!(lists_for(10, ten).get(), 1);
        assert_eq!(lists_for(11, ten).get(), 2);
    }
}
