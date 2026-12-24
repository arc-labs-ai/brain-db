//! IVF building blocks: list centroids, nearest-centroid assignment, and list
//! maintenance by split and local reassignment (SPFresh's LIRE).
//!
//! Distances are squared Euclidean; for unit vectors the nearest centroid by
//! distance is the nearest by cosine.
//!
//! - [`Centroids::train`] fits centroids to a sample: k-means++ seeding, then
//!   Lloyd iterations until no sample row changes list.
//! - [`IvfLists`] holds members by list. Every member is listed under its
//!   nearest centroid (ties to the lower list id), and a list holding more
//!   than twice the target splits by 2-means into two lists. After a split
//!   only rows whose nearest centroid changed move, and only lists that may
//!   hold such rows are examined: the triangle inequality bounds which lists
//!   a new centroid can take rows from (SPFresh, Xu et al., SOSP'23,
//!   arXiv 2410.14452, §4 "LIRE").
//!
//! [`IvfLists`] keeps member vectors in memory: it is the reference model of
//! list maintenance, independent of where codes and vectors are stored.

use std::collections::HashMap;
use std::hash::Hash;
use std::num::NonZeroUsize;

use crate::params::VECTOR_DIM;
use crate::seeded::SeededStream;

pub mod chunk;

/// The derivation context of k-means++ seeding draws.
const TRAINING_CONTEXT: &str = "brain-index ivf k-means++ seeding";

/// Relative rounding allowance of a computed distance: a `VECTOR_DIM`-term
/// `f32` sum carries a relative error of at most `D * eps` (Higham, Accuracy
/// and Stability of Numerical Algorithms, §4.2). A pruning test widened by it
/// never drops a list that holds a strictly nearer centroid.
const DISTANCE_ROUNDING: f32 = VECTOR_DIM as f32 * f32::EPSILON;

/// Refusals of IVF training and assignment.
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

/// One list split: `list` keeps its id under one new centroid, `added` is the
/// list of the other, and `moved` lists every member that changed list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split<K> {
    pub list: ListId,
    pub added: ListId,
    pub moved: Vec<Move<K>>,
}

/// The outcome of an insert: the member's list after every split it caused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Insertion<K> {
    pub list: ListId,
    pub splits: Vec<Split<K>>,
}

#[derive(Debug, Clone)]
struct Member<K> {
    key: K,
    vector: Box<[f32; VECTOR_DIM]>,
}

#[derive(Debug, Clone)]
struct List<K> {
    members: Vec<Member<K>>,
    /// At least the largest member distance (Euclidean) from the centroid.
    radius: f32,
}

impl<K> List<K> {
    fn exact_radius(&self, centroid: &[f32; VECTOR_DIM]) -> f32 {
        self.members
            .iter()
            .map(|m| squared_distance(centroid, &m.vector).sqrt())
            .fold(0.0, f32::max)
    }
}

/// Members of an IVF by list, kept balanced by splits.
///
/// Invariants: every member is listed exactly once, under its nearest
/// centroid (ties to the lower id); a removed member is never listed; a list
/// holds at most twice the target unless all its members coincide.
#[derive(Debug, Clone)]
pub struct IvfLists<K> {
    centroids: Vec<[f32; VECTOR_DIM]>,
    lists: Vec<List<K>>,
    placed: HashMap<K, ListId>,
    target: NonZeroUsize,
}

impl<K: Copy + Eq + Hash> IvfLists<K> {
    /// Empty lists under `centroids`, splitting past twice `target` members.
    pub fn new(centroids: Centroids, target: NonZeroUsize) -> Self {
        let lists = centroids
            .rows
            .iter()
            .map(|_| List {
                members: Vec::new(),
                radius: 0.0,
            })
            .collect();
        Self {
            centroids: centroids.rows,
            lists,
            placed: HashMap::new(),
            target,
        }
    }

    pub fn len(&self) -> usize {
        self.placed.len()
    }

    pub fn is_empty(&self) -> bool {
        self.placed.is_empty()
    }

    pub fn list_count(&self) -> usize {
        self.lists.len()
    }

    pub fn target(&self) -> NonZeroUsize {
        self.target
    }

    pub fn centroids(&self) -> &[[f32; VECTOR_DIM]] {
        &self.centroids
    }

    /// The list `key` is filed under.
    pub fn list_of(&self, key: K) -> Option<ListId> {
        self.placed.get(&key).copied()
    }

    /// The keys filed under `list`.
    pub fn members(&self, list: ListId) -> impl Iterator<Item = K> + '_ {
        self.lists
            .get(list.index())
            .into_iter()
            .flat_map(|l| l.members.iter().map(|m| m.key))
    }

    /// An upper bound of the Euclidean distance from `list`'s centroid to any
    /// of its members: a probe skips the list when the query's distance to the
    /// centroid less this radius exceeds its current k-th distance.
    pub fn radius(&self, list: ListId) -> Option<f32> {
        self.lists.get(list.index()).map(|l| l.radius)
    }

    /// File `key` under its nearest centroid, replacing an earlier filing, and
    /// split every list the insert leaves past twice the target.
    pub fn insert(&mut self, key: K, vector: &[f32; VECTOR_DIM]) -> Result<Insertion<K>, IvfError> {
        check_finite(vector)?;
        self.remove(key);
        let (distance, list) = nearest_of(&self.centroids, vector);
        self.file(key, Box::new(*vector), list, distance.sqrt());
        let mut splits = Vec::new();
        let mut pending = vec![list];
        while let Some(candidate) = pending.pop() {
            if self.lists[candidate.index()].members.len() <= self.limit() {
                continue;
            }
            let Some(split) = self.split(candidate)? else {
                continue;
            };
            pending.extend(self.overfull_after(&split));
            splits.push(split);
        }
        let list = self.placed[&key];
        Ok(Insertion { list, splits })
    }

    /// Unfile `key`; `false` when it was not filed. O(list size).
    pub fn remove(&mut self, key: K) -> bool {
        let Some(list) = self.placed.remove(&key) else {
            return false;
        };
        let members = &mut self.lists[list.index()].members;
        if let Some(position) = members.iter().position(|m| m.key == key) {
            members.swap_remove(position);
        }
        true
    }

    /// The most members a list holds before it splits: twice the target.
    fn limit(&self) -> usize {
        self.target.get().saturating_mul(2)
    }

    fn file(&mut self, key: K, vector: Box<[f32; VECTOR_DIM]>, list: ListId, distance: f32) {
        let entry = &mut self.lists[list.index()];
        entry.radius = entry.radius.max(distance);
        entry.members.push(Member { key, vector });
        self.placed.insert(key, list);
    }

    fn overfull_after(&self, split: &Split<K>) -> Vec<ListId> {
        let mut touched: Vec<ListId> = split.moved.iter().map(|m| m.to).collect();
        touched.push(split.list);
        touched.push(split.added);
        touched.sort_unstable();
        touched.dedup();
        touched.retain(|l| self.lists[l.index()].members.len() > self.limit());
        touched
    }

    /// Split `list` by 2-means, then move every row whose nearest centroid the
    /// split changed. `None` when all the list's members coincide.
    fn split(&mut self, list: ListId) -> Result<Option<Split<K>>, IvfError> {
        let added =
            ListId(
                u32::try_from(self.lists.len()).map_err(|_| IvfError::TooManyLists {
                    max: u32::MAX as usize,
                })?,
            );
        let old_centroid = self.centroids[list.index()];
        let Some((first, second, sides)) =
            two_means(&self.lists[list.index()].members, &old_centroid)
        else {
            return Ok(None);
        };

        let members = std::mem::take(&mut self.lists[list.index()].members);
        self.centroids[list.index()] = first;
        self.centroids.push(second);
        self.lists.push(List {
            members: Vec::new(),
            radius: 0.0,
        });
        let mut moved = Vec::new();
        for (member, side) in members.into_iter().zip(sides) {
            let to = if side { added } else { list };
            if to != list {
                moved.push(Move {
                    key: member.key,
                    from: list,
                    to,
                });
                self.placed.insert(member.key, to);
            }
            self.lists[to.index()].members.push(member);
        }
        for id in [list, added] {
            let centroid = self.centroids[id.index()];
            let entry = &mut self.lists[id.index()];
            entry.radius = entry.exact_radius(&centroid);
        }

        let mut relocations = self.relocations_from_split_sides(list, added);
        relocations.extend(self.relocations_into_split_sides(list, added));
        for (key, from, to) in relocations {
            self.relocate(key, from, to);
            match moved.iter_mut().find(|m| m.key == key) {
                Some(earlier) => earlier.to = to,
                None => moved.push(Move { key, from, to }),
            }
        }
        moved.retain(|m| m.from != m.to);
        Ok(Some(Split { list, added, moved }))
    }

    /// Rows of the two split sides nearer another list. The old centroid was
    /// their nearest; with it gone any list may be. A row `v` at distance `r`
    /// from its side's centroid `c` can be nearer `b` only if
    /// `|b - c| <= 2r` (triangle inequality), so only those lists are scored.
    fn relocations_from_split_sides(
        &self,
        list: ListId,
        added: ListId,
    ) -> Vec<(K, ListId, ListId)> {
        let mut out = Vec::new();
        for side in [list, added] {
            let centroid = &self.centroids[side.index()];
            let mut reach: Vec<(f32, ListId)> = self
                .centroids
                .iter()
                .enumerate()
                .map(|(index, row)| (squared_distance(row, centroid).sqrt(), ListId(index as u32)))
                .collect();
            reach.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for member in &self.lists[side.index()].members {
                let own = squared_distance(centroid, &member.vector);
                let limit = 2.0 * own.sqrt() * (1.0 + DISTANCE_ROUNDING);
                let mut best = (own, side);
                for &(_, candidate) in reach.iter().take_while(|(gap, _)| *gap <= limit) {
                    let distance =
                        squared_distance(&self.centroids[candidate.index()], &member.vector);
                    if nearer((distance, candidate), best) {
                        best = (distance, candidate);
                    }
                }
                if best.1 != side {
                    out.push((member.key, side, best.1));
                }
            }
        }
        out
    }

    /// Rows of other lists nearer a split side's centroid. Nothing else
    /// changed for them, so only the two new centroids can take them, and a
    /// list `b` of radius `R` can hold a row nearer `c` only if
    /// `|b - c| <= 2R`.
    fn relocations_into_split_sides(
        &self,
        list: ListId,
        added: ListId,
    ) -> Vec<(K, ListId, ListId)> {
        let sides = [list, added];
        let mut out = Vec::new();
        for (index, other) in self.lists.iter().enumerate() {
            let id = ListId(index as u32);
            if sides.contains(&id) || other.members.is_empty() {
                continue;
            }
            let centroid = &self.centroids[index];
            let limit = 2.0 * other.radius * (1.0 + DISTANCE_ROUNDING);
            let reachable: Vec<ListId> = sides
                .into_iter()
                .filter(|side| {
                    squared_distance(&self.centroids[side.index()], centroid).sqrt() <= limit
                })
                .collect();
            if reachable.is_empty() {
                continue;
            }
            for member in &other.members {
                let mut best = (squared_distance(centroid, &member.vector), id);
                for &side in &reachable {
                    let distance = squared_distance(&self.centroids[side.index()], &member.vector);
                    if nearer((distance, side), best) {
                        best = (distance, side);
                    }
                }
                if best.1 != id {
                    out.push((member.key, id, best.1));
                }
            }
        }
        out
    }

    fn relocate(&mut self, key: K, from: ListId, to: ListId) {
        let members = &mut self.lists[from.index()].members;
        let Some(position) = members.iter().position(|m| m.key == key) else {
            return;
        };
        let member = members.swap_remove(position);
        let distance = squared_distance(&self.centroids[to.index()], &member.vector).sqrt();
        self.file(member.key, member.vector, to, distance);
    }
}

/// 2-means over `members`: seeded with the member farthest from `centroid`
/// and the member farthest from that one, then Lloyd iterations in which a
/// row changes side only for a strictly nearer centroid, so they end. Returns
/// both centroids and each member's side (`true` for the second), or `None`
/// when the members coincide or a side empties.
fn two_means<K>(
    members: &[Member<K>],
    centroid: &[f32; VECTOR_DIM],
) -> Option<([f32; VECTOR_DIM], [f32; VECTOR_DIM], Vec<bool>)> {
    let farthest = |from: &[f32; VECTOR_DIM]| {
        members
            .iter()
            .map(|m| (squared_distance(from, &m.vector), &m.vector))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, v)| **v)
    };
    let mut first = farthest(centroid)?;
    let mut second = farthest(&first)?;
    if squared_distance(&first, &second) == 0.0 {
        return None;
    }
    let mut sides: Vec<bool> = members
        .iter()
        .map(|m| squared_distance(&second, &m.vector) < squared_distance(&first, &m.vector))
        .collect();
    loop {
        let (mut sum_a, mut sum_b) = ([0.0_f64; VECTOR_DIM], [0.0_f64; VECTOR_DIM]);
        let (mut count_a, mut count_b) = (0_usize, 0_usize);
        for (member, &side) in members.iter().zip(&sides) {
            let (sum, count) = if side {
                (&mut sum_b, &mut count_b)
            } else {
                (&mut sum_a, &mut count_a)
            };
            *count += 1;
            for (s, lane) in sum.iter_mut().zip(member.vector.iter()) {
                *s += f64::from(*lane);
            }
        }
        if count_a == 0 || count_b == 0 {
            return None;
        }
        for (row, (sum, count)) in [
            (&mut first, (&sum_a, count_a)),
            (&mut second, (&sum_b, count_b)),
        ] {
            for (lane, total) in row.iter_mut().zip(sum) {
                *lane = (total / count as f64) as f32;
            }
        }
        let mut changed = false;
        for (member, side) in members.iter().zip(sides.iter_mut()) {
            let to_first = squared_distance(&first, &member.vector);
            let to_second = squared_distance(&second, &member.vector);
            let flip = if *side {
                to_first < to_second
            } else {
                to_second < to_first
            };
            if flip {
                *side = !*side;
                changed = true;
            }
        }
        if !changed {
            return Some((first, second, sides));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn normal(stream: &mut SeededStream) -> f32 {
        let u = 1.0 - stream.next_unit();
        let v = stream.next_unit();
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    /// Unit vectors around a few anchors, the first anchor holding most rows,
    /// so lists start unbalanced and must split.
    fn skewed(stream: &mut SeededStream, rows: usize) -> Vec<[f32; VECTOR_DIM]> {
        let anchors: Vec<[f32; VECTOR_DIM]> = (0..4)
            .map(|_| std::array::from_fn(|_| normal(stream)))
            .collect();
        (0..rows)
            .map(|row| {
                let anchor = if row % 3 == 0 { row % anchors.len() } else { 0 };
                let mut v = anchors[anchor];
                v.iter_mut().for_each(|lane| *lane += normal(stream) * 0.5);
                let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|lane| *lane /= length);
                v
            })
            .collect()
    }

    fn assert_every_member_at_its_nearest(lists: &IvfLists<u32>, rows: &[[f32; VECTOR_DIM]]) {
        let mut listed = 0;
        for index in 0..lists.list_count() {
            let id = ListId::new(index as u32);
            for key in lists.members(id) {
                listed += 1;
                assert_eq!(lists.list_of(key), Some(id));
                assert_eq!(
                    nearest_of(lists.centroids(), &rows[key as usize]).1,
                    id,
                    "row {key} is not listed under its nearest centroid"
                );
            }
        }
        assert_eq!(
            listed,
            lists.len(),
            "a member is listed twice or not at all"
        );
    }

    fn built(seed: u64, rows: &[[f32; VECTOR_DIM]], target: usize) -> IvfLists<u32> {
        let target = NonZeroUsize::new(target).unwrap();
        let sample = &rows[..rows.len() / 2];
        let centroids = Centroids::train(sample, lists_for(sample.len(), target), seed).unwrap();
        IvfLists::new(centroids, target)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(4))]

        #[test]
        fn balanced_lists_stay_within_twice_the_target(seed in any::<u64>(), target in 4_usize..24) {
            let mut stream = SeededStream::new("ivf balance test", seed);
            let rows = skewed(&mut stream, 320);
            let mut lists = built(seed, &rows, target);
            for (key, row) in rows.iter().enumerate() {
                lists.insert(key as u32, row).unwrap();
            }
            for index in 0..lists.list_count() {
                let held = lists.members(ListId::new(index as u32)).count();
                prop_assert!(held <= 2 * target, "list {index} holds {held} past {}", 2 * target);
            }
            assert_every_member_at_its_nearest(&lists, &rows);
        }

        #[test]
        fn a_split_reassigns_only_rows_whose_nearest_centroid_changed(seed in any::<u64>()) {
            let mut stream = SeededStream::new("ivf split test", seed);
            let rows = skewed(&mut stream, 240);
            let mut lists = built(seed, &rows, 6);
            let mut splits_seen = 0;
            for (key, row) in rows.iter().enumerate() {
                let before: HashMap<u32, ListId> =
                    (0..key as u32).map(|k| (k, lists.list_of(k).unwrap())).collect();
                let insertion = lists.insert(key as u32, row).unwrap();
                splits_seen += insertion.splits.len();
                let mut moved: HashMap<u32, ListId> = HashMap::new();
                for split in &insertion.splits {
                    for m in &split.moved {
                        moved.insert(m.key, m.to);
                    }
                }
                for (k, was) in &before {
                    let now = lists.list_of(*k).unwrap();
                    prop_assert_eq!(now != *was, moved.contains_key(k), "row {} moved without being reported, or the reverse", k);
                }
                // Without a split no centroid changed, so the previous check of
                // every row's nearest centroid still holds.
                if !insertion.splits.is_empty() {
                    assert_every_member_at_its_nearest(&lists, &rows);
                }
            }
            prop_assert!(splits_seen > 0, "the skewed rows never split a list");
        }

        #[test]
        fn a_split_preserves_every_member(seed in any::<u64>()) {
            let mut stream = SeededStream::new("ivf preserve test", seed);
            let rows = skewed(&mut stream, 240);
            let mut lists = built(seed, &rows, 5);
            for (key, row) in rows.iter().enumerate() {
                lists.insert(key as u32, row).unwrap();
                prop_assert_eq!(lists.len(), key + 1);
            }
            let mut all: Vec<u32> = (0..lists.list_count())
                .flat_map(|i| lists.members(ListId::new(i as u32)).collect::<Vec<_>>())
                .collect();
            all.sort_unstable();
            prop_assert_eq!(all, (0..rows.len() as u32).collect::<Vec<_>>());
        }

        #[test]
        fn a_removed_member_is_never_listed(seed in any::<u64>()) {
            let mut stream = SeededStream::new("ivf remove test", seed);
            let rows = skewed(&mut stream, 240);
            let mut lists = built(seed, &rows, 5);
            let mut removed = Vec::new();
            for (key, row) in rows.iter().enumerate() {
                lists.insert(key as u32, row).unwrap();
                if stream.next_index(3) == 0 {
                    let victim = stream.next_index(key + 1) as u32;
                    if lists.remove(victim) {
                        removed.push(victim);
                    }
                }
            }
            for victim in &removed {
                prop_assert_eq!(lists.list_of(*victim), None);
                for index in 0..lists.list_count() {
                    prop_assert!(lists.members(ListId::new(index as u32)).all(|k| k != *victim));
                }
            }
            prop_assert_eq!(lists.len(), rows.len() - removed.len());
            assert_every_member_at_its_nearest(&lists, &rows);
        }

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
    fn a_list_of_coinciding_members_stays_whole() {
        let centroids = Centroids::from_rows(vec![[0.0; VECTOR_DIM]]).unwrap();
        let mut lists = IvfLists::new(centroids, NonZeroUsize::MIN);
        for key in 0..5_u32 {
            let insertion = lists.insert(key, &[1.0; VECTOR_DIM]).unwrap();
            assert!(insertion.splits.is_empty());
        }
        assert_eq!(lists.list_count(), 1);
        assert_eq!(lists.members(ListId::new(0)).count(), 5);
    }

    #[test]
    fn reinserting_a_key_files_it_once() {
        let centroids = Centroids::from_rows(vec![[0.0; VECTOR_DIM], [1.0; VECTOR_DIM]]).unwrap();
        let mut lists = IvfLists::new(centroids, NonZeroUsize::new(8).unwrap());
        lists.insert(7_u32, &[0.1; VECTOR_DIM]).unwrap();
        let insertion = lists.insert(7_u32, &[0.9; VECTOR_DIM]).unwrap();
        assert_eq!(insertion.list, ListId::new(1));
        assert_eq!(lists.len(), 1);
        assert_eq!(lists.members(ListId::new(0)).count(), 0);
    }

    #[test]
    fn lists_for_rounds_up_and_never_reaches_zero() {
        let ten = NonZeroUsize::new(10).unwrap();
        assert_eq!(lists_for(0, ten).get(), 1);
        assert_eq!(lists_for(10, ten).get(), 1);
        assert_eq!(lists_for(11, ten).get(), 2);
    }
}
