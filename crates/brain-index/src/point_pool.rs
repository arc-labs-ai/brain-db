//! One space's pool of derived vectors — HyPE questions, statement
//! embeddings, statement question-bridge questions, or entity embeddings.
//!
//! These lanes used to be four shard-wide HNSW pools holding every tenant's
//! points, which made one tenant's corpus shape another's walk and left an
//! erased subject's points reachable (§2 lists them as defects). A pool is
//! now per space and holds only that space's points, loaded from the space's
//! own durable rows; dropping a space's pools drops nothing durable.
//!
//! A point carries an `owner` (the memory, statement or entity it belongs
//! to) and a `tag` (a slot, or `0` when the lane has none). Several points may
//! share an owner, and a search answers with the best score per
//! `(owner, tag)`.
//!
//! At or below [`POOL_EXACT_MAX`] live points a search is an exact scan —
//! the brute-force tier the memory lane uses. Above it, [`PointPool::warm`]
//! folds the points into an HNSW graph a step at a time (the caller's
//! background pass, never a query), and searches use the graph once it holds
//! every point.

use std::collections::HashMap;

use brain_core::MemoryId;

use crate::hnsw::HnswIndex;
use crate::params::{IndexParams, VECTOR_DIM};

/// Live points at or below which a pool is searched by exact scan.
pub const POOL_EXACT_MAX: usize = 20_000;

struct Point {
    owner: [u8; 16],
    tag: u8,
    vector: Box<[f32; VECTOR_DIM]>,
    norm: f32,
    live: bool,
}

/// One space's points for one lane. See the module docs.
pub struct PointPool {
    /// Live points at or below which searches scan exactly.
    exact_max: usize,
    points: Vec<Point>,
    by_owner: HashMap<[u8; 16], Vec<u32>>,
    live: usize,
    /// The graph over `points[..folded]`, once the pool is above the exact
    /// tier. A node's key is its point index.
    graph: Option<HnswIndex>,
    folded: usize,
}

impl std::fmt::Debug for PointPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PointPool")
            .field("points", &self.points.len())
            .field("live", &self.live)
            .field("graph", &self.graph.as_ref().map(HnswIndex::len))
            .finish()
    }
}

impl Default for PointPool {
    fn default() -> Self {
        Self::with_exact_max(POOL_EXACT_MAX)
    }
}

impl PointPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A pool whose exact tier ends at `exact_max` live points.
    #[must_use]
    pub fn with_exact_max(exact_max: usize) -> Self {
        Self {
            exact_max,
            points: Vec::new(),
            by_owner: HashMap::new(),
            live: 0,
            graph: None,
            folded: 0,
        }
    }

    /// Live points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Whether `owner` has at least one live point.
    #[must_use]
    pub fn contains_owner(&self, owner: &[u8; 16]) -> bool {
        self.by_owner.get(owner).is_some_and(|ids| !ids.is_empty())
    }

    /// Bytes the pool holds resident: its vectors, and the graph's copy of
    /// them while one is built.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let per = VECTOR_DIM * 4 + 64;
        self.points.len() * per + self.graph.as_ref().map_or(0, |g| g.len() * (per + 512))
    }

    /// Add one point.
    pub fn insert(&mut self, owner: [u8; 16], tag: u8, vector: &[f32; VECTOR_DIM]) {
        let index = self.points.len() as u32;
        self.points.push(Point {
            owner,
            tag,
            vector: Box::new(*vector),
            norm: norm(vector),
            live: true,
        });
        self.by_owner.entry(owner).or_default().push(index);
        self.live += 1;
    }

    /// Retire every point `owner` holds. Returns how many went.
    pub fn remove_owner(&mut self, owner: &[u8; 16]) -> usize {
        let Some(ids) = self.by_owner.remove(owner) else {
            return 0;
        };
        let mut removed = 0;
        for id in ids {
            let point = &mut self.points[id as usize];
            if std::mem::replace(&mut point.live, false) {
                removed += 1;
                if let Some(graph) = self.graph.as_mut() {
                    let _ = graph.mark_tombstoned(MemoryId::from_raw(u128::from(id)));
                }
            }
        }
        self.live -= removed;
        // More dead than live: compact, which drops the graph; the next
        // warm pass rebuilds it over the survivors.
        if self.points.len() > 64 && self.live * 2 < self.points.len() {
            self.compact();
        }
        removed
    }

    /// Replace `owner`'s points with `points`.
    pub fn replace_owner(&mut self, owner: [u8; 16], points: &[(u8, [f32; VECTOR_DIM])]) {
        self.remove_owner(&owner);
        for (tag, vector) in points {
            self.insert(owner, *tag, vector);
        }
    }

    fn compact(&mut self) {
        let points: Vec<Point> = std::mem::take(&mut self.points)
            .into_iter()
            .filter(|p| p.live)
            .collect();
        self.by_owner.clear();
        for (index, point) in points.iter().enumerate() {
            self.by_owner
                .entry(point.owner)
                .or_default()
                .push(index as u32);
        }
        self.points = points;
        self.graph = None;
        self.folded = 0;
    }

    /// Whether a background pass has graph work to do here.
    #[must_use]
    pub fn needs_warm(&self) -> bool {
        self.live > self.exact_max && self.folded < self.points.len()
    }

    /// Fold up to `budget` points into the graph. Returns how many were
    /// folded; `0` means there is nothing to do.
    pub fn warm(&mut self, budget: usize, params: IndexParams) -> usize {
        if !self.needs_warm() {
            return 0;
        }
        if self.graph.is_none() {
            match HnswIndex::with_capacity_hint(params, self.points.len()) {
                Ok(graph) => self.graph = Some(graph),
                Err(_) => return 0,
            }
        }
        let graph = self.graph.as_mut().expect("just ensured");
        let mut done = 0;
        while done < budget && self.folded < self.points.len() {
            let index = self.folded;
            let point = &self.points[index];
            let key = MemoryId::from_raw(index as u128);
            if graph.insert(key, &point.vector).is_err() {
                return done;
            }
            if !point.live {
                let _ = graph.mark_tombstoned(key);
            }
            self.folded += 1;
            done += 1;
        }
        done
    }

    /// The `k` best `(owner, tag)` groups for `query` among owners `filter`
    /// admits, as `(owner, tag, cosine)` strongest first. Exact at or below
    /// the tier, and above it until the graph holds every point.
    pub fn search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: usize,
        filter: F,
    ) -> Vec<([u8; 16], u8, f32)>
    where
        F: Fn(&[u8; 16]) -> bool,
    {
        if k == 0 || self.live == 0 {
            return Vec::new();
        }
        let qn = norm(query);
        let mut best: HashMap<([u8; 16], u8), f32> = HashMap::new();
        fn keep(best: &mut HashMap<([u8; 16], u8), f32>, p: &Point, score: f32) {
            let slot = best.entry((p.owner, p.tag)).or_insert(f32::NEG_INFINITY);
            if score > *slot {
                *slot = score;
            }
        }
        match self.graph.as_ref() {
            Some(graph) if self.folded == self.points.len() => {
                let mut fetch = k.saturating_mul(4).min(self.live);
                loop {
                    best.clear();
                    let hits = graph.search(query, fetch, Some(ef.max(fetch)), |id| {
                        let p = &self.points[id.raw() as usize];
                        p.live && filter(&p.owner)
                    });
                    for (id, score) in hits {
                        keep(
                            &mut best,
                            &self.points[id.raw() as usize],
                            score.clamp(-1.0, 1.0),
                        );
                    }
                    if best.len() >= k || fetch >= self.live {
                        break;
                    }
                    fetch = fetch.saturating_mul(2).min(self.live);
                }
            }
            _ => {
                for p in self.points.iter().filter(|p| p.live && filter(&p.owner)) {
                    let dot: f32 = query.iter().zip(p.vector.iter()).map(|(a, b)| a * b).sum();
                    let score = dot / (qn * p.norm);
                    if score.is_finite() {
                        keep(&mut best, p, score.clamp(-1.0, 1.0));
                    }
                }
            }
        }
        let mut out: Vec<([u8; 16], u8, f32)> = best
            .into_iter()
            .map(|((owner, tag), score)| (owner, tag, score))
            .collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        out.truncate(k);
        out
    }
}

fn norm(v: &[f32; VECTOR_DIM]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(seed: u64) -> [f32; VECTOR_DIM] {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2000) as f32 / 1000.0 - 1.0
        })
    }

    fn owner(n: u64) -> [u8; 16] {
        u128::from(n).to_be_bytes()
    }

    #[test]
    fn exact_search_groups_by_owner_and_tag_and_honours_removal_and_filter() {
        let mut pool = PointPool::new();
        pool.insert(owner(1), 0, &vector(1));
        pool.insert(owner(1), 0, &vector(2));
        pool.insert(owner(1), 1, &vector(3));
        pool.insert(owner(2), 0, &vector(4));
        let hits = pool.search(&vector(2), 10, 64, |_| true);
        assert_eq!(hits.len(), 3, "one hit per (owner, tag): {hits:?}");
        assert_eq!((hits[0].0, hits[0].1), (owner(1), 0));
        assert!((hits[0].2 - 1.0).abs() < 1e-5);

        let hits = pool.search(&vector(2), 10, 64, |o| *o != owner(1));
        assert!(hits.iter().all(|h| h.0 == owner(2)));

        assert_eq!(pool.remove_owner(&owner(1)), 3);
        assert_eq!(pool.len(), 1);
        assert!(!pool.contains_owner(&owner(1)));
        let hits = pool.search(&vector(2), 10, 64, |_| true);
        assert!(hits.iter().all(|h| h.0 == owner(2)));
    }

    /// Above the tier the graph takes over once warmed, and finds what the
    /// exact scan finds.
    #[test]
    fn a_pool_above_the_tier_is_served_by_its_graph_once_warmed() {
        let mut pool = PointPool::with_exact_max(300);
        let n = 350u64;
        for i in 1..=n {
            pool.insert(owner(i), 0, &vector(i));
        }
        let exact = pool.search(&vector(7), 5, 64, |_| true);
        assert_eq!(exact[0].0, owner(7));
        assert!(pool.needs_warm());
        let mut total = 0;
        loop {
            let done = pool.warm(4096, IndexParams::default_v1());
            if done == 0 {
                break;
            }
            total += done;
        }
        assert_eq!(total as u64, n);
        assert!(!pool.needs_warm());
        let graph = pool.search(&vector(7), 5, 64, |_| true);
        assert_eq!(graph[0].0, owner(7), "the graph must find the exact match");
        pool.remove_owner(&owner(7));
        let graph = pool.search(&vector(7), 5, 64, |_| true);
        assert!(
            graph.iter().all(|h| h.0 != owner(7)),
            "a removed owner never surfaces"
        );
    }
}
