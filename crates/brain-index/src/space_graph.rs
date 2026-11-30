//! A space's graph as ids and adjacency only — the `graph.hnsw` file (§2).
//!
//! A stock HNSW stores each vector beside its edges, so dumping one to disk
//! writes a plaintext copy of every embedding next to the ciphertext the row
//! store holds. That would make the graph a payload, and **I2**'s "no
//! plaintext payload in the snapshot set" and **I4**'s register both false.
//! So the graph is persisted as structure alone: node ids, each node's top
//! layer, and its neighbour lists per layer. Vectors are never written here;
//! a search reads them from the space's **resident view** — the vectors the
//! activation decrypts into anonymous memory — through [`ResidentVectors`].
//!
//! The graph is built in RAM with the ordinary [`HnswIndex`] (whose copy of
//! each vector is anonymous memory, never a file) and captured with
//! [`AdjacencyGraph::from_index`]; the builder is then dropped. A later
//! activation reads the file back and searches it without rebuilding.
//!
//! ## File format
//!
//! ```text
//! magic  "BRGRAPH1"            8 bytes
//! nodes  u32 LE                node count
//! entry  u32 LE                entry node (a node on the top layer)
//! per node, in node order:
//!   id     u128 BE             the memory id
//!   level  u8                  the node's top layer
//!   per layer 0..=level:
//!     n    u16 LE              neighbour count
//!     n × u32 LE               neighbour node indexes
//! crc    u32 LE                crc32c of every byte above
//! ```
//!
//! The file is written to a sibling temp file, fsynced and renamed, so a
//! crash leaves the previous file or the new one and never a torn one; the
//! checksum catches anything else, and a file that fails it is treated as
//! absent — the graph is derived and is rebuilt from rows.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::Write as _;
use std::path::Path;

use brain_core::MemoryId;

use crate::hnsw::HnswIndex;
use crate::params::VECTOR_DIM;

const MAGIC: &[u8; 8] = b"BRGRAPH1";

/// Why a `graph.hnsw` could not be read. Every variant means the same thing
/// to a caller — rebuild from rows — and is kept apart for the log line.
#[derive(Debug, thiserror::Error)]
pub enum SpaceGraphFileError {
    #[error("graph file I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("graph file corrupt: {0}")]
    Corrupt(&'static str),
}

/// One space's HNSW structure: ids and per-layer neighbour lists, no vectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjacencyGraph {
    ids: Vec<MemoryId>,
    /// `links[node][layer]` — the node's neighbours on that layer.
    links: Vec<Vec<Vec<u32>>>,
    entry: u32,
}

impl AdjacencyGraph {
    /// Capture the structure of a graph built in RAM. The vectors stay in
    /// `index`; nothing returned here holds one.
    #[must_use]
    pub fn from_index(index: &HnswIndex) -> Self {
        Self::capture(index).0
    }

    /// Capture a graph built in RAM as its structure and its resident view,
    /// so the builder can be dropped without the space losing its vectors.
    /// The view is anonymous memory; only the structure is ever written.
    #[must_use]
    pub fn capture(index: &HnswIndex) -> (Self, ResidentVectors) {
        let inner = index.inner().get_point_indexation();
        // hnsw_rs names a point by the data id it was inserted under, which
        // is the index's internal id; nodes here are numbered densely in the
        // order the points are visited.
        let mut node_of = std::collections::HashMap::new();
        let mut points = Vec::new();
        for point in inner {
            let Ok(internal) = u32::try_from(point.get_origin_id()) else {
                continue;
            };
            let Some(id) = index.id_map().lookup_reverse(internal) else {
                continue;
            };
            node_of.insert(point.get_origin_id(), node_of.len() as u32);
            points.push((id, point));
        }
        let mut ids = Vec::with_capacity(points.len());
        let mut links = Vec::with_capacity(points.len());
        let mut vectors = Vec::with_capacity(points.len());
        let mut entry = 0u32;
        let mut top = 0u8;
        for (node, (id, point)) in points.iter().enumerate() {
            let level = point.get_point_id().0;
            if node == 0 || level > top {
                top = level;
                entry = node as u32;
            }
            ids.push(*id);
            vectors.push(<[f32; VECTOR_DIM]>::try_from(point.get_v()).ok().map(|v| {
                let n = norm(&v);
                (Box::new(v), n)
            }));
            links.push(
                point
                    .get_neighborhood_id()
                    .into_iter()
                    .take(usize::from(level) + 1)
                    .map(|layer| {
                        layer
                            .into_iter()
                            .filter_map(|n| node_of.get(&n.get_origin_id()).copied())
                            .collect()
                    })
                    .collect(),
            );
        }
        (Self { ids, links, entry }, ResidentVectors { vectors })
    }

    /// Nodes in the graph.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The memory each node stands for, in node order — the order a
    /// [`ResidentVectors`] for this graph is built in.
    #[must_use]
    pub fn ids(&self) -> &[MemoryId] {
        &self.ids
    }

    /// Write the graph to `path`: temp file, fsync, rename, fsync the
    /// directory. No vector byte is written.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(16 + self.ids.len() * 64);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&(self.ids.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.entry.to_le_bytes());
        for (id, layers) in self.ids.iter().zip(&self.links) {
            buf.extend_from_slice(&id.raw().to_be_bytes());
            buf.push(u8::try_from(layers.len().saturating_sub(1)).unwrap_or(u8::MAX));
            for layer in layers {
                let n = u16::try_from(layer.len()).unwrap_or(u16::MAX);
                buf.extend_from_slice(&n.to_le_bytes());
                for neighbour in layer.iter().take(usize::from(n)) {
                    buf.extend_from_slice(&neighbour.to_le_bytes());
                }
            }
        }
        let crc = crc32c::crc32c(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        let tmp = path.with_extension("hnsw.tmp");
        {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&buf)?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        if let Some(dir) = path.parent() {
            std::fs::File::open(dir)?.sync_all()?;
        }
        Ok(())
    }

    /// Read a graph written by [`Self::write`].
    pub fn read(path: &Path) -> Result<Self, SpaceGraphFileError> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < MAGIC.len() + 12 || &bytes[..MAGIC.len()] != MAGIC {
            return Err(SpaceGraphFileError::Corrupt("bad magic"));
        }
        let (body, crc) = bytes.split_at(bytes.len() - 4);
        if crc32c::crc32c(body) != u32::from_le_bytes(crc.try_into().unwrap()) {
            return Err(SpaceGraphFileError::Corrupt("checksum mismatch"));
        }
        let mut cur = Cursor {
            bytes: body,
            at: MAGIC.len(),
        };
        let nodes = cur.u32()? as usize;
        let entry = cur.u32()?;
        let mut ids = Vec::with_capacity(nodes.min(body.len() / 17));
        let mut links = Vec::with_capacity(ids.capacity());
        for _ in 0..nodes {
            ids.push(MemoryId::from_raw(u128::from_be_bytes(
                cur.take(16)?.try_into().unwrap(),
            )));
            let level = cur.take(1)?[0];
            let mut layers = Vec::with_capacity(usize::from(level) + 1);
            for _ in 0..=level {
                let n = usize::from(u16::from_le_bytes(cur.take(2)?.try_into().unwrap()));
                let mut layer = Vec::with_capacity(n);
                for _ in 0..n {
                    let neighbour = cur.u32()?;
                    if neighbour as usize >= nodes {
                        return Err(SpaceGraphFileError::Corrupt("neighbour out of range"));
                    }
                    layer.push(neighbour);
                }
                layers.push(layer);
            }
            links.push(layers);
        }
        if cur.at != body.len() || (nodes > 0 && entry as usize >= nodes) {
            return Err(SpaceGraphFileError::Corrupt("trailing bytes or bad entry"));
        }
        Ok(Self { ids, links, entry })
    }

    /// The `k` best nodes for `query` that pass `filter`, as
    /// `(MemoryId, cosine)` strongest first. A node whose vector the
    /// resident view does not hold (its row is gone, or its subject erased)
    /// is neither scored nor walked through.
    pub fn search<F>(
        &self,
        vectors: &ResidentVectors,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: usize,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        let qn = norm(query);
        let score = |node: u32| vectors.cosine(node, query, qn);
        // The entry may have lost its vector; any scorable node on the
        // highest layer that has one is an equally valid start.
        let Some((mut cur, mut cur_s)) = std::iter::once(self.entry)
            .chain(0..self.ids.len() as u32)
            .find_map(|n| score(n).map(|s| (n, s)))
        else {
            return Vec::new();
        };
        let top = self.links[cur as usize].len().saturating_sub(1);
        for layer in (1..=top).rev() {
            loop {
                let mut moved = false;
                for &n in self.links[cur as usize].get(layer).into_iter().flatten() {
                    if let Some(s) = score(n) {
                        if s > cur_s {
                            (cur, cur_s, moved) = (n, s, true);
                        }
                    }
                }
                if !moved {
                    break;
                }
            }
        }

        let mut ef = ef.max(k);
        loop {
            let found = self.beam(cur, cur_s, ef, &score);
            let hits: Vec<(MemoryId, f32)> = found
                .into_iter()
                .map(|(n, s)| (self.ids[n as usize], s))
                .filter(|(id, _)| filter(*id))
                .take(k)
                .collect();
            if hits.len() >= k || ef >= self.ids.len() {
                return hits;
            }
            ef = ef.saturating_mul(2).min(self.ids.len());
        }
    }

    /// Layer-0 beam search from `start`, returning up to `ef` nodes
    /// strongest first.
    fn beam(
        &self,
        start: u32,
        start_s: f32,
        ef: usize,
        score: &dyn Fn(u32) -> Option<f32>,
    ) -> Vec<(u32, f32)> {
        let mut visited = vec![false; self.ids.len()];
        visited[start as usize] = true;
        let mut candidates = BinaryHeap::from([Scored(start_s, start)]);
        // Min-heap of the best `ef` so far, by score.
        let mut best = BinaryHeap::from([std::cmp::Reverse(Scored(start_s, start))]);
        while let Some(Scored(s, node)) = candidates.pop() {
            if best.len() >= ef && best.peek().is_some_and(|w| s < w.0 .0) {
                break;
            }
            for &n in self.links[node as usize].first().into_iter().flatten() {
                if std::mem::replace(&mut visited[n as usize], true) {
                    continue;
                }
                let Some(ns) = score(n) else { continue };
                if best.len() < ef || best.peek().is_some_and(|w| ns > w.0 .0) {
                    candidates.push(Scored(ns, n));
                    best.push(std::cmp::Reverse(Scored(ns, n)));
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        let mut out: Vec<(u32, f32)> = best.into_iter().map(|r| (r.0 .1, r.0 .0)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

/// A space's decrypted vectors, in an [`AdjacencyGraph`]'s node order — the
/// resident view an activation builds in anonymous memory. A node with no
/// vector (row gone, subject erased) is `None` and is skipped by a search.
#[derive(Debug, Default)]
pub struct ResidentVectors {
    vectors: Vec<Option<(Box<[f32; VECTOR_DIM]>, f32)>>,
}

impl ResidentVectors {
    /// Build the view by asking `vector_of` for each of `graph`'s nodes.
    pub fn build<F>(graph: &AdjacencyGraph, mut vector_of: F) -> Self
    where
        F: FnMut(MemoryId) -> Option<[f32; VECTOR_DIM]>,
    {
        Self {
            vectors: graph
                .ids
                .iter()
                .map(|id| vector_of(*id).map(|v| (Box::new(v), norm(&v))))
                .collect(),
        }
    }

    /// Nodes holding a vector.
    #[must_use]
    pub fn present(&self) -> usize {
        self.vectors.iter().filter(|v| v.is_some()).count()
    }

    /// Bytes the view holds resident.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.present() * (VECTOR_DIM * 4 + 4)
    }

    fn cosine(&self, node: u32, query: &[f32; VECTOR_DIM], qn: f32) -> Option<f32> {
        let (v, vn) = self.vectors.get(node as usize)?.as_ref()?;
        let dot: f32 = query.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let s = dot / (qn * vn);
        // Rounding can land a parallel pair a hair outside [-1, 1].
        s.is_finite().then_some(s.clamp(-1.0, 1.0))
    }
}

fn norm(v: &[f32; VECTOR_DIM]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// A score with a total order, for the heaps.
#[derive(Clone, Copy, PartialEq)]
struct Scored(f32, u32);
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], SpaceGraphFileError> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.bytes.len());
        let end = end.ok_or(SpaceGraphFileError::Corrupt("truncated"))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32, SpaceGraphFileError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::IndexParams;

    fn vector(seed: u64) -> [f32; VECTOR_DIM] {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2000) as f32 / 1000.0 - 1.0
        })
    }

    fn built(n: u64) -> (HnswIndex, Vec<(MemoryId, [f32; VECTOR_DIM])>) {
        let mut index =
            HnswIndex::with_capacity_hint(IndexParams::default_v1(), n as usize).unwrap();
        let rows: Vec<_> = (1..=n)
            .map(|i| (MemoryId::from_raw(u128::from(i) << 64 | 7), vector(i)))
            .collect();
        for (id, v) in &rows {
            index.insert(*id, v).unwrap();
        }
        (index, rows)
    }

    /// The file round-trips, holds no vector bytes, and searching it from a
    /// resident view finds what an exact scan finds.
    #[test]
    fn persisted_adjacency_round_trips_and_searches_like_an_exact_scan() {
        let (index, rows) = built(600);
        let (graph, captured) = AdjacencyGraph::capture(&index);
        assert_eq!(graph.len(), rows.len());
        assert_eq!(captured.present(), rows.len());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.hnsw");
        graph.write(&path).unwrap();
        let read = AdjacencyGraph::read(&path).unwrap();
        assert_eq!(read, graph);

        // No vector is in the file: not one component of any vector appears.
        let bytes = std::fs::read(&path).unwrap();
        let probe = rows[0].1[0].to_le_bytes();
        let probe2 = rows[0].1[1].to_le_bytes();
        let pair: Vec<u8> = probe.iter().chain(&probe2).copied().collect();
        assert!(!bytes.windows(8).any(|w| w == pair.as_slice()));

        let by_id: std::collections::HashMap<_, _> = rows.iter().copied().collect();
        let view = ResidentVectors::build(&read, |id| by_id.get(&id).copied());
        assert_eq!(view.present(), rows.len());

        let mut recall = 0usize;
        for q in 0..20u64 {
            let query = vector(10_000 + q);
            let qn = norm(&query);
            let mut exact: Vec<(MemoryId, f32)> = rows
                .iter()
                .map(|(id, v)| {
                    (
                        *id,
                        query.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() / (qn * norm(v)),
                    )
                })
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let got = read.search(&view, &query, 10, 64, |_| true);
            assert_eq!(got.len(), 10);
            recall += got
                .iter()
                .filter(|(id, _)| exact[..10].iter().any(|(e, _)| e == id))
                .count();
        }
        assert!(recall >= 190, "recall@10 over 20 queries was {recall}/200");
    }

    /// A node whose vector is gone is skipped, and a filter is honoured.
    #[test]
    fn missing_vectors_and_filters_are_honoured() {
        let (index, rows) = built(200);
        let graph = AdjacencyGraph::from_index(&index);
        let gone = rows[0].0;
        let by_id: std::collections::HashMap<_, _> = rows.iter().copied().collect();
        let view = ResidentVectors::build(&graph, |id| (id != gone).then(|| by_id[&id]));
        let hits = graph.search(&view, &rows[0].1, 5, 32, |_| true);
        assert!(hits.iter().all(|(id, _)| *id != gone));
        let banned = hits[0].0;
        let hits = graph.search(&view, &rows[0].1, 5, 32, |id| id != banned);
        assert!(hits.iter().all(|(id, _)| *id != banned && *id != gone));
        assert_eq!(hits.len(), 5);
    }

    /// A damaged file is refused, never half-read.
    #[test]
    fn a_damaged_file_is_refused() {
        let (index, _) = built(50);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.hnsw");
        AdjacencyGraph::from_index(&index).write(&path).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            AdjacencyGraph::read(&path),
            Err(SpaceGraphFileError::Corrupt(_))
        ));
    }
}
