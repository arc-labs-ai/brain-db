use super::*;
use crate::flat::cosine;

/// A deterministic stream of standard normal draws (splitmix64, Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // The top 53 bits, shifted into (0, 1].
        ((z >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
    }

    fn draw(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }

    fn unit(&mut self) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v.iter_mut().for_each(|x| *x = self.draw());
        normalise(v)
    }

    /// `center` plus noise of expected length `spread`, normalised.
    fn near(&mut self, center: &[f32; VECTOR_DIM], spread: f32) -> [f32; VECTOR_DIM] {
        let scale = spread / (VECTOR_DIM as f32).sqrt();
        let mut v = *center;
        v.iter_mut().for_each(|x| *x += scale * self.draw());
        normalise(v)
    }
}

fn normalise(mut v: [f32; VECTOR_DIM]) -> [f32; VECTOR_DIM] {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn id(n: u64) -> MemoryId {
    MemoryId::from_be_bytes(u128::from(n).to_be_bytes())
}

/// The `k` ids of `ids` with the highest exact cosine to `query`.
fn exact_top(
    rows: &[(MemoryId, [f32; VECTOR_DIM])],
    ids: impl IntoIterator<Item = MemoryId>,
    query: &[f32; VECTOR_DIM],
    k: usize,
) -> Vec<MemoryId> {
    let mut scored: Vec<(f32, MemoryId)> = ids
        .into_iter()
        .map(|id| {
            let n = u64::try_from(u128::from_be_bytes(id.to_be_bytes())).unwrap();
            let vector = &rows[n as usize].1;
            (cosine(query, vector).unwrap(), id)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.truncate(k);
    scored.into_iter().map(|(_, id)| id).collect()
}

/// A generated set where half the rows crowd ten clusters of noise length `spread` around random
/// centres and the rest are uniform directions, with `queries` cues near the cluster centres and
/// every fourth one a stored row.
struct ClusteredSet {
    rows: Vec<(MemoryId, [f32; VECTOR_DIM])>,
    queries: Vec<[f32; VECTOR_DIM]>,
}

impl ClusteredSet {
    fn new(rows: u64, spread: f32, queries: usize) -> Self {
        let mut normal = Normal(0x5EED);
        let centers: Vec<_> = (0..10).map(|_| normal.unit()).collect();
        let rows: Vec<(MemoryId, [f32; VECTOR_DIM])> = (0..rows)
            .map(|n| {
                let vector = if n % 2 == 0 {
                    normal.near(&centers[(n / 2 % 10) as usize], spread)
                } else {
                    normal.unit()
                };
                (id(n), vector)
            })
            .collect();
        let queries = (0..queries)
            .map(|q| {
                if q % 4 == 3 {
                    rows[q * 37 % rows.len()].1
                } else {
                    normal.near(&centers[q % 10], spread)
                }
            })
            .collect();
        Self { rows, queries }
    }

    /// The graph of the rows' codes at `bits` per lane, inserted in batches of a resident
    /// build step on `workers` threads.
    fn graph(&self, params: IndexParams, bits: u8, workers: usize) -> CompactHnsw {
        let mut graph =
            CompactHnsw::with_code_bits(params, 7, CodeBits::new(bits).unwrap()).unwrap();
        let workers = NonZeroUsize::new(workers).unwrap();
        for step in self.rows.chunks(512) {
            let batch: Vec<_> = step.iter().map(|(id, vector)| (*id, vector)).collect();
            for inserted in graph.insert_batch(&batch, workers) {
                inserted.unwrap();
            }
        }
        graph
    }

    /// Recall@`k` of every probe re-scored exactly against the exact top `k`, and the rows
    /// each probe returned for re-scoring.
    fn probe(&self, graph: &CompactHnsw, k: NonZeroUsize) -> (f64, Vec<usize>) {
        let mut found = 0;
        let mut rescored = Vec::new();
        for query in &self.queries {
            let truth = exact_top(
                &self.rows,
                self.rows.iter().map(|(id, _)| *id),
                query,
                k.get(),
            );
            let probed = graph.probe(query, k);
            rescored.push(probed.len());
            let ranked = exact_top(&self.rows, probed, query, k.get());
            found += truth.iter().filter(|id| ranked.contains(id)).count();
        }
        let recall = found as f64 / (self.queries.len() * k.get()) as f64;
        (recall, rescored)
    }
}

/// A narrower graph with the default beams, so debug builds insert quickly where the graph's own
/// recall is not under test.
fn narrow() -> IndexParams {
    IndexParams {
        m: 8,
        ef_construction: 50,
        ..IndexParams::default()
    }
}

/// Three thousand rows, half in ten clusters of noise length 0.5: each cluster holds 150 rows,
/// past twice the default beam, and its rows lie nearly equidistant from a cue near its centre.
fn clustered_set() -> ClusteredSet {
    ClusteredSet::new(3_000, 0.5, 20)
}

/// The clustered set and its graph of eight-bit codes at the default parameters, inserted by four
/// threads, built once for the tests that read it.
fn clustered() -> &'static (ClusteredSet, CompactHnsw) {
    static CLUSTERED: std::sync::OnceLock<(ClusteredSet, CompactHnsw)> = std::sync::OnceLock::new();
    CLUSTERED.get_or_init(|| {
        let set = clustered_set();
        let graph = set.graph(IndexParams::default(), NODE_CODE_BITS, 4);
        (set, graph)
    })
}

/// A generated set of near-ties: for each of `cues` random cues, `4·k` rows whose exact cosine
/// distance to it is spread evenly over twice the half-width of an eight-bit code, so every
/// row's interval overlaps the k-th nearest row's and the estimates' error is as wide as the
/// band; and `background` uniform directions. Each band row is the cue turned by its angle
/// toward its own random orthogonal direction.
fn near_ties(k: usize, cues: usize, background: usize) -> ClusteredSet {
    let mut normal = Normal(0x71E5);
    let width = {
        let mut unit = normal.unit();
        Rotation::from_seed(7).apply(&mut unit);
        let (_, alignment) = LevelCode::new(&unit, CodeBits::new(NODE_CODE_BITS).unwrap());
        interval_half_width(alignment) as f32
    };
    // Any distance well inside (0, 1) leaves the band's rows apart from every other cue's.
    let nearest = 0.2_f32;
    let band = 4 * k;
    let mut vectors = Vec::new();
    let mut queries = Vec::new();
    for _ in 0..cues {
        let cue = normal.unit();
        for row in 0..band {
            let distance = nearest + 2.0 * width * row as f32 / (band - 1) as f32;
            let cosine = 1.0 - distance;
            let mut side = normal.unit();
            let along: f32 = side.iter().zip(&cue).map(|(s, c)| s * c).sum();
            side.iter_mut().zip(&cue).for_each(|(s, c)| *s -= along * c);
            let side = normalise(side);
            let sine = (1.0 - cosine * cosine).sqrt();
            vectors.push(std::array::from_fn(|lane| {
                cosine * cue[lane] + sine * side[lane]
            }));
        }
        queries.push(cue);
    }
    vectors.extend((0..background).map(|_| normal.unit()));
    let rows = vectors
        .into_iter()
        .enumerate()
        .map(|(n, vector)| (id(n as u64), vector))
        .collect();
    ClusteredSet { rows, queries }
}

/// The two-sided normal tail at ε₀ = 1.9, 2·(1 − Φ(1.9)) ≈ 0.0574 (standard normal table): the
/// expected share of a probe's top k whose distance falls outside its code interval.
const TAIL: f64 = 0.0574;

/// Per-shard vector budget measured on the 17.2 GB, 4-shard probe machine
/// (`space_graph_cache_bytes_per_store`, brain-db a385b130).
const PROBE_MACHINE_SHARD_BUDGET: u64 = 215_093_606;

#[test]
fn a_node_holds_its_eight_bit_code_and_neighbour_list_not_its_vector() {
    let params = IndexParams::default();
    // 1,024 level bytes, the level sum, grid length and scale, and the variant tag, padded to the
    // record's 8-byte alignment.
    let record = (VECTOR_DIM as u64 + 3 * 4 + 1).next_multiple_of(8);
    assert_eq!(std::mem::size_of::<GraphPoint>() as u64, record);
    assert_eq!(
        bytes_per_node(params),
        record + 4 + 2 * 16 * NEIGHBOUR_ENTRY_BYTES
    );
    assert_eq!(bytes_per_node(params), 1_556);
    assert!(bytes_per_node(params) * 2 < (VECTOR_DIM * std::mem::size_of::<f32>()) as u64);
    // A 50,000-row space fits the probe machine's per-shard budget.
    assert!(50_000 * bytes_per_node(params) <= PROBE_MACHINE_SHARD_BUDGET);
}

/// A probe asked for the default beam `k`, re-scored exactly, keeps the rule's guarantee on the
/// clustered set: recall@k, and recall@10 of the exact ranking, are at least one minus the code
/// interval's two-sided tail at ε₀.
#[test]
fn exactly_rescored_probes_keep_recall_within_the_code_interval_bound() {
    let (set, graph) = clustered();
    let k = NonZeroUsize::new(IndexParams::default().ef_search).unwrap();
    let (recall, _) = set.probe(graph, k);
    assert!(recall >= 1.0 - TAIL, "recall@{k} {recall}");
    let mut found = 0;
    for query in &set.queries {
        let truth = exact_top(&set.rows, set.rows.iter().map(|(id, _)| *id), query, 10);
        let ranked = exact_top(&set.rows, graph.probe(query, k), query, 10);
        found += truth.iter().filter(|id| ranked.contains(id)).count();
    }
    let recall = found as f64 / (set.queries.len() * 10) as f64;
    assert!(recall >= 1.0 - TAIL, "recall@10 {recall}");
}

/// Where near-ties crowd the k-th nearest row, the order of the estimates is noise: a probe keeps
/// every top-k row only by returning each node whose interval's lower end reaches the k-th
/// smallest upper end. Re-scored exactly, probes of the default beam on the near-tie set keep
/// recall@k at least one minus the code interval's two-sided tail at ε₀, on a graph inserted by
/// four threads.
#[test]
fn exactly_rescored_probes_keep_recall_when_near_ties_crowd_the_kth_interval() {
    let k = NonZeroUsize::new(IndexParams::default().ef_search).unwrap();
    let set = near_ties(k.get(), 6, 512);
    let graph = set.graph(IndexParams::default(), NODE_CODE_BITS, 4);
    let (recall, rescored) = set.probe(&graph, k);
    assert!(
        recall >= 1.0 - TAIL,
        "recall@{k} {recall}, re-scored {rescored:?}"
    );
}

/// The search window always doubles once from `k` (the k-th node's own interval reaches past
/// it) and doubles again only while the 2k-th estimate lies within the threshold's margin. With
/// eight-bit codes the margin is narrower than the spacing of near-duplicate rows, so every probe
/// on the clustered set re-scores at most `2·k` rows, against the `ef_search_max` cap.
#[test]
fn a_probe_rescores_at_most_twice_its_beam_when_codes_separate_near_duplicates() {
    let (set, graph) = clustered();
    let k = NonZeroUsize::new(IndexParams::default().ef_search).unwrap();
    let (_, rescored) = set.probe(graph, k);
    for rows in rescored {
        assert!(rows >= k.get().min(set.rows.len()));
        assert!(
            rows <= 2 * k.get(),
            "re-scored {rows} rows for a beam of {k}"
        );
    }
}

/// One-bit codes cannot separate the clustered set's near-duplicates: their interval
/// (half-width about 0.045) spans a cluster, so probes re-score past twice the beam. This is
/// the width the eight-bit codes replaced.
#[test]
fn one_bit_codes_rescore_past_twice_the_beam_on_near_duplicates() {
    let set = clustered_set();
    let graph = set.graph(narrow(), 1, 1);
    let k = NonZeroUsize::new(narrow().ef_search).unwrap();
    let (_, rescored) = set.probe(&graph, k);
    let mean = rescored.iter().sum::<usize>() / rescored.len();
    assert!(mean > 2 * k.get(), "mean {mean}");
}

/// The searched grid rescaling loses less than one bit of precision: the interval of the
/// searched eight-bit code is narrower than the interval of the optimal seven-bit code
/// (Extended RaBitQ's exact search, `RabitqEncoder`).
#[test]
fn the_searched_grid_rescaling_keeps_more_precision_than_one_bit_fewer() {
    let mut normal = Normal(99);
    let rotation = Rotation::from_seed(5);
    let origin = crate::rabitq::RotatedCentroid::new(&rotation, &[0.0; VECTOR_DIM]).unwrap();
    let fewer = crate::rabitq::RabitqEncoder::new(
        rotation.clone(),
        CodeBits::new(NODE_CODE_BITS - 1).unwrap(),
    );
    for _ in 0..8 {
        let vector = normal.unit();
        let mut unit = vector;
        rotation.apply(&mut unit);
        let (_, searched) = LevelCode::new(&unit, CodeBits::new(NODE_CODE_BITS).unwrap());
        let optimal = fewer.encode(&vector, &origin).unwrap();
        assert!(
            interval_half_width(searched) < optimal.inner_product_half_width(),
            "{searched} against {}",
            optimal.alignment()
        );
    }
}

#[test]
fn a_tombstoned_node_is_never_probed_and_the_rest_still_are() {
    let mut normal = Normal(11);
    let rows: Vec<_> = (0..64_u64).map(|n| (id(n), normal.unit())).collect();
    let mut graph = CompactHnsw::new(IndexParams::default(), 3).unwrap();
    for (id, vector) in &rows {
        graph.insert(*id, vector).unwrap();
    }
    for (id, _) in rows.iter().step_by(3) {
        graph.mark_tombstoned(*id).unwrap();
    }
    let all = NonZeroUsize::new(rows.len()).unwrap();
    for (id, vector) in &rows {
        let probed = graph.probe(vector, all);
        assert_eq!(probed.contains(id), !graph.is_tombstoned(*id));
        assert!(probed.iter().all(|probed| !graph.is_tombstoned(*probed)));
    }
}

#[test]
fn a_vector_without_a_direction_is_refused_and_takes_no_id() {
    let mut graph = CompactHnsw::new(IndexParams::default(), 1).unwrap();
    assert!(matches!(
        graph.insert(id(1), &[0.0; VECTOR_DIM]),
        Err(CompactHnswError::NoDirection)
    ));
    assert!(graph.is_empty());
    assert!(graph
        .probe(&[0.0; VECTOR_DIM], NonZeroUsize::MIN)
        .is_empty());
}
