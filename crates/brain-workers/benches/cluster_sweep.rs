//! Measurements for §15's `T_cluster` and minimum cluster size.
//!
//! Auto-discovered bench target with the default libtest harness, so every
//! measurement is an `#[ignore]`d test and a normal run never picks one up:
//!
//! ```text
//! cargo test --release --bench cluster_sweep -- --ignored --nocapture
//! ```
//!
//! Everything here runs the shipped `cluster_by_similarity` — single-linkage
//! union-find over `cosine` — at the shipped `VECTOR_DIM` of 1024.
//!
//! WHAT THIS CANNOT DO. It cannot measure consolidation yield on a real
//! corpus. That needs real 1024-dim vectors from the production embedder
//! (OpenAI `text-embedding-3-small` truncated to 1024), and this tree has no
//! local embedder at all — `crates/brain-embed/src/model/` is deleted at the
//! working tree. The only real corpus on this machine is 384-dim
//! (bge-small-en-v1.5) and its vectors sit in a redb the current tree cannot
//! open. So the structures below are PLANTED, with the planted parameters
//! stated, and what they measure is the algorithm's response to the two knobs.

use brain_core::MemoryId;
use brain_embed::VECTOR_DIM;
use brain_workers::{
    cluster_by_similarity, cosine, ClusterCandidate, DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD,
    DEFAULT_MIN_CLUSTER_SIZE,
};

/// Run the shipped clustering on a glommio executor, which it yields to.
fn cluster(
    candidates: &[ClusterCandidate],
    threshold: f32,
    min_cluster_size: usize,
) -> Vec<Vec<brain_core::MemoryId>> {
    let candidates = candidates.to_vec();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            cluster_by_similarity(&candidates, threshold, min_cluster_size).await
        })
        .expect("spawn executor")
        .join()
        .expect("join executor")
}

/// Deterministic xorshift, so a run is reproducible without a dependency.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn normalize(v: &mut [f32; VECTOR_DIM]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn rand_unit(rng: &mut Rng) -> [f32; VECTOR_DIM] {
    let mut v = [0.0f32; VECTOR_DIM];
    for x in v.iter_mut() {
        *x = rng.normal();
    }
    normalize(&mut v);
    v
}

/// A unit vector at cosine ~`target` to `base`. Two vectors each placed at
/// cosine `w` to the same base have expected mutual cosine `w^2`, so a target
/// PAIR cosine of `p` is produced by passing `p.sqrt()`.
fn near(base: &[f32; VECTOR_DIM], target: f32, rng: &mut Rng) -> [f32; VECTOR_DIM] {
    let mut o = rand_unit(rng);
    let d: f32 = base.iter().zip(o.iter()).map(|(a, b)| a * b).sum();
    for (x, b) in o.iter_mut().zip(base.iter()) {
        *x -= d * b;
    }
    normalize(&mut o);
    let s = (1.0 - target * target).max(0.0).sqrt();
    let mut v = [0.0f32; VECTOR_DIM];
    for i in 0..VECTOR_DIM {
        v[i] = target * base[i] + s * o[i];
    }
    normalize(&mut v);
    v
}

fn cand(i: usize, v: [f32; VECTOR_DIM]) -> ClusterCandidate {
    ClusterCandidate {
        memory_id: MemoryId::from_raw(i as u128 + 1),
        vector: v,
        created_at_unix_nanos: 1_700_000_000_000_000_000 + i as u64,
        subject: None,
    }
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[((p * v.len() as f64) as usize).min(v.len() - 1)]
}

/// The shipped values, and the cosine null at 1024 dims that any threshold is
/// read against.
#[test]
#[ignore = "measurement"]
fn shipped_values_and_cosine_null() {
    println!("VECTOR_DIM = {VECTOR_DIM}");
    println!(
        "DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD = {DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD}"
    );
    println!("DEFAULT_MIN_CLUSTER_SIZE = {DEFAULT_MIN_CLUSTER_SIZE}");

    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let n = 400usize;
    let vs: Vec<_> = (0..n).map(|_| rand_unit(&mut rng)).collect();
    let mut cs: Vec<f64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            cs.push(f64::from(cosine(&vs[i], &vs[j])));
        }
    }
    println!(
        "independent 1024-dim unit vectors, {} pairs: p50={:.4} p99={:.4} max={:.4}",
        cs.len(),
        pct(&mut cs, 0.5),
        pct(&mut cs, 0.99),
        pct(&mut cs, 1.0)
    );
}

/// `architecture.md` §5b measured, on a real 47-space corpus, that "half of
/// all within-space pairs sit above 0.750 cosine". This runs the shipped
/// single-linkage clustering on a corpus at that measured homogeneity.
#[test]
#[ignore = "measurement"]
fn homogeneous_corpus_at_the_measured_real_pair_cosine() {
    let n = 419usize; // the real conv-26 space size
    println!("n={n}, one latent topic, every pair at the stated cosine");
    for want_pair in [0.50f32, 0.65, 0.75, 0.85] {
        let mut rng = Rng(0x5151_1234_ABCD_0001);
        let c = rand_unit(&mut rng);
        let cands: Vec<ClusterCandidate> = (0..n)
            .map(|i| cand(i, near(&c, want_pair.sqrt(), &mut rng)))
            .collect();
        let mut ps: Vec<f64> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                ps.push(f64::from(cosine(&cands[i].vector, &cands[j].vector)));
            }
        }
        print!("  median pair {:.4}: ", pct(&mut ps, 0.5));
        for t in [0.60f32, 0.75, 0.85, 0.92] {
            let c5 = cluster(&cands, t, 5);
            print!(
                "T={t:.2} largest={:<4} nclus={:<3}| ",
                c5.iter().map(Vec::len).max().unwrap_or(0),
                c5.len()
            );
        }
        println!();
    }
}

/// The minimum cluster size is a pure size gate. This measures the cliff.
#[test]
#[ignore = "measurement"]
fn min_cluster_size_vs_natural_group_size() {
    let n = 419usize;
    println!("T=0.85, planted within-group PAIR cosine ~0.90");
    println!(
        "{:>10} {:>7} {:>9} {:>9} {:>9} {:>10}",
        "group size", "groups", "n(k>=2)", "n(k>=3)", "n(k>=5)", "rows k>=5"
    );
    for g in [2usize, 3, 4, 5, 6, 8, 10, 20] {
        let groups = n / g;
        let mut rng = Rng(0x7777_0000_1111_2222);
        let centers: Vec<_> = (0..groups).map(|_| rand_unit(&mut rng)).collect();
        let w = 0.90f32.sqrt();
        let cands: Vec<ClusterCandidate> = (0..(groups * g))
            .map(|i| cand(i, near(&centers[i / g], w, &mut rng)))
            .collect();
        let tot = cands.len();
        let mut o = Vec::new();
        for k in [2usize, 3, 5] {
            let cs = cluster(&cands, 0.85, k);
            o.push((cs.len(), cs.iter().map(Vec::len).sum::<usize>()));
        }
        println!(
            "{g:>10} {groups:>7} {:>9} {:>9} {:>9} {:>9.1}%",
            o[0].0,
            o[1].0,
            o[2].0,
            100.0 * o[2].1 as f64 / tot as f64
        );
    }
}

/// `T_cluster` against a planted structure whose within-group pair cosines are
/// SPREAD, so the response is a curve rather than the step a single tight
/// within-group cosine produces.
#[test]
#[ignore = "measurement"]
fn t_cluster_sweep_on_spread_structure() {
    let n = 419usize;
    let groups = 40usize;
    println!(
        "n={n}, {groups} planted groups of ~{}, within-group PAIR cosine U[0.80, 0.98]",
        n / groups
    );
    println!(
        "{:>6} {:>8} {:>8} {:>8} {:>11} {:>11} {:>11} {:>9}",
        "T", "n(k>=2)", "n(k>=3)", "n(k>=5)", "rows k>=2", "rows k>=3", "rows k>=5", "largest"
    );
    let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
    let centers: Vec<_> = (0..groups).map(|_| rand_unit(&mut rng)).collect();
    let cands: Vec<ClusterCandidate> = (0..n)
        .map(|i| {
            let target_pair = 0.80 + 0.18 * rng.unit();
            cand(i, near(&centers[i % groups], target_pair.sqrt(), &mut rng))
        })
        .collect();
    for t in [0.60f32, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94] {
        let mut o = Vec::new();
        for k in [2usize, 3, 5] {
            let cs = cluster(&cands, t, k);
            o.push((
                cs.len(),
                cs.iter().map(Vec::len).sum::<usize>(),
                cs.iter().map(Vec::len).max().unwrap_or(0),
            ));
        }
        println!(
            "{t:>6.2} {:>8} {:>8} {:>8} {:>10.1}% {:>10.1}% {:>10.1}% {:>9}",
            o[0].0,
            o[1].0,
            o[2].0,
            100.0 * o[0].1 as f64 / n as f64,
            100.0 * o[1].1 as f64 / n as f64,
            100.0 * o[2].1 as f64 / n as f64,
            o[0].2
        );
    }
}
