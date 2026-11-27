//! Measurements for the fusion and diversity constants of §15.
//!
//! Auto-discovered bench target with the default libtest harness, so every
//! measurement is an `#[ignore]`d test and a normal run never picks one up:
//!
//! ```text
//! cargo test --release --bench nine_sweep -- --ignored --nocapture
//! ```
//!
//! `diversity_*` read a corpus of one memory text per line per file from the
//! directory named by `BRAIN_NINE_CORPUS`; without it they say so and produce
//! no number. The corpus used for the recorded numbers is the 5,882 LoCoMo
//! turn texts, built with `turn_content`'s `[date] Speaker: text` shape, which
//! is byte-for-byte what the ingest stored.

use std::collections::HashSet;

use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};
use brain_planner::retrieval::diversity::{mmr_reorder, tokenize, MMR_LAMBDA_LIST, MMR_WINDOW};
use brain_planner::retrieval::fusion::{fuse_rrf, FusedItem};
use brain_planner::retrieval::router::{PerRetrieverWeights, Retriever};

fn mem(i: u64) -> RankedItemId {
    RankedItemId::Memory(MemoryId::from_raw(u128::from(i)))
}

fn ranked(ids: &[u64]) -> Vec<RankedItem> {
    ids.iter()
        .enumerate()
        .map(|(i, id)| RankedItem {
            id: mem(*id),
            rank: u32::try_from(i + 1).expect("rank fits u32"),
            score: 1.0 / (i as f32 + 1.0),
            snippet: None,
        })
        .collect()
}

/// Transcription of the private `jaccard` in
/// `brain-planner/src/retrieval/diversity.rs`; the shipped one is not public.
fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[((p * v.len() as f64) as usize).min(v.len() - 1)]
}

fn corpus() -> Option<Vec<(String, Vec<String>)>> {
    let dir = std::env::var("BRAIN_NINE_CORPUS").ok()?;
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    paths.sort();
    let out: Vec<(String, Vec<String>)> = paths
        .into_iter()
        .map(|p| {
            let name = p
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let rows = std::fs::read_to_string(&p)
                .unwrap_or_default()
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect();
            (name, rows)
        })
        .collect();
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// RRF k
// ---------------------------------------------------------------------------

/// How explicit smoothing constants 15, 30, and 60 change fusion ordering.
///
/// The exhaustive half is complete, not sampled: a fused item is fully
/// described to `fuse_rrf` by the multiset of ranks it holds across the lanes
/// that returned it (weights are 1.0 at the shipped default), so every such
/// multiset of size 1..=3 over ranks 1..=50 is enumerated and every pair of
/// them compared at each configured k.
#[test]
#[ignore = "measurement"]
fn rrf_k_order_sensitivity() {
    const RC: u32 = 50;
    let mut profiles: Vec<Vec<u32>> = Vec::new();
    for a in 1..=RC {
        profiles.push(vec![a]);
        for b in a..=RC {
            profiles.push(vec![a, b]);
            for c in b..=RC {
                profiles.push(vec![a, b, c]);
            }
        }
    }
    let score = |p: &[u32], k: f64| -> f64 { p.iter().map(|r| 1.0 / (k + f64::from(*r))).sum() };
    let ks = [15.0f64, 30.0, 60.0];
    let sc: Vec<[f64; 3]> = profiles
        .iter()
        .map(|p| [score(p, ks[0]), score(p, ks[1]), score(p, ks[2])])
        .collect();
    let n = sc.len();
    let mut diff = [0u64; 3];
    let mut total = 0u64;
    for i in 0..n {
        for j in (i + 1)..n {
            total += 1;
            for (idx, (a, b)) in [(0usize, 1usize), (1, 2), (0, 2)].iter().enumerate() {
                if sc[i][*a].partial_cmp(&sc[j][*a]) != sc[i][*b].partial_cmp(&sc[j][*b]) {
                    diff[idx] += 1;
                }
            }
        }
    }
    println!("\n  rank-profile pairs (|lanes| 1..=3, ranks 1..={RC}): profiles={n} pairs={total}");
    for (idx, (a, b)) in [(0usize, 1usize), (1, 2), (0, 2)].iter().enumerate() {
        println!(
            "  k={:>2} vs k={:>2}: order differs on {:>10} pairs = {:.4}%",
            ks[*a] as u32,
            ks[*b] as u32,
            diff[idx],
            100.0 * diff[idx] as f64 / total as f64
        );
    }

    println!("\n  exchange rate: one lane @rank 1 vs two lanes @rank r; exact flip at k = r-2");
    for r in [2u32, 3, 5, 8, 10, 17, 20, 32, 50] {
        println!(
            "    r={r:>2}  k*={:>4.0}   single-lane wins at k=15:{:>5} k=30:{:>5} k=60:{:>5}",
            f64::from(r) - 2.0,
            score(&[1], 15.0) > score(&[r, r], 15.0),
            score(&[1], 30.0) > score(&[r, r], 30.0),
            score(&[1], 60.0) > score(&[r, r], 60.0)
        );
    }

    println!("\n  fuse_rrf top-10 across k, at the lane depths measured on the real corpus (200/400/200):");
    let weights = PerRetrieverWeights::default();
    for overlap in [0.0f64, 0.1, 0.25, 0.5, 0.75, 1.0] {
        let (ns, nl, ng) = (200u64, 400u64, 200u64);
        let sh_l = ((overlap * nl as f64) as u64).min(ns);
        let sh_g = ((overlap * ng as f64) as u64).min(ns);
        let sem: Vec<u64> = (0..ns).collect();
        let lex: Vec<u64> = (0..sh_l)
            .rev()
            .chain(10_000..(10_000 + nl - sh_l))
            .collect();
        let gra: Vec<u64> = (0..sh_g)
            .map(|i| (i * 7) % ns)
            .chain(20_000..(20_000 + ng - sh_g))
            .collect();
        let outputs = vec![
            (Retriever::Semantic, ranked(&sem)),
            (Retriever::Lexical, ranked(&lex)),
            (Retriever::Graph, ranked(&gra)),
        ];
        let pool: usize = outputs.iter().map(|(_, v)| v.len()).sum();
        let tops: Vec<Vec<RankedItemId>> = [15u32, 30, 60]
            .iter()
            .map(|k| {
                fuse_rrf(&outputs, *k, &weights)
                    .iter()
                    .take(10)
                    .map(|f| f.id)
                    .collect()
            })
            .collect();
        let sa: HashSet<_> = tops[0].iter().collect();
        println!(
            "    overlap={overlap:4.2} pool={pool} top10 same 15/30:{:<5} 30/60:{:<5}  set-overlap 15vs60:{}/10",
            tops[0] == tops[1],
            tops[1] == tops[2],
            tops[2].iter().filter(|x| sa.contains(x)).count()
        );
    }
}

// ---------------------------------------------------------------------------
// diversity penalty
// ---------------------------------------------------------------------------

/// The redundancy the diversity stage exists to suppress, on a real corpus,
/// with the shipped tokenizer.
#[test]
#[ignore = "measurement"]
fn diversity_redundancy_on_real_text() {
    let Some(corpus) = corpus() else {
        println!("BRAIN_NINE_CORPUS unset or empty — no corpus, no number");
        return;
    };
    let mut all: Vec<f64> = Vec::new();
    println!(
        "{:<9} {:>5} {:>9} {:>7} {:>7} {:>7} {:>7} {:>9}",
        "space", "rows", "pairs", "p50", "p99", "p99.9", "max", ">=0.5 %"
    );
    for (name, rows) in &corpus {
        let toks: Vec<HashSet<String>> = rows.iter().map(|t| tokenize(t)).collect();
        let n = toks.len();
        let mut js: Vec<f64> = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                js.push(jaccard(&toks[i], &toks[j]));
            }
        }
        let ge = js.iter().filter(|x| **x >= 0.5).count();
        let (p50, p99, p999, mx) = (
            pct(&mut js, 0.5),
            pct(&mut js, 0.99),
            pct(&mut js, 0.999),
            pct(&mut js, 1.0),
        );
        println!(
            "{name:<9} {n:>5} {:>9} {p50:>7.4} {p99:>7.4} {p999:>7.4} {mx:>7.4} {:>8.5}%",
            js.len(),
            100.0 * ge as f64 / js.len() as f64
        );
        all.extend_from_slice(&js);
    }
    println!("\npooled, {} within-space pairs:", all.len());
    for p in [0.5f64, 0.9, 0.99, 0.999, 0.9999, 1.0] {
        println!("  p{:<8} = {:.4}", p, pct(&mut all, p));
    }
    for t in [0.2f64, 0.3, 0.5, 0.7] {
        let c = all.iter().filter(|x| **x >= t).count();
        println!(
            "  pairs >= {t:.1}: {c:>8} = {:.5}%",
            100.0 * c as f64 / all.len() as f64
        );
    }
}

/// What the shipped MMR stage actually does to the order, as lambda moves,
/// on real text. `multi` controls how many window items appear in all three
/// lanes rather than one, which is what sets the incoming `fused_score` spread
/// MMR's min-max normalisation is read against.
#[test]
#[ignore = "measurement"]
fn diversity_lambda_sweep_on_real_text() {
    let Some(corpus) = corpus() else {
        println!("BRAIN_NINE_CORPUS unset or empty — no corpus, no number");
        return;
    };
    println!("MMR_LAMBDA_LIST = {MMR_LAMBDA_LIST}   MMR_WINDOW = {MMR_WINDOW}");
    let rows: Vec<&String> = corpus.iter().flat_map(|(_, r)| r.iter()).collect();
    let n = rows.len();
    let window = MMR_WINDOW.min(n);
    let weights = PerRetrieverWeights::default();
    const FUSION_K: u32 = 30;
    let trials = 400usize;
    println!(
        "{:>7} {:>6} {:>13} {:>14} {:>13} {:>10}",
        "lambda", "multi", "moved/window", "top10 changed", "rank1 moved", "max shift"
    );
    for (lambda, multi) in [
        (0.5f64, 1.00f64),
        (0.5, 0.50),
        (0.5, 0.25),
        (0.5, 0.0),
        (0.1, 0.25),
        (0.3, 0.25),
        (0.7, 0.25),
        (0.9, 0.25),
        (1.0, 0.25),
    ] {
        let mut moved = 0.0f64;
        let mut t10 = 0.0f64;
        let mut r1 = 0u32;
        let mut maxshift = 0i64;
        for t in 0..trials {
            let stride = 1 + (t % 17);
            let base: Vec<u64> = (0..window)
                .map(|i| ((t * 101 + i * stride) % n) as u64)
                .collect();
            let cut = (multi * window as f64) as usize;
            let shared: Vec<u64> = base[..cut].to_vec();
            let solo = &base[cut..];
            let third = solo.len() / 3;
            let sl = shared.len();
            let mut l1 = shared.clone();
            if sl > 0 {
                l1.rotate_left(3 % sl);
            }
            let mut l2 = shared.clone();
            if sl > 0 {
                l2.rotate_left(11 % sl);
            }
            let mut sem = shared.clone();
            sem.extend_from_slice(&solo[..third]);
            let mut lex = l1;
            lex.extend_from_slice(&solo[third..2 * third]);
            let mut gra = l2;
            gra.extend_from_slice(&solo[2 * third..]);
            let outputs = vec![
                (Retriever::Semantic, ranked(&sem)),
                (Retriever::Lexical, ranked(&lex)),
                (Retriever::Graph, ranked(&gra)),
            ];
            let mut fused = fuse_rrf(&outputs, FUSION_K, &weights);
            let before: Vec<RankedItemId> = fused.iter().map(|f| f.id).collect();
            let token_sets: Vec<HashSet<String>> = fused
                .iter()
                .map(|f| match f.id {
                    RankedItemId::Memory(m) => tokenize(rows[m.raw() as usize]),
                    _ => HashSet::new(),
                })
                .collect();
            mmr_reorder(&mut fused, &token_sets, lambda);
            let after: Vec<RankedItemId> = fused.iter().map(|f| f.id).collect();
            moved += before
                .iter()
                .zip(after.iter())
                .filter(|(a, b)| a != b)
                .count() as f64;
            if before.iter().take(10).ne(after.iter().take(10)) {
                t10 += 1.0;
            }
            if before[0] != after[0] {
                r1 += 1;
            }
            for (i, id) in after.iter().enumerate() {
                if let Some(j) = before.iter().position(|b| b == id) {
                    maxshift = maxshift.max((i as i64 - j as i64).abs());
                }
            }
        }
        println!(
            "{lambda:>7.1} {multi:>6.2} {:>13.1} {:>13.1}% {:>9}/{:<4} {:>10}",
            moved / trials as f64,
            100.0 * t10 / trials as f64,
            r1,
            trials,
            maxshift
        );
    }
}

/// `diversity.rs`'s module doc states: "MMR is greedy and its first pick is
/// always the highest-relevance item — a lone strong answer stays at rank 1 no
/// matter what. Only positions 2..N are re-ordered."
///
/// It does not hold when the top fused score is tied. `sort_by_fused_score`
/// breaks a tie by ASCENDING id key; `mmr_reorder`'s first pick is
/// `Iterator::max_by` over relevance, which returns the LAST maximum. With
/// three disjoint lanes the three lanes' rank-1 items share the score
/// `1/(k+1)` exactly, and rank 1 moves to the highest-id tied item with zero
/// redundancy present anywhere.
#[test]
#[ignore = "measurement"]
fn mmr_rank1_guarantee_fails_on_a_tie() {
    let w = PerRetrieverWeights::default();
    let sem: Vec<u64> = (0..20).collect();
    let lex: Vec<u64> = (100..120).collect();
    let gra: Vec<u64> = (200..220).collect();
    let build = || {
        vec![
            (Retriever::Semantic, ranked(&sem)),
            (Retriever::Lexical, ranked(&lex)),
            (Retriever::Graph, ranked(&gra)),
        ]
    };
    let f0: Vec<FusedItem> = fuse_rrf(&build(), 30, &w);
    println!("three DISJOINT lanes of 20, k=30. Top 5 incoming:");
    for f in f0.iter().take(5) {
        println!("  {:?}  fused_score={:.12}", f.id, f.fused_score);
    }
    let s0 = f0[0].fused_score;
    println!(
        "items tied with incoming rank-1: {}",
        f0.iter()
            .filter(|f| (f.fused_score - s0).abs() < 1e-15)
            .count()
    );
    let before: Vec<RankedItemId> = f0.iter().map(|f| f.id).collect();

    let empties: Vec<HashSet<String>> = vec![HashSet::new(); f0.len()];
    let mut a = f0.clone();
    mmr_reorder(&mut a, &empties, 0.5);
    println!(
        "zero-redundancy, lambda=0.5: rank-1 {} ({:?} -> {:?})",
        if a[0].id == before[0] {
            "HELD"
        } else {
            "MOVED"
        },
        before[0],
        a[0].id
    );

    let toks: Vec<HashSet<String>> = (0..f0.len())
        .map(|i| {
            let mut s = HashSet::new();
            s.insert(format!("tok{i}aaa"));
            s
        })
        .collect();
    let mut b = f0.clone();
    mmr_reorder(&mut b, &toks, 0.5);
    println!(
        "distinct tokens, zero overlap, lambda=0.5: rank-1 {} ({:?} -> {:?})",
        if b[0].id == before[0] {
            "HELD"
        } else {
            "MOVED"
        },
        before[0],
        b[0].id
    );

    let solo = vec![(Retriever::Semantic, ranked(&sem))];
    let mut c = fuse_rrf(&solo, 30, &w);
    let c0 = c[0].id;
    mmr_reorder(&mut c, &toks[..20], 0.5);
    println!(
        "CONTROL single lane (no ties possible), lambda=0.5: rank-1 {}",
        if c[0].id == c0 { "HELD" } else { "MOVED" }
    );
}
