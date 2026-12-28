use std::collections::HashMap;

use brain_core::{MemoryId, MemoryKind};
use brain_index::RankedItemId;
use brain_metadata::space_usage::SpaceMemoryUsage;

use super::super::consolidated::ConsolidatedHits;
use super::super::succession;
use super::super::{order_weighted, RecallResult, RecallWeight};
use super::{BoundedWeighing, CandidateReads};
use crate::recall_limits::GRAPH_SEEDS;
use crate::retrieval::fusion::{FusedItem, DEFAULT_K};

/// One memory as the fake snapshot holds it.
#[derive(Clone)]
struct Memory {
    /// The weight before evidence; `None` under the salience floor.
    weight: Option<RecallWeight>,
    kind: MemoryKind,
    stale: bool,
    /// Whether it holds more `DerivedFrom` edges than recall reads.
    over_cap: bool,
}

/// A snapshot of memories and `DerivedFrom` edges that counts its reads.
#[derive(Default)]
struct Snapshot {
    memories: HashMap<MemoryId, Memory>,
    derived: Vec<(MemoryId, MemoryId)>,
    weighs: Vec<MemoryId>,
    evidence: Vec<MemoryId>,
    /// `(successor, predecessor)` pairs the snapshot's claims hold.
    displaced: Vec<(MemoryId, MemoryId)>,
}

impl Snapshot {
    fn add(&mut self, id: MemoryId, memory: Memory) {
        self.memories.insert(id, memory);
    }

    fn derive(&mut self, summary: MemoryId, source: MemoryId) {
        self.derived.push((summary, source));
    }

    /// `memory`'s weight with its evidence read, without counting the read.
    fn full_weight(&self, id: MemoryId) -> Option<RecallWeight> {
        let memory = &self.memories[&id];
        memory.weight.map(|weight| RecallWeight {
            withdrawn: f32::from(u8::from(memory.stale)),
            contested: false,
            ..weight
        })
    }

    fn sources_of(&self, summary: MemoryId) -> Option<Vec<MemoryId>> {
        if self.memories[&summary].over_cap {
            return None;
        }
        Some(
            self.derived
                .iter()
                .filter(|(holder, _)| *holder == summary)
                .map(|(_, source)| *source)
                .collect(),
        )
    }
}

impl CandidateReads for Snapshot {
    fn weigh(&mut self, memory: MemoryId) -> RecallResult<Option<(RecallWeight, MemoryKind)>> {
        self.weighs.push(memory);
        let row = &self.memories[&memory];
        Ok(row.weight.map(|weight| (weight, row.kind)))
    }

    fn evidence(&mut self, memory: MemoryId, weight: RecallWeight) -> RecallResult<RecallWeight> {
        self.evidence.push(memory);
        Ok(RecallWeight {
            withdrawn: f32::from(u8::from(self.memories[&memory].stale)),
            contested: false,
            ..weight
        })
    }

    fn sources(&mut self, summary: MemoryId) -> RecallResult<Option<Vec<MemoryId>>> {
        Ok(self.sources_of(summary))
    }

    fn successions(
        &mut self,
        _ranked: &[MemoryId],
        _page: usize,
    ) -> RecallResult<succession::Successions> {
        Ok(succession::Successions::new(
            self.displaced.clone(),
            Vec::new(),
        ))
    }

    fn check(&mut self) -> RecallResult<()> {
        Ok(())
    }
}

fn id(slot: u64) -> MemoryId {
    MemoryId::pack(7, slot, 1)
}

fn weight(salience_now: f32, used: u32, not_used: u32, wrong: u32) -> RecallWeight {
    RecallWeight {
        salience_now,
        usage: SpaceMemoryUsage {
            used,
            not_used,
            wrong,
            ..SpaceMemoryUsage::default()
        },
        withdrawn: 0.0,
        contested: false,
    }
}

fn memory(salience_now: f32, stale: bool) -> Memory {
    Memory {
        weight: Some(weight(salience_now, 0, 0, 0)),
        kind: MemoryKind::Episodic,
        stale,
        over_cap: false,
    }
}

fn fused(id: MemoryId, score: f64) -> FusedItem {
    FusedItem {
        id: RankedItemId::Memory(id),
        fused_score: score,
        contributing: Vec::new(),
        rerank_score: None,
    }
}

/// Low-scoring graph candidates for the weighting fixtures.
fn graph_ranks(graph: &[(MemoryId, usize)], lowest: f64) -> Vec<FusedItem> {
    graph
        .iter()
        .map(|(id, hop)| fused(*id, lowest * f64::from(1.0 / (*hop as f32 + 1.0))))
        .collect()
}

type Page = Vec<(MemoryId, f64)>;

fn page(ranks: &[FusedItem], limit: usize) -> Page {
    ranks
        .iter()
        .take(limit)
        .map(|item| match item.id {
            RankedItemId::Memory(id) => (id, item.fused_score),
            _ => unreachable!("memory candidates only"),
        })
        .collect()
}

/// Weighs every candidate, orders, withholds trailing summaries and takes `limit`: the recall
/// without a bound. Returns the page and the graph seeds.
fn unbounded(
    snapshot: &Snapshot,
    direct: &[(MemoryId, f64)],
    graph: Option<&[(MemoryId, usize)]>,
    limit: usize,
) -> (Page, Vec<MemoryId>) {
    let (ranks, seeds) = unbounded_order(snapshot, direct, graph, limit);
    (page(&ranks, limit), seeds)
}

/// The recall without a bound: every candidate weighed, ordered, and trailing summaries
/// withheld. Returns the whole order and the graph seeds.
fn unbounded_order(
    snapshot: &Snapshot,
    direct: &[(MemoryId, f64)],
    graph: Option<&[(MemoryId, usize)]>,
    limit: usize,
) -> (Vec<FusedItem>, Vec<MemoryId>) {
    let mut summaries = ConsolidatedHits::default();
    let mut weigh_all = |ranks: Vec<FusedItem>| {
        let mut kept = Vec::new();
        for mut item in ranks {
            let RankedItemId::Memory(id) = item.id else {
                unreachable!("memory candidates only");
            };
            let Some(weight) = snapshot.full_weight(id) else {
                continue;
            };
            item.fused_score *= weight.factor();
            if snapshot.memories[&id].kind == MemoryKind::Consolidated {
                summaries.note(id, snapshot.sources_of(id));
            }
            kept.push(item);
        }
        order_weighted(&mut kept);
        kept
    };
    let mut ranks = weigh_all(
        direct
            .iter()
            .map(|(id, score)| fused(*id, *score))
            .collect(),
    );
    let seeds = page(&ranks, GRAPH_SEEDS)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if let Some(graph) = graph {
        let lowest = ranks.last().map_or(0.0, |item| item.fused_score);
        ranks.extend(weigh_all(graph_ranks(graph, lowest)));
    }
    summaries.place(&mut ranks, limit, || Ok(())).unwrap();
    (ranks, seeds)
}

/// The recall with the bound. Returns the page, the graph seeds and each
/// page hit's weight.
fn bounded(
    snapshot: &mut Snapshot,
    direct: &[(MemoryId, f64)],
    graph: Option<&[(MemoryId, usize)]>,
    limit: usize,
) -> (Page, Vec<MemoryId>, HashMap<MemoryId, RecallWeight>) {
    let mut weighing = BoundedWeighing::new(limit);
    let mut ranks: Vec<_> = direct
        .iter()
        .map(|(id, score)| fused(*id, *score))
        .collect();
    let mut weighted: Vec<_> = direct
        .iter()
        .filter_map(|&(id, score)| {
            snapshot
                .full_weight(id)
                .map(|weight| fused(id, score * weight.factor()))
        })
        .collect();
    order_weighted(&mut weighted);
    let seeds = page(&weighted, GRAPH_SEEDS)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if let Some(graph) = graph {
        let lowest = weighted.last().map_or(0.0, |item| item.fused_score);
        ranks.extend(graph_ranks(graph, lowest));
    }
    weighing.weigh_candidates(snapshot, ranks).unwrap();
    let (ranks, weights, _, _) = weighing.finish(snapshot).unwrap();
    (page(&ranks, limit), seeds, weights)
}

/// Every candidate weighing removes is reported: the faded one under the
/// salience floor and the summaries whose sources all rank ahead of them,
/// including one that ranked ahead of a source on the page and was placed
/// behind it.
#[test]
fn weighing_reports_every_candidate_it_removes() {
    let mut snapshot = Snapshot::default();
    let (first, second, faded) = (id(1), id(2), id(3));
    let (leading, trailing) = (id(10), id(11));
    for source in [first, second] {
        snapshot.add(source, memory(1.0, false));
    }
    snapshot.add(
        faded,
        Memory {
            weight: None,
            ..memory(1.0, false)
        },
    );
    for summary in [leading, trailing] {
        snapshot.add(
            summary,
            Memory {
                kind: MemoryKind::Consolidated,
                ..memory(1.0, false)
            },
        );
        snapshot.derive(summary, first);
        snapshot.derive(summary, second);
    }
    let direct = [
        (first, 1.0),
        (leading, 0.9),
        (second, 0.8),
        (faded, 0.7),
        (trailing, 0.6),
    ];

    let mut weighing = BoundedWeighing::new(10);
    weighing
        .weigh_candidates(
            &mut snapshot,
            direct
                .iter()
                .map(|(id, score)| fused(*id, *score))
                .collect(),
        )
        .unwrap();
    assert_eq!(weighing.len(), 4);
    let (ranks, _, drops, _) = weighing.finish(&mut snapshot).unwrap();
    assert_eq!(
        page(&ranks, 10)
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        [first, second]
    );
    assert_eq!(drops.under_salience(), [faded]);
    assert_eq!(drops.trailing_summaries(), [leading, trailing]);
    assert_eq!(
        ranks.len() + drops.under_salience().len() + drops.trailing_summaries().len(),
        direct.len()
    );
}

#[test]
fn stale_top_hit_drops_below_the_second_with_limit_one() {
    let mut snapshot = Snapshot::default();
    let (stale, current, far) = (id(1), id(2), id(3));
    snapshot.add(stale, memory(1.0, true));
    snapshot.add(current, memory(1.0, false));
    snapshot.add(far, memory(1.0, false));
    let direct = [(stale, 1.0), (current, 0.9), (far, 0.1)];

    let (page, _, weights) = bounded(&mut snapshot, &direct, None, 1);
    assert_eq!(page, [(current, 0.9)]);
    assert!(!weights[&current].is_stale());
    assert!(weights[&stale].is_stale());
    assert_eq!(snapshot.evidence, [stale, current]);
    assert_eq!(page, unbounded(&snapshot, &direct, None, 1).0);
}

#[test]
fn a_candidate_far_below_the_bar_is_never_read() {
    let mut snapshot = Snapshot::default();
    let mut direct = Vec::new();
    for slot in 0..100 {
        snapshot.add(id(slot), memory(1.0, false));
        let score = if slot < 2 {
            1.0 - slot as f64 * 0.1
        } else {
            0.001
        };
        direct.push((id(slot), score));
    }

    let (page, _, _) = bounded(&mut snapshot, &direct, None, 2);
    assert_eq!(page, [(id(0), 1.0), (id(1), 0.9)]);
    assert_eq!(snapshot.weighs, [id(0), id(1)]);
    assert_eq!(snapshot.evidence, [id(0), id(1)]);
}

#[test]
fn a_hit_under_the_bar_before_its_evidence_keeps_its_claims_unread() {
    let mut snapshot = Snapshot::default();
    let (top, faded) = (id(1), id(2));
    snapshot.add(top, memory(1.0, false));
    snapshot.add(faded, memory(0.0, false));
    let direct = [(top, 1.0), (faded, 0.8)];

    let (page, _, _) = bounded(&mut snapshot, &direct, None, 1);
    assert_eq!(page, [(top, 1.0)]);
    assert_eq!(snapshot.weighs, [top, faded]);
    assert_eq!(snapshot.evidence, [top]);
}

#[test]
fn a_summary_ranked_last_cannot_inherit_its_top_source_score() {
    let mut snapshot = Snapshot::default();
    let (source, other, summary) = (id(1), id(2), id(99));
    snapshot.add(source, memory(1.0, false));
    snapshot.add(other, memory(1.0, false));
    snapshot.add(
        summary,
        Memory {
            kind: MemoryKind::Consolidated,
            ..memory(1.0, false)
        },
    );
    snapshot.derive(summary, source);
    let mut direct = vec![(source, 1.0), (other, 0.9)];
    for slot in 3..50 {
        snapshot.add(id(slot), memory(1.0, false));
        direct.push((id(slot), 0.01));
    }
    direct.push((summary, 0.001));

    let (page, _, weights) = bounded(&mut snapshot, &direct, None, 1);
    assert_eq!(page, [(source, 1.0)]);
    assert!(!weights.contains_key(&summary));
    assert!(!snapshot.weighs.contains(&id(3)));
    assert_eq!(page, unbounded(&snapshot, &direct, None, 1).0);
}

#[test]
fn a_redundant_summary_cannot_displace_two_page_hits() {
    let mut snapshot = Snapshot::default();
    let (first, second, third, summary) = (id(1), id(2), id(3), id(4));
    for source in [first, second, third] {
        snapshot.add(source, memory(1.0, false));
    }
    snapshot.add(
        summary,
        Memory {
            kind: MemoryKind::Consolidated,
            ..memory(1.0, false)
        },
    );
    snapshot.derive(summary, first);
    snapshot.derive(summary, second);
    let direct = [(first, 1.0), (second, 0.9), (third, 0.5), (summary, 0.1)];

    let (page, _, _) = bounded(&mut snapshot, &direct, None, 2);
    assert_eq!(page, [(first, 1.0), (second, 0.9)]);
    assert_eq!(page, unbounded(&snapshot, &direct, None, 2).0);
}

#[test]
fn a_graph_only_summary_cannot_inherit_a_page_hit_score() {
    let mut snapshot = Snapshot::default();
    let (source, other, summary) = (id(1), id(2), id(99));
    snapshot.add(source, memory(1.0, false));
    snapshot.add(other, memory(1.0, false));
    snapshot.add(
        summary,
        Memory {
            kind: MemoryKind::Consolidated,
            ..memory(1.0, false)
        },
    );
    snapshot.derive(summary, source);
    let mut direct = vec![(source, 1.0), (other, 0.9)];
    for slot in 3..20 {
        snapshot.add(id(slot), memory(1.0, false));
        direct.push((id(slot), 0.01));
    }
    let graph = [(summary, 1)];

    let (page, seeds, _) = bounded(&mut snapshot, &direct, Some(&graph), 3);
    let (expected, expected_seeds) = unbounded(&snapshot, &direct, Some(&graph), 3);
    assert_eq!(page, expected);
    assert_eq!(seeds, expected_seeds);
    assert_eq!(page[0], (source, 1.0));
}

#[test]
fn graph_only_hits_behind_a_full_page_are_never_read() {
    let mut snapshot = Snapshot::default();
    let mut direct = Vec::new();
    for slot in 0..20 {
        snapshot.add(id(slot), memory(1.0, false));
        direct.push((id(slot), 1.0 / (slot as f64 + 1.0)));
    }
    let graph = [(id(100), 1), (id(101), 1)];
    for (graph_id, _) in graph {
        snapshot.add(graph_id, memory(1.0, false));
    }

    let (page, _, _) = bounded(&mut snapshot, &direct, Some(&graph), 3);
    assert_eq!(page, unbounded(&snapshot, &direct, Some(&graph), 3).0);
    assert!(!snapshot.weighs.contains(&id(100)));
    assert!(snapshot.weighs.len() < direct.len());
}

/// xorshift64*, so every run sees the same cases.
struct Cases(u64);

impl Cases {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    fn unit(&mut self) -> f32 {
        self.below(1_001) as f32 / 1_000.0
    }
}

/// Every random space of summaries, sources, stale and faded hits, with and
/// without graph-only hits, pages exactly as weighing every candidate does,
/// and the bound leaves candidates unread in many of them.
#[test]
fn bounded_pages_match_weighing_every_candidate() {
    let mut cases = Cases(0x9E37_79B9_7F4A_7C15);
    let mut bounded_runs = 0;
    for _ in 0..4_000 {
        let mut snapshot = Snapshot::default();
        let direct_count = 1 + cases.below(40);
        let graph_count = if cases.chance(40) { cases.below(6) } else { 0 };
        let total = direct_count + graph_count;
        for slot in 0..total {
            let kind = if cases.chance(15) {
                MemoryKind::Consolidated
            } else {
                MemoryKind::Episodic
            };
            let weight = (!cases.chance(10)).then(|| {
                weight(
                    cases.unit(),
                    cases.below(4) as u32,
                    cases.below(4) as u32,
                    u32::from(cases.chance(10)),
                )
            });
            snapshot.add(
                id(slot),
                Memory {
                    weight,
                    kind,
                    stale: cases.chance(30),
                    over_cap: cases.chance(5),
                },
            );
            if kind == MemoryKind::Consolidated || cases.chance(5) {
                for _ in 0..1 + cases.below(4) {
                    snapshot.derive(id(slot), id(cases.below(total + 3)));
                }
            }
        }
        let mut scores: Vec<f64> = (0..direct_count)
            .map(|_| (1 + cases.below(200)) as f64 / 200.0)
            .collect();
        scores.sort_by(|left, right| right.total_cmp(left));
        let direct: Vec<(MemoryId, f64)> = (0..direct_count)
            .map(|slot| (id(slot), scores[slot as usize]))
            .collect();
        let graph: Vec<(MemoryId, usize)> = (direct_count..total)
            .map(|slot| (id(slot), 1 + cases.below(2) as usize))
            .collect();
        let mut graph = graph;
        graph.sort_by_key(|(id, hop)| (*hop, *id));
        let graph = (graph_count > 0).then_some(graph.as_slice());
        let limit = 1 + cases.below(6) as usize;

        let (expected, expected_seeds) = unbounded(&snapshot, &direct, graph, limit);
        let (page, seeds, weights) = bounded(&mut snapshot, &direct, graph, limit);
        assert_eq!(
            page, expected,
            "limit {limit}, direct {direct:?}, graph {graph:?}"
        );
        if graph.is_some() {
            assert_eq!(seeds, expected_seeds);
        }
        for (id, _) in &page {
            assert_eq!(Some(weights[id]), snapshot.full_weight(*id));
        }
        if snapshot.weighs.len() < total as usize {
            bounded_runs += 1;
        }
    }
    assert!(
        bounded_runs > 1_000,
        "{bounded_runs} runs left a candidate unread"
    );
}

/// Weighs `direct` ordered through `depth` and returns the first `depth` of the order with
/// each one's weight.
fn ordered_through(
    snapshot: &mut Snapshot,
    direct: &[(MemoryId, f64)],
    limit: usize,
    depth: usize,
) -> (Page, HashMap<MemoryId, RecallWeight>) {
    let mut weighing = BoundedWeighing::new(limit).ordered_through(depth);
    let ranks = direct
        .iter()
        .map(|(id, score)| fused(*id, *score))
        .collect();
    weighing.weigh_candidates(snapshot, ranks).unwrap();
    let (ranks, weights, _, _) = weighing.finish(snapshot).unwrap();
    (page(&ranks, depth), weights)
}

/// Every random space of summaries, sources, stale and faded hits orders its first `depth`
/// candidates exactly as weighing every candidate does, for any depth at or past the page, and
/// every one of them carries its full weight.
#[test]
fn weighing_through_a_depth_orders_it_as_weighing_every_candidate() {
    let mut cases = Cases(0xD1B5_4A32_D192_ED03);
    let mut bounded_runs = 0;
    for _ in 0..4_000 {
        let mut snapshot = Snapshot::default();
        let total = 1 + cases.below(80);
        for slot in 0..total {
            let kind = if cases.chance(15) {
                MemoryKind::Consolidated
            } else {
                MemoryKind::Episodic
            };
            let weight = (!cases.chance(10)).then(|| {
                weight(
                    cases.unit(),
                    cases.below(4) as u32,
                    cases.below(4) as u32,
                    u32::from(cases.chance(10)),
                )
            });
            snapshot.add(
                id(slot),
                Memory {
                    weight,
                    kind,
                    stale: cases.chance(30),
                    over_cap: cases.chance(5),
                },
            );
            if kind == MemoryKind::Consolidated || cases.chance(5) {
                for _ in 0..1 + cases.below(4) {
                    snapshot.derive(id(slot), id(cases.below(total + 3)));
                }
            }
        }
        let mut scores: Vec<f64> = (0..total)
            .map(|_| (1 + cases.below(400)) as f64 / 400.0)
            .collect();
        scores.sort_by(|left, right| right.total_cmp(left));
        let direct: Vec<(MemoryId, f64)> = (0..total)
            .map(|slot| (id(slot), scores[slot as usize]))
            .collect();
        let limit = 1 + cases.below(6) as usize;
        let depth = limit + cases.below(30) as usize;

        let (expected, _) = unbounded_order(&snapshot, &direct, None, limit);
        let (order, weights) = ordered_through(&mut snapshot, &direct, limit, depth);
        assert_eq!(
            order,
            page(&expected, depth),
            "limit {limit}, depth {depth}, direct {direct:?}"
        );
        for (id, _) in &order {
            assert_eq!(Some(weights[id]), snapshot.full_weight(*id));
        }
        if snapshot.weighs.len() < total as usize {
            bounded_runs += 1;
        }
    }
    assert!(
        bounded_runs > 1_000,
        "{bounded_runs} runs left a candidate unread"
    );
}

/// A recall whose lexical lane matched a share of every memory reads the same candidates for
/// its weighed depth however many memories match: fused scores fall with lane rank, so the
/// candidates past the point where the largest weight can no longer reach the depth's last
/// weighted score stay unread at any size.
#[test]
fn weighing_reads_a_number_of_candidates_independent_of_how_many_matched() {
    let (limit, depth) = (10, 100);
    let reads = |matched: u64| {
        let mut snapshot = Snapshot::default();
        let mut direct = Vec::new();
        for slot in 0..matched {
            snapshot.add(id(slot), memory(1.0, false));
            let rank = (slot + 1) as f64;
            direct.push((id(slot), 1.0 / (f64::from(DEFAULT_K) + rank)));
        }
        let (order, _) = ordered_through(&mut snapshot, &direct, limit, depth);
        assert_eq!(order.len(), depth);
        snapshot.weighs.len()
    };
    let small = reads(10 * depth as u64);
    assert!(small < 10 * depth, "{small} of {} read", 10 * depth);
    assert_eq!(reads(100 * depth as u64), small);
}

/// A successor far below the weighed depth still takes its predecessor's place: weighing reads
/// every memory a succession reorders, so the reorder moves weighted scores only and the
/// successor carries its weight onto the page.
#[test]
fn a_successor_below_the_weighed_depth_is_weighed_and_takes_its_predecessors_place() {
    let mut snapshot = Snapshot::default();
    let mut direct = Vec::new();
    for slot in 0..200 {
        snapshot.add(id(slot), memory(1.0, false));
        direct.push((id(slot), 1.0 / (f64::from(DEFAULT_K) + (slot + 1) as f64)));
    }
    let (successor, predecessor) = (id(199), id(0));
    snapshot.displaced.push((successor, predecessor));

    let (order, weights) = ordered_through(&mut snapshot, &direct, 2, 4);
    assert_eq!(order[0].0, successor);
    assert!(weights.contains_key(&successor));
    assert!(snapshot.weighs.len() < direct.len());
}

/// A memory a later stage places on the page by rule, far below the weighed depth, is weighed
/// whatever its score, so every memory the page can hold carries its weight.
#[test]
fn a_memory_placed_by_rule_is_weighed_whatever_its_score() {
    let mut snapshot = Snapshot::default();
    let mut ranks = Vec::new();
    for slot in 0..200 {
        snapshot.add(id(slot), memory(1.0, false));
        ranks.push(fused(
            id(slot),
            1.0 / (f64::from(DEFAULT_K) + (slot + 1) as f64),
        ));
    }
    let reserved = id(150);
    let mut weighing = BoundedWeighing::new(2).ordered_through(4);
    weighing.weigh_candidates(&mut snapshot, ranks).unwrap();
    assert!(!snapshot.weighs.contains(&reserved));
    weighing.weigh_held(&mut snapshot, [reserved]).unwrap();
    let (_, weights, _, _) = weighing.finish(&mut snapshot).unwrap();
    assert_eq!(Some(weights[&reserved]), snapshot.full_weight(reserved));
}
