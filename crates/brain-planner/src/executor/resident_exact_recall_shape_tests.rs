use std::collections::HashSet;

use brain_core::{
    ClaimModality, EntityId, MemoryId, PredicateId, StatementId, StatementKind, StatementObject,
};
use brain_index::RankedItemId;
use brain_metadata::sets::{DatedCitation, MemberRole};

use super::super::membership::{
    ClaimStanding, HeldClaim, HeldPopulation, Membership, MembershipCue, TopicFloor,
};
use super::{BoundAnswer, LaneReach, RecallShape, ShapeBasis, ShapedPage, SCORE_PRECISION};
use crate::retrieval::fusion::{FusedItem, RetrieverContribution, DEFAULT_K};
use crate::retrieval::router::Retriever;

/// Shapes `ranks` where no lane reached any memory through a structural
/// binding to the cue: every lane admission is by similarity.
fn shape(
    ranks: Vec<FusedItem>,
    membership: Option<&Membership>,
    history: &[(MemoryId, MemoryId)],
    bound: BoundAnswer,
    rrf_k: u32,
    in_window: &HashSet<MemoryId>,
) -> ShapedPage {
    super::shape(
        ranks,
        membership,
        history,
        bound,
        rrf_k,
        &LaneReach::default(),
        in_window,
    )
}

/// Shapes `ranks` where a lane reached the `exactly_bound` memories through
/// a structural binding to the cue, such as a question asking about the
/// cue's entity.
fn shape_bound(
    ranks: Vec<FusedItem>,
    membership: Option<&Membership>,
    bound: BoundAnswer,
    exactly_bound: &HashSet<MemoryId>,
    in_window: &HashSet<MemoryId>,
) -> ShapedPage {
    super::shape(
        ranks,
        membership,
        &[],
        bound,
        DEFAULT_K,
        &LaneReach::new(exactly_bound.clone()),
        in_window,
    )
}

/// Page sizes a caller may ask for, from below any answer to far above it.
const TOP_KS: [usize; 4] = [1, 3, 10, 1000];

// Clinical: a patient's medications.
const PATIENT: EntityId = EntityId::from_bytes([1; 16]);
const PRESCRIBED: u32 = 11;
const ATTENDED: u32 = 12;
// Infrastructure: a service's incidents.
const SERVICE: EntityId = EntityId::from_bytes([2; 16]);
const SUFFERED: u32 = 21;
const DEPLOYED: u32 = 22;
// Legal: a firm's filings.
const FIRM: EntityId = EntityId::from_bytes([3; 16]);
const FILED: u32 = 31;
const HIRED: u32 = 32;
// Retail: a store's recalled products.
const STORE: EntityId = EntityId::from_bytes([4; 16]);
const RECALLED: u32 = 42;
const STOCKED: u32 = 41;

fn memory(holder: EntityId, slot: u8) -> MemoryId {
    MemoryId::from_raw(u128::from(holder.to_bytes()[0]) << 8 | u128::from(slot))
}

/// A memory no bound entity's claim cites: the space's other conversation.
fn background(slot: u8) -> MemoryId {
    MemoryId::from_raw(0xF000 | u128::from(slot))
}

fn claim(holder: EntityId, slot: u8, predicate: u32, topic: f32) -> HeldClaim {
    let mut statement = [0; 16];
    statement[0] = holder.to_bytes()[0];
    statement[1] = slot;
    statement[15] = 1;
    let mut value = [0x80; 16];
    value[0] = holder.to_bytes()[0];
    value[1] = slot;
    HeldClaim {
        statement: StatementId::from_bytes(statement),
        holder,
        role: MemberRole::Object,
        standing: ClaimStanding::Held,
        stated_by: None,
        predicate: PredicateId::from(predicate),
        value: StatementObject::Entity(EntityId::from_bytes(value)),
        kind: StatementKind::Fact,
        modality: ClaimModality::Actual,
        denied: false,
        event_at_unix_nanos: None,
        citations: vec![DatedCitation {
            memory: memory(holder, slot),
            at_unix_nanos: None,
        }],
        topic: Some(topic),
    }
}

fn cited_also_by(mut held: HeldClaim, also: MemoryId) -> HeldClaim {
    held.citations.push(DatedCitation {
        memory: also,
        at_unix_nanos: None,
    });
    held
}

/// Off-topic claims of `holder` from slot `from` on, scores with no outlier.
fn off_topic(holder: EntityId, predicate: u32, from: u8) -> Vec<HeldClaim> {
    [
        0.10, 0.12, 0.11, 0.13, 0.09, 0.12, 0.10, 0.11, 0.12, 0.10, 0.11, 0.13,
    ]
    .into_iter()
    .enumerate()
    .map(|(at, topic)| claim(holder, from + at as u8, predicate, topic))
    .collect()
}

fn judged(holder: EntityId, claims: Vec<HeldClaim>) -> Membership {
    judged_under(&MembershipCue::default(), holder, claims)
}

fn judged_under(cue: &MembershipCue, holder: EntityId, claims: Vec<HeldClaim>) -> Membership {
    Membership::judge(
        cue,
        vec![HeldPopulation {
            entity: holder,
            claims,
            truncated: false,
        }],
    )
}

fn lane_item(memory: MemoryId, score: f64) -> FusedItem {
    FusedItem {
        id: RankedItemId::Memory(memory),
        fused_score: score,
        contributing: vec![RetrieverContribution {
            retriever: Retriever::Semantic,
            rank: 1,
            raw_score: score as f32,
        }],
        rerank_score: None,
    }
}

/// Thirty lane candidates evenly spaced in score: an ordinary ranking in
/// which no candidate stands out. `memories` take the first places.
fn ordinary_lane(memories: &[MemoryId]) -> Vec<FusedItem> {
    let mut all: Vec<MemoryId> = memories.to_vec();
    all.extend((0..30).map(background));
    all.truncate(30);
    all.into_iter()
        .enumerate()
        .map(|(at, memory)| lane_item(memory, 0.05 - at as f64 * 0.001))
        .collect()
}

/// `ranks` with every member memory of `membership` admitted, as the
/// recall admits them before weighing.
fn with_members(mut ranks: Vec<FusedItem>, membership: &Membership) -> Vec<FusedItem> {
    membership.admit(&mut ranks);
    ranks
}

fn page(shaped: &ShapedPage) -> Vec<MemoryId> {
    shaped
        .ranks()
        .iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => id,
            _ => unreachable!("memory items only"),
        })
        .collect()
}

/// A recall with no said-at window.
fn no_window() -> HashSet<MemoryId> {
    HashSet::new()
}

/// The page the caller receives at `top_k`: the cap keeps the first.
fn capped(shaped: &ShapedPage, top_k: usize) -> Vec<MemoryId> {
    page(shaped).into_iter().take(top_k).collect()
}

#[test]
fn a_cue_whose_entity_holds_one_matching_claim_returns_only_that_claims_evidence() {
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
    ] {
        let answer = cited_also_by(claim(holder, 0, topical, 0.74), memory(holder, 90));
        let mut claims = vec![answer];
        claims.extend(off_topic(holder, other, 1));
        let membership = judged(holder, claims);
        assert_eq!(membership.admitted().count(), 1);

        // The lanes rank the off-topic claims' memories and the rest of the
        // conversation; the answer's memories are below every candidate.
        let lane: Vec<MemoryId> = (1..13).map(|slot| memory(holder, slot)).collect();
        let ranks = with_members(ordinary_lane(&lane), &membership);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );

        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(shaped.account().basis(), ShapeBasis::Evidence);
        let evidence = vec![memory(holder, 0), memory(holder, 90)];
        assert_eq!(page(&shaped), evidence);
        for top_k in [10, 1000] {
            assert_eq!(capped(&shaped, top_k), evidence, "top_k {top_k}");
        }
        assert!(
            membership.listings(|claim| shaped.lists(claim)).is_empty(),
            "a single answer lists no set"
        );
    }
}

#[test]
fn a_cue_about_a_set_returns_every_member_above_the_floor_and_nothing_below_it() {
    for (holder, topical, other) in [(FIRM, FILED, HIRED), (STORE, RECALLED, STOCKED)] {
        let topics = [0.70, 0.71, 0.72, 0.71, 0.72, 0.70];
        let mut claims: Vec<HeldClaim> = topics
            .iter()
            .enumerate()
            .map(|(slot, &topic)| claim(holder, slot as u8, topical, topic))
            .collect();
        claims.extend(off_topic(holder, other, 6));
        claims.extend(off_topic(holder, other, 18));
        let membership = judged(holder, claims);
        assert_eq!(membership.admitted().count(), 6);

        let lane: Vec<MemoryId> = (6..30).map(|slot| memory(holder, slot)).collect();
        let ranks = with_members(ordinary_lane(&lane), &membership);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );

        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        let members: Vec<MemoryId> = (0..6).map(|slot| memory(holder, slot)).collect();
        let held = page(&shaped);
        assert_eq!(held.len(), 6, "every member and nothing below the floor");
        assert!(held.iter().all(|memory| members.contains(memory)));
        // The most relevant members come first: topic 0.72, then 0.71.
        assert_eq!(held[..2], [memory(holder, 2), memory(holder, 4)]);
        assert_eq!(held[2..4], [memory(holder, 1), memory(holder, 3)]);
        assert_eq!(
            capped(&shaped, 3),
            held[..3],
            "the cap keeps the most relevant"
        );
        for top_k in [10, 1000] {
            assert_eq!(capped(&shaped, top_k), held);
        }
        let listings = membership.listings(|claim| shaped.lists(claim));
        assert_eq!(listings.len(), 1);
        assert_eq!(listings[0].members().len(), 6, "the set is listed complete");
    }
}

#[test]
fn a_cue_about_an_entity_holding_nothing_on_the_topic_returns_an_empty_page() {
    for (holder, other) in [(PATIENT, ATTENDED), (STORE, STOCKED)] {
        let membership = judged(holder, off_topic(holder, other, 0));
        assert!(membership.admitted().next().is_none());

        let lane: Vec<MemoryId> = (0..12).map(|slot| memory(holder, slot)).collect();
        let ranks = with_members(ordinary_lane(&lane), &membership);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );

        assert_eq!(shaped.account().shape(), RecallShape::None);
        for top_k in TOP_KS {
            assert!(capped(&shaped, top_k).is_empty(), "top_k {top_k}");
        }
    }
}

#[test]
fn a_cue_binding_nothing_and_matching_nothing_returns_an_empty_page() {
    for lane in [ordinary_lane(&[]), Vec::new()] {
        let shaped = shape(lane, None, &[], BoundAnswer::Open, DEFAULT_K, &no_window());
        assert_eq!(shaped.account().shape(), RecallShape::None);
        assert!(page(&shaped).is_empty());
        assert_eq!(shaped.account().member_groups(), 0);
    }
}

#[test]
fn a_cue_binding_nothing_with_clearly_relevant_memories_returns_only_those() {
    for holder in [SERVICE, FIRM] {
        let relevant = [memory(holder, 1), memory(holder, 2), memory(holder, 3)];
        let mut ranks = vec![
            lane_item(relevant[0], 0.090),
            lane_item(relevant[1], 0.088),
            lane_item(relevant[2], 0.080),
        ];
        ranks.extend(ordinary_lane(&[]).into_iter().map(|mut item| {
            item.fused_score -= 0.02;
            item
        }));
        let shaped = shape(
            ranks.clone(),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), relevant);
        assert_eq!(shaped.account().lane_admitted(), 3);

        // The other two answers have no score outside their central band,
        // so no spread: weighing setting one above them separates none.
        ranks[1].fused_score = 0.035;
        ranks[2].fused_score = 0.034;
        let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &no_window());
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), relevant);

        // One answer standing out above others that spread is a single answer.
        let answers: Vec<MemoryId> = (1..=10).map(|slot| memory(holder, slot)).collect();
        let ranks: Vec<FusedItem> = answers
            .iter()
            .enumerate()
            .map(|(at, &memory)| {
                let mut item = lane_item(memory, 0.080);
                item.fused_score = if at == 0 {
                    0.090
                } else {
                    0.040 - at as f64 * 0.001
                };
                item
            })
            .collect();
        let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &no_window());
        assert_eq!(shaped.account().lane_admitted(), 10);
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(page(&shaped), [answers[0]]);
    }
}

#[test]
fn a_lane_without_a_measurable_spread_returns_every_candidate() {
    for holder in [SERVICE, FIRM] {
        let held = [memory(holder, 1), memory(holder, 2), memory(holder, 3)];
        let ranks = vec![
            lane_item(held[0], 0.090),
            lane_item(held[1], 0.089),
            lane_item(held[2], 0.050),
        ];
        let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &no_window());
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), held);
        assert_eq!(shaped.account().lane_admitted(), 3);
        assert_eq!(shaped.account().relevance_floor(Retriever::Semantic), None);
    }
}

#[test]
fn an_unseparated_entitys_claim_is_admitted_only_when_its_memory_stands_out_in_the_lanes() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, RECALLED, STOCKED)] {
        // Three claims scored evenly about their median: none lies outside
        // the central band, so the floor separates none and membership
        // admits each.
        let claims = vec![
            claim(holder, 0, topical, 0.75),
            claim(holder, 1, other, 0.5),
            claim(holder, 2, other, 0.25),
        ];
        let membership = judged(holder, claims);
        assert_eq!(membership.admitted().count(), 3);

        let quiet = with_members(ordinary_lane(&[memory(holder, 1)]), &membership);
        let shaped = shape(
            quiet,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::None);

        let mut loud = vec![lane_item(memory(holder, 0), 0.09)];
        loud.extend(ordinary_lane(&[memory(holder, 1)]));
        let loud = with_members(loud, &membership);
        let shaped = shape(
            loud,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(page(&shaped), [memory(holder, 0)]);
        assert_eq!(shaped.account().member_groups(), 1);
    }
}

#[test]
fn top_k_never_increases_the_page() {
    let mut cases: Vec<ShapedPage> = Vec::new();
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
        (FIRM, FILED, HIRED),
    ] {
        let mut set: Vec<HeldClaim> = [0.70, 0.71, 0.72, 0.71, 0.72, 0.70]
            .iter()
            .enumerate()
            .map(|(slot, &topic)| claim(holder, slot as u8, topical, topic))
            .collect();
        set.extend(off_topic(holder, other, 6));
        let set = judged(holder, set);
        let mut single = vec![claim(holder, 0, topical, 0.74)];
        single.extend(off_topic(holder, other, 1));
        let single = judged(holder, single);
        let wrong = judged(holder, off_topic(holder, other, 0));
        for membership in [set, single, wrong] {
            let lane: Vec<MemoryId> = (6..18).map(|slot| memory(holder, slot)).collect();
            let ranks = with_members(ordinary_lane(&lane), &membership);
            cases.push(shape(
                ranks,
                Some(&membership),
                &[],
                BoundAnswer::Open,
                DEFAULT_K,
                &no_window(),
            ));
        }
    }
    for shaped in &cases {
        let admitted = page(shaped).len();
        assert_eq!(admitted as u64, shaped.account().admitted());
        for top_k in TOP_KS {
            assert_eq!(capped(shaped, top_k).len(), admitted.min(top_k));
        }
        assert_eq!(capped(shaped, 10), capped(shaped, 1000)[..admitted.min(10)]);
    }
}

const SINGLE: BoundAnswer = BoundAnswer::Lookup { answered: false };

#[test]
fn combined_facts_are_multi_and_a_lookup_is_single_only_on_a_bound_fact() {
    for (holder, topical, other) in [(SERVICE, SUFFERED, DEPLOYED), (FIRM, FILED, HIRED)] {
        let mut claims = vec![claim(holder, 0, topical, 0.74)];
        claims.extend(off_topic(holder, other, 1));
        let unbound = judged(holder, claims.clone());
        let bound = judged_under(
            &MembershipCue::new(vec![PredicateId::from(topical)], None),
            holder,
            claims,
        );
        let ranks = |membership: &Membership| with_members(ordinary_lane(&[]), membership);

        // Even the claim the cue binds is not the whole answer when the
        // answer combines facts.
        let set = shape(
            ranks(&bound),
            Some(&bound),
            &[],
            BoundAnswer::Combined,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(set.account().shape(), RecallShape::Multi);
        assert_eq!(set.account().basis(), ShapeBasis::Intent);
        assert_eq!(page(&set), [memory(holder, 0)]);

        // A lookup whose claim holds the entity under the relation the cue
        // binds.
        let lookup = shape(
            ranks(&bound),
            Some(&bound),
            &[],
            SINGLE,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(lookup.account().shape(), RecallShape::Single);
        assert_eq!(lookup.account().basis(), ShapeBasis::Intent);
        assert_eq!(page(&lookup), [memory(holder, 0)]);

        // Nothing typed: the bound claim is evidence like any other.
        let open = shape(
            ranks(&bound),
            Some(&bound),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(open.account().basis(), ShapeBasis::Evidence);

        // No relation bound: the evidence decides, never the cardinality.
        let unproved = shape(
            ranks(&unbound),
            Some(&unbound),
            &[],
            SINGLE,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(unproved.account().basis(), ShapeBasis::Evidence);
        assert_eq!(page(&unproved), [memory(holder, 0)]);

        // The proof already placed the single answer's evidence.
        let proved = shape(
            ranks(&unbound),
            Some(&unbound),
            &[],
            BoundAnswer::Lookup { answered: true },
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(proved.account().shape(), RecallShape::Single);
        assert_eq!(proved.account().basis(), ShapeBasis::Intent);
        assert!(page(&proved).is_empty());
    }
}

#[test]
fn a_cue_binding_an_entity_and_relation_with_one_matching_claim_returns_only_that_claims_evidence()
{
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, RECALLED, STOCKED)] {
        let answer = cited_also_by(claim(holder, 0, topical, 0.20), memory(holder, 90));
        let mut claims = vec![answer];
        claims.extend(off_topic(holder, other, 1));
        let membership = judged_under(
            &MembershipCue::new(vec![PredicateId::from(topical)], None),
            holder,
            claims,
        );

        // The lanes set the off-topic claims' memories apart; the answer's
        // memories are below every candidate.
        let mut ranks = vec![
            lane_item(memory(holder, 1), 0.090),
            lane_item(memory(holder, 2), 0.089),
        ];
        let lane: Vec<MemoryId> = (3..13).map(|slot| memory(holder, slot)).collect();
        ranks.extend(ordinary_lane(&lane));
        let shaped = shape(
            with_members(ranks, &membership),
            Some(&membership),
            &[],
            SINGLE,
            DEFAULT_K,
            &no_window(),
        );

        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(shaped.account().basis(), ShapeBasis::Intent);
        let evidence = vec![memory(holder, 0), memory(holder, 90)];
        assert_eq!(page(&shaped), evidence);
        assert_eq!(capped(&shaped, 1), [memory(holder, 0)]);
        for top_k in [10, 1000] {
            assert_eq!(capped(&shaped, top_k), evidence, "top_k {top_k}");
        }
    }
}

#[test]
fn a_single_answer_cue_binding_no_relation_returns_the_competing_evidence_with_the_answer() {
    for holder in [SERVICE, FIRM] {
        let competing = [memory(holder, 1), memory(holder, 2)];
        let answer = memory(holder, 3);
        // The answer is set apart by the lane but ranked below both
        // competitors, by raw score and by weighted score.
        let mut ranks = vec![
            lane_item(competing[0], 0.090),
            lane_item(competing[1], 0.088),
            lane_item(answer, 0.080),
        ];
        ranks.extend(ordinary_lane(&[]).into_iter().map(|mut item| {
            item.fused_score -= 0.02;
            item
        }));
        let shaped = shape(ranks, None, &[], SINGLE, DEFAULT_K, &no_window());

        assert_eq!(shaped.account().basis(), ShapeBasis::Evidence);
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), [competing[0], competing[1], answer]);
        assert_eq!(capped(&shaped, 1), [competing[0]], "top_k only caps");
        for top_k in [10, 1000] {
            assert_eq!(capped(&shaped, top_k), page(&shaped), "top_k {top_k}");
        }
    }
}

#[test]
fn the_shape_account_carries_the_shape_counts_floor_and_cut() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, RECALLED, STOCKED)] {
        let mut claims: Vec<HeldClaim> = [0.70, 0.71, 0.72, 0.71, 0.72, 0.70]
            .iter()
            .enumerate()
            .map(|(slot, &topic)| claim(holder, slot as u8, topical, topic))
            .collect();
        claims.extend(off_topic(holder, other, 6));
        let membership = judged(holder, claims);
        let lane: Vec<MemoryId> = (6..18).map(|slot| memory(holder, slot)).collect();
        let ranks = with_members(ordinary_lane(&lane), &membership);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );

        let mut account = shaped.account().clone();
        assert_eq!(account.shape().as_str(), "multi");
        assert_eq!(account.basis().as_str(), "evidence");
        assert_eq!(account.lane_candidates(), 30);
        assert_eq!(account.lane_admitted(), 0);
        assert!(account
            .relevance_floor(Retriever::Semantic)
            .is_some_and(f32::is_finite));
        assert_eq!(account.relevance_floor(Retriever::Lexical), None);
        assert_eq!(account.lanes().len(), 1);
        assert_eq!(account.lanes()[0].candidates, 30);
        assert_eq!(account.member_groups(), 6);
        assert_eq!(account.admitted(), 6);
        assert_eq!(account.capped(), 0);
        account.cap(4);
        assert_eq!(account.capped(), 2);
    }
}

#[test]
fn an_admitted_memory_brings_the_earlier_claims_of_its_cell_right_behind_it() {
    for holder in [PATIENT, STORE] {
        let (current, earlier) = (memory(holder, 1), memory(holder, 2));
        let mut ranks = vec![lane_item(current, 0.09)];
        ranks.extend(ordinary_lane(&[earlier]));
        let history = [(current, earlier)];

        let shaped = shape(
            ranks.clone(),
            None,
            &history,
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(page(&shaped), [current, earlier]);

        // History of a memory the shape does not admit stays off the page.
        let unrelated = [(background(5), earlier)];
        let shaped = shape(
            ranks,
            None,
            &unrelated,
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(page(&shaped), [current]);
    }
}

#[test]
fn candidates_a_lane_scores_alike_are_not_separated_by_their_place_in_the_tie() {
    // A clinical note, an incident report and a filing each matched by many
    // memories the lexical lane scores exactly alike: their fused scores
    // differ only by rank, which separates none of them.
    for holder in [PATIENT, SERVICE, FIRM] {
        let tied: Vec<MemoryId> = (1..=12).map(|slot| memory(holder, slot)).collect();
        let lane = |weight: &dyn Fn(usize) -> f64| -> Vec<FusedItem> {
            tied.iter()
                .enumerate()
                .map(|(at, &memory)| {
                    let rank = at as u32 + 1;
                    let reciprocal = 1.0 / (f64::from(DEFAULT_K) + f64::from(rank));
                    FusedItem {
                        id: RankedItemId::Memory(memory),
                        fused_score: reciprocal * weight(at),
                        contributing: vec![RetrieverContribution {
                            retriever: Retriever::Lexical,
                            rank,
                            raw_score: 0.52,
                        }],
                        rerank_score: None,
                    }
                })
                .collect()
        };
        let shaped = shape(
            lane(&|_| 1.0),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), tied);
        for top_k in TOP_KS {
            assert_eq!(capped(&shaped, top_k), tied[..top_k.min(tied.len())]);
        }

        // Weighing that sets the first far above the rest, which it spreads,
        // still answers singly.
        let weighed = |at: usize| if at == 0 { 3.0 } else { 1.0 - at as f64 * 0.02 };
        let shaped = shape(
            lane(&weighed),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(page(&shaped), [tied[0]]);
    }
}

#[test]
fn an_answer_combining_facts_gathers_every_operands_evidence_even_when_one_memory_mentions_them_all(
) {
    // Clinical: the months between two patients' admissions; infrastructure:
    // the days between two services' incidents; legal: the years between two
    // firms' filings. Each entity's event is a claim under the relation the
    // cue binds, and one memory mentions both entities, far above the rest.
    for (first, second, relation, other) in [
        (
            EntityId::from_bytes([11; 16]),
            EntityId::from_bytes([12; 16]),
            ATTENDED,
            PRESCRIBED,
        ),
        (
            EntityId::from_bytes([13; 16]),
            EntityId::from_bytes([14; 16]),
            SUFFERED,
            DEPLOYED,
        ),
        (
            EntityId::from_bytes([15; 16]),
            EntityId::from_bytes([16; 16]),
            FILED,
            HIRED,
        ),
    ] {
        let population = |holder: EntityId| {
            let mut claims = vec![claim(holder, 0, relation, 0.74)];
            claims.extend(off_topic(holder, other, 1));
            HeldPopulation {
                entity: holder,
                claims,
                truncated: false,
            }
        };
        let membership = Membership::judge(
            &MembershipCue::new(vec![PredicateId::from(relation)], None),
            vec![population(first), population(second)],
        );
        let mentions_both = background(1);
        let mut ranks = vec![lane_item(mentions_both, 0.090)];
        ranks.extend(ordinary_lane(&[]));
        let ranks = with_members(ranks, &membership);
        let events = [memory(first, 0), memory(second, 0)];

        // Read as a lookup, one bound claim would answer it alone.
        let lookup = shape(
            ranks.clone(),
            Some(&membership),
            &[],
            SINGLE,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(lookup.account().shape(), RecallShape::Single);
        assert_eq!(page(&lookup).len(), 1);

        let combined = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Combined,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(combined.account().shape(), RecallShape::Multi);
        assert_eq!(combined.account().basis(), ShapeBasis::Intent);
        let held = page(&combined);
        for evidence in events.into_iter().chain([mentions_both]) {
            assert!(held.contains(&evidence), "{evidence:?} in {held:?}");
        }
    }
}

#[test]
fn a_count_as_of_a_time_returns_every_member_up_to_it() {
    // A patient's medications, a service's incidents, a store's recalls as
    // of a date: every member claim the space holds for the entity, never
    // the one that matches the cue best.
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
        (STORE, RECALLED, STOCKED),
    ] {
        let mut claims = vec![
            claim(holder, 0, topical, 0.74),
            claim(holder, 1, topical, 0.73),
            claim(holder, 2, topical, 0.72),
        ];
        claims.extend(off_topic(holder, other, 3));
        let membership = judged_under(
            &MembershipCue::new(vec![PredicateId::from(topical)], None),
            holder,
            claims,
        );
        let ranks = with_members(ordinary_lane(&[]), &membership);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Combined,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        let held = page(&shaped);
        for slot in 0..3 {
            assert!(held.contains(&memory(holder, slot)), "{slot} in {held:?}");
        }
    }
}

#[test]
fn a_memory_said_in_the_window_leads_the_page_ahead_of_one_a_lane_set_apart() {
    for holder in [SERVICE, FIRM] {
        // Two candidates: the lane sets the first apart and cannot judge
        // the second; both are admitted.
        let (apart, said) = (memory(holder, 1), memory(holder, 2));
        let ranks = vec![lane_item(apart, 0.090), lane_item(said, 0.080)];
        let unwindowed = shape(
            ranks.clone(),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(page(&unwindowed), [apart, said]);

        let window = HashSet::from([said]);
        let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &window);
        assert_eq!(shaped.account(), unwindowed.account());
        assert_eq!(page(&shaped), [said, apart]);
        assert_eq!(shaped.admitted(), unwindowed.admitted());
        assert_eq!(
            capped(&shaped, 1),
            [said],
            "the cap keeps the window's memory"
        );
    }
}

#[test]
fn a_window_never_changes_a_single_answer_or_admits_a_memory() {
    for holder in [SERVICE, FIRM] {
        let answers: Vec<MemoryId> = (1..=10).map(|slot| memory(holder, slot)).collect();
        let ranks: Vec<FusedItem> = answers
            .iter()
            .enumerate()
            .map(|(at, &memory)| {
                let mut item = lane_item(memory, 0.080);
                item.fused_score = if at == 0 {
                    0.090
                } else {
                    0.040 - at as f64 * 0.001
                };
                item
            })
            .collect();
        // One answer stands out: single, whether the window names another
        // admitted candidate, the answer itself, or a memory never ranked.
        for window in [
            no_window(),
            HashSet::from([answers[5]]),
            HashSet::from([answers[0], answers[5]]),
            HashSet::from([background(7)]),
        ] {
            let shaped = shape(
                ranks.clone(),
                None,
                &[],
                BoundAnswer::Open,
                DEFAULT_K,
                &window,
            );
            assert_eq!(shaped.account().shape(), RecallShape::Single, "{window:?}");
            assert_eq!(page(&shaped), [answers[0]], "{window:?}");
            assert_eq!(shaped.account().admitted(), 1);
        }
    }

    // A ranked memory no lane admitted stays off the page, window or not.
    let (current, below) = (memory(PATIENT, 1), background(3));
    let mut ranks = vec![lane_item(current, 0.09)];
    ranks.extend(ordinary_lane(&[]));
    let window = HashSet::from([below]);
    let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &window);
    assert_eq!(page(&shaped), [current]);
    let shaped = shape(
        ordinary_lane(&[]),
        None,
        &[],
        BoundAnswer::Open,
        DEFAULT_K,
        &window,
    );
    assert_eq!(shaped.account().shape(), RecallShape::None);
    assert!(page(&shaped).is_empty());
}

#[test]
fn a_member_said_in_the_window_leads_the_page_and_the_set_is_unchanged() {
    for (holder, topical, other) in [(FIRM, FILED, HIRED), (STORE, RECALLED, STOCKED)] {
        let topics = [0.70, 0.71, 0.72, 0.71, 0.72, 0.70];
        let mut claims: Vec<HeldClaim> = topics
            .iter()
            .enumerate()
            .map(|(slot, &topic)| claim(holder, slot as u8, topical, topic))
            .collect();
        claims.extend(off_topic(holder, other, 6));
        claims.extend(off_topic(holder, other, 18));
        let membership = judged(holder, claims);
        let lane: Vec<MemoryId> = (6..30).map(|slot| memory(holder, slot)).collect();
        let ranks = with_members(ordinary_lane(&lane), &membership);
        let unwindowed = shape(
            ranks.clone(),
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );

        // The least topical member was said in the window; an off-topic
        // memory the shape left out was too.
        let window = HashSet::from([memory(holder, 0), memory(holder, 6)]);
        let shaped = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &window,
        );
        assert_eq!(shaped.account(), unwindowed.account());
        let mut expected = vec![memory(holder, 0)];
        expected.extend(
            page(&unwindowed)
                .into_iter()
                .filter(|m| *m != memory(holder, 0)),
        );
        assert_eq!(page(&shaped), expected);
        assert_eq!(
            membership.listings(|claim| shaped.lists(claim))[0]
                .members()
                .len(),
            6,
            "the window reorders the set, never changes it"
        );
    }
}

#[test]
fn a_window_naming_the_second_of_two_standouts_never_drops_the_first() {
    for holder in [SERVICE, FIRM] {
        let (first, second) = (memory(holder, 1), memory(holder, 2));
        let mut ranks = vec![lane_item(first, 0.090), lane_item(second, 0.085)];
        ranks.extend((0..8).map(|at| {
            let mut item = lane_item(background(at), 0.039);
            item.fused_score = 0.039 - f64::from(at) * 0.001;
            item
        }));
        let unwindowed = shape(
            ranks.clone(),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(page(&unwindowed)[0], first);

        let window = HashSet::from([second]);
        let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &window);
        assert_eq!(shaped.account(), unwindowed.account());
        let held = page(&shaped);
        assert!(held.contains(&first), "the standout stays on the page");
        let mut sorted = held.clone();
        sorted.sort_unstable();
        let mut expected = page(&unwindowed);
        expected.sort_unstable();
        assert_eq!(
            sorted, expected,
            "the window keeps the bounded page's members"
        );
        if held.contains(&second) {
            assert_eq!(held[..2], [second, first]);
        }
    }
}

/// A memory no claim of the bound entity cites that a lane sets apart above
/// an ordinary ranking: an answered question naming the entity, or a note
/// about a look-alike entity.
fn standout_beside_members(standout: MemoryId, membership: &Membership) -> Vec<FusedItem> {
    let mut ranks = vec![lane_item(standout, 0.090)];
    ranks.extend(ordinary_lane(&[]));
    with_members(ranks, membership)
}

/// One admitted member claim of `holder`, the rest of its claims off topic.
fn one_member(holder: EntityId, topical: u32, other: u32) -> Membership {
    let mut claims = vec![claim(holder, 0, topical, 0.74)];
    claims.extend(off_topic(holder, other, 1));
    let membership = judged(holder, claims);
    assert_eq!(membership.admitted().count(), 1);
    membership
}

#[test]
fn an_exactly_bound_lane_memory_backing_no_member_claim_competes_with_the_member() {
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
        (STORE, RECALLED, STOCKED),
    ] {
        let membership = one_member(holder, topical, other);
        let competing = background(40);
        for bound in [BoundAnswer::Open, SINGLE] {
            let shaped = shape_bound(
                standout_beside_members(competing, &membership),
                Some(&membership),
                bound,
                &HashSet::from([competing]),
                &no_window(),
            );
            assert_eq!(shaped.account().shape(), RecallShape::Multi, "{bound:?}");
            assert_eq!(shaped.account().basis(), ShapeBasis::Evidence);
            assert_eq!(page(&shaped), [memory(holder, 0), competing]);
            assert_eq!(shaped.admitted(), [memory(holder, 0), competing]);
            assert_eq!(capped(&shaped, 1), [memory(holder, 0)], "top_k only caps");
            for top_k in [10, 1000] {
                assert_eq!(capped(&shaped, top_k), page(&shaped), "top_k {top_k}");
            }
            let listings = membership.listings(|claim| shaped.lists(claim));
            assert_eq!(listings.len(), 1);
            assert_eq!(listings[0].members().len(), 1, "only the member is listed");
        }
    }
}

#[test]
fn a_lane_memory_admitted_by_similarity_alone_never_competes_with_the_member() {
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
        (STORE, RECALLED, STOCKED),
    ] {
        let membership = one_member(holder, topical, other);
        let similar = background(40);
        for bound in [BoundAnswer::Open, SINGLE] {
            let shaped = shape(
                standout_beside_members(similar, &membership),
                Some(&membership),
                &[],
                bound,
                DEFAULT_K,
                &no_window(),
            );
            assert_eq!(shaped.account().shape(), RecallShape::Single, "{bound:?}");
            assert_eq!(shaped.account().lane_admitted(), 1);
            assert_eq!(page(&shaped), [memory(holder, 0)]);
            for top_k in TOP_KS {
                assert!(!capped(&shaped, top_k).contains(&similar), "top_k {top_k}");
            }
            // It stays admitted for the recall's judgements, as before.
            assert_eq!(shaped.admitted(), [memory(holder, 0), similar]);
        }
    }
}

#[test]
fn an_exactly_bound_lane_memory_of_an_unadmitted_claim_competes_with_the_member() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (FIRM, FILED, HIRED)] {
        let membership = one_member(holder, topical, other);
        // The lane sets apart the memory of an off-topic claim membership
        // left out: no admitted member accounts for it.
        let off = memory(holder, 3);
        let ranks = standout_beside_members(off, &membership);
        let shaped = shape_bound(
            ranks.clone(),
            Some(&membership),
            BoundAnswer::Open,
            &HashSet::from([off]),
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(page(&shaped), [memory(holder, 0), off]);

        let similar = shape(
            ranks,
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(similar.account().shape(), RecallShape::Single);
        assert_eq!(page(&similar), [memory(holder, 0)]);
    }
}

#[test]
fn a_member_whose_memory_is_the_lane_standout_is_a_single_answer() {
    for (holder, topical, other) in [(SERVICE, SUFFERED, DEPLOYED), (STORE, RECALLED, STOCKED)] {
        let membership = one_member(holder, topical, other);
        let answer = memory(holder, 0);
        for exactly_bound in [HashSet::new(), HashSet::from([answer])] {
            let shaped = shape_bound(
                standout_beside_members(answer, &membership),
                Some(&membership),
                BoundAnswer::Open,
                &exactly_bound,
                &no_window(),
            );
            assert_eq!(shaped.account().shape(), RecallShape::Single);
            assert_eq!(shaped.account().basis(), ShapeBasis::Evidence);
            assert_eq!(shaped.account().lane_admitted(), 1);
            assert_eq!(page(&shaped), [answer]);
            assert_eq!(shaped.admitted(), [answer]);
        }
    }
}

#[test]
fn a_restated_member_takes_one_group_beside_look_alike_memories() {
    for (holder, topical, other) in [(STORE, RECALLED, STOCKED), (FIRM, FILED, HIRED)] {
        // One claim said twice: both memories cite it.
        let (said, restated) = (memory(holder, 0), memory(holder, 91));
        let mut claims = vec![cited_also_by(claim(holder, 0, topical, 0.74), restated)];
        claims.extend(off_topic(holder, other, 1));
        let membership = judged(holder, claims);
        // The lanes set apart both statements and two look-alike memories.
        let look_alikes = [background(41), background(42)];
        let mut ranks = vec![
            lane_item(said, 0.092),
            lane_item(restated, 0.091),
            lane_item(look_alikes[0], 0.090),
            lane_item(look_alikes[1], 0.089),
        ];
        ranks.extend(ordinary_lane(&[]));
        let ranks = with_members(ranks, &membership);
        // A lane reached both statements through the entity the cue names.
        let shaped = shape_bound(
            ranks,
            Some(&membership),
            BoundAnswer::Open,
            &HashSet::from([said, restated]),
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(shaped.account().member_groups(), 1);
        assert_eq!(page(&shaped), [said, restated], "one group, no look-alike");
    }
}

#[test]
fn an_exactly_bound_memory_no_lane_admits_never_competes_or_joins_the_page() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (FIRM, FILED, HIRED)] {
        let membership = one_member(holder, topical, other);
        let unadmitted = background(3);
        for exactly_bound in [HashSet::new(), HashSet::from([unadmitted])] {
            let shaped = shape_bound(
                with_members(ordinary_lane(&[]), &membership),
                Some(&membership),
                BoundAnswer::Open,
                &exactly_bound,
                &no_window(),
            );
            assert_eq!(shaped.account().lane_admitted(), 0);
            assert_eq!(shaped.account().shape(), RecallShape::Single);
            assert_eq!(page(&shaped), [memory(holder, 0)]);
            assert_eq!(shaped.admitted(), [memory(holder, 0)]);
            for top_k in TOP_KS {
                assert_eq!(capped(&shaped, top_k), [memory(holder, 0)], "top_k {top_k}");
            }
        }
    }
}

#[test]
fn a_bound_lookup_with_a_bound_fact_stays_single_beside_an_exactly_bound_lane_memory() {
    for (holder, topical, other) in [(SERVICE, SUFFERED, DEPLOYED), (FIRM, FILED, HIRED)] {
        let mut claims = vec![claim(holder, 0, topical, 0.74)];
        claims.extend(off_topic(holder, other, 1));
        let membership = judged_under(
            &MembershipCue::new(vec![PredicateId::from(topical)], None),
            holder,
            claims,
        );
        let competing = background(40);
        let shaped = shape_bound(
            standout_beside_members(competing, &membership),
            Some(&membership),
            SINGLE,
            &HashSet::from([competing]),
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(shaped.account().basis(), ShapeBasis::Intent);
        assert_eq!(page(&shaped), [memory(holder, 0)]);
        assert_eq!(shaped.admitted(), [memory(holder, 0), competing]);
    }
}

#[test]
fn an_exactly_bound_memory_of_another_member_competes_with_a_top_member_set_apart_by_topic() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, RECALLED, STOCKED)] {
        let mut claims: Vec<HeldClaim> = [0.95, 0.62, 0.60, 0.58, 0.61, 0.59]
            .iter()
            .enumerate()
            .map(|(slot, &topic)| claim(holder, slot as u8, topical, topic))
            .collect();
        claims.extend(off_topic(holder, other, 6));
        let membership = judged(holder, claims);
        let members = membership.admitted().count();
        assert!(members > 2, "{members} admitted members");

        let quiet = shape(
            with_members(ordinary_lane(&[]), &membership),
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(quiet.account().shape(), RecallShape::Single);
        assert_eq!(page(&quiet), [memory(holder, 0)]);

        let second = memory(holder, 2);
        let ranks = standout_beside_members(second, &membership);
        let similar = shape(
            ranks.clone(),
            Some(&membership),
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &no_window(),
        );
        assert_eq!(similar.account().shape(), RecallShape::Single);
        assert_eq!(page(&similar), [memory(holder, 0)]);

        let shaped = shape_bound(
            ranks,
            Some(&membership),
            BoundAnswer::Open,
            &HashSet::from([second]),
            &no_window(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        let held = page(&shaped);
        assert_eq!(held[0], memory(holder, 0));
        assert_eq!(held.len(), members);
        assert!(held.contains(&second));
    }
}

#[test]
fn a_window_never_changes_the_shape_or_admitted_set_of_a_member_and_a_competing_memory() {
    for (holder, topical, other) in [(SERVICE, SUFFERED, DEPLOYED), (STORE, RECALLED, STOCKED)] {
        let membership = one_member(holder, topical, other);
        let competing = background(40);
        let exactly_bound = HashSet::from([competing]);
        let ranks = standout_beside_members(competing, &membership);
        let unwindowed = shape_bound(
            ranks.clone(),
            Some(&membership),
            BoundAnswer::Open,
            &exactly_bound,
            &no_window(),
        );
        assert_eq!(unwindowed.account().shape(), RecallShape::Multi);
        for window in [
            HashSet::from([competing]),
            HashSet::from([memory(holder, 0)]),
            HashSet::from([background(7)]),
        ] {
            let shaped = shape_bound(
                ranks.clone(),
                Some(&membership),
                BoundAnswer::Open,
                &exactly_bound,
                &window,
            );
            assert_eq!(shaped.account(), unwindowed.account(), "{window:?}");
            assert_eq!(shaped.admitted(), unwindowed.admitted(), "{window:?}");
            let mut held = page(&shaped);
            held.sort_unstable();
            let mut expected = page(&unwindowed);
            expected.sort_unstable();
            assert_eq!(held, expected, "{window:?}");
        }
        let shaped = shape_bound(
            ranks,
            Some(&membership),
            BoundAnswer::Open,
            &exactly_bound,
            &HashSet::from([competing]),
        );
        assert_eq!(page(&shaped), [competing, memory(holder, 0)]);
    }
}

/// A deterministic sequence of factors `1 + d`, `|d|` at most one `f32`
/// epsilon: the noise of narrowing a weight to `f32`, never a difference in
/// what was computed.
fn sub_precision_jitter(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
        1.0 + (2.0 * unit - 1.0) * f64::from(f32::EPSILON)
    }
}

#[test]
fn weights_differing_below_computation_precision_shape_the_same_page_every_time() {
    for holder in [PATIENT, SERVICE] {
        // One memory two lanes agree on; many more the lexical lane scored
        // alike, whose weights differ only by rounding noise.
        let source = memory(holder, 0);
        let alike: Vec<MemoryId> = (1..70).map(|slot| memory(holder, slot)).collect();
        let mut every: Vec<MemoryId> = std::iter::once(source).chain(alike.clone()).collect();
        every.sort_unstable();
        let reciprocal = |rank: u32| 1.0 / f64::from(DEFAULT_K + rank);
        let mut pages = Vec::new();
        for seed in 0..64 {
            let mut jitter = sub_precision_jitter(seed);
            let weight = 0.75;
            let mut ranks = vec![FusedItem {
                id: RankedItemId::Memory(source),
                fused_score: (reciprocal(1) + reciprocal(70)) * weight * jitter(),
                contributing: vec![
                    RetrieverContribution {
                        retriever: Retriever::Statement,
                        rank: 1,
                        raw_score: 0.9,
                    },
                    RetrieverContribution {
                        retriever: Retriever::Lexical,
                        rank: 70,
                        raw_score: 0.2,
                    },
                ],
                rerank_score: None,
            }];
            ranks.extend(alike.iter().zip(1..).map(|(&id, rank)| FusedItem {
                id: RankedItemId::Memory(id),
                fused_score: reciprocal(rank) * weight * jitter(),
                contributing: vec![RetrieverContribution {
                    retriever: Retriever::Lexical,
                    rank,
                    raw_score: 0.5,
                }],
                rerank_score: None,
            }));

            let shaped = shape(ranks, None, &[], BoundAnswer::Open, DEFAULT_K, &no_window());
            assert_eq!(shaped.account().shape(), RecallShape::Multi, "seed {seed}");
            let mut held = page(&shaped);
            held.sort_unstable();
            assert_eq!(
                held, every,
                "seed {seed}: the tied memories stay one answer set"
            );
            pages.push(page(&shaped));
        }
        assert!(pages.windows(2).all(|pair| pair[0].len() == pair[1].len()));
    }
}

#[test]
fn a_separation_just_above_computation_precision_still_separates() {
    let rest: Vec<f32> = (10..=20).map(|step| step as f32 / 1000.0).collect();
    let floor = TopicFloor::of(rest.iter().copied()).unwrap();
    assert!(floor.spread());
    let value = f64::from(floor.value());
    let precision = f64::from(SCORE_PRECISION);
    assert!(floor.admits((value * (1.0 + 2.0 * precision)) as f32));
    assert!(!floor.admits((value * (1.0 + 0.5 * precision)) as f32));

    // The same population moved by sub-precision noise is no spread; moved
    // by a genuine margin just above precision, it is.
    let base = 0.0125_f64;
    let mut jitter = sub_precision_jitter(7);
    let noisy: Vec<f32> = (0..40).map(|_| (base * jitter()) as f32).collect();
    let noisy_floor = TopicFloor::of(noisy.iter().copied()).unwrap();
    assert!(!noisy_floor.spread());
    assert!(!noisy_floor.admits(noisy.iter().copied().fold(f32::MIN, f32::max)));
    let mut genuine: Vec<f32> = vec![base as f32; 39];
    genuine.push((base * (1.0 + 2.0 * precision)) as f32);
    let genuine_floor = TopicFloor::of(genuine.iter().copied()).unwrap();
    assert!(genuine_floor.spread());
    assert!(genuine_floor.admits(genuine[39]));
}
