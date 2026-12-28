use brain_core::{
    ClaimModality, EntityId, MemoryId, PredicateId, StatementId, StatementKind, StatementObject,
};
use brain_index::{RankedItem, RankedItemId};
use brain_metadata::sets::{DatedCitation, MemberRole};

use super::{
    bound_entities, HeldClaim, HeldPopulation, Membership, MembershipAdmission, MembershipCue,
    MembershipExclusion, TopicFloor, MEMBERSHIP_MIN_CLAIMS,
};
use crate::plan::recall::RecallSlots;
use crate::query::RowPredicateSummary;
use crate::retrieval::fusion::{fuse_recall_rrf, FusedItem, DEFAULT_K};

const PAGE: usize = 5;

// Clinical: a patient whose medications are the cue's topic and whose
// appointments and billing claims are not.
const PATIENT: EntityId = EntityId::from_bytes([1; 16]);
const PRESCRIBED: u32 = 11;
const ATTENDED: u32 = 12;
// Infrastructure: a service whose incidents are the cue's topic and whose
// deploy and ownership claims are not.
const SERVICE: EntityId = EntityId::from_bytes([2; 16]);
const SUFFERED: u32 = 21;
const DEPLOYED: u32 = 22;
// Legal: a firm whose filings are the topic.
const FIRM: EntityId = EntityId::from_bytes([3; 16]);
const FILED: u32 = 31;
const HIRED: u32 = 32;
// Retail: a store whose recalled products are the topic.
const STORE: EntityId = EntityId::from_bytes([4; 16]);
const STOCKED: u32 = 41;
const RECALLED: u32 = 42;

fn holder_byte(holder: EntityId) -> u8 {
    holder.to_bytes()[0]
}

fn memory(holder: EntityId, slot: u8) -> MemoryId {
    MemoryId::from_raw(u128::from(holder_byte(holder)) << 8 | u128::from(slot))
}

fn statement(holder: EntityId, slot: u8) -> StatementId {
    let mut bytes = [0; 16];
    bytes[0] = holder_byte(holder);
    bytes[1] = slot;
    bytes[15] = 1;
    StatementId::from_bytes(bytes)
}

fn value(holder: EntityId, slot: u8) -> StatementObject {
    let mut bytes = [0x80; 16];
    bytes[0] = holder_byte(holder);
    bytes[1] = slot;
    StatementObject::Entity(EntityId::from_bytes(bytes))
}

fn claim(holder: EntityId, slot: u8, predicate: u32, topic: Option<f32>) -> HeldClaim {
    HeldClaim {
        statement: statement(holder, slot),
        holder,
        role: MemberRole::Object,
        predicate: PredicateId::from(predicate),
        value: value(holder, slot),
        kind: StatementKind::Fact,
        modality: ClaimModality::Actual,
        denied: false,
        event_at_unix_nanos: None,
        citations: vec![DatedCitation {
            memory: memory(holder, slot),
            at_unix_nanos: None,
        }],
        topic,
    }
}

/// `on` claims under `topical` scoring near 0.7 and `off` claims under
/// `other` scoring between 0.08 and 0.22, on-topic slots first.
fn population(
    holder: EntityId,
    (topical, on): (u32, u8),
    (other, off): (u32, u8),
) -> HeldPopulation {
    let mut claims = Vec::new();
    for slot in 0..on {
        claims.push(claim(
            holder,
            slot,
            topical,
            Some(0.68 + f32::from(slot % 5) * 0.01),
        ));
    }
    for at in 0..off {
        claims.push(claim(
            holder,
            on + at,
            other,
            Some(0.08 + f32::from(at % 15) * 0.01),
        ));
    }
    HeldPopulation {
        entity: holder,
        claims,
        truncated: false,
    }
}

fn member_slots(membership: &Membership, holder: EntityId) -> Vec<u8> {
    membership
        .members()
        .iter()
        .filter(|claim| claim.holder == holder)
        .map(|claim| claim.statement.to_bytes()[1])
        .collect()
}

/// A lane ranking `memories` in order.
fn lane(memories: &[MemoryId]) -> Vec<RankedItem> {
    memories
        .iter()
        .enumerate()
        .map(|(at, id)| RankedItem {
            id: RankedItemId::Memory(*id),
            rank: at as u32 + 1,
            score: 1.0 - at as f32 / 100.0,
            snippet: None,
        })
        .collect()
}

fn ranked(memories: &[MemoryId]) -> Vec<FusedItem> {
    let lane = lane(memories);
    fuse_recall_rrf(&lane, &lane, &[], &[], DEFAULT_K)
}

fn ids(ranks: &[FusedItem]) -> Vec<MemoryId> {
    ranks
        .iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => id,
            _ => unreachable!("memory items only"),
        })
        .collect()
}

#[test]
fn the_topic_floor_is_the_median_plus_two_normal_scaled_absolute_deviations() {
    let floor = TopicFloor::of([0.1, 0.2, 0.3, 0.4, 0.5]).expect("five scores");
    // median 0.3; absolute deviations 0.2, 0.1, 0, 0.1, 0.2 → median 0.1.
    assert!((floor.value() - (0.3 + 2.0 * 1.4826 * 0.1)).abs() < 1e-5);

    let even = TopicFloor::of([0.2, 0.4, f32::NAN, 0.6, 0.8]).expect("finite scores");
    // NaN is ignored; median 0.5; deviations 0.3, 0.1, 0.1, 0.3 → 0.2.
    assert!((even.value() - (0.5 + 2.0 * 1.4826 * 0.2)).abs() < 1e-5);

    assert_eq!(TopicFloor::of([]), None);
    assert_eq!(TopicFloor::of([f32::NAN]), None);
}

#[test]
fn a_list_question_admits_every_on_topic_claim_even_past_the_page() {
    let cue = MembershipCue::default();
    let membership = Membership::judge(
        &cue,
        vec![
            population(PATIENT, (PRESCRIBED, 12), (ATTENDED, 28)),
            population(SERVICE, (SUFFERED, 9), (DEPLOYED, 20)),
        ],
    );

    assert_eq!(
        member_slots(&membership, PATIENT),
        (0..12).collect::<Vec<_>>()
    );
    assert_eq!(
        member_slots(&membership, SERVICE),
        (0..9).collect::<Vec<_>>()
    );
    assert_eq!(membership.account().members(), 21);
    assert_eq!(
        membership
            .account()
            .admitted(MembershipAdmission::AboveFloor),
        21
    );

    // The lanes found three medications and three incidents among
    // twenty unrelated memories; the page holds five.
    let mut lane_memories: Vec<MemoryId> = (100..120).map(|slot| memory(STORE, slot)).collect();
    lane_memories.insert(7, memory(PATIENT, 3));
    lane_memories.insert(12, memory(SERVICE, 1));
    lane_memories.insert(15, memory(PATIENT, 9));
    lane_memories.insert(18, memory(SERVICE, 8));
    lane_memories.insert(20, memory(PATIENT, 0));
    lane_memories.insert(22, memory(SERVICE, 4));
    let mut ranks = ranked(&lane_memories);
    let before = ranks.len();

    let added = membership.admit(&mut ranks);
    assert_eq!(added, 21 - 6);
    assert_eq!(ranks.len(), before + added, "admission removes nothing");
    membership.place(&mut ranks);

    let order = ids(&ranks);
    let members: Vec<MemoryId> = membership.memories().to_vec();
    assert_eq!(members.len(), 21);
    assert!(
        order[..members.len()]
            .iter()
            .all(|memory| members.contains(memory)),
        "every member precedes every other candidate: {order:?}"
    );
    assert!(order[..PAGE].iter().all(|memory| members.contains(memory)));
    // Members the lanes ranked keep their ranked order ahead of the rest.
    assert_eq!(
        order[..6],
        [
            memory(PATIENT, 3),
            memory(SERVICE, 1),
            memory(PATIENT, 9),
            memory(SERVICE, 8),
            memory(PATIENT, 0),
            memory(SERVICE, 4),
        ]
    );

    let listings = membership.listings();
    assert_eq!(listings.len(), 2);
    assert_eq!(listings[0].holder(), PATIENT);
    assert_eq!(listings[0].members().len(), 12);
    assert_eq!(listings[0].total(), 12);
    assert!(!listings[0].truncated());
    assert_eq!(listings[1].holder(), SERVICE);
    assert_eq!(listings[1].members().len(), 9);
    assert!(listings[1].members().iter().all(|member| {
        member.predicate == PredicateId::from(SUFFERED)
            && member.occurrences.len() == 1
            && member.role == MemberRole::Object
    }));
}

#[test]
fn claims_of_a_bound_entity_on_an_unrelated_topic_are_excluded() {
    let membership = Membership::judge(
        &MembershipCue::default(),
        vec![
            population(FIRM, (FILED, 4), (HIRED, 16)),
            population(STORE, (RECALLED, 3), (STOCKED, 30)),
        ],
    );

    assert_eq!(member_slots(&membership, FIRM), vec![0, 1, 2, 3]);
    assert_eq!(member_slots(&membership, STORE), vec![0, 1, 2]);
    assert_eq!(
        membership
            .account()
            .excluded(MembershipExclusion::BelowFloor),
        16 + 30
    );
    assert!(membership
        .members()
        .iter()
        .all(|claim| claim.predicate == PredicateId::from(FILED)
            || claim.predicate == PredicateId::from(RECALLED)));
    let floors = membership.account().floors();
    assert_eq!(floors.len(), 2);
    assert!(floors.iter().all(|floor| floor.is_some_and(|f| f < 0.68)));
}

#[test]
fn an_entity_with_fewer_claims_than_the_minimum_admits_every_claim() {
    let small = MEMBERSHIP_MIN_CLAIMS as u8 - 1;
    let mut clinical = population(PATIENT, (PRESCRIBED, 1), (ATTENDED, small - 2));
    clinical.claims.push(claim(PATIENT, 50, ATTENDED, None));
    let infra = population(SERVICE, (SUFFERED, 0), (DEPLOYED, 3));

    let membership = Membership::judge(&MembershipCue::default(), vec![clinical, infra]);

    assert_eq!(member_slots(&membership, PATIENT).len(), usize::from(small));
    assert_eq!(member_slots(&membership, SERVICE), vec![0, 1, 2]);
    assert_eq!(
        membership
            .account()
            .admitted(MembershipAdmission::SmallEntity),
        u64::from(small) + 3
    );
    assert_eq!(membership.account().floors(), &[None, None]);
}

#[test]
fn without_a_bound_entity_or_a_member_the_page_keeps_its_ranking() {
    assert!(bound_entities(&RecallSlots::unbound(RowPredicateSummary::Unfiltered)).is_empty());

    for holder in [FIRM, STORE] {
        let lane_memories: Vec<MemoryId> = (0..12).map(|slot| memory(holder, slot)).collect();
        let mut ranks = ranked(&lane_memories);
        let before = ids(&ranks);

        let none = Membership::judge(&MembershipCue::default(), Vec::new());
        assert_eq!(none.admit(&mut ranks), 0);
        none.place(&mut ranks);
        assert_eq!(ids(&ranks), before);

        // Every claim scores alike, so none lies above its entity's median.
        let flat = HeldPopulation {
            entity: holder,
            claims: (0..10)
                .map(|slot| claim(holder, slot, HIRED, Some(0.3)))
                .collect(),
            truncated: false,
        };
        let flat = Membership::judge(&MembershipCue::default(), vec![flat]);
        assert!(flat.members().is_empty());
        assert_eq!(flat.admit(&mut ranks), 0);
        flat.place(&mut ranks);
        assert_eq!(ids(&ranks), before);
    }
}

#[test]
fn members_fewer_than_the_page_are_followed_by_the_ranking() {
    for (holder, topical, other) in [
        (PATIENT, PRESCRIBED, ATTENDED),
        (SERVICE, SUFFERED, DEPLOYED),
    ] {
        let membership = Membership::judge(
            &MembershipCue::default(),
            vec![population(holder, (topical, 2), (other, 18))],
        );
        assert_eq!(member_slots(&membership, holder), vec![0, 1]);

        // The lanes rank every claim's memory, the two members at 6 and 14.
        let mut lane_memories: Vec<MemoryId> = (2..20).map(|slot| memory(holder, slot)).collect();
        lane_memories.insert(6, memory(holder, 0));
        lane_memories.insert(14, memory(holder, 1));
        let mut ranks = ranked(&lane_memories);
        let before = ids(&ranks);

        assert_eq!(membership.admit(&mut ranks), 0);
        membership.place(&mut ranks);
        let after = ids(&ranks);

        assert_eq!(after.len(), before.len(), "the page never shrinks");
        assert_eq!(after[..2], [memory(holder, 0), memory(holder, 1)]);
        let rest: Vec<MemoryId> = before
            .iter()
            .copied()
            .filter(|id| *id != memory(holder, 0) && *id != memory(holder, 1))
            .collect();
        assert_eq!(after[2..], rest[..], "the ranking fills the page in order");
    }
}

#[test]
fn the_cue_time_window_excludes_members_dated_before_it() {
    const FROM: u64 = 1_000;
    let cue = MembershipCue::new(vec![PredicateId::from(HIRED)], Some(FROM));

    let mut legal = population(FIRM, (FILED, 4), (STOCKED, 16));
    legal.claims[0].event_at_unix_nanos = Some(FROM - 1);
    legal.claims[1].event_at_unix_nanos = Some(FROM);
    legal.claims[2].event_at_unix_nanos = Some(FROM + 5);
    // Slot 3 is undated, so the window cannot place it.
    legal.claims[4].predicate = PredicateId::from(HIRED);
    legal.claims[4].event_at_unix_nanos = Some(FROM - 10);
    legal.claims[5].predicate = PredicateId::from(HIRED);
    legal.claims[5].event_at_unix_nanos = Some(FROM + 10);

    let mut retail: Vec<HeldClaim> = (0..3)
        .map(|slot| claim(STORE, slot, RECALLED, Some(0.1)))
        .collect();
    retail[0].event_at_unix_nanos = Some(FROM - 3);
    retail[1].event_at_unix_nanos = Some(FROM + 3);
    let retail = HeldPopulation {
        entity: STORE,
        claims: retail,
        truncated: false,
    };

    let membership = Membership::judge(&cue, vec![legal, retail]);

    assert_eq!(member_slots(&membership, FIRM), vec![1, 2, 5]);
    assert_eq!(member_slots(&membership, STORE), vec![1]);
    assert_eq!(
        membership
            .account()
            .admitted(MembershipAdmission::SlotBound),
        1
    );
    // Slots 0, 3 and 4 of the firm and 0 and 2 of the store, and every
    // undated off-topic claim of the firm.
    assert_eq!(
        membership
            .account()
            .excluded(MembershipExclusion::OutsideTime),
        5 + 14
    );
}

#[test]
fn a_denied_member_places_its_memory_but_is_never_listed_as_affirmed() {
    for (holder, topical, other) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, RECALLED, STOCKED)] {
        let mut people = population(holder, (topical, 3), (other, 12));
        people.claims[1].denied = true;
        let membership = Membership::judge(&MembershipCue::default(), vec![people]);

        assert_eq!(member_slots(&membership, holder), vec![0, 1, 2]);
        assert!(membership.memories().contains(&memory(holder, 1)));
        let listings = membership.listings();
        assert_eq!(listings.len(), 1);
        assert_eq!(listings[0].members().len(), 2);
        assert!(listings[0]
            .members()
            .iter()
            .all(|member| member.statement != statement(holder, 1)));
    }
}

#[test]
fn a_slot_bound_claim_below_the_floor_is_a_member_and_an_unscored_one_is_not() {
    let cue = MembershipCue::new(
        vec![PredicateId::from(HIRED), PredicateId::from(DEPLOYED)],
        None,
    );
    let mut legal = population(FIRM, (FILED, 2), (STOCKED, 12));
    legal.claims.push(claim(FIRM, 60, HIRED, Some(0.05)));
    legal.claims.push(claim(FIRM, 61, STOCKED, None));
    let mut infra = population(SERVICE, (SUFFERED, 2), (ATTENDED, 12));
    infra.claims.push(claim(SERVICE, 60, DEPLOYED, None));

    let membership = Membership::judge(&cue, vec![legal, infra]);

    assert_eq!(member_slots(&membership, FIRM), vec![0, 1, 60]);
    assert_eq!(member_slots(&membership, SERVICE), vec![0, 1, 60]);
    assert_eq!(
        membership
            .account()
            .admitted(MembershipAdmission::SlotBound),
        2
    );
    assert_eq!(
        membership.account().excluded(MembershipExclusion::Unscored),
        1
    );
}

#[test]
fn a_claim_joining_two_bound_entities_is_one_member() {
    let mut clinical = population(PATIENT, (PRESCRIBED, 2), (ATTENDED, 10));
    let mut legal = population(FIRM, (FILED, 2), (HIRED, 10));
    // The patient retained the firm: one claim, read from both ends.
    let shared = clinical.claims[0].clone();
    legal.claims[0] = HeldClaim {
        holder: FIRM,
        role: MemberRole::Subject,
        value: StatementObject::Entity(PATIENT),
        ..shared.clone()
    };
    clinical.claims[0] = shared;

    let membership = Membership::judge(&MembershipCue::default(), vec![clinical, legal]);

    let statements: Vec<StatementId> = membership
        .members()
        .iter()
        .map(|claim| claim.statement)
        .collect();
    assert_eq!(statements.len(), 3);
    assert_eq!(
        statements
            .iter()
            .filter(|id| **id == statement(PATIENT, 0))
            .count(),
        1
    );
    assert_eq!(membership.memories().len(), 3);
}

#[test]
fn an_empty_space_has_no_members_and_changes_no_page() {
    for entity in [PATIENT, SERVICE] {
        let membership = Membership::judge(
            &MembershipCue::default(),
            vec![HeldPopulation {
                entity,
                claims: Vec::new(),
                truncated: false,
            }],
        );
        assert!(membership.members().is_empty());
        assert!(membership.memories().is_empty());
        assert!(membership.listings().is_empty());
        assert_eq!(membership.account().candidates(), 0);
        assert_eq!(membership.account().entities(), &[entity]);

        let mut ranks = Vec::new();
        assert_eq!(membership.admit(&mut ranks), 0);
        membership.place(&mut ranks);
        assert!(ranks.is_empty());
    }
}

#[test]
fn a_truncated_read_marks_its_listing_truncated() {
    let mut clinical = population(PATIENT, (PRESCRIBED, 3), (ATTENDED, 12));
    clinical.truncated = true;
    let infra = population(SERVICE, (SUFFERED, 3), (DEPLOYED, 12));

    let membership = Membership::judge(&MembershipCue::default(), vec![clinical, infra]);

    assert_eq!(membership.account().truncated(), &[PATIENT]);
    let listings = membership.listings();
    assert!(listings[0].truncated());
    assert!(!listings[1].truncated());
}
