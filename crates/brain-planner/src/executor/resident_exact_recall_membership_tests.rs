use brain_core::{
    ClaimModality, EntityId, MemoryId, PredicateId, StatementId, StatementKind, StatementObject,
};
use brain_index::{RankedItem, RankedItemId};
use brain_metadata::sets::{DatedCitation, MemberRole};

use super::{
    bound_entities, reaches_of, ClaimStanding, HeldClaim, HeldPopulation, Membership,
    MembershipAdmission, MembershipCue, MembershipExclusion, Reach, TopicFloor,
};
use crate::plan::recall::{ModalitySlot, RecallSlots};
use crate::query::RowPredicateSummary;
use crate::retrieval::fusion::{fuse_recall_rrf, FusedItem, DEFAULT_K};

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
        standing: ClaimStanding::Held,
        stated_by: None,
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
        .admitted()
        .map(|(claim, _)| claim)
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
fn a_score_population_has_a_spread_only_when_a_score_lies_outside_its_central_band() {
    // Scores outside median ± deviation: the deviation measures a spread.
    assert!(TopicFloor::of([0.1, 0.2, 0.3, 0.4, 0.5]).unwrap().spread());
    assert!(TopicFloor::of([0.04, 0.035, 0.034, 0.033, 0.031])
        .unwrap()
        .spread());
    // Most scores one value and others apart from it: the band is that
    // value, and the floor sets apart the scores above it.
    let crowd = TopicFloor::of([0.41, 0.18, 0.18, 0.18, 0.18]).unwrap();
    assert!(crowd.spread() && crowd.admits(0.41) && !crowd.admits(0.18));
    // Every score one value.
    assert!(!TopicFloor::of([0.3]).unwrap().spread());
    assert!(!TopicFloor::of([0.3; 12]).unwrap().spread());
    // Every score on the band's edge: two scores, or three evenly spaced,
    // however close or far apart.
    for pair in [[0.035, 0.034], [0.089, 0.050], [0.9, 0.1]] {
        assert!(!TopicFloor::of(pair).unwrap().spread(), "{pair:?}");
    }
    assert!(!TopicFloor::of([0.75, 0.5, 0.25]).unwrap().spread());
    // One value with weaker scores under it: nothing lies above the band.
    assert!(!TopicFloor::of([0.52, 0.52, 0.52, 0.52, 0.31])
        .unwrap()
        .spread());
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
    let listings = membership.listings(|_| true);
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
        .admitted()
        .map(|(claim, _)| claim)
        .all(|claim| claim.predicate == PredicateId::from(FILED)
            || claim.predicate == PredicateId::from(RECALLED)));
    let floors = membership.account().floors();
    assert_eq!(floors.len(), 2);
    assert!(floors.iter().all(|floor| floor.is_some_and(|f| f < 0.68)));
}

/// Claims of `holder` under `predicate` scored `topics`, slots in order.
fn scored(holder: EntityId, predicate: u32, topics: &[f32]) -> Vec<HeldClaim> {
    topics
        .iter()
        .enumerate()
        .map(|(slot, &topic)| claim(holder, slot as u8, predicate, Some(topic)))
        .collect()
}

#[test]
fn an_entity_whose_scores_have_no_spread_admits_every_claim() {
    // The patient's scores are one value. The service's lie evenly about
    // their median: none outside the central band. Neither floor separates
    // a claim, the unscored one included.
    let mut clinical = scored(PATIENT, ATTENDED, &[0.5; 5]);
    clinical[4].predicate = PredicateId::from(PRESCRIBED);
    clinical.push(claim(PATIENT, 50, ATTENDED, None));
    let clinical = HeldPopulation {
        entity: PATIENT,
        claims: clinical,
        truncated: false,
    };
    let infra = HeldPopulation {
        entity: SERVICE,
        claims: scored(SERVICE, DEPLOYED, &[0.25, 0.5, 0.75]),
        truncated: false,
    };

    let membership = Membership::judge(&MembershipCue::default(), vec![clinical, infra]);

    assert_eq!(member_slots(&membership, PATIENT), vec![0, 1, 2, 3, 4, 50]);
    assert_eq!(member_slots(&membership, SERVICE), vec![0, 1, 2]);
    assert_eq!(
        membership
            .account()
            .admitted(MembershipAdmission::Unseparated),
        6 + 3
    );
    assert_eq!(membership.account().floors(), &[None, None]);
}

#[test]
fn without_a_bound_entity_or_a_member_membership_admits_nothing() {
    assert!(bound_entities(&RecallSlots::unbound(RowPredicateSummary::Unfiltered)).is_empty());

    for holder in [FIRM, STORE] {
        let lane_memories: Vec<MemoryId> = (0..12).map(|slot| memory(holder, slot)).collect();
        let mut ranks = ranked(&lane_memories);
        let before = ids(&ranks);

        let none = Membership::judge(&MembershipCue::default(), Vec::new());
        assert_eq!(none.admit(&mut ranks), 0);
        assert_eq!(ids(&ranks), before);

        // The claims' scores spread evenly, so none lies above its entity's
        // floor.
        let flat = population(holder, (HIRED, 0), (HIRED, 10));
        let flat = Membership::judge(&MembershipCue::default(), vec![flat]);
        assert!(flat.admitted().next().is_none());
        assert_eq!(flat.admit(&mut ranks), 0);
        assert_eq!(ids(&ranks), before);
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
        let listings = membership.listings(|_| true);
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
        .admitted()
        .map(|(claim, _)| claim)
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
fn an_empty_space_has_no_members_and_admits_no_memory() {
    for entity in [PATIENT, SERVICE] {
        let membership = Membership::judge(
            &MembershipCue::default(),
            vec![HeldPopulation {
                entity,
                claims: Vec::new(),
                truncated: false,
            }],
        );
        assert!(membership.admitted().next().is_none());
        assert!(membership.memories().is_empty());
        assert!(membership.listings(|_| true).is_empty());
        assert_eq!(membership.account().candidates(), 0);
        assert_eq!(membership.account().entities(), &[entity]);

        let mut ranks = Vec::new();
        assert_eq!(membership.admit(&mut ranks), 0);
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
    let listings = membership.listings(|_| true);
    assert!(listings[0].truncated());
    assert!(!listings[1].truncated());
}

fn modal(mut held: HeldClaim, modality: ClaimModality) -> HeldClaim {
    held.modality = modality;
    held
}

/// `modal` claims of `modality` scoring 0.1 under `predicate`, then
/// `actual` actual claims scoring near 0.7 under the same predicate.
fn modal_population(
    holder: EntityId,
    predicate: u32,
    (modality, modal_claims): (ClaimModality, u8),
    actual: u8,
) -> HeldPopulation {
    let mut claims: Vec<HeldClaim> = (0..modal_claims)
        .map(|slot| modal(claim(holder, slot, predicate, Some(0.1)), modality))
        .collect();
    claims.extend((modal_claims..modal_claims + actual).map(|slot| {
        claim(
            holder,
            slot,
            predicate,
            Some(0.68 + f32::from(slot % 5) * 0.01),
        )
    }));
    HeldPopulation {
        entity: holder,
        claims,
        truncated: false,
    }
}

#[test]
fn a_recommendation_cue_admits_recommended_claims_and_excludes_actual_ones() {
    let populations = || {
        vec![
            // Retail: products suggested to a store, and stock it holds.
            modal_population(STORE, STOCKED, (ClaimModality::Recommended, 4), 8),
            // Clinical: treatments advised for a patient, and ones given.
            modal_population(PATIENT, PRESCRIBED, (ClaimModality::Recommended, 3), 9),
        ]
    };
    let cue = MembershipCue::default()
        .with_modality(ModalitySlot::of_cue("What was recommended to the store?"));

    let membership = Membership::judge(&cue, populations());

    assert_eq!(member_slots(&membership, STORE), vec![0, 1, 2, 3]);
    assert_eq!(member_slots(&membership, PATIENT), vec![0, 1, 2]);
    assert!(membership
        .admitted()
        .all(|(claim, _)| claim.modality == ClaimModality::Recommended));
    let account = membership.account();
    assert_eq!(account.modalities(), &[ClaimModality::Recommended]);
    assert_eq!(account.modality_labels(), "recommended");
    assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 7);
    assert_eq!(account.excluded(MembershipExclusion::OtherModality), 8 + 9);
    assert_eq!(account.admitted(MembershipAdmission::AboveFloor), 0);

    // The same claims under a cue naming no modality are judged by topic.
    let plain =
        MembershipCue::default().with_modality(ModalitySlot::of_cue("What does the store carry?"));
    let unchanged = Membership::judge(&plain, populations());
    assert_eq!(
        unchanged,
        Membership::judge(&MembershipCue::default(), populations())
    );
    let account = unchanged.account();
    assert!(account.modalities().is_empty());
    assert_eq!(account.modality_labels(), "");
    assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 0);
    assert_eq!(account.excluded(MembershipExclusion::OtherModality), 0);
}

#[test]
fn an_intent_cue_binds_intended_claims_and_keeps_the_relations_its_slot_binds() {
    // Infrastructure: a service's planned changes; legal: a firm's planned
    // filings. Each also holds one actual claim under the bound relation.
    let mut infra = modal_population(SERVICE, SUFFERED, (ClaimModality::Intended, 3), 7);
    infra.claims.push(claim(SERVICE, 10, DEPLOYED, Some(0.05)));
    let mut legal = modal_population(FIRM, HIRED, (ClaimModality::Intended, 3), 7);
    legal.claims.push(claim(FIRM, 10, FILED, None));
    let modality = ModalitySlot::of_cue("What does the team intend for the service?");
    assert_eq!(modality.modalities(), &[ClaimModality::Intended]);
    let cue = MembershipCue::new(
        vec![PredicateId::from(DEPLOYED), PredicateId::from(FILED)],
        None,
    )
    .with_modality(modality);

    let membership = Membership::judge(&cue, vec![infra, legal]);

    assert_eq!(member_slots(&membership, SERVICE), vec![0, 1, 2, 10]);
    assert_eq!(member_slots(&membership, FIRM), vec![0, 1, 2, 10]);
    let account = membership.account();
    assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 6);
    assert_eq!(account.admitted(MembershipAdmission::SlotBound), 2);
    assert_eq!(account.excluded(MembershipExclusion::OtherModality), 14);
    assert_eq!(account.excluded(MembershipExclusion::Unscored), 0);
}

#[test]
fn a_named_modality_excludes_other_modalities_and_respects_the_time_window() {
    const FROM: u64 = 5_000;
    // Clinical and retail entities whose topic floors separate nothing.
    let mut clinical = modal_population(PATIENT, PRESCRIBED, (ClaimModality::Recommended, 2), 2);
    clinical.claims[0].event_at_unix_nanos = Some(FROM - 1);
    clinical.claims[1].event_at_unix_nanos = Some(FROM + 1);
    clinical.claims[2].event_at_unix_nanos = Some(FROM + 1);
    let mut retail = modal_population(STORE, RECALLED, (ClaimModality::Desired, 1), 2);
    for held in &mut retail.claims {
        held.event_at_unix_nanos = Some(FROM);
    }
    retail.claims[1].modality = ClaimModality::Recommended;
    let cue = MembershipCue::new(Vec::new(), Some(FROM))
        .with_modality(ModalitySlot::bound(&[ClaimModality::Recommended]));

    let membership = Membership::judge(&cue, vec![clinical, retail]);

    assert_eq!(member_slots(&membership, PATIENT), vec![1]);
    assert_eq!(member_slots(&membership, STORE), vec![1]);
    let account = membership.account();
    assert_eq!(account.admitted(MembershipAdmission::Unseparated), 0);
    assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 2);
    // The patient's undated actual claim and its claim dated before the
    // window fall outside it; its dated actual claim and the store's
    // desired and actual claims are of another modality.
    assert_eq!(account.excluded(MembershipExclusion::OutsideTime), 2);
    assert_eq!(account.excluded(MembershipExclusion::OtherModality), 3);
}

#[test]
fn a_cue_saying_actually_binds_no_modality_and_leaves_membership_unchanged() {
    for (holder, predicate, cue) in [
        (PATIENT, PRESCRIBED, "What did the patient actually take?"),
        (
            SERVICE,
            SUFFERED,
            "Which incidents actually hit the service?",
        ),
    ] {
        let modality = ModalitySlot::of_cue(cue);
        assert!(!modality.is_bound(), "{cue:?}");
        let populations = || {
            vec![modal_population(
                holder,
                predicate,
                (ClaimModality::Recommended, 3),
                9,
            )]
        };

        let membership = Membership::judge(
            &MembershipCue::default().with_modality(modality),
            populations(),
        );

        assert_eq!(
            membership,
            Membership::judge(&MembershipCue::default(), populations())
        );
        let account = membership.account();
        assert!(account.modalities().is_empty());
        assert_eq!(account.excluded(MembershipExclusion::OtherModality), 0);
        assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 0);
    }
}

// A clinician who advises patients and an associate who advises shoppers:
// each states claims about others without standing at either end.
const CLINICIAN: EntityId = EntityId::from_bytes([5; 16]);
const ADVISED_DOSE: u32 = 51;
const ASSOCIATE: EntityId = EntityId::from_bytes([6; 16]);
const SUGGESTED_PRODUCT: u32 = 61;

/// A claim `holder` stated about another entity, of `modality`.
fn stated(holder: EntityId, slot: u8, predicate: u32, modality: ClaimModality) -> HeldClaim {
    HeldClaim {
        standing: ClaimStanding::Stated,
        stated_by: Some(holder),
        ..modal(claim(holder, slot, predicate, Some(0.1)), modality)
    }
}

/// `held` actual claims at `holder`'s end, then `recommended` recommended
/// and one actual claim `holder` only stated.
fn advisor_population(
    holder: EntityId,
    predicate: u32,
    held: u8,
    recommended: u8,
) -> HeldPopulation {
    let mut claims: Vec<HeldClaim> = (0..held)
        .map(|slot| claim(holder, slot, predicate, Some(0.68)))
        .collect();
    claims.extend(
        (held..held + recommended)
            .map(|slot| stated(holder, slot, predicate, ClaimModality::Recommended)),
    );
    claims.push(stated(
        holder,
        held + recommended,
        predicate,
        ClaimModality::Actual,
    ));
    HeldPopulation {
        entity: holder,
        claims,
        truncated: false,
    }
}

#[test]
fn a_modality_cue_admits_what_the_bound_entity_stated_about_others() {
    let populations = || {
        vec![
            advisor_population(CLINICIAN, ADVISED_DOSE, 2, 3),
            advisor_population(ASSOCIATE, SUGGESTED_PRODUCT, 1, 2),
        ]
    };
    let cue =
        MembershipCue::default().with_modality(ModalitySlot::bound(&[ClaimModality::Recommended]));

    let membership = Membership::judge(&cue, populations());

    // The recommendations each advisor stated are members; the actual claim
    // each only stated and the actual claims each holds are not.
    assert_eq!(member_slots(&membership, CLINICIAN), vec![2, 3, 4]);
    assert_eq!(member_slots(&membership, ASSOCIATE), vec![1, 2]);
    assert!(membership.admitted().all(|(claim, _)| {
        claim.standing == ClaimStanding::Stated && claim.stated_by == Some(claim.holder)
    }));
    let account = membership.account();
    assert_eq!(account.admitted(MembershipAdmission::ModalityBound), 5);
    assert_eq!(
        account.excluded(MembershipExclusion::OtherModality),
        (2 + 1) + (1 + 1)
    );
    assert_eq!(account.excluded(MembershipExclusion::StatedOnly), 0);
    // Their memories lead the page, but a stated claim is not one of the
    // advisor's holdings, so no listing carries it.
    assert_eq!(membership.memories().len(), 5);
    assert!(membership.listings(|_| true).is_empty());
}

#[test]
fn a_cue_naming_no_modality_never_admits_a_claim_the_entity_only_stated() {
    // Infrastructure: an on-call engineer's advice about other services;
    // legal: counsel's advice about other parties. Both populations whose
    // floor separates nothing, where every held claim is a member.
    for (holder, predicate) in [(SERVICE, DEPLOYED), (FIRM, FILED)] {
        let mut population = advisor_population(holder, predicate, 2, 2);
        population.claims[2].topic = Some(0.99);

        let membership = Membership::judge(&MembershipCue::default(), vec![population]);

        assert_eq!(member_slots(&membership, holder), vec![0, 1]);
        let account = membership.account();
        assert_eq!(account.admitted(MembershipAdmission::Unseparated), 2);
        assert_eq!(account.excluded(MembershipExclusion::StatedOnly), 3);
        assert_eq!(membership.listings(|_| true).len(), 1);
        assert_eq!(membership.listings(|_| true)[0].members().len(), 2);
    }

    // An empty population stays empty under a modality cue.
    let cue =
        MembershipCue::default().with_modality(ModalitySlot::bound(&[ClaimModality::Recommended]));
    let empty = Membership::judge(
        &cue,
        vec![HeldPopulation {
            entity: CLINICIAN,
            claims: Vec::new(),
            truncated: false,
        }],
    );
    assert!(empty.admitted().next().is_none());
    assert_eq!(empty.account().excluded(MembershipExclusion::StatedOnly), 0);
}

#[test]
fn membership_reads_what_an_entity_stated_through_the_stating_index() {
    for entity in [CLINICIAN, ASSOCIATE] {
        assert_eq!(
            Reach::Stated.key(entity),
            brain_metadata::query_access::IndexKey::StatedBy {
                entity,
                predicate: None,
            }
        );
        assert_eq!(
            Reach::Object(PredicateId::from(ADVISED_DOSE)).key(entity),
            brain_metadata::query_access::IndexKey::Endpoint {
                end: brain_metadata::query_access::ClaimEnd::Object,
                entity,
                predicate: Some(PredicateId::from(ADVISED_DOSE)),
            }
        );
    }
}

/// A claim about another entity that names `holder` only at its object end.
fn mentioning(holder: EntityId, slot: u8, predicate: u32, topic: Option<f32>) -> HeldClaim {
    HeldClaim {
        role: MemberRole::Subject,
        ..claim(holder, slot, predicate, topic)
    }
}

#[test]
fn a_claim_naming_the_bound_entity_only_at_its_object_end_is_a_member_only_when_the_cue_binds_its_relation(
) {
    // Clinical: another clinician referred the patient; retail: a supplier
    // shipped to the store. Each claim scores far above the entity's floor.
    for (holder, topical, other, about) in [
        (PATIENT, PRESCRIBED, ATTENDED, FILED),
        (STORE, RECALLED, STOCKED, HIRED),
    ] {
        let populations = || {
            let mut held = population(holder, (topical, 2), (other, 12));
            held.claims.push(mentioning(holder, 40, about, Some(0.99)));
            vec![held]
        };

        let unbound = Membership::judge(&MembershipCue::default(), populations());
        assert_eq!(member_slots(&unbound, holder), vec![0, 1]);
        assert_eq!(
            unbound.account().excluded(MembershipExclusion::MentionOnly),
            1
        );
        assert!(!unbound.memories().contains(&memory(holder, 40)));

        let bound = Membership::judge(
            &MembershipCue::new(vec![PredicateId::from(about)], None),
            populations(),
        );
        assert_eq!(member_slots(&bound, holder), vec![0, 1, 40]);
        assert_eq!(
            bound.account().excluded(MembershipExclusion::MentionOnly),
            0
        );
        assert_eq!(bound.account().admitted(MembershipAdmission::SlotBound), 1);
        assert!(bound.listings(|_| true)[0]
            .members()
            .iter()
            .any(|member| member.role == MemberRole::Subject
                && member.predicate == PredicateId::from(about)));
    }
}

#[test]
fn a_claim_the_bound_entity_is_the_subject_of_stays_a_member_among_claims_that_only_mention_it() {
    // Infrastructure and legal: twenty on-topic claims about other parties
    // name the entity at their object end. Its own claims set its floor, so
    // its on-topic claims stay members and none of the mentions is one.
    for (holder, topical, other, about) in [
        (SERVICE, SUFFERED, DEPLOYED, STOCKED),
        (FIRM, FILED, HIRED, PRESCRIBED),
    ] {
        let mut held = population(holder, (topical, 2), (other, 10));
        held.claims
            .extend((60..80).map(|slot| mentioning(holder, slot, about, Some(0.9))));

        let membership = Membership::judge(&MembershipCue::default(), vec![held]);

        assert_eq!(member_slots(&membership, holder), vec![0, 1]);
        let account = membership.account();
        assert_eq!(account.admitted(MembershipAdmission::AboveFloor), 2);
        assert_eq!(account.excluded(MembershipExclusion::MentionOnly), 20);
        assert_eq!(account.excluded(MembershipExclusion::BelowFloor), 10);
        assert_eq!(account.candidates(), 32);
        assert!(account.floors()[0].is_some_and(|floor| floor < 0.68));
    }
}

#[test]
fn an_unseparated_entity_admits_the_claims_it_holds_but_not_those_that_only_mention_it() {
    // A patient and a store hold three equally scored claims each and are
    // named by more claims about others, scored apart from them: the held
    // claims alone decide that the entity's floor separates nothing.
    for (holder, topical, about) in [(PATIENT, PRESCRIBED, ATTENDED), (STORE, STOCKED, RECALLED)] {
        let mut claims: Vec<HeldClaim> = (0..3)
            .map(|slot| claim(holder, slot, topical, Some(0.2)))
            .collect();
        claims.extend((10..20).map(|slot| mentioning(holder, slot, about, Some(0.9))));
        let population = HeldPopulation {
            entity: holder,
            claims,
            truncated: false,
        };

        let membership = Membership::judge(&MembershipCue::default(), vec![population]);

        assert_eq!(member_slots(&membership, holder), vec![0, 1, 2]);
        let account = membership.account();
        assert_eq!(account.admitted(MembershipAdmission::Unseparated), 3);
        assert_eq!(account.excluded(MembershipExclusion::MentionOnly), 10);
        assert_eq!(account.floors(), &[None]);
        assert_eq!(
            membership.memories(),
            &[memory(holder, 0), memory(holder, 1), memory(holder, 2)]
        );
    }
}

#[test]
fn a_stated_claim_is_a_member_only_under_a_named_modality_even_when_its_relation_is_bound() {
    for (holder, predicate) in [(CLINICIAN, ADVISED_DOSE), (ASSOCIATE, SUGGESTED_PRODUCT)] {
        let populations = || vec![advisor_population(holder, predicate, 2, 2)];
        let relation = vec![PredicateId::from(predicate)];

        let plain = Membership::judge(&MembershipCue::new(relation.clone(), None), populations());
        assert_eq!(member_slots(&plain, holder), vec![0, 1]);
        assert_eq!(plain.account().excluded(MembershipExclusion::StatedOnly), 3);

        let modal = Membership::judge(
            &MembershipCue::new(Vec::new(), None)
                .with_modality(ModalitySlot::bound(&[ClaimModality::Recommended])),
            populations(),
        );
        assert_eq!(member_slots(&modal, holder), vec![2, 3]);
        assert_eq!(
            modal.account().admitted(MembershipAdmission::ModalityBound),
            2
        );
        assert_eq!(modal.account().excluded(MembershipExclusion::StatedOnly), 0);
    }
}

#[test]
fn the_object_end_is_read_only_under_each_relation_the_cue_binds() {
    assert_eq!(reaches_of(&MembershipCue::default()), vec![Reach::Subject]);
    assert_eq!(
        reaches_of(&MembershipCue::new(
            vec![PredicateId::from(FILED), PredicateId::from(DEPLOYED)],
            None
        )),
        vec![
            Reach::Subject,
            Reach::Object(PredicateId::from(FILED)),
            Reach::Object(PredicateId::from(DEPLOYED)),
        ]
    );
    assert_eq!(
        reaches_of(
            &MembershipCue::default()
                .with_modality(ModalitySlot::bound(&[ClaimModality::Recommended]))
        ),
        vec![Reach::Subject, Reach::Stated]
    );
}
