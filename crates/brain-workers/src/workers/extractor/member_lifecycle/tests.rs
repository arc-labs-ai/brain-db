use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, ComposeLimits, ComposedAssertions, DerivationAttemptContext,
    DerivationGeneration, DerivationKey, DerivationReceipt, DetectFailure, DetectedSpans,
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, LabelGroupKind, SchemaGenerationId,
    SchemaViewLimits, StageState,
};
use brain_core::retry_backoff::RetryBackoff;
use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId};
use parking_lot::Mutex;

use super::{
    preparation_bytes, Dequeued, Eligibility, KeptComposition, MemberLifecycle, Phase, Released,
    Resubmission, Stages, SweepVerdict, Unclaimable, NEWCOMER_RESERVE, ORDINARY_CAPACITY,
    SWEEP_CAPACITY, SWEEP_LADDER_TTL_NANOS, TRACKED_CAPACITY,
};
use crate::workers::extractor::space_visits::SpaceVisits;
use crate::workers::space_derivation::{ActiveDerivationInput, SpaceDerivationTarget};

const TEXT: &str = "Alice Johnson met Bob Smith";

fn target() -> SpaceDerivationTarget {
    space(0x5A)
}

fn space(byte: u8) -> SpaceDerivationTarget {
    SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([byte; 16]))
}

fn numbered_space(index: usize) -> SpaceDerivationTarget {
    SpaceDerivationTarget::new(
        NamespaceId::from(7),
        SpaceId::from((index as u128 + 1).to_be_bytes()),
    )
}

fn input(slot: u64, source_revision: u64) -> ActiveDerivationInput {
    let key = DerivationKey::new(
        MemoryId::pack(7, slot, 1),
        DerivationGeneration::new(1).unwrap(),
    )
    .unwrap();
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        vec![DetectionLabelGroup {
            key: "fixture_group".into(),
            kind: LabelGroupKind::Entity,
            labels: vec![DetectionLabel {
                id: DetectionLabelId(0),
                key: "fixture_label".into(),
                prompt: "fixture label".into(),
                entity_type: None,
            }]
            .into_boxed_slice(),
        }]
        .into_boxed_slice(),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 64,
        },
    )
    .unwrap();
    let attempt = DerivationAttemptContext::new(
        key,
        source_revision,
        None,
        brain_core::nodes::IngestedAt::from_commit_clock(0),
        Arc::new(schema),
    )
    .unwrap();
    ActiveDerivationInput::new(
        attempt,
        TEXT.into(),
        "acme".into(),
        SessionId::from(3),
        MemoryKind::Episodic,
        Some(SubjectId::from_bytes([0x5B; 16])),
    )
}

fn finished(input: &ActiveDerivationInput) -> KeptComposition {
    let attempt = input.attempt();
    let findings = DetectedSpans::new(
        Vec::new(),
        attempt.schema().detection_labels(),
        input.text(),
        0,
    )
    .unwrap();
    let composed = ComposedAssertions::new(
        Vec::new(),
        ComposeLimits {
            max_candidates: 4,
            max_roles: 8,
        },
    )
    .unwrap();
    KeptComposition::new(
        Arc::new(attempt.clone()),
        Arc::clone(input.text()),
        findings,
        composed,
    )
}

fn receipt() -> DerivationReceipt {
    DerivationReceipt::new(
        StageState::Failed(DetectFailure::Unavailable),
        StageState::NotRun,
        StageState::NotRun,
    )
    .unwrap()
}

fn backoff() -> RetryBackoff {
    RetryBackoff::new(
        std::time::Duration::from_secs(1),
        std::time::Duration::from_secs(60),
    )
    .unwrap()
}

fn entry_bytes() -> u64 {
    preparation_bytes(TEXT.len())
}

fn lifecycle(budget: u64) -> Mutex<MemberLifecycle> {
    Mutex::new(MemberLifecycle::new(budget))
}

fn keep(lifecycle: &Mutex<MemberLifecycle>, input: &ActiveDerivationInput) {
    lifecycle.lock().keep(target(), finished(input));
}

/// A preparation of the input's member that resumes from what was kept.
fn resume(lifecycle: &Mutex<MemberLifecycle>, input: &ActiveDerivationInput) -> Option<Stages> {
    MemberLifecycle::claim(lifecycle, target(), input)
        .expect("no other claim holds the member")
        .resume(input)
}

/// Records held, tracked members and kept bytes.
fn held(lifecycle: &Mutex<MemberLifecycle>) -> (usize, usize, u64) {
    let lifecycle = lifecycle.lock();
    let records = lifecycle
        .spaces
        .values()
        .map(|space| space.members.len())
        .sum();
    let kept = lifecycle
        .spaces
        .values()
        .flat_map(|space| space.members.values())
        .filter(|member| member.kept.is_some())
        .count();
    assert_eq!(kept, lifecycle.kept_order.len());
    assert_eq!(lifecycle.retry_order.len(), lifecycle.tracked);
    assert_eq!(
        lifecycle.sweep_retry_order.len(),
        lifecycle.sweep_failure_order.len()
    );
    (records, lifecycle.tracked, lifecycle.kept_bytes)
}

fn phase(lifecycle: &Mutex<MemberLifecycle>, input: &ActiveDerivationInput) -> Option<Phase> {
    match lifecycle
        .lock()
        .member((target(), input.memory_id()))?
        .holder
    {
        super::Holder::Claim { phase, .. } => Some(phase),
        super::Holder::Queue => None,
    }
}

#[test]
fn kept_compositions_stay_within_the_budget_and_the_oldest_leave_first() {
    let lifecycle = lifecycle(2 * entry_bytes());
    for slot in 1..=3 {
        keep(&lifecycle, &input(slot, 1));
        assert!(held(&lifecycle).2 <= 2 * entry_bytes());
    }
    assert_eq!(held(&lifecycle).0, 2);
    assert!(resume(&lifecycle, &input(1, 1)).is_none());
    assert!(resume(&lifecycle, &input(2, 1)).is_some());
    assert!(resume(&lifecycle, &input(3, 1)).is_some());
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_composition_larger_than_the_whole_budget_is_not_kept() {
    let lifecycle = lifecycle(entry_bytes() - 1);
    keep(&lifecycle, &input(1, 1));
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_changed_input_discards_the_kept_composition() {
    let lifecycle = lifecycle(4 * entry_bytes());
    keep(&lifecycle, &input(1, 1));
    assert!(resume(&lifecycle, &input(1, 2)).is_none());
    assert!(resume(&lifecycle, &input(1, 1)).is_none());
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_changed_offer_resumes_the_kept_composition_with_the_offer_it_read() {
    use brain_core::nodes::{KnownProperties, KnownProperty};

    let cell = |value| {
        KnownProperties::new([
            KnownProperty::new("Acme Corp", "contract price", Some(value)).unwrap(),
        ])
    };
    let offering = |value| {
        let input = input(1, 1);
        ActiveDerivationInput::new(
            input.attempt().clone().with_known_properties(cell(value)),
            Arc::clone(input.text()),
            input.namespace_name().to_owned(),
            input.session_id(),
            input.kind(),
            input.subject(),
        )
    };
    let lifecycle = lifecycle(4 * entry_bytes());
    keep(&lifecycle, &offering("$48,000"));
    let (attempt, _, _) = resume(&lifecycle, &offering("$45,000"))
        .expect("a changed offer alone keeps the composition");
    assert_eq!(attempt.known_properties(), &cell("$48,000"));
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn keeping_a_member_again_replaces_its_earlier_composition() {
    let lifecycle = lifecycle(4 * entry_bytes());
    keep(&lifecycle, &input(1, 1));
    keep(&lifecycle, &input(1, 2));
    assert_eq!(held(&lifecycle), (1, 0, entry_bytes()));
    assert!(resume(&lifecycle, &input(1, 2)).is_some());
}

#[test]
fn a_claimed_member_is_not_claimed_again_until_its_answer() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let running = MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).unwrap();
    assert_eq!(phase(&lifecycle, &input(1, 1)), Some(Phase::Preparing));
    assert_eq!(
        MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).err(),
        Some(Unclaimable::InFlight)
    );
    let submitted = running.submit();
    assert_eq!(phase(&lifecycle, &input(1, 1)), Some(Phase::Submitted));
    assert_eq!(
        MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).err(),
        Some(Unclaimable::InFlight)
    );
    assert!(MemberLifecycle::claim(&lifecycle, target(), &input(2, 1)).is_ok());
    assert_eq!(held(&lifecycle), (1, 1, 0));
    drop(submitted);
    assert_eq!(held(&lifecycle), (0, 0, 0));
    assert!(MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).is_ok());
}

#[test]
fn a_composition_kept_during_submission_resumes_after_the_answer() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let submitted = MemberLifecycle::claim(&lifecycle, target(), &input(1, 1))
        .unwrap()
        .submit();
    keep(&lifecycle, &input(1, 1));
    assert_eq!(submitted.claim().phase(), Some(Phase::Submitted));
    drop(submitted);
    assert!(resume(&lifecycle, &input(1, 1)).is_some());
}

#[test]
fn a_preparation_that_did_not_resume_leaves_the_composition_kept() {
    let lifecycle = lifecycle(4 * entry_bytes());
    keep(&lifecycle, &input(1, 1));
    drop(MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)));
    assert_eq!(held(&lifecycle), (1, 0, entry_bytes()));
    assert!(resume(&lifecycle, &input(1, 1)).is_some());
}

#[test]
fn a_composition_of_the_claimed_inputs_joins_the_claim_and_outlives_it() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let running = MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).unwrap();
    keep(&lifecycle, &input(1, 1));
    assert_eq!(held(&lifecycle), (1, 1, entry_bytes()));
    drop(running);
    assert_eq!(held(&lifecycle), (1, 0, entry_bytes()));
    assert!(resume(&lifecycle, &input(1, 1)).is_some());
}

#[test]
fn a_composition_of_other_inputs_than_the_claim_prepares_is_dropped() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let running = MemberLifecycle::claim(&lifecycle, target(), &input(1, 2)).unwrap();
    keep(&lifecycle, &input(1, 1));
    drop(running);
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_deferred_member_waits_for_a_retry_time_that_grows_with_its_attempts() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let id = member.memory_id();
    let mut retry_ats = Vec::new();
    for attempts in 1..=3 {
        let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
        let retry_at = claim
            .claim()
            .defer(&member, attempts, 0, backoff())
            .unwrap();
        drop(claim);
        retry_ats.push(retry_at);
        let lifecycle = lifecycle.lock();
        assert_eq!(
            lifecycle.eligibility(target(), id, retry_at - 1),
            Eligibility::Waiting
        );
        assert_eq!(
            lifecycle.eligibility(target(), id, retry_at),
            Eligibility::Due
        );
        assert_eq!(lifecycle.next_retry_after(0), Some(retry_at));
        assert_eq!(lifecycle.next_retry_after(retry_at), None);
    }
    assert!(retry_ats.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(held(&lifecycle), (1, 1, 0));
}

#[test]
fn the_next_retry_time_is_the_earliest_later_one_of_either_ladder() {
    let lifecycle = lifecycle(4 * entry_bytes());
    for (slot, at) in [(1, 30), (2, 10), (3, 20)] {
        let member = input(slot, 1);
        let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
        claim.claim().defer(&member, 1, at, backoff()).unwrap();
    }
    let delay = backoff().delay_nanos(1);
    let mut locked = lifecycle.lock();
    assert_eq!(locked.next_retry_after(0), Some(10 + delay));
    assert_eq!(locked.next_retry_after(10 + delay), Some(20 + delay));
    locked.sweep_failed((target(), input(9, 1).memory_id()), 0, false, 5, backoff());
    assert_eq!(locked.next_retry_after(0), Some(delay));
    locked.sweep_settled(target(), input(9, 1).memory_id());
    assert_eq!(locked.next_retry_after(0), Some(10 + delay));
    locked.forget_target(target());
    assert_eq!(locked.next_retry_after(0), None);
}

#[test]
fn a_committed_member_leaves_and_its_next_failure_starts_fresh() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
    claim.claim().defer(&member, 2, 0, backoff()).unwrap();
    lifecycle
        .lock()
        .sweep_failed((target(), member.memory_id()), 0, false, 5, backoff());
    keep(&lifecycle, &member);
    assert_eq!(
        lifecycle.lock().dequeue(target(), member.memory_id()),
        Dequeued::Attempted
    );
    assert_eq!(held(&lifecycle), (0, 0, 0));
    assert_eq!(lifecycle.lock().sweep_ladders(), 0);
    drop(claim);
    assert_eq!(held(&lifecycle), (0, 0, 0));
    assert_eq!(
        lifecycle.lock().dequeue(target(), member.memory_id()),
        Dequeued::NoAttempts
    );
    assert_eq!(
        lifecycle
            .lock()
            .eligibility(target(), member.memory_id(), 0),
        Eligibility::Untracked
    );
}

#[test]
fn a_failed_member_commits_its_receipt_and_each_refusal_waits_longer() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let id = member.memory_id();
    let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
    let handle = claim.claim();
    assert_eq!(
        handle.resubmit_later(0, backoff()),
        Ok(Resubmission::NotFailed),
        "a member whose attempts are not spent is not resubmitted"
    );
    handle.fail(&member, receipt(), 5).unwrap();
    assert!(lifecycle.lock().failure(target(), id).is_some());
    assert_eq!(
        lifecycle.lock().eligibility(target(), id, 5),
        Eligibility::Due
    );
    let Ok(Resubmission::Scheduled(first)) = handle.resubmit_later(5, backoff()) else {
        panic!("a failed member is resubmitted");
    };
    let Ok(Resubmission::Scheduled(second)) = handle.resubmit_later(5, backoff()) else {
        panic!("a failed member is resubmitted");
    };
    assert!(5 < first && first < second);
    drop(claim);
    assert!(lifecycle.lock().failure(target(), id).is_some());
    assert_eq!(handle.resubmit_later(5, backoff()), Err(Released));
    assert_eq!(lifecycle.lock().retry_at(target(), id), Some(second));
}

#[test]
fn a_released_claim_changes_nothing() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let handle = MemberLifecycle::claim(&lifecycle, target(), &member)
        .unwrap()
        .claim();
    assert_eq!(handle.defer(&member, 1, 0, backoff()), Err(Released));
    assert_eq!(handle.record_attempts(&member), Err(Released));
    assert_eq!(handle.fail(&member, receipt(), 0), Err(Released));
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_stale_submission_cannot_change_a_newer_claim() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let id = member.memory_id();
    let stale = MemberLifecycle::claim(&lifecycle, target(), &member)
        .unwrap()
        .submit();
    // The owner answers for the member: it leaves the queue, and its row is
    // enqueued again and claimed by a newer preparation.
    lifecycle.lock().dequeue(target(), id);
    let newer = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
    let stale_handle = stale.claim();
    assert_eq!(stale_handle.defer(&member, 3, 0, backoff()), Err(Released));
    assert_eq!(stale_handle.fail(&member, receipt(), 0), Err(Released));
    assert_eq!(stale_handle.resubmit_later(0, backoff()), Err(Released));
    assert!(lifecycle.lock().failure(target(), id).is_none());
    assert_eq!(lifecycle.lock().retry_at(target(), id), Some(0));
    drop(stale);
    assert_eq!(
        MemberLifecycle::claim(&lifecycle, target(), &member).err(),
        Some(Unclaimable::InFlight),
        "dropping the stale submission leaves the newer claim holding the member"
    );
    assert_eq!(
        newer.claim().defer(&member, 1, 0, backoff()),
        Ok(backoff().delay_nanos(1))
    );
}

#[test]
fn a_newer_attempt_discards_the_schedule_but_not_the_claim() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let member = input(1, 1);
    let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
    claim.claim().defer(&member, 1, 0, backoff()).unwrap();
    lifecycle.lock().refresh(target(), &member);
    assert!(lifecycle
        .lock()
        .retry_at(target(), member.memory_id())
        .is_some_and(|at| at > 0));
    lifecycle.lock().refresh(target(), &input(1, 2));
    assert_eq!(
        lifecycle.lock().retry_at(target(), member.memory_id()),
        Some(0)
    );
    drop(claim);
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn a_sweep_ladder_climbs_abandons_and_holds_no_tracked_slot() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let id = input(1, 1).memory_id();
    let mut locked = lifecycle.lock();
    let SweepVerdict::Retry { retry_at, .. } =
        locked.sweep_failed((target(), id), 0, false, 3, backoff())
    else {
        panic!("the first failure retries");
    };
    assert!(locked.sweep_waits(target(), id, retry_at - 1));
    assert!(!locked.sweep_waits(target(), id, retry_at));
    assert_eq!(locked.tracked(), 0);
    assert_eq!(locked.eligibility(target(), id, 0), Eligibility::Untracked);
    assert!(matches!(
        locked.sweep_failed((target(), id), 1, false, 3, backoff()),
        SweepVerdict::Retry { attempts: 2, .. }
    ));
    assert_eq!(
        locked.sweep_failed((target(), id), 2, false, 3, backoff()),
        SweepVerdict::Abandon { attempts: 3 }
    );
    assert_eq!(locked.sweep_ladders(), 0);
    drop(locked);
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn sweep_ladders_past_their_time_to_live_leave_first() {
    let mut lifecycle = MemberLifecycle::new(0);
    for slot in 0..SWEEP_CAPACITY as u64 {
        let at = if slot == 7 { 0 } else { SWEEP_LADDER_TTL_NANOS };
        lifecycle.sweep_failed(
            (target(), input(slot, 1).memory_id()),
            at,
            false,
            5,
            backoff(),
        );
    }
    let now = SWEEP_LADDER_TTL_NANOS;
    lifecycle.sweep_failed(
        (target(), input(99_999, 1).memory_id()),
        now,
        false,
        5,
        backoff(),
    );
    assert_eq!(lifecycle.sweep_ladders(), SWEEP_CAPACITY);
    assert!(!lifecycle.sweep_waits(target(), input(7, 1).memory_id(), now));
    assert!(lifecycle.sweep_waits(target(), input(99_999, 1).memory_id(), now));
}

#[test]
fn a_space_that_is_gone_leaves_nothing_behind() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let claim = MemberLifecycle::claim(&lifecycle, target(), &input(1, 1)).unwrap();
    keep(&lifecycle, &input(1, 1));
    keep(&lifecycle, &input(2, 1));
    lifecycle.lock().forget_target(target());
    assert_eq!(held(&lifecycle), (0, 0, 0));
    drop(claim);
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn tracked_slots_reserve_room_for_spaces_tracking_nothing() {
    let lifecycle = lifecycle(0);
    let mut claims = Vec::new();
    for slot in 1..=ORDINARY_CAPACITY as u64 {
        claims.push(MemberLifecycle::claim(&lifecycle, target(), &input(slot, 1)).unwrap());
    }
    assert_eq!(
        MemberLifecycle::claim(&lifecycle, target(), &input(0, 1)).err(),
        Some(Unclaimable::NoSlot)
    );
    for index in 0..NEWCOMER_RESERVE {
        claims
            .push(MemberLifecycle::claim(&lifecycle, numbered_space(index), &input(1, 1)).unwrap());
    }
    assert_eq!(lifecycle.lock().tracked(), TRACKED_CAPACITY);
    assert_eq!(
        MemberLifecycle::claim(&lifecycle, space(0x01), &input(1, 1)).err(),
        Some(Unclaimable::NoSlot)
    );
    drop(claims);
    assert_eq!(held(&lifecycle), (0, 0, 0));
}

#[test]
fn tracked_pages_continue_where_the_last_one_stopped() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let _claims: Vec<_> = (1..=3)
        .map(|slot| MemberLifecycle::claim(&lifecycle, target(), &input(slot, 1)).unwrap())
        .collect();
    keep(&lifecycle, &input(9, 1));
    let mut locked = lifecycle.lock();
    let page = locked.tracked_page(target());
    assert_eq!(page.len(), 3, "kept-only members are not tracked");
    assert!(locked.has_scan_cursor(target()));
    assert_eq!(locked.tracked_page(target()), page);
}

#[test]
fn omitted_spaces_are_visited_by_turns() {
    let lifecycle = lifecycle(4 * entry_bytes());
    let spaces = [space(1), space(2), space(3)];
    let _claims: Vec<_> = spaces
        .iter()
        .map(|space| MemberLifecycle::claim(&lifecycle, *space, &input(1, 1)).unwrap())
        .collect();
    lifecycle.lock().keep(space(4), finished(&input(1, 1)));
    let locked = lifecycle.lock();
    let mut visits = SpaceVisits::default();
    let visited: Vec<_> = (0..4)
        .map(|_| visits.next_omitted(&locked, |space| *space == spaces[1]))
        .collect();
    assert_eq!(
        visited,
        [
            Some(spaces[0]),
            Some(spaces[2]),
            Some(spaces[0]),
            Some(spaces[2])
        ]
    );
    visits.omitted_after(spaces[0]);
    assert_eq!(visits.next_omitted(&locked, |_| true), None);
}
