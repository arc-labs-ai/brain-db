//! The worker's view of each member's extraction, from its owner's queue row
//! to the owner's answer for its commit.
//!
//! The owner's durable queue row says a member is queued; everything the
//! worker knows beyond it is one [`Member`] record here:
//!
//! - **who holds it** ([`Holder`]): the queue, or one claim. A claim is taken
//!   when a preparation of the member is admitted and lasts until the owner
//!   answers the commit that preparation produced or the member is handed
//!   back. While a claim holds the member it is never prepared or submitted a
//!   second time: [`MemberLifecycle::claim`] refuses it. The claim is
//!   [`Phase::Preparing`] until the preparation produces what to commit, then
//!   [`Phase::Submitted`] while its commit awaits an answer. Only the claim's
//!   own tokens ([`Preparation`], [`Submission`] and the [`ClaimRef`]s they
//!   hand out) change the member's schedule, and each names its claim: once
//!   the member leaves the queue, or another claim holds it, a token of an
//!   earlier claim changes nothing.
//! - **its exact-space retry schedule** ([`Schedule`]): fresh; deferred after
//!   a failed attempt until a retry time that grows with the attempts spent;
//!   or failed, once the attempts are spent, with the failure receipt that
//!   commits in place of a composition. How many attempts are spent is the
//!   owner's durable attempt row's to say, as the queue row is; the schedule
//!   turns that count into the retry time.
//! - **its namespace-sweep retry ladder** ([`SweepLadder`]): the consecutive
//!   infrastructure failures of the namespace sweep's pipeline on the member,
//!   which have no durable row, and when the sweep may attempt it again.
//! - **its kept composition**: the finished stage results of a preparation
//!   that was not committed. The member's next preparation resumes from them
//!   instead of calling the provider again, provided every input the
//!   composition read is unchanged: the derivation key, the source revision,
//!   the schema generation, the source context, the ingestion time, the
//!   preceding turns and the text. A changed input discards them. The known
//!   properties offered are the one input a resumed member carries rather
//!   than matches: it resumes with the offer its composition read, and the
//!   lane's offer check rereads the current cells before it commits.
//!
//! A committed or stale member leaves the record entirely, which resets both
//! ladders. A member that is queued, fresh and holds nothing has no record.
//!
//! Three bounds hold. A member that is claimed or has an exact-space schedule
//! is tracked, and tracked members share [`TRACKED_CAPACITY`] slots: a space
//! holding none may always use the [`NEWCOMER_RESERVE`], and no space holds
//! more than an even share of the rest. Sweep ladders hold at most
//! [`SWEEP_CAPACITY`]: a ladder untouched for [`SWEEP_LADDER_TTL_NANOS`]
//! leaves first, then the one whose last failure is oldest. Kept compositions
//! hold at most the byte budget, each charged the bytes its member's
//! preparation reserves; the oldest leave first, and a composition larger
//! than the whole budget is not kept.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    ComposedAssertions, DerivationAttemptContext, DerivationKey, DerivationReceipt, DetectedSpans,
    SchemaGenerationId,
};
use brain_core::retry_backoff::RetryBackoff;
use brain_core::{MemoryId, NamespaceId, SpaceId};
use parking_lot::Mutex;

use super::space_permits::preparation_bytes;
use crate::workers::space_derivation::{
    ActiveDerivationInput, SpaceDerivationInput, SpaceDerivationTarget,
};

#[cfg(test)]
mod tests;

/// The most members tracked at once, across every space.
pub const TRACKED_CAPACITY: usize = 4_096;
/// Slots only a space that tracks no member may take.
pub const NEWCOMER_RESERVE: usize = 64;
/// Slots any space may take, within its even share.
pub const ORDINARY_CAPACITY: usize = TRACKED_CAPACITY - NEWCOMER_RESERVE;
/// The most sweep ladders held at once.
pub const SWEEP_CAPACITY: usize = 4_096;
/// How long a sweep ladder no failure touched survives. A member that stopped
/// failing without settling (forgotten, or re-extracted by a backfill) is
/// otherwise never revisited, so age is what reclaims its ladder.
pub const SWEEP_LADDER_TTL_NANOS: u64 = 3_600_000_000_000;

type Key = (SpaceDerivationTarget, MemoryId);

/// A kept composition's attempt, detection findings and composition.
pub type Stages = (
    Arc<DerivationAttemptContext>,
    DetectedSpans,
    ComposedAssertions,
);

/// The inputs one preparation reads.
#[derive(Clone)]
struct PreparedInputs {
    attempt: Arc<DerivationAttemptContext>,
    text: Arc<str>,
}

impl PreparedInputs {
    fn of(input: &ActiveDerivationInput) -> Self {
        Self {
            attempt: Arc::clone(input.shared_attempt()),
            text: Arc::clone(input.text()),
        }
    }

    /// Whether `other` presents the same inputs, the offer of known
    /// properties aside.
    fn same(&self, other: &Self) -> bool {
        let (kept, attempt) = (self.attempt.as_ref(), other.attempt.as_ref());
        kept.key() == attempt.key()
            && kept.source_revision() == attempt.source_revision()
            && kept.schema_generation_id() == attempt.schema_generation_id()
            && kept.ingested_at() == attempt.ingested_at()
            && kept.source_context() == attempt.source_context()
            && kept.preceding_turns() == attempt.preceding_turns()
            && *self.text == *other.text
    }
}

/// The completed stage results of one attempt, with the inputs they were
/// produced from.
pub struct KeptComposition {
    inputs: PreparedInputs,
    findings: DetectedSpans,
    composed: ComposedAssertions,
}

impl KeptComposition {
    pub fn new(
        attempt: Arc<DerivationAttemptContext>,
        text: Arc<str>,
        findings: DetectedSpans,
        composed: ComposedAssertions,
    ) -> Self {
        Self {
            inputs: PreparedInputs { attempt, text },
            findings,
            composed,
        }
    }

    fn memory_id(&self) -> MemoryId {
        self.inputs.attempt.key().memory_id()
    }

    fn into_stages(self) -> Stages {
        (self.inputs.attempt, self.findings, self.composed)
    }
}

/// Kept results with their charge and their place in the eviction order.
struct Kept {
    composition: KeptComposition,
    bytes: u64,
    sequence: u64,
}

/// The attempt a schedule belongs to: a queue row presenting a newer
/// attempt discards it.
#[derive(Clone, Copy, Eq, PartialEq)]
struct AttemptFence {
    key: DerivationKey,
    source_revision: u64,
    schema: SchemaGenerationId,
}

impl AttemptFence {
    fn of(input: &ActiveDerivationInput) -> Self {
        let attempt = input.attempt();
        Self {
            key: attempt.key(),
            source_revision: attempt.source_revision(),
            schema: attempt.schema_generation_id(),
        }
    }
}

/// When a member may next be attempted by its exact-space lane, and what its
/// next commit carries.
enum Schedule {
    /// No attempt of the member has failed in this worker.
    Fresh,
    /// A durable attempt row exists for the member's attempt; it is
    /// eligible again at `retry_at`.
    Deferred { fence: AttemptFence, retry_at: u64 },
    /// The attempt budget is spent: the member's next commit carries
    /// `receipt` instead of a composition. Each refused commit of it waits
    /// longer before the next, by `resubmissions` steps of the backoff.
    Failed {
        fence: AttemptFence,
        receipt: Box<DerivationReceipt>,
        resubmissions: u32,
        retry_at: u64,
    },
}

impl Schedule {
    fn fence(&self) -> Option<AttemptFence> {
        match self {
            Self::Fresh => None,
            Self::Deferred { fence, .. } | Self::Failed { fence, .. } => Some(*fence),
        }
    }

    fn retry_at(&self) -> u64 {
        match self {
            Self::Fresh => 0,
            Self::Deferred { retry_at, .. } | Self::Failed { retry_at, .. } => *retry_at,
        }
    }
}

/// The namespace sweep's consecutive infrastructure failures on a member.
#[derive(Clone, Copy, Eq, PartialEq)]
struct SweepLadder {
    attempts: u32,
    last_failure: u64,
    retry_at: u64,
}

/// A claim's transition changed nothing: the claim no longer holds its
/// member, which returned to its queue, left it, or is held by a newer
/// claim. Nothing may be committed on that claim's behalf.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("the claim no longer holds the member")]
pub struct Released;

/// What asking a failed member to wait before its next commit did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resubmission {
    /// The member's next commit waits until this retry time.
    Scheduled(u64),
    /// The member's attempts are not spent; nothing changed.
    NotFailed,
}

/// What the namespace sweep does after a failed attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SweepVerdict {
    /// The member stays queued; the sweep skips it until `retry_at`.
    Retry { attempts: u32, retry_at: u64 },
    /// The attempts are spent, or the failure reproduces on every attempt.
    Abandon { attempts: u32 },
}

/// How far a claimed member has come.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    /// A preparation of the member runs.
    Preparing,
    /// The preparation finished; its commit awaits the owner's answer.
    Submitted,
}

/// Who holds a member.
enum Holder {
    /// The owner's queue row; any admitted preparation may claim it.
    Queue,
    /// One claim, identified by `id`, holds it for a preparation of
    /// `inputs`.
    Claim {
        id: u64,
        phase: Phase,
        inputs: PreparedInputs,
    },
}

struct Member {
    holder: Holder,
    schedule: Schedule,
    sweep: Option<SweepLadder>,
    kept: Option<Kept>,
}

impl Member {
    fn queued() -> Self {
        Self {
            holder: Holder::Queue,
            schedule: Schedule::Fresh,
            sweep: None,
            kept: None,
        }
    }

    /// A claimed or scheduled member holds one of the tracked slots.
    fn tracked(&self) -> bool {
        matches!(self.holder, Holder::Claim { .. }) || !matches!(self.schedule, Schedule::Fresh)
    }

    fn idle(&self) -> bool {
        !self.tracked() && self.sweep.is_none() && self.kept.is_none()
    }

    fn claim_id(&self) -> Option<u64> {
        match self.holder {
            Holder::Queue => None,
            Holder::Claim { id, .. } => Some(id),
        }
    }

    /// The member's entry in the exact-space retry order, when tracked.
    fn retry_entry(&self) -> Option<u64> {
        self.tracked().then(|| self.schedule.retry_at())
    }
}

/// Why a member could not be claimed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unclaimable {
    /// Another claim holds the member; its queue row stays queued.
    InFlight,
    /// The member is untracked and its space has no tracked slot left.
    NoSlot,
}

/// Whether a queued member may be attempted now.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Eligibility {
    /// The member is not tracked; attempting it takes a tracked slot.
    Untracked,
    /// The member is tracked and its retry time has come.
    Due,
    /// The member is tracked and waits for its retry time.
    Waiting,
}

/// What the worker knew of a member that left the queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dequeued {
    /// No failed attempt of the member was recorded by this worker.
    NoAttempts,
    /// A durable attempt row was recorded for the member and is now settled.
    Attempted,
}

#[derive(Default)]
struct SpaceMembers {
    members: BTreeMap<MemoryId, Member>,
    tracked: usize,
    /// The last member of the space's tracked page.
    scan_after: Option<MemoryId>,
}

pub struct MemberLifecycle {
    kept_budget: u64,
    kept_bytes: u64,
    next_sequence: u64,
    next_claim: u64,
    spaces: BTreeMap<SpaceDerivationTarget, SpaceMembers>,
    tracked: usize,
    tracking_spaces: usize,
    /// Tracked members by exact-space retry time.
    retry_order: BTreeSet<(u64, Key)>,
    /// Sweep ladders by retry time.
    sweep_retry_order: BTreeSet<(u64, Key)>,
    /// Sweep ladders by last failure, oldest first.
    sweep_failure_order: BTreeSet<(u64, Key)>,
    /// Members holding kept results, in the order they were kept, oldest
    /// first.
    kept_order: BTreeMap<u64, Key>,
}

impl MemberLifecycle {
    pub fn new(kept_budget: u64) -> Self {
        Self {
            kept_budget,
            kept_bytes: 0,
            next_sequence: 0,
            next_claim: 0,
            spaces: BTreeMap::new(),
            tracked: 0,
            tracking_spaces: 0,
            retry_order: BTreeSet::new(),
            sweep_retry_order: BTreeSet::new(),
            sweep_failure_order: BTreeSet::new(),
            kept_order: BTreeMap::new(),
        }
    }

    /// Claims the member for a preparation of `input`. Refused while another
    /// claim holds it, and for an untracked member when its space has no
    /// tracked slot left. The member is claimed until the returned
    /// preparation, or the submission it becomes, drops.
    pub fn claim<'a>(
        this: &'a Mutex<Self>,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
    ) -> Result<Preparation<'a>, Unclaimable> {
        let key = (target, input.memory_id());
        let mut lifecycle = this.lock();
        let tracked = match lifecycle.member(key) {
            Some(member) if member.claim_id().is_some() => return Err(Unclaimable::InFlight),
            Some(member) => member.tracked(),
            None => false,
        };
        if !tracked && !lifecycle.accepts_new(target) {
            return Err(Unclaimable::NoSlot);
        }
        let id = lifecycle.next_claim;
        lifecycle.next_claim += 1;
        let inputs = PreparedInputs::of(input);
        lifecycle.update(key, |member| {
            member.holder = Holder::Claim {
                id,
                phase: Phase::Preparing,
                inputs,
            };
        });
        Ok(Preparation(Claim(ClaimRef {
            lifecycle: this,
            key,
            id,
        })))
    }

    /// Keeps a member's finished composition, replacing any it held, and
    /// drops the oldest kept compositions until the store fits its budget.
    ///
    /// A composition for a claimed member joins the claim's slot when it was
    /// produced from the inputs the claim prepares, and survives the claim.
    /// One produced from other inputs is dropped: the member's queue row
    /// already presents the claimed inputs, so no later preparation could
    /// resume from it.
    pub fn keep(&mut self, target: SpaceDerivationTarget, composition: KeptComposition) {
        let key = (target, composition.memory_id());
        if let Some(Holder::Claim { inputs, .. }) = self.member(key).map(|member| &member.holder) {
            if !inputs.same(&composition.inputs) {
                return;
            }
        }
        self.discard_kept(key);
        let bytes = preparation_bytes(composition.inputs.text.len());
        if bytes > self.kept_budget {
            return;
        }
        while self.kept_bytes + bytes > self.kept_budget {
            let Some((_, &oldest)) = self.kept_order.first_key_value() else {
                break;
            };
            self.discard_kept(oldest);
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.kept_bytes += bytes;
        self.kept_order.insert(sequence, key);
        self.update(key, |member| {
            member.kept = Some(Kept {
                composition,
                bytes,
                sequence,
            });
        });
    }

    /// The receipt a failed member commits.
    pub fn failure(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
    ) -> Option<DerivationReceipt> {
        match &self.member((target, memory))?.schedule {
            Schedule::Failed { receipt, .. } => Some((**receipt).clone()),
            Schedule::Fresh | Schedule::Deferred { .. } => None,
        }
    }

    /// The member left its owner's queue: it committed, went stale, or its
    /// row is gone. Nothing of it remains, so a later failure starts fresh
    /// ladders; a claim still held on it no longer holds anything.
    pub fn dequeue(&mut self, target: SpaceDerivationTarget, memory: MemoryId) -> Dequeued {
        let (schedule, kept) = self.update((target, memory), |member| {
            member.holder = Holder::Queue;
            member.sweep = None;
            let schedule = std::mem::replace(&mut member.schedule, Schedule::Fresh);
            (schedule, member.kept.take())
        });
        if let Some(kept) = kept {
            self.release(&kept);
        }
        match schedule {
            Schedule::Fresh => Dequeued::NoAttempts,
            Schedule::Deferred { .. } | Schedule::Failed { .. } => Dequeued::Attempted,
        }
    }

    /// Drops the member's schedule when its queue row presents a newer
    /// attempt than the one the schedule belongs to.
    pub fn refresh(&mut self, target: SpaceDerivationTarget, input: &ActiveDerivationInput) {
        let key = (target, input.memory_id());
        let stale = self
            .member(key)
            .and_then(|member| member.schedule.fence())
            .is_some_and(|fence| fence != AttemptFence::of(input));
        if stale {
            self.update(key, |member| member.schedule = Schedule::Fresh);
        }
    }

    /// Whether the queued member may be attempted at `now`.
    pub fn eligibility(
        &self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        now: u64,
    ) -> Eligibility {
        match self.member((target, memory)).and_then(Member::retry_entry) {
            None => Eligibility::Untracked,
            Some(retry_at) if retry_at <= now => Eligibility::Due,
            Some(_) => Eligibility::Waiting,
        }
    }

    pub fn is_tracked(&self, target: SpaceDerivationTarget, memory: MemoryId) -> bool {
        self.member((target, memory))
            .is_some_and(|member| member.tracked())
    }

    /// Whether an untracked member of `target` may take a tracked slot.
    pub fn accepts_new(&self, target: SpaceDerivationTarget) -> bool {
        let held = self.tracked_in(target);
        let active = self.tracking_spaces + usize::from(held == 0);
        let share = (ORDINARY_CAPACITY / active).max(1);
        self.tracked < TRACKED_CAPACITY
            && (self.tracked < ORDINARY_CAPACITY || held == 0)
            && held < share
    }

    pub fn tracked_in(&self, target: SpaceDerivationTarget) -> usize {
        self.spaces.get(&target).map_or(0, |space| space.tracked)
    }

    /// The first space tracking a member after `after` in space order,
    /// wrapping around, that `skip` does not pass over.
    pub fn tracked_space_after(
        &self,
        after: Option<SpaceDerivationTarget>,
        mut skip: impl FnMut(&SpaceDerivationTarget) -> bool,
    ) -> Option<SpaceDerivationTarget> {
        let mut wanted = |(target, space): &(&SpaceDerivationTarget, &SpaceMembers)| {
            space.tracked != 0 && !skip(target)
        };
        match after {
            Some(after) => self
                .spaces
                .range((Excluded(after), Unbounded))
                .chain(self.spaces.range((Unbounded, Included(after))))
                .find(&mut wanted),
            None => self.spaces.iter().find(&mut wanted),
        }
        .map(|(&target, _)| target)
    }

    /// The next page of the space's tracked members, continuing after the
    /// previous page and wrapping around.
    pub fn tracked_page(&mut self, target: SpaceDerivationTarget) -> Vec<MemoryId> {
        let Some(space) = self.spaces.get_mut(&target) else {
            return Vec::new();
        };
        let limit = SpaceDerivationInput::MAX_TRACKED_IDS;
        let tracked = |(id, member): (&MemoryId, &Member)| member.tracked().then_some(*id);
        let mut page = Vec::with_capacity(space.tracked.min(limit));
        let start = space.scan_after.map_or(Unbounded, Excluded);
        page.extend(
            space
                .members
                .range((start, Unbounded))
                .filter_map(tracked)
                .take(limit),
        );
        if let Some(after) = space.scan_after {
            let room = limit - page.len();
            page.extend(
                space
                    .members
                    .range((Unbounded, Included(after)))
                    .filter_map(tracked)
                    .take(room),
            );
        }
        if let Some(&last) = page.last() {
            space.scan_after = Some(last);
        }
        page
    }

    /// The earliest retry time later than `after`, of a tracked member or a
    /// sweep ladder.
    pub fn next_retry_after(&self, after: u64) -> Option<u64> {
        let start = after.checked_add(1)?;
        let lowest: Key = (
            SpaceDerivationTarget::new(NamespaceId::from(0), SpaceId::from([0; 16])),
            MemoryId::from_be_bytes([0; 16]),
        );
        let first_after = |order: &BTreeSet<(u64, Key)>| {
            order
                .range((Included((start, lowest)), Unbounded))
                .next()
                .map(|(at, _)| *at)
        };
        [
            first_after(&self.retry_order),
            first_after(&self.sweep_retry_order),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Whether the sweep must skip the member at `now`.
    pub fn sweep_waits(&self, target: SpaceDerivationTarget, memory: MemoryId, now: u64) -> bool {
        self.member((target, memory))
            .and_then(|member| member.sweep)
            .is_some_and(|ladder| ladder.retry_at > now)
    }

    /// Whether any sweep ladder is held.
    pub fn sweeping(&self) -> bool {
        !self.sweep_failure_order.is_empty()
    }

    /// Records one infrastructure failure of the namespace sweep on the
    /// member and says whether it is worth another attempt.
    ///
    /// A failure that reproduces on every attempt spends the whole budget at
    /// once. Any other failure climbs the ladder, each step waiting longer,
    /// until `max_attempts` are spent; an abandoned member keeps no ladder.
    pub fn sweep_failed(
        &mut self,
        (target, memory): Key,
        now: u64,
        deterministic: bool,
        max_attempts: u32,
        backoff: RetryBackoff,
    ) -> SweepVerdict {
        let key = (target, memory);
        let previous = self.member(key).and_then(|member| member.sweep);
        let attempts = if deterministic {
            max_attempts.max(1)
        } else {
            previous.map_or(1, |ladder| ladder.attempts.saturating_add(1))
        };
        if deterministic || attempts >= max_attempts {
            self.update(key, |member| member.sweep = None);
            return SweepVerdict::Abandon {
                attempts: if deterministic { 1 } else { attempts },
            };
        }
        if previous.is_none() {
            self.make_sweep_room(now);
        }
        let retry_at = now.saturating_add(backoff.delay_nanos(attempts));
        self.update(key, |member| {
            member.sweep = Some(SweepLadder {
                attempts,
                last_failure: now,
                retry_at,
            });
        });
        SweepVerdict::Retry { attempts, retry_at }
    }

    /// The sweep extracted the member: its ladder restarts at the next
    /// failure.
    pub fn sweep_settled(&mut self, target: SpaceDerivationTarget, memory: MemoryId) {
        if self
            .member((target, memory))
            .is_some_and(|member| member.sweep.is_some())
        {
            self.update((target, memory), |member| member.sweep = None);
        }
    }

    /// Room for one more sweep ladder: ladders past their time to live
    /// leave, then the one whose last failure is oldest.
    fn make_sweep_room(&mut self, now: u64) {
        if self.sweep_failure_order.len() < SWEEP_CAPACITY {
            return;
        }
        let expired: Vec<Key> = self
            .sweep_failure_order
            .iter()
            .take_while(|(last, _)| last.saturating_add(SWEEP_LADDER_TTL_NANOS) <= now)
            .map(|(_, key)| *key)
            .collect();
        for key in expired {
            self.update(key, |member| member.sweep = None);
        }
        if self.sweep_failure_order.len() >= SWEEP_CAPACITY {
            if let Some(&(_, oldest)) = self.sweep_failure_order.first() {
                self.update(oldest, |member| member.sweep = None);
            }
        }
    }

    /// Drops everything of a space that no longer exists.
    pub fn forget_target(&mut self, target: SpaceDerivationTarget) {
        let Some(space) = self.spaces.remove(&target) else {
            return;
        };
        self.tracked -= space.tracked;
        self.tracking_spaces -= usize::from(space.tracked != 0);
        for (memory, member) in space.members {
            let key = (target, memory);
            self.unindex(key, &member);
            if let Some(kept) = member.kept {
                self.release(&kept);
            }
        }
    }

    fn member(&self, (target, memory): Key) -> Option<&Member> {
        self.spaces.get(&target)?.members.get(&memory)
    }

    fn unindex(&mut self, key: Key, member: &Member) {
        if let Some(at) = member.retry_entry() {
            self.retry_order.remove(&(at, key));
        }
        if let Some(ladder) = member.sweep {
            self.sweep_retry_order.remove(&(ladder.retry_at, key));
            self.sweep_failure_order.remove(&(ladder.last_failure, key));
        }
    }

    fn index(&mut self, key: Key, retry: Option<u64>, sweep: Option<SweepLadder>) {
        if let Some(at) = retry {
            self.retry_order.insert((at, key));
        }
        if let Some(ladder) = sweep {
            self.sweep_retry_order.insert((ladder.retry_at, key));
            self.sweep_failure_order.insert((ladder.last_failure, key));
        }
    }

    /// Applies `change` to the member, creating its record as queued and
    /// fresh, then drops a record left idle and keeps the tracked counts
    /// and the retry orders in step. Every change of a holder, schedule or
    /// sweep ladder goes through here.
    fn update<R>(&mut self, key: Key, change: impl FnOnce(&mut Member) -> R) -> R {
        let (target, memory) = key;
        let space = self.spaces.entry(target).or_default();
        let member = space.members.entry(memory).or_insert_with(Member::queued);
        let (was_tracked, was_retry, was_sweep) =
            (member.tracked(), member.retry_entry(), member.sweep);
        let result = change(member);
        let (tracked, retry, sweep) = (member.tracked(), member.retry_entry(), member.sweep);
        if member.idle() {
            space.members.remove(&memory);
        }
        match (was_tracked, tracked) {
            (false, true) => {
                self.tracking_spaces += usize::from(space.tracked == 0);
                space.tracked += 1;
                self.tracked += 1;
            }
            (true, false) => {
                space.tracked -= 1;
                self.tracked -= 1;
                self.tracking_spaces -= usize::from(space.tracked == 0);
            }
            _ => {}
        }
        if space.tracked == 0 {
            space.scan_after = None;
        }
        if space.members.is_empty() {
            self.spaces.remove(&target);
        }
        if (was_retry, was_sweep) != (retry, sweep) {
            if let Some(at) = was_retry {
                self.retry_order.remove(&(at, key));
            }
            if let Some(ladder) = was_sweep {
                self.sweep_retry_order.remove(&(ladder.retry_at, key));
                self.sweep_failure_order.remove(&(ladder.last_failure, key));
            }
            self.index(key, retry, sweep);
        }
        result
    }

    /// Releases the member's kept composition; its holder and ladders stay.
    fn discard_kept(&mut self, key: Key) -> Option<KeptComposition> {
        self.member(key)?.kept.as_ref()?;
        let kept = self.update(key, |member| member.kept.take())?;
        self.release(&kept);
        Some(kept.composition)
    }

    fn release(&mut self, kept: &Kept) {
        self.kept_order.remove(&kept.sequence);
        self.kept_bytes -= kept.bytes;
    }
}

#[cfg(test)]
impl MemberLifecycle {
    /// Tracked members across every space.
    pub fn tracked(&self) -> usize {
        self.tracked
    }

    /// Sweep ladders held.
    pub fn sweep_ladders(&self) -> usize {
        self.sweep_failure_order.len()
    }

    /// The member's retry time, when it is tracked.
    pub fn retry_at(&self, target: SpaceDerivationTarget, memory: MemoryId) -> Option<u64> {
        self.member((target, memory)).and_then(Member::retry_entry)
    }

    pub fn has_scan_cursor(&self, target: SpaceDerivationTarget) -> bool {
        self.spaces
            .get(&target)
            .is_some_and(|space| space.scan_after.is_some())
    }

    /// Everything the worker held in memory is gone, as after a restart.
    pub fn restart(&mut self) {
        *self = Self::new(self.kept_budget);
    }
}

/// A claim's handle: the transitions of the member it claims. Each names its
/// claim, so once the member left the queue or another claim holds it, a
/// handle of this claim changes nothing and answers [`Released`].
#[derive(Clone, Copy)]
pub struct ClaimRef<'a> {
    lifecycle: &'a Mutex<MemberLifecycle>,
    key: Key,
    id: u64,
}

impl ClaimRef<'_> {
    /// Applies `change` while this claim still holds the member.
    fn transition<R>(self, change: impl FnOnce(&mut Member) -> R) -> Result<R, Released> {
        let id = self.id;
        let mut lifecycle = self.lifecycle.lock();
        if lifecycle.member(self.key).and_then(Member::claim_id) != Some(id) {
            return Err(Released);
        }
        Ok(lifecycle.update(self.key, change))
    }

    /// Records that a durable attempt row exists for the claimed attempt,
    /// without delaying the member: its settlement clears that row.
    pub fn record_attempts(self, input: &ActiveDerivationInput) -> Result<(), Released> {
        self.defer_until(input, 0)
    }

    /// Defers the member after a failed attempt that left `attempts` of its
    /// budget spent, until `now` plus the backoff for that many attempts.
    /// Answers the retry time.
    pub fn defer(
        self,
        input: &ActiveDerivationInput,
        attempts: u32,
        now: u64,
        backoff: RetryBackoff,
    ) -> Result<u64, Released> {
        let retry_at = now.saturating_add(backoff.delay_nanos(attempts));
        self.defer_until(input, retry_at).map(|()| retry_at)
    }

    fn defer_until(self, input: &ActiveDerivationInput, retry_at: u64) -> Result<(), Released> {
        let fence = AttemptFence::of(input);
        self.transition(|member| {
            member.schedule = Schedule::Deferred { fence, retry_at };
        })
    }

    /// Marks the member failed, its attempts spent: its commits carry
    /// `receipt` from now on, the first at once.
    pub fn fail(
        self,
        input: &ActiveDerivationInput,
        receipt: DerivationReceipt,
        now: u64,
    ) -> Result<(), Released> {
        let fence = AttemptFence::of(input);
        self.transition(|member| {
            member.schedule = Schedule::Failed {
                fence,
                receipt: Box::new(receipt),
                resubmissions: 0,
                retry_at: now,
            };
        })
    }

    /// After the owner refused the failed member's commit, waits one more
    /// backoff step before its next.
    pub fn resubmit_later(self, now: u64, backoff: RetryBackoff) -> Result<Resubmission, Released> {
        self.transition(|member| {
            let Schedule::Failed {
                resubmissions,
                retry_at,
                ..
            } = &mut member.schedule
            else {
                return Resubmission::NotFailed;
            };
            *resubmissions = resubmissions.saturating_add(1);
            *retry_at = now.saturating_add(backoff.delay_nanos(*resubmissions));
            Resubmission::Scheduled(*retry_at)
        })
    }

    fn phase(self) -> Option<Phase> {
        match self.lifecycle.lock().member(self.key)?.holder {
            Holder::Claim { id, phase, .. } if id == self.id => Some(phase),
            Holder::Claim { .. } | Holder::Queue => None,
        }
    }
}

/// One claim on a member; the member returns to its queue when it drops.
struct Claim<'a>(ClaimRef<'a>);

impl Drop for Claim<'_> {
    /// The member returns to its queue with its ladders and anything kept.
    fn drop(&mut self) {
        // A claim that no longer holds its member leaves it to its holder.
        let _ = self.0.transition(|member| {
            member.holder = Holder::Queue;
        });
    }
}

/// A claimed member while its preparation runs.
pub struct Preparation<'a>(Claim<'a>);

impl<'a> Preparation<'a> {
    pub fn claim(&self) -> ClaimRef<'a> {
        self.0 .0
    }

    /// The composition kept for the member, with the attempt that produced
    /// it, when `input` presents the inputs it was produced from. The kept
    /// composition is released either way.
    pub fn resume(&self, input: &ActiveDerivationInput) -> Option<Stages> {
        let claim = self.claim();
        if claim.phase() != Some(Phase::Preparing) {
            return None;
        }
        let kept = claim.transition(|member| member.kept.take()).ok()??;
        let mut lifecycle = claim.lifecycle.lock();
        lifecycle.release(&kept);
        drop(lifecycle);
        kept.composition
            .inputs
            .same(&PreparedInputs::of(input))
            .then(|| kept.composition.into_stages())
    }

    /// The preparation produced what to commit: the member stays claimed
    /// until the owner answers.
    pub fn submit(self) -> Submission<'a> {
        let Self(claim) = self;
        // A preparation whose claim no longer holds its member submits
        // nothing the lifecycle records; its transitions answer `Released`.
        let _ = claim.0.transition(|member| {
            if let Holder::Claim { phase, .. } = &mut member.holder {
                *phase = Phase::Submitted;
            }
        });
        Submission(claim)
    }
}

/// A claimed member whose commit awaits the owner's answer.
pub struct Submission<'a>(Claim<'a>);

impl<'a> Submission<'a> {
    pub fn claim(&self) -> ClaimRef<'a> {
        self.0 .0
    }
}
