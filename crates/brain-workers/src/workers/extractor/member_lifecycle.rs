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
//!   [`Phase::Submitted`] while its commit awaits an answer.
//! - **its retry schedule** ([`Schedule`]): fresh; deferred after a failed
//!   attempt until a retry time that grows with the attempts spent; or failed,
//!   once the attempts are spent, with the failure receipt that commits in
//!   place of a composition. How many attempts are spent is the owner's
//!   durable attempt row's to say, as the queue row is; the schedule turns
//!   that count into the retry time. A committed or stale member leaves the
//!   record entirely, which resets its schedule.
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
//! A member that is queued, fresh and holds nothing kept has no record.
//!
//! Two bounds hold. A member that is claimed or has a schedule is tracked,
//! and tracked members share [`TRACKED_CAPACITY`] slots: a space holding none
//! may always use the [`NEWCOMER_RESERVE`], and no space holds more than an
//! even share of the rest. Kept compositions hold at most the byte budget,
//! each charged the bytes its member's preparation reserves; the oldest leave
//! first, and a composition larger than the whole budget is not kept.

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    ComposedAssertions, DerivationAttemptContext, DerivationKey, DerivationReceipt, DetectedSpans,
    SchemaGenerationId,
};
use brain_core::retry_backoff::RetryBackoff;
use brain_core::MemoryId;
use parking_lot::Mutex;

use super::space_permits::preparation_bytes;
use crate::workers::space_derivation::{
    ActiveDerivationInput, SpaceDerivationInput, SpaceDerivationPortError, SpaceDerivationTarget,
};

/// The most members tracked at once, across every space.
pub const TRACKED_CAPACITY: usize = 4_096;
/// Slots only a space that tracks no member may take.
pub const NEWCOMER_RESERVE: usize = 64;
/// Slots any space may take, within its even share.
pub const ORDINARY_CAPACITY: usize = TRACKED_CAPACITY - NEWCOMER_RESERVE;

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

/// When a member may next be attempted, and what its next commit carries.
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
    kept: Option<Kept>,
}

impl Member {
    fn queued() -> Self {
        Self {
            holder: Holder::Queue,
            schedule: Schedule::Fresh,
            kept: None,
        }
    }

    /// A claimed or scheduled member holds one of the tracked slots.
    fn tracked(&self) -> bool {
        matches!(self.holder, Holder::Claim { .. }) || !matches!(self.schedule, Schedule::Fresh)
    }

    fn idle(&self) -> bool {
        !self.tracked() && self.kept.is_none()
    }

    fn claim_id(&self) -> Option<u64> {
        match self.holder {
            Holder::Queue => None,
            Holder::Claim { id, .. } => Some(id),
        }
    }
}

/// Why a member could not be claimed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum Unclaimable {
    /// Another claim holds the member; its queue row stays queued.
    #[error("another preparation or commit of the member is in flight")]
    InFlight,
    /// The member is untracked and its space has no tracked slot left.
    #[error("the space has no tracked slot left for another member")]
    NoSlot,
}

/// Why a transition was refused: the member is not in the state it needs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum Refused {
    #[error("the member is not claimed")]
    NotClaimed,
    #[error("the member's attempts are not spent")]
    NotFailed,
}

impl From<Refused> for SpaceDerivationPortError {
    fn from(refused: Refused) -> Self {
        Self::Refused(format!("member lifecycle: {refused}"))
    }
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
    /// Members holding kept results, in the order they were kept, oldest
    /// first.
    kept_order: BTreeMap<u64, Key>,
    /// The tracked space last given a direct load.
    revisit_after: Option<SpaceDerivationTarget>,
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
            kept_order: BTreeMap::new(),
            revisit_after: None,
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
        Ok(Preparation(Claim {
            lifecycle: this,
            key,
            id,
        }))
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

    /// Records that a durable attempt row exists for the claimed member,
    /// without delaying it: its settlement clears that row.
    pub fn record_attempts(
        &mut self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
    ) -> Result<(), Refused> {
        self.defer_until(target, input, 0)
    }

    /// Defers the claimed member after a failed attempt that left `attempts`
    /// of its budget spent, until `now` plus the backoff for that many
    /// attempts. Answers the retry time.
    pub fn defer(
        &mut self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
        attempts: u32,
        now: u64,
        backoff: RetryBackoff,
    ) -> Result<u64, Refused> {
        let retry_at = now.saturating_add(backoff.delay_nanos(attempts));
        self.defer_until(target, input, retry_at).map(|()| retry_at)
    }

    fn defer_until(
        &mut self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
        retry_at: u64,
    ) -> Result<(), Refused> {
        let fence = AttemptFence::of(input);
        self.update((target, input.memory_id()), |member| {
            if member.claim_id().is_none() {
                return Err(Refused::NotClaimed);
            }
            member.schedule = Schedule::Deferred { fence, retry_at };
            Ok(())
        })
    }

    /// Marks the claimed member failed, its attempts spent: its commits
    /// carry `receipt` from now on, the first at once.
    pub fn fail(
        &mut self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
        receipt: DerivationReceipt,
        now: u64,
    ) -> Result<(), Refused> {
        let fence = AttemptFence::of(input);
        self.update((target, input.memory_id()), |member| {
            if member.claim_id().is_none() {
                return Err(Refused::NotClaimed);
            }
            member.schedule = Schedule::Failed {
                fence,
                receipt: Box::new(receipt),
                resubmissions: 0,
                retry_at: now,
            };
            Ok(())
        })
    }

    /// After the owner refused the failed member's commit, waits one more
    /// backoff step before its next. Answers the retry time.
    pub fn resubmit_later(
        &mut self,
        target: SpaceDerivationTarget,
        memory: MemoryId,
        now: u64,
        backoff: RetryBackoff,
    ) -> Result<u64, Refused> {
        self.update((target, memory), |member| {
            if member.claim_id().is_none() {
                return Err(Refused::NotClaimed);
            }
            let Schedule::Failed {
                resubmissions,
                retry_at,
                ..
            } = &mut member.schedule
            else {
                return Err(Refused::NotFailed);
            };
            *resubmissions = resubmissions.saturating_add(1);
            *retry_at = now.saturating_add(backoff.delay_nanos(*resubmissions));
            Ok(*retry_at)
        })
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
    /// row is gone. Nothing of it remains, so a later failure starts a fresh
    /// schedule; a claim still held on it no longer holds anything.
    pub fn dequeue(&mut self, target: SpaceDerivationTarget, memory: MemoryId) -> Dequeued {
        let (schedule, kept) = self.update((target, memory), |member| {
            member.holder = Holder::Queue;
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
        match self
            .member((target, memory))
            .filter(|member| member.tracked())
        {
            None => Eligibility::Untracked,
            Some(member) if member.schedule.retry_at() <= now => Eligibility::Due,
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

    /// One tracked space the listing did not hint, after the one chosen
    /// last, so every tracked space gets a direct load by turns.
    pub fn next_omitted(
        &mut self,
        mut is_hinted: impl FnMut(&SpaceDerivationTarget) -> bool,
    ) -> Option<SpaceDerivationTarget> {
        let mut omitted = |(target, space): &(&SpaceDerivationTarget, &SpaceMembers)| {
            space.tracked != 0 && !is_hinted(target)
        };
        let target = match self.revisit_after {
            Some(after) => self
                .spaces
                .range((Excluded(after), Unbounded))
                .chain(self.spaces.range((Unbounded, Included(after))))
                .find(&mut omitted),
            None => self.spaces.iter().find(&mut omitted),
        }
        .map(|(&target, _)| target);
        self.revisit_after = target;
        target
    }

    /// The earliest retry time of a tracked member later than `after`.
    pub fn next_retry_after(&self, after: u64) -> Option<u64> {
        self.spaces
            .values()
            .flat_map(|space| space.members.values())
            .filter(|member| member.tracked())
            .map(|member| member.schedule.retry_at())
            .filter(|&at| at > after)
            .min()
    }

    /// Drops everything of a space that no longer exists.
    pub fn forget_target(&mut self, target: SpaceDerivationTarget) {
        let Some(space) = self.spaces.remove(&target) else {
            return;
        };
        self.tracked -= space.tracked;
        self.tracking_spaces -= usize::from(space.tracked != 0);
        for member in space.members.into_values() {
            if let Some(kept) = member.kept {
                self.release(&kept);
            }
        }
    }

    fn member(&self, (target, memory): Key) -> Option<&Member> {
        self.spaces.get(&target)?.members.get(&memory)
    }

    /// Applies `change` to the member, creating its record as queued and
    /// fresh, then drops a record left idle and recounts tracked slots.
    fn update<R>(&mut self, (target, memory): Key, change: impl FnOnce(&mut Member) -> R) -> R {
        let space = self.spaces.entry(target).or_default();
        let member = space.members.entry(memory).or_insert_with(Member::queued);
        let was_tracked = member.tracked();
        let result = change(member);
        let tracked = member.tracked();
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
        result
    }

    /// Releases the member's kept composition; its holder and schedule stay.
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

    /// The member's retry time, when it is tracked.
    pub fn retry_at(&self, target: SpaceDerivationTarget, memory: MemoryId) -> Option<u64> {
        self.member((target, memory))
            .filter(|member| member.tracked())
            .map(|member| member.schedule.retry_at())
    }

    pub fn has_scan_cursor(&self, target: SpaceDerivationTarget) -> bool {
        self.spaces
            .get(&target)
            .is_some_and(|space| space.scan_after.is_some())
    }

    pub fn revisit_after(&mut self, target: SpaceDerivationTarget) {
        self.revisit_after = Some(target);
    }

    /// Everything the worker held in memory is gone, as after a restart.
    pub fn restart(&mut self) {
        *self = Self::new(self.kept_budget);
    }
}

/// One claim on a member; the member returns to its queue when it drops.
struct Claim<'a> {
    lifecycle: &'a Mutex<MemberLifecycle>,
    key: Key,
    id: u64,
}

#[cfg(test)]
impl Claim<'_> {
    fn phase(&self) -> Option<Phase> {
        match self.lifecycle.lock().member(self.key)?.holder {
            Holder::Claim { id, phase, .. } if id == self.id => Some(phase),
            Holder::Claim { .. } | Holder::Queue => None,
        }
    }
}

impl Drop for Claim<'_> {
    /// The member returns to its queue with its schedule and anything kept.
    fn drop(&mut self) {
        let id = self.id;
        self.lifecycle.lock().update(self.key, |member| {
            if member.claim_id() == Some(id) {
                member.holder = Holder::Queue;
            }
        });
    }
}

/// A claimed member while its preparation runs.
pub struct Preparation<'a>(Claim<'a>);

impl<'a> Preparation<'a> {
    /// The composition kept for the member, with the attempt that produced
    /// it, when `input` presents the inputs it was produced from. The kept
    /// composition is released either way.
    pub fn resume(&self, input: &ActiveDerivationInput) -> Option<Stages> {
        let claim = &self.0;
        let mut lifecycle = claim.lifecycle.lock();
        let kept = lifecycle.update(claim.key, |member| match member.holder {
            Holder::Claim {
                id,
                phase: Phase::Preparing,
                ..
            } if id == claim.id => member.kept.take(),
            Holder::Claim { .. } | Holder::Queue => None,
        })?;
        lifecycle.release(&kept);
        kept.composition
            .inputs
            .same(&PreparedInputs::of(input))
            .then(|| kept.composition.into_stages())
    }

    /// The preparation produced what to commit: the member stays claimed
    /// until the owner answers.
    pub fn submit(self) -> Submission<'a> {
        let Self(claim) = self;
        let id = claim.id;
        claim.lifecycle.lock().update(claim.key, |member| {
            if let Holder::Claim {
                id: held, phase, ..
            } = &mut member.holder
            {
                if *held == id {
                    *phase = Phase::Submitted;
                }
            }
        });
        Submission { _claim: claim }
    }
}

/// A claimed member whose commit awaits the owner's answer.
pub struct Submission<'a> {
    _claim: Claim<'a>,
}

#[cfg(test)]
impl Submission<'_> {
    fn phase(&self) -> Option<Phase> {
        self._claim.phase()
    }
}

#[cfg(test)]
mod tests {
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
        preparation_bytes, Dequeued, Eligibility, KeptComposition, MemberLifecycle, Phase, Refused,
        Stages, Unclaimable, NEWCOMER_RESERVE, ORDINARY_CAPACITY, TRACKED_CAPACITY,
    };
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
        assert_eq!(submitted.phase(), Some(Phase::Submitted));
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
            let retry_at = lifecycle
                .lock()
                .defer(target(), &member, attempts, 0, backoff())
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
        }
        assert!(retry_ats.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(held(&lifecycle), (1, 1, 0));
    }

    #[test]
    fn a_committed_member_leaves_and_its_next_failure_starts_fresh() {
        let lifecycle = lifecycle(4 * entry_bytes());
        let member = input(1, 1);
        let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
        lifecycle
            .lock()
            .defer(target(), &member, 2, 0, backoff())
            .unwrap();
        keep(&lifecycle, &member);
        assert_eq!(
            lifecycle.lock().dequeue(target(), member.memory_id()),
            Dequeued::Attempted
        );
        assert_eq!(held(&lifecycle), (0, 0, 0));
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
        assert_eq!(
            lifecycle.lock().resubmit_later(target(), id, 0, backoff()),
            Err(Refused::NotFailed)
        );
        lifecycle
            .lock()
            .fail(target(), &member, receipt(), 5)
            .unwrap();
        assert!(lifecycle.lock().failure(target(), id).is_some());
        assert_eq!(
            lifecycle.lock().eligibility(target(), id, 5),
            Eligibility::Due
        );
        let first = lifecycle
            .lock()
            .resubmit_later(target(), id, 5, backoff())
            .unwrap();
        let second = lifecycle
            .lock()
            .resubmit_later(target(), id, 5, backoff())
            .unwrap();
        assert!(5 < first && first < second);
        drop(claim);
        assert!(lifecycle.lock().failure(target(), id).is_some());
        assert_eq!(
            lifecycle.lock().resubmit_later(target(), id, 5, backoff()),
            Err(Refused::NotClaimed)
        );
    }

    #[test]
    fn transitions_of_an_unclaimed_member_are_refused() {
        let lifecycle = lifecycle(4 * entry_bytes());
        let member = input(1, 1);
        let mut locked = lifecycle.lock();
        assert_eq!(
            locked.defer(target(), &member, 1, 0, backoff()),
            Err(Refused::NotClaimed)
        );
        assert_eq!(
            locked.record_attempts(target(), &member),
            Err(Refused::NotClaimed)
        );
        assert_eq!(
            locked.fail(target(), &member, receipt(), 0),
            Err(Refused::NotClaimed)
        );
        drop(locked);
        assert_eq!(held(&lifecycle), (0, 0, 0));
    }

    #[test]
    fn a_newer_attempt_discards_the_schedule_but_not_the_claim() {
        let lifecycle = lifecycle(4 * entry_bytes());
        let member = input(1, 1);
        let claim = MemberLifecycle::claim(&lifecycle, target(), &member).unwrap();
        lifecycle
            .lock()
            .defer(target(), &member, 1, 0, backoff())
            .unwrap();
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
            claims.push(
                MemberLifecycle::claim(&lifecycle, numbered_space(index), &input(1, 1)).unwrap(),
            );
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
        let mut locked = lifecycle.lock();
        let visited: Vec<_> = (0..4)
            .map(|_| locked.next_omitted(|space| *space == spaces[1]))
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
        locked.revisit_after(spaces[0]);
        assert_eq!(locked.next_omitted(|_| true), None);
    }
}
