//! Whether two tellings of an event tell one occurrence.
//!
//! A mention is one asserted event claim reduced to the structure the
//! database owns: its relation sense, the entities filling its roles (and
//! whether a proper name bound each), the time it states from a cited source
//! span, the memories told in its discourse window, and whether it tells a
//! single actual happening. Two mentions are one occurrence when they share
//! the sense and the agent, no role holds two different named entities, the
//! times they state do not separate them, and they were told in one discourse
//! window or both state overlapping times of a day or finer. Words are never
//! compared.
//!
//! - Clinical note "Ana Ruiz was admitted on 3 March", then "the admission
//!   was for pneumonia" in the next note: one admission.
//! - Deploy log "payments-api failed at 14:10" and "payments-api failed at
//!   15:30": two failures, even in one memory.

use smallvec::SmallVec;

use super::{EventInterval, EventRole};
use crate::ids::{EntityId, MemoryId, PredicateId};
use crate::nodes::{Modality, Polarity, Recurrence, StructuralSlot};
use crate::time::TimePrecision;

impl EventRole {
    /// The role an assertion's structural slot gives its filler in the event.
    ///
    /// - Chat "Mia sent Ana the key" → Mia `actor`, the key `theme`, Ana
    ///   `recipient`.
    /// - Clinical note "Ana was moved to ward 4 in Leeds" → ward 4
    ///   `destination`, Leeds `place`.
    #[must_use]
    pub const fn of_slot(slot: StructuralSlot) -> Self {
        match slot {
            StructuralSlot::Subject => Self::Actor,
            StructuralSlot::Object => Self::Theme,
            StructuralSlot::Recipient => Self::Recipient,
            StructuralSlot::Origin => Self::Origin,
            StructuralSlot::Destination => Self::Destination,
            StructuralSlot::Location => Self::Place,
            StructuralSlot::Participant
            | StructuralSlot::Content
            | StructuralSlot::Qualifiers
            | StructuralSlot::About
            | StructuralSlot::Time
            | StructuralSlot::Reason
            | StructuralSlot::Manner
            | StructuralSlot::Condition
            | StructuralSlot::Quantity => Self::Participant,
        }
    }
}

/// What a mention contributes to its holders' occurrence counts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OccurrenceStanding {
    /// One actual happening: a member of the count.
    Member,
    /// An actual happening that repeats ("every morning", "won a few
    /// tournaments"): evidence that the count is open-ended, never a member.
    OpenEnded,
    /// Not a happening: denied, intended, scheduled, possible, wanted or
    /// asked. Counted nowhere.
    None,
}

impl OccurrenceStanding {
    /// The standing of a claim with these qualifications.
    ///
    /// - Ticket "the deploy failed" → member; "the deploy will run tonight"
    ///   (scheduled) → none.
    /// - Clinical note "takes metformin every morning" → open-ended.
    #[must_use]
    pub const fn of(polarity: Polarity, modality: Modality, recurrence: Recurrence) -> Self {
        match (polarity, modality, recurrence) {
            (Polarity::Positive, Modality::Actual, Recurrence::Single) => Self::Member,
            (Polarity::Positive, Modality::Actual, Recurrence::Recurring) => Self::OpenEnded,
            _ => Self::None,
        }
    }
}

/// The interval a mention states from a cited source span. A time the
/// composer inferred (no cited span) is never a stated interval.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct StatedInterval {
    interval: EventInterval,
    precision: TimePrecision,
}

impl StatedInterval {
    #[must_use]
    pub const fn new(interval: EventInterval, precision: TimePrecision) -> Self {
        Self {
            interval,
            precision,
        }
    }

    #[must_use]
    pub const fn interval(self) -> EventInterval {
        self.interval
    }

    #[must_use]
    pub const fn precision(self) -> TimePrecision {
        self.precision
    }

    /// Whether the stated time names one calendar day or a part of one.
    ///
    /// A precision rule, not a tuned bound: a day is the finest unit a date
    /// alone names, so two tellings dated to overlapping days or finer place
    /// their happenings in one day. A coarser precision (week, month,
    /// season, year) names a period holding many days, in which any number
    /// of happenings of one sense by one agent fit; overlap of such periods
    /// is no evidence that two tellings tell one happening. Only times this
    /// fine join tellings told in different discourse windows.
    #[must_use]
    pub const fn is_day_or_finer(self) -> bool {
        matches!(
            self.precision,
            TimePrecision::Day
                | TimePrecision::PartOfDay
                | TimePrecision::Hour
                | TimePrecision::Minute
                | TimePrecision::Second
                | TimePrecision::Nanos
        )
    }
}

/// One entity filling one role of a mention.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MentionParticipant {
    pub role: EventRole,
    pub entity: EntityId,
    /// A proper name in the telling bound the entity.
    pub named: bool,
}

/// One telling of an event, as the occurrence match reads it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OccurrenceMention {
    sense: PredicateId,
    memory: MemoryId,
    participants: SmallVec<[MentionParticipant; 4]>,
    stated: Option<StatedInterval>,
    window: SmallVec<[MemoryId; 8]>,
    standing: OccurrenceStanding,
}

impl OccurrenceMention {
    /// A telling in `memory` under `sense`. `window` names the memories of
    /// its discourse window: its own and the turns its composition was
    /// offered beside it.
    #[must_use]
    pub fn new(
        sense: PredicateId,
        memory: MemoryId,
        participants: impl IntoIterator<Item = MentionParticipant>,
        stated: Option<StatedInterval>,
        window: impl IntoIterator<Item = MemoryId>,
        standing: OccurrenceStanding,
    ) -> Self {
        Self {
            sense,
            memory,
            participants: participants.into_iter().collect(),
            stated,
            window: window.into_iter().collect(),
            standing,
        }
    }

    #[must_use]
    pub const fn sense(&self) -> PredicateId {
        self.sense
    }

    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn standing(&self) -> OccurrenceStanding {
        self.standing
    }

    #[must_use]
    pub const fn stated(&self) -> Option<StatedInterval> {
        self.stated
    }

    /// The memories of the telling's discourse window, in the order given.
    #[must_use]
    pub fn window(&self) -> &[MemoryId] {
        &self.window
    }

    #[must_use]
    pub fn participants(&self) -> &[MentionParticipant] {
        &self.participants
    }

    /// The entities filling the actor role, in role order.
    pub fn agents(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.with_role(EventRole::Actor)
    }

    fn with_role(&self, role: EventRole) -> impl Iterator<Item = EntityId> + '_ {
        self.participants
            .iter()
            .filter(move |participant| participant.role == role)
            .map(|participant| participant.entity)
    }

    fn same_agents(&self, other: &Self) -> bool {
        let mut mine: SmallVec<[EntityId; 2]> = self.agents().collect();
        let mut theirs: SmallVec<[EntityId; 2]> = other.agents().collect();
        mine.sort_unstable();
        mine.dedup();
        theirs.sort_unstable();
        theirs.dedup();
        !mine.is_empty() && mine == theirs
    }

    /// Some role holds a named entity in each telling and the two share none.
    fn named_conflict(&self, other: &Self) -> bool {
        let named = |mention: &Self, role: EventRole| -> SmallVec<[EntityId; 2]> {
            mention
                .participants
                .iter()
                .filter(|participant| participant.role == role && participant.named)
                .map(|participant| participant.entity)
                .collect()
        };
        self.participants.iter().any(|participant| {
            let mine = named(self, participant.role);
            let theirs = named(other, participant.role);
            !mine.is_empty()
                && !theirs.is_empty()
                && !mine.iter().any(|entity| theirs.contains(entity))
        })
    }

    fn shares_window(&self, other: &Self) -> bool {
        self.memory == other.memory
            || self.window.contains(&other.memory)
            || other.window.contains(&self.memory)
    }
}

/// How two tellings of an event relate.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OccurrenceMatch {
    /// One occurrence: the later telling joins the earlier one.
    Same,
    /// Two occurrences, as the data shows: a different sense, agent or named
    /// participant, a happening that is not one actual single event, an
    /// unbound agent, or stated times that do not overlap.
    Distinct,
    /// Two occurrences only because nothing joins them: told in different
    /// discourse windows with no overlapping stated day. The count says the
    /// later one is possibly a restatement.
    DistinctByTelling,
}

impl OccurrenceMatch {
    /// How `earlier` and `later` relate.
    #[must_use]
    pub fn of(earlier: &OccurrenceMention, later: &OccurrenceMention) -> Self {
        if earlier.standing != OccurrenceStanding::Member
            || later.standing != OccurrenceStanding::Member
            || earlier.sense != later.sense
            || !earlier.same_agents(later)
            || earlier.named_conflict(later)
        {
            return Self::Distinct;
        }
        match (earlier.stated, later.stated) {
            (Some(a), Some(b)) if !a.interval.overlaps(&b.interval) => Self::Distinct,
            _ if earlier.shares_window(later) => Self::Same,
            (Some(a), Some(b)) if a.is_day_or_finer() && b.is_day_or_finer() => Self::Same,
            _ => Self::DistinctByTelling,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: u64 = 86_400_000_000_000;

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn actor(byte: u8) -> MentionParticipant {
        MentionParticipant {
            role: EventRole::Actor,
            entity: entity(byte),
            named: true,
        }
    }

    fn theme(byte: u8, named: bool) -> MentionParticipant {
        MentionParticipant {
            role: EventRole::Theme,
            entity: entity(byte),
            named,
        }
    }

    fn day(index: u64, precision: TimePrecision) -> StatedInterval {
        StatedInterval::new(
            EventInterval::new(index * DAY, (index + 1) * DAY).unwrap(),
            precision,
        )
    }

    fn mention(
        slot: u64,
        participants: &[MentionParticipant],
        stated: Option<StatedInterval>,
        window: &[u64],
    ) -> OccurrenceMention {
        OccurrenceMention::new(
            PredicateId::from(9),
            memory(slot),
            participants.iter().copied(),
            stated,
            window.iter().map(|&slot| memory(slot)),
            OccurrenceStanding::Member,
        )
    }

    #[test]
    fn a_restatement_in_the_window_is_one_occurrence_and_disjoint_stated_times_are_two() {
        let first = mention(1, &[actor(1)], Some(day(10, TimePrecision::Day)), &[]);
        let restated = mention(2, &[actor(1)], None, &[1]);
        assert_eq!(
            OccurrenceMatch::of(&first, &restated),
            OccurrenceMatch::Same
        );
        let again = mention(1, &[actor(1)], Some(day(11, TimePrecision::Hour)), &[]);
        assert_eq!(
            OccurrenceMatch::of(&first, &again),
            OccurrenceMatch::Distinct
        );
    }

    #[test]
    fn tellings_in_different_windows_join_only_on_overlapping_stated_days() {
        let first = mention(1, &[actor(1)], Some(day(10, TimePrecision::Day)), &[]);
        let dated = mention(9, &[actor(1)], Some(day(10, TimePrecision::Day)), &[8]);
        assert_eq!(OccurrenceMatch::of(&first, &dated), OccurrenceMatch::Same);
        let month = StatedInterval::new(
            EventInterval::new(0, 30 * DAY).unwrap(),
            TimePrecision::Month,
        );
        let vague = mention(9, &[actor(1)], Some(month), &[8]);
        assert_eq!(
            OccurrenceMatch::of(&first, &vague),
            OccurrenceMatch::DistinctByTelling
        );
        let untimed = mention(9, &[actor(1)], None, &[8]);
        assert_eq!(
            OccurrenceMatch::of(&first, &untimed),
            OccurrenceMatch::DistinctByTelling
        );
    }

    #[test]
    fn an_unbound_or_different_agent_or_a_different_named_theme_never_joins() {
        let first = mention(1, &[actor(1), theme(5, true)], None, &[]);
        assert_eq!(
            OccurrenceMatch::of(&first, &mention(1, &[actor(2)], None, &[])),
            OccurrenceMatch::Distinct
        );
        assert_eq!(
            OccurrenceMatch::of(&first, &mention(1, &[theme(5, true)], None, &[])),
            OccurrenceMatch::Distinct
        );
        assert_eq!(
            OccurrenceMatch::of(&first, &mention(1, &[actor(1), theme(6, true)], None, &[])),
            OccurrenceMatch::Distinct
        );
        assert_eq!(
            OccurrenceMatch::of(&first, &mention(1, &[actor(1), theme(6, false)], None, &[])),
            OccurrenceMatch::Same
        );
    }

    #[test]
    fn only_single_actual_happenings_are_members() {
        use Modality::{Actual, Intended, Scheduled};
        assert_eq!(
            OccurrenceStanding::of(Polarity::Positive, Actual, Recurrence::Single),
            OccurrenceStanding::Member
        );
        assert_eq!(
            OccurrenceStanding::of(Polarity::Positive, Actual, Recurrence::Recurring),
            OccurrenceStanding::OpenEnded
        );
        for (polarity, modality) in [
            (Polarity::Negative, Actual),
            (Polarity::Positive, Intended),
            (Polarity::Positive, Scheduled),
            (Polarity::Positive, Modality::Asked),
        ] {
            assert_eq!(
                OccurrenceStanding::of(polarity, modality, Recurrence::Single),
                OccurrenceStanding::None
            );
        }
        let mut recurring = mention(1, &[actor(1)], None, &[]);
        recurring.standing = OccurrenceStanding::OpenEnded;
        assert_eq!(
            OccurrenceMatch::of(&recurring, &mention(1, &[actor(1)], None, &[])),
            OccurrenceMatch::Distinct
        );
    }
}
