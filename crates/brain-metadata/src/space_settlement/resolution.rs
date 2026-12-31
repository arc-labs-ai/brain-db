//! Entity-resolution outcomes a space reports beside its failed writes. Each
//! is a state the space settles in, never a fault: a space holding open,
//! ambiguous or unkeyed references, or refused facts, is still settled and
//! quiescent.

use std::fmt;

use rkyv::{Archive, Deserialize, Serialize};

/// One named change to a space's resolution counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionEvent {
    /// An open entity began waiting under the identity keys its referring
    /// role carried: it was created, or restored or unmerged. It stays open
    /// until identity arrives for one of its keys, however long that is.
    ReferenceOpened,
    /// An open entity stopped waiting because identity arrived: it was
    /// merged into the entity holding its key, or confirmed.
    ReferenceResolved,
    /// An open entity stopped waiting without resolving: no active memory
    /// cites it any more.
    ReferenceDiscarded,
    /// A waiting open entity was proposed for review with the confirmed
    /// entities holding its key, or began waiting again while such a
    /// proposal was pending.
    AmbiguityRaised,
    /// An ambiguous open entity's last pending proposal was decided, or it
    /// stopped waiting.
    AmbiguitySettled,
    /// A referring role was kept as its words because it carried no key any
    /// identity could resolve: it never becomes an entity.
    UnkeyedReferenceKept,
    /// A role kept as its words left the space's current publications: its
    /// memory published again without it, or was forgotten.
    UnkeyedReferenceWithdrawn,
    /// A fact was refused when it was composed, or dropped at admission as
    /// stating nothing (`self_relation`).
    FactRefused,
    /// A refused fact's memory published again without it, or was
    /// forgotten.
    RefusalWithdrawn,
}

/// The count a [`ResolutionEvent`] moves, named as the space status reports it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionCounter {
    OpenReferences,
    AmbiguousReferences,
    UnkeyedReferences,
    RefusedFacts,
}

impl fmt::Display for ResolutionCounter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::OpenReferences => "open_references",
            Self::AmbiguousReferences => "ambiguous_references",
            Self::UnkeyedReferences => "unkeyed_references",
            Self::RefusedFacts => "refused_facts",
        })
    }
}

/// A resolution event the counts cannot take. An underflow means the
/// durable counts disagree with the events recorded against them: the
/// space's settlement record is corrupt.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ResolutionCountError {
    #[error("{0} would fall below zero; the space's resolution counts are corrupt")]
    Underflow(ResolutionCounter),
    #[error("{0} would exceed the largest count")]
    Overflow(ResolutionCounter),
}

/// The space's resolution counts, persisted in its settlement summary.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ResolutionCounts {
    open_references: u64,
    ambiguous_references: u64,
    unkeyed_references: u64,
    refused_facts: u64,
}

impl ResolutionCounts {
    /// Open entities waiting under identity keys for identity to arrive.
    pub fn open_references(self) -> u64 {
        self.open_references
    }

    /// Waiting open entities with a pending review proposal.
    pub fn ambiguous_references(self) -> u64 {
        self.ambiguous_references
    }

    /// Roles the space's current publications keep as their words, holding
    /// no key.
    pub fn unkeyed_references(self) -> u64 {
        self.unkeyed_references
    }

    /// Facts the space's current publications refused when they were
    /// composed, or dropped at admission as stating nothing
    /// (`self_relation`).
    pub fn refused_facts(self) -> u64 {
        self.refused_facts
    }

    /// The counts after `event`.
    ///
    /// # Errors
    /// As [`Self::after_repeated`].
    pub fn after(self, event: ResolutionEvent) -> Result<Self, ResolutionCountError> {
        self.after_repeated(event, 1)
    }

    /// The counts after `event` happened `times` times, in one step. A
    /// change that would take a count below zero or past the largest count
    /// is refused and leaves these counts as they are.
    ///
    /// # Errors
    /// [`ResolutionCountError::Underflow`] or [`ResolutionCountError::Overflow`]
    /// naming the count.
    pub fn after_repeated(
        self,
        event: ResolutionEvent,
        times: u64,
    ) -> Result<Self, ResolutionCountError> {
        let mut next = self;
        let (count, counter, raises) = match event {
            ResolutionEvent::ReferenceOpened => (
                &mut next.open_references,
                ResolutionCounter::OpenReferences,
                true,
            ),
            ResolutionEvent::ReferenceResolved | ResolutionEvent::ReferenceDiscarded => (
                &mut next.open_references,
                ResolutionCounter::OpenReferences,
                false,
            ),
            ResolutionEvent::AmbiguityRaised => (
                &mut next.ambiguous_references,
                ResolutionCounter::AmbiguousReferences,
                true,
            ),
            ResolutionEvent::AmbiguitySettled => (
                &mut next.ambiguous_references,
                ResolutionCounter::AmbiguousReferences,
                false,
            ),
            ResolutionEvent::UnkeyedReferenceKept => (
                &mut next.unkeyed_references,
                ResolutionCounter::UnkeyedReferences,
                true,
            ),
            ResolutionEvent::UnkeyedReferenceWithdrawn => (
                &mut next.unkeyed_references,
                ResolutionCounter::UnkeyedReferences,
                false,
            ),
            ResolutionEvent::FactRefused => (
                &mut next.refused_facts,
                ResolutionCounter::RefusedFacts,
                true,
            ),
            ResolutionEvent::RefusalWithdrawn => (
                &mut next.refused_facts,
                ResolutionCounter::RefusedFacts,
                false,
            ),
        };
        *count = if raises {
            count
                .checked_add(times)
                .ok_or(ResolutionCountError::Overflow(counter))?
        } else {
            count
                .checked_sub(times)
                .ok_or(ResolutionCountError::Underflow(counter))?
        };
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_at_its_largest_refuses_one_more_and_keeps_its_value() {
        let full = ResolutionCounts {
            open_references: u64::MAX,
            ambiguous_references: u64::MAX,
            unkeyed_references: u64::MAX,
            refused_facts: u64::MAX,
        };
        for (event, counter) in [
            (
                ResolutionEvent::ReferenceOpened,
                ResolutionCounter::OpenReferences,
            ),
            (
                ResolutionEvent::AmbiguityRaised,
                ResolutionCounter::AmbiguousReferences,
            ),
            (
                ResolutionEvent::UnkeyedReferenceKept,
                ResolutionCounter::UnkeyedReferences,
            ),
            (
                ResolutionEvent::FactRefused,
                ResolutionCounter::RefusedFacts,
            ),
        ] {
            assert_eq!(
                full.after(event),
                Err(ResolutionCountError::Overflow(counter))
            );
        }
        assert_eq!(full.open_references(), u64::MAX);
    }

    #[test]
    fn a_repeated_event_moves_its_count_by_the_whole_difference_in_one_step() {
        let counts = ResolutionCounts::default()
            .after_repeated(ResolutionEvent::UnkeyedReferenceKept, 1 << 40)
            .unwrap()
            .after_repeated(ResolutionEvent::FactRefused, 3)
            .unwrap();
        assert_eq!(counts.unkeyed_references(), 1 << 40);
        assert_eq!(counts.refused_facts(), 3);
        assert_eq!(counts.open_references(), 0, "unkeyed words open nothing");
        let withdrawn = counts
            .after_repeated(ResolutionEvent::UnkeyedReferenceWithdrawn, 1 << 40)
            .unwrap();
        assert_eq!(withdrawn.unkeyed_references(), 0);
        assert_eq!(
            withdrawn.after_repeated(ResolutionEvent::RefusalWithdrawn, 4),
            Err(ResolutionCountError::Underflow(
                ResolutionCounter::RefusedFacts
            )),
            "withdrawing more than is counted is refused whole"
        );
    }

    #[test]
    fn counters_are_named_as_the_space_status_reports_them() {
        assert_eq!(
            ResolutionCounter::OpenReferences.to_string(),
            "open_references"
        );
        assert_eq!(
            ResolutionCounter::AmbiguousReferences.to_string(),
            "ambiguous_references"
        );
        assert_eq!(
            ResolutionCounter::UnkeyedReferences.to_string(),
            "unkeyed_references"
        );
        assert_eq!(ResolutionCounter::RefusedFacts.to_string(), "refused_facts");
    }
}
