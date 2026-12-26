use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::statement::{EvidenceSpan, FactObjectKey};
use crate::ids::{EntityId, MemoryId, PredicateId, StatementId};
use crate::truth::claim::SourceGroup;

mod occurrence_match;

pub use occurrence_match::{
    MentionParticipant, OccurrenceMatch, OccurrenceMention, OccurrenceStanding, StatedInterval,
};

/// The identity of one occurrence within its generation.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct EventId(Uuid);

impl EventId {
    #[must_use]
    pub fn from_source(generation: Uuid, source: EventSourceKey) -> Self {
        Self(source.stable_id(generation, b'E'))
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(Uuid::from_bytes(bytes))
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        *self.0.as_bytes()
    }
}

/// The identity of a group of occurrences within its generation.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct EpisodeId(Uuid);

impl EpisodeId {
    #[must_use]
    pub fn from_source(generation: Uuid, source: EventSourceKey) -> Self {
        Self(source.stable_id(generation, b'P'))
    }

    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(Uuid::from_bytes(bytes))
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        *self.0.as_bytes()
    }
}

/// A candidate's replay identity within a physical generation.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EventSourceKey {
    span: EvidenceSpan,
    extraction_revision: u64,
    candidate: u32,
}

impl EventSourceKey {
    #[must_use]
    pub const fn new(span: EvidenceSpan, extraction_revision: u64, candidate: u32) -> Self {
        Self {
            span,
            extraction_revision,
            candidate,
        }
    }

    #[must_use]
    pub const fn span(self) -> EvidenceSpan {
        self.span
    }

    #[must_use]
    pub const fn extraction_revision(self) -> u64 {
        self.extraction_revision
    }

    #[must_use]
    pub const fn candidate(self) -> u32 {
        self.candidate
    }

    fn stable_id(self, generation: Uuid, kind: u8) -> Uuid {
        let mut key = [0; 37];
        key[0] = kind;
        key[1..17].copy_from_slice(&self.span.memory_id().to_be_bytes());
        key[17..21].copy_from_slice(&self.span.start().to_be_bytes());
        key[21..25].copy_from_slice(&self.span.end().to_be_bytes());
        key[25..33].copy_from_slice(&self.extraction_revision.to_be_bytes());
        key[33..37].copy_from_slice(&self.candidate.to_be_bytes());
        Uuid::new_v5(&generation, &key)
    }
}

/// A source-derived or explicitly referenced canonical ID, or an existing ID
/// established by a checked citation that identifies the same occurrence or episode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventIdentity<Id> {
    Canonical(Id),
    Corroborated { id: Id, citation: EvidenceSpan },
}

impl<Id: Copy> EventIdentity<Id> {
    #[must_use]
    pub const fn id(self) -> Id {
        match self {
            Self::Canonical(id) | Self::Corroborated { id, .. } => id,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum EventValidationError {
    #[error("event interval start must precede its end")]
    InvalidInterval,
    #[error("an event record requires an evidence witness")]
    MissingWitness,
}

/// A nonempty half-open range of Unix nanoseconds.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EventInterval {
    start_unix_nanos: u64,
    end_unix_nanos: u64,
}

impl EventInterval {
    pub const fn new(
        start_unix_nanos: u64,
        end_unix_nanos: u64,
    ) -> Result<Self, EventValidationError> {
        if start_unix_nanos >= end_unix_nanos {
            return Err(EventValidationError::InvalidInterval);
        }
        Ok(Self {
            start_unix_nanos,
            end_unix_nanos,
        })
    }

    #[must_use]
    pub const fn start_unix_nanos(self) -> u64 {
        self.start_unix_nanos
    }

    #[must_use]
    pub const fn end_unix_nanos(self) -> u64 {
        self.end_unix_nanos
    }

    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.start_unix_nanos < other.end_unix_nanos && other.start_unix_nanos < self.end_unix_nanos
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTimePrecision {
    Year,
    Month,
    Day,
    Hour,
    Minute,
    Second,
    Instant,
}

/// The source clock and timezone offset used to resolve an expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventTimeAnchor {
    memory: MemoryId,
    unix_nanos: u64,
    utc_offset_seconds: i32,
}

impl EventTimeAnchor {
    #[must_use]
    pub const fn new(memory: MemoryId, unix_nanos: u64, utc_offset_seconds: i32) -> Self {
        Self {
            memory,
            unix_nanos,
            utc_offset_seconds,
        }
    }

    #[must_use]
    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn unix_nanos(self) -> u64 {
        self.unix_nanos
    }

    #[must_use]
    pub const fn utc_offset_seconds(self) -> i32 {
        self.utc_offset_seconds
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventTimeBasis {
    DeclaredTimestamp {
        source: MemoryId,
    },
    SourceExpression {
        expression: EvidenceSpan,
        anchor: EventTimeAnchor,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnresolvedEventTimeReason {
    Absent,
    Ambiguous,
    Contradictory,
    MissingTimezone,
    MissingAnchor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventTime {
    Resolved {
        interval: EventInterval,
        precision: EventTimePrecision,
        basis: EventTimeBasis,
    },
    Unresolved {
        reason: UnresolvedEventTimeReason,
    },
}

impl EventTime {
    #[must_use]
    pub const fn resolved_interval(&self) -> Option<EventInterval> {
        match self {
            Self::Resolved { interval, .. } => Some(*interval),
            Self::Unresolved { .. } => None,
        }
    }
}

/// An authored event's time, its source creation time, and its recording time.
/// A projected event gets its structured time from its assertion occurrence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventTimes {
    event_time: EventTime,
    created_at_unix_nanos: Option<u64>,
    recorded_at_unix_nanos: u64,
}

impl EventTimes {
    #[must_use]
    pub const fn new(
        event_time: EventTime,
        created_at_unix_nanos: Option<u64>,
        recorded_at_unix_nanos: u64,
    ) -> Self {
        Self {
            event_time,
            created_at_unix_nanos,
            recorded_at_unix_nanos,
        }
    }

    #[must_use]
    pub const fn event_time(self) -> EventTime {
        self.event_time
    }

    #[must_use]
    pub const fn created_at_unix_nanos(self) -> Option<u64> {
        self.created_at_unix_nanos
    }

    #[must_use]
    pub const fn recorded_at_unix_nanos(self) -> u64 {
        self.recorded_at_unix_nanos
    }
}

/// The ordered key for event or typed value projections.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EventDistinctKey {
    EventId(EventId),
    Value(FactObjectKey),
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventRole {
    Actor,
    Participant,
    Experiencer,
    Recipient,
    Patient,
    Theme,
    Origin,
    Destination,
    Beneficiary,
    Instrument,
    Place,
    Occasion,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EventParticipant {
    entity: EntityId,
    role: EventRole,
    named: bool,
}

impl EventParticipant {
    #[must_use]
    pub const fn new(entity: EntityId, role: EventRole) -> Self {
        Self {
            entity,
            role,
            named: false,
        }
    }

    /// A participant a proper name in the telling bound.
    #[must_use]
    pub const fn named(entity: EntityId, role: EventRole) -> Self {
        Self {
            entity,
            role,
            named: true,
        }
    }

    #[must_use]
    pub const fn is_named(self) -> bool {
        self.named
    }

    #[must_use]
    pub const fn entity(self) -> EntityId {
        self.entity
    }

    #[must_use]
    pub const fn role(self) -> EventRole {
        self.role
    }
}

/// A cited fact revision and the credential that contributed it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EventContribution {
    source: EventSourceKey,
    contributor: SourceGroup,
    fact: StatementId,
}

impl EventContribution {
    #[must_use]
    pub const fn new(source: EventSourceKey, contributor: SourceGroup, fact: StatementId) -> Self {
        Self {
            source,
            contributor,
            fact,
        }
    }

    #[must_use]
    pub const fn source(self) -> EventSourceKey {
        self.source
    }

    #[must_use]
    pub const fn contributor(self) -> SourceGroup {
        self.contributor
    }

    #[must_use]
    pub const fn fact(self) -> StatementId {
        self.fact
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventRecord {
    event: EventIdentity<EventId>,
    episode: Option<EventIdentity<EpisodeId>>,
    predicate: PredicateId,
    times: EventTimes,
    participants: Vec<EventParticipant>,
    contributions: Vec<EventContribution>,
    possibly_restated: bool,
}

impl EventRecord {
    pub fn new(
        event: EventIdentity<EventId>,
        episode: Option<EventIdentity<EpisodeId>>,
        predicate: PredicateId,
        times: EventTimes,
        mut participants: Vec<EventParticipant>,
        mut contributions: Vec<EventContribution>,
    ) -> Result<Self, EventValidationError> {
        if contributions.is_empty() {
            return Err(EventValidationError::MissingWitness);
        }
        participants.sort_unstable();
        participants.dedup();
        contributions.sort_unstable();
        contributions.dedup();
        Ok(Self {
            event,
            episode,
            predicate,
            times,
            participants,
            contributions,
            possibly_restated: false,
        })
    }

    /// The record of an occurrence that only its telling keeps apart from an
    /// earlier one: told in another discourse window with no overlapping
    /// stated day.
    #[must_use]
    pub const fn possibly_restated(mut self) -> Self {
        self.possibly_restated = true;
        self
    }

    #[must_use]
    pub const fn is_possibly_restated(&self) -> bool {
        self.possibly_restated
    }

    #[must_use]
    pub const fn event(&self) -> EventIdentity<EventId> {
        self.event
    }

    #[must_use]
    pub const fn episode(&self) -> Option<EventIdentity<EpisodeId>> {
        self.episode
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    #[must_use]
    pub const fn times(&self) -> EventTimes {
        self.times
    }

    #[must_use]
    pub fn participants(&self) -> &[EventParticipant] {
        &self.participants
    }

    /// Each source span appears once with all its fact and contributor links.
    pub fn witnesses(&self) -> impl Iterator<Item = (EvidenceSpan, &[EventContribution])> {
        self.contributions
            .chunk_by(|left, right| left.source.span == right.source.span)
            .map(|contributions| (contributions[0].source.span, contributions))
    }
}
