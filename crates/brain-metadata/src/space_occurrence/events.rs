use std::ops::Bound::{Excluded, Included};

use brain_core::nodes::assertion_derivation::{
    AssertionId, AssertionRowRef, DerivationGeneration, DerivationKey,
};
use brain_core::nodes::relation::RelationQualification;
use brain_core::nodes::statement::{EvidenceSpan, FactObjectKey, FactValidationError};
use brain_core::nodes::{
    AnchorRelation, AssertionKind, AssertionTimeAnchor, AssertionTimeAxis, AssertionTimeBound,
    AssertionTimeBounds, EpisodeId, EventDistinctKey, EventId, EventIdentity, EventInterval,
    EventRecord, EventRole, EventTime, EventTimeBasis, EventTimePrecision, Modality,
    OccurrenceStanding, Polarity, ProjectedAssertionTime, Recurrence, ReferenceBasis,
    StatedInterval, UnresolvedEventTimeReason,
};
use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision};
use brain_core::truth::claim::SourceGroup;
use brain_core::{EntityId, MemoryId, PredicateId, StatementId, StatementObject, StatementValue};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError, WriteTransaction};
use serde::{Deserialize, Serialize};

use super::{corruption, StorageResult, MAX_OCCURRENCE_LOOKUP};
use crate::set_members::{refile_occurrence, refile_occurrence_time, OccurrenceWitness};
use crate::space_stats::{PrefixWriter, TimeIndex};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{decode_object, OpenStatementRows};

mod identity;
mod occurrence_witnesses;

pub use identity::{discourse_window, refile_theme_class, OccurrenceTelling};

type Id = [u8; 16];
type SpanKey = (Id, u32, u32);
type MemberKey = (SpanKey, Id, Id, u64, u32, u64);
type LookupKey<'a> = (u8, &'a [u8]);
type PostingKey<'a> = (LookupKey<'a>, u8, &'a [u8], MemberKey);
type ResolvedTime = (EventInterval, EventTimePrecision, EventTimeSource);

#[derive(Clone, Copy)]
enum PostingDimension {
    All,
    Event,
    Participant,
    Role,
    Predicate,
    Value,
    Episode,
    Fact,
    Source,
}

impl PostingDimension {
    fn key(self, bytes: &[u8]) -> LookupKey<'_> {
        (self as u8, bytes)
    }
}

const FIRST_MEMBER: MemberKey = (([0; 16], 0, 0), [0; 16], [0; 16], 0, 0, 0);
const LAST_MEMBER: MemberKey = (
    ([255; 16], u32::MAX, u32::MAX),
    [255; 16],
    [255; 16],
    u64::MAX,
    u32::MAX,
    u64::MAX,
);

const MEMBERS: TableDefinition<MemberKey, &[u8]> = TableDefinition::new("event_witnesses");
const POSTINGS: TableDefinition<PostingKey<'_>, ()> = TableDefinition::new("event_postings");
const FACTS: TableDefinition<(Id, MemberKey), ()> = TableDefinition::new("event_fact_witnesses");
const TIMES: TableDefinition<(u64, MemberKey), u64> = TableDefinition::new("event_resolved_times");
const TIME_SOURCES: TableDefinition<(Id, MemberKey), ()> =
    TableDefinition::new("event_time_sources");

const WITHDRAWN_MEMBERS: TableDefinition<MemberKey, &[u8]> =
    TableDefinition::new("soft_forgotten_event_witnesses");

/// A time projection retains the status of both bounds and the cited assertion anchor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PostedAssertionTime {
    pub bounds: AssertionTimeBounds,
    pub precision: TimePrecision,
    pub approximate: bool,
    pub span: Option<Span>,
    pub anchor: Option<(u32, AnchorRelation)>,
}

/// The assertion identity and projected time carried by an event witness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventPostingTime([u8; EventPostingTime::ENCODED_LEN]);

const PRECISIONS: [TimePrecision; 12] = [
    TimePrecision::Year,
    TimePrecision::Season,
    TimePrecision::Month,
    TimePrecision::Week,
    TimePrecision::Day,
    TimePrecision::PartOfDay,
    TimePrecision::Hour,
    TimePrecision::Minute,
    TimePrecision::Second,
    TimePrecision::Nanos,
    TimePrecision::Unknown,
    TimePrecision::UnknownWithinRange,
];

const ANCHOR_RELATIONS: [AnchorRelation; 6] = [
    AnchorRelation::Before,
    AnchorRelation::After,
    AnchorRelation::During,
    AnchorRelation::Starts,
    AnchorRelation::Ends,
    AnchorRelation::Until,
];

impl EventPostingTime {
    pub const ENCODED_LEN: usize = 76;
    const ABSENT: [u8; Self::ENCODED_LEN] = [0; Self::ENCODED_LEN];
    const BOUND_TAG: u8 = 0b111;
    const CIVIL: u8 = 1 << 6;
    const APPROXIMATE: u8 = 1 << 7;
    const NANOS_PER_SECOND: i128 = 1_000_000_000;

    pub fn new(
        row: AssertionRowRef<'_>,
        bounds: Option<AssertionTimeBounds>,
    ) -> StorageResult<Self> {
        Self::with_reference(row, bounds, None)
    }

    pub fn with_reference(
        row: AssertionRowRef<'_>,
        bounds: Option<AssertionTimeBounds>,
        reference: Option<TimePoint>,
    ) -> StorageResult<Self> {
        let id = row.id();
        let mut bytes = Self::ABSENT;
        bytes[48] = match row.assertion().kind() {
            AssertionKind::Event => 0,
            AssertionKind::State => 1,
        };
        bytes[..8].copy_from_slice(&id.generation().get().to_le_bytes());
        bytes[8..12].copy_from_slice(&id.ordinal().to_le_bytes());
        let citation = row.assertion().span();
        bytes[68..72].copy_from_slice(&citation.start().to_le_bytes());
        bytes[72..76].copy_from_slice(&citation.end().to_le_bytes());
        match (row.assertion().time(), bounds) {
            (None, None) => {}
            (Some(time), Some(bounds)) => {
                let (start_tag, start) = Self::encode_bound(bounds.start());
                let (end_tag, end) = Self::encode_bound(bounds.end());
                let mut flags = start_tag | (end_tag << 3);
                if matches!(start.or(end), Some(TimePoint::Civil(_))) {
                    flags |= Self::CIVIL;
                }
                if time.approximate() {
                    flags |= Self::APPROXIMATE;
                }
                if let Some(start) = start {
                    bytes[12..24].copy_from_slice(&Self::pack_bound(start)?);
                }
                if let Some(end) = end {
                    bytes[24..36].copy_from_slice(&Self::pack_bound(end)?);
                }
                if let Some(span) = time.span() {
                    bytes[36..40].copy_from_slice(&span.start().to_le_bytes());
                    bytes[40..44].copy_from_slice(&span.end().to_le_bytes());
                }
                if let Some(anchor) = time.anchor() {
                    let target = anchor.target();
                    if target.key() != id.key() || target.ordinal() == 0 || target == id {
                        return Err(crate::SpaceDerivationInvalid::Event.into());
                    }
                    bytes[44..48].copy_from_slice(&target.ordinal().to_le_bytes());
                    bytes[54] = 1 + ANCHOR_RELATIONS
                        .iter()
                        .position(|&value| value == anchor.relation())
                        .ok_or(crate::SpaceDerivationInvalid::Event)?
                        as u8;
                }
                bytes[52] = PRECISIONS
                    .iter()
                    .position(|&precision| precision == time.precision())
                    .ok_or(crate::SpaceDerivationInvalid::Event)? as u8;
                bytes[53] = flags;
                if time.anchor().is_none() {
                    bytes[49] = match time.explanation().and_then(|value| value.reference) {
                        Some(ReferenceBasis::SaidAt) => 1,
                        Some(ReferenceBasis::IngestedAt) => 2,
                        None => 0,
                    };
                    if let Some(reference) = reference.filter(|_| bytes[49] != 0) {
                        bytes[50] = match reference {
                            TimePoint::Instant(_) => 1,
                            TimePoint::Civil(_) => 2,
                        };
                        bytes[56..68].copy_from_slice(&Self::pack_bound(reference)?);
                    }
                }
            }
            _ => return Err(crate::SpaceDerivationInvalid::Event.into()),
        }
        Ok(Self(bytes))
    }

    /// The interval the time's known instant bounds give, the one the
    /// event-time index files the witness under.
    fn instant_interval(self) -> StorageResult<Option<EventInterval>> {
        let Some(time) = self.event_time()? else {
            return Ok(None);
        };
        let instant = |bound, limit| match bound {
            AssertionTimeBound::Open if time.anchor.is_none() => Some(limit),
            AssertionTimeBound::Known(TimePoint::Instant(nanos)) => {
                Some(nanos.clamp(0, i128::from(u64::MAX)) as u64)
            }
            _ => None,
        };
        let interval = instant(time.bounds.start(), 0).zip(instant(time.bounds.end(), u64::MAX));
        Ok(interval.and_then(|(start, end)| EventInterval::new(start, end).ok()))
    }

    /// The interval the assertion states from a cited source span, `None`
    /// for a time the composer inferred or one with no known instant bounds.
    pub fn stated_interval(self) -> StorageResult<Option<StatedInterval>> {
        let Some(time) = self.event_time()?.filter(|time| time.span.is_some()) else {
            return Ok(None);
        };
        Ok(self
            .instant_interval()?
            .map(|interval| StatedInterval::new(interval, time.precision)))
    }

    pub fn from_bytes(bytes: [u8; Self::ENCODED_LEN]) -> StorageResult<Self> {
        let value = Self(bytes);
        value.generation()?;
        if value.ordinal() == 0 {
            return Err(corruption());
        }
        value.projected()?;
        value.citation()?;
        Ok(value)
    }

    pub const fn as_bytes(&self) -> &[u8; Self::ENCODED_LEN] {
        &self.0
    }

    pub fn assertion_id(self, memory: MemoryId) -> StorageResult<AssertionId> {
        let key = DerivationKey::new(memory, self.generation()?).map_err(|_| corruption())?;
        Ok(key.assertion_id(self.ordinal()))
    }

    fn ordinal(self) -> u32 {
        u32::from_le_bytes(self.0[8..12].try_into().unwrap())
    }

    fn generation(self) -> StorageResult<DerivationGeneration> {
        DerivationGeneration::new(u64::from_le_bytes(self.0[..8].try_into().unwrap()))
            .map_err(|_| corruption())
    }

    pub fn citation(self) -> StorageResult<Span> {
        Span::new(
            u32::from_le_bytes(self.0[68..72].try_into().unwrap()),
            u32::from_le_bytes(self.0[72..76].try_into().unwrap()),
        )
        .map_err(|_| corruption())
    }

    pub fn projected(self) -> StorageResult<ProjectedAssertionTime> {
        let axis = match self.0[48] {
            0 => AssertionTimeAxis::Occurred,
            1 => AssertionTimeAxis::Valid,
            _ => return Err(corruption()),
        };
        let Some(time) = self.event_time()? else {
            return Ok(ProjectedAssertionTime::Unknown { axis });
        };
        let reference = match self.0[50] {
            0 => None,
            tag @ (1 | 2) => Some(Self::unpack_bound(
                self.0[56..68].try_into().unwrap(),
                tag == 2,
            )?),
            _ => return Err(corruption()),
        };
        let anchor = match (time.anchor, self.0[49], reference) {
            (Some((ordinal, relation)), 0, None) => {
                AssertionTimeAnchor::Assertion { ordinal, relation }
            }
            (None, 0, None) => AssertionTimeAnchor::Absolute,
            (None, 1, reference) => AssertionTimeAnchor::SourceCreated(reference),
            (None, 2, reference) => AssertionTimeAnchor::SourceRecorded(reference),
            _ => return Err(corruption()),
        };
        Ok(ProjectedAssertionTime::Stated {
            axis,
            bounds: time.bounds,
            precision: time.precision,
            approximate: time.approximate,
            anchor,
        })
    }

    pub fn event_time(self) -> StorageResult<Option<PostedAssertionTime>> {
        let bytes = &self.0;
        let flags = bytes[53];
        if flags == 0 {
            return if bytes[12..48]
                .iter()
                .chain(&bytes[49..68])
                .all(|&byte| byte == 0)
            {
                Ok(None)
            } else {
                Err(corruption())
            };
        }
        if bytes[48] > 1
            || bytes[49] > 2
            || bytes[50] > 2
            || bytes[51] != 0
            || bytes[55] != 0
            || (bytes[50] == 0 && bytes[56..68] != [0; 12])
        {
            return Err(corruption());
        }
        let civil = flags & Self::CIVIL != 0;
        let start = Self::decode_bound(
            bytes[12..24].try_into().unwrap(),
            flags & Self::BOUND_TAG,
            civil,
        )?;
        let end = Self::decode_bound(
            bytes[24..36].try_into().unwrap(),
            (flags >> 3) & Self::BOUND_TAG,
            civil,
        )?;
        if civil
            && Self::encode_bound(start)
                .1
                .or(Self::encode_bound(end).1)
                .is_none()
        {
            return Err(corruption());
        }
        let bounds = AssertionTimeBounds::new(start, end).map_err(|_| corruption())?;
        let span = match (
            u32::from_le_bytes(bytes[36..40].try_into().unwrap()),
            u32::from_le_bytes(bytes[40..44].try_into().unwrap()),
        ) {
            (0, 0) => None,
            (start, end) => Some(Span::new(start, end).map_err(|_| corruption())?),
        };
        let target = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        let anchor = match (target, bytes[54]) {
            (0, 0) => None,
            (target, tag) if target != 0 && target != self.ordinal() && tag != 0 => {
                let relation = *ANCHOR_RELATIONS
                    .get(usize::from(tag - 1))
                    .ok_or_else(corruption)?;
                Some((target, relation))
            }
            _ => return Err(corruption()),
        };
        let precision = *PRECISIONS
            .get(usize::from(bytes[52]))
            .ok_or_else(corruption)?;
        Ok(Some(PostedAssertionTime {
            bounds,
            precision,
            approximate: flags & Self::APPROXIMATE != 0,
            span,
            anchor,
        }))
    }

    fn encode_bound(bound: AssertionTimeBound) -> (u8, Option<TimePoint>) {
        match bound {
            AssertionTimeBound::Known(point) => (1, Some(point)),
            AssertionTimeBound::Uncertain(point) => (2, Some(point)),
            AssertionTimeBound::Open => (3, None),
            AssertionTimeBound::Unknown => (4, None),
            AssertionTimeBound::Unresolved => (5, None),
        }
    }

    fn decode_bound(bytes: [u8; 12], tag: u8, civil: bool) -> StorageResult<AssertionTimeBound> {
        match (tag, bytes) {
            (1, bytes) => Ok(AssertionTimeBound::Known(Self::unpack_bound(bytes, civil)?)),
            (2, bytes) => Ok(AssertionTimeBound::Uncertain(Self::unpack_bound(
                bytes, civil,
            )?)),
            (3, bytes) if bytes == [0; 12] => Ok(AssertionTimeBound::Open),
            (4, bytes) if bytes == [0; 12] => Ok(AssertionTimeBound::Unknown),
            (5, bytes) if bytes == [0; 12] => Ok(AssertionTimeBound::Unresolved),
            _ => Err(corruption()),
        }
    }

    fn pack_bound(point: TimePoint) -> StorageResult<[u8; 12]> {
        let mut bytes = [0; 12];
        match point {
            TimePoint::Civil(dt) => {
                let (year, month, day) = dt.date();
                let (hour, minute, second, nanos) = dt.clock();
                let remainder = (u64::from(month) << 52)
                    | (u64::from(day) << 47)
                    | (u64::from(hour) << 42)
                    | (u64::from(minute) << 36)
                    | (u64::from(second) << 30)
                    | u64::from(nanos);
                bytes[..4].copy_from_slice(&year.to_le_bytes());
                bytes[4..].copy_from_slice(&remainder.to_le_bytes());
            }
            TimePoint::Instant(nanos) => {
                let seconds = i64::try_from(nanos.div_euclid(Self::NANOS_PER_SECOND))
                    .map_err(|_| crate::SpaceDerivationInvalid::Event)?;
                let remainder = nanos.rem_euclid(Self::NANOS_PER_SECOND) as u32;
                bytes[..8].copy_from_slice(&seconds.to_le_bytes());
                bytes[8..].copy_from_slice(&remainder.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    fn unpack_bound(bytes: [u8; 12], civil: bool) -> StorageResult<TimePoint> {
        let point = if civil {
            let year = i32::from_le_bytes(bytes[..4].try_into().unwrap());
            let remainder = u64::from_le_bytes(bytes[4..].try_into().unwrap());
            if remainder >> 56 != 0 {
                return Err(corruption());
            }
            let dt = CivilDateTime::new(
                year,
                ((remainder >> 52) & 0xf) as u8,
                ((remainder >> 47) & 0x1f) as u8,
                ((remainder >> 42) & 0x1f) as u8,
                ((remainder >> 36) & 0x3f) as u8,
                ((remainder >> 30) & 0x3f) as u8,
                (remainder & ((1 << 30) - 1)) as u32,
            )
            .map_err(|_| corruption())?;
            TimePoint::Civil(dt)
        } else {
            let seconds = i64::from_le_bytes(bytes[..8].try_into().unwrap());
            let nanos = i128::from(u32::from_le_bytes(bytes[8..].try_into().unwrap()));
            if nanos >= Self::NANOS_PER_SECOND {
                return Err(corruption());
            }
            TimePoint::Instant(i128::from(seconds) * Self::NANOS_PER_SECOND + nanos)
        };
        Ok(point)
    }
}

/// A stored witness address. Materialization checks it against the live source text.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct EventWitness {
    memory: MemoryId,
    start: u32,
    end: u32,
}

impl From<EvidenceSpan> for EventWitness {
    fn from(span: EvidenceSpan) -> Self {
        Self {
            memory: span.memory_id(),
            start: span.start(),
            end: span.end(),
        }
    }
}

impl EventWitness {
    pub const fn from_span(memory: MemoryId, span: brain_core::time::Span) -> Self {
        Self {
            memory,
            start: span.start(),
            end: span.end(),
        }
    }

    pub const fn memory(self) -> MemoryId {
        self.memory
    }

    pub const fn start(self) -> u32 {
        self.start
    }

    pub const fn end(self) -> u32 {
        self.end
    }

    pub fn check(self, source: &str) -> Result<EvidenceSpan, FactValidationError> {
        EvidenceSpan::new(self.memory, source, self.start, self.end)
    }

    fn key(self) -> SpanKey {
        (self.memory.to_be_bytes(), self.start, self.end)
    }

    fn from_key((memory, start, end): SpanKey) -> Self {
        Self {
            memory: MemoryId::from_be_bytes(memory),
            start,
            end,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EventTimeSource {
    DeclaredTimestamp {
        source: MemoryId,
    },
    SourceExpression {
        expression: EventWitness,
        anchor: MemoryId,
        anchor_unix_nanos: u64,
        utc_offset_seconds: i32,
    },
}

impl EventTimeSource {
    pub fn memories(self) -> [Option<MemoryId>; 2] {
        match self {
            Self::DeclaredTimestamp { source } => [Some(source), None],
            Self::SourceExpression {
                expression, anchor, ..
            } => {
                let source = expression.memory();
                [Some(source), (anchor != source).then_some(anchor)]
            }
        }
    }

    fn withdrawn_reason(self, forgotten: MemoryId) -> UnresolvedEventTimeReason {
        match self {
            Self::SourceExpression { expression, .. } if expression.memory() != forgotten => {
                UnresolvedEventTimeReason::MissingAnchor
            }
            _ => UnresolvedEventTimeReason::Absent,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum StoredTime {
    Resolved(StoredResolution),
    Suspended {
        resolution: StoredResolution,
        reason: UnresolvedEventTimeReason,
    },
    Unresolved(UnresolvedEventTimeReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct StoredResolution {
    start: u64,
    end: u64,
    precision: EventTimePrecision,
    source: EventTimeSource,
}

impl From<EventTime> for StoredTime {
    fn from(time: EventTime) -> Self {
        match time {
            EventTime::Unresolved { reason } => Self::Unresolved(reason),
            EventTime::Resolved {
                interval,
                precision,
                basis,
            } => {
                let source = match basis {
                    EventTimeBasis::DeclaredTimestamp { source } => {
                        EventTimeSource::DeclaredTimestamp { source }
                    }
                    EventTimeBasis::SourceExpression { expression, anchor } => {
                        EventTimeSource::SourceExpression {
                            expression: expression.into(),
                            anchor: anchor.memory(),
                            anchor_unix_nanos: anchor.unix_nanos(),
                            utc_offset_seconds: anchor.utc_offset_seconds(),
                        }
                    }
                };
                Self::Resolved(StoredResolution {
                    start: interval.start_unix_nanos(),
                    end: interval.end_unix_nanos(),
                    precision,
                    source,
                })
            }
        }
    }
}

impl StoredTime {
    fn resolved(self) -> StorageResult<Option<ResolvedTime>> {
        match self {
            Self::Resolved(resolution) => {
                let interval = EventInterval::new(resolution.start, resolution.end)
                    .map_err(|_| corruption())?;
                Ok(Some((interval, resolution.precision, resolution.source)))
            }
            Self::Unresolved(_) | Self::Suspended { .. } => Ok(None),
        }
    }

    fn resolution(self) -> Option<StoredResolution> {
        match self {
            Self::Resolved(resolution) | Self::Suspended { resolution, .. } => Some(resolution),
            Self::Unresolved(_) => None,
        }
    }

    fn with_liveness(self, live: impl Fn(MemoryId) -> StorageResult<bool>) -> StorageResult<Self> {
        let Some(resolution) = self.resolution() else {
            return Ok(self);
        };
        for dependency in resolution.source.memories().into_iter().flatten() {
            if !live(dependency)? {
                return Ok(Self::Suspended {
                    resolution,
                    reason: resolution.source.withdrawn_reason(dependency),
                });
            }
        }
        Ok(Self::Resolved(resolution))
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct EventMemberBody {
    namespace: u32,
    space: Id,
    episode: Option<EpisodeId>,
    predicate: PredicateId,
    participants: Vec<(EntityId, EventRole)>,
    /// The participants a proper name in the telling bound.
    named: Vec<EntityId>,
    object: StatementObject,
    created_at: Option<u64>,
    recorded_at: u64,
    possibly_restated: bool,
}

fn encode_qualification(qualification: RelationQualification) -> [u8; 3] {
    [
        qualification.polarity as u8,
        qualification.modality as u8,
        qualification.recurrence as u8,
    ]
}

fn decode_qualification(
    [polarity, modality, recurrence]: [u8; 3],
) -> StorageResult<RelationQualification> {
    let polarity = [Polarity::Positive, Polarity::Negative]
        .get(usize::from(polarity))
        .copied()
        .ok_or_else(corruption)?;
    let modality = [
        Modality::Actual,
        Modality::Possible,
        Modality::Expected,
        Modality::Intended,
        Modality::Scheduled,
        Modality::Desired,
        Modality::Required,
        Modality::Permitted,
        Modality::Counterfactual,
        Modality::Recommended,
        Modality::Asked,
    ]
    .get(usize::from(modality))
    .copied()
    .ok_or_else(corruption)?;
    let recurrence = [Recurrence::Single, Recurrence::Recurring]
        .get(usize::from(recurrence))
        .copied()
        .ok_or_else(corruption)?;
    Ok(RelationQualification {
        polarity,
        modality,
        recurrence,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EventMemberTime {
    Authored(StoredTime),
    Assertion {
        packed: EventPostingTime,
        qualifications: RelationQualification,
    },
}

impl EventMemberTime {
    fn authored_resolution(self) -> Option<StoredResolution> {
        match self {
            Self::Authored(time) => time.resolution(),
            Self::Assertion { .. } => None,
        }
    }

    fn authored_time(self) -> StorageResult<Option<ResolvedTime>> {
        match self {
            Self::Authored(time) => time.resolved(),
            Self::Assertion { .. } => Ok(None),
        }
    }

    fn indexed_interval(self) -> StorageResult<Option<EventInterval>> {
        match self {
            Self::Assertion { packed, .. } => packed.instant_interval(),
            Self::Authored(_) => Ok(self.authored_time()?.map(|(interval, _, _)| interval)),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct EventMember {
    body: EventMemberBody,
    time: EventMemberTime,
}

impl EventMember {
    fn new(
        scope: RowScope,
        event: &EventRecord,
        object: FactObjectKey,
        time: EventMemberTime,
    ) -> Self {
        let times = event.times();
        let mut named: Vec<EntityId> = event
            .participants()
            .iter()
            .filter(|participant| participant.is_named())
            .map(|participant| participant.entity())
            .collect();
        named.dedup();
        let mut participants: Vec<(EntityId, EventRole)> = event
            .participants()
            .iter()
            .map(|participant| (participant.entity(), participant.role()))
            .collect();
        participants.dedup();
        Self {
            body: EventMemberBody {
                namespace: scope.namespace_id,
                space: scope.space_id_bytes,
                episode: event.episode().map(|episode| episode.id()),
                predicate: event.predicate(),
                participants,
                named,
                object: object.into(),
                created_at: times.created_at_unix_nanos(),
                recorded_at: times.recorded_at_unix_nanos(),
                possibly_restated: event.is_possibly_restated(),
            },
            time,
        }
    }

    /// What the witness under `key` contributes to its holders' occurrence
    /// sets: an authored event is one occurrence, an asserted one counts as
    /// its qualifications say.
    fn occurrence(&self, key: MemberKey) -> OccurrenceWitness<'_> {
        let standing = match self.time {
            EventMemberTime::Authored(_) => OccurrenceStanding::Member,
            EventMemberTime::Assertion { qualifications, .. } => OccurrenceStanding::of(
                qualifications.polarity,
                qualifications.modality,
                qualifications.recurrence,
            ),
        };
        OccurrenceWitness {
            scope: RowScope::from_bytes(self.body.namespace, self.body.space),
            event: EventId::from_bytes(key.1),
            sense: self.body.predicate,
            claim: StatementId::from_bytes(key.2),
            participants: &self.body.participants,
            standing,
            possibly_restated: self.body.possibly_restated,
        }
    }

    fn scope(&self) -> RowScope {
        RowScope::from_bytes(self.body.namespace, self.body.space)
    }

    fn refile_time(
        &self,
        txn: &WriteTransaction,
        key: MemberKey,
        filed: bool,
    ) -> StorageResult<()> {
        let start = self
            .time
            .indexed_interval()?
            .map(|interval| interval.start_unix_nanos());
        refile_occurrence_time(txn, &self.occurrence(key), start, filed)?;
        Ok(())
    }

    fn decode(raw: &[u8]) -> StorageResult<Self> {
        let (packed, raw) = raw
            .split_first_chunk::<{ EventPostingTime::ENCODED_LEN }>()
            .ok_or_else(corruption)?;
        if packed == &EventPostingTime::ABSENT {
            let (body, time) = ciborium::from_reader(raw).map_err(|_| corruption())?;
            Ok(Self {
                body,
                time: EventMemberTime::Authored(time),
            })
        } else {
            let packed = EventPostingTime::from_bytes(*packed)?;
            let (body, qualifications) = ciborium::from_reader(raw).map_err(|_| corruption())?;
            Ok(Self {
                body,
                time: EventMemberTime::Assertion {
                    packed,
                    qualifications: decode_qualification(qualifications)?,
                },
            })
        }
    }

    fn encode(&self) -> StorageResult<Vec<u8>> {
        let mut bytes = Vec::with_capacity(EventPostingTime::ENCODED_LEN);
        match self.time {
            EventMemberTime::Authored(time) => {
                bytes.extend_from_slice(&EventPostingTime::ABSENT);
                ciborium::into_writer(&(&self.body, time), &mut bytes)
            }
            EventMemberTime::Assertion {
                packed,
                qualifications,
            } => {
                bytes.extend_from_slice(packed.as_bytes());
                ciborium::into_writer(
                    &(&self.body, encode_qualification(qualifications)),
                    &mut bytes,
                )
            }
        }
        .map_err(|_| corruption())?;
        Ok(bytes)
    }

    fn value(&self) -> StorageResult<FactObjectKey> {
        FactObjectKey::try_from(&self.body.object).map_err(|_| corruption())
    }
}

/// Which typed identity orders a posting scan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventProjection {
    Event,
    Value,
}

impl EventProjection {
    /// A key in the same total order as the posting ranges.
    pub fn order_key(key: &EventDistinctKey) -> Vec<u8> {
        distinct_order(key).1
    }

    pub fn key_from_order(self, bytes: &[u8]) -> Option<EventDistinctKey> {
        if self == Self::Event {
            return Some(EventDistinctKey::EventId(EventId::from_bytes(
                bytes.try_into().ok()?,
            )));
        }
        let (&tag, bytes) = bytes.split_first()?;
        let object = match tag {
            0 => StatementObject::Entity(EntityId::from_bytes(bytes.try_into().ok()?)),
            tag => StatementObject::Value(match tag {
                1 => StatementValue::Text(std::str::from_utf8(bytes).ok()?.to_owned()),
                2 => StatementValue::Integer(
                    (u64::from_be_bytes(bytes.try_into().ok()?) ^ (1 << 63)).cast_signed(),
                ),
                3 => {
                    let bits = u64::from_be_bytes(bytes.try_into().ok()?);
                    let mask = if bits >> 63 == 0 { u64::MAX } else { 1 << 63 };
                    StatementValue::Float(f64::from_bits(bits ^ mask))
                }
                4 => StatementValue::Bool(match bytes {
                    [0] => false,
                    [1] => true,
                    _ => return None,
                }),
                5 => StatementValue::UnixNanos(u64::from_be_bytes(bytes.try_into().ok()?)),
                6 => StatementValue::Blob(bytes.to_vec()),
                7 => StatementValue::Time(brain_core::nodes::statement::StatedTime::parse(
                    std::str::from_utf8(bytes).ok()?,
                )?),
                _ => return None,
            }),
        };
        Some(EventDistinctKey::Value(
            FactObjectKey::try_from(&object).ok()?,
        ))
    }

    fn tag(self) -> u8 {
        match self {
            Self::Event => 0,
            Self::Value => 1,
        }
    }

    fn distinct(self, key: MemberKey, member: &EventMember) -> StorageResult<EventDistinctKey> {
        match self {
            Self::Event => Ok(EventDistinctKey::EventId(EventId::from_bytes(key.1))),
            Self::Value => Ok(EventDistinctKey::Value(member.value()?)),
        }
    }
}

/// A generation-local posting prefix. Additional operands can be tested on each witness.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventLookup {
    All,
    Event(EventId),
    Participant(EntityId, Option<EventRole>),
    Predicate(PredicateId),
    Value(FactObjectKey),
    Episode(EpisodeId),
    Fact(StatementId),
    Source(MemoryId),
}

impl EventLookup {
    fn prefix(&self) -> (PostingDimension, Vec<u8>) {
        match self {
            Self::All => (PostingDimension::All, Vec::new()),
            Self::Event(id) => (PostingDimension::Event, id.to_bytes().to_vec()),
            Self::Participant(id, None) => (PostingDimension::Participant, id.to_bytes().to_vec()),
            Self::Participant(id, Some(role)) => {
                (PostingDimension::Role, participant_key(*id, *role).to_vec())
            }
            Self::Predicate(id) => (PostingDimension::Predicate, id.raw().to_be_bytes().to_vec()),
            Self::Value(value) => (PostingDimension::Value, value_order(value.clone())),
            Self::Episode(id) => (PostingDimension::Episode, id.to_bytes().to_vec()),
            Self::Fact(id) => (PostingDimension::Fact, id.to_bytes().to_vec()),
            Self::Source(id) => (PostingDimension::Source, id.to_be_bytes().to_vec()),
        }
    }
}

fn participant_key(entity: EntityId, role: EventRole) -> [u8; 17] {
    let mut key = [0; 17];
    key[..16].copy_from_slice(&entity.to_bytes());
    key[16] = role as u8;
    key
}

/// Big-endian keys preserve the order of the canonical typed object.
fn value_order(value: FactObjectKey) -> Vec<u8> {
    fn tagged(tag: u8, bytes: &[u8]) -> Vec<u8> {
        let mut key = Vec::with_capacity(1 + bytes.len());
        key.push(tag);
        key.extend_from_slice(bytes);
        key
    }

    match StatementObject::from(value) {
        StatementObject::Entity(id) => tagged(0, &id.to_bytes()),
        StatementObject::Value(value) => match value {
            StatementValue::Text(value) => tagged(1, value.as_bytes()),
            StatementValue::Integer(value) => {
                tagged(2, &(value.cast_unsigned() ^ (1 << 63)).to_be_bytes())
            }
            StatementValue::Float(value) => {
                let bits = value.to_bits();
                let mask = if value.is_sign_negative() {
                    u64::MAX
                } else {
                    1 << 63
                };
                tagged(3, &(bits ^ mask).to_be_bytes())
            }
            StatementValue::Bool(value) => vec![4, u8::from(value)],
            StatementValue::UnixNanos(value) => tagged(5, &value.to_be_bytes()),
            StatementValue::Blob(value) => tagged(6, &value),
            StatementValue::Time(value) => tagged(7, value.as_str().as_bytes()),
        },
        StatementObject::Memory(_) | StatementObject::Statement(_) => {
            unreachable!("canonical objects contain only entities and scalars")
        }
    }
}

fn distinct_order(distinct: &EventDistinctKey) -> (EventProjection, Vec<u8>) {
    match distinct {
        EventDistinctKey::EventId(id) => (EventProjection::Event, id.to_bytes().to_vec()),
        EventDistinctKey::Value(value) => (EventProjection::Value, value_order(value.clone())),
    }
}

fn visit_prefixes(
    key: MemberKey,
    member: &EventMember,
    value: &[u8],
    mut visit: impl FnMut(LookupKey<'_>) -> StorageResult<()>,
) -> StorageResult<()> {
    let ((memory, _, _), event, fact, ..) = key;
    visit(PostingDimension::All.key(&[]))?;
    visit(PostingDimension::Event.key(&event))?;
    let mut prior = None;
    for &(entity, role) in &member.body.participants {
        if prior != Some(entity) {
            visit(PostingDimension::Participant.key(&entity.to_bytes()))?;
            prior = Some(entity);
        }
        visit(PostingDimension::Role.key(&participant_key(entity, role)))?;
    }
    visit(PostingDimension::Predicate.key(&member.body.predicate.raw().to_be_bytes()))?;
    visit(PostingDimension::Value.key(value))?;
    if let Some(episode) = member.body.episode {
        visit(PostingDimension::Episode.key(&episode.to_bytes()))?;
    }
    visit(PostingDimension::Fact.key(&fact))?;
    visit(PostingDimension::Source.key(&memory))?;
    Ok(())
}

fn update_postings(
    txn: &WriteTransaction,
    key: MemberKey,
    member: &EventMember,
    insert: bool,
) -> StorageResult<()> {
    let value = value_order(member.value()?);
    let mut postings = txn.open_table(POSTINGS)?;
    visit_prefixes(key, member, &value, |prefix| {
        for (projection, distinct) in [
            (EventProjection::Event.tag(), key.1.as_slice()),
            (EventProjection::Value.tag(), value.as_slice()),
        ] {
            let posting = (prefix, projection, distinct, key);
            if insert {
                postings.insert(posting, ())?;
            } else {
                postings.remove(posting)?;
            }
        }
        Ok(())
    })?;
    occurrence_witnesses::update(txn, key, member, insert)?;
    member.refile_time(txn, key, insert)
}

fn update_time(
    txn: &WriteTransaction,
    scope: RowScope,
    key: MemberKey,
    time: EventMemberTime,
    insert: bool,
) -> StorageResult<()> {
    update_time_range(txn, scope, key, time, insert)?;
    if let Some(resolution) = time.authored_resolution() {
        let mut sources = txn.open_table(TIME_SOURCES)?;
        update_time_sources(&mut sources, key, resolution.source, insert)?;
    }
    Ok(())
}

fn update_time_range(
    txn: &WriteTransaction,
    scope: RowScope,
    key: MemberKey,
    time: EventMemberTime,
    insert: bool,
) -> StorageResult<()> {
    if let Some(interval) = time.indexed_interval()? {
        let range = (interval.start_unix_nanos(), key);
        let mut times = txn.open_table(TIMES)?;
        let existed = if insert {
            times.insert(range, interval.end_unix_nanos())?.is_some()
        } else {
            times.remove(range)?.is_some()
        };
        if existed != insert {
            PrefixWriter::open(txn)?.change_time(scope, TimeIndex::EventStart, range.0, insert)?;
        }
    }
    Ok(())
}

fn update_time_sources(
    sources: &mut redb::Table<'_, (Id, MemberKey), ()>,
    key: MemberKey,
    source: EventTimeSource,
    insert: bool,
) -> StorageResult<()> {
    for memory in source.memories().into_iter().flatten() {
        let address = (memory.to_be_bytes(), key);
        if insert {
            sources.insert(address, ())?;
        } else {
            sources.remove(address)?;
        }
    }
    Ok(())
}

/// A table of the event store as a reader sees it: absent until a write
/// creates it. Each table is created by its own first write, and a write may
/// create one without another, so a reader takes an absent table as holding
/// no rows whichever of the others exist.
fn open_written<K: redb::Key + 'static, V: redb::Value + 'static>(
    txn: &ReadTransaction,
    table: TableDefinition<'_, K, V>,
) -> StorageResult<Option<redb::ReadOnlyTable<K, V>>> {
    match txn.open_table(table) {
        Ok(table) => Ok(Some(table)),
        Err(TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Publish checked event witnesses after their fact revisions have been applied.
pub fn publish_event(
    txn: &WriteTransaction,
    scope: RowScope,
    event: &EventRecord,
) -> StorageResult<()> {
    publish_member(
        txn,
        scope,
        event,
        EventMemberTime::Authored(event.times().event_time().into()),
    )
}

fn publish_member(
    txn: &WriteTransaction,
    scope: RowScope,
    event: &EventRecord,
    time: EventMemberTime,
) -> StorageResult<()> {
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let require_memory = |memory: MemoryId| -> StorageResult<()> {
        if !memories.get(memory.to_be_bytes())?.is_some_and(|row| {
            let row = row.value();
            row.is_active()
                && row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
        }) {
            return Err(crate::SpaceDerivationError::EvidenceNotFound(memory));
        }
        Ok(())
    };
    for citation in [
        match event.event() {
            EventIdentity::Corroborated { citation, .. } => Some(citation),
            EventIdentity::Canonical(_) => None,
        },
        event.episode().and_then(|episode| match episode {
            EventIdentity::Corroborated { citation, .. } => Some(citation),
            EventIdentity::Canonical(_) => None,
        }),
    ]
    .into_iter()
    .flatten()
    {
        require_memory(citation.memory_id())?;
    }
    if let Some((_, _, source)) = time.authored_time()? {
        for memory in source.memories().into_iter().flatten() {
            require_memory(memory)?;
        }
    }
    let facts = txn.open_statement_rows()?;
    let mut members = txn.open_table(MEMBERS)?;
    for (span, contributions) in event.witnesses() {
        require_memory(span.memory_id())?;
        for contribution in contributions {
            let fact = contribution.fact().to_bytes();
            let source = contribution.source();
            let (generation, ordinal) = match time {
                EventMemberTime::Authored(_) => (source.extraction_revision(), source.candidate()),
                EventMemberTime::Assertion { packed, .. } => {
                    let id = packed.assertion_id(span.memory_id())?;
                    (id.generation().get(), id.ordinal())
                }
            };
            let key = (
                EventWitness::from(span).key(),
                event.event().id().to_bytes(),
                fact,
                generation,
                ordinal,
                contribution.contributor().group_id(),
            );
            let row = facts.get(fact)?.ok_or_else(corruption)?.value();
            if row.scope() != scope || row.subject_kind != 0 || !row.is_readable() {
                return Err(corruption());
            }
            let object = decode_object(&row.object_blob).ok_or_else(corruption)?;
            let object = FactObjectKey::try_from(&object).map_err(|_| corruption())?;
            let member = EventMember::new(scope, event, object, time);
            if let Some(previous) = members.get(key)? {
                if EventMember::decode(previous.value())? != member {
                    return Err(crate::SpaceDerivationCorruption::ConflictingRepeat.into());
                }
                continue;
            }
            let encoded = member.encode()?;
            members.insert(key, encoded.as_slice())?;
            txn.open_table(FACTS)?.insert((fact, key), ())?;
            update_postings(txn, key, &member, true)?;
            update_time(txn, member.scope(), key, member.time, true)?;
            refile_occurrence(txn, &member.occurrence(key), true)?;
        }
    }
    Ok(())
}

/// Withdraw the occurrence filing of the witness under `key`, which left the
/// live witnesses, once no live witness of its claim tells the same
/// occurrence.
fn unfile_occurrence(
    txn: &WriteTransaction,
    members: &impl ReadableTable<MemberKey, &'static [u8]>,
    facts: &impl ReadableTable<(Id, MemberKey), ()>,
    key: MemberKey,
    member: &EventMember,
) -> StorageResult<()> {
    for entry in facts.range((key.2, FIRST_MEMBER)..=(key.2, LAST_MEMBER))? {
        let (_, other) = entry?.0.value();
        if other != key && other.1 == key.1 && members.get(other)?.is_some() {
            return Ok(());
        }
    }
    refile_occurrence(txn, &member.occurrence(key), false)?;
    Ok(())
}

fn source_bound(memory: MemoryId, tail: MemberKey) -> MemberKey {
    let ((_, start, end), event, fact, revision, candidate, contributor) = tail;
    (
        (memory.to_be_bytes(), start, end),
        event,
        fact,
        revision,
        candidate,
        contributor,
    )
}

/// Remove the source's witnesses and withdraw any time resolution that depends on it.
pub fn forget_event_source(txn: &WriteTransaction, source: MemoryId) -> StorageResult<()> {
    withdraw_event_source(txn, source, true)
}

pub fn withdraw_event_source(
    txn: &WriteTransaction,
    source: MemoryId,
    hard: bool,
) -> StorageResult<()> {
    let mut members = txn.open_table(MEMBERS)?;
    let mut archive = txn.open_table(WITHDRAWN_MEMBERS)?;
    let range = source_bound(source, FIRST_MEMBER)..=source_bound(source, LAST_MEMBER);
    let mut facts = txn.open_table(FACTS)?;
    if hard {
        for member in archive.extract_if(range.clone(), |_, _| true)? {
            let (key, raw) = member?;
            let key = key.value();
            let member = EventMember::decode(raw.value())?;
            update_time(txn, member.scope(), key, member.time, false)?;
            facts.remove((key.2, key))?;
        }
    }
    let mut withdrawn = Vec::new();
    for member in members.extract_if(range, |_, _| true)? {
        let (key, raw) = member?;
        let key = key.value();
        let member = EventMember::decode(raw.value())?;
        update_postings(txn, key, &member, false)?;
        if hard {
            update_time(txn, member.scope(), key, member.time, false)?;
            facts.remove((key.2, key))?;
        } else {
            archive.insert(key, raw.value())?;
            update_time_range(txn, member.scope(), key, member.time, false)?;
        }
        withdrawn.push((key, member));
    }
    for (key, member) in &withdrawn {
        unfile_occurrence(txn, &members, &facts, *key, member)?;
    }
    let mut time_sources = txn.open_table(TIME_SOURCES)?;
    let source_key = source.to_be_bytes();
    let mut resume = Included((source_key, FIRST_MEMBER));
    let end = Included((source_key, LAST_MEMBER));
    loop {
        let next = time_sources
            .range((resume, end))?
            .next()
            .transpose()?
            .map(|(key, _)| key.value());
        let Some(entry) = next else { break };
        let (_, key) = entry;
        resume = Excluded(entry);
        let mut in_archive = false;
        let mut member = if let Some(row) = members.get(key)? {
            EventMember::decode(row.value())?
        } else {
            in_archive = true;
            let row = archive.get(key)?.ok_or_else(corruption)?;
            EventMember::decode(row.value())?
        };
        let resolution = member.time.authored_resolution().ok_or_else(corruption)?;
        let was_timed = !in_archive
            && matches!(
                member.time,
                EventMemberTime::Authored(StoredTime::Resolved(_))
            );
        if was_timed {
            update_time_range(txn, member.scope(), key, member.time, false)?;
            member.refile_time(txn, key, false)?;
        }
        let reason = resolution.source.withdrawn_reason(source);
        member.time = EventMemberTime::Authored(if hard {
            update_time_sources(&mut time_sources, key, resolution.source, false)?;
            StoredTime::Unresolved(reason)
        } else {
            StoredTime::Suspended { resolution, reason }
        });
        if was_timed {
            member.refile_time(txn, key, true)?;
        }
        let encoded = member.encode()?;
        let rows = if in_archive {
            &mut archive
        } else {
            &mut members
        };
        rows.insert(key, encoded.as_slice())?;
    }
    Ok(())
}

/// Restore witnesses of a source whose soft forget was reversed.
pub fn restore_event_source(
    txn: &WriteTransaction,
    scope: RowScope,
    source: MemoryId,
) -> StorageResult<()> {
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let live = |memory: MemoryId| -> StorageResult<bool> {
        Ok(memories.get(memory.to_be_bytes())?.is_some_and(|row| {
            let row = row.value();
            row.is_active() && scope.owns(row.namespace_id, row.space_id_bytes)
        }))
    };
    if !live(source)? {
        return Ok(());
    }
    let facts = txn.open_statement_rows()?;
    let mut members = txn.open_table(MEMBERS)?;
    let mut archive = txn.open_table(WITHDRAWN_MEMBERS)?;
    let range = source_bound(source, FIRST_MEMBER)..=source_bound(source, LAST_MEMBER);
    for entry in archive.extract_if(range, |_, _| true)? {
        let (key, value) = entry?;
        let key = key.value();
        let witness = EventWitness::from_key(key.0);
        let mut member = EventMember::decode(value.value())?;
        let current = facts.get(key.2)?.is_some_and(|row| {
            let fact = row.value();
            fact.scope() == scope
                && fact.is_current()
                && fact.canonical_citations().any(|span| {
                    span.memory_id() == source
                        && span.start() == witness.start()
                        && span.end() == witness.end()
                })
        });
        if !current {
            update_time(txn, member.scope(), key, member.time, false)?;
            txn.open_table(FACTS)?.remove((key.2, key))?;
            continue;
        }
        if let EventMemberTime::Authored(time) = member.time {
            member.time = EventMemberTime::Authored(time.with_liveness(live)?);
        }
        let encoded = member.encode()?;
        members.insert(key, encoded.as_slice())?;
        update_postings(txn, key, &member, true)?;
        update_time_range(txn, member.scope(), key, member.time, true)?;
        refile_occurrence(txn, &member.occurrence(key), true)?;
    }

    let time_sources = txn.open_table(TIME_SOURCES)?;
    let source_key = source.to_be_bytes();
    for row in time_sources.range((source_key, FIRST_MEMBER)..=(source_key, LAST_MEMBER))? {
        let (_, key) = row?.0.value();
        let Some(mut member) = members
            .get(key)?
            .map(|row| EventMember::decode(row.value()))
            .transpose()?
        else {
            continue;
        };
        let EventMemberTime::Authored(time @ StoredTime::Suspended { .. }) = member.time else {
            continue;
        };
        let time = EventMemberTime::Authored(time.with_liveness(live)?);
        if time != member.time {
            let is_timed = matches!(time, EventMemberTime::Authored(StoredTime::Resolved(_)));
            if is_timed {
                member.refile_time(txn, key, false)?;
            }
            member.time = time;
            let encoded = member.encode()?;
            members.insert(key, encoded.as_slice())?;
            if is_timed {
                update_time_range(txn, member.scope(), key, time, true)?;
                member.refile_time(txn, key, true)?;
            }
        }
    }
    Ok(())
}

/// Withdraw either one source's contribution to a fact revision or the whole revision.
pub fn forget_event_fact(
    txn: &WriteTransaction,
    fact: StatementId,
    source: Option<MemoryId>,
) -> StorageResult<()> {
    let fact = fact.to_bytes();
    let mut members = txn.open_table(MEMBERS)?;
    let mut facts = txn.open_table(FACTS)?;
    let mut archive = txn.open_table(WITHDRAWN_MEMBERS)?;
    let (first, last) = source.map_or((FIRST_MEMBER, LAST_MEMBER), |source| {
        (
            source_bound(source, FIRST_MEMBER),
            source_bound(source, LAST_MEMBER),
        )
    });
    let mut withdrawn = Vec::new();
    for entry in facts.extract_if((fact, first)..=(fact, last), |_, _| true)? {
        let (entry, _) = entry?;
        let (_, key) = entry.value();
        let member = if let Some(row) = members.remove(key)? {
            let member = EventMember::decode(row.value())?;
            update_postings(txn, key, &member, false)?;
            withdrawn.push((key, member.clone()));
            member
        } else {
            let row = archive.remove(key)?.ok_or_else(corruption)?;
            EventMember::decode(row.value())?
        };
        update_time(txn, member.scope(), key, member.time, false)?;
    }
    for (key, member) in &withdrawn {
        unfile_occurrence(txn, &members, &facts, *key, member)?;
    }
    Ok(())
}

/// One independently visible contribution to a projected value.
#[derive(Clone, Debug)]
pub struct EventPosting {
    key: MemberKey,
    member: EventMember,
    distinct: EventDistinctKey,
}

impl EventPosting {
    /// Publish a checked Event projection and its assertion identity in the owner transaction.
    pub fn publish_assertion(
        txn: &WriteTransaction,
        scope: RowScope,
        event: &EventRecord,
        row: AssertionRowRef<'_>,
        packed: EventPostingTime,
    ) -> StorageResult<()> {
        let assertion = row.assertion();
        let span = assertion.span();
        if packed.assertion_id(row.id().memory_id())? != row.id()
            || packed.citation()? != span
            || assertion.kind() != AssertionKind::Event
            || assertion.nested()
            || event.witnesses().any(|(witness, _)| {
                witness.memory_id() != row.id().memory_id()
                    || witness.start() != span.start()
                    || witness.end() != span.end()
            })
        {
            return Err(crate::SpaceDerivationInvalid::Event.into());
        }
        let time = EventMemberTime::Assertion {
            packed,
            qualifications: RelationQualification {
                polarity: assertion.polarity(),
                modality: assertion.modality(),
                recurrence: assertion.recurrence(),
            },
        };
        publish_member(txn, scope, event, time)
    }

    fn load(
        members: &impl ReadableTable<MemberKey, &'static [u8]>,
        projection: EventProjection,
        key: MemberKey,
    ) -> StorageResult<Self> {
        let row = members.get(key)?.ok_or_else(corruption)?;
        let member = EventMember::decode(row.value())?;
        if let EventMemberTime::Assertion { packed, .. } = member.time {
            let assertion = packed.assertion_id(EventWitness::from_key(key.0).memory())?;
            if assertion.generation().get() != key.3 || assertion.ordinal() != key.4 {
                return Err(corruption());
            }
        }
        let distinct = projection.distinct(key, &member)?;
        Ok(Self {
            key,
            member,
            distinct,
        })
    }

    /// Recheck the complete posting image in the pinned member relation.
    pub fn matches_member(&self, txn: &ReadTransaction) -> StorageResult<bool> {
        let Some(members) = open_written(txn, MEMBERS)? else {
            return Ok(false);
        };
        let Some(row) = members.get(self.key)? else {
            return Ok(false);
        };
        Ok(EventMember::decode(row.value())? == self.member)
    }

    pub fn is_current(
        &self,
        txn: &ReadTransaction,
        time: Option<EventTimeSource>,
    ) -> StorageResult<bool> {
        let Some(members) = open_written(txn, MEMBERS)? else {
            return Ok(false);
        };
        let Some(row) = members.get(self.key)? else {
            return Ok(false);
        };
        let member = EventMember::decode(row.value())?;
        if self.assertion_time().is_some() && member.time != self.member.time {
            return Ok(false);
        }
        if let Some(source) = time {
            if member.time != self.member.time
                || member
                    .time
                    .authored_time()?
                    .is_none_or(|(_, _, current)| current != source)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub const fn distinct(&self) -> &EventDistinctKey {
        &self.distinct
    }

    pub fn event_id(&self) -> EventId {
        EventId::from_bytes(self.key.1)
    }

    pub fn fact_id(&self) -> StatementId {
        StatementId::from_bytes(self.key.2)
    }

    pub fn witness(&self) -> EventWitness {
        EventWitness::from_key(self.key.0)
    }

    pub fn contributor(&self) -> SourceGroup {
        SourceGroup::from_group_id(self.key.5)
    }

    pub const fn predicate(&self) -> PredicateId {
        self.member.body.predicate
    }

    pub const fn episode(&self) -> Option<EpisodeId> {
        self.member.body.episode
    }

    pub fn participants(&self) -> &[(EntityId, EventRole)] {
        &self.member.body.participants
    }

    pub const fn object(&self) -> &StatementObject {
        &self.member.body.object
    }

    /// Source chronology is a fallback only when the assertion has no time expression.
    pub const fn allows_source_created_fallback(&self) -> bool {
        matches!(self.member.time, EventMemberTime::Assertion { packed, .. } if packed.0[53] == 0)
    }

    pub const fn created_at_unix_nanos(&self) -> Option<u64> {
        self.member.body.created_at
    }

    pub const fn recorded_at_unix_nanos(&self) -> u64 {
        self.member.body.recorded_at
    }

    pub const fn assertion_time(&self) -> Option<EventPostingTime> {
        match self.member.time {
            EventMemberTime::Authored(_) => None,
            EventMemberTime::Assertion { packed, .. } => Some(packed),
        }
    }

    pub const fn qualifications(&self) -> Option<RelationQualification> {
        match self.member.time {
            EventMemberTime::Authored(_) => None,
            EventMemberTime::Assertion { qualifications, .. } => Some(qualifications),
        }
    }

    pub fn resolved_time(&self) -> StorageResult<Option<ResolvedTime>> {
        self.member.time.authored_time()
    }

    /// The interval the event-time index files this witness under: an
    /// authored resolved time, or the known instant bounds of its assertion.
    pub fn event_interval(&self) -> StorageResult<Option<EventInterval>> {
        self.member.time.indexed_interval()
    }

    /// A suspended time lost access to one of its provenance sources.
    pub const fn time_source_withdrawn(&self) -> bool {
        matches!(
            self.member.time,
            EventMemberTime::Authored(StoredTime::Suspended { .. })
        )
    }

    pub const fn unresolved_reason(&self) -> Option<UnresolvedEventTimeReason> {
        match self.member.time {
            EventMemberTime::Authored(
                StoredTime::Unresolved(reason) | StoredTime::Suspended { reason, .. },
            ) => Some(reason),
            _ => None,
        }
    }
}

/// A physical continuation for one posting scan on the same pinned transaction.
#[derive(Clone, Debug)]
pub struct EventPostingCursor {
    order: Vec<u8>,
    member: MemberKey,
}

#[derive(Clone, Copy, Debug)]
pub enum EventPostingStart<'a> {
    First,
    AfterDistinct(&'a EventDistinctKey),
    Resume(&'a EventPostingCursor),
}

#[derive(Debug, Default)]
pub struct EventPostingPage {
    pub postings: Vec<EventPosting>,
    pub visited: usize,
    pub complete: bool,
    pub resume: Option<EventPostingCursor>,
}

/// Scan a pinned generation in distinct-key order. A visit includes a row
/// rejected by the window, a witness lookup, or the terminal range probe.
pub fn event_postings(
    txn: &ReadTransaction,
    lookup: &EventLookup,
    projection: EventProjection,
    window: Option<EventInterval>,
    start: EventPostingStart<'_>,
    max_visits: usize,
) -> StorageResult<EventPostingPage> {
    let (Some(postings), Some(members)) =
        (open_written(txn, POSTINGS)?, open_written(txn, MEMBERS)?)
    else {
        return Ok(EventPostingPage {
            complete: true,
            ..EventPostingPage::default()
        });
    };
    let (kind, prefix) = lookup.prefix();
    let dimension = kind.key(&prefix);
    let order;
    let lower = match start {
        EventPostingStart::First => Included((dimension, projection.tag(), &[][..], FIRST_MEMBER)),
        EventPostingStart::AfterDistinct(key) => {
            let (projected, key) = distinct_order(key);
            if projected != projection {
                return Err(corruption());
            }
            order = key;
            Excluded((dimension, projection.tag(), order.as_slice(), LAST_MEMBER))
        }
        EventPostingStart::Resume(cursor) => Excluded((
            dimension,
            projection.tag(),
            cursor.order.as_slice(),
            cursor.member,
        )),
    };
    let upper = Excluded((dimension, projection.tag() + 1, &[][..], FIRST_MEMBER));
    let mut range = postings.range((lower, upper))?;
    let mut page = EventPostingPage::default();
    let limit = max_visits.min(MAX_OCCURRENCE_LOOKUP);
    let mut last = None;
    while page.visited < limit {
        page.visited += 1;
        let Some((key, _)) = range.next().transpose()? else {
            page.complete = true;
            return Ok(page);
        };
        if page.visited == limit {
            break;
        }
        page.visited += 1;
        let (_, _, _, member) = key.value();
        let posting = EventPosting::load(&members, projection, member)?;
        last = Some(key);
        if let Some(window) = window {
            if !posting
                .member
                .time
                .indexed_interval()?
                .is_some_and(|interval| interval.overlaps(&window))
            {
                continue;
            }
        }
        page.postings.push(posting);
    }
    page.resume = last.map(|key| {
        let (_, _, order, member) = key.value();
        EventPostingCursor {
            order: order.to_vec(),
            member,
        }
    });
    Ok(page)
}

/// A physical continuation for a resolved-time range on the same pinned transaction.
#[derive(Clone, Copy, Debug)]
pub struct EventTimePostingCursor {
    start: u64,
    member: MemberKey,
}

#[derive(Debug, Default)]
pub struct EventTimePostingPage {
    pub postings: Vec<EventPosting>,
    pub visited: usize,
    pub complete: bool,
    pub resume: Option<EventTimePostingCursor>,
}

/// Visit a resolved-start range. Merge the sorted batches by distinct key
/// across the full scan before publishing a distinct result.
pub fn event_time_postings(
    txn: &ReadTransaction,
    projection: EventProjection,
    window: EventInterval,
    resume: Option<EventTimePostingCursor>,
    max_visits: usize,
) -> StorageResult<EventTimePostingPage> {
    let (Some(times), Some(members)) = (open_written(txn, TIMES)?, open_written(txn, MEMBERS)?)
    else {
        return Ok(EventTimePostingPage {
            complete: true,
            ..EventTimePostingPage::default()
        });
    };
    let lower = resume.map_or(Included((0, FIRST_MEMBER)), |cursor| {
        Excluded((cursor.start, cursor.member))
    });
    let upper = Excluded((window.end_unix_nanos(), FIRST_MEMBER));
    let mut range = times.range((lower, upper))?;
    let mut page = EventTimePostingPage::default();
    let limit = max_visits.min(MAX_OCCURRENCE_LOOKUP);
    while page.visited < limit {
        let Some((key, end)) = range.next().transpose()? else {
            page.complete = true;
            page.resume = None;
            break;
        };
        let (start, member) = key.value();
        page.visited += 1;
        page.resume = Some(EventTimePostingCursor { start, member });
        if end.value() <= window.start_unix_nanos() {
            continue;
        }
        let posting = EventPosting::load(&members, projection, member)?;
        if posting
            .member
            .time
            .indexed_interval()?
            .is_some_and(|interval| interval.overlaps(&window))
        {
            page.postings.push(posting);
        }
    }
    page.postings.sort_unstable_by(|left, right| {
        left.distinct
            .cmp(&right.distinct)
            .then_with(|| left.key.cmp(&right.key))
    });
    Ok(page)
}

#[cfg(test)]
mod qualification_tests {
    use super::*;

    #[test]
    fn every_stored_modality_reads_back_as_the_one_written_including_recommended_and_asked() {
        for modality in [
            Modality::Actual,
            Modality::Possible,
            Modality::Expected,
            Modality::Intended,
            Modality::Scheduled,
            Modality::Desired,
            Modality::Required,
            Modality::Permitted,
            Modality::Counterfactual,
            Modality::Recommended,
            Modality::Asked,
        ] {
            let qualification = RelationQualification {
                polarity: Polarity::Positive,
                modality,
                recurrence: Recurrence::Single,
            };
            let decoded = decode_qualification(encode_qualification(qualification)).unwrap();
            assert_eq!(decoded.modality, modality);
        }
    }
}
