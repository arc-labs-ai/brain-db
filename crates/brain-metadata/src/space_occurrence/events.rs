use std::ops::Bound::{Excluded, Included};

use brain_core::nodes::statement::{EvidenceSpan, FactObjectKey, FactValidationError};
use brain_core::nodes::{
    EpisodeId, EventDistinctKey, EventId, EventIdentity, EventInterval, EventRecord, EventRole,
    EventTime, EventTimeBasis, EventTimePrecision, EventTimes, UnresolvedEventTimeReason,
};
use brain_core::truth::claim::SourceGroup;
use brain_core::{EntityId, MemoryId, PredicateId, StatementId, StatementObject, StatementValue};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError, WriteTransaction};
use serde::{Deserialize, Serialize};

use super::{corruption, StorageResult, MAX_OCCURRENCE_LOOKUP};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{decode_object, OpenStatementRows};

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
struct EventMember {
    episode: Option<EpisodeId>,
    predicate: PredicateId,
    participants: Vec<(EntityId, EventRole)>,
    object: StatementObject,
    time: StoredTime,
    said_at: Option<u64>,
    recorded_at: u64,
}

impl EventMember {
    fn new(event: &EventRecord, object: FactObjectKey, times: EventTimes) -> Self {
        Self {
            episode: event.episode().map(|episode| episode.id()),
            predicate: event.predicate(),
            participants: event
                .participants()
                .iter()
                .map(|participant| (participant.entity(), participant.role()))
                .collect(),
            object: object.into(),
            time: times.event_time().into(),
            said_at: times.said_at_unix_nanos(),
            recorded_at: times.recorded_at_unix_nanos(),
        }
    }

    fn decode(raw: &[u8]) -> StorageResult<Self> {
        ciborium::from_reader(raw).map_err(|_| corruption())
    }

    fn encode(&self) -> StorageResult<Vec<u8>> {
        let mut bytes = Vec::new();
        ciborium::into_writer(self, &mut bytes).map_err(|_| corruption())?;
        Ok(bytes)
    }

    fn value(&self) -> StorageResult<FactObjectKey> {
        FactObjectKey::try_from(&self.object).map_err(|_| corruption())
    }
}

/// Which typed identity orders a posting scan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventProjection {
    Event,
    Value,
}

impl EventProjection {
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
    for &(entity, role) in &member.participants {
        if prior != Some(entity) {
            visit(PostingDimension::Participant.key(&entity.to_bytes()))?;
            prior = Some(entity);
        }
        visit(PostingDimension::Role.key(&participant_key(entity, role)))?;
    }
    visit(PostingDimension::Predicate.key(&member.predicate.raw().to_be_bytes()))?;
    visit(PostingDimension::Value.key(value))?;
    if let Some(episode) = member.episode {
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
    Ok(())
}

fn update_time(
    txn: &WriteTransaction,
    key: MemberKey,
    time: StoredTime,
    insert: bool,
) -> StorageResult<()> {
    update_time_range(txn, key, time, insert)?;
    if let Some(resolution) = time.resolution() {
        let mut sources = txn.open_table(TIME_SOURCES)?;
        update_time_sources(&mut sources, key, resolution.source, insert)?;
    }
    Ok(())
}

fn update_time_range(
    txn: &WriteTransaction,
    key: MemberKey,
    time: StoredTime,
    insert: bool,
) -> StorageResult<()> {
    if let Some((interval, _, _)) = time.resolved()? {
        let range = (interval.start_unix_nanos(), key);
        let mut times = txn.open_table(TIMES)?;
        if insert {
            times.insert(range, interval.end_unix_nanos())?;
        } else {
            times.remove(range)?;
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

/// Publish checked event witnesses after their fact revisions have been applied.
pub fn publish_event(
    txn: &WriteTransaction,
    scope: RowScope,
    event: &EventRecord,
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
    let times = event.times();
    if let Some((_, _, source)) = StoredTime::from(times.event_time()).resolved()? {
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
            let key = (
                EventWitness::from(span).key(),
                event.event().id().to_bytes(),
                fact,
                source.extraction_revision(),
                source.candidate(),
                contribution.contributor().group_id(),
            );
            let row = facts.get(fact)?.ok_or_else(corruption)?.value();
            if row.scope() != scope || row.subject_kind != 0 || !row.is_readable() {
                return Err(corruption());
            }
            let object = decode_object(&row.object_blob).ok_or_else(corruption)?;
            let object = FactObjectKey::try_from(&object).map_err(|_| corruption())?;
            let member = EventMember::new(event, object, times);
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
            update_time(txn, key, member.time, true)?;
        }
    }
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
            update_time(txn, key, member.time, false)?;
            facts.remove((key.2, key))?;
        }
    }
    for member in members.extract_if(range, |_, _| true)? {
        let (key, raw) = member?;
        let key = key.value();
        let member = EventMember::decode(raw.value())?;
        update_postings(txn, key, &member, false)?;
        if hard {
            update_time(txn, key, member.time, false)?;
            facts.remove((key.2, key))?;
        } else {
            archive.insert(key, raw.value())?;
            update_time_range(txn, key, member.time, false)?;
        }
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
        let resolution = member.time.resolution().ok_or_else(corruption)?;
        if !in_archive {
            update_time_range(txn, key, member.time, false)?;
        }
        let reason = resolution.source.withdrawn_reason(source);
        member.time = if hard {
            update_time_sources(&mut time_sources, key, resolution.source, false)?;
            StoredTime::Unresolved(reason)
        } else {
            StoredTime::Suspended { resolution, reason }
        };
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
            update_time(txn, key, member.time, false)?;
            txn.open_table(FACTS)?.remove((key.2, key))?;
            continue;
        }
        member.time = member.time.with_liveness(live)?;
        let encoded = member.encode()?;
        members.insert(key, encoded.as_slice())?;
        update_postings(txn, key, &member, true)?;
        update_time_range(txn, key, member.time, true)?;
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
        if !matches!(member.time, StoredTime::Suspended { .. }) {
            continue;
        }
        let time = member.time.with_liveness(live)?;
        if time != member.time {
            member.time = time;
            let encoded = member.encode()?;
            members.insert(key, encoded.as_slice())?;
            update_time_range(txn, key, time, true)?;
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
    for entry in facts.extract_if((fact, first)..=(fact, last), |_, _| true)? {
        let (entry, _) = entry?;
        let (_, key) = entry.value();
        let member = if let Some(row) = members.remove(key)? {
            let member = EventMember::decode(row.value())?;
            update_postings(txn, key, &member, false)?;
            member
        } else {
            let row = archive.remove(key)?.ok_or_else(corruption)?;
            EventMember::decode(row.value())?
        };
        update_time(txn, key, member.time, false)?;
    }
    Ok(())
}

/// Resolve a unique current event from a checked citation of its witness.
pub fn corroborated_event(
    txn: &WriteTransaction,
    scope: RowScope,
    span: EvidenceSpan,
    predicate: PredicateId,
    event: Option<EventId>,
    episode: Option<EpisodeId>,
) -> StorageResult<Option<(EventId, Option<EpisodeId>)>> {
    let members = txn.open_table(MEMBERS)?;
    let facts = txn.open_statement_rows()?;
    let witness = EventWitness::from(span).key();
    let first = (
        witness,
        FIRST_MEMBER.1,
        FIRST_MEMBER.2,
        FIRST_MEMBER.3,
        FIRST_MEMBER.4,
        FIRST_MEMBER.5,
    );
    let last = (
        witness,
        LAST_MEMBER.1,
        LAST_MEMBER.2,
        LAST_MEMBER.3,
        LAST_MEMBER.4,
        LAST_MEMBER.5,
    );
    let mut found = None;
    for (visited, entry) in members.range(first..=last)?.enumerate() {
        if visited == MAX_OCCURRENCE_LOOKUP {
            return Ok(None);
        }
        let (key, raw) = entry?;
        let key = key.value();
        let id = EventId::from_bytes(key.1);
        if event.is_some_and(|required| required != id) {
            continue;
        }
        let member = EventMember::decode(raw.value())?;
        if member.predicate != predicate
            || episode.is_some_and(|required| Some(required) != member.episode)
        {
            continue;
        }
        if !facts.get(key.2)?.is_some_and(|row| {
            let row = row.value();
            row.scope() == scope
                && row.is_current()
                && row.canonical_citations().any(|citation| {
                    citation.memory_id() == span.memory_id()
                        && citation.start() == span.start()
                        && citation.end() == span.end()
                })
        }) {
            continue;
        }
        let candidate = (id, member.episode);
        if found.is_some_and(|prior| prior != candidate) {
            return Ok(None);
        }
        found = Some(candidate);
    }
    Ok(found)
}

/// One independently visible contribution to a projected value.
#[derive(Clone, Debug)]
pub struct EventPosting {
    key: MemberKey,
    member: EventMember,
    distinct: EventDistinctKey,
}

impl EventPosting {
    fn load(
        members: &impl ReadableTable<MemberKey, &'static [u8]>,
        projection: EventProjection,
        key: MemberKey,
    ) -> StorageResult<Self> {
        let row = members.get(key)?.ok_or_else(corruption)?;
        let member = EventMember::decode(row.value())?;
        let distinct = projection.distinct(key, &member)?;
        Ok(Self {
            key,
            member,
            distinct,
        })
    }

    pub fn is_current(
        &self,
        txn: &ReadTransaction,
        time: Option<EventTimeSource>,
    ) -> StorageResult<bool> {
        let members = match txn.open_table(MEMBERS) {
            Ok(members) => members,
            Err(TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let Some(row) = members.get(self.key)? else {
            return Ok(false);
        };
        let member = EventMember::decode(row.value())?;
        if let Some(source) = time {
            if member.time != self.member.time
                || member
                    .time
                    .resolved()?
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
        self.member.predicate
    }

    pub const fn episode(&self) -> Option<EpisodeId> {
        self.member.episode
    }

    pub fn participants(&self) -> &[(EntityId, EventRole)] {
        &self.member.participants
    }

    pub const fn object(&self) -> &StatementObject {
        &self.member.object
    }

    pub const fn said_at_unix_nanos(&self) -> Option<u64> {
        self.member.said_at
    }

    pub const fn recorded_at_unix_nanos(&self) -> u64 {
        self.member.recorded_at
    }

    pub fn resolved_time(&self) -> StorageResult<Option<ResolvedTime>> {
        self.member.time.resolved()
    }

    pub const fn unresolved_reason(&self) -> Option<UnresolvedEventTimeReason> {
        match self.member.time {
            StoredTime::Unresolved(reason) | StoredTime::Suspended { reason, .. } => Some(reason),
            StoredTime::Resolved(_) => None,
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
    let postings = match txn.open_table(POSTINGS) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => {
            return Ok(EventPostingPage {
                complete: true,
                ..EventPostingPage::default()
            });
        }
        Err(error) => return Err(error.into()),
    };
    let members = txn.open_table(MEMBERS)?;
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
                .resolved_time()?
                .is_some_and(|(interval, _, _)| interval.overlaps(&window))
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
    let times = match txn.open_table(TIMES) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => {
            return Ok(EventTimePostingPage {
                complete: true,
                ..EventTimePostingPage::default()
            });
        }
        Err(error) => return Err(error.into()),
    };
    let members = txn.open_table(MEMBERS)?;
    let lower = resume.map_or(Included((0, FIRST_MEMBER)), |cursor| {
        Excluded((cursor.start, cursor.member))
    });
    let upper = Excluded((window.end_unix_nanos(), FIRST_MEMBER));
    let mut range = times.range((lower, upper))?;
    let mut page = EventTimePostingPage::default();
    let limit = max_visits.min(MAX_OCCURRENCE_LOOKUP);
    while page.visited < limit {
        page.visited += 1;
        let Some((key, end)) = range.next().transpose()? else {
            page.complete = true;
            page.resume = None;
            break;
        };
        let (start, member) = key.value();
        if end.value() <= window.start_unix_nanos() {
            page.resume = Some(EventTimePostingCursor { start, member });
            continue;
        }
        if page.visited == limit {
            break;
        }
        page.visited += 1;
        page.resume = Some(EventTimePostingCursor { start, member });
        let posting = EventPosting::load(&members, projection, member)?;
        if posting
            .resolved_time()?
            .is_some_and(|(interval, _, _)| interval.overlaps(&window))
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
