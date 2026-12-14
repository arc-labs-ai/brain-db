//! Source-local occurrence assertions and generation-local role postings.

mod events;

pub use events::{
    event_postings, event_time_postings, forget_event_fact, forget_event_source, publish_event,
    restore_event_source, withdraw_event_source, EventLookup, EventPosting, EventPostingCursor,
    EventPostingPage, EventPostingStart, EventPostingTime, EventProjection, EventTimeSource,
    EventWitness,
};

use brain_core::nodes::assertion_derivation::{AssertionId, DerivationGeneration, DerivationKey};
use brain_core::nodes::{Assertion, AttributionAgent, Citation, StructuralSlot, Value};
use brain_core::time::Span;
use brain_core::{EntityId, MemoryId};
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata, TableDefinition, TableError};
use serde::{Deserialize, Serialize};

use crate::relation::ops::{assertion_source_is_live, relation_endpoint_is_live, SpaceRelation};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::RowScope;
use crate::{CandidateRefusal, SourceSpan, StatementWriteTransaction};

pub const MAX_OCCURRENCE_RECORDS: usize = 8;
pub const MAX_OCCURRENCE_ROLES: usize = 16;
pub const MAX_OCCURRENCE_LOOKUP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OccurrenceKind {
    Occurrence,
    State,
    Preference,
    Plan,
    Attribute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum OccurrenceRole {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OccurrenceModality {
    Asserted,
    Reported,
    Hypothetical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OccurrencePolarity {
    Affirmed,
    Negated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Considered,
    Intended,
    Scheduled,
    Completed,
    Cancelled,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalKind {
    Point,
    Interval,
    Duration,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OccurrenceTime {
    pub kind: TemporalKind,
    pub precision: crate::TimePrecision,
    pub raw: String,
    pub reference_turn: Option<[u8; 16]>,
    pub reference_unix_nanos: Option<u64>,
    pub start_unix_nanos: Option<u64>,
    pub end_unix_nanos: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OccurrenceNumber {
    pub value: String,
    pub unit: Option<String>,
    pub raw: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OccurrenceAssertion {
    local_id: u16,
    kind: OccurrenceKind,
    predicate: String,
    modality: OccurrenceModality,
    polarity: OccurrencePolarity,
    reporter: Option<SourceSpan>,
    evidence: SourceSpan,
    roles: Vec<(OccurrenceRole, SourceSpan)>,
    time: Option<OccurrenceTime>,
    numbers: Vec<OccurrenceNumber>,
    questions: Vec<String>,
    plan_status: Option<PlanStatus>,
    link: Option<OccurrenceCitation>,
}

/// The current input turn is the sole citation source for this projection.
#[derive(Deserialize)]
pub struct OccurrenceCandidate {
    pub local_id: u16,
    pub kind: OccurrenceKind,
    pub predicate: String,
    pub modality: OccurrenceModality,
    pub polarity: OccurrencePolarity,
    pub reporter: Option<String>,
    pub evidence: String,
    pub time: Option<OccurrenceTime>,
    pub numbers: Vec<OccurrenceNumber>,
    pub questions: Vec<String>,
    pub plan_status: Option<PlanStatus>,
}

impl OccurrenceAssertion {
    pub fn cite(
        candidate: OccurrenceCandidate,
        turn: &str,
        mut roles: Vec<(OccurrenceRole, SourceSpan)>,
    ) -> Result<Self, CandidateRefusal> {
        let name = crate::QualifiedName::parse(&candidate.predicate)
            .map_err(|_| CandidateRefusal::InvalidShape)?;
        brain_core::validate_namespace_name(name.namespace())
            .map_err(|_| CandidateRefusal::InvalidShape)?;
        brain_protocol::schema::validator::validate_predicate_name(name.name())
            .map_err(|_| CandidateRefusal::InvalidShape)?;
        if candidate.modality == OccurrenceModality::Hypothetical
            || (candidate.kind == OccurrenceKind::Plan) != candidate.plan_status.is_some()
            || candidate.questions.len() > 2
            || candidate.questions.iter().any(|question| {
                question.len() <= 1 || question.len() > 256 || !question.ends_with('?')
            })
            || roles.len() > MAX_OCCURRENCE_ROLES
            || candidate.numbers.len() > MAX_OCCURRENCE_ROLES
            || candidate.numbers.iter().any(|number| {
                !number.value.parse::<f64>().is_ok_and(f64::is_finite)
                    || number.value.len() > 64
                    || number.unit.as_ref().is_some_and(|unit| unit.len() > 64)
                    || SourceSpan::locate(turn, &number.raw).is_err()
            })
        {
            return Err(CandidateRefusal::InvalidShape);
        }
        roles.retain(|(role, span)| {
            if span
                .text(turn)
                .is_some_and(|quote| !quote.trim().is_empty())
            {
                return true;
            }
            let reason = CandidateRefusal::InvalidQuote;
            tracing::debug!(?role, %reason, "occurrence role refused");
            false
        });
        let time = candidate
            .time
            .map(|time| SourceSpan::locate(turn, &time.raw).map(|_| time))
            .transpose()?;
        Ok(Self {
            local_id: candidate.local_id,
            kind: candidate.kind,
            predicate: candidate.predicate,
            modality: candidate.modality,
            polarity: candidate.polarity,
            reporter: candidate
                .reporter
                .map(|quote| SourceSpan::locate(turn, &quote))
                .transpose()?,
            evidence: SourceSpan::locate(turn, &candidate.evidence)?,
            roles,
            time,
            numbers: candidate.numbers,
            questions: candidate.questions,
            plan_status: candidate.plan_status,
            link: None,
        })
    }

    pub fn with_link(mut self, citation: OccurrenceCitation) -> Self {
        self.link = Some(citation);
        self
    }

    pub fn link(&self) -> Option<&OccurrenceCitation> {
        self.link.as_ref()
    }

    pub fn in_batch(mut self, offset: usize, id_base: u16) -> Result<Self, CandidateRefusal> {
        self.local_id = self
            .local_id
            .checked_add(id_base)
            .ok_or(CandidateRefusal::InvalidShape)?;
        self.evidence = self.evidence.shift(offset)?;
        self.reporter = self.reporter.map(|span| span.shift(offset)).transpose()?;
        for (_, span) in &mut self.roles {
            *span = span.shift(offset)?;
        }
        Ok(self)
    }

    pub fn local_id(&self) -> u16 {
        self.local_id
    }

    pub fn kind(&self) -> OccurrenceKind {
        self.kind
    }

    pub fn modality(&self) -> OccurrenceModality {
        self.modality
    }

    pub fn polarity(&self) -> OccurrencePolarity {
        self.polarity
    }

    pub fn plan_status(&self) -> Option<PlanStatus> {
        self.plan_status
    }

    pub fn reporter(&self) -> Option<SourceSpan> {
        self.reporter
    }

    pub fn numbers(&self) -> &[OccurrenceNumber] {
        &self.numbers
    }

    pub fn predicate(&self) -> &str {
        &self.predicate
    }

    pub fn evidence(&self) -> SourceSpan {
        self.evidence
    }

    pub fn roles(&self) -> &[(OccurrenceRole, SourceSpan)] {
        &self.roles
    }

    pub fn time(&self) -> Option<&OccurrenceTime> {
        self.time.as_ref()
    }

    pub fn questions(&self) -> &[String] {
        &self.questions
    }

    pub fn is_asserted_occurrence(&self) -> bool {
        self.kind == OccurrenceKind::Occurrence && self.polarity == OccurrencePolarity::Affirmed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum OccurrenceLinkKind {
    SameOccurrence,
    Revises,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OccurrenceCitation {
    pub kind: OccurrenceLinkKind,
    pub source: [u8; 16],
    pub quote: String,
}

/// Entity witnesses inherit the assertion's ordered slots and citations.
#[derive(Clone, Copy, Debug)]
pub struct OccurrenceProjection<'a> {
    assertion: &'a Assertion,
}

impl<'a> OccurrenceProjection<'a> {
    pub const fn new(assertion: &'a Assertion) -> Self {
        Self { assertion }
    }

    pub const fn assertion(&self) -> &'a Assertion {
        self.assertion
    }

    pub fn witnesses(&self) -> impl Iterator<Item = OccurrenceWitness> + 'a {
        let roles = self
            .assertion
            .roles()
            .iter()
            .map(|role| (role.slot(), role.filler()));
        let circumstances = self
            .assertion
            .circumstances()
            .iter()
            .map(|item| (item.slot(), item.filler()));
        let slots = roles.chain(circumstances).filter_map(|(slot, filler)| {
            let Value::Entity { id, .. } = &filler.value else {
                return None;
            };
            Some(OccurrenceWitness {
                entity: *id,
                slot: Some(slot),
                citation: filler.citation,
            })
        });
        let attribution = self.assertion.attribution().iter().filter_map(|step| {
            let (AttributionAgent::Entity(entity), Some(span)) = (&step.agent, step.span) else {
                return None;
            };
            Some(OccurrenceWitness {
                entity: *entity,
                slot: None,
                citation: Citation::Span(span),
            })
        });
        slots.chain(attribution)
    }

    pub fn publish(
        &self,
        txn: &StatementWriteTransaction,
        scope: RowScope,
        origin: AssertionId,
    ) -> StorageResult<()> {
        if origin.ordinal() != self.assertion.id()
            || !assertion_source_is_live(
                &txn.open_table(MEMORIES_TABLE)?,
                scope,
                origin.memory_id(),
            )?
        {
            return Err(crate::SpaceDerivationCorruption::WrongOwner.into());
        }
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let origin = (
            origin.memory_id().to_be_bytes(),
            origin.generation().get(),
            origin.ordinal(),
        );
        let entities = txn.open_table(ENTITIES_TABLE)?;
        let mut by_origin = txn.open_table(ASSERTION_OCCURRENCES_BY_ORIGIN)?;
        let mut by_entity = txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY)?;
        for (position, witness) in self.witnesses().enumerate() {
            if !relation_endpoint_is_live(&entities, scope, witness.entity)? {
                return Err(crate::SpaceDerivationError::EntityNotFound(witness.entity));
            }
            let entity = witness.entity.to_bytes();
            let position = u32::try_from(position).map_err(|_| corruption())?;
            let value = encode_occurrence(witness)?;
            if let Some(previous) = by_origin.get((owner, origin, position))? {
                if previous.value() != entity
                    || !by_entity
                        .get((owner, entity, origin, position))?
                        .is_some_and(|row| row.value() == value)
                {
                    return Err(corruption());
                }
                continue;
            }
            by_origin.insert((owner, origin, position), entity)?;
            by_entity.insert((owner, entity, origin, position), value)?;
        }
        Ok(())
    }

    /// Withdraw a memory's entity witnesses when its assertion set is replaced or removed.
    pub fn withdraw(
        txn: &StatementWriteTransaction,
        scope: RowScope,
        source: MemoryId,
    ) -> StorageResult<()> {
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let source = source.to_be_bytes();
        let mut by_origin = txn.open_table(ASSERTION_OCCURRENCES_BY_ORIGIN)?;
        let mut by_entity = txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY)?;
        let first = (owner, (source, 0, 0), 0);
        let last = (owner, (source, u64::MAX, u32::MAX), u32::MAX);
        for row in by_origin.extract_if(first..=last, |_, _| true)? {
            let (key, entity) = row?;
            let (_, origin, position) = key.value();
            by_entity.remove((owner, entity.value(), origin, position))?;
        }
        Ok(())
    }

    /// Read source-cited occurrences of a live entity in this exact space.
    pub fn lookup(
        txn: &ReadTransaction,
        scope: RowScope,
        entity: EntityId,
        limit: usize,
    ) -> StorageResult<Vec<(AssertionId, OccurrenceWitness)>> {
        let limit = limit.min(MAX_OCCURRENCE_LOOKUP);
        let mut result = Vec::new();
        if limit == 0 {
            return Ok(result);
        }
        let by_entity = match txn.open_table(ASSERTION_OCCURRENCES_BY_ENTITY) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Ok(result),
            Err(error) => return Err(error.into()),
        };
        if !relation_endpoint_is_live(&txn.open_table(ENTITIES_TABLE)?, scope, entity)? {
            return Ok(result);
        }
        let memories = txn.open_table(MEMORIES_TABLE)?;
        let owner = (scope.namespace_id, scope.space_id_bytes);
        let id = entity.to_bytes();
        let first = (owner, id, ([0; 16], 0, 0), 0);
        let last = (owner, id, ([255; 16], u64::MAX, u32::MAX), u32::MAX);
        for row in by_entity.range(first..=last)? {
            let (key, value) = row?;
            let (_, _, (memory, generation, ordinal), _) = key.value();
            let memory = MemoryId::from_be_bytes(memory);
            if !assertion_source_is_live(&memories, scope, memory)? {
                continue;
            }
            let origin = DerivationGeneration::new(generation)
                .and_then(|generation| DerivationKey::new(memory, generation))
                .map_err(|_| corruption())?
                .assertion_id(ordinal);
            result.push((origin, decode_occurrence(entity, value.value())?));
            if result.len() == limit {
                break;
            }
        }
        Ok(result)
    }
}

/// A grounded entity occurrence. Attribution witnesses have no structural slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrenceWitness {
    pub entity: EntityId,
    pub slot: Option<StructuralSlot>,
    pub citation: Citation,
}

type OccurrenceOwner = (u32, [u8; 16]);
type OccurrenceOrigin = ([u8; 16], u64, u32);
type OccurrenceOriginKey = (OccurrenceOwner, OccurrenceOrigin, u32);
type OccurrenceEntityKey = (OccurrenceOwner, [u8; 16], OccurrenceOrigin, u32);
type OccurrenceValue = (Option<u8>, u8, u32, u32);

const ASSERTION_OCCURRENCES_BY_ORIGIN: TableDefinition<OccurrenceOriginKey, [u8; 16]> =
    TableDefinition::new("assertion_occurrences_by_origin");
const ASSERTION_OCCURRENCES_BY_ENTITY: TableDefinition<OccurrenceEntityKey, OccurrenceValue> =
    TableDefinition::new("assertion_occurrences_by_entity");

fn encode_occurrence(witness: OccurrenceWitness) -> StorageResult<OccurrenceValue> {
    let slot = witness.slot.map(|slot| slot as u8);
    match witness.citation {
        Citation::Span(span) => Ok((slot, 0, span.start(), span.end())),
        Citation::Creator => Ok((slot, 1, 0, 0)),
        Citation::PrimaryAudience => Ok((slot, 2, 0, 0)),
        Citation::Inferred => Err(corruption()),
    }
}

fn decode_occurrence(
    entity: EntityId,
    (slot, citation, start, end): OccurrenceValue,
) -> StorageResult<OccurrenceWitness> {
    use StructuralSlot::*;
    let slots = [
        Subject,
        Object,
        Recipient,
        Participant,
        Content,
        Origin,
        Destination,
        Qualifiers,
        About,
        Location,
        Time,
        Reason,
        Manner,
        Condition,
        Quantity,
    ];
    let slot = slot
        .map(|tag| slots.get(usize::from(tag)).copied().ok_or_else(corruption))
        .transpose()?;
    let citation = match (citation, start, end) {
        (0, start, end) => Citation::Span(Span::new(start, end).map_err(|_| corruption())?),
        (1, 0, 0) => Citation::Creator,
        (2, 0, 0) => Citation::PrimaryAudience,
        _ => return Err(corruption()),
    };
    Ok(OccurrenceWitness {
        entity,
        slot,
        citation,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResolvedOccurrenceRole {
    pub span: SourceSpan,
    pub role: OccurrenceRole,
    pub entity: EntityId,
    pub entity_types: Vec<String>,
}

type Dimension<'a> = ([u8; 16], u8, &'a str);
type SourceKey = ([u8; 16], u16);
type PostingKey<'a> = (Dimension<'a>, u64, SourceKey);
type OwnedSourcePosting = ([u8; 16], u8, String, u64);
type SourcePosting<'a> = (SourceKey, Dimension<'a>, u64);

const ASSERTIONS: TableDefinition<SourceKey, &[u8]> = TableDefinition::new("occurrence_assertions");
const HEADERS: TableDefinition<SourceKey, &[u8]> = TableDefinition::new("occurrence_headers");
const POSTINGS: TableDefinition<PostingKey<'_>, u64> =
    TableDefinition::new("occurrence_role_postings");
const SOURCE_POSTINGS: TableDefinition<SourcePosting<'_>, ()> =
    TableDefinition::new("occurrence_source_postings");
const MEMBERS: TableDefinition<(PostingKey<'_>, SourceKey), ()> =
    TableDefinition::new("occurrence_role_members");
const LINKS: TableDefinition<SourceKey, (SourceKey, u8)> = TableDefinition::new("occurrence_links");
const REVISIONS: TableDefinition<(SourceKey, u64, SourceKey), ()> =
    TableDefinition::new("occurrence_revisions");
const INCOMING: TableDefinition<(SourceKey, SourceKey), u8> =
    TableDefinition::new("occurrence_incoming_links");

type DistinctDimension<'a> = (Dimension<'a>, &'a str);
// The member tag distinguishes a canonical occurrence from a related entity.
type DistinctMember<'a> = (DistinctDimension<'a>, bool, SourceKey);
type VersionKey<'a> = (DistinctMember<'a>, u64, SourceKey);
const DISTINCT_VERSIONS: TableDefinition<VersionKey<'_>, bool> =
    TableDefinition::new("occurrence_distinct_versions");
const DISTINCT_MEMBERS: TableDefinition<DistinctMember<'_>, (u64, SourceKey)> =
    TableDefinition::new("occurrence_distinct_members");
const DISTINCT_COUNTS: TableDefinition<DistinctDimension<'_>, u64> =
    TableDefinition::new("occurrence_distinct_counts");

const FIRST_SOURCE: SourceKey = ([0; 16], 0);
const LAST_SOURCE: SourceKey = ([255; 16], u16::MAX);
const FIRST_DIMENSION: Dimension<'static> = ([0; 16], 0, "");
const LAST_DIMENSION: Dimension<'static> = ([255; 16], u8::MAX, "\u{10ffff}");

#[derive(Serialize, Deserialize)]
struct AssertionHeader {
    predicate: String,
    kind: OccurrenceKind,
    polarity: OccurrencePolarity,
    evidence: SourceSpan,
    valid_from: u64,
    start: Option<u64>,
    end: Option<u64>,
    roles: Vec<ResolvedOccurrenceRole>,
}

type StorageResult<T> = Result<T, crate::SpaceDerivationError>;

fn corruption() -> crate::SpaceDerivationError {
    crate::SpaceDerivationCorruption::BodyEncoding.into()
}

fn header(bytes: &[u8]) -> StorageResult<AssertionHeader> {
    serde_json::from_slice(bytes).map_err(|_| corruption())
}

fn key_range(source: [u8; 16]) -> std::ops::RangeInclusive<SourceKey> {
    (source, 0)..=(source, u16::MAX)
}

fn load_header(
    txn: &StatementWriteTransaction,
    source: SourceKey,
) -> StorageResult<AssertionHeader> {
    let headers = txn.open_table(HEADERS)?;
    let raw = headers.get(source)?.ok_or_else(corruption)?;
    header(raw.value())
}

fn has_revision(txn: &StatementWriteTransaction, source: SourceKey) -> StorageResult<bool> {
    Ok(txn
        .open_table(REVISIONS)?
        .range((source, 0, FIRST_SOURCE)..=(source, u64::MAX, LAST_SOURCE))?
        .next()
        .transpose()?
        .is_some())
}

fn update_distinct(
    txn: &StatementWriteTransaction,
    source: SourceKey,
    identity: SourceKey,
    header: &AssertionHeader,
    add: bool,
) -> StorageResult<()> {
    let by_entity = match header.kind {
        OccurrenceKind::State => true,
        OccurrenceKind::Occurrence if header.polarity == OccurrencePolarity::Affirmed => false,
        _ => return Ok(()),
    };
    let mut keys = std::collections::BTreeSet::new();
    for holder in &header.roles {
        let dimension = (
            holder.entity.to_bytes(),
            holder.role as u8,
            header.predicate.as_str(),
        );
        if !by_entity {
            keys.insert(((dimension, ""), false, identity));
        }
        for object in &header.roles {
            if object.entity == holder.entity && object.role == holder.role {
                continue;
            }
            let member = if by_entity {
                (object.entity.to_bytes(), 0)
            } else {
                identity
            };
            for entity_type in &object.entity_types {
                keys.insert(((dimension, entity_type.as_str()), by_entity, member));
            }
            if by_entity {
                keys.insert(((dimension, ""), true, member));
            }
        }
    }
    let mut versions = txn.open_table(DISTINCT_VERSIONS)?;
    let mut members = txn.open_table(DISTINCT_MEMBERS)?;
    let mut counts = txn.open_table(DISTINCT_COUNTS)?;
    for key in keys {
        let before = members.get(key)?.is_some();
        let version = (key, header.valid_from, source);
        if add {
            versions.insert(version, header.polarity == OccurrencePolarity::Affirmed)?;
        } else {
            versions.remove(version)?;
        }
        let latest = versions
            .range((key, 0, FIRST_SOURCE)..=(key, u64::MAX, LAST_SOURCE))?
            .next_back()
            .transpose()?;
        let after = if let Some((latest, _)) = latest.filter(|(_, live)| live.value()) {
            let (_, valid_from, source) = latest.value();
            members.insert(key, (valid_from, source))?;
            true
        } else {
            members.remove(key)?;
            false
        };
        if before != after {
            let dimension = key.0;
            let count = counts.get(dimension)?.map_or(0, |value| value.value());
            let count = if after {
                count.checked_add(1)
            } else {
                count.checked_sub(1)
            }
            .ok_or_else(corruption)?;
            if count == 0 {
                counts.remove(dimension)?;
            } else {
                counts.insert(dimension, count)?;
            }
        }
    }
    Ok(())
}

fn add_member(
    txn: &StatementWriteTransaction,
    posting: PostingKey<'_>,
    source: SourceKey,
) -> StorageResult<()> {
    let mut memberships = txn.open_table(MEMBERS)?;
    if memberships.insert((posting, source), ())?.is_some() {
        return Err(corruption());
    }
    let mut postings = txn.open_table(POSTINGS)?;
    let count = postings.get(posting)?.map_or(0, |value| value.value());
    postings.insert(posting, count.checked_add(1).ok_or_else(corruption)?)?;
    Ok(())
}

fn remove_member(
    txn: &StatementWriteTransaction,
    posting: PostingKey<'_>,
    source: SourceKey,
) -> StorageResult<()> {
    if txn
        .open_table(MEMBERS)?
        .remove((posting, source))?
        .is_none()
    {
        return Err(corruption());
    }
    let mut postings = txn.open_table(POSTINGS)?;
    let count = postings.get(posting)?.map_or(0, |value| value.value());
    match count {
        0 => return Err(corruption()),
        1 => {
            postings.remove(posting)?;
        }
        _ => {
            postings.insert(posting, count - 1)?;
        }
    }
    Ok(())
}

fn take_source_postings(
    txn: &StatementWriteTransaction,
    source: SourceKey,
) -> StorageResult<Vec<OwnedSourcePosting>> {
    txn.open_table(SOURCE_POSTINGS)?
        .extract_if(
            (source, FIRST_DIMENSION, 0)..=(source, LAST_DIMENSION, u64::MAX),
            |_, _| true,
        )?
        .map(|entry| {
            let (key, _) = entry?;
            let (_, (entity, role, predicate), validity) = key.value();
            Ok((entity, role, predicate.to_owned(), validity))
        })
        .collect()
}

fn detach(
    txn: &StatementWriteTransaction,
    source: SourceKey,
    identity: SourceKey,
) -> StorageResult<()> {
    let stored = load_header(txn, source)?;
    let next = stored.valid_from;
    update_distinct(txn, source, identity, &stored, false)?;
    update_distinct(txn, source, source, &stored, true)?;
    for (entity, role, predicate, old) in take_source_postings(txn, source)? {
        let dimension = (entity, role, predicate.as_str());
        remove_member(txn, (dimension, old, identity), source)?;
        add_member(txn, (dimension, next, source), source)?;
        txn.open_table(SOURCE_POSTINGS)?
            .insert((source, dimension, next), ())?;
    }
    Ok(())
}

pub fn forget(txn: &StatementWriteTransaction, source: MemoryId, hard: bool) -> StorageResult<()> {
    withdraw_event_source(txn, source, hard)?;
    if let Some(memory) = txn.open_table(MEMORIES_TABLE)?.get(source.to_be_bytes())? {
        let memory = memory.value();
        let scope = RowScope::from_bytes(memory.namespace_id, memory.space_id_bytes);
        OccurrenceProjection::withdraw(txn, scope, source)?;
        SpaceRelation::new(scope).withdraw_generic_source(txn, source)?;
    }
    let source = source.to_be_bytes();
    let mut assertions = txn.open_table(ASSERTIONS)?;
    let mut links = txn.open_table(LINKS)?;
    let mut incoming = txn.open_table(INCOMING)?;
    for entry in assertions.extract_if(key_range(source), |_, _| true)? {
        let (key, _) = entry?;
        let key = key.value();
        let stored = txn
            .open_table(HEADERS)?
            .remove(key)?
            .map(|raw| header(raw.value()))
            .transpose()?
            .ok_or_else(corruption)?;
        let mut identity = key;
        if let Some(link) = links.remove(key)? {
            let (target, kind) = link.value();
            incoming.remove((target, key))?;
            if kind == OccurrenceLinkKind::SameOccurrence as u8 {
                identity = target;
            } else {
                remove_revision(txn, target, key, stored.valid_from)?;
            }
        }
        for entry in incoming.extract_if((key, FIRST_SOURCE)..=(key, LAST_SOURCE), |_, _| true)? {
            let (edge, kind) = entry?;
            let (_, other) = edge.value();
            links.remove(other)?;
            if kind.value() == OccurrenceLinkKind::SameOccurrence as u8 {
                detach(txn, other, key)?;
            } else {
                remove_revision(txn, key, other, load_header(txn, other)?.valid_from)?;
            }
        }
        for (entity, role, predicate, validity) in take_source_postings(txn, key)? {
            remove_member(txn, ((entity, role, &predicate), validity, identity), key)?;
        }
        update_distinct(txn, key, identity, &stored, false)?;
    }
    Ok(())
}

fn remove_revision(
    txn: &StatementWriteTransaction,
    target: SourceKey,
    revision: SourceKey,
    valid_from: u64,
) -> StorageResult<()> {
    txn.open_table(REVISIONS)?
        .remove((target, valid_from, revision))?;
    if let Some(raw) = txn.open_table(HEADERS)?.get(target)? {
        if !has_revision(txn, target)? {
            update_distinct(txn, target, target, &header(raw.value())?, true)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrenceValidity {
    pub from_unix_nanos: u64,
    pub until_unix_nanos: Option<u64>,
}

pub fn occurrence_validity(
    txn: &redb::ReadTransaction,
    source: MemoryId,
    local_id: u16,
) -> StorageResult<Option<OccurrenceValidity>> {
    let headers = match txn.open_table(HEADERS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let key = (source.to_be_bytes(), local_id);
    let Some(raw) = headers.get(key)? else {
        return Ok(None);
    };
    let version = header(raw.value())?;
    let revision = match txn.open_table(REVISIONS) {
        Ok(table) => table
            .range((key, 0, FIRST_SOURCE)..=(key, u64::MAX, LAST_SOURCE))?
            .next()
            .transpose()?
            .map(|(entry, _)| entry.value().1),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    Ok(Some(OccurrenceValidity {
        from_unix_nanos: version.valid_from,
        until_unix_nanos: if version.kind == OccurrenceKind::Occurrence {
            version.end
        } else {
            [version.end, revision].into_iter().flatten().min()
        },
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrencePeer {
    pub source: MemoryId,
    pub local_id: u16,
}

#[derive(Debug)]
pub struct OccurrencePeers {
    pub peers: Vec<OccurrencePeer>,
    pub visited: usize,
    pub complete: bool,
}

/// Follow a canonical occurrence to directly cited reports, charging every inspected edge.
pub fn occurrence_peers(
    txn: &redb::ReadTransaction,
    source: MemoryId,
    local_id: u16,
    budget: usize,
) -> StorageResult<OccurrencePeers> {
    let mut result = OccurrencePeers {
        peers: Vec::new(),
        visited: 0,
        complete: false,
    };
    let budget = budget.min(MAX_OCCURRENCE_LOOKUP);
    let key = (source.to_be_bytes(), local_id);
    let table = match txn.open_table(INCOMING) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            result.complete = true;
            return Ok(result);
        }
        Err(error) => return Err(error.into()),
    };
    let mut entries = table.range((key, FIRST_SOURCE)..=(key, LAST_SOURCE))?;
    while result.visited < budget {
        let Some(entry) = entries.next() else {
            result.complete = true;
            break;
        };
        let (key, kind) = entry?;
        result.visited += 1;
        if kind.value() == OccurrenceLinkKind::SameOccurrence as u8 {
            let (_, (source, local_id)) = key.value();
            result.peers.push(OccurrencePeer {
                source: MemoryId::from_be_bytes(source),
                local_id,
            });
        }
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccurrencePosting {
    pub source: MemoryId,
    pub local_id: u16,
    pub identity_source: MemoryId,
    pub identity_local_id: u16,
    pub valid_from_unix_nanos: u64,
    /// The related entity for a state member.
    pub object: Option<EntityId>,
}

#[derive(Debug)]
pub struct OccurrencePage {
    pub postings: Vec<OccurrencePosting>,
    /// The materialized dimension total for a distinct lookup.
    pub count: Option<u64>,
    pub visited: usize,
    pub complete: bool,
}

/// Read a bounded role-qualified prefix from an already pinned generation.
pub fn occurrence_postings(
    txn: &redb::ReadTransaction,
    entity: EntityId,
    role: OccurrenceRole,
    predicate: &str,
    through_unix_nanos: u64,
    limit: usize,
) -> StorageResult<OccurrencePage> {
    let table = match txn.open_table(POSTINGS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Ok(OccurrencePage {
                postings: Vec::new(),
                count: None,
                visited: 0,
                complete: true,
            });
        }
        Err(error) => return Err(error.into()),
    };
    let members = txn.open_table(MEMBERS)?;
    let dimension = (entity.to_bytes(), role as u8, predicate);
    let mut entries =
        table.range((dimension, 0, FIRST_SOURCE)..=(dimension, through_unix_nanos, LAST_SOURCE))?;
    let limit = limit.min(MAX_OCCURRENCE_LOOKUP);
    let mut postings = Vec::with_capacity(limit);
    for entry in entries.by_ref().take(limit) {
        let (key, _) = entry?;
        let key = key.value();
        let (_, valid_from_unix_nanos, (identity_source, identity_local_id)) = key;
        let (member, _) = members
            .range((key, FIRST_SOURCE)..=(key, LAST_SOURCE))?
            .next()
            .transpose()?
            .ok_or_else(corruption)?;
        let (_, (source, local_id)) = member.value();
        postings.push(OccurrencePosting {
            source: MemoryId::from_be_bytes(source),
            local_id,
            identity_source: MemoryId::from_be_bytes(identity_source),
            identity_local_id,
            valid_from_unix_nanos,
            object: None,
        });
    }
    let visited = postings.len();
    let complete = visited < limit;
    Ok(OccurrencePage {
        postings,
        count: None,
        visited,
        complete,
    })
}

/// Read the materialized total and a bounded page of its distinct members.
pub fn occurrence_distinct(
    txn: &redb::ReadTransaction,
    holder: EntityId,
    role: OccurrenceRole,
    predicate: &str,
    object_type: Option<&str>,
    limit: usize,
) -> StorageResult<OccurrencePage> {
    let dimension = (
        (holder.to_bytes(), role as u8, predicate),
        object_type.unwrap_or(""),
    );
    let limit = limit.min(MAX_OCCURRENCE_LOOKUP);
    let counts = match txn.open_table(DISTINCT_COUNTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Ok(OccurrencePage {
                postings: Vec::new(),
                count: Some(0),
                visited: 0,
                complete: true,
            });
        }
        Err(error) => return Err(error.into()),
    };
    let count = counts.get(dimension)?.map_or(0, |value| value.value());
    let members = txn.open_table(DISTINCT_MEMBERS)?;
    let mut postings = Vec::with_capacity(limit);
    for entry in members
        .range((dimension, false, FIRST_SOURCE)..=(dimension, true, LAST_SOURCE))?
        .take(limit)
    {
        let (member, version) = entry?;
        let (_, by_entity, (id, sub_id)) = member.value();
        let (valid_from_unix_nanos, (source, local_id)) = version.value();
        let (identity_source, identity_local_id) = if by_entity {
            (source, local_id)
        } else {
            (id, sub_id)
        };
        postings.push(OccurrencePosting {
            source: MemoryId::from_be_bytes(source),
            local_id,
            identity_source: MemoryId::from_be_bytes(identity_source),
            identity_local_id,
            valid_from_unix_nanos,
            object: by_entity.then(|| EntityId::from_bytes(id)),
        });
    }
    let visited = postings.len();
    Ok(OccurrencePage {
        postings,
        count: Some(count),
        visited,
        complete: visited as u64 == count,
    })
}

/// One source record and its role-qualified index dimensions.
pub struct OccurrenceSeed {
    pub kind: OccurrenceKind,
    pub evidence: SourceSpan,
    pub roles: Vec<ResolvedOccurrenceRole>,
    pub local_id: u16,
    pub canonical: OccurrencePeer,
    pub predicate: String,
}

pub fn occurrence_seeds(
    txn: &redb::ReadTransaction,
    source: MemoryId,
    limit: usize,
) -> StorageResult<Vec<OccurrenceSeed>> {
    let headers = match txn.open_table(HEADERS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let links = match txn.open_table(LINKS) {
        Ok(table) => Some(table),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let rows = headers.range(key_range(source.to_be_bytes()))?;
    rows.take(limit.min(MAX_OCCURRENCE_RECORDS))
        .map(|entry| {
            let (key, value) = entry?;
            let key = key.value();
            let record = header(value.value())?;
            let link = match &links {
                Some(table) => table.get(key)?,
                None => None,
            };
            let (canonical_source, canonical_local_id) = link
                .map(|link| link.value())
                .filter(|(_, kind)| *kind == OccurrenceLinkKind::SameOccurrence as u8)
                .map_or(key, |(target, _)| target);
            Ok(OccurrenceSeed {
                local_id: key.1,
                canonical: OccurrencePeer {
                    source: MemoryId::from_be_bytes(canonical_source),
                    local_id: canonical_local_id,
                },
                predicate: record.predicate,
                kind: record.kind,
                evidence: record.evidence,
                roles: record.roles,
            })
        })
        .collect()
}

/// Find an unambiguous typed name using bounded canonical and alias index probes.
pub fn occurrence_named_entity(
    txn: &redb::ReadTransaction,
    keys: &dyn crate::NameTagKey,
    scope: crate::RowScope,
    name: &str,
    budget: usize,
) -> StorageResult<(Option<EntityId>, usize, bool)> {
    use crate::tables::entity::{ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE};
    use crate::tables::entity_type::ENTITY_TYPES_TABLE;

    let types = match txn.open_table(ENTITY_TYPES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok((None, 0, true)),
        Err(error) => return Err(error.into()),
    };
    const TYPE_LIMIT: u64 = 32;
    if types.len()? > TYPE_LIMIT {
        return Ok((None, 0, true));
    }
    let names = txn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let aliases = match txn.open_table(ENTITY_ALIAS_TAGS_TABLE) {
        Ok(table) => Some(table),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let normalized = crate::entity::ops::normalize_name(name);
    let mut found = None;
    let mut visited = 0;
    for entry in types.iter()? {
        let (kind, _) = entry?;
        let kind = kind.value();
        let tag = keys
            .name_tag(kind.into(), &normalized)
            .map_err(crate::SpaceDerivationError::Seal)?;
        let prefix = (scope.namespace_id, scope.space_id_bytes, kind, tag);
        if visited == budget {
            return Ok((None, visited, false));
        }
        let canonical = names.get(prefix)?.map(|entry| entry.value());
        visited += usize::from(canonical.is_some());
        let (ns, space, kind, tag) = prefix;
        let alias_range = (ns, space, kind, tag, [0; 16])..=(ns, space, kind, tag, [255; 16]);
        let alias = if let Some(aliases) = &aliases {
            let mut matches = aliases.range(alias_range)?;
            if visited == budget {
                return Ok((None, visited, false));
            }
            let alias = matches.next().transpose()?.map(|(key, _)| key.value().4);
            if alias.is_some() {
                visited += 1;
                if visited == budget {
                    return Ok((None, visited, false));
                }
                if matches.next().transpose()?.is_some() {
                    return Ok((None, visited + 1, true));
                }
            }
            alias
        } else {
            None
        };
        for id in canonical.into_iter().chain(alias) {
            if found.is_some_and(|previous| previous != id) {
                return Ok((None, visited, true));
            }
            found = Some(id);
        }
    }
    Ok((found.map(EntityId::from_bytes), visited, true))
}

/// Inspect the untyped aggregate dimensions of an explicitly named holder.
/// Every returned entry consumes a visit, including typed dimensions skipped by the caller.
pub fn occurrence_holder_dimensions(
    txn: &redb::ReadTransaction,
    entity: EntityId,
    limit: usize,
) -> StorageResult<Vec<Option<(OccurrenceRole, String)>>> {
    let table = match txn.open_table(DISTINCT_COUNTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let id = entity.to_bytes();
    let rows =
        table.range(((id, 0, ""), "")..=((id, u8::MAX, LAST_DIMENSION.2), LAST_DIMENSION.2))?;
    rows.take(limit.min(MAX_OCCURRENCE_LOOKUP))
        .map(|entry| {
            let (key, _) = entry?;
            let ((_, role, predicate), object_type) = key.value();
            let role = [
                OccurrenceRole::Actor,
                OccurrenceRole::Participant,
                OccurrenceRole::Experiencer,
                OccurrenceRole::Recipient,
                OccurrenceRole::Patient,
                OccurrenceRole::Theme,
                OccurrenceRole::Origin,
                OccurrenceRole::Destination,
                OccurrenceRole::Beneficiary,
                OccurrenceRole::Instrument,
                OccurrenceRole::Place,
                OccurrenceRole::Occasion,
            ]
            .get(usize::from(role))
            .copied()
            .ok_or_else(corruption)?;
            Ok(object_type.is_empty().then(|| (role, predicate.to_owned())))
        })
        .collect()
}

pub fn has_occurrence_index(txn: &redb::ReadTransaction) -> StorageResult<bool> {
    match txn.open_table(HEADERS) {
        Ok(table) => Ok(!table.is_empty()?),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(false),
        Err(error) => Err(error.into()),
    }
}
