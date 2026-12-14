//! Source-local occurrence assertions and generation-local role postings.

mod events;

pub use events::{
    corroborated_event, event_postings, event_time_postings, forget_event_fact,
    forget_event_source, publish_event, restore_event_source, withdraw_event_source, EventLookup,
    EventPosting, EventPostingCursor, EventPostingPage, EventPostingStart, EventProjection,
    EventTimeSource, EventWitness,
};

use brain_core::{EntityId, MemoryId};
use redb::{ReadableTable, ReadableTableMetadata, TableDefinition};
use serde::{Deserialize, Serialize};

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
    speaker: Option<String>,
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
            speaker: None,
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

    pub fn with_speaker(mut self, speaker: Option<&str>) -> Self {
        self.speaker = speaker.map(str::to_owned);
        self
    }

    pub fn reporter_name<'a>(&'a self, turn: &'a str) -> Option<&'a str> {
        self.speaker
            .as_deref()
            .or_else(|| self.reporter?.text(turn))
    }

    pub fn role_name<'a>(&'a self, turn: &'a str, span: SourceSpan) -> Option<&'a str> {
        span.text(turn)
            .map(|quote| crate::space_derivation::bind_turn_speaker(quote, self.speaker.as_deref()))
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

impl OccurrenceCitation {
    pub fn resolve(&self, turn: &str) -> Result<ResolvedOccurrenceCitation, CandidateRefusal> {
        Ok(ResolvedOccurrenceCitation {
            kind: self.kind,
            source: self.source,
            span: SourceSpan::locate(turn, &self.quote)?,
        })
    }
}

#[derive(Clone, Copy)]
pub struct ResolvedOccurrenceCitation {
    kind: OccurrenceLinkKind,
    source: [u8; 16],
    span: SourceSpan,
}

/// A validated assertion and the entity ordinals supported by its cited roles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OccurrenceProjection {
    assertion: OccurrenceAssertion,
    bindings: Vec<(OccurrenceRole, u16, SourceSpan)>,
}

impl OccurrenceProjection {
    pub fn new(
        assertion: OccurrenceAssertion,
        turn: &str,
        mut resolve: impl FnMut(&str) -> Option<u16>,
    ) -> Self {
        let bindings = assertion
            .roles
            .iter()
            .filter_map(|(role, span)| {
                assertion
                    .role_name(turn, *span)
                    .and_then(&mut resolve)
                    .map(|ordinal| (*role, ordinal, *span))
            })
            .collect();
        Self {
            assertion,
            bindings,
        }
    }

    pub fn assertion(&self) -> &OccurrenceAssertion {
        &self.assertion
    }

    pub fn bindings(&self) -> &[(OccurrenceRole, u16, SourceSpan)] {
        &self.bindings
    }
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

impl AssertionHeader {
    fn compatible(&self, candidate: &Self, citation: ResolvedOccurrenceCitation) -> bool {
        let matching_role = self.roles.iter().any(|prior| {
            candidate
                .roles
                .iter()
                .any(|role| prior.role == role.role && prior.entity == role.entity)
        });
        if !matching_role
            || self.predicate != candidate.predicate
            || self.kind != candidate.kind
            || !self.evidence.overlaps(citation.span)
        {
            return false;
        }
        match citation.kind {
            OccurrenceLinkKind::SameOccurrence => {
                self.kind == OccurrenceKind::Occurrence
                    && self.polarity == OccurrencePolarity::Affirmed
                    && candidate.polarity == OccurrencePolarity::Affirmed
                    && self
                        .end
                        .zip(candidate.start)
                        .is_none_or(|(end, start)| end >= start)
                    && candidate
                        .end
                        .zip(self.start)
                        .is_none_or(|(end, start)| end >= start)
            }
            OccurrenceLinkKind::Revises => {
                self.kind != OccurrenceKind::Occurrence && self.valid_from < candidate.valid_from
            }
        }
    }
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

fn find_link(
    txn: &StatementWriteTransaction,
    citation: ResolvedOccurrenceCitation,
    candidate: &AssertionHeader,
) -> StorageResult<Option<(SourceKey, u64)>> {
    let headers = txn.open_table(HEADERS)?;
    let links = txn.open_table(LINKS)?;
    let mut target = None;
    for entry in headers.range(key_range(citation.source))? {
        let (key, bytes) = entry?;
        let prior = header(bytes.value())?;
        if prior.compatible(candidate, citation) {
            if target.is_some()
                || (citation.kind == OccurrenceLinkKind::SameOccurrence
                    && links.get(key.value())?.is_some())
            {
                return Ok(None);
            }
            target = Some((key.value(), prior.valid_from));
        }
    }
    Ok(target)
}

pub fn publish(
    txn: &StatementWriteTransaction,
    source: MemoryId,
    assertion: &OccurrenceAssertion,
    sealed: &[u8],
    observed_at: u64,
    roles: impl IntoIterator<Item = ResolvedOccurrenceRole>,
    citation: Option<ResolvedOccurrenceCitation>,
) -> StorageResult<()> {
    let source = (source.to_be_bytes(), assertion.local_id());
    let start = assertion.time().and_then(|time| time.start_unix_nanos);
    let end = assertion.time().and_then(|time| match time.kind {
        TemporalKind::Point => time.start_unix_nanos,
        _ => time.end_unix_nanos,
    });
    let candidate = AssertionHeader {
        predicate: assertion.predicate().to_owned(),
        kind: assertion.kind,
        polarity: assertion.polarity,
        evidence: assertion.evidence(),
        valid_from: start.unwrap_or(observed_at),
        start,
        end,
        roles: roles.into_iter().collect(),
    };

    let mut identity = source;
    let mut validity = candidate.valid_from;
    if let Some(citation) = citation {
        if let Some((target, target_validity)) = find_link(txn, citation, &candidate)? {
            let kind = citation.kind as u8;
            txn.open_table(LINKS)?.insert(source, (target, kind))?;
            txn.open_table(INCOMING)?.insert((target, source), kind)?;
            if citation.kind == OccurrenceLinkKind::SameOccurrence {
                identity = target;
                validity = target_validity;
            } else {
                if !has_revision(txn, target)? {
                    let prior = load_header(txn, target)?;
                    update_distinct(txn, target, target, &prior, false)?;
                }
                txn.open_table(REVISIONS)?
                    .insert((target, candidate.valid_from, source), ())?;
            }
        }
    }
    let encoded = serde_json::to_vec(&candidate).map_err(|_| corruption())?;
    txn.open_table(HEADERS)?
        .insert(source, encoded.as_slice())?;
    txn.open_table(ASSERTIONS)?.insert(source, sealed)?;
    update_distinct(txn, source, identity, &candidate, true)?;
    if !assertion.is_asserted_occurrence() {
        return Ok(());
    }

    let mut reverse = txn.open_table(SOURCE_POSTINGS)?;
    for role in &candidate.roles {
        let dimension = (
            role.entity.to_bytes(),
            role.role as u8,
            candidate.predicate.as_str(),
        );
        if reverse.insert((source, dimension, validity), ())?.is_none() {
            add_member(txn, (dimension, validity, identity), source)?;
        }
    }
    Ok(())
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

/// Return the prior source span of a uniquely linked occurrence.
pub fn linked_occurrence_citation(
    txn: &redb::WriteTransaction,
    source: MemoryId,
    span: SourceSpan,
) -> StorageResult<Option<(MemoryId, SourceSpan)>> {
    let headers = txn.open_table(HEADERS)?;
    let links = txn.open_table(LINKS)?;
    let mut found = None;
    for entry in headers
        .range(key_range(source.to_be_bytes()))?
        .take(MAX_OCCURRENCE_RECORDS + 1)
    {
        let (key, raw) = entry?;
        if header(raw.value())?.evidence != span {
            continue;
        }
        let Some(link) = links.get(key.value())? else {
            continue;
        };
        let (target, kind) = link.value();
        if kind != OccurrenceLinkKind::SameOccurrence as u8 {
            continue;
        }
        let Some(prior) = headers.get(target)? else {
            continue;
        };
        let candidate = (
            MemoryId::from_be_bytes(target.0),
            header(prior.value())?.evidence,
        );
        if found.is_some_and(|prior| prior != candidate) {
            return Ok(None);
        }
        found = Some(candidate);
    }
    Ok(found)
}

pub fn forget(txn: &StatementWriteTransaction, source: MemoryId, hard: bool) -> StorageResult<()> {
    withdraw_event_source(txn, source, hard)?;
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
