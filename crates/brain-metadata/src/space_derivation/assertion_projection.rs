use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    io::{self, Cursor, Write},
};

use brain_core::nodes::relation::RelationRole;
use brain_core::{
    nodes::{
        assertion_derivation::{
            AdmissionReason, AssertionPredicateDef, AssertionRowRef, AssertionSetRows,
            CandidateSourceRole, MAX_DERIVATION_CANDIDATES,
        },
        statement::{StatementObject, StatementValue},
        Assertion, AttributionAgent, Citation, CitedValue, EntityKind, PredicateResolution,
        Quantity, QuantityOf, QuantityValue, Role, StructuralSlot, Value, STATED_TIME_VALUE,
    },
    time::{Span, TimePoint},
    EntityId, EntityTypeId, PredicateId, RelationTypeId,
};
use brain_storage::wal::payload::MAX_DERIVATION_RECORD_BYTES;
use serde::{Deserialize, Serialize};

mod possessor;

use super::admission_bind::{BoundCandidate, ResolvedAlias};
use crate::assertion_ports::{
    prepare_effects, AdmissionInput, OwnerRefusal, PreparedAssertionEffects,
};
use crate::space_assertion::{
    entity, entity_links, fillers, subject_entity, validate_assertion_citations,
};

#[derive(Clone, Serialize, Deserialize)]
pub struct EntityCreation {
    pub entity_type: EntityTypeId,
    pub spelling: String,
    /// The kind the creating evidence's referent label gives the entity;
    /// fixed for the entity's lifetime.
    pub kind: Option<EntityKind>,
    /// Entities the spelling, a part of each of their names, could also
    /// designate: proposed for merging with the new entity.
    pub candidates: Vec<EntityId>,
}

#[derive(Serialize, Deserialize)]
pub struct MentionEffect<'a> {
    pub entity: EntityId,
    pub role: Option<u8>,
    pub provenance: MentionCitation,
    pub text: Cow<'a, str>,
    pub creation: Option<Cow<'a, EntityCreation>>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum MentionCitation {
    Span(Span),
    Creator,
    PrimaryAudience,
}

/// The predicate a projected statement is filed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectedPredicate {
    /// The active schema's declared predicate.
    Declared(PredicateId),
    /// The assertion's open sense; the owner files it under the space's open
    /// predicate for that base form and definition.
    Open,
    /// The property of the subject the open assertion states a value of; the
    /// owner files it under the space's predicate for that property name.
    Property,
}

#[derive(Serialize, Deserialize)]
pub struct StatementEffect {
    pub subject: EntityId,
    pub predicate: ProjectedPredicate,
    pub object: StatementObject,
}

/// The relation type a projected edge carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectedRelation {
    /// The relation type the declared predicate names.
    Declared(RelationTypeId),
    /// The system `related_to` type labelled with the assertion's predicate
    /// surface, definition and the role the target fills.
    Related(RelationRole),
}

#[derive(Serialize, Deserialize)]
pub struct EdgeEffect {
    /// The edge's identity among the assertion's projections: the linking
    /// filler's position, or none for the declared relation.
    pub ordinal: Option<u32>,
    pub relation: ProjectedRelation,
    pub from: EntityId,
    pub to: EntityId,
}

/// Every effect in the row inherits the assertion's evidence, time and
/// qualifications: its statement and its edges are dated by the one validity
/// the owner derives from the assertion and its reference instant.
#[derive(Serialize, Deserialize)]
pub struct AssertionEffects<'a> {
    ordinal: u32,
    /// The instant the fact's relative times resolve against (its covering
    /// said-at, else the memory's recorded ingestion time), when it is one.
    /// A property value whose fact cites no time holds from this instant.
    pub reference_unix_nanos: Option<u64>,
    pub mentions: Vec<MentionEffect<'a>>,
    pub aliases: Cow<'a, [ResolvedAlias]>,
    pub statement: Option<StatementEffect>,
    pub edges: Vec<EdgeEffect>,
}

/// The sealed assertion supplies roles, time and qualifications to each effect.
pub struct ReplayAssertionEffects<'a> {
    pub row: AssertionRowRef<'a>,
    pub effects: AssertionEffects<'static>,
}

impl<'a> ReplayAssertionEffects<'a> {
    pub fn search_document(&self) -> Option<(&'a str, Span)> {
        let assertion = self.row.assertion();
        crate::statement::embed_text::assertion_text(assertion, super::MAX_DERIVED_TEXT_BYTES)
    }
}

pub struct ReplayEffects<'a> {
    pub assertions: Vec<ReplayAssertionEffects<'a>>,
}

/// Refused candidates must be accounted for before the owner can seal the generation.
pub fn project_assertions(
    input: &AdmissionInput<'_>,
    candidates: &[BoundCandidate],
    creations: &BTreeMap<EntityId, EntityCreation>,
    max_bytes: usize,
) -> Result<PreparedAssertionEffects, OwnerRefusal> {
    if candidates.len() > MAX_DERIVATION_CANDIDATES {
        return Err(OwnerRefusal::EffectsLimit);
    }

    let mut writer = EffectsWriter {
        bytes: Vec::new(),
        max_bytes: max_bytes.min(MAX_DERIVATION_RECORD_BYTES),
    };
    let mut previous = None;
    let mut created = HashSet::new();
    for candidate in candidates {
        let assertion = candidate.assertion();
        let ordinal = assertion.id();
        if assertion.schema_generation() != input.schema_generation_id()
            || previous.is_some_and(|last| last >= ordinal)
        {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        previous = Some(ordinal);
        let effects =
            project_row(input, candidate, creations, &mut created).map_err(|refusal| {
                OwnerRefusal::Projection {
                    ordinal,
                    reason: refusal,
                }
            })?;
        ciborium::into_writer(&effects, &mut writer).map_err(|_| OwnerRefusal::EffectsLimit)?;
    }
    prepare_effects(input, writer.bytes.into_boxed_slice(), writer.max_bytes)
}

fn project_row<'a>(
    input: &AdmissionInput<'a>,
    candidate: &'a BoundCandidate,
    creations: &'a BTreeMap<EntityId, EntityCreation>,
    created: &mut HashSet<EntityId>,
) -> Result<AssertionEffects<'a>, AdmissionReason> {
    let assertion = candidate.assertion();
    validate_assertion_citations(assertion, input.text())
        .map_err(|_| AdmissionReason::InvalidCitation)?;

    let mut mentions = Vec::new();
    let mut mention = |entity, role: Option<StructuralSlot>, citation| {
        let (provenance, text) = match citation {
            Citation::Span(span) => (
                MentionCitation::Span(span),
                match candidate.mention_name(span) {
                    Some(name) => name,
                    None => cited_text(span, input.text())?,
                },
            ),
            Citation::Creator => (
                MentionCitation::Creator,
                input
                    .source_identity(CandidateSourceRole::Creator, assertion.span())
                    .ok_or(AdmissionReason::InvalidCitation)?,
            ),
            Citation::PrimaryAudience => (
                MentionCitation::PrimaryAudience,
                input
                    .source_identity(CandidateSourceRole::Audience, assertion.span())
                    .ok_or(AdmissionReason::InvalidCitation)?,
            ),
            Citation::Inferred => return Err(AdmissionReason::InvalidCitation),
        };
        mentions.push(MentionEffect {
            entity,
            role: role.map(|slot| slot as u8),
            provenance,
            text: Cow::Borrowed(text),
            creation: creations
                .get(&entity)
                .filter(|_| created.insert(entity))
                .map(Cow::Borrowed),
        });
        Ok(())
    };
    for (slot, filler) in fillers(assertion) {
        match &filler.value {
            Value::Entity { id, .. } => mention(*id, Some(slot), filler.citation)?,
            Value::Quantity(quantity) => {
                if let (Some(QuantityOf::Entity(id)), Some(span)) =
                    (quantity.of(), quantity.spans().of)
                {
                    mention(*id, Some(slot), Citation::Span(span))?;
                }
            }
            _ => {}
        }
    }
    for step in assertion.attribution() {
        if let (AttributionAgent::Entity(id), Some(span)) = (&step.agent, step.span) {
            mention(*id, None, Citation::Span(span))?;
        }
    }

    let (statement, edges) = match assertion
        .predicate()
        .map(|predicate| predicate.resolution())
    {
        _ if assertion.nested() => (None, Vec::new()),
        Some(PredicateResolution::Declared(id)) => {
            let predicate = input
                .schema()
                .predicate(id)
                .ok_or(AdmissionReason::InvalidRoleShape)?;
            project_predicate(predicate, assertion, input.text())?
        }
        Some(PredicateResolution::Open) => project_open(assertion, input.text())?,
        None => (None, Vec::new()),
    };
    // Only a fact the source asserts as holding files a statement.
    let statement = statement.filter(|_| assertion.modality().is_asserted());
    let reference_unix_nanos = input
        .reference_time_for(assertion.span())
        .and_then(|reference| match reference.at().value() {
            TimePoint::Instant(nanos) => u64::try_from(nanos).ok(),
            TimePoint::Civil(_) => None,
        });
    Ok(AssertionEffects {
        ordinal: assertion.id(),
        reference_unix_nanos,
        mentions,
        aliases: Cow::Borrowed(candidate.aliases()),
        statement,
        edges,
    })
}

/// A declared predicate projects its statement and declared edge from its
/// bound roles; every other entity link of the subject projects a labelled
/// `related_to` edge.
fn project_predicate(
    predicate: &AssertionPredicateDef,
    assertion: &Assertion,
    text: &str,
) -> Result<(Option<StatementEffect>, Vec<EdgeEffect>), AdmissionReason> {
    let bound_role = |ordinal: usize| {
        let role = predicate.roles.get(ordinal)?;
        projected_filler(fillers(assertion).filter_map(|(slot, filler)| {
            (slot == role.structural_slot() && filler.schema_role.as_deref() == Some(&*role.name))
                .then_some(filler)
        }))
    };
    // A declared relation binds its endpoints by role; otherwise the subject
    // is the one entity `subject_entity` names for every projection.
    let (subject, object) = if let Some(relation) = predicate.relation {
        (
            bound_role(usize::from(relation.from_role.ordinal())).and_then(entity),
            bound_role(usize::from(relation.to_role.ordinal())),
        )
    } else {
        (
            subject_entity(assertion),
            slot_filler(assertion, StructuralSlot::Object),
        )
    };
    let declared = predicate
        .relation
        .zip(subject)
        .zip(object.and_then(entity))
        .filter(|((_, from), to)| from != to)
        .map(|((relation, from), to)| EdgeEffect {
            ordinal: None,
            relation: ProjectedRelation::Declared(relation.relation_type),
            from,
            to,
        });
    let mut edges = related_edges(assertion, |from, to| {
        declared
            .as_ref()
            .is_some_and(|edge| (edge.from, edge.to) == (from, to))
    })?;
    edges.splice(0..0, declared);
    let statement = subject
        .zip(object)
        .and_then(|(subject, object)| Some((subject, object_about(subject, object, text)?)))
        .map(|(subject, object)| StatementEffect {
            subject,
            predicate: ProjectedPredicate::Declared(predicate.id),
            object,
        });
    Ok((statement, edges))
}

/// An open sense projects a statement about its entity subject (the one
/// [`subject_entity`] names) and a labelled `related_to` edge to every entity
/// link of that subject.
///
/// A fact that only names its subject by an unnamed possessor and a relational
/// noun ("my sister Leah", "Tomás is my uncle") projects no statement: the
/// possessor is no value of the subject.
///
/// The statement's value is what the fact states its subject arrives at or
/// holds ([`stated_value`]); a fact that states none gives the time it cites
/// ("the standup is at 9:30", "Mia called yesterday"), and a fact citing no
/// time gives no statement. A fact's time is never its value while the fact
/// states a participant or an amount.
///
/// An assertion that states the value of a property of its subject files its
/// statement under that property instead of its sense, so every value of one
/// property of one subject meets in one cell whatever verb stated it. The
/// value is typed so two statements of one value compare equal however the
/// source wrote it (see [`stated_value`]).
fn project_open(
    assertion: &Assertion,
    text: &str,
) -> Result<(Option<StatementEffect>, Vec<EdgeEffect>), AdmissionReason> {
    let edges = related_edges(assertion, |_, _| false)?;
    let Some(subject) = subject_entity(assertion) else {
        return Ok((None, edges));
    };
    let property = assertion.property().is_some();
    let predicate = if property {
        ProjectedPredicate::Property
    } else {
        ProjectedPredicate::Open
    };
    if possessor::names_subject_by_possessor(assertion, text) {
        tracing::debug!(
            ordinal = assertion.id(),
            "a possessor phrase names the subject: no statement"
        );
        return Ok((None, edges));
    }
    let statement = stated_value(assertion, subject, text, property)
        .or_else(|| cited_time(assertion))
        .map(|object| StatementEffect {
            subject,
            predicate,
            object,
        });
    Ok((statement, edges))
}

/// One `related_to` edge from the entity subject to each entity link the
/// caller has not already projected under a declared type.
fn related_edges(
    assertion: &Assertion,
    declared: impl Fn(EntityId, EntityId) -> bool,
) -> Result<Vec<EdgeEffect>, AdmissionReason> {
    let Some(from) = subject_entity(assertion) else {
        return Ok(Vec::new());
    };
    Ok(entity_links(assertion, from)
        .map_err(|_| AdmissionReason::InvalidRoleShape)?
        .into_iter()
        .filter(|link| !declared(from, link.entity))
        .map(|link| EdgeEffect {
            ordinal: Some(link.ordinal),
            relation: ProjectedRelation::Related(link.role),
            from,
            to: link.entity,
        })
        .collect())
}

/// The value a fact states for its subject, in this order:
/// - the destination of a transition, where it ends ("Leah moved from Boston
///   to Denver" → Denver; "Acme cut the renewal to $45,000" → $45,000);
/// - its object ("Mia adopted a cat" → a cat; "T-12 reads 36.1 C" → 36.1 C);
/// - the recipient or another participant ("Mia called Ana" → Ana);
/// - its stated amount ("the run took 5 hours" → 5 hours);
/// - a time it states as a value rather than as when it holds ("the standup
///   moves to 10:00" → T10:00).
///
/// A property value is typed so two statements of one value compare equal
/// however the source wrote it: a quantity reads as its canonical amount and
/// unit (sensor "T-12 now reads 36.10 C" → `36.1 C`; contract "the renewal
/// drops to $45,000 per year" → `45000 $`); any other value reads a quantity
/// as its cited text. A filler that is the subject's own entity reads as the
/// words cited for it ([`object_about`]). The origin of a transition is where
/// it started, never the value its subject holds.
fn stated_value(
    assertion: &Assertion,
    subject: EntityId,
    text: &str,
    property: bool,
) -> Option<StatementObject> {
    if let Some(stated) = stated_time_value(assertion) {
        return Some(stated);
    }
    let value = |filler: &CitedValue| match &filler.value {
        Value::Quantity(quantity) if property => Some(quantity_text(quantity)),
        _ => object_about(subject, filler, text),
    };
    [
        StructuralSlot::Destination,
        StructuralSlot::Object,
        StructuralSlot::Recipient,
        StructuralSlot::Participant,
    ]
    .into_iter()
    .find_map(|slot| slot_filler(assertion, slot).and_then(value))
    .or_else(|| {
        fillers(assertion).find_map(|(slot, filler)| match (&filler.value, slot) {
            (Value::Quantity(_), StructuralSlot::Quantity) => value(filler),
            _ => None,
        })
    })
    .or_else(|| {
        fillers(assertion).find_map(|(slot, filler)| match (&filler.value, slot) {
            (Value::Time(time), StructuralSlot::Qualifiers) if time.span().is_some() => time
                .value()
                .map(canonical_time)
                .or_else(|| time.text().map(str::to_owned))
                .map(|value| StatementObject::Value(StatementValue::Text(value))),
            _ => None,
        })
    })
}

/// The time a fact states as its value (its `value` qualifier), typed so
/// two statements of one time compare equal however the source wrote it:
/// "7:30", "07:30" and "half past seven" → `T07:30`; "10 Uhr" and "10:00" →
/// `T10:00`.
fn stated_time_value(assertion: &Assertion) -> Option<StatementObject> {
    assertion.roles().iter().find_map(|role| match role {
        Role::Qualifier { label, value } if &**label == STATED_TIME_VALUE => match &value.value {
            Value::Time(time) => time
                .value()
                .map(|value| StatementObject::Value(StatementValue::Text(canonical_time(value)))),
            _ => None,
        },
        _ => None,
    })
}

/// One time of day in the single form two equal times share: `Thh:mm`, with
/// seconds only when they are not zero (`T7:30` → `T07:30`, `T10` →
/// `T10:00`, `T10:00:00` → `T10:00`). Any other value (a date, a period, a
/// zoned time) is kept as resolved.
#[must_use]
pub fn canonical_time(value: &str) -> String {
    let Some(clock) = value.strip_prefix('T') else {
        return value.to_owned();
    };
    let mut parts = clock.split(':');
    let field = |part: Option<&str>| {
        part.filter(|part| {
            (1..=2).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_digit())
        })
        .and_then(|part| part.parse::<u8>().ok())
    };
    let (hour, minute, second, rest) = (parts.next(), parts.next(), parts.next(), parts.next());
    let (Some(hour), None) = (field(hour), rest) else {
        return value.to_owned();
    };
    let minute = match minute {
        None => 0,
        Some(minute) => match field(Some(minute)) {
            Some(minute) => minute,
            None => return value.to_owned(),
        },
    };
    let second = match second {
        None => 0,
        Some(second) => match field(Some(second)) {
            Some(second) => second,
            None => return value.to_owned(),
        },
    };
    if hour > 24 || minute > 59 || second > 60 {
        return value.to_owned();
    }
    if second == 0 {
        format!("T{hour:02}:{minute:02}")
    } else {
        format!("T{hour:02}:{minute:02}:{second:02}")
    }
}

/// Whether a projected statement's value is the very time its fact cites
/// ("the filing deadline is March 3" with time March 3): such a time says
/// what the value is, never when the claim holds.
#[must_use]
pub fn value_is_cited_time(assertion: &Assertion, object: &StatementObject) -> bool {
    let (Some(time), StatementObject::Value(StatementValue::Text(value))) =
        (assertion.time(), object)
    else {
        return false;
    };
    if time.span().is_none() {
        return false;
    }
    time.value()
        .is_some_and(|cited| canonical_time(cited) == *value)
        || time.text().is_some_and(|cited| cited == value)
}

/// Every form in which a statement could carry a value the fact states, from
/// each filler other than its subject: an entity as itself, a literal as its
/// text, an amount as its cited words and its canonical amount and unit, a
/// time as its value in the form two equal times share ([`canonical_time`])
/// and its cited words. A derived memory's denial is matched against its
/// sources' denials by these forms.
pub fn value_forms(assertion: &Assertion, text: &str) -> Vec<StatementObject> {
    let mut forms = Vec::new();
    for (slot, filler) in fillers(assertion) {
        if slot == StructuralSlot::Subject {
            continue;
        }
        match &filler.value {
            Value::Quantity(quantity) => {
                forms.push(quantity_text(quantity));
                forms.extend(statement_object(filler, text));
            }
            Value::Time(time) => forms.extend(
                time.value()
                    .map(canonical_time)
                    .into_iter()
                    .chain(time.text().map(str::to_owned))
                    .map(|value| StatementObject::Value(StatementValue::Text(value))),
            ),
            _ => forms.extend(statement_object(filler, text)),
        }
    }
    forms
}

/// A quantity as the text a reader compares values by: the canonical decimal
/// amount (no sign `+`, no trailing fractional zeros) and the unit as written:
/// `36.1 C`, `30–60 days`, `45000 $`.
fn quantity_text(quantity: &Quantity) -> StatementObject {
    let mut text = match quantity.value() {
        QuantityValue::Value(value) => canonical_decimal(value),
        QuantityValue::Range { low, high } => format!(
            "{}\u{2013}{}",
            canonical_decimal(low),
            canonical_decimal(high)
        ),
    };
    let unit = quantity.unit().text.trim();
    if !unit.is_empty() {
        text.push(' ');
        text.push_str(unit);
    }
    StatementObject::Value(StatementValue::Text(text))
}

/// One decimal amount in the single form two equal amounts share: no `+`
/// sign and no trailing fractional zeros (`+36.10` → `36.1`, `5.0` → `5`).
fn canonical_decimal(decimal: &str) -> String {
    let decimal = decimal.strip_prefix('+').unwrap_or(decimal);
    if !decimal.contains('.') {
        return decimal.to_owned();
    }
    decimal
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

/// The filler a projection reads from one structural slot.
fn slot_filler(assertion: &Assertion, slot: StructuralSlot) -> Option<&CitedValue> {
    projected_filler(
        fillers(assertion).filter_map(|(actual, filler)| (actual == slot).then_some(filler)),
    )
}

/// A slot may hold one referent twice, as its verbatim surface ("I", "my
/// first tournament") and as its resolution (the creator, "Nate's first
/// tournament"). A projection reads the referent that stands without its
/// memory: an entity first, then a literal resolved from context, then a
/// verbatim quote; among equals, the first filler.
fn projected_filler<'a>(slot: impl Iterator<Item = &'a CitedValue>) -> Option<&'a CitedValue> {
    slot.min_by_key(|filler| match (&filler.value, &filler.citation) {
        (Value::Entity { .. }, _) => 0,
        (Value::Literal(_), Citation::Span(_)) => 2,
        (Value::Literal(_), _) => 1,
        _ => 3,
    })
}

/// A statement never relates an entity to itself: an object that is the
/// subject's own entity reads as the words the fact cites for it, the name a
/// naming fact gives its subject ("Leah's bakery is called Rise and Crumb" →
/// name "Rise and Crumb"); such an object citing no words gives no value.
fn object_about(subject: EntityId, object: &CitedValue, text: &str) -> Option<StatementObject> {
    match (&object.value, object.citation) {
        (Value::Entity { id, .. }, Citation::Span(span)) if *id == subject => span
            .slice(text)
            .ok()
            .map(|cited| StatementObject::Value(StatementValue::Text(cited.to_owned()))),
        (Value::Entity { id, .. }, _) if *id == subject => None,
        _ => statement_object(object, text),
    }
}

/// A quantity object reads as its cited source text ("420 EUR", "37.5 C").
fn statement_object(object: &CitedValue, text: &str) -> Option<StatementObject> {
    match (&object.value, object.citation) {
        (Value::Entity { id, .. }, _) => Some(StatementObject::Entity(*id)),
        (Value::Literal(text), _) => Some(StatementObject::Value(StatementValue::Text(
            text.to_string(),
        ))),
        (Value::Quantity(_), Citation::Span(span)) => span
            .slice(text)
            .ok()
            .map(|cited| StatementObject::Value(StatementValue::Text(cited.to_owned()))),
        _ => None,
    }
}

/// The time the source cites for the fact: its normalized value ("2026-03-02",
/// "T09:30") when resolved, otherwise the cited words ("9:30"). A time the
/// fact only inherits from its memory, citing no words, is none.
fn cited_time(assertion: &Assertion) -> Option<StatementObject> {
    let time = assertion.time()?;
    time.span()?;
    let value = time
        .value()
        .map(canonical_time)
        .or_else(|| time.text().map(str::to_owned))?;
    Some(StatementObject::Value(StatementValue::Text(value)))
}

fn cited_text(span: Span, text: &str) -> Result<&str, AdmissionReason> {
    span.slice(text)
        .map_err(|_| AdmissionReason::InvalidCitation)
}

struct EffectsWriter {
    bytes: Vec<u8>,
    max_bytes: usize,
}

impl Write for EffectsWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.max_bytes - self.bytes.len() {
            return Err(io::Error::other(
                "assertion projection exceeds the publication limit",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A projected statement or edge is filed the way the row's predicate
/// resolved; a declared edge needs a declared predicate, and every other
/// edge is keyed by its link.
fn projects_row_predicate(assertion: &Assertion, effects: &AssertionEffects<'_>) -> bool {
    let resolution = assertion
        .predicate()
        .map(|predicate| predicate.resolution());
    let statement = effects.statement.as_ref().is_none_or(|statement| {
        match (statement.predicate, resolution) {
            (ProjectedPredicate::Declared(id), Some(PredicateResolution::Declared(declared))) => {
                id == declared
            }
            (ProjectedPredicate::Open, Some(PredicateResolution::Open)) => {
                assertion.property().is_none()
            }
            (ProjectedPredicate::Property, Some(PredicateResolution::Open)) => {
                assertion.property().is_some()
            }
            _ => false,
        }
    });
    let edges = effects.edges.iter().all(|edge| {
        matches!(
            (&edge.relation, edge.ordinal, resolution),
            (
                ProjectedRelation::Declared(_),
                None,
                Some(PredicateResolution::Declared(_))
            ) | (ProjectedRelation::Related(_), Some(_), Some(_))
        )
    });
    statement && edges
}

/// The sealed assertion-set header supplies memory and generation for every row.
pub fn decode_assertion_effects<'a>(
    assertions: &'a AssertionSetRows,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<ReplayEffects<'a>, OwnerRefusal> {
    if bytes.len() > max_bytes.min(MAX_DERIVATION_RECORD_BYTES) {
        return Err(OwnerRefusal::EffectsLimit);
    }
    let mut reader = Cursor::new(bytes);
    let mut rows = Vec::with_capacity(assertions.assertions().len());
    for row in assertions.rows() {
        let effects: AssertionEffects<'static> = ciborium::from_reader(&mut reader)
            .map_err(|error| OwnerRefusal::Publication(Box::new(error)))?;
        if effects.ordinal != row.id().ordinal()
            || effects.aliases.len() > effects.mentions.len()
            || effects.aliases.iter().any(|alias| !effects.mentions.iter().any(|mention| {
                mention.entity == alias.entity() && matches!(mention.provenance, MentionCitation::Span(span) if span == alias.span())
            }))
            || (row.assertion().nested() && (effects.statement.is_some() || !effects.edges.is_empty()))
            || !projects_row_predicate(row.assertion(), &effects)
        {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        rows.push(ReplayAssertionEffects { row, effects });
    }
    if reader.position() != bytes.len() as u64 {
        return Err(OwnerRefusal::EffectsMismatch);
    }
    Ok(ReplayEffects { assertions: rows })
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::assertion_derivation::SchemaGenerationId;
    use brain_core::nodes::{
        AssertionKind, AssertionPredicate, AssertionTime, Circumstance, Fallback, Modality,
        Polarity, Recurrence, Role, StateProperty, Zone,
    };
    use brain_core::time::{TimePrecision, ZoneOffset};

    use super::*;

    const SUBJECT: EntityId = EntityId::from_bytes([1; 16]);
    const PLACE: EntityId = EntityId::from_bytes([2; 16]);

    fn span(text: &str, quote: &str) -> Span {
        let start = text.find(quote).unwrap();
        Span::new(start as u32, (start + quote.len()) as u32).unwrap()
    }

    fn cited(text: &str, quote: &str, value: Value) -> CitedValue {
        CitedValue {
            value,
            citation: Citation::Span(span(text, quote)),
            schema_role: None,
        }
    }

    fn entity(text: &str, quote: &str, id: EntityId) -> CitedValue {
        cited(
            text,
            quote,
            Value::Entity {
                id,
                text: Some(quote.into()),
                open_type: None,
            },
        )
    }

    fn literal(text: &str, quote: &str) -> CitedValue {
        cited(text, quote, Value::Literal(quote.into()))
    }

    fn time(text: &str, quote: &str, value: &str, precision: TimePrecision) -> Box<AssertionTime> {
        Box::new(
            AssertionTime::new(
                Some(quote.into()),
                Some(span(text, quote)),
                Some(value.into()),
                precision,
                Zone::Offset(ZoneOffset::UTC),
                false,
                None,
            )
            .unwrap(),
        )
    }

    /// An open fact over the whole `text` with `roles` and the time `when` cites.
    fn fact(
        text: &str,
        roles: Vec<Role>,
        when: Option<Box<AssertionTime>>,
        property: Option<StateProperty>,
    ) -> Assertion {
        let circumstances = when
            .into_iter()
            .map(|time| {
                let quote = time.span().unwrap();
                Circumstance::Time(CitedValue {
                    value: Value::Time(time),
                    citation: Citation::Span(quote),
                    schema_role: None,
                })
            })
            .collect();
        Assertion::new(
            brain_core::nodes::AssertionParts {
                id: 1,
                text: text.into(),
                span: span(text, text),
                kind: AssertionKind::Event,
                predicate: Some(
                    AssertionPredicate::new(
                        "change".into(),
                        "become different".into(),
                        None,
                        None,
                        "en".into(),
                        PredicateResolution::Open,
                        text,
                    )
                    .unwrap(),
                ),
                roles,
                circumstances,
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
                property,
                attribution: Vec::new(),
                links: Vec::new(),
                nested: false,
                schema_generation: SchemaGenerationId::from_bytes([3; 32]),
                fallback: Fallback::Open,
            },
            text,
        )
        .unwrap()
    }

    fn value(assertion: &Assertion, text: &str) -> Option<StatementObject> {
        project_open(assertion, text)
            .unwrap()
            .0
            .map(|statement| statement.object)
    }

    fn text_value(value: &str) -> Option<StatementObject> {
        Some(StatementObject::Value(StatementValue::Text(value.into())))
    }

    #[test]
    fn a_transition_states_where_it_ends_never_when_it_happened() {
        // Personal chat: the move's value is the destination, not "last month".
        let text = "Leah moved from Boston to Denver last month";
        let moved = fact(
            text,
            vec![
                Role::Subject(entity(text, "Leah", SUBJECT)),
                Role::Origin(literal(text, "Boston")),
                Role::Destination(entity(text, "Denver", PLACE)),
            ],
            Some(time(text, "last month", "2026-11", TimePrecision::Month)),
            None,
        );
        assert_eq!(value(&moved, text), Some(StatementObject::Entity(PLACE)));

        // Contract: a price cut's value is the amount it ends at, not the thing cut.
        let text = "Acme cut the renewal to $45,000 per year";
        let cut = fact(
            text,
            vec![
                Role::Subject(entity(text, "Acme", SUBJECT)),
                Role::Object(literal(text, "the renewal")),
                Role::Destination(literal(text, "$45,000 per year")),
            ],
            None,
            None,
        );
        assert_eq!(value(&cut, text), text_value("$45,000 per year"));

        // Legal filing: where a transition started is never the value its subject holds.
        let text = "The tenant moved out of Unit 4 on May 2";
        let left = fact(
            text,
            vec![
                Role::Subject(entity(text, "The tenant", SUBJECT)),
                Role::Origin(entity(text, "Unit 4", PLACE)),
            ],
            Some(time(text, "May 2", "2026-05-02", TimePrecision::Day)),
            None,
        );
        assert_eq!(value(&left, text), text_value("2026-05-02"));
    }

    #[test]
    fn a_time_stated_as_a_value_is_the_value_in_its_normalized_form() {
        // Ticket: "moves to 10:00" states the new time as a value; "next Monday" is when.
        let text = "Starting next Monday the standup moves to 10:00";
        let mut moved = fact(
            text,
            vec![
                Role::Subject(entity(text, "the standup", SUBJECT)),
                Role::Qualifier {
                    label: "object".into(),
                    value: cited(
                        text,
                        "10:00",
                        Value::Time(time(text, "10:00", "T10:00", TimePrecision::Minute)),
                    ),
                },
            ],
            Some(time(
                text,
                "Starting next Monday",
                "2026-12-21",
                TimePrecision::Day,
            )),
            None,
        );
        assert_eq!(value(&moved, text), text_value("T10:00"));

        // Clinical schedule property whose value is a clock time: the cited time is the value.
        let text = "Rounds are at 07:30";
        moved = fact(
            text,
            vec![Role::Subject(entity(text, "Rounds", SUBJECT))],
            Some(time(text, "07:30", "T07:30", TimePrecision::Minute)),
            Some(StateProperty::new("start time", brain_core::nodes::PropertyValues::One).unwrap()),
        );
        assert_eq!(value(&moved, text), text_value("T07:30"));
    }

    #[test]
    fn amounts_differing_only_in_sign_or_trailing_zeros_project_one_value() {
        for (written, canonical) in [
            // Sensor reading, dose, price, count.
            ("36.10", "36.1"),
            ("+36.1", "36.1"),
            ("5.0", "5"),
            ("45000.00", "45000"),
            ("45000", "45000"),
            ("100", "100"),
            ("-2.50", "-2.5"),
        ] {
            assert_eq!(canonical_decimal(written), canonical, "{written}");
        }
    }

    /// One time of day compares equal however the source wrote it: ops
    /// "7:30" / "07:30", German "10 Uhr" (hour precision) / "10:00", a log's
    /// "10:00:00"; a date, a zoned time or a malformed value is kept.
    #[test]
    fn a_time_of_day_reads_in_one_form() {
        for (written, canonical) in [
            ("T7:30", "T07:30"),
            ("T07:30", "T07:30"),
            ("T10", "T10:00"),
            ("T10:00:00", "T10:00"),
            ("T10:00:30", "T10:00:30"),
            ("T18:30Z", "T18:30Z"),
            ("2027-03-03", "2027-03-03"),
            ("XXXX-03-03", "XXXX-03-03"),
            ("T25:00", "T25:00"),
            ("Tnoon", "Tnoon"),
        ] {
            assert_eq!(canonical_time(written), canonical, "{written}");
        }
    }

    /// An open fact citing `quote` of `text` whose sense cites the word `noun`.
    fn relational(text: &str, quote: &str, noun: &str, roles: Vec<Role>) -> Assertion {
        Assertion::new(
            brain_core::nodes::AssertionParts {
                id: 1,
                text: quote.into(),
                span: span(text, quote),
                kind: AssertionKind::State,
                predicate: Some(
                    AssertionPredicate::new(
                        noun.into(),
                        "relation".into(),
                        Some(noun.into()),
                        Some(span(text, noun)),
                        "und".into(),
                        PredicateResolution::Open,
                        text,
                    )
                    .unwrap(),
                ),
                roles,
                circumstances: Vec::new(),
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
                property: None,
                attribution: Vec::new(),
                links: Vec::new(),
                nested: false,
                schema_generation: SchemaGenerationId::from_bytes([3; 32]),
                fallback: Fallback::Open,
            },
            text,
        )
        .unwrap()
    }

    #[test]
    fn an_unnamed_possessor_of_a_named_subject_is_no_value_of_it() {
        // Family chat, HR note, French clinical note and Italian chat, in both clause orders.
        for (text, phrase, possessor, noun, name) in [
            (
                "My sister Leah moved to Denver.",
                "My sister Leah",
                "My",
                "sister",
                "Leah",
            ),
            (
                "Our new hire Kofi Mensah starts Monday.",
                "Our new hire Kofi Mensah",
                "Our",
                "hire",
                "Kofi Mensah",
            ),
            (
                "Son kinésithérapeute, Julien, le voit.",
                "Son kinésithérapeute, Julien",
                "Son",
                "kinésithérapeute",
                "Julien",
            ),
            (
                "Tomás is my uncle.",
                "Tomás is my uncle.",
                "my",
                "uncle",
                "Tomás",
            ),
            (
                "Giulia è mia sorella.",
                "Giulia è mia sorella",
                "mia",
                "sorella",
                "Giulia",
            ),
        ] {
            let possessed = relational(
                text,
                phrase,
                noun,
                vec![
                    Role::Subject(entity(text, name, SUBJECT)),
                    Role::Object(literal(text, possessor)),
                ],
            );
            assert_eq!(value(&possessed, text), None, "{text}");
        }
    }

    #[test]
    fn a_clause_that_opens_with_its_value_keeps_it() {
        // Household, fleet and ward: the value opens the clause but is no possessor.
        for (text, object, sense, name) in [
            ("Two dogs live with Leah", "Two dogs", "live", "Leah"),
            ("Dogs live with Leah", "Dogs", "live", "Leah"),
            ("Two trucks serve Depot 4", "Two trucks", "serve", "Depot 4"),
            (
                "Nurses staff the ward of Dr. Reyes",
                "Nurses",
                "staff",
                "Dr. Reyes",
            ),
        ] {
            let lives = relational(
                text,
                text,
                sense,
                vec![
                    Role::Subject(entity(text, name, SUBJECT)),
                    Role::Object(literal(text, object)),
                ],
            );
            assert_eq!(value(&lives, text), text_value(object), "{text}");
        }
        // A copular clause with more than one word before its noun keeps its value.
        let text = "Tomás is my favourite old uncle";
        let described = relational(
            text,
            text,
            "uncle",
            vec![
                Role::Subject(entity(text, "Tomás", SUBJECT)),
                Role::Object(literal(text, "my")),
            ],
        );
        assert_eq!(value(&described, text), text_value("my"));
    }
}
