use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    io::{self, Cursor, Write},
};

use brain_core::{
    nodes::{
        assertion_derivation::{
            AdmissionReason, AssertionPredicateDef, AssertionRowRef, AssertionSetRows,
            CandidateSourceRole, MAX_DERIVATION_CANDIDATES,
        },
        statement::{StatementObject, StatementValue},
        Assertion, AttributionAgent, Citation, CitedValue, PredicateResolution, Quantity,
        QuantityOf, QuantityValue, StructuralSlot, Value,
    },
    time::Span,
    EntityId, EntityTypeId, PredicateId, RelationTypeId,
};
use brain_storage::wal::payload::MAX_DERIVATION_RECORD_BYTES;
use serde::{Deserialize, Serialize};

use super::admission_bind::{BoundCandidate, ResolvedAlias};
use crate::assertion_ports::{
    prepare_effects, AdmissionInput, OwnerRefusal, PreparedAssertionEffects,
};
use crate::space_assertion::{entity, fillers, validate_assertion_citations};

#[derive(Clone, Serialize, Deserialize)]
pub struct EntityCreation {
    pub entity_type: EntityTypeId,
    pub spelling: String,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectedRelation {
    /// The relation type the declared predicate names.
    Declared(RelationTypeId),
    /// The system `related_to` type labelled with the assertion's predicate
    /// surface and definition.
    Open,
}

#[derive(Serialize, Deserialize)]
pub struct EdgeEffect {
    pub relation: ProjectedRelation,
    pub from: EntityId,
    pub to: EntityId,
}

/// Every effect in the row inherits the assertion's evidence, time and qualifications.
#[derive(Serialize, Deserialize)]
pub struct AssertionEffects<'a> {
    ordinal: u32,
    pub mentions: Vec<MentionEffect<'a>>,
    pub aliases: Cow<'a, [ResolvedAlias]>,
    pub statement: Option<StatementEffect>,
    pub edge: Option<EdgeEffect>,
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
            Citation::Span(span) => (MentionCitation::Span(span), cited_text(span, input.text())?),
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

    let (statement, edge) = match assertion
        .predicate()
        .map(|predicate| predicate.resolution())
    {
        _ if assertion.nested() => (None, None),
        Some(PredicateResolution::Declared(id)) => {
            let predicate = input
                .schema()
                .predicate(id)
                .ok_or(AdmissionReason::InvalidRoleShape)?;
            project_predicate(predicate, assertion, input.text())
        }
        Some(PredicateResolution::Open) => project_open(assertion, input.text()),
        None => (None, None),
    };
    Ok(AssertionEffects {
        ordinal: assertion.id(),
        mentions,
        aliases: Cow::Borrowed(candidate.aliases()),
        statement,
        edge,
    })
}

fn project_predicate(
    predicate: &AssertionPredicateDef,
    assertion: &Assertion,
    text: &str,
) -> (Option<StatementEffect>, Option<EdgeEffect>) {
    let bound_role = |ordinal: usize| {
        let role = predicate.roles.get(ordinal)?;
        projected_filler(fillers(assertion).filter_map(|(slot, filler)| {
            (slot == role.structural_slot() && filler.schema_role.as_deref() == Some(&*role.name))
                .then_some(filler)
        }))
    };
    let (subject, object) = if let Some(relation) = predicate.relation {
        (
            bound_role(usize::from(relation.from_role.ordinal())),
            bound_role(usize::from(relation.to_role.ordinal())),
        )
    } else {
        (
            slot_filler(assertion, StructuralSlot::Subject),
            slot_filler(assertion, StructuralSlot::Object),
        )
    };
    let (Some(subject), Some(object)) = (subject.and_then(entity), object) else {
        return (None, None);
    };
    let edge = predicate
        .relation
        .zip(entity(object))
        .map(|(relation, to)| EdgeEffect {
            relation: ProjectedRelation::Declared(relation.relation_type),
            from: subject,
            to,
        });
    let statement = statement_object(object, text).map(|object| StatementEffect {
        subject,
        predicate: ProjectedPredicate::Declared(predicate.id),
        object,
    });
    (statement, edge)
}

/// An open sense projects from its structural subject and object: an entity
/// subject with an entity or literal object gives a statement, and an entity
/// object also gives a `related_to` edge from subject to object. Entities in
/// other slots (recipient, participant, destination, location) reach the graph
/// only as the assertion's generic edges. A fact without an object states
/// when its subject holds or happens ("the standup is at 9:30", "Mia called
/// yesterday"): its statement's value is the time it cites, and a fact citing
/// no time gives no statement.
///
/// An assertion that states the value of a property of its subject files its
/// statement under that property instead of its sense, so every value of one
/// property of one subject meets in one cell whatever verb stated it. The
/// value is the object, or the stated quantity when the object is absent.
fn project_open(
    assertion: &Assertion,
    text: &str,
) -> (Option<StatementEffect>, Option<EdgeEffect>) {
    let Some(subject) = slot_filler(assertion, StructuralSlot::Subject).and_then(entity) else {
        return (None, None);
    };
    let object = slot_filler(assertion, StructuralSlot::Object);
    let edge = object.and_then(entity).map(|to| EdgeEffect {
        relation: ProjectedRelation::Open,
        from: subject,
        to,
    });
    let statement = if assertion.property().is_some() {
        property_value(assertion, object, text).map(|object| StatementEffect {
            subject,
            predicate: ProjectedPredicate::Property,
            object,
        })
    } else {
        match object {
            Some(object) => statement_object(object, text),
            None => cited_time(assertion),
        }
        .map(|object| StatementEffect {
            subject,
            predicate: ProjectedPredicate::Open,
            object,
        })
    };
    (statement, edge)
}

/// The value a property assertion states: its object, else its first stated
/// quantity as amount and unit.
fn property_value(
    assertion: &Assertion,
    object: Option<&CitedValue>,
    text: &str,
) -> Option<StatementObject> {
    if let Some(value) = object.and_then(|object| match &object.value {
        Value::Quantity(quantity) => Some(quantity_text(quantity)),
        _ => statement_object(object, text),
    }) {
        return Some(value);
    }
    fillers(assertion).find_map(|(slot, filler)| match (&filler.value, slot) {
        (Value::Quantity(quantity), StructuralSlot::Quantity) => Some(quantity_text(quantity)),
        _ => None,
    })
}

/// A quantity as the text a reader compares values by: `36.1 C`, `30–60 days`.
fn quantity_text(quantity: &Quantity) -> StatementObject {
    let mut text = match quantity.value() {
        QuantityValue::Value(value) => value.to_string(),
        QuantityValue::Range { low, high } => format!("{low}\u{2013}{high}"),
    };
    let unit = quantity.unit().text.trim();
    if !unit.is_empty() {
        text.push(' ');
        text.push_str(unit);
    }
    StatementObject::Value(StatementValue::Text(text))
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
    let value = time.value().or_else(|| time.text())?;
    Some(StatementObject::Value(StatementValue::Text(
        value.to_owned(),
    )))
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

/// A projected statement or edge is filed the way the row's predicate resolved.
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
    let edge = effects.edge.as_ref().is_none_or(|edge| {
        matches!(
            (edge.relation, resolution),
            (
                ProjectedRelation::Declared(_),
                Some(PredicateResolution::Declared(_))
            ) | (ProjectedRelation::Open, Some(PredicateResolution::Open))
        )
    });
    statement && edge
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
            || (row.assertion().nested() && (effects.statement.is_some() || effects.edge.is_some()))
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
