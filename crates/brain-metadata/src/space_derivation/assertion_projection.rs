#![expect(
    dead_code,
    reason = "owner publication consumes projections at cutover"
)]

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    io::{self, Cursor, Write},
};

use brain_core::{
    nodes::{
        assertion::{
            Assertion, AssertionLiteral, AssertionTime, EntityProvenance, FactType, Predicate,
            SlotCitation, SlotRole, SlotValue, SourceRole,
        },
        assertion_derivation::{
            AdmissionReason, AssertionId, AssertionPredicateDef, AssertionSetRows,
            MAX_DERIVATION_CANDIDATES,
        },
        statement::{StatementObject, StatementValue},
    },
    time::{Bound, EventTime, SourceTime, Span, TimePoint},
    EntityId, EntityTypeId, PredicateId, RelationTypeId,
};
use brain_storage::wal::payload::MAX_DERIVATION_RECORD_BYTES;
use serde::{Deserialize, Serialize};

use super::admission_bind::BoundCandidate;
use crate::assertion_ports::{
    prepare_effects, AdmissionInput, OwnerRefusal, PreparedAssertionEffects,
};

#[derive(Clone, Serialize, Deserialize)]
pub struct EntityCreation {
    pub entity_type: EntityTypeId,
    pub spelling: String,
}

#[derive(Serialize, Deserialize)]
pub struct MentionEffect<'a> {
    pub entity: EntityId,
    pub role: Option<SlotRole>,
    pub provenance: EntityProvenance,
    pub text: Cow<'a, str>,
    pub creation: Option<Cow<'a, EntityCreation>>,
}

#[derive(Serialize, Deserialize)]
pub struct StatementEffect {
    pub subject: EntityId,
    pub predicate: PredicateId,
    pub object: StatementObject,
}

#[derive(Serialize, Deserialize)]
pub struct EdgeEffect {
    pub relation_type: RelationTypeId,
    pub from: EntityId,
    pub to: EntityId,
}

#[derive(Serialize, Deserialize)]
pub struct DocumentCitation<'a> {
    pub span: Span,
    pub text: Cow<'a, str>,
}

/// Every effect in the row inherits the assertion's evidence, time and qualifications.
#[derive(Serialize, Deserialize)]
pub struct AssertionEffects<'a> {
    ordinal: u32,
    pub said_at: Option<SourceTime>,
    pub mentions: Vec<MentionEffect<'a>>,
    pub statement: Option<StatementEffect>,
    pub edge: Option<EdgeEffect>,
    pub document: Vec<DocumentCitation<'a>>,
}

/// The sealed assertion supplies roles, time and qualifications to each effect.
pub struct ReplayAssertionEffects<'a> {
    pub id: AssertionId,
    pub occurrence: &'a Assertion,
    pub effects: AssertionEffects<'static>,
}

impl ReplayAssertionEffects<'_> {
    pub fn event_time(&self) -> Option<&AssertionTime> {
        (self.occurrence.fact_type() == FactType::Event).then(|| self.occurrence.time())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionRefusal {
    InvalidCitation,
    InvalidRoleShape,
    UnsupportedPostingTime,
}

impl ProjectionRefusal {
    pub const fn admission_reason(self) -> AdmissionReason {
        match self {
            Self::InvalidCitation => AdmissionReason::InvalidCitation,
            Self::InvalidRoleShape => AdmissionReason::InvalidRoleShape,
            Self::UnsupportedPostingTime => AdmissionReason::InvalidAssertion,
        }
    }
}

pub enum ProjectionOutcome {
    Prepared(PreparedAssertionEffects),
    Refused(Vec<(AssertionId, ProjectionRefusal)>),
}

/// Refused candidates must be accounted for before the owner can seal the generation.
pub fn project_assertions(
    input: &AdmissionInput<'_>,
    candidates: &[BoundCandidate],
    creations: &BTreeMap<EntityId, EntityCreation>,
    max_bytes: usize,
) -> Result<ProjectionOutcome, OwnerRefusal> {
    let key = input.key();
    let assertions = candidates.iter().map(BoundCandidate::assertion);
    if candidates.len() > MAX_DERIVATION_CANDIDATES {
        return Err(OwnerRefusal::EffectsLimit);
    }

    let mut writer = EffectsWriter {
        bytes: Vec::new(),
        max_bytes: max_bytes.min(MAX_DERIVATION_RECORD_BYTES),
    };
    let mut previous = None;
    let mut refused = Vec::new();
    let mut created = HashSet::new();
    for assertion in assertions {
        let ordinal = assertion.local_id();
        if assertion.memory_id() != key.memory_id() || previous.is_some_and(|last| last >= ordinal)
        {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        previous = Some(ordinal);
        match project_row(input, assertion, creations, &mut created) {
            Ok(effects) if refused.is_empty() => {
                ciborium::into_writer(&effects, &mut writer)
                    .map_err(|_| OwnerRefusal::EffectsLimit)?;
            }
            Ok(_) => {}
            Err(reason) => refused.push((key.assertion_id(ordinal), reason)),
        }
    }
    if !refused.is_empty() {
        return Ok(ProjectionOutcome::Refused(refused));
    }
    let effects = prepare_effects(input, writer.bytes.into_boxed_slice(), writer.max_bytes)?;
    Ok(ProjectionOutcome::Prepared(effects))
}

fn project_row<'a>(
    input: &AdmissionInput<'a>,
    assertion: &'a Assertion,
    creations: &'a BTreeMap<EntityId, EntityCreation>,
    created: &mut HashSet<EntityId>,
) -> Result<AssertionEffects<'a>, ProjectionRefusal> {
    let text = input.text();
    assertion
        .validate_for_text(text)
        .map_err(|_| ProjectionRefusal::InvalidCitation)?;
    let said_at = input
        .source_context()
        .and_then(|source| source.said_at())
        .copied();
    check_projection_time(assertion.time(), said_at)?;

    let mut mentions = Vec::new();
    let slots = assertion.slots().values();
    for (role, value) in assertion
        .reporter()
        .map(|value| (None, value))
        .into_iter()
        .chain(slots.iter().map(|(role, value)| (Some(*role), value)))
    {
        match *value {
            SlotValue::Entity { id, provenance } => {
                let text = match provenance {
                    EntityProvenance::Span(span) => cited_text(span, text)?,
                    EntityProvenance::SourceRole(role) => source_role_text(input, role)?,
                };
                mentions.push(MentionEffect {
                    entity: id,
                    role,
                    provenance,
                    text: Cow::Borrowed(text),
                    creation: creations
                        .get(&id)
                        .filter(|_| created.insert(id))
                        .map(Cow::Borrowed),
                });
            }
            SlotValue::Literal {
                citation: SlotCitation::SourceRole(role),
                ..
            } => {
                source_role_text(input, role)?;
            }
            SlotValue::Literal { .. } | SlotValue::Unresolved { .. } => {}
        }
    }
    let (statement, edge) = match *assertion.predicate() {
        Predicate::Canonical(id) => {
            let predicate = input
                .schema()
                .predicate(id)
                .ok_or(ProjectionRefusal::InvalidRoleShape)?;
            let (statement, edge) = project_predicate(predicate, slots, text)?;
            (Some(statement), edge)
        }
        Predicate::Unresolved { .. } => (None, None),
    };
    let document = assertion
        .evidence()
        .iter()
        .map(|&span| {
            Ok(DocumentCitation {
                span,
                text: Cow::Borrowed(cited_text(span, text)?),
            })
        })
        .collect::<Result<_, _>>()?;

    Ok(AssertionEffects {
        ordinal: assertion.local_id(),
        said_at,
        mentions,
        statement,
        edge,
        document,
    })
}

fn project_predicate(
    predicate: &AssertionPredicateDef,
    slots: &[(SlotRole, SlotValue)],
    text: &str,
) -> Result<(StatementEffect, Option<EdgeEffect>), ProjectionRefusal> {
    let (subject_role, object_role) = predicate
        .relation
        .map_or((SlotRole::new(0), SlotRole::new(1)), |relation| {
            (relation.from_role, relation.to_role)
        });
    let find = |role| {
        slots
            .binary_search_by_key(&role, |(role, _)| *role)
            .ok()
            .map(|index| slots[index].1)
    };
    let Some(SlotValue::Entity { id: subject, .. }) = find(subject_role) else {
        return Err(ProjectionRefusal::InvalidRoleShape);
    };
    let Some(object) = find(object_role) else {
        return Err(ProjectionRefusal::InvalidRoleShape);
    };
    let edge = match (predicate.relation, object) {
        (Some(relation), SlotValue::Entity { id, .. }) => Some(EdgeEffect {
            relation_type: relation.relation_type,
            from: subject,
            to: id,
        }),
        _ => None,
    };
    let object = match object {
        SlotValue::Entity { id, .. } => StatementObject::Entity(id),
        SlotValue::Literal { value, citation } => {
            let value = match value {
                AssertionLiteral::Text => {
                    let SlotCitation::Span(span) = citation else {
                        return Err(ProjectionRefusal::InvalidCitation);
                    };
                    StatementValue::Text(cited_text(span, text)?.to_owned())
                }
                AssertionLiteral::Integer(value) => StatementValue::Integer(value),
                AssertionLiteral::Float(value) => StatementValue::Float(value),
                AssertionLiteral::Bool(value) => StatementValue::Bool(value),
            };
            StatementObject::Value(value)
        }
        SlotValue::Unresolved { .. } => return Err(ProjectionRefusal::InvalidRoleShape),
    };
    Ok((
        StatementEffect {
            subject,
            predicate: predicate.id,
            object,
        },
        edge,
    ))
}

fn cited_text(span: Span, text: &str) -> Result<&str, ProjectionRefusal> {
    span.slice(text)
        .map_err(|_| ProjectionRefusal::InvalidCitation)
}

fn source_role_text<'a>(
    input: &AdmissionInput<'a>,
    role: SourceRole,
) -> Result<&'a str, ProjectionRefusal> {
    let source = input
        .source_context()
        .ok_or(ProjectionRefusal::InvalidCitation)?;
    let value = match role {
        SourceRole::Speaker => source.speaker().map(|identity| identity.name()),
        SourceRole::Listener => source.listener().map(|identity| identity.name()),
        SourceRole::Document => source
            .document()
            .and_then(|document| document.id().or(document.title())),
    };
    value.ok_or(ProjectionRefusal::InvalidCitation)
}

/// A candidate with unsupported posting time cannot supply an anchor to another candidate.
pub fn check_projection_time(
    time: &AssertionTime,
    said_at: Option<SourceTime>,
) -> Result<(), ProjectionRefusal> {
    check_time(*time.event_time(), said_at)?;
    if let Some(&validity) = time.validity() {
        check_time(validity, said_at)?;
    }
    Ok(())
}

fn check_time(time: EventTime, said_at: Option<SourceTime>) -> Result<(), ProjectionRefusal> {
    match time {
        EventTime::Resolved { interval, .. } => {
            for bound in [interval.start(), interval.end()] {
                if let Bound::Closed(TimePoint::Instant(nanos)) = bound {
                    i64::try_from(nanos.div_euclid(1_000_000_000))
                        .map_err(|_| ProjectionRefusal::UnsupportedPostingTime)?;
                }
            }
        }
        EventTime::ObservedAt if said_at.is_none() => {
            return Err(ProjectionRefusal::InvalidCitation)
        }
        EventTime::ObservedAt | EventTime::Unknown(_) => {}
    }
    Ok(())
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

/// The sealed assertion-set header supplies memory and generation for every row.
pub fn decode_assertion_effects<'a>(
    assertions: &'a AssertionSetRows,
    bytes: &[u8],
    max_bytes: usize,
) -> Result<Vec<ReplayAssertionEffects<'a>>, OwnerRefusal> {
    if bytes.len() > max_bytes.min(MAX_DERIVATION_RECORD_BYTES) {
        return Err(OwnerRefusal::EffectsLimit);
    }
    let mut reader = Cursor::new(bytes);
    let mut rows = Vec::with_capacity(assertions.assertions().len());
    for assertion in assertions.assertions() {
        let effects: AssertionEffects<'static> = ciborium::from_reader(&mut reader)
            .map_err(|error| OwnerRefusal::Publication(Box::new(error)))?;
        if effects.ordinal != assertion.local_id() {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        rows.push(ReplayAssertionEffects {
            id: assertions.key().assertion_id(effects.ordinal),
            occurrence: assertion,
            effects,
        });
    }
    if reader.position() != bytes.len() as u64 {
        return Err(OwnerRefusal::EffectsMismatch);
    }
    Ok(rows)
}
