use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashSet},
    io::{self, Cursor, Write},
};

use brain_core::derivation_timing::ClaimRefusal;
use brain_core::nodes::relation::{GenericRelationSlot, RelationRole};
use brain_core::{
    nodes::{
        assertion_derivation::{
            AdmissionReason, AssertionPredicateDef, AssertionRowRef, AssertionSetRows,
            CandidateSourceRole, MAX_DERIVATION_CANDIDATES,
        },
        statement::{LiteralSubject, StatedTime, StatementObject, StatementValue},
        Assertion, AssertionTime, AttributionAgent, AttributionBasis, Citation, CitedValue,
        EntityKind, Modality, Polarity, PredicateResolution, PropertyValues, Quantity, QuantityOf,
        QuantityValue, Role, StateProperty, StructuralSlot, Value, STATED_TIME_VALUE,
        UNNAMED_QUANTITY_KINDS,
    },
    time::{Span, TimePoint},
    EntityId, EntityTypeId, PredicateId, RelationTypeId,
};
use brain_storage::wal::payload::MAX_DERIVATION_RECORD_BYTES;
use serde::{Deserialize, Serialize};

mod possessor;

use super::admission_bind::{BoundCandidate, BoundHolding, MissingHolderEvidence, ResolvedAlias};
use crate::assertion_ports::{
    prepare_effects, AdmissionInput, OwnerRefusal, PreparedAssertionEffects,
};
use crate::sets::HoldsPredicate;
use crate::space_assertion::{
    co_subjects, entity, fillers, subject_entity, validate_assertion_citations,
};

#[derive(Clone, Serialize, Deserialize)]
pub struct EntityCreation {
    pub entity_type: EntityTypeId,
    pub spelling: String,
    /// The kind the creating evidence's referent label gives the entity, its
    /// first kind evidence; later memories add theirs and the entity takes
    /// the kind most of them gave.
    pub kind: Option<EntityKind>,
    /// The kind qualifying the entity's identity tag: a declared individual
    /// whose spelling an entity of another kind holds stays its own entity
    /// under its spelling qualified by its declared kind. `None` holds the
    /// spelling's own tag.
    pub qualified_by: Option<EntityKind>,
    /// Entities the spelling, a part of each of their names, could also
    /// designate: proposed for merging with the new entity.
    pub candidates: Vec<EntityId>,
    /// For an open entity ([`crate::EntityStanding::Open`]), the key its
    /// referring role carried; `None` for a confirmed entity. An open
    /// entity's `spelling` is the role's cited words, its display name.
    pub opening: Option<OpenCreation>,
    /// For the group a speaker speaks for, its speaker and description; the
    /// group's `spelling` is the memory's words for it, its display name.
    pub group: Option<GroupCreation>,
    /// Whether the entity is an agent of the memory's source
    /// ([`crate::EntityRole::SourceAgent`]).
    pub source_agent: bool,
}

/// The group a speaker speaks for ("we", "our team"): identified by the
/// speaker and the description, never by a name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupCreation {
    pub speaker: EntityId,
    pub description: Option<String>,
}

/// The key an open entity is created under, and the confirmed entities that
/// already held it when admission found it ambiguous.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenCreation {
    pub key: OpenKeyWords,
    /// Each confirmed entity holding the key: the open entity is proposed
    /// for review with each, never merged into one.
    pub ambiguous_with: Vec<EntityId>,
}

/// The words of the key an open entity waits under.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenKeyWords {
    /// A name the role called its referent by.
    Name(String),
    /// A description of the referent ("the night nurse"), scoped to the
    /// entity holding it when the fact marks one ("my boss" → the speaker).
    Description {
        words: String,
        anchor: Option<EntityId>,
    },
}

/// The description the composer gives an entity the fact names, held as
/// the entity's description key ([`crate::entity::descriptions`]), scoped
/// to the entity holding it when the fact marks one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescriptionEffect {
    pub entity: EntityId,
    pub description: String,
    pub anchor: Option<EntityId>,
}

#[derive(Serialize, Deserialize)]
pub struct MentionEffect<'a> {
    pub entity: EntityId,
    pub role: Option<u8>,
    pub provenance: MentionCitation,
    pub text: Cow<'a, str>,
    pub creation: Option<Cow<'a, EntityCreation>>,
    /// The kind this memory's evidence gives an existing entity: the memory's
    /// one vote for the entity's kind.
    pub kind: Option<Cow<'a, EntityKind>>,
    /// Whether this memory's typed evidence confirms the existing open
    /// entity: it is confirmed before the mention is written.
    pub confirms: bool,
    /// Whether the mention records the existing entity as an agent of the
    /// memory's source ([`crate::EntityRole::SourceAgent`]).
    pub source_agent: bool,
}

/// The entities admission staged for one memory: those it creates, the
/// kind this memory's evidence gives each existing entity, the existing
/// open entities it confirms and the existing entities that are agents of
/// its source. Each is written by the first mention citing its entity.
pub struct StagedEntities<'a> {
    creations: &'a BTreeMap<EntityId, EntityCreation>,
    kinds: &'a BTreeMap<EntityId, EntityKind>,
    confirmations: &'a BTreeSet<EntityId>,
    source_agents: &'a BTreeSet<EntityId>,
    created: HashSet<EntityId>,
    kinded: HashSet<EntityId>,
    confirmed: HashSet<EntityId>,
    marked: HashSet<EntityId>,
}

impl<'a> StagedEntities<'a> {
    #[must_use]
    pub fn new(
        creations: &'a BTreeMap<EntityId, EntityCreation>,
        kinds: &'a BTreeMap<EntityId, EntityKind>,
        confirmations: &'a BTreeSet<EntityId>,
        source_agents: &'a BTreeSet<EntityId>,
    ) -> Self {
        Self {
            creations,
            kinds,
            confirmations,
            source_agents,
            created: HashSet::new(),
            kinded: HashSet::new(),
            confirmed: HashSet::new(),
            marked: HashSet::new(),
        }
    }

    /// Whether the next mention of `entity` confirms it: the first mention
    /// of an existing open entity typed evidence named.
    fn first_confirmation(&mut self, entity: EntityId) -> bool {
        self.confirmations.contains(&entity) && self.confirmed.insert(entity)
    }

    /// Whether the next mention of `entity` records it as a source agent:
    /// the first mention of an existing entity a source agent resolved to.
    /// A created entity carries the mark in its creation.
    fn first_source_agent(&mut self, entity: EntityId) -> bool {
        !self.creations.contains_key(&entity)
            && self.source_agents.contains(&entity)
            && self.marked.insert(entity)
    }

    /// The creation and the kind the next mention of `entity` carries.
    fn first_mention(
        &mut self,
        entity: EntityId,
    ) -> (Option<Cow<'a, EntityCreation>>, Option<Cow<'a, EntityKind>>) {
        (
            self.creations
                .get(&entity)
                .filter(|_| self.created.insert(entity))
                .map(Cow::Borrowed),
            self.kinds
                .get(&entity)
                .filter(|_| self.kinded.insert(entity))
                .map(Cow::Borrowed),
        )
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum MentionCitation {
    Span(Span),
    Creator,
    PrimaryAudience,
    /// The memory's source context declares the entity as an individual
    /// taking part ([`brain_core::nodes::SourceContext::declared_actors`]).
    Participant,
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

/// The statement a fact that binds no entity files about the words naming
/// its subject ([`LiteralSubject`]): evidence of what was said, never a
/// claim's support.
///
/// - Clinical note "The patient's daughter called the ward", nobody named →
///   "The patient's daughter" call "the ward".
#[derive(Serialize, Deserialize)]
pub struct LiteralEffect {
    pub subject: LiteralSubject,
    pub predicate: ProjectedPredicate,
    pub object: StatementObject,
}

/// A stated amount a fact gives beside the value it states — a contract's
/// term, a medication's dose, an outage's duration — filed as the value of
/// the property the amount measures, held by the entity it is of, else by
/// the fact's subject: "renew the contract for 2 years" → Acme Corp `term
/// duration` 2 years; "started amlodipine 5 mg" → Patient `dose` 5 mg.
#[derive(Serialize, Deserialize)]
pub struct AmountEffect {
    pub holder: EntityId,
    /// The normalized name of the property the amount measures.
    pub property: String,
    pub object: StatementObject,
}

/// A holding the fact's words state or mark: the holder stands in a lasting
/// relation to the object (a possession, a kinship, a membership or a part),
/// filed under the system `brain:holds` beside the fact's own statement.
///
/// - Chat "I took my ferrets out" by Velk → Velk holds ferrets.
/// - Chat "I don't have a dog" by Velk → Velk holds a dog, denied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HoldingEffect {
    pub holder: EntityId,
    pub predicate: PredicateId,
    pub object: StatementObject,
    /// The fact denies the holding. A possessive never does: "I never fed
    /// your dog" still says the dog is the addressee's.
    pub denied: bool,
}

/// The class the composer gives an entity the fact names ("tournament",
/// "medication"), in the composer's spelling; the owner normalizes and
/// interns it as the space's open class type.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassEffect {
    pub entity: EntityId,
    pub class: String,
}

/// The relation type a projected edge carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectedRelation {
    Declared(RelationTypeId),
    Sense,
}

#[derive(Serialize, Deserialize)]
pub struct EdgeEffect {
    pub ordinal: Option<u32>,
    pub holder: Option<u32>,
    pub relation: ProjectedRelation,
    pub from: EntityId,
    pub to: EntityId,
    pub from_role: RelationRole,
    pub to_role: RelationRole,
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
    /// The statement each co-subject of the fact files beside `statement`
    /// (see [`co_subjects`]): the same claim, held by another referent its
    /// coordinated subject names, in subject order. Empty when `statement`
    /// is none.
    pub shared: Vec<StatementEffect>,
    /// The statement each further value the fact states for its subject
    /// files beside `statement`, under the same predicate: every recipient,
    /// destination, object and participant other than the one `statement`
    /// holds ("Jivara submitted her manuscript to a film contest" → Jivara
    /// submit manuscript, and Jivara submit a film contest). Empty when
    /// `statement` is none or states a property, which holds one value.
    pub roles: Vec<StatementEffect>,
    /// The statement of a fact whose subject is words no entity is bound to
    /// ([`LiteralEffect`]); none whenever `statement` is some.
    pub literal: Option<LiteralEffect>,
    /// The amounts the fact states beside its value ([`AmountEffect`]), each
    /// one no other fact of the memory already states for its holder.
    pub amounts: Vec<AmountEffect>,
    /// For content a subject tells of itself, the ordinal of the fact that
    /// tells it: a told fact citing no time of its own is dated by the time
    /// its telling cites ("Patient reports chest pain since Tuesday").
    pub told_by: Option<u32>,
    pub edges: Vec<EdgeEffect>,
    /// The holdings the fact states or marks ([`HoldingEffect`]), each one no
    /// earlier fact of the memory already files and none the fact's own
    /// statement already is. Empty for a fact the source does not assert.
    pub holdings: Vec<HoldingEffect>,
    /// The class of each entity the fact names, whether or not the source
    /// asserts the fact: a class says what the referent is.
    pub classes: Vec<ClassEffect>,
    /// The description each entity the fact names is given, whether or not
    /// the source asserts the fact: a description says which one it is.
    pub descriptions: Vec<DescriptionEffect>,
    /// The check that kept a fact stated under a predicate from filing a
    /// claim; none when it files one, or when it tells a self-report whose
    /// told content files the claim.
    pub refused: Option<ClaimRefusal>,
    /// Roles the fact keeps as their words, holding no key.
    pub unkeyed_references: u32,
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
    /// The individuals the memory declares as taking part, each named by its
    /// declared spelling ([`MentionCitation::Participant`]).
    pub participants: Vec<MentionEffect<'static>>,
}

/// A declared actor of the memory resolved to its entity, with the spelling
/// the source context declares for it.
pub struct ParticipantMention {
    pub entity: EntityId,
    pub spelling: String,
}

/// Refused candidates must be accounted for before the owner can seal the
/// generation. The effects are one section per admitted assertion, then,
/// only when the memory declares actors, one section of their participant
/// mentions; a new entity is created by the first mention citing it.
pub fn project_assertions(
    input: &AdmissionInput<'_>,
    holds: Option<HoldsPredicate>,
    candidates: &[BoundCandidate],
    participants: &[ParticipantMention],
    mut staged: StagedEntities<'_>,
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
    let reports = self_reports(candidates.iter().map(BoundCandidate::assertion));
    let mut rows = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let assertion = candidate.assertion();
        let ordinal = assertion.id();
        if assertion.schema_generation() != input.schema_generation_id()
            || previous.is_some_and(|last| last >= ordinal)
        {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        previous = Some(ordinal);
        let effects = project_row(
            input,
            holds,
            candidate,
            &mut staged,
            Telling::of(&reports, ordinal),
        )
        .map_err(|refusal| OwnerRefusal::Projection {
            ordinal,
            reason: refusal,
        })?;
        rows.push(effects);
    }
    let properties = candidates
        .iter()
        .filter_map(|candidate| candidate.assertion().property())
        .map(|property| property.name().to_owned())
        .collect();
    keep_unstated_amounts(&mut rows, &properties);
    keep_first_holdings(&mut rows);
    log_dropped_holders(candidates);
    for effects in &rows {
        ciborium::into_writer(effects, &mut writer).map_err(|_| OwnerRefusal::EffectsLimit)?;
    }
    if !participants.is_empty() {
        let mentions: Vec<MentionEffect<'_>> = participants
            .iter()
            .map(|participant| {
                let (creation, kind) = staged.first_mention(participant.entity);
                MentionEffect {
                    entity: participant.entity,
                    role: None,
                    provenance: MentionCitation::Participant,
                    text: Cow::Borrowed(participant.spelling.as_str()),
                    creation,
                    kind,
                    confirms: staged.first_confirmation(participant.entity),
                    source_agent: staged.first_source_agent(participant.entity),
                }
            })
            .collect();
        ciborium::into_writer(&mentions, &mut writer).map_err(|_| OwnerRefusal::EffectsLimit)?;
    }
    prepare_effects(input, writer.bytes.into_boxed_slice(), writer.max_bytes)
}

/// The facts a memory reports as told by their own subject — the content
/// of a fact whose subject is the content's subject ("Patient reports chest
/// pain since Tuesday", "Mia says she moved to Quito"). Such testimony is
/// the subject's own account of itself, so it is asserted like a fact the
/// source states. Content told by anyone else ("Lee says the lift works"),
/// content only inferred, and content the source does not assert as
/// holding stay inside the fact that carries them.
#[derive(Debug, Default, PartialEq, Eq)]
struct SelfReports {
    /// The told content, each filing its own claim, with the fact that tells it.
    told: BTreeMap<u32, u32>,
    /// The facts that tell it: the told claim is their one statement, so they
    /// file none of their own.
    tellers: HashSet<u32>,
}

fn self_reports<'a>(assertions: impl IntoIterator<Item = &'a Assertion>) -> SelfReports {
    let by_ordinal: BTreeMap<u32, &Assertion> = assertions
        .into_iter()
        .map(|assertion| (assertion.id(), assertion))
        .collect();
    let mut reports = SelfReports::default();
    for host in by_ordinal.values() {
        if host.nested() || !host.modality().is_asserted() {
            continue;
        }
        let Some(teller) = subject_entity(host) else {
            continue;
        };
        for role in host.roles() {
            let Value::Assertion(content) = &role.filler().value else {
                continue;
            };
            let Some(told) = by_ordinal.get(&content.ordinal()) else {
                continue;
            };
            if told.nested()
                && told.modality().is_asserted()
                && subject_entity(told) == Some(teller)
                && told
                    .attribution()
                    .iter()
                    .all(|step| step.basis != AttributionBasis::Inferred)
            {
                reports.told.insert(content.ordinal(), host.id());
                reports.tellers.insert(host.id());
            }
        }
    }
    reports
}

/// Keeps one claim per stated amount: drops every amount another fact of the
/// memory already states — as its value or as an amount, for any holder (one
/// "12 mois" is one claim, never one per party) — and every amount whose cell
/// is a property a fact of the memory states as its own value (the term of a
/// renewal is never filed in the renewal's price cell).
fn keep_unstated_amounts(rows: &mut [AssertionEffects<'_>], properties: &HashSet<String>) {
    let mut stated: HashSet<String> = rows
        .iter()
        .filter_map(|row| row.statement.as_ref())
        .filter_map(|statement| amount_form(&statement.object))
        .collect();
    for row in rows {
        row.amounts.retain(|amount| {
            !properties.contains(&amount.property)
                && amount_form(&amount.object).is_some_and(|object| stated.insert(object))
        });
    }
}

/// A text value in the form two statements of one amount share: compared
/// without case or spacing differences.
fn amount_form(object: &StatementObject) -> Option<String> {
    match object {
        StatementObject::Value(StatementValue::Text(text)) => Some(
            text.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase(),
        ),
        _ => None,
    }
}

/// A row's part in a self-report.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Telling {
    None,
    /// The content a subject tells of itself, and the fact that tells it.
    Told(u32),
    /// The fact that tells it.
    Teller,
}

impl Telling {
    fn of(reports: &SelfReports, ordinal: u32) -> Self {
        if let Some(&teller) = reports.told.get(&ordinal) {
            Self::Told(teller)
        } else if reports.tellers.contains(&ordinal) {
            Self::Teller
        } else {
            Self::None
        }
    }
}

fn project_row<'a, 's: 'a>(
    input: &AdmissionInput<'a>,
    holds: Option<HoldsPredicate>,
    candidate: &'a BoundCandidate,
    staged: &mut StagedEntities<'s>,
    telling: Telling,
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
        let (creation, kind) = staged.first_mention(entity);
        mentions.push(MentionEffect {
            entity,
            role: role.map(|slot| slot as u8),
            provenance,
            text: Cow::Borrowed(text),
            creation,
            kind,
            confirms: staged.first_confirmation(entity),
            source_agent: staged.first_source_agent(entity),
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

    let (statement, shared, roles, edges) = match assertion
        .predicate()
        .map(|predicate| predicate.resolution())
    {
        _ if assertion.nested() && !matches!(telling, Telling::Told(_)) => {
            (None, Vec::new(), Vec::new(), Vec::new())
        }
        Some(PredicateResolution::Declared(id)) => {
            let predicate = input
                .schema()
                .predicate(id)
                .ok_or(AdmissionReason::InvalidRoleShape)?;
            project_predicate(predicate, assertion, input.text())?
        }
        Some(PredicateResolution::Open) => project_open(assertion, input.text())?,
        None => (None, Vec::new(), Vec::new(), Vec::new()),
    };
    // A fact the source asserts files a statement, and so does one it only
    // states as possible, expected, wanted, advised or counterfactual: a modal
    // statement, evidence of what was said that never supports the fact.
    // Content its subject reports of itself files its statement and links
    // nothing. A fact the source asks about states nothing: it files no claim,
    // or holding. Its graph evidence retains the asked modality.
    let asked = assertion.modality() == Modality::Asked;
    let asserted = assertion.modality().is_asserted();
    // A fact that tells a self-report files no claim beside the told one.
    let statement = statement.filter(|_| !asked && telling != Telling::Teller);
    let (shared, roles) = if statement.is_some() {
        (shared, roles)
    } else {
        (Vec::new(), Vec::new())
    };
    let edges = if assertion.nested() {
        Vec::new()
    } else {
        edges
    };
    let literal = match assertion
        .predicate()
        .map(|predicate| predicate.resolution())
    {
        Some(PredicateResolution::Open)
            if statement.is_none()
                && !asked
                && telling != Telling::Teller
                && (!assertion.nested() || matches!(telling, Telling::Told(_))) =>
        {
            project_literal(assertion, input.text())
        }
        _ => None,
    };
    let refused = refusal(assertion, telling, statement.is_some() || literal.is_some());
    let amounts = match (&statement, asserted) {
        (Some(statement), true) => stated_amounts(assertion, statement.subject, input.text()),
        _ => Vec::new(),
    };
    // A fact files holdings exactly where it could file a statement: the
    // source asserts it, and nested content only as a self-report.
    let files_holdings = asserted && (!assertion.nested() || matches!(telling, Telling::Told(_)));
    let holdings = match holds {
        Some(predicate) if files_holdings => {
            holdings(candidate, predicate.id(), statement.as_ref(), input.text())
        }
        _ => Vec::new(),
    };
    // A holder is mentioned where the memory cites it; a member of a
    // speaker's group the memory cites nowhere is an entity the space
    // already holds and is mentioned by nothing.
    for holding in &holdings {
        if let Some(marked) = candidate
            .holdings()
            .iter()
            .find(|marked| marked.holder() == holding.holder)
            .filter(|marked| marked.citation() != Citation::Inferred)
        {
            mention(marked.holder(), None, marked.citation())?;
        }
    }
    // Words a fact states as another name of an entity mention it where
    // they stand, unless a filler already mentions it there.
    for alias in candidate.aliases() {
        let (entity, span) = (alias.entity(), alias.span());
        if mentions.iter().any(|known: &MentionEffect<'_>| {
            known.entity == entity
                && matches!(known.provenance, MentionCitation::Span(cited) if cited == span)
        }) {
            continue;
        }
        let text = match candidate.identity_name(span) {
            Some(name) => name,
            None => cited_text(span, input.text())?,
        };
        let (creation, kind) = staged.first_mention(entity);
        mentions.push(MentionEffect {
            entity,
            role: None,
            provenance: MentionCitation::Span(span),
            text: Cow::Borrowed(text),
            creation,
            kind,
            confirms: staged.first_confirmation(entity),
            source_agent: staged.first_source_agent(entity),
        });
    }
    let classes = candidate
        .classes()
        .iter()
        .map(|(entity, class)| ClassEffect {
            entity: *entity,
            class: class.as_str().to_owned(),
        })
        .collect();
    let descriptions = candidate
        .descriptions()
        .iter()
        .map(|described| DescriptionEffect {
            entity: described.entity,
            description: described.words.to_string(),
            anchor: described.anchor,
        })
        .collect();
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
        shared,
        roles,
        literal,
        amounts,
        told_by: match telling {
            Telling::Told(teller) => Some(teller),
            Telling::None | Telling::Teller => None,
        },
        edges,
        holdings,
        classes,
        descriptions,
        refused,
        unkeyed_references: candidate.unkeyed_references(),
    })
}

/// The check that kept a fact stated under a predicate from filing a claim,
/// in the order projection applies them: content held inside a frame an agent
/// holds, a question, no bound subject, then no value stated for the subject.
/// A fact whose literal subject files a statement is not refused.
/// A fact that tells a self-report is never refused: its told content files
/// the claim.
fn refusal(assertion: &Assertion, telling: Telling, files: bool) -> Option<ClaimRefusal> {
    if files || assertion.predicate().is_none() || telling == Telling::Teller {
        return None;
    }
    Some(
        if assertion.nested() && !matches!(telling, Telling::Told(_)) {
            ClaimRefusal::Nested
        } else if assertion.modality() == Modality::Asked {
            ClaimRefusal::Asked
        } else if subject_entity(assertion).is_none() && undergoer(assertion).is_none() {
            ClaimRefusal::Unbound
        } else {
            ClaimRefusal::Valueless
        },
    )
}

/// The amounts a fact states beside its value ([`AmountEffect`]): every
/// quantity filler of a qualifier or a circumstance that the source states
/// (neither inferred nor derived). A participant's amount is the fact's own
/// value, never a second one.
///
/// The amount's cell is named from the fact it belongs to: the fact's sense
/// and what the amount measures — its property ("renew" + "term duration",
/// "start" + "dose"), else its unit ("take" + "mg") when the property is one
/// of [`UNNAMED_QUANTITY_KINDS`] or only repeats words of the amount's own
/// quote ("cada 12 horas" → "start horas"). Amounts of different facts never
/// share a cell, and no cell is named by a word that only introduces the
/// amount.
fn stated_amounts(assertion: &Assertion, subject: EntityId, text: &str) -> Vec<AmountEffect> {
    let Some(sense) = assertion.predicate().map(|sense| sense.base_form()) else {
        return Vec::new();
    };
    fillers(assertion)
        .filter(|(slot, _)| {
            !matches!(
                slot,
                StructuralSlot::Subject
                    | StructuralSlot::Object
                    | StructuralSlot::Recipient
                    | StructuralSlot::Participant
                    | StructuralSlot::Origin
                    | StructuralSlot::Destination
            )
        })
        .filter_map(|(_, filler)| match (&filler.value, &filler.citation) {
            (Value::Quantity(quantity), Citation::Span(span))
                if !quantity.inferred() && !quantity.derived() =>
            {
                let quote = span.slice(text).unwrap_or_default();
                let measure = if names_measure(quantity.property(), quote) {
                    quantity.property()
                } else {
                    quantity.unit().text.trim()
                };
                if measure.is_empty() {
                    return None;
                }
                let property =
                    StateProperty::new(&format!("{sense} {measure}"), PropertyValues::One).ok()?;
                let holder = match quantity.of() {
                    Some(QuantityOf::Entity(id)) => *id,
                    _ => subject,
                };
                Some(AmountEffect {
                    holder,
                    property: property.name().to_owned(),
                    object: quantity_text(quantity),
                })
            }
            _ => None,
        })
        .collect()
}

/// Whether an amount's property label names what it measures: neither one
/// of the contract's kinds for an unnamed amount nor only words of the
/// amount's own quote.
fn names_measure(property: &str, quote: &str) -> bool {
    if property.trim().is_empty() || UNNAMED_QUANTITY_KINDS.contains(&property) {
        return false;
    }
    let quoted: HashSet<String> = quote
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect();
    !property
        .split(|ch: char| !ch.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .all(|word| quoted.contains(&word.to_lowercase()))
}

/// A declared predicate projects its statement and declared edge from its
/// bound roles. Other pairs preserve their assertion sense and roles.
fn project_predicate(
    predicate: &AssertionPredicateDef,
    assertion: &Assertion,
    text: &str,
) -> Result<Projected, AdmissionReason> {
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
        .map(|((relation, from), to)| {
            let role = |ordinal: usize| {
                let definition = &predicate.roles[ordinal];
                RelationRole::new(
                    GenericRelationSlot::of_binding(definition.structural_slot()),
                    Some(definition.name.as_ref().into()),
                )
                .map_err(|_| AdmissionReason::InvalidRoleShape)
            };
            Ok::<_, AdmissionReason>(EdgeEffect {
                ordinal: None,
                holder: None,
                relation: ProjectedRelation::Declared(relation.relation_type),
                from,
                to,
                from_role: role(usize::from(relation.from_role.ordinal()))?,
                to_role: role(usize::from(relation.to_role.ordinal()))?,
            })
        })
        .transpose()?;
    let edges = role_edges(assertion, declared)?;
    let statement = subject
        .zip(object)
        .and_then(|(subject, object)| Some((subject, object_about(subject, object, text)?)))
        .map(|(subject, object)| StatementEffect {
            subject,
            predicate: ProjectedPredicate::Declared(predicate.id),
            object,
        });
    // Only a predicate that names no relation takes its subject from the
    // fact's subject role, which a coordinated subject fills several times.
    let shared = match (&statement, object) {
        (Some(statement), Some(object)) if predicate.relation.is_none() => {
            shared_statements(assertion, statement, |co| object_about(co, object, text))
        }
        _ => Vec::new(),
    };
    Ok((statement, shared, Vec::new(), edges))
}

/// A fact's projection: its statement, the statements its co-subjects file
/// beside it, the statements its further values file beside it, and its edges.
type Projected = (
    Option<StatementEffect>,
    Vec<StatementEffect>,
    Vec<StatementEffect>,
    Vec<EdgeEffect>,
);

/// The statement each co-subject of a fact files beside the fact's own
/// statement about its entity subject: the same predicate, with the value
/// the fact states for that co-subject ("Priya and Tomasz have a book club
/// call every first Monday" → Tomasz has the book club call, as Priya does).
/// A statement about any other entity than the fact's subject — an
/// undergoer, a declared relation's endpoint — has no co-subjects.
fn shared_statements(
    assertion: &Assertion,
    statement: &StatementEffect,
    value: impl Fn(EntityId) -> Option<StatementObject>,
) -> Vec<StatementEffect> {
    if subject_entity(assertion) != Some(statement.subject) {
        return Vec::new();
    }
    co_subjects(assertion)
        .into_iter()
        .filter_map(|(_, co)| {
            Some(StatementEffect {
                subject: co,
                predicate: statement.predicate,
                object: value(co)?,
            })
        })
        .collect()
}

/// An open sense projects a statement about its entity subject (the one
/// [`subject_entity`] names) and typed edges between entity-role bindings.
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
fn project_open(assertion: &Assertion, text: &str) -> Result<Projected, AdmissionReason> {
    let edges = role_edges(assertion, None)?;
    let (subject, undergoer) = match (subject_entity(assertion), undergoer(assertion)) {
        (Some(subject), _) => (subject, false),
        (None, Some(undergoer)) => (undergoer, true),
        (None, None) => return Ok((None, Vec::new(), Vec::new(), edges)),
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
        return Ok((None, Vec::new(), Vec::new(), edges));
    }
    // A property's value is never the words of when it holds ("renew the
    // contract for 2 years" states no price); only a typed time is.
    let value = |subject| {
        stated_value(assertion, Some(subject), text, property, undergoer).or_else(|| {
            cited_time(assertion).filter(|object| {
                !property || matches!(object, StatementObject::Value(StatementValue::Time(_)))
            })
        })
    };
    let statement = value(subject).map(|object| StatementEffect {
        subject,
        predicate,
        object,
    });
    let shared = statement
        .as_ref()
        .map(|statement| shared_statements(assertion, statement, value))
        .unwrap_or_default();
    let roles = match &statement {
        Some(statement) if !property => further_values(assertion, statement, text, undergoer),
        _ => Vec::new(),
    };
    Ok((statement, shared, roles, edges))
}

/// The statement each value the fact states for its subject files beside
/// `statement`, the one holding its first: every other recipient, destination,
/// object and participant, each value once ("Velk got Jivara this new pup" →
/// Velk get "this new pup", and Velk get Jivara). The object of a fact stated
/// of its undergoer is the subject itself, never a value. A slot's values are
/// its referents ([`slot_referents`]), so a referent given both as its words
/// and as its resolution files one statement.
fn further_values(
    assertion: &Assertion,
    statement: &StatementEffect,
    text: &str,
    undergoer: bool,
) -> Vec<StatementEffect> {
    let mut stated = vec![statement.object.clone()];
    let mut roles = Vec::new();
    for slot in [
        StructuralSlot::Destination,
        StructuralSlot::Object,
        StructuralSlot::Recipient,
        StructuralSlot::Participant,
    ] {
        if undergoer && slot == StructuralSlot::Object {
            continue;
        }
        for filler in slot_referents(assertion, slot) {
            if entity(filler) == Some(statement.subject) {
                continue;
            }
            let Some(object) = object_about(statement.subject, filler, text) else {
                continue;
            };
            if stated.contains(&object) {
                continue;
            }
            stated.push(object.clone());
            roles.push(StatementEffect {
                subject: statement.subject,
                predicate: statement.predicate,
                object,
            });
        }
    }
    roles
}

/// The entity a fact that names no subject at all is about: what it affects
/// ("Sensor T-12 was recalibrated on Friday" → Sensor T-12). Its statement
/// holds what the fact states of that entity, never the entity itself.
fn undergoer(assertion: &Assertion) -> Option<EntityId> {
    if assertion
        .roles()
        .iter()
        .any(|role| matches!(role, Role::Subject(_)))
    {
        return None;
    }
    slot_filler(assertion, StructuralSlot::Object).and_then(entity)
}

/// The words a fact that binds no entity names its subject by, and whether
/// they name what the fact affects rather than its agent: its first literal
/// `subject` filler, else, for a fact naming no subject at all, its literal
/// object ("the back-up was restored on Friday" → "the back-up").
fn literal_subject(assertion: &Assertion) -> Option<(&CitedValue, bool)> {
    if subject_entity(assertion).is_some() || undergoer(assertion).is_some() {
        return None;
    }
    let literal = |filler: &&CitedValue| matches!(filler.value, Value::Literal(_));
    let mut subjects = assertion.roles().iter().filter_map(|role| match role {
        Role::Subject(filler) => Some(filler),
        _ => None,
    });
    match subjects.next() {
        Some(first) => std::iter::once(first)
            .chain(subjects)
            .find(literal)
            .map(|filler| (filler, false)),
        None => slot_filler(assertion, StructuralSlot::Object)
            .filter(literal)
            .map(|filler| (filler, true)),
    }
}

/// A fact that binds no entity files its statement about the words naming
/// its subject ([`literal_subject`]), with their reference record's label.
/// Its value is the one [`stated_value`] reads, else the time the fact cites;
/// a fact stating neither files none.
///
/// - Clinical note "The patient's daughter called the ward" → "The patient's
///   daughter" call "the ward".
/// - Ops log "the back-up was restored on Friday" → "the back-up" restore
///   Friday.
fn project_literal(assertion: &Assertion, text: &str) -> Option<LiteralEffect> {
    let (filler, undergoer) = literal_subject(assertion)?;
    let Value::Literal(words) = &filler.value else {
        return None;
    };
    let subject = LiteralSubject::new(
        words,
        filler
            .reference
            .as_ref()
            .map(brain_core::nodes::RoleReference::label),
    )?;
    let property = assertion.property().is_some();
    let object = stated_value(assertion, None, text, property, undergoer).or_else(|| {
        cited_time(assertion).filter(|object| {
            !property || matches!(object, StatementObject::Value(StatementValue::Time(_)))
        })
    })?;
    Some(LiteralEffect {
        subject,
        predicate: if property {
            ProjectedPredicate::Property
        } else {
            ProjectedPredicate::Open
        },
        object,
    })
}

/// Preserve each pair of entity bindings, ordered by structural slot and then
/// by source position. The declared pair uses the schema's direction.
fn role_edges(
    assertion: &Assertion,
    declared: Option<EdgeEffect>,
) -> Result<Vec<EdgeEffect>, AdmissionReason> {
    let mut bindings = Vec::new();
    for (position, (slot, filler)) in (0u32..).zip(fillers(assertion)) {
        let Some(entity) = entity(filler) else {
            continue;
        };
        let qualifier = match assertion.roles().get(position as usize) {
            Some(Role::Qualifier { label, .. }) => Some(label),
            _ => None,
        };
        if qualifier.is_some_and(|name| &**name == crate::space_assertion::REFERENT_QUALIFIER) {
            continue;
        }
        let role = RelationRole::new(
            GenericRelationSlot::of_binding(slot),
            filler.schema_role.as_ref().or(qualifier).cloned(),
        )
        .map_err(|_| AdmissionReason::InvalidRoleShape)?;
        bindings.push((slot as u8, position, entity, role));
    }
    bindings.sort_by_key(|binding| (binding.0, binding.1));
    let mut edges = Vec::new();
    for (index, (_, holder, from, from_role)) in bindings.iter().enumerate() {
        for (_, ordinal, to, to_role) in &bindings[index + 1..] {
            if from == to
                || declared.as_ref().is_some_and(|edge| {
                    (edge.from == *from
                        && edge.to == *to
                        && edge.from_role == *from_role
                        && edge.to_role == *to_role)
                        || (edge.to == *from
                            && edge.from == *to
                            && edge.to_role == *from_role
                            && edge.from_role == *to_role)
                })
            {
                continue;
            }
            edges.push(EdgeEffect {
                ordinal: Some(*ordinal),
                holder: Some(*holder),
                relation: ProjectedRelation::Sense,
                from: *from,
                to: *to,
                from_role: from_role.clone(),
                to_role: to_role.clone(),
            });
        }
    }
    edges.splice(0..0, declared);
    Ok(edges)
}

/// The value a fact states for its subject, in this order:
/// - the destination of a transition, where it ends ("Leah moved from Boston
///   to Denver" → Denver; "Acme cut the renewal to $45,000" → $45,000);
/// - its object ("Mia adopted a cat" → a cat; "T-12 reads 36.1 C" → 36.1 C);
/// - the recipient or another participant ("Mia called Ana" → Ana), else,
///   for a fact stating no property, another referent its coordinated
///   subject names ("Ana and Kai married" → Kai for Ana, Ana for Kai);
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
///
/// A filler that only restates the property ([`restates_property`]) names
/// what the property is about, never its value: the value is the fact's next
/// stated one ("source records to be retained for 7 years", object "source
/// records", property `source records retention period` → 7 years), and a
/// fact stating no other value states none.
fn stated_value(
    assertion: &Assertion,
    subject: Option<EntityId>,
    text: &str,
    property: bool,
    undergoer: bool,
) -> Option<StatementObject> {
    if let Some(stated) = stated_time_value(assertion) {
        return Some(stated);
    }
    let named = assertion.property().filter(|_| property);
    let value = |filler: &CitedValue| match &filler.value {
        Value::Quantity(quantity) if property => Some(quantity_text(quantity)),
        _ if named.is_some_and(|named| restates_property(filler, named, text)) => None,
        _ => match subject {
            Some(subject) => object_about(subject, filler, text),
            None => statement_object(filler, text),
        },
    };
    [
        StructuralSlot::Destination,
        StructuralSlot::Object,
        StructuralSlot::Recipient,
        StructuralSlot::Participant,
    ]
    .into_iter()
    .filter(|slot| !(undergoer && *slot == StructuralSlot::Object))
    .find_map(|slot| slot_filler(assertion, slot).and_then(value))
    .or_else(|| {
        (!property)
            .then(|| subject.and_then(|subject| co_participant(assertion, subject)))
            .flatten()
    })
    .or_else(|| {
        fillers(assertion).find_map(|(slot, filler)| match (&filler.value, slot) {
            (Value::Quantity(_), StructuralSlot::Quantity) => value(filler),
            _ => None,
        })
    })
    .or_else(|| {
        fillers(assertion).find_map(|(slot, filler)| match (&filler.value, slot) {
            (Value::Time(time), StructuralSlot::Qualifiers) if time.span().is_some() => {
                time_object(time)
            }
            _ => None,
        })
    })
}

/// Whether a filler's words only restate the property its fact states a
/// value of: it has words, and every one of them is a word of the property's
/// name, whatever the case ("source records" for `source records retention
/// period`, "Notice" for `notice period`). A quantity or a time is a value,
/// never a restatement; a filler with any word of its own ("offline" for
/// `status`, "Berlin office" for `office location`) is a value.
fn restates_property(filler: &CitedValue, property: &StateProperty, text: &str) -> bool {
    let words = match (&filler.value, filler.citation) {
        (Value::Literal(literal), _) => &**literal,
        (Value::Entity { .. }, Citation::Span(span)) => match span.slice(text) {
            Ok(cited) => cited,
            Err(_) => return false,
        },
        (
            Value::Entity {
                text: Some(named), ..
            },
            _,
        ) => &**named,
        _ => return false,
    };
    let lowered = |words: &str| -> Vec<String> {
        words
            .split(|ch: char| !ch.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    let named: HashSet<String> = lowered(property.name()).into_iter().collect();
    let words = lowered(words);
    !words.is_empty() && words.iter().all(|word| named.contains(word))
}

/// The first referent of a fact's coordinated subject other than `subject`.
fn co_participant(assertion: &Assertion, subject: EntityId) -> Option<StatementObject> {
    assertion.roles().iter().find_map(|role| match role {
        Role::Subject(filler) => entity(filler)
            .filter(|id| *id != subject)
            .map(StatementObject::Entity),
        _ => None,
    })
}

/// The time a fact states as its value (its `value` qualifier), typed so
/// two statements of one time compare equal however the source wrote it:
/// "7:30", "07:30" and "half past seven" → `T07:30`; "10 Uhr" and "10:00" →
/// `T10:00`.
fn stated_time_value(assertion: &Assertion) -> Option<StatementObject> {
    assertion.roles().iter().find_map(|role| match role {
        Role::Qualifier { label, value } if &**label == STATED_TIME_VALUE => match &value.value {
            Value::Time(time) => {
                StatedTime::of(time).map(|time| StatementObject::Value(StatementValue::Time(time)))
            }
            _ => None,
        },
        _ => None,
    })
}

/// A cited time as a statement value: the stated time it names
/// ([`StatedTime::of`]: a repeating time as its rule, otherwise its
/// normalized value), else the words cited for it.
fn time_object(time: &AssertionTime) -> Option<StatementObject> {
    StatedTime::of(time)
        .map(StatementValue::Time)
        .or_else(|| {
            time.text()
                .map(|text| StatementValue::Text(text.to_owned()))
        })
        .map(StatementObject::Value)
}

/// Whether a projected statement's value is the very time its fact cites
/// ("the filing deadline is March 3" with time March 3): such a time says
/// what the value is, never when the claim holds.
#[must_use]
pub fn value_is_cited_time(assertion: &Assertion, object: &StatementObject) -> bool {
    let Some(time) = assertion.time().filter(|time| time.span().is_some()) else {
        return false;
    };
    match object {
        StatementObject::Value(StatementValue::Time(value)) => {
            StatedTime::of(time).is_some_and(|cited| cited == *value)
        }
        StatementObject::Value(StatementValue::Text(value)) => {
            time.text().is_some_and(|cited| cited == value)
        }
        _ => false,
    }
}

/// Every form in which a statement could carry a value the fact states, from
/// each filler other than its subject: an entity as itself, a literal as its
/// text, an amount as its cited words and its canonical amount and unit, a
/// time as the stated time its value names ([`StatedTime`]) and its cited
/// words. A derived memory's denial is matched against its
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
                StatedTime::of(time)
                    .map(StatementValue::Time)
                    .into_iter()
                    .chain(
                        time.text()
                            .map(|text| StatementValue::Text(text.to_owned())),
                    )
                    .map(StatementObject::Value),
            ),
            _ => forms.extend(statement_object(filler, text)),
        }
    }
    forms
}

/// One event per memory whose composed holders filed no holding, counting
/// each reason.
fn log_dropped_holders(candidates: &[BoundCandidate]) {
    let mut dropped = candidates
        .iter()
        .flat_map(BoundCandidate::dropped_holders)
        .peekable();
    if dropped.peek().is_none() {
        return;
    }
    let mut counts = [0_u32; 6];
    for reason in dropped {
        counts[match reason {
            MissingHolderEvidence::QuoteOutsideFact => 0,
            MissingHolderEvidence::QuoteOfAnotherRole => 1,
            MissingHolderEvidence::NoFiller => 2,
            MissingHolderEvidence::NothingBound => 3,
            MissingHolderEvidence::HoldsItself => 4,
            MissingHolderEvidence::UnnamedHeld => 5,
        }] += 1;
    }
    tracing::debug!(
        quote_outside_fact = counts[0],
        quote_of_another_role = counts[1],
        no_filler = counts[2],
        nothing_bound = counts[3],
        holds_itself = counts[4],
        unnamed_held = counts[5],
        "holders dropped"
    );
}

/// Keeps one claim per holding in a memory: a holding an earlier fact
/// already files ("my ferrets" twice in one turn) is dropped from later ones.
fn keep_first_holdings(rows: &mut [AssertionEffects<'_>]) {
    let mut filed: Vec<HoldingEffect> = Vec::new();
    for row in rows {
        row.holdings.retain(|holding| {
            let fresh = !filed.contains(holding);
            if fresh {
                filed.push(holding.clone());
            }
            fresh
        });
    }
}

/// The holdings one fact files under `predicate`, the system
/// `brain:holds`:
/// - each holder its words mark on a filler, affirmed whatever the fact's
///   polarity, since a possessive is presupposed ("I never fed your dog");
/// - when the fact states a holding ("I have two ferrets", "Ana and Kai
///   have a dog"), its object held by its entity subject and each
///   co-subject, with the fact's polarity.
///
/// The fact's own statement is never filed twice: a fact already stated
/// under `predicate` files no holding of the same value.
fn holdings(
    candidate: &BoundCandidate,
    predicate: PredicateId,
    statement: Option<&StatementEffect>,
    text: &str,
) -> Vec<HoldingEffect> {
    let assertion = candidate.assertion();
    let marked = candidate
        .holdings()
        .iter()
        .map(|holding: &BoundHolding| HoldingEffect {
            holder: holding.holder(),
            predicate,
            object: holding.held().clone(),
            denied: false,
        });
    let stated = candidate
        .holding()
        .then(|| {
            let object = slot_filler(assertion, StructuralSlot::Object)?;
            let subject = subject_entity(assertion)?;
            let denied = assertion.polarity() == Polarity::Negative;
            Some(
                std::iter::once(subject)
                    .chain(co_subjects(assertion).into_iter().map(|(_, co)| co))
                    .filter_map(|holder| {
                        Some(HoldingEffect {
                            holder,
                            predicate,
                            object: object_about(holder, object, text)
                                .filter(|object| *object != StatementObject::Entity(holder))?,
                            denied,
                        })
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .flatten()
        .unwrap_or_default();
    let mut filed: Vec<HoldingEffect> = Vec::new();
    for holding in marked.chain(stated) {
        let restates = statement.is_some_and(|statement| {
            statement.predicate == ProjectedPredicate::Declared(predicate)
                && statement.subject == holding.holder
                && statement.object == holding.object
        });
        if !restates && !filed.contains(&holding) {
            filed.push(holding);
        }
    }
    filed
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

/// The referents one structural slot names. A slot holding a resolution (an
/// entity, or a value resolved from context) names its resolutions, each one
/// referent, and its verbatim words only spell them ("I won my first
/// tournament" → "Velk's first tournament"; "Mia invited Ana and Kai" → Ana,
/// Kai). A slot holding only quoted words names each value they quote ("The
/// pharmacy stocked aspirin and ibuprofen" → aspirin, ibuprofen).
fn slot_referents(assertion: &Assertion, slot: StructuralSlot) -> Vec<&CitedValue> {
    let filled: Vec<&CitedValue> = fillers(assertion)
        .filter_map(|(actual, filler)| (actual == slot).then_some(filler))
        .collect();
    let resolved: Vec<&CitedValue> = filled
        .iter()
        .copied()
        .filter(|filler| !is_quoted_words(filler))
        .collect();
    if resolved.is_empty() {
        filled
    } else {
        resolved
    }
}

/// Whether a filler is the words a source quotes, not a referent resolved
/// from them.
fn is_quoted_words(filler: &CitedValue) -> bool {
    matches!(filler.citation, Citation::Span(_)) && entity(filler).is_none()
}

/// A slot may hold one referent twice, as its verbatim surface ("I", "my
/// first tournament") and as its resolution (the creator, "Velk's first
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
pub fn statement_object(object: &CitedValue, text: &str) -> Option<StatementObject> {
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

/// The time the source cites for the fact: the stated time its normalized
/// value names ("2026-03-02", "T09:30") when resolved, otherwise the cited
/// words ("two days later"). A time the fact only inherits from its memory,
/// citing no words, is none.
fn cited_time(assertion: &Assertion) -> Option<StatementObject> {
    let time = assertion.time()?;
    time.span()?;
    time_object(time)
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
    let shared = match &effects.statement {
        Some(statement) => effects
            .shared
            .iter()
            .chain(&effects.roles)
            .all(|shared| shared.predicate == statement.predicate),
        None => effects.shared.is_empty() && effects.roles.is_empty(),
    };
    let edges = effects.edges.iter().all(|edge| {
        matches!(
            (&edge.relation, edge.ordinal, edge.holder, resolution),
            (
                ProjectedRelation::Declared(_),
                None,
                None,
                Some(PredicateResolution::Declared(_))
            ) | (ProjectedRelation::Sense, Some(_), Some(_), Some(_))
        )
    });
    statement && shared && edges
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
            || (row.assertion().nested() && !effects.edges.is_empty())
            || (row.assertion().nested() && effects.told_by.is_none() && !effects.holdings.is_empty())
            || !effects
                .holdings
                .iter()
                .map(|holding| holding.holder)
                .chain(effects.classes.iter().map(|class| class.entity))
                .chain(effects.descriptions.iter().map(|described| described.entity))
                .all(|entity| effects.mentions.iter().any(|mention| mention.entity == entity))
            || !projects_row_predicate(row.assertion(), &effects)
        {
            return Err(OwnerRefusal::EffectsMismatch);
        }
        rows.push(ReplayAssertionEffects { row, effects });
    }
    let participants: Vec<MentionEffect<'static>> = if reader.position() == bytes.len() as u64 {
        Vec::new()
    } else {
        ciborium::from_reader(&mut reader)
            .map_err(|error| OwnerRefusal::Publication(Box::new(error)))?
    };
    if reader.position() != bytes.len() as u64
        || participants.iter().any(|mention| {
            mention.role.is_some() || !matches!(mention.provenance, MentionCitation::Participant)
        })
    {
        return Err(OwnerRefusal::EffectsMismatch);
    }
    Ok(ReplayEffects {
        assertions: rows,
        participants,
    })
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
            reference: None,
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
                    reference: None,
                })
            })
            .collect();
        fact_in(text, roles, circumstances, property)
    }

    /// An open fact over the whole `text` with `roles` and `circumstances`.
    fn fact_in(
        text: &str,
        roles: Vec<Role>,
        circumstances: Vec<Circumstance>,
        property: Option<StateProperty>,
    ) -> Assertion {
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

    fn time_value(value: &str) -> Option<StatementObject> {
        Some(StatementObject::Value(StatementValue::Time(
            StatedTime::parse(value).unwrap(),
        )))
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
        assert_eq!(value(&left, text), time_value("2026-05-02"));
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
        assert_eq!(value(&moved, text), time_value("T10:00"));

        // Clinical schedule property whose value is a clock time: the cited time is the value.
        let text = "Rounds are at 07:30";
        moved = fact(
            text,
            vec![Role::Subject(entity(text, "Rounds", SUBJECT))],
            Some(time(text, "07:30", "T07:30", TimePrecision::Minute)),
            Some(StateProperty::new("start time", brain_core::nodes::PropertyValues::One).unwrap()),
        );
        assert_eq!(value(&moved, text), time_value("T07:30"));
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

    /// A fact with the given kind, modality, nesting and attribution basis.
    fn told(
        text: &str,
        quote: &str,
        id: u32,
        sense: &str,
        roles: Vec<Role>,
        nested: bool,
        basis: brain_core::nodes::AttributionBasis,
    ) -> Assertion {
        Assertion::new(
            brain_core::nodes::AssertionParts {
                id,
                text: quote.into(),
                span: span(text, quote),
                kind: AssertionKind::Event,
                predicate: Some(
                    AssertionPredicate::new(
                        sense.into(),
                        "sense".into(),
                        None,
                        None,
                        "en".into(),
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
                attribution: vec![brain_core::nodes::Attribution {
                    agent: brain_core::nodes::AttributionAgent::Creator,
                    basis,
                    span: None,
                }],
                links: Vec::new(),
                nested,
                schema_generation: SchemaGenerationId::from_bytes([3; 32]),
                fallback: Fallback::Open,
            },
            text,
        )
        .unwrap()
    }

    fn content(text: &str, quote: &str, ordinal: u32) -> Role {
        use brain_core::nodes::assertion_derivation::{DerivationGeneration, DerivationKey};
        let key = DerivationKey::new(
            brain_core::MemoryId::from_raw(79_228_162_514_264_619_068_520_726_528),
            DerivationGeneration::new(1).unwrap(),
        )
        .unwrap();
        Role::Content {
            value: cited(text, quote, Value::Assertion(key.assertion_id(ordinal))),
            question: None,
        }
    }

    #[test]
    fn content_a_subject_tells_of_itself_is_asserted_and_anothers_account_is_not() {
        use brain_core::nodes::AttributionBasis::{Inferred, Stated};
        // Clinical note, chat and HR record: the teller is the content's subject.
        for (text, teller, told_quote, report_quote) in [
            (
                "Patient reports chest pain since Tuesday",
                "Patient",
                "chest pain since Tuesday",
                "Patient reports",
            ),
            (
                "Mia says she moved to Quito",
                "Mia",
                "she moved to Quito",
                "Mia says",
            ),
            (
                "Kai confirmed he paid the rent",
                "Kai",
                "he paid the rent",
                "Kai confirmed",
            ),
        ] {
            let report = told(
                text,
                report_quote,
                1,
                "report",
                vec![
                    Role::Subject(entity(text, teller, SUBJECT)),
                    content(text, told_quote, 2),
                ],
                false,
                Stated,
            );
            let content_of = |subject: EntityId, basis| {
                told(
                    text,
                    told_quote,
                    2,
                    "have",
                    vec![Role::Subject(cited(
                        text,
                        told_quote,
                        Value::Entity {
                            id: subject,
                            text: None,
                            open_type: None,
                        },
                    ))],
                    true,
                    basis,
                )
            };
            let own = [report.clone(), content_of(SUBJECT, Stated)];
            assert_eq!(
                self_reports(&own),
                SelfReports {
                    told: BTreeMap::from([(2, 1)]),
                    tellers: HashSet::from([1]),
                },
                "{text}"
            );
            // Someone else's account of another referent stays inside the report.
            let other = [report.clone(), content_of(PLACE, Stated)];
            assert_eq!(self_reports(&other), SelfReports::default(), "{text}");
            // Content only inferred is never asserted.
            let inferred = [report, content_of(SUBJECT, Inferred)];
            assert_eq!(self_reports(&inferred), SelfReports::default(), "{text}");
        }
    }

    #[test]
    fn a_fact_that_names_no_doer_states_what_happened_to_what_it_affects() {
        // IoT, logistics and ops: an agentless passive is about what it affects,
        // and its value is when it happened, never the entity itself.
        for (text, affected, when, day) in [
            (
                "Sensor T-12 was recalibrated on Friday",
                "Sensor T-12",
                "on Friday",
                "2026-12-18",
            ),
            (
                "Truck 14 was unloaded on Tuesday",
                "Truck 14",
                "on Tuesday",
                "2026-12-15",
            ),
            (
                "Server db-7 was restarted on May 2",
                "Server db-7",
                "on May 2",
                "2026-05-02",
            ),
        ] {
            let passive = fact(
                text,
                vec![Role::Object(entity(text, affected, PLACE))],
                Some(time(text, when, day, TimePrecision::Day)),
                None,
            );
            let (statement, _, _, edges) = project_open(&passive, text).unwrap();
            let statement = statement.expect(text);
            assert_eq!(statement.subject, PLACE, "{text}");
            assert_eq!(Some(statement.object), time_value(day), "{text}");
            assert!(edges.is_empty(), "{text}");
        }
        // A fact whose subject is stated but no entity keeps no statement.
        let text = "The blood pressure dropped to 130/85";
        let dropped = fact(
            text,
            vec![
                Role::Subject(literal(text, "The blood pressure")),
                Role::Destination(literal(text, "130/85")),
            ],
            None,
            None,
        );
        assert!(project_open(&dropped, text).unwrap().0.is_none());
    }

    #[test]
    fn a_role_given_as_its_words_and_as_its_resolution_files_one_statement() {
        // Chat, clinical and logistics records: a role filled with both its
        // verbatim words and the referent they resolve to states one value,
        // and each distinct entity a coordinated role names states its own.
        const OTHER: EntityId = EntityId::from_bytes([4; 16]);
        let resolved = |referent: &str| CitedValue {
            value: Value::Literal(referent.into()),
            citation: Citation::Inferred,
            schema_role: None,
            reference: None,
        };
        for (text, subject, words, referent, first, second) in [
            (
                "Velk got Ana and Kai his new pup",
                "Velk",
                "his new pup",
                "Velk's new pup",
                "Ana",
                "Kai",
            ),
            (
                "Dr. Chen sent Ravi and Mia her lab summary",
                "Dr. Chen",
                "her lab summary",
                "Dr. Chen's lab summary",
                "Ravi",
                "Mia",
            ),
            (
                "Depot 4 shipped Store 2 and Store 9 its spare pallets",
                "Depot 4",
                "its spare pallets",
                "Depot 4's spare pallets",
                "Store 2",
                "Store 9",
            ),
        ] {
            let assertion = fact(
                text,
                vec![
                    Role::Subject(entity(text, subject, SUBJECT)),
                    Role::Object(literal(text, words)),
                    Role::Object(resolved(referent)),
                    Role::Recipient(entity(text, first, PLACE)),
                    Role::Recipient(entity(text, second, OTHER)),
                ],
                None,
                None,
            );
            let (statement, _, roles, _) = project_open(&assertion, text).unwrap();
            let objects: Vec<StatementObject> = statement
                .into_iter()
                .chain(roles)
                .map(|statement| statement.object)
                .collect();
            assert_eq!(objects.len(), 3, "{text}: {objects:?}");
            for expected in [
                text_value(referent).unwrap(),
                StatementObject::Entity(PLACE),
                StatementObject::Entity(OTHER),
            ] {
                assert!(objects.contains(&expected), "{text}: {objects:?}");
            }
        }
    }

    #[test]
    fn each_value_a_role_quotes_without_a_resolution_files_its_own_statement() {
        // Pharmacy, warehouse and course records: coordinated quoted values of
        // one role are distinct values, each stated once.
        for (text, subject, first, second) in [
            (
                "The pharmacy stocked aspirin and ibuprofen",
                "The pharmacy",
                "aspirin",
                "ibuprofen",
            ),
            (
                "Bay 3 holds pallets and crates",
                "Bay 3",
                "pallets",
                "crates",
            ),
            (
                "The course covers lexing and parsing",
                "The course",
                "lexing",
                "parsing",
            ),
        ] {
            let assertion = fact(
                text,
                vec![
                    Role::Subject(entity(text, subject, SUBJECT)),
                    Role::Object(literal(text, first)),
                    Role::Object(literal(text, second)),
                ],
                None,
                None,
            );
            let (statement, _, roles, _) = project_open(&assertion, text).unwrap();
            let objects: Vec<StatementObject> = statement
                .into_iter()
                .chain(roles)
                .map(|statement| statement.object)
                .collect();
            assert_eq!(
                objects,
                vec![text_value(first).unwrap(), text_value(second).unwrap()],
                "{text}"
            );
        }
    }

    fn quantity(text: &str, quote: &str, property: &str, inferred: bool) -> CitedValue {
        quantity_in(text, quote, quote, property, inferred)
    }

    /// A quantity cited by `quote`, whose amount and unit are the two words of
    /// `amount` inside it.
    fn quantity_in(
        text: &str,
        quote: &str,
        amount: &str,
        property: &str,
        inferred: bool,
    ) -> CitedValue {
        let (value, unit) = amount.split_once(' ').unwrap();
        cited(
            text,
            quote,
            Value::Quantity(Box::new(
                Quantity::new(
                    brain_core::nodes::QuantityParts {
                        value: QuantityValue::Value(value.into()),
                        unit: brain_core::nodes::QuantityUnit {
                            text: unit.into(),
                            code: None,
                        },
                        property: property.into(),
                        of: None,
                        bound: brain_core::nodes::QuantityBound::Exact,
                        subset_of: None,
                        inferred,
                        derived: false,
                        spans: brain_core::nodes::QuantitySpans {
                            value: Some(span(text, value)),
                            unit: Some(span(text, unit)),
                            of: None,
                        },
                    },
                    text,
                )
                .unwrap(),
            )),
        )
    }

    #[test]
    fn an_amount_stated_beside_a_facts_value_is_the_value_of_what_it_measures() {
        // Contract term, medication dose, outage duration.
        for (text, amount, property, stated) in [
            (
                "Acme renewed the contract for 2 years",
                "2 years",
                "term duration",
                "2 years",
            ),
            (
                "The patient started amlodipine 5 mg",
                "5 mg",
                "dose",
                "5 mg",
            ),
            (
                "payments-api returned errors for 14 minutes",
                "14 minutes",
                "error duration",
                "14 minutes",
            ),
        ] {
            let renewed = fact(
                text,
                vec![
                    Role::Subject(entity(text, text.split(' ').next().unwrap(), SUBJECT)),
                    Role::Qualifier {
                        label: property.into(),
                        value: quantity(text, amount, property, false),
                    },
                ],
                None,
                None,
            );
            let amounts = stated_amounts(&renewed, SUBJECT, text);
            assert_eq!(amounts.len(), 1, "{text}");
            assert_eq!(amounts[0].holder, SUBJECT);
            // Named from the fact it belongs to: its sense, then the measure.
            assert_eq!(amounts[0].property, format!("change {property}"));
            assert_eq!(Some(&amounts[0].object), text_value(stated).as_ref());
            // An amount the source only implies is no stated value.
            let implied = fact(
                text,
                vec![
                    Role::Subject(entity(text, text.split(' ').next().unwrap(), SUBJECT)),
                    Role::Qualifier {
                        label: property.into(),
                        value: quantity(text, amount, property, true),
                    },
                ],
                None,
                None,
            );
            assert!(stated_amounts(&implied, SUBJECT, text).is_empty(), "{text}");
        }
        // An amount whose label names no measure — the contract's unnamed
        // kind, or a word that only introduces it in the quote ("cada",
        // "pour") — takes its unit as the measure.
        for (text, quote, amount, label, cell) in [
            (
                "Sie nimmt Metoprolol 50 mg täglich",
                "50 mg",
                "50 mg",
                "quantity",
                "change mg",
            ),
            (
                "Empezó naproxeno cada 12 horas",
                "cada 12 horas",
                "12 horas",
                "cada",
                "change horas",
            ),
            (
                "Globex a renouvelé pour 12 mois",
                "pour 12 mois",
                "12 mois",
                "pour",
                "change mois",
            ),
        ] {
            let taken = fact(
                text,
                vec![
                    Role::Subject(entity(text, text.split(' ').next().unwrap(), SUBJECT)),
                    Role::Qualifier {
                        label: label.into(),
                        value: quantity_in(text, quote, amount, label, false),
                    },
                ],
                None,
                None,
            );
            let amounts = stated_amounts(&taken, SUBJECT, text);
            assert_eq!(amounts.len(), 1, "{text}");
            assert_eq!(amounts[0].property, cell, "{text}");
        }
    }

    /// A required one-valued property of `holder` over the whole `text`,
    /// with `object` as its object and `amount` as a stated duration beside it.
    fn rule_value(
        text: &str,
        property: &str,
        object: Option<CitedValue>,
        amount: Option<&str>,
    ) -> Assertion {
        let mut roles = vec![Role::Subject(entity(text, "Atlas", SUBJECT))];
        roles.extend(object.map(Role::Object));
        let circumstances = amount
            .map(|amount| Circumstance::Quantity(quantity(text, amount, "duration", false)))
            .into_iter()
            .collect();
        fact_in(
            text,
            roles,
            circumstances,
            Some(StateProperty::new(property, PropertyValues::One).unwrap()),
        )
    }

    #[test]
    fn a_property_value_is_never_the_words_that_only_restate_the_property() {
        // Records policy, live composer shape: the retained records as the
        // object and the period as a stated duration beside them.
        let text = "Atlas source records must be retained for 7 years";
        let folded = rule_value(
            text,
            "source records retention period",
            Some(literal(text, "source records")),
            Some("7 years"),
        );
        assert_eq!(value(&folded, text), text_value("7 years"));
        // The same with the period as the object.
        let placed = rule_value(
            text,
            "source records retention period",
            Some(quantity(text, "7 years", "quantity", false)),
            None,
        );
        assert_eq!(value(&placed, text), value(&folded, text));
        // Case never makes words a value of their own.
        let text = "Atlas Source Records must be retained for 7 years";
        let cased = rule_value(
            text,
            "source records retention period",
            Some(literal(text, "Source Records")),
            Some("7 years"),
        );
        assert_eq!(value(&cased, text), text_value("7 years"));
        // A restatement beside no other value states no value at all.
        let text = "Atlas source records have a retention period";
        let bare = rule_value(
            text,
            "source records retention period",
            Some(literal(text, "source records")),
            None,
        );
        assert_eq!(value(&bare, text), None);
    }

    #[test]
    fn a_property_value_with_words_of_its_own_stays_the_value() {
        // Device status: "offline" is the status, the duration only how long.
        let text = "Atlas has been offline for 3 hours";
        let status = rule_value(
            text,
            "status",
            Some(literal(text, "offline")),
            Some("3 hours"),
        );
        assert_eq!(value(&status, text), text_value("offline"));
        // Office: one shared word never makes the value a restatement.
        let text = "Atlas works from the Berlin office for 2 years";
        let office = rule_value(
            text,
            "office location",
            Some(literal(text, "Berlin office")),
            Some("2 years"),
        );
        assert_eq!(value(&office, text), text_value("Berlin office"));
        // A fact stating no property keeps its object whatever its words.
        let text = "Atlas retains source records for 7 years";
        let open = fact(
            text,
            vec![
                Role::Subject(entity(text, "Atlas", SUBJECT)),
                Role::Object(literal(text, "source records")),
            ],
            None,
            None,
        );
        assert_eq!(value(&open, text), text_value("source records"));
    }

    #[test]
    fn an_amount_another_fact_of_the_memory_states_files_once() {
        const OTHER: EntityId = EntityId::from_bytes([7; 16]);
        let amount = |holder, property: &str, object: &str| AmountEffect {
            holder,
            property: property.into(),
            object: text_value(object).unwrap(),
        };
        let effects = |statement: Option<&str>, amounts: Vec<AmountEffect>| AssertionEffects {
            ordinal: 1,
            reference_unix_nanos: None,
            mentions: Vec::new(),
            aliases: Cow::Owned(Vec::new()),
            statement: statement.map(|object| StatementEffect {
                subject: SUBJECT,
                predicate: ProjectedPredicate::Open,
                object: text_value(object).unwrap(),
            }),
            shared: Vec::new(),
            roles: Vec::new(),
            literal: None,
            amounts,
            told_by: None,
            edges: Vec::new(),
            holdings: Vec::new(),
            classes: Vec::new(),
            descriptions: Vec::new(),
            refused: None,
            unkeyed_references: 0,
        };
        let mut rows = vec![
            // Sensor: the reading's own value is no second amount.
            effects(Some("37.5 C"), vec![amount(SUBJECT, "read c", "37.5  c")]),
            // Clinic: one dose stated twice files once.
            effects(None, vec![amount(SUBJECT, "start dose", "5 mg")]),
            effects(
                None,
                vec![
                    amount(SUBJECT, "start dose", "5 mg"),
                    amount(SUBJECT, "take dose", "10 mg"),
                ],
            ),
            // Subscription: "12 mois" another party's fact states is not filed again.
            effects(Some("12 mois"), Vec::new()),
            effects(None, vec![amount(OTHER, "renouveler duration", "12 mois")]),
            // Contract: a term is never filed in the cell a fact states its price in.
            effects(None, vec![amount(SUBJECT, "contract price", "2 years")]),
        ];
        keep_unstated_amounts(&mut rows, &HashSet::from(["contract price".to_owned()]));
        let kept: Vec<Vec<_>> = rows
            .iter()
            .map(|row| {
                row.amounts
                    .iter()
                    .map(|amount| amount_form(&amount.object))
                    .collect()
            })
            .collect();
        assert_eq!(
            kept,
            vec![
                vec![],
                vec![Some("5 mg".to_owned())],
                vec![Some("10 mg".to_owned())],
                vec![],
                vec![],
                vec![],
            ]
        );
    }

    #[test]
    fn a_property_value_is_never_the_words_of_when_it_holds() {
        // Contract, lease and subscription: an unresolved duration is no price.
        for (text, when) in [
            ("Acme renewed the contract for 2 years", "for 2 years"),
            ("The tenant renewed the lease for a while", "for a while"),
            (
                "Globex extended the plan until further notice",
                "until further notice",
            ),
        ] {
            let renewed = fact(
                text,
                vec![Role::Subject(entity(
                    text,
                    text.split(' ').next().unwrap(),
                    SUBJECT,
                ))],
                Some(Box::new(
                    AssertionTime::new(
                        Some(when.into()),
                        Some(span(text, when)),
                        None,
                        TimePrecision::Unknown,
                        Zone::Offset(ZoneOffset::UTC),
                        false,
                        None,
                    )
                    .unwrap(),
                )),
                Some(StateProperty::new("contract price", PropertyValues::One).unwrap()),
            );
            assert_eq!(value(&renewed, text), None, "{text}");
        }
    }
}
