mod deixis;
mod links;
mod placement;
mod predication;
mod schema_validation;

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use brain_core::derivation_timing::{known_entity_citation, KnownEntityCitation};
use brain_core::nodes::assertion::{MAX_QUANTITIES, MAX_SLOT_SPAN_BYTES};
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AnsweredQuestion, AnsweredQuestions,
    AssertionCandidate, AssertionCandidateParts, AssertionPredicateDef, CandidateAttribution,
    CandidateAttributionAgent, CandidateCitation, CandidateEntity, CandidateEntityRef,
    CandidateHolder, CandidateOutcome, CandidatePredicate, CandidateRef, CandidateRole,
    CandidateSlot, CandidateSourceRole, CitationRef, ComposeFailure, ComposeReason, ComposeRefusal,
    ComposedAssertions, ComposedCandidate, ContrastQuestions, DescribedReferent,
    DesignationFailure, EntityClass, FactField, FactFieldPath, FactLinkKind, GroupMember,
    GroupReferent, LabelGroupKind, OpenReferent, PlacementFailure, ProposedTime, ProposedTimeUse,
    ReferentKey, RefusalDetail, RefusedFact, RefusedRole, RefusedWords, RoleMultiplicity,
    RoleOpening, RoleValueKind, MAX_DERIVATION_CANDIDATES, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::assertion_derivation::{
    CandidateIdentity, DetectionLabelId, IdentityTarget, NamedMention, MAX_DETECTED_SPANS,
};
use brain_core::nodes::{
    AssertionKind, AssertionPredicate, AssertionTime, AttributionBasis, CitationOrigin,
    KnownEntity, KnownProperties, Modality, Polarity, PredicateResolution, PropertyValues,
    Recurrence, ReferenceLabel, RoleIdentity, SourceContext, StateProperty, StructuralSlot,
    STATED_TIME_VALUE,
};
use brain_core::time::Span;
use brain_core::{stands_as_words, stands_as_words_by};
use serde::Deserialize;
use serde_json::Value;

use deixis::{Reference, Resolution};
use placement::{
    Companion, Designation, Form, GroupClaim, GroupPlacement, Member, Mention, Opening, Placement,
    PlacementContext, RoleClaim, Spelling, Unplaced, WireDesignation, WireIdentity,
};

use super::{
    fact_quantity::TypedQuantity,
    fact_time::{FactTime, Occurrence, TimeWording},
    quote_locator::{QuoteLocator, SharedRoleQuotes},
};
use crate::framework::{
    assertion_stages::{ComposeInput, StageOutput, UnresolvedReference},
    fact_validation::{compose_failure, fact_path, ValidationPath},
};
use FactField::{
    Anchor, BaseForm, Circumstances, Definition, Links, Name, Predicate as PredicateField, Quote,
    RelayedBy, Roles, SameAs, Source, Target, Time, ValueTime, Who,
};

pub fn response_schema() -> &'static Value {
    static SCHEMA: LazyLock<Value> = LazyLock::new(|| {
        serde_json::from_str(include_str!("compose-schema.json")).expect("embedded compose schema")
    });
    &SCHEMA
}

pub fn decode(
    input: ComposeInput<'_>,
    document: &str,
) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
    input.locate_and_validate(|| decode_document(input, document))
}

fn decode_document(
    input: ComposeInput<'_>,
    document: &str,
) -> Result<StageOutput<ComposedAssertions>, ComposeFailure> {
    input.check_document_size(document.len())?;
    let mut envelope: Value =
        serde_json::from_str(document).map_err(|_| ComposeFailure::InvalidOutput)?;
    let fields = envelope
        .as_object_mut()
        .filter(|fields| {
            fields.len()
                == 1 + usize::from(fields.contains_key("questions"))
                    + usize::from(fields.contains_key("contrast_questions"))
                    + usize::from(fields.contains_key("names"))
                && fields.contains_key("assertions")
        })
        .ok_or(ComposeFailure::InvalidOutput)?;
    let proposed_questions = fields.remove("questions");
    let proposed_contrast = fields.remove("contrast_questions");
    let proposed_names = fields.remove("names");
    let assertions = fields
        .get_mut("assertions")
        .ok_or(ComposeFailure::InvalidOutput)?;
    let envelope_repaired = if let Some(text) = assertions.as_str() {
        let mut decoded: Value =
            serde_json::from_str(text).map_err(|_| ComposeFailure::InvalidOutput)?;
        if let Some(object) = decoded.as_object_mut().filter(|object| object.len() == 1) {
            decoded = object
                .remove("assertions")
                .ok_or(ComposeFailure::InvalidOutput)?;
        }
        *assertions = decoded;
        true
    } else {
        false
    };
    let assertions = assertions
        .as_array_mut()
        .ok_or(ComposeFailure::InvalidOutput)?;
    let max = input
        .limits()
        .candidates
        .max_candidates
        .min(MAX_DERIVATION_CANDIDATES);
    if assertions.len() > max {
        return Err(ComposeFailure::LimitExceeded);
    }
    if envelope_repaired {
        tracing::warn!(field = "assertions", "compose output field repaired");
    }

    let full = Span::new(
        0,
        input
            .memory_text()
            .len()
            .try_into()
            .map_err(|_| ComposeFailure::LimitExceeded)?,
    )
    .ok();
    let scope = input.window_span().or(full);
    let locator = QuoteLocator::new(input.memory_text());
    let questions = answered_questions(proposed_questions, &locator, scope);
    let contrast = contrast_questions(proposed_contrast);
    let names = named_mentions(proposed_names, input, scope);
    let mut identities = HashMap::new();
    let mut deictic = Vec::new();
    let mut diagnostics = Vec::new();
    let mut pending_links = Vec::with_capacity(assertions.len());
    let parsed: Vec<_> = (0u32..)
        .zip(assertions)
        .map(|(ordinal, row)| {
            let path = fact_path(ordinal);
            let mut repaired = Vec::new();
            let fact = (|| {
                let fact_schema = &response_schema()["$defs"]["assertion"];
                if schema_validation::check(fact_schema, row, path, false, &mut None).is_err() {
                    schema_validation::check(
                        fact_schema,
                        row,
                        path,
                        false,
                        &mut Some(&mut repaired),
                    )?;
                }
                serde_json::from_value::<Fact>(std::mem::take(row))
                    .map_err(|_| path.refuse(ComposeReason::InvalidSchema))
            })();
            (fact, repaired)
        })
        .collect();
    let conflicts = DeicticConflicts::of(parsed.iter().filter_map(|(fact, _)| fact.as_ref().ok()));
    if conflicts.labelled > 0 {
        tracing::debug!(
            deixis_label_conflict = conflicts.labelled,
            "compose deictic labels conflict"
        );
    }
    let mut candidates: Vec<_> = (0u32..)
        .zip(parsed)
        .map(|(ordinal, (fact, mut repaired))| {
            let id = ordinal + 1;
            let path = fact_path(ordinal);
            let mut citations = Vec::new();
            let result = (|| {
                let fact = fact?;
                if fact.speech_act {
                    deictic.extend(fact.deictic_quotes(input.memory_text(), scope));
                    return Err(path.refuse(ComposeReason::SpeechAct));
                }
                let BoundFact {
                    candidate,
                    local_id,
                    links,
                    deictic: quoted,
                } = fact.bind(
                    input,
                    Document {
                        locator: &locator,
                        conflicts: &conflicts,
                    },
                    full.zip(scope),
                    path,
                    id,
                    &mut citations,
                )?;
                deictic.extend(quoted);
                if let Some(local_id) = local_id {
                    identities
                        .entry(local_id)
                        .and_modify(|current| *current = None)
                        .or_insert(Some(id));
                }
                pending_links.push((ordinal as usize, links));
                Ok(candidate)
            })();
            if envelope_repaired && ordinal == 0 {
                repaired.insert(0, path);
            }
            for path in repaired {
                tracing::warn!(%path, "compose output field repaired");
                diagnostics.push(AdmissionDiagnostic {
                    ordinal: id,
                    kind: AdmissionDiagnosticKind::StringifiedFieldRepaired,
                    path: Some(path),
                });
            }
            for (kind, path) in citations {
                diagnostics.push(AdmissionDiagnostic {
                    ordinal: id,
                    kind,
                    path: Some(path),
                });
            }
            if diagnostics.len() > MAX_SLOT_DOWNGRADES {
                return Err(ComposeFailure::LimitExceeded);
            }
            Ok(ComposedCandidate {
                ordinal,
                outcome: result.map_or_else(CandidateOutcome::Rejected, CandidateOutcome::Decoded),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labels = input.schema().detection_labels();
    let named: Vec<Span> = input
        .window_findings()
        .iter()
        .filter(|finding| labels.kind(finding.label) == Some(LabelGroupKind::Entity))
        .map(|finding| finding.span)
        .chain(names.iter().map(|name| name.span))
        .collect();
    predication::associate_noun_phrase_decompositions(
        input.memory_text(),
        &mut candidates,
        input.followup().map_or(&[], |followup| followup.prior),
        &named,
    );

    for (index, links) in &pending_links {
        let index = *index;
        let subsets = links
            .iter()
            .enumerate()
            .filter(|(_, link)| link.relation.as_ref() == links::QUANTITY_SUBSET);
        let conflicting = subsets.clone().nth(1).is_some();
        for (link_index, link) in subsets {
            let path = fact_path(index as u32)
                .field(Links)
                .and_then(|links| links.item(link_index))
                .and_then(|link| link.field(Target))
                .map_err(compose_failure)?;
            if conflicting
                || bind_quantity_subset(
                    input,
                    &mut candidates,
                    &identities,
                    index,
                    &link.target,
                    path,
                )
                .is_err()
            {
                diagnostics.push(AdmissionDiagnostic {
                    ordinal: index as u32 + 1,
                    kind: AdmissionDiagnosticKind::InvalidFactLink,
                    path: Some(path),
                });
            }
        }
    }

    links::bind(
        input,
        &mut candidates,
        &identities,
        pending_links,
        &mut diagnostics,
    )?;
    input.complete(document.len(), candidates).map(|output| {
        output.map_value(|value| {
            value
                .with_diagnostics(diagnostics.into_boxed_slice())
                .with_questions(questions)
                .with_contrast(contrast)
                .with_names(names)
                .with_deictic(deictic)
        })
    })
}

/// Every occurrence inside the extraction scope of each proper name compose
/// listed, as whole words, with the active referent label matching its kind.
/// A malformed name or an unknown kind never refuses the assertions: the
/// first is dropped, the second keeps the name without a label.
fn named_mentions(
    proposed: Option<Value>,
    input: ComposeInput<'_>,
    scope: Option<Span>,
) -> Vec<NamedMention> {
    #[derive(Deserialize)]
    struct Proposed {
        name: String,
        kind: String,
    }
    let (Some(Value::Array(rows)), Some(scope)) = (proposed, scope) else {
        return Vec::new();
    };
    let text = input.memory_text();
    let mut names = Vec::new();
    for row in rows {
        let Ok(Proposed { name, kind }) = serde_json::from_value::<Proposed>(row) else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() || name.len() > MAX_SLOT_SPAN_BYTES {
            continue;
        }
        let label = referent_label(input, &kind);
        for span in whole_word_occurrences(text, scope, name) {
            if names.len() == MAX_DETECTED_SPANS {
                return names;
            }
            names.push(NamedMention { span, label });
        }
    }
    names
}

/// The active referent label whose key names `kind`.
pub fn referent_label(input: ComposeInput<'_>, kind: &str) -> Option<DetectionLabelId> {
    let kind = kind.trim();
    input
        .schema()
        .detection_labels()
        .groups()
        .iter()
        .filter(|group| group.kind == LabelGroupKind::Entity)
        .flat_map(|group| group.labels.iter())
        .find(|label| {
            label
                .key
                .rsplit(':')
                .next()
                .is_some_and(|key| key.eq_ignore_ascii_case(kind))
        })
        .map(|label| label.id)
}

/// Occurrences of `name` in `scope` that stand as whole words.
fn whole_word_occurrences<'a>(
    text: &'a str,
    scope: Span,
    name: &'a str,
) -> impl Iterator<Item = Span> + 'a {
    let start = scope.start() as usize;
    let window = text.get(start..scope.end() as usize).unwrap_or_default();
    window
        .match_indices(name)
        .filter_map(move |(offset, matched)| {
            let from = start + offset;
            let to = from + matched.len();
            if matched.is_empty() || !stands_as_words(text, from, to) {
                return None;
            }
            Some(Span::new(from as u32, to as u32).expect("nonempty match inside the scope"))
        })
}

/// The proposed questions whose answer quotes are found in the window, at most
/// `MAX_ANSWERED_QUESTIONS` distinct ones in proposal order. A malformed or
/// unlocated question is dropped; it never refuses the assertions.
fn answered_questions(
    proposed: Option<Value>,
    locator: &QuoteLocator<'_>,
    scope: Option<Span>,
) -> AnsweredQuestions {
    #[derive(Deserialize)]
    struct Proposed {
        question: String,
        answer: String,
    }
    let mut questions = AnsweredQuestions::default();
    let Some(Value::Array(rows)) = proposed else {
        return questions;
    };
    let scopes: Vec<Span> = scope.into_iter().collect();
    for row in rows {
        if questions.is_full() {
            break;
        }
        let Ok(Proposed { question, answer }) = serde_json::from_value::<Proposed>(row) else {
            continue;
        };
        let Ok(located) = locator.locate(&answer, &scopes) else {
            continue;
        };
        if let Ok(question) = AnsweredQuestion::new(&question, located.span()) {
            questions.offer(question);
        }
    }
    questions
}

/// The proposed contrast questions, at most `MAX_CONTRAST_QUESTIONS` distinct
/// bounded ones in proposal order. A malformed entry is dropped; it never
/// refuses the assertions.
fn contrast_questions(proposed: Option<Value>) -> ContrastQuestions {
    let mut contrast = ContrastQuestions::default();
    let Some(Value::Array(rows)) = proposed else {
        return contrast;
    };
    for row in rows {
        if contrast.is_full() {
            break;
        }
        if let Value::String(text) = row {
            contrast.offer(&text);
        }
    }
    contrast
}

const fn placement_failure(unplaced: Unplaced) -> PlacementFailure {
    match unplaced {
        Unplaced::NoAgent => PlacementFailure::NoAgent,
        Unplaced::NoIdentity => PlacementFailure::NoIdentity,
        Unplaced::Contradicted => PlacementFailure::Contradicted,
        Unplaced::NoReferent => PlacementFailure::NoReferent,
        Unplaced::NoMembers => PlacementFailure::NoMembers,
    }
}

fn bind_quantity_subset(
    input: ComposeInput<'_>,
    candidates: &mut [ComposedCandidate],
    identities: &HashMap<Box<str>, Option<u32>>,
    index: usize,
    target: &str,
    path: FactFieldPath,
) -> Result<(), ComposeReason> {
    let (reference, total) = if let Some(id) = identities.get(target) {
        let id = id.ok_or(ComposeReason::InvalidReference)?;
        (CandidateRef::Local(id), &candidates[(id - 1) as usize])
    } else {
        let id = input
            .prior_id(target)
            .ok_or(ComposeReason::InvalidReference)?;
        let total = input
            .followup()
            .and_then(|followup| followup.prior.iter().find(|row| row.ordinal == id))
            .ok_or(ComposeReason::InvalidReference)?;
        (CandidateRef::Carried(id), total)
    };
    let CandidateOutcome::Decoded(total) = &total.outcome else {
        return Err(ComposeReason::InvalidReference);
    };
    if total
        .fields()
        .filter(|field| matches!(field.value(), CandidateSlot::Quantity { .. }))
        .count()
        > 1
    {
        return Err(ComposeReason::MalformedQuantity);
    }
    let CandidateOutcome::Decoded(candidate) = &mut candidates[index].outcome else {
        return Err(ComposeReason::InvalidReference);
    };
    candidate.bind_quantity_subset(reference)?;
    candidate.cite_fact_link(FactLinkKind::QuantitySubset, reference, path);
    Ok(())
}

macro_rules! wire_enum {
    ($wire:ident => $domain:ident { $($variant:ident),+ $(,)? }) => {
        #[derive(Clone, Copy, Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum $wire { $($variant),+ }
        impl From<$wire> for $domain {
            fn from(value: $wire) -> Self {
                match value { $($wire::$variant => Self::$variant),+ }
            }
        }
    };
}

wire_enum!(WirePolarity => Polarity { Positive, Negative });
wire_enum!(WireModality => Modality { Actual, Possible, Expected, Intended, Scheduled, Recommended, Desired, Required, Permitted, Counterfactual, Asked });
wire_enum!(WireRecurrence => Recurrence { Single, Recurring });
wire_enum!(WirePropertyValues => PropertyValues { One, Many });

/// The property of the subject whose value the fact's object states.
#[derive(Deserialize)]
struct WireProperty {
    name: Box<str>,
    values: WirePropertyValues,
    /// The key of the known property this fact states a new value of.
    #[serde(default)]
    known: Option<Box<str>>,
}

impl WireProperty {
    /// A name with no text names no property, so the fact states none.
    fn bind(self) -> Option<StateProperty> {
        StateProperty::new(&self.name, self.values.into()).ok()
    }
}

/// A fact that cites a known property states a new value of that cell: it
/// takes the cell's property and the cell's holder as its subject, keeping
/// the subject's cited words as a mention of the holder. A key that names no
/// offered cell cites nothing, and the fact keeps its own property.
fn restate_known_cell(
    known: &KnownProperties,
    property: Option<WireProperty>,
    roles: &mut [CandidateRole],
) -> Option<StateProperty> {
    let cited = property
        .as_ref()
        .and_then(|property| property.known.as_deref())
        .and_then(|key| known.cited(key));
    let Some(cited) = cited else {
        return property.and_then(WireProperty::bind);
    };
    for role in roles.iter_mut() {
        let CandidateRole::Slot {
            slot: StructuralSlot::Subject,
            value,
        } = role
        else {
            continue;
        };
        let holder = match value {
            CandidateSlot::Entity(entity) => {
                let mut entity = entity.clone();
                entity
                    .record_resolved_name(cited.holder())
                    .ok()
                    .map(|()| entity)
            }
            CandidateSlot::Literal {
                citation: CandidateCitation::Quote(CitationRef::Text(span)),
                ..
            } => CandidateEntity::named(*span, cited.holder(), None).ok(),
            _ => None,
        };
        if let Some(holder) = holder {
            *value = CandidateSlot::Entity(holder);
        }
    }
    Some(cited.property().clone())
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Basis {
    Stated,
    Inferred,
}

#[derive(Deserialize)]
struct Fact {
    id: Option<Box<str>>,
    quote: Box<str>,
    predicate: Predicate,
    roles: Vec<Role>,
    circumstances: Vec<Circumstance>,
    polarity: WirePolarity,
    modality: WireModality,
    recurrence: WireRecurrence,
    property: Option<WireProperty>,
    time: WireTime,
    source: Attribution,
    basis: Basis,
    links: Vec<WireLink>,
    /// The value the fact states for its subject when that value is itself a
    /// time; `time` stays when the fact holds.
    value_time: Option<WireValueTime>,
    /// Whether the fact is only the turn's own conversational act.
    #[serde(default)]
    speech_act: bool,
    /// Whether the fact states that its subject stands in a lasting relation
    /// to its object: a possession, a kinship, a membership or a part; absent
    /// reads as not.
    #[serde(default)]
    holding: bool,
}

#[derive(Deserialize)]
struct WireValueTime {
    /// The stated time as EDTF or a time of day; null for a repeating value
    /// its rule alone states.
    value: Option<Box<str>>,
    precision: Box<str>,
    quote: Option<Box<str>>,
    /// How the value repeats, as an RFC 5545 recurrence rule.
    rule: Option<Box<str>>,
    /// Whether the source states the value as roughly that time.
    #[serde(default)]
    approximate: bool,
}

#[derive(Deserialize)]
struct Predicate {
    base_form: Box<str>,
    definition: Box<str>,
    /// The predicate's own words as the fact's quote writes them; null when
    /// the quote writes none.
    #[serde(default)]
    text: Option<Box<str>>,
    /// Whether the relation holds the same with its participants swapped.
    symmetric: bool,
    /// The key of the known relation this fact states.
    #[serde(default)]
    known: Option<Box<str>>,
}

impl Predicate {
    /// The base form and definition the fact is filed under: those of the
    /// known relation it cites, else its own. A key that names no offered
    /// relation cites nothing.
    fn filed(self, known: &brain_core::nodes::KnownRelations) -> (Box<str>, Box<str>) {
        match self.known.as_deref().and_then(|key| known.cited(key)) {
            Some(cited) => (cited.base_form().into(), cited.definition().into()),
            None => (self.base_form, self.definition),
        }
    }
}

#[derive(Deserialize)]
struct Attribution {
    /// Who states the fact; null when the memory's creator states it and the
    /// creator is unknown.
    who: Option<Box<str>>,
    relayed_by: Option<Relay>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Relay {
    Single(Box<str>),
    Chain(Vec<Box<str>>),
}

#[derive(Deserialize)]
struct WireTime {
    value: Option<Box<str>>,
    precision: Box<str>,
    anchor: Option<Box<str>>,
    quote: Option<Box<str>>,
    /// How the fact repeats, as an RFC 5545 recurrence rule.
    rule: Option<Box<str>>,
    /// Whether the source states the time as roughly that time.
    #[serde(default)]
    approximate: bool,
}

#[derive(Deserialize)]
struct Role {
    role: Box<str>,
    #[serde(flatten)]
    surface: Surface,
    /// What the referent the quoted words denote is called: its name, the
    /// only words that identify it.
    #[serde(default)]
    name: Option<Box<str>>,
    /// What kind of thing that referent is or which role it holds; it
    /// identifies nothing. The schema requires it, as null when absent, on
    /// every quoted role; a role given as a value carries none.
    description: Option<Box<str>>,
    /// The named referent's kind, a referent label key.
    #[serde(default)]
    kind: Option<Box<str>>,
    /// What the role's words refer to.
    #[serde(default, rename = "ref")]
    reference: Option<Reference>,
    /// The referent the role's own words mark as having its filler.
    #[serde(default)]
    holder: Option<WireHolder>,
    /// The key of the known entity that is the role's referent.
    #[serde(default)]
    known: Option<Box<str>>,
    /// The identity the composer declares for the role's referent.
    #[serde(default)]
    identity: Option<WireIdentity>,
    /// The members of a plural referent: offered entity keys, or the agents
    /// `speaker` and `addressee`.
    #[serde(default)]
    members: Option<Vec<Box<str>>>,
    /// The plainest generic noun for what the role's referent is.
    #[serde(default)]
    class: Option<Box<str>>,
    /// The composer's typed reading of an amount the role quotes.
    #[serde(default)]
    quantity: Option<TypedQuantity>,
    /// The role label of another filler of the same fact whose referent the
    /// role's quoted words name: another name of that referent, never a
    /// referent of their own.
    #[serde(default)]
    same_as: Option<Box<str>>,
}

/// A role's possessor as the composer marks it: its words, what they refer
/// to, the possessor's name and description, and the offered entity the
/// composer cites as the possessor.
#[derive(Deserialize)]
struct WireHolder {
    quote: Box<str>,
    #[serde(default, rename = "ref")]
    reference: Option<Reference>,
    #[serde(default)]
    name: Option<Box<str>>,
    /// What kind of thing the possessor is, or what kind of group a speaker
    /// group is.
    #[serde(default)]
    description: Option<Box<str>>,
    /// The key of the offered entity that is the possessor.
    #[serde(default)]
    known: Option<Box<str>>,
}

/// The holder and class the composer gives the role quoted at `filler`.
struct FillerHints {
    filler: Span,
    holder: Option<CandidateHolder>,
    class: Option<Box<str>>,
    path: FactFieldPath,
}

#[derive(Deserialize)]
struct Circumstance {
    kind: Box<str>,
    #[serde(flatten)]
    surface: Surface,
    /// The composer's typed reading of the amount the circumstance states.
    #[serde(default)]
    quantity: Option<TypedQuantity>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Surface {
    Quote(Box<str>),
    Value(Box<str>),
    /// A truth value the composer types as a JSON boolean; it cites no words.
    Flag(bool),
}

impl Surface {
    fn bind(
        self,
        evidence: &mut Evidence<'_, '_>,
        path: FactFieldPath,
    ) -> Result<CandidateSlot, ComposeRefusal> {
        let (text, citation) = match self {
            Self::Quote(text) => {
                let path = path.field(Quote)?;
                let span = evidence.locate(&text, path)?;
                (
                    span.slice(evidence.text)
                        .map_err(|_| path.refuse(ComposeReason::MalformedCitation))?
                        .into(),
                    CandidateCitation::Quote(CitationRef::Text(span)),
                )
            }
            Self::Value(text) => (text, CandidateCitation::Inferred),
            Self::Flag(flag) => (flag.to_string().into(), CandidateCitation::Inferred),
        };
        Ok(CandidateSlot::Literal { text, citation })
    }
}

#[derive(Deserialize)]
struct WireLink {
    relation: Box<str>,
    target: Box<str>,
}

/// What every fact of one compose document reads: the locator of quotes in
/// the memory text and the words the document labels as two different
/// agents of the utterance.
#[derive(Clone, Copy)]
struct Document<'a, 'b> {
    locator: &'b QuoteLocator<'a>,
    conflicts: &'b DeicticConflicts,
}

struct Evidence<'a, 'b> {
    text: &'a str,
    locator: &'b QuoteLocator<'a>,
    scopes: [Span; 3],
    diagnostics: &'b mut Vec<(AdmissionDiagnosticKind, FactFieldPath)>,
    shared: SharedRoleQuotes,
    conflicts: &'b DeicticConflicts,
}

impl Evidence<'_, '_> {
    fn locate(&mut self, text: &str, path: FactFieldPath) -> Result<Span, ComposeRefusal> {
        let found = match self.locator.locate(text, &self.scopes) {
            Err(ComposeReason::QuoteAmbiguous) => {
                return self
                    .shared
                    .next_occurrence(self.locator, text, self.scopes[0])
                    .ok_or_else(|| path.refuse(ComposeReason::QuoteAmbiguous));
            }
            located => located.map_err(|reason| path.refuse(reason))?,
        };
        if found.normalized() {
            self.diagnostics
                .push((AdmissionDiagnosticKind::QuoteNormalized, path));
        }
        Ok(found.span())
    }

    /// Locates an optional quote; a quote that is missing or ambiguous is dropped with a
    /// typed diagnostic instead of refusing the fact.
    fn locate_optional(
        &mut self,
        text: &str,
        path: FactFieldPath,
    ) -> Result<Option<Span>, ComposeRefusal> {
        match self.locate(text, path) {
            Ok(span) => Ok(Some(span)),
            Err(refusal) => {
                let kind = match refusal.reason() {
                    ComposeReason::QuoteNotFound => AdmissionDiagnosticKind::SlotQuoteNotFound,
                    ComposeReason::QuoteAmbiguous => AdmissionDiagnosticKind::SlotQuoteAmbiguous,
                    _ => return Err(refusal),
                };
                self.diagnostics.push((kind, path));
                Ok(None)
            }
        }
    }

    fn bind_slot(
        &mut self,
        surface: Surface,
        path: FactFieldPath,
    ) -> Result<Result<CandidateSlot, ComposeRefusal>, ComposeRefusal> {
        match surface.bind(self, path) {
            Ok(slot) => Ok(Ok(slot)),
            Err(refusal) => {
                let kind = match refusal.reason() {
                    ComposeReason::QuoteNotFound => AdmissionDiagnosticKind::SlotQuoteNotFound,
                    ComposeReason::QuoteAmbiguous => AdmissionDiagnosticKind::SlotQuoteAmbiguous,
                    _ => return Err(refusal),
                };
                self.diagnostics.push((kind, refusal.path()));
                Ok(Err(refusal))
            }
        }
    }
}

/// What the placement gate decided for one role's words.
enum Referring<'a> {
    /// The composer gave the role no reference label: its words are a value,
    /// or name whatever its name names.
    Unlabelled,
    /// The gate placed the role, with the description its composer gave.
    Placed {
        reference: Reference,
        placement: Placement<'a>,
        description: Option<&'a str>,
    },
    /// The gate could not place the role: it is kept open under what
    /// [`placement::open`] decided.
    Open {
        reference: Reference,
        opening: Opening<'a>,
        unplaced: Unplaced,
    },
}

/// The description a mention's designation gives, if any: the one beside a
/// name, a description's own, or the one a pro-form gives its antecedent.
fn mention_description(form: Form<'_>) -> Option<&str> {
    match form {
        Form::Mention(
            Mention::Named { description, .. } | Mention::ProForm { description, .. },
        ) => description,
        Form::Mention(Mention::Described { description }) => Some(description),
        Form::Agent(_) | Form::Group { .. } | Form::Mention(Mention::Kind) => None,
    }
}

/// Where `words` a role of the fact at `fact` gives are spelled: as whole
/// words in the memory text, else in an earlier turn of its session or as
/// the name of one of its source agents, else nowhere.
fn spelling(input: ComposeInput<'_>, fact: Span, words: &str) -> Spelling {
    if memory_mention(input.memory_text(), words).is_some() {
        return Spelling::Memory;
    }
    let in_context = names_source_agent(input.source(), fact, words)
        || input
            .preceding_turns()
            .as_slice()
            .iter()
            .any(|turn| memory_mention(turn.text(), words).is_some());
    if in_context {
        Spelling::Context
    } else {
        Spelling::Nowhere
    }
}

/// The refusal of a fact whose role at `path` gives a name or a description
/// that cannot designate its referent. The receipt records the refused role
/// in every position; a refused actual fact also keeps its relation and its
/// subject's words as withheld.
fn refuse_designation(
    predicate: Option<&CandidatePredicate>,
    modality: Modality,
    path: FactFieldPath,
    slot: StructuralSlot,
    reference: Reference,
    words: &str,
    failure: DesignationFailure,
) -> ComposeRefusal {
    let relation = predicate.and_then(|predicate| RefusedWords::new(predicate.sense.base_form()));
    let refusal = ComposeRefusal::unresolved(
        path,
        RefusalDetail::Role(RefusedRole::new(
            relation,
            slot,
            reference.label(),
            RefusedWords::new(words),
            failure,
        )),
    );
    let withheld = predicate
        .filter(|_| slot == StructuralSlot::Subject && modality == Modality::Actual)
        .and_then(|predicate| RefusedFact::new(predicate.sense.base_form(), words));
    match withheld {
        Some(fact) => refusal.withholding(fact),
        None => refusal,
    }
}

/// The words a referent filler stands for and where the memory text cites
/// them: a quoted literal's cited words, or a value literal's own words with
/// no citation. Any other filler is a value, never a referent.
fn referent_words<'v>(text: &'v str, value: &'v CandidateSlot) -> Option<(&'v str, Option<Span>)> {
    match value {
        CandidateSlot::Literal {
            citation:
                CandidateCitation::Quote(CitationRef::Text(span))
                | CandidateCitation::ResolvedQuote(CitationRef::Text(span)),
            ..
        } => span.slice(text).ok().map(|words| (words, Some(*span))),
        CandidateSlot::Literal {
            text: words,
            citation: CandidateCitation::Inferred,
        } => Some((words, None)),
        CandidateSlot::Literal {
            citation:
                CandidateCitation::Quote(CitationRef::Finding(_))
                | CandidateCitation::ResolvedQuote(CitationRef::Finding(_))
                | CandidateCitation::Source(_),
            ..
        }
        | CandidateSlot::Entity(_)
        | CandidateSlot::Quantity { .. }
        | CandidateSlot::Time(_)
        | CandidateSlot::Assertion { .. } => None,
    }
}

struct BoundFact {
    candidate: AssertionCandidate,
    local_id: Option<Box<str>>,
    links: Vec<WireLink>,
    /// The quoted spans of roles referring to an agent of the utterance, and
    /// of pro-forms nothing names: words that are never a referent of their own.
    deictic: Vec<Span>,
}

impl Fact {
    fn bind(
        self,
        input: ComposeInput<'_>,
        document: Document<'_, '_>,
        scopes: Option<(Span, Span)>,
        path: FactFieldPath,
        id: u32,
        diagnostics: &mut Vec<(AdmissionDiagnosticKind, FactFieldPath)>,
    ) -> Result<BoundFact, ComposeRefusal> {
        let Document { locator, conflicts } = document;
        let quote = path.field(Quote)?;
        let (full, scope) = scopes.ok_or_else(|| quote.refuse(ComposeReason::QuoteNotFound))?;
        let found = locator
            .locate(&self.quote, &[scope])
            .map_err(|reason| quote.refuse(reason))?;
        let span = found.span();
        let origin = input
            .source()
            .map_or(Some(CitationOrigin::Utterance), |source| {
                source.citation_origin(input.memory_text(), span)
            })
            .ok_or_else(|| quote.refuse(ComposeReason::MalformedCitation))?;
        if found.normalized() {
            diagnostics.push((AdmissionDiagnosticKind::QuoteNormalized, quote));
        }
        let text = span
            .slice(input.memory_text())
            .map_err(|_| quote.refuse(ComposeReason::MalformedCitation))?;
        let mut evidence = Evidence {
            text: input.memory_text(),
            locator,
            scopes: [span, scope, full],
            diagnostics,
            shared: SharedRoleQuotes::default(),
            conflicts,
        };

        let surface = self
            .predicate
            .text
            .as_deref()
            .and_then(|words| locator.locate(words, &[span]).ok())
            .or_else(|| locator.locate(&self.predicate.base_form, &[span]).ok())
            .filter(|quote| !quote.normalized())
            .map(|quote| quote.span())
            .filter(|surface| {
                let start = surface.start() as usize - span.start() as usize;
                let end = surface.end() as usize - span.start() as usize;
                stands_as_words_by(text, start, end, |ch| ch.is_alphanumeric() || ch == '_')
            });
        let surface_text = surface
            .and_then(|span| span.slice(input.memory_text()).ok())
            .map(Into::into);
        let predicate_path = path.field(PredicateField)?;
        let predicate_field = if self.predicate.base_form.trim().is_empty() {
            BaseForm
        } else {
            Definition
        };
        let symmetric = self.predicate.symmetric;
        let (base_form, definition) = self.predicate.filed(input.known_relations());
        let sense = AssertionPredicate::new(
            base_form,
            definition,
            surface_text,
            surface,
            input
                .source()
                .and_then(|source| source.lang())
                .unwrap_or("und")
                .into(),
            PredicateResolution::Open,
            input.memory_text(),
        )
        .map_err(|_| predicate_path.refuse_at(predicate_field, ComposeReason::InvalidPredicate))?
        .with_symmetric(symmetric);
        let declared = input.declared_predicate(sense.base_form(), sense.definition());
        // The compose instruction's output convention names this exact sense
        // for quoted material kept without asserting a predicate: a token of
        // Brain's own prompt protocol, so the fact is kept with no predicate.
        let residual = declared.is_none()
            && sense.base_form() == "mention" // protocol-token: the composer's own mention sense
            // protocol-token: the composer's own mention sense
            && sense.definition() == "mention a subject";
        let predicate = (!residual).then_some(CandidatePredicate {
            sense,
            citation: surface.map(CitationRef::Text),
        });
        let attribution = self.source.bind(
            self.basis,
            input.source(),
            origin,
            span,
            &evidence,
            path.field(Source)?,
        )?;
        let modality = self.modality.into();
        let time_path = path.field(Time)?;
        let time_span = match self.time.quote.as_deref() {
            Some(quote) => evidence.locate_optional(quote, time_path.field(Quote)?)?,
            None => None,
        };
        let time_quote = time_span
            .map(|span| span.slice(evidence.text).map(|text| (text, span)))
            .transpose()
            .map_err(|_| time_path.refuse_at(Quote, ComposeReason::MalformedCitation))?;
        let reference = input.reference_time_for(span);
        let kind = if let Some([kind]) = declared.map(|definition| definition.kinds.as_ref()) {
            *kind
        } else if self.time.quote.is_none()
            && self.time.precision.as_ref() == "day" // protocol-token: compose output schema name
            && self.time.anchor.is_some()
        {
            AssertionKind::State
        } else {
            AssertionKind::Event
        };
        let circumstances_path = path.field(Circumstances)?;
        let mut bound_circumstances = Vec::with_capacity(self.circumstances.len());
        let mut dropped = Vec::new();
        for (
            index,
            Circumstance {
                kind,
                surface,
                quantity,
            },
        ) in self.circumstances.into_iter().enumerate()
        {
            let slot_path = circumstances_path.item(index)?;
            match evidence.bind_slot(surface, slot_path)? {
                Ok(value) => bound_circumstances.push((kind, slot_path, value, quantity)),
                Err(refusal) => {
                    let slot = if quantity.is_some() {
                        StructuralSlot::Quantity
                    } else {
                        circumstance_slot(&kind)
                    };
                    dropped.push((kind, slot, refusal));
                }
            }
        }
        let (time, time_notes) = FactTime::new(
            self.time.value,
            self.time.precision,
            self.time.anchor,
            TimeWording::new(time_quote, self.time.approximate),
            reference.as_ref(),
            Occurrence::new(modality, self.recurrence.into(), self.time.rule),
            bound_circumstances
                .iter()
                .filter_map(|(kind, _, _, quantity)| quantity.as_ref()?.duration_nanos(kind)),
        )
        .map_err(|reason| time_path.refuse_at(Quote, reason))?
        .into_parts();
        for note in time_notes {
            evidence
                .diagnostics
                .push((note.kind, time_path.field(note.field)?));
        }
        let value_time = match self.value_time {
            Some(stated) => {
                let value_path = path.field(ValueTime)?;
                let value_span = match stated.quote.as_deref() {
                    Some(quote) => evidence.locate_optional(quote, value_path.field(Quote)?)?,
                    None => None,
                };
                let value_quote = value_span
                    .map(|span| span.slice(evidence.text).map(|text| (text, span)))
                    .transpose()
                    .map_err(|_| value_path.refuse_at(Quote, ComposeReason::MalformedCitation))?;
                // A time a fact states as its value is the value as written:
                // a yearless date keeps no year, since a value is not dated
                // by when the fact holds. A value that repeats with its fact
                // is its rule, never one occurrence.
                let (value, notes) = FactTime::new(
                    stated.value,
                    stated.precision,
                    None,
                    TimeWording::new(value_quote, stated.approximate),
                    None,
                    Occurrence::new(Modality::Actual, self.recurrence.into(), stated.rule),
                    std::iter::empty(),
                )
                .map_err(|reason| value_path.refuse_at(Quote, reason))?
                .into_parts();
                for note in notes {
                    // A stated value time carries no anchor: a value it
                    // cannot place without one is reported at its value.
                    let field = match note.field {
                        Anchor => FactField::Value,
                        field => field,
                    };
                    evidence
                        .diagnostics
                        .push((note.kind, value_path.field(field)?));
                }
                (value.value().is_some() || value.rule().is_some()).then_some((value, value_span))
            }
            None => None,
        };
        let mut roles = Vec::with_capacity(self.roles.len() + 2);
        let mut circumstances = Vec::with_capacity(bound_circumstances.len() + 1);
        let mut occupied = HashSet::new();
        let mut values = ValueFillers {
            declared,
            time: &time,
            time_span,
            value_time: value_time.as_ref().map(|(time, span)| (time, *span)),
            quantity_room: MAX_QUANTITIES.saturating_sub(
                bound_circumstances
                    .iter()
                    .filter(|(_, _, _, quantity)| quantity.is_some())
                    .count(),
            ),
        };
        let (mut alternates, paired_values) = resolved_role_spellings(declared, &self.roles);
        let quoted_roles: HashSet<Box<str>> = self
            .roles
            .iter()
            .filter(|role| matches!(role.surface, Surface::Quote(_)))
            .map(|role| role.role.clone())
            .collect();
        evidence.shared = SharedRoleQuotes::new(
            self.roles
                .iter()
                .enumerate()
                .filter(|(index, _)| !paired_values.contains(index))
                .filter_map(|(_, role)| match &role.surface {
                    Surface::Quote(quote) => Some(quote.as_ref()),
                    Surface::Value(_) | Surface::Flag(_) => None,
                }),
        );
        let mut deictic = Vec::new();
        let mut hints = Vec::new();
        let mut references = Vec::new();
        let mut openings = Vec::new();
        // The one other filler each identity claim's role label names, or
        // none when the label names no role, several, or the role itself.
        let claimed: Vec<Option<Option<usize>>> = self
            .roles
            .iter()
            .enumerate()
            .map(|(index, role)| {
                let label = role.same_as.as_deref().map(str::trim)?;
                let mut named = self.roles.iter().enumerate().filter(|(other, candidate)| {
                    *other != index && !label.is_empty() && candidate.role.as_ref() == label
                });
                Some(match (named.next(), named.next()) {
                    (Some((target, _)), None) => Some(target),
                    _ => None,
                })
            })
            .collect();
        let mut claim_words: Vec<Option<Span>> = vec![None; self.roles.len()];
        let mut claim_targets: Vec<Option<IdentityTarget>> = vec![None; self.roles.len()];
        for (
            index,
            Role {
                role,
                surface,
                name: wire_name,
                description,
                kind: named_kind,
                reference,
                holder,
                known,
                identity,
                members,
                class,
                quantity,
                same_as: _,
            },
        ) in self.roles.into_iter().enumerate()
        {
            if paired_values.contains(&index) {
                continue;
            }
            // Words a valid identity claim states as another name of a
            // filler of the fact are no referent of their own: the role
            // stays their words.
            let naming = matches!(claimed[index], Some(Some(_)));
            let (reference, wire_name, description, named_kind, known, identity, members) =
                if naming {
                    (None, None, None, None, None, None, None)
                } else {
                    (
                        reference,
                        wire_name,
                        description,
                        named_kind,
                        known,
                        identity,
                        members,
                    )
                };
            let declared_slot = declared
                .and_then(|definition| definition.roles.iter().find(|binding| binding.name == role))
                .map(|role| role.structural_slot());
            let slot = role_slot(&role, declared_slot);
            let role_path = path.field(Roles)?.item(index)?;
            let words = match &surface {
                Surface::Quote(quote) => {
                    quoted_span(evidence.text, evidence.locator, &evidence.scopes, quote)
                }
                Surface::Value(_) | Surface::Flag(_) => None,
            };
            claim_words[index] = words;
            let mut name: Option<Box<str>> = wire_name
                .as_deref()
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(Into::into);
            let role_words: Box<str> = match &surface {
                Surface::Quote(words) | Surface::Value(words) => words.as_ref().into(),
                Surface::Flag(_) => "".into(),
            };
            let referring = match reference {
                None => Referring::Unlabelled,
                Some(reference) => {
                    let spelled = role_words.as_ref();
                    let designation = Designation::decode(
                        WireDesignation {
                            reference,
                            words: spelled,
                            identity,
                            name: wire_name.as_deref(),
                            description: description.as_deref(),
                        },
                        &|words| spelling(input, span, words),
                    )
                    .map_err(|failure| {
                        refuse_designation(
                            predicate.as_ref(),
                            modality,
                            role_path,
                            slot,
                            reference,
                            spelled,
                            failure,
                        )
                    })?;
                    if designation.ignored() {
                        evidence
                            .diagnostics
                            .push((AdmissionDiagnosticKind::AgentDesignationIgnored, role_path));
                    }
                    // A proper name is identified by the name the designation
                    // kept: the cited name, else the role's own words.
                    if let Form::Mention(Mention::Named { name: kept, .. }) = designation.form() {
                        name = Some(kept.into());
                    }
                    let claim = RoleClaim {
                        designation,
                        quoted: matches!(surface, Surface::Quote(_)),
                        known: known.as_deref(),
                        members: members.as_deref().unwrap_or_default(),
                        conflicting: matches!(&surface, Surface::Quote(quote) if evidence.conflicts.contains(quote)),
                    };
                    let context = PlacementContext {
                        source: input.source(),
                        known: input.known_entities(),
                        fact: span,
                        names_antecedent: &|name| names_antecedent(input, span, spelled, name),
                    };
                    let placement = placement::place(&claim, &context).and_then(|placement| {
                        // A known member is cited by the role's own words.
                        let unquoted_member = matches!(&placement, Placement::Members(members)
                            if words.is_none()
                                && members.iter().any(|member| matches!(member, Member::Known(_))));
                        if unquoted_member {
                            Err(Unplaced::NoMembers)
                        } else {
                            Ok(placement)
                        }
                    });
                    match placement {
                        Ok(placement) => Referring::Placed {
                            reference,
                            placement,
                            description: mention_description(claim.designation.form()),
                        },
                        Err(unplaced) => {
                            // An unplaced role is asked about once more;
                            // the composition that commits keeps a role
                            // still unplaced open. It never refuses its fact
                            // and is never dropped on its own.
                            input.record_unresolved(UnresolvedReference::new(span, &role, spelled));
                            Referring::Open {
                                reference,
                                opening: placement::open(&claim, &context, unplaced),
                                unplaced,
                            }
                        }
                    }
                }
            };
            if known.is_some()
                && !matches!(
                    referring,
                    Referring::Placed {
                        placement: Placement::Known(_),
                        ..
                    }
                )
            {
                // A key the placement does not use cites nothing.
                known_entity_citation(KnownEntityCitation::Dropped);
            }
            let (label, identity) = match &referring {
                Referring::Placed {
                    reference,
                    placement,
                    ..
                } => (Some(*reference), Some(placement.identity())),
                Referring::Open { .. } | Referring::Unlabelled => (None, None),
            };
            let cited = match &referring {
                Referring::Placed {
                    reference,
                    placement: Placement::Agent(agent),
                    ..
                } => {
                    deictic.extend(words);
                    claim_targets[index] = Some(IdentityTarget::Agent(*agent));
                    references.push(reference.record(words, Some(*agent), RoleIdentity::Known));
                    push_field(
                        bind_role(
                            role,
                            CandidateSlot::Entity(deixis::agent_entity(*agent)),
                            &mut occupied,
                            slot,
                        ),
                        &mut roles,
                        &mut circumstances,
                    );
                    continue;
                }
                Referring::Placed {
                    reference,
                    placement: Placement::Members(members),
                    ..
                } => {
                    if reference.is_deictic() {
                        deictic.extend(words);
                    }
                    for &member in members {
                        let value = match member {
                            Member::Agent(agent) => {
                                references.push(reference.record(
                                    words,
                                    Some(agent),
                                    RoleIdentity::Members,
                                ));
                                CandidateSlot::Entity(deixis::agent_entity(agent))
                            }
                            Member::Known(entity) => {
                                let Some(quote) = words else {
                                    continue;
                                };
                                references.push(reference.record(
                                    Some(quote),
                                    None,
                                    RoleIdentity::Members,
                                ));
                                CandidateSlot::Entity(known_mention(
                                    input, quote, entity, role_path,
                                )?)
                            }
                        };
                        push_field(
                            bind_role(role.clone(), value, &mut occupied, slot),
                            &mut roles,
                            &mut circumstances,
                        );
                    }
                    continue;
                }
                Referring::Placed {
                    reference,
                    placement:
                        Placement::SpeakerGroup {
                            speaker,
                            description,
                            members,
                        },
                    ..
                } => {
                    // The group's words are the speaker's reference to its
                    // group, never a referent of their own.
                    deictic.extend(words);
                    claim_targets[index] =
                        words.map(|words| IdentityTarget::Cited(CitationRef::Text(words)));
                    references.push(reference.record(words, None, RoleIdentity::Members));
                    let group =
                        speaker_group(words, reference.label(), *speaker, *description, members)
                            .map_err(|reason| role_path.refuse(reason))?;
                    push_field(
                        bind_role(role, CandidateSlot::Entity(group), &mut occupied, slot),
                        &mut roles,
                        &mut circumstances,
                    );
                    continue;
                }
                Referring::Placed {
                    placement: Placement::Known(entity),
                    ..
                } => Some(*entity),
                Referring::Placed {
                    placement:
                        Placement::Named { .. } | Placement::Described { .. } | Placement::Generic,
                    ..
                }
                | Referring::Open { .. }
                | Referring::Unlabelled => None,
            };
            // Only a name identifies a referent: a generic mention, a
            // description and a role kept open name no individual.
            let name = match &referring {
                Referring::Unlabelled
                | Referring::Placed {
                    placement: Placement::Named { .. } | Placement::Known(_),
                    ..
                } => name,
                Referring::Placed {
                    placement:
                        Placement::Described { .. }
                        | Placement::Generic
                        | Placement::Agent(_)
                        | Placement::Members(_)
                        | Placement::SpeakerGroup { .. },
                    ..
                }
                | Referring::Open { .. } => None,
            };
            // A referent a description or an open key stands for is never an
            // amount.
            let keyed = match &referring {
                Referring::Placed {
                    placement: Placement::Described { .. },
                    ..
                } => true,
                Referring::Open { opening, .. } => *opening != Opening::Words,
                Referring::Placed { .. } | Referring::Unlabelled => false,
            };
            let grounded = match &surface {
                Surface::Value(value) if holds_referent(slot) => {
                    ground_participant_value(input, span, value, quoted_roles.contains(&role))
                }
                _ => ParticipantValue::Kept,
            };
            let bound = match grounded {
                ParticipantValue::Kept => evidence.bind_slot(surface, role_path)?,
                ParticipantValue::Mentioned(mention) => Ok(CandidateSlot::Literal {
                    text: mention
                        .slice(input.memory_text())
                        .map_err(|_| role_path.refuse(ComposeReason::MalformedCitation))?
                        .into(),
                    citation: CandidateCitation::Quote(CitationRef::Text(mention)),
                }),
                ParticipantValue::Ungrounded => {
                    evidence.diagnostics.push((
                        AdmissionDiagnosticKind::UngroundedValue,
                        role_path.field(FactField::Value)?,
                    ));
                    continue;
                }
            };
            let mut value = match bound {
                Ok(value) => value,
                Err(refusal) => {
                    dropped.push((role, slot, refusal));
                    continue;
                }
            };
            if let (Some(alternate), CandidateSlot::Literal { text, citation }) =
                (alternates.remove(&index), &mut value)
            {
                if let CandidateCitation::Quote(quote) = citation {
                    *citation = CandidateCitation::ResolvedQuote(*quote);
                    *text = alternate;
                }
            }
            // A named referent is never an amount.
            let quantity = quantity.filter(|_| name.is_none() && !keyed);
            let mut value = match values.type_filler(&role, slot, value, quantity.as_ref()) {
                Typed::Slot(value) => value,
                Typed::Qualifier(value) => {
                    claim_targets[index] = value.identity_target();
                    roles.push(CandidateRole::Qualifier { label: role, value });
                    continue;
                }
            };
            let filed = match (cited, &value) {
                (
                    Some(entity),
                    CandidateSlot::Literal {
                        citation: CandidateCitation::Quote(CitationRef::Text(_)),
                        ..
                    },
                ) => {
                    known_entity_citation(KnownEntityCitation::Filed);
                    Some(entity)
                }
                (Some(_), _) => {
                    tracing::debug!(path = %role_path, "compose known entity citation dropped");
                    known_entity_citation(KnownEntityCitation::Dropped);
                    None
                }
                (None, _) => None,
            };
            let (name, named_kind) = match filed {
                Some(entity) => (Some(entity.name().into()), Some(entity.kind().into())),
                None => (name, named_kind),
            };
            let referent_kind = named_kind
                .as_deref()
                .and_then(|kind| referent_label(input, kind));
            // A description the referent's words cannot carry (overlong, or
            // not words) is ignored with a diagnostic; the role is kept,
            // named by its name or opened by its words, never refused.
            let mut ignore_description = || {
                evidence
                    .diagnostics
                    .push((AdmissionDiagnosticKind::AgentDesignationIgnored, role_path));
            };
            if let Some(name) = name {
                let name_path = path.field(Roles)?.item(index)?.field(Name)?;
                match value {
                    CandidateSlot::Literal {
                        citation: CandidateCitation::Quote(CitationRef::Text(quote)),
                        ..
                    } => {
                        let mut named = CandidateEntity::named(quote, &name, None)
                            .map_err(|reason| name_path.refuse(reason))?;
                        if let CandidateEntityRef::Named(mention) = &mut named.reference {
                            mention.label = referent_kind;
                        }
                        // The description beside a name says what the named
                        // referent is; it never identifies another one.
                        if let Referring::Placed {
                            description: Some(description),
                            ..
                        } = &referring
                        {
                            if named.record_description(description).is_err() {
                                ignore_description();
                            }
                        }
                        value = CandidateSlot::Entity(named);
                    }
                    // A time or an amount is a value, never a named referent.
                    CandidateSlot::Time(_) | CandidateSlot::Quantity { .. } => {}
                    CandidateSlot::Literal { .. }
                    | CandidateSlot::Entity(_)
                    | CandidateSlot::Assertion { .. } => {
                        return Err(name_path.refuse(ComposeReason::MalformedCandidate));
                    }
                }
            }
            match &referring {
                Referring::Placed {
                    reference,
                    placement: Placement::Described { description, .. },
                    ..
                } => {
                    if let Some((words, cited @ Some(quote))) =
                        referent_words(input.memory_text(), &value)
                    {
                        match DescribedReferent::new(
                            quote,
                            reference.label(),
                            description,
                            referent_kind,
                        ) {
                            Ok(described) => {
                                value = CandidateSlot::Entity(CandidateEntity::new(
                                    CandidateEntityRef::Described(described),
                                    None,
                                    false,
                                ));
                            }
                            Err(_) => {
                                ignore_description();
                                let open = OpenReferent::new(
                                    words,
                                    cited,
                                    reference.label(),
                                    None,
                                    referent_kind,
                                )
                                .map_err(|reason| role_path.refuse(reason))?;
                                openings.push(RoleOpening::of(
                                    role_path,
                                    slot,
                                    &open,
                                    PlacementFailure::NoIdentity,
                                ));
                                deictic.extend(cited);
                                value = CandidateSlot::Entity(CandidateEntity::new(
                                    CandidateEntityRef::Open(open),
                                    None,
                                    true,
                                ));
                            }
                        }
                    }
                }
                Referring::Open {
                    reference,
                    opening,
                    unplaced,
                } => {
                    if let Some((words, cited)) = referent_words(input.memory_text(), &value) {
                        let key = match *opening {
                            Opening::Name { name, description } => {
                                match ReferentKey::named(name, description) {
                                    Ok(key) => Some(key),
                                    Err(_) => {
                                        ignore_description();
                                        ReferentKey::named(name, None).ok()
                                    }
                                }
                            }
                            Opening::Description(description) => {
                                match ReferentKey::described(description) {
                                    Ok(key) => Some(key),
                                    Err(_) => {
                                        ignore_description();
                                        None
                                    }
                                }
                            }
                            Opening::Words => None,
                        };
                        let open =
                            OpenReferent::new(words, cited, reference.label(), key, referent_kind)
                                .map_err(|reason| role_path.refuse(reason))?;
                        openings.push(RoleOpening::of(
                            role_path,
                            slot,
                            &open,
                            placement_failure(*unplaced),
                        ));
                        let unkeyed = open.key().is_none();
                        if unkeyed {
                            // Words kept open under no key are never a
                            // referent of their own.
                            deictic.extend(cited);
                        }
                        value = CandidateSlot::Entity(CandidateEntity::new(
                            CandidateEntityRef::Open(open),
                            None,
                            unkeyed,
                        ));
                    }
                }
                Referring::Placed { .. } | Referring::Unlabelled => {}
            }
            let referent = matches!(
                value,
                CandidateSlot::Entity(_) | CandidateSlot::Literal { .. }
            );
            if let Some(CitationRef::Text(filler)) = value.citation().filter(|_| referent) {
                if holder.is_some() || class.is_some() {
                    let holder = holder.and_then(|holder| {
                        bind_holder(input, &evidence, span, filler, holder, &mut deictic)
                    });
                    // A possessor kept open is listed with the roles kept
                    // open, under its holder path.
                    if let Some(CandidateEntityRef::Open(open)) =
                        holder.as_ref().map(|holder| &holder.holder().reference)
                    {
                        openings.push(RoleOpening::of(
                            role_path.field(FactField::Holder)?,
                            slot,
                            open,
                            PlacementFailure::NoIdentity,
                        ));
                    }
                    hints.push(FillerHints {
                        filler,
                        holder,
                        class,
                        path: role_path,
                    });
                }
            }
            if let (Some(reference), Some(identity)) = (label, identity) {
                if referent {
                    let words = match value.citation() {
                        Some(CitationRef::Text(words)) => Some(words),
                        _ => None,
                    };
                    references.push(reference.record(words, None, identity));
                }
            }
            claim_targets[index] = value.identity_target();
            push_field(
                bind_role(role, value, &mut occupied, slot),
                &mut roles,
                &mut circumstances,
            );
        }
        // Each identity claim names the one filler its label names, by the
        // words the role quotes; any other claim is dropped and noted.
        let mut identities = Vec::new();
        for (index, target) in claimed.iter().enumerate() {
            let Some(target) = target else {
                continue;
            };
            let claim_path = path.field(Roles)?.item(index)?.field(SameAs)?;
            match (
                claim_words[index],
                target.and_then(|target| claim_targets[target]),
            ) {
                (Some(words), Some(target)) => {
                    deictic.push(words);
                    identities.push(CandidateIdentity {
                        words,
                        target,
                        path: claim_path,
                    });
                }
                _ => evidence
                    .diagnostics
                    .push((AdmissionDiagnosticKind::SameAsMalformed, claim_path)),
            }
        }
        let mut quantities = bound_circumstances
            .iter()
            .filter(|(_, _, _, quantity)| quantity.is_some());
        let target = if quantities.next().is_some() && quantities.next().is_none() {
            bound_circumstances
                .iter()
                .find_map(|(kind, _, value, _)| match value {
                    CandidateSlot::Literal {
                        text,
                        citation: CandidateCitation::Inferred,
                    } if kind.as_ref() == "quantity_of" && !text.trim().is_empty() => {
                        Some(text.clone())
                    }
                    _ => None,
                })
        } else {
            None
        };
        let target_span = bound_circumstances
            .iter()
            .find(|(kind, _, _, _)| kind.as_ref() == "quantity_referent")
            .and_then(|(_, _, value, _)| value.citation());
        let mut bound_quantity = false;
        for (kind, _, value, quantity) in bound_circumstances {
            let typed = quantity.and_then(|quantity| {
                quantity.bind(
                    &kind,
                    &value,
                    target.as_deref().map(|role| (role, target_span)),
                )
            });
            if let Some(quantity) = typed {
                bound_quantity = true;
                circumstances.push(CandidateRole::Slot {
                    slot: StructuralSlot::Quantity,
                    value: quantity,
                });
                continue;
            }
            match circumstance_slot(&kind) {
                StructuralSlot::Qualifiers => {
                    let (Typed::Slot(value) | Typed::Qualifier(value)) =
                        values.type_filler(&kind, StructuralSlot::Qualifiers, value, None);
                    roles.push(CandidateRole::Qualifier { label: kind, value })
                }
                StructuralSlot::Reason => circumstances.push(CandidateRole::Reason {
                    value,
                    // protocol-token: compose output schema name
                    purpose: Some(kind.as_ref() == "purpose"),
                }),
                slot => circumstances.push(CandidateRole::Slot { slot, value }),
            }
        }
        if bound_quantity && target.is_some() {
            roles.retain(|field| !matches!(field, CandidateRole::Qualifier { label, .. } if matches!(label.as_ref(), "quantity_of" | "quantity_referent")));
        }
        if let Some((stated, span)) = value_time {
            roles.push(CandidateRole::Qualifier {
                label: STATED_TIME_VALUE.into(),
                value: CandidateSlot::Time(Box::new(
                    ProposedTime::new(
                        stated,
                        ProposedTimeUse::Standalone,
                        span.map(CitationRef::Text),
                    )
                    .map_err(|reason| path.refuse_at(ValueTime, reason))?,
                )),
            });
        }
        let time_citation = time.span().map(CitationRef::Text);
        circumstances.push(CandidateRole::Slot {
            slot: StructuralSlot::Time,
            value: CandidateSlot::Time(Box::new(
                ProposedTime::new(time, ProposedTimeUse::Standalone, time_citation)
                    .map_err(|reason| time_path.refuse(reason))?,
            )),
        });
        for (label, slot, refusal) in dropped {
            let required = declared.and_then(|definition| {
                definition.roles.iter().find(|role| {
                    role.multiplicity == RoleMultiplicity::Required
                        && (role.name == label
                            || slot != StructuralSlot::Qualifiers && slot == role.structural_slot())
                })
            });
            if let Some(required) = required {
                let has_filler = roles.iter().chain(&circumstances).any(|field| match field {
                    CandidateRole::Qualifier { label, .. } => {
                        required.structural_slot() == StructuralSlot::Qualifiers
                            && required.name == *label
                    }
                    field => field.slot() == required.structural_slot(),
                });
                if !has_filler {
                    return Err(refusal);
                }
            }
        }
        let property = restate_known_cell(input.known_properties(), self.property, &mut roles);
        let mut candidate = AssertionCandidate::new(AssertionCandidateParts {
            id,
            text: text.into(),
            span: CitationRef::Text(span),
            kind,
            predicate,
            roles,
            circumstances,
            polarity: self.polarity.into(),
            modality,
            recurrence: self.recurrence.into(),
            property,
            attribution,
            links: Vec::new(),
            nested: false,
            schema_generation: input.schema().schema_generation_id(),
        })
        .map_err(|reason| path.refuse(reason))?;
        for hint in hints {
            hint.mark(&mut candidate);
        }
        for reference in references {
            if candidate.label_reference(reference).is_err() {
                tracing::debug!(path = %path, "compose reference record dropped");
            }
        }
        for claim in identities {
            candidate
                .state_identity(claim)
                .map_err(|reason| path.refuse(reason))?;
        }
        for opening in openings {
            candidate
                .record_opening(opening)
                .map_err(|reason| path.refuse(reason))?;
        }
        if self.holding {
            candidate.mark_holding();
        }
        Ok(BoundFact {
            candidate,
            local_id: self.id,
            links: self.links,
            deictic,
        })
    }

    /// The quoted words of this fact's roles and holders the composer labels
    /// as references to an agent of the utterance, with each label.
    fn deictic_labels(&self) -> impl Iterator<Item = (&str, Reference)> + '_ {
        self.roles.iter().flat_map(|role| {
            let own = match (&role.surface, role.reference) {
                (Surface::Quote(quote), Some(reference)) if reference.is_deictic() => {
                    Some((quote.as_ref(), reference))
                }
                _ => None,
            };
            let holder = role.holder.as_ref().and_then(|holder| {
                holder
                    .reference
                    .filter(|reference| reference.is_deictic())
                    .map(|reference| (holder.quote.as_ref(), reference))
            });
            own.into_iter().chain(holder)
        })
    }

    /// The quoted spans of this fact's roles that refer to an agent of the
    /// utterance, located inside `scope`.
    fn deictic_quotes(&self, text: &str, scope: Option<Span>) -> Vec<Span> {
        let Some(scope) = scope else {
            return Vec::new();
        };
        let locator = QuoteLocator::new(text);
        let scopes = [scope];
        self.roles
            .iter()
            .filter(|role| role.reference.is_some_and(Reference::is_deictic))
            .filter_map(|role| match &role.surface {
                Surface::Quote(quote) => quoted_span(text, &locator, &scopes, quote),
                Surface::Value(_) | Surface::Flag(_) => None,
            })
            .collect()
    }
}

impl FillerHints {
    /// Records the holder and class on `candidate`. A class that is no plain
    /// noun, or a holder or class contradicting one already recorded for the
    /// filler, is dropped; the fact keeps its claim.
    fn mark(self, candidate: &mut AssertionCandidate) {
        if let Some(holder) = self.holder {
            if candidate.hold(holder).is_err() {
                tracing::debug!(path = %self.path, "compose holder dropped");
            }
        }
        if let Some(class) = self.class {
            if EntityClass::new(&class)
                .and_then(|class| candidate.classify(self.filler, class))
                .is_err()
            {
                tracing::debug!(path = %self.path, "compose class dropped");
            }
        }
    }
}

/// The holder the composer marks on the role quoted at `filler` in the fact
/// at `fact`: its words lie inside the filler or inside the fact's quote,
/// wherever the language places a possessor ("Velk's dog", "the dog of
/// Velk", "el perro de Velk", "ヴェクの犬"), are not the whole filler, and
/// denote a referent, placed as a role's words are:
///
/// - "my" and "your" bind the declared speaker or addressee;
/// - "our" binds the speaker's group exactly as a role's "we" does: the
///   declared organization, else an offered entity the composer cites as
///   the group, else the speaker's own group, described by the memory's
///   words when cited;
/// - any other words citing an offered entity bind that entity;
/// - a name binds when the memory, its preceding turns or its source spell
///   it, and an unspelled one keeps the holder open under the holder's own
///   words; words without a name bind by those words;
/// - a description binds the one individual it describes, never a name;
/// - a pro-form binds the name, else the description, of the referent it
///   stands for when spelled in the memory, its preceding turns or its
///   source.
///
/// Any other holder is dropped and the fact decodes without it.
///
/// - Chat "I took my ferrets out" by Velk, holder `my` speaker → the creator.
/// - Chat "our cell is charged" by Velk → the group of Velk.
/// - Lease "the lessee's deposit", holder `lessee` described → described `lessee`.
/// - Chat "Marisol's bike", holder named `Marisol Vega` spelled nowhere →
///   open under the name `Marisol`.
/// - Chat "his car", `his` pro_form named `Omar` nowhere spelled → dropped.
fn bind_holder(
    input: ComposeInput<'_>,
    evidence: &Evidence<'_, '_>,
    fact: Span,
    filler: Span,
    wire: WireHolder,
    deictic: &mut Vec<Span>,
) -> Option<CandidateHolder> {
    let quote = evidence
        .locator
        .locate(&wire.quote, &[filler, fact])
        .ok()?
        .span();
    let words = quote.slice(evidence.text).ok()?;
    let conflicting = evidence.conflicts.contains(&wire.quote);
    let offered = || {
        let entity = input.known_entities().cited(wire.known.as_deref()?)?;
        offered_mention(input, quote, entity).ok()
    };
    let mention = HolderWords {
        input,
        fact,
        quote,
        words,
        wire: &wire,
    };
    let entity = match wire.reference {
        Some(
            reference @ (Reference::Speaker
            | Reference::Addressee
            | Reference::Reader
            | Reference::Narrator),
        ) => {
            if conflicting {
                deictic.push(quote);
                return None;
            }
            let Resolution::Agent(agent) = reference.resolve(input.source(), fact) else {
                return None;
            };
            deictic.push(quote);
            deixis::agent_entity(agent)
        }
        Some(Reference::SpeakerGroup) => {
            if conflicting {
                deictic.push(quote);
                return None;
            }
            mention.group(deictic)?
        }
        Some(Reference::ProForm) => offered().or_else(|| mention.pro_form())?,
        Some(Reference::Described) => offered().or_else(|| mention.described())?,
        Some(Reference::Named) | None => offered().or_else(|| mention.named())?,
    };
    CandidateHolder::new(filler, quote, entity).ok()
}

/// A holder's words located at `quote` in the fact at `fact`, with what the
/// composer gives for them.
struct HolderWords<'h, 'i> {
    input: ComposeInput<'i>,
    fact: Span,
    quote: Span,
    words: &'h str,
    wire: &'h WireHolder,
}

impl HolderWords<'_, '_> {
    /// A field the composer gives, trimmed; `None` when absent or blank.
    fn given(field: Option<&str>) -> Option<&str> {
        field.map(str::trim).filter(|words| !words.is_empty())
    }

    /// Whether the memory text itself spells `words`.
    fn in_memory(&self, words: &str) -> bool {
        spelling(self.input, self.fact, words) == Spelling::Memory
    }

    /// Whether the memory, its preceding turns or its source spell `name`
    /// as words other than the holder's own.
    fn names_antecedent(&self, name: &str) -> bool {
        names_antecedent(self.input, self.fact, self.words, name)
    }

    /// The speaker's group the words refer to, placed as a role's
    /// speaker-group words are; `None` when the source declares no speaker.
    fn group(&self, deictic: &mut Vec<Span>) -> Option<CandidateEntity> {
        let description =
            placement::group_description(self.wire.description.as_deref(), &|words| {
                spelling(self.input, self.fact, words)
            });
        let context = PlacementContext {
            source: self.input.source(),
            known: self.input.known_entities(),
            fact: self.fact,
            names_antecedent: &|name| self.names_antecedent(name),
        };
        let claim = GroupClaim {
            description,
            known: self.wire.known.as_deref(),
            members: &[],
        };
        match placement::place_group(&claim, &context).ok()? {
            GroupPlacement::Organization(agent) => {
                deictic.push(self.quote);
                Some(deixis::agent_entity(agent))
            }
            GroupPlacement::Known(entity) => offered_mention(self.input, self.quote, entity).ok(),
            GroupPlacement::Own {
                speaker,
                description,
                members,
            } => {
                deictic.push(self.quote);
                speaker_group(
                    Some(self.quote),
                    ReferenceLabel::SpeakerGroup,
                    speaker,
                    description,
                    &members,
                )
                .ok()
            }
        }
    }

    /// A pro-form binds the name, else the description, of the referent it
    /// stands for, spelled other than as its own words.
    fn pro_form(&self) -> Option<CandidateEntity> {
        if let Some(name) =
            Self::given(self.wire.name.as_deref()).filter(|name| self.names_antecedent(name))
        {
            return CandidateEntity::named(self.quote, name, None).ok();
        }
        let description = Self::given(self.wire.description.as_deref())
            .filter(|description| self.names_antecedent(description))?;
        described_holder(self.quote, ReferenceLabel::ProForm, description)
    }

    /// A description binds the one individual it describes: the composer's
    /// description, else a name it gives in the description's place, each
    /// only when the memory spells it, else the holder's own words.
    fn described(&self) -> Option<CandidateEntity> {
        let description = Self::given(self.wire.description.as_deref())
            .filter(|words| self.in_memory(words))
            .or_else(|| {
                Self::given(self.wire.name.as_deref()).filter(|words| self.in_memory(words))
            })
            .unwrap_or_else(|| self.words.trim());
        described_holder(self.quote, ReferenceLabel::Described, description)
    }

    /// A name binds when the memory, its preceding turns or its source spell
    /// it; an unspelled one keeps the possessor open under the words that
    /// name it in the memory; words given no name bind by those words.
    fn named(&self) -> Option<CandidateEntity> {
        let description =
            Self::given(self.wire.description.as_deref()).filter(|words| self.in_memory(words));
        match Self::given(self.wire.name.as_deref()) {
            Some(name) if spelling(self.input, self.fact, name) != Spelling::Nowhere => {
                let mut named = CandidateEntity::named(self.quote, name, None).ok()?;
                if let Some(description) = description {
                    named.record_description(description).ok()?;
                }
                Some(named)
            }
            Some(_) => {
                let words = self.words.trim();
                let key = ReferentKey::named(words, description).ok()?;
                let open = OpenReferent::new(
                    words,
                    Some(self.quote),
                    ReferenceLabel::Named,
                    Some(key),
                    None,
                )
                .ok()?;
                Some(CandidateEntity::new(
                    CandidateEntityRef::Open(open),
                    None,
                    false,
                ))
            }
            None => CandidateEntity::named(self.quote, self.words.trim(), None).ok(),
        }
    }
}

/// The holder described as `description`, cited at `quote`.
fn described_holder(
    quote: Span,
    label: ReferenceLabel,
    description: &str,
) -> Option<CandidateEntity> {
    let described = DescribedReferent::new(quote, label, description, None).ok()?;
    Some(CandidateEntity::new(
        CandidateEntityRef::Described(described),
        None,
        false,
    ))
}

/// The speaker's group, anchored to `speaker` and referred to by the words
/// at `words`, described as `description`, with `companions` beside the
/// speaker.
fn speaker_group(
    words: Option<Span>,
    label: ReferenceLabel,
    speaker: CandidateSourceRole,
    description: Option<&str>,
    companions: &[Companion<'_>],
) -> Result<CandidateEntity, ComposeReason> {
    let others = companions.iter().filter_map(|companion| match *companion {
        Companion::Agent(agent) => Some(GroupMember::Agent(agent)),
        Companion::Known(entity) => GroupMember::known(entity.name()).ok(),
        // A name too long or malformed to keep leaves the member out, never
        // the group.
        Companion::Named(name) => GroupMember::named(name).ok(),
    });
    let group = GroupReferent::new(words, label, speaker, description, others)?;
    Ok(CandidateEntity::new(
        CandidateEntityRef::Group(group),
        None,
        false,
    ))
}

/// The words of one memory that its roles or holders label as references to
/// two different agents of the utterance: "I" as the speaker in one fact and
/// as the addressee in another. The composer contradicts itself about whom
/// such words denote, so none of their deictic references resolves; each is
/// left out as an unresolved reference and no entity is created.
///
/// - Chat by Velk to Jivara, "I" labelled speaker in one fact and addressee
///   in another → both roles unresolved, `labelled` 2.
/// - Ticket "you" labelled addressee in every fact → no conflict.
struct DeicticConflicts {
    /// The case-folded conflicting words.
    words: HashSet<String>,
    /// How many deictic roles and holders quote conflicting words.
    labelled: usize,
}

impl DeicticConflicts {
    fn of<'a>(facts: impl Iterator<Item = &'a Fact> + Clone) -> Self {
        let mut first: HashMap<String, Reference> = HashMap::new();
        let mut words = HashSet::new();
        for (quote, reference) in facts.clone().flat_map(Fact::deictic_labels) {
            let folded = fold_words(quote);
            if folded.is_empty() {
                continue;
            }
            if *first.entry(folded.clone()).or_insert(reference) != reference {
                words.insert(folded);
            }
        }
        let labelled = facts
            .flat_map(Fact::deictic_labels)
            .filter(|(quote, _)| words.contains(&fold_words(quote)))
            .count();
        Self { words, labelled }
    }

    /// Whether `quote` is words the memory labels as two different agents.
    fn contains(&self, quote: &str) -> bool {
        !self.words.is_empty() && self.words.contains(&fold_words(quote))
    }
}

/// `words` trimmed and lower-cased, so spellings differing only in case
/// compare equal.
fn fold_words(words: &str) -> String {
    words.trim().to_lowercase()
}

/// Where a role's quote stands: its located span, else its first occurrence
/// inside the narrowest scope holding it when the words recur. Every other
/// occurrence shares its spelling, which is what suppression compares.
fn quoted_span(
    text: &str,
    locator: &QuoteLocator<'_>,
    scopes: &[Span],
    quote: &str,
) -> Option<Span> {
    if let Ok(found) = locator.locate(quote, scopes) {
        return Some(found.span());
    }
    let quote = quote.trim();
    if quote.is_empty() {
        return None;
    }
    scopes.iter().find_map(|scope| {
        let start = scope.start() as usize;
        let offset = text.get(start..scope.end() as usize)?.find(quote)?;
        let from = u32::try_from(start + offset).ok()?;
        Span::new(from, from + u32::try_from(quote.len()).ok()?).ok()
    })
}

/// A declared entity role can supply its citation and resolved spelling as two entries.
fn resolved_role_spellings(
    declared: Option<&AssertionPredicateDef>,
    roles: &[Role],
) -> (HashMap<usize, Box<str>>, HashSet<usize>) {
    let mut alternates = HashMap::new();
    let mut paired = HashSet::new();
    if let Some(declared) = declared {
        for binding in declared.roles.iter().filter(|role| {
            !role.value_kinds.is_empty()
                && role
                    .value_kinds
                    .iter()
                    .all(|kind| matches!(kind, RoleValueKind::Entity(_)))
        }) {
            let mut matches = roles
                .iter()
                .enumerate()
                .filter(|(_, role)| role.role == binding.name);
            let (Some(first), Some(second), None) =
                (matches.next(), matches.next(), matches.next())
            else {
                continue;
            };
            let (quote, value, spelling) = match (first, second) {
                (
                    (
                        quote,
                        Role {
                            surface: Surface::Quote(_),
                            name: None,
                            ..
                        },
                    ),
                    (
                        value,
                        Role {
                            surface: Surface::Value(spelling),
                            ..
                        },
                    ),
                )
                | (
                    (
                        value,
                        Role {
                            surface: Surface::Value(spelling),
                            ..
                        },
                    ),
                    (
                        quote,
                        Role {
                            surface: Surface::Quote(_),
                            name: None,
                            ..
                        },
                    ),
                ) => (quote, value, spelling),
                _ => continue,
            };
            if !spelling.trim().is_empty()
                && spelling.len() <= brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES
            {
                alternates.insert(quote, spelling.clone());
                paired.insert(value);
            }
        }
    }
    (alternates, paired)
}

/// How a role or qualifier filler is stored once its value type is known.
enum Typed {
    /// The filler stays in the slot it was proposed for.
    Slot(CandidateSlot),
    /// The filler is a time the proposed slot cannot hold; it is kept as a
    /// qualifier labelled with the proposed role.
    Qualifier(CandidateSlot),
}

/// Types the fillers of one fact that are values rather than referents: a time,
/// date or duration expression, or an amount the composer types with its unit,
/// is never grounded as an entity. Words the composer did not type as an amount
/// stay what they are: "12 Harbor Road" named as a place is a place.
/// - Ticket "Retry is at 14:00." with object `14:00` and fact time `14:00` →
///   qualifier `object` holding the fact's typed time.
/// - Transaction "The invoice was 420 EUR." with object `420 EUR` typed
///   `{value 420, unit EUR, exact}` → a quantity of 420 with unit `EUR`.
/// - Sensor "Probe T2 read 37.5 C." with qualifier `reading` = `37.5 C` typed
///   `{value 37.5, unit C, exact}` → a quantity of 37.5 with unit `C`.
///
/// A role the matched user predicate declares keeps the value kinds it declares.
/// - Clinical note "prescribes cetirizine 5 mg" with `dose: required text` →
///   `dose` stays the cited text `5 mg`.
struct ValueFillers<'a> {
    declared: Option<&'a AssertionPredicateDef>,
    time: &'a AssertionTime,
    time_span: Option<Span>,
    /// The time the fact states as its value, and the words it cites.
    value_time: Option<(&'a AssertionTime, Option<Span>)>,
    quantity_room: usize,
}

impl ValueFillers<'_> {
    /// Whether a declared role for this filler admits `kind`; an undeclared
    /// filler admits every value kind.
    fn admits(&self, label: &str, slot: StructuralSlot, kind: &RoleValueKind) -> bool {
        let mut declared = self.declared.into_iter().flat_map(|definition| {
            definition.roles.iter().filter(|role| {
                role.name.as_ref() == label
                    || (slot != StructuralSlot::Qualifiers && role.structural_slot() == slot)
            })
        });
        let mut matched = false;
        let admitted = declared.any(|role| {
            matched = true;
            role.value_kinds.contains(kind)
        });
        admitted || !matched
    }

    fn type_filler(
        &mut self,
        label: &str,
        slot: StructuralSlot,
        value: CandidateSlot,
        quantity: Option<&TypedQuantity>,
    ) -> Typed {
        let CandidateSlot::Literal {
            citation: CandidateCitation::Quote(CitationRef::Text(span)),
            ..
        } = &value
        else {
            return Typed::Slot(value);
        };
        let stated = self
            .value_time
            .filter(|(_, stated)| *stated == Some(*span))
            .map(|(time, _)| time);
        if stated.is_some() || Some(*span) == self.time_span {
            if !self.admits(label, slot, &RoleValueKind::Time) {
                return Typed::Slot(value);
            }
            let time = ProposedTime::new(
                stated.unwrap_or(self.time).clone(),
                ProposedTimeUse::Standalone,
                Some(CitationRef::Text(*span)),
            );
            return match time {
                Ok(time) if slot == StructuralSlot::Qualifiers => {
                    Typed::Slot(CandidateSlot::Time(Box::new(time)))
                }
                Ok(time) => Typed::Qualifier(CandidateSlot::Time(Box::new(time))),
                Err(_) => Typed::Slot(value),
            };
        }
        let Some(quantity) = quantity else {
            return Typed::Slot(value);
        };
        let holds_quantity = matches!(
            slot,
            StructuralSlot::Object
                | StructuralSlot::Origin
                | StructuralSlot::Destination
                | StructuralSlot::Qualifiers
        );
        if !holds_quantity
            || self.quantity_room == 0
            || !self.admits(label, slot, &RoleValueKind::Quantity)
        {
            return Typed::Slot(value);
        }
        let property = if slot == StructuralSlot::Qualifiers {
            label
        } else {
            "quantity"
        };
        match quantity.bind(property, &value, None) {
            Some(quantity) => {
                self.quantity_room -= 1;
                Typed::Slot(quantity)
            }
            None => Typed::Slot(value),
        }
    }
}

/// The structural slot a circumstance's kind names: one schema label per
/// slot. A purpose is a reason the fact is meant to serve, filed in the reason
/// slot with its purpose marked. Any other label is a qualifier of its own.
fn circumstance_slot(kind: &str) -> StructuralSlot {
    match kind {
        "location" => StructuralSlot::Location, // protocol-token: compose output schema name
        "manner" => StructuralSlot::Manner,     // protocol-token: compose output schema name
        "condition" => StructuralSlot::Condition, // protocol-token: compose output schema name
        "reason" => StructuralSlot::Reason,     // protocol-token: compose output schema name
        "purpose" => StructuralSlot::Reason,    // protocol-token: compose output schema name
        _ => StructuralSlot::Qualifiers,
    }
}

/// The structural slot a role label names: the compose schema's role names
/// are the only keys, one per slot. Any other label takes the slot its
/// declared role binds, or is a qualifier of its own.
fn role_slot(label: &str, declared: Option<StructuralSlot>) -> StructuralSlot {
    match label {
        "subject" => StructuralSlot::Subject, // protocol-token: compose output schema name
        "object" => StructuralSlot::Object,   // protocol-token: compose output schema name
        "recipient" => StructuralSlot::Recipient, // protocol-token: compose output schema name
        "participant" => StructuralSlot::Participant, // protocol-token: compose output schema name
        "origin" => StructuralSlot::Origin,   // protocol-token: compose output schema name
        "destination" => StructuralSlot::Destination, // protocol-token: compose output schema name
        "content" => StructuralSlot::Content, // protocol-token: compose output schema name
        _ => match declared {
            Some(
                slot @ (StructuralSlot::Reason
                | StructuralSlot::Subject
                | StructuralSlot::Object
                | StructuralSlot::Recipient
                | StructuralSlot::Participant
                | StructuralSlot::Origin
                | StructuralSlot::Destination
                | StructuralSlot::Location
                | StructuralSlot::Manner
                | StructuralSlot::Condition),
            ) => slot,
            _ => StructuralSlot::Qualifiers,
        },
    }
}

fn bind_role(
    label: Box<str>,
    value: CandidateSlot,
    occupied: &mut HashSet<StructuralSlot>,
    slot: StructuralSlot,
) -> CandidateRole {
    match slot {
        StructuralSlot::Content if occupied.insert(slot) => CandidateRole::Content {
            value,
            question: None,
        },
        StructuralSlot::Reason => CandidateRole::Reason {
            value,
            purpose: None,
        },
        StructuralSlot::Content | StructuralSlot::Qualifiers => {
            CandidateRole::Qualifier { label, value }
        }
        slot if slot.is_single() && !occupied.insert(slot) => {
            CandidateRole::Qualifier { label, value }
        }
        slot => CandidateRole::Slot { slot, value },
    }
}

/// Files `field` among the fact's circumstances or its roles by its slot.
fn push_field(
    field: CandidateRole,
    roles: &mut Vec<CandidateRole>,
    circumstances: &mut Vec<CandidateRole>,
) {
    if is_circumstance(field.slot()) {
        circumstances.push(field);
    } else {
        roles.push(field);
    }
}

/// The offered entity `entity` as the referent cited by the words at `quote`:
/// its canonical name, with the referent label of its kind.
fn known_mention(
    input: ComposeInput<'_>,
    quote: Span,
    entity: &KnownEntity,
    path: FactFieldPath,
) -> Result<CandidateEntity, ComposeRefusal> {
    offered_mention(input, quote, entity).map_err(|reason| path.refuse(reason))
}

/// The offered entity `entity` cited by the words at `quote`, as
/// [`known_mention`] places it.
fn offered_mention(
    input: ComposeInput<'_>,
    quote: Span,
    entity: &KnownEntity,
) -> Result<CandidateEntity, ComposeReason> {
    let mut named = CandidateEntity::named(quote, entity.name(), None)?;
    if let CandidateEntityRef::Named(mention) = &mut named.reference {
        mention.label = referent_label(input, entity.kind());
    }
    Ok(named)
}

/// Whether a filler in `slot` is a circumstance of the fact rather than a role.
fn is_circumstance(slot: StructuralSlot) -> bool {
    matches!(
        slot,
        StructuralSlot::Location
            | StructuralSlot::Reason
            | StructuralSlot::Manner
            | StructuralSlot::Condition
    )
}

/// Whether a role in `slot` holds a participant: a referent the memory names,
/// never a value, proposition or label.
fn holds_referent(slot: StructuralSlot) -> bool {
    matches!(
        slot,
        StructuralSlot::Subject
            | StructuralSlot::Object
            | StructuralSlot::Recipient
            | StructuralSlot::Participant
            | StructuralSlot::Origin
            | StructuralSlot::Destination
            | StructuralSlot::Location
    )
}

/// How a participant value the composer gave without a quote is stored.
enum ParticipantValue {
    /// It stays the composer's uncited value: a source agent's name, or the
    /// resolution of a role the fact also quotes.
    Kept,
    /// It is cited at the memory's own words for it.
    Mentioned(Span),
    /// It names nothing the memory or its source says: a placeholder or a note.
    Ungrounded,
}

/// A participant is a referent the source states. An uncited participant value
/// that names a source agent, or resolves a role the fact also quotes, is kept;
/// one the memory spells (whole words, case-insensitive; inside the fact's
/// quote first, then anywhere in the memory) is cited there; anything else is a
/// placeholder or a note and is never stored as the participant.
/// - Clinical note "Patient reports chest pain. Started amlodipine." with
///   subject value `Patient` on the second fact → cited at `Patient`.
/// - Lease clause "Rent is due monthly." with subject value `unknown tenant`
///   → ungrounded; the fact keeps no subject.
/// - Chat by Velk "my first tournament" with subject quote `my first tournament`
///   and value `Velk's first tournament` → kept as the quote's resolution.
fn ground_participant_value(
    input: ComposeInput<'_>,
    fact: Span,
    value: &str,
    quoted: bool,
) -> ParticipantValue {
    let value = value.trim();
    if value.is_empty() {
        return ParticipantValue::Ungrounded;
    }
    if names_source_agent(input.source(), fact, value) {
        return ParticipantValue::Kept;
    }
    let text = input.memory_text();
    if let Some(mention) = first_mention(text, fact, value).or_else(|| memory_mention(text, value))
    {
        return ParticipantValue::Mentioned(mention);
    }
    if quoted {
        ParticipantValue::Kept
    } else {
        ParticipantValue::Ungrounded
    }
}

/// Whether `name` names the referent the pro-form `words` of a fact at `fact`
/// stand in for: a name other than the words themselves, spelled as whole
/// words in the memory or in an earlier turn of its session, or the name of
/// one of the memory's source agents. Anything else leaves the reference
/// unresolved, so the words never become a referent of their own.
/// - Chat turn "I've kept them for 3 years" after the turn "I just got two
///   ferrets!", with `them` named `ferrets` → names the antecedent.
/// - The same turn with `them` named `them`, or named `tortoises` that no
///   turn spells → unresolved.
fn names_antecedent(input: ComposeInput<'_>, fact: Span, words: &str, name: &str) -> bool {
    let name = name.trim();
    let folded = |text: &str| text.trim().to_lowercase();
    if name.is_empty() || folded(name) == folded(words) {
        return false;
    }
    names_source_agent(input.source(), fact, name)
        || memory_mention(input.memory_text(), name).is_some()
        || input
            .preceding_turns()
            .as_slice()
            .iter()
            .any(|turn| memory_mention(turn.text(), name).is_some())
}

/// Whether `value` is the name of the memory's creator, the creator of the
/// segment holding `fact`, or its one primary audience member.
fn names_source_agent(source: Option<&SourceContext>, fact: Span, value: &str) -> bool {
    let Some(source) = source else {
        return false;
    };
    let key = value.trim().to_lowercase();
    let matches = |name: &str| name.trim().to_lowercase() == key;
    source.segments().iter().any(|segment| {
        segment.span().start() <= fact.start()
            && fact.end() <= segment.span().end()
            && segment.creator().is_some_and(|agent| matches(agent.name()))
    }) || source.creator().is_some_and(|agent| matches(agent.name()))
        || source
            .primary_audience()
            .is_some_and(|agent| matches(agent.name()))
}

/// The first whole-word occurrence of `name` anywhere in the memory.
fn memory_mention(text: &str, name: &str) -> Option<Span> {
    first_mention(
        text,
        Span::new(0, u32::try_from(text.len()).ok()?).ok()?,
        name,
    )
}

/// The first whole-word occurrence of `name` inside `scope`, exact first, then
/// ignoring letter case. Whole words are judged by Unicode word segmentation,
/// so a name written against a particle in an unspaced script is found.
fn first_mention(text: &str, scope: Span, name: &str) -> Option<Span> {
    if let Some(span) = whole_word_occurrences(text, scope, name).next() {
        return Some(span);
    }
    let window = text.get(scope.start() as usize..scope.end() as usize)?;
    let folded = |part: &str| {
        part.chars()
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let needle = folded(name);
    window.char_indices().find_map(|(offset, _)| {
        let from = scope.start() as usize + offset;
        let to = from.checked_add(name.len())?;
        let candidate = text.get(from..to).filter(|_| to <= scope.end() as usize)?;
        (folded(candidate) == needle && stands_as_words(text, from, to))
            .then(|| Span::new(u32::try_from(from).ok()?, u32::try_from(to).ok()?).ok())
            .flatten()
    })
}

impl Attribution {
    fn bind(
        self,
        basis: Basis,
        source: Option<&SourceContext>,
        origin: CitationOrigin,
        fact_span: Span,
        evidence: &Evidence<'_, '_>,
        path: FactFieldPath,
    ) -> Result<Vec<CandidateAttribution>, ComposeRefusal> {
        if origin == CitationOrigin::Attachment {
            return Ok(vec![CandidateAttribution {
                agent: CandidateAttributionAgent::Source(CandidateSourceRole::Creator),
                span: None,
                basis: AttributionBasis::Shared,
            }]);
        }
        let normalized = |name: &str| name.trim().to_lowercase();
        let basis = match basis {
            Basis::Stated => AttributionBasis::Stated,
            Basis::Inferred => AttributionBasis::Inferred,
        };
        let relayed = match &self.relayed_by {
            Some(Relay::Single(_)) => true,
            Some(Relay::Chain(relays)) => !relays.is_empty(),
            None => false,
        };
        let who = self
            .who
            .as_deref()
            .map(normalized)
            .filter(|who| !who.is_empty());
        // Without a relay the creator states the fact; a speaker that is no
        // source agent and that the memory never spells is the creator,
        // unnamed.
        let unnamed_creator = |who: &str| {
            !relayed
                && !names_source_agent(source, fact_span, who)
                && memory_mention(evidence.text, who).is_none()
        };
        let (Some(who), Some(spoken)) = (who, self.who.filter(|who| !unnamed_creator(who))) else {
            if relayed {
                return Err(path.refuse_at(Who, ComposeReason::InvalidSource));
            }
            return Ok(vec![CandidateAttribution {
                agent: CandidateAttributionAgent::Source(CandidateSourceRole::Creator),
                span: None,
                basis,
            }]);
        };
        let segments = source.map_or(&[][..], SourceContext::segments);
        let segment_creator = |citation: Span| {
            let mut creators = segments.iter().filter_map(|segment| {
                let span = segment.span();
                (span.start() <= citation.start() && citation.end() <= span.end())
                    .then(|| segment.creator())
                    .flatten()
            });
            let creator = creators.next()?;
            creators
                .all(|other| other == creator)
                .then_some(creator.name())
        };
        let creator = source
            .and_then(SourceContext::creator)
            .map(|agent| agent.name());
        let author = segment_creator(fact_span).or(creator);
        let audience = source
            .and_then(SourceContext::primary_audience)
            .map(|agent| agent.name());
        let step = |name: Box<str>, key: &str, basis| {
            let cited = evidence
                .locator
                .locate(&name, &evidence.scopes)
                .ok()
                .map(|quote| quote.span());
            let matches = |agent: Option<&str>| agent.is_some_and(|name| normalized(name) == key);
            let role = if matches(segment_creator(cited.unwrap_or(fact_span))) {
                Some(CandidateSourceRole::SegmentCreator)
            } else if matches(creator) {
                Some(CandidateSourceRole::Creator)
            } else if matches(audience) {
                Some(CandidateSourceRole::Audience)
            } else {
                None
            };
            CandidateAttribution {
                agent: role.map_or_else(
                    || CandidateAttributionAgent::Literal(name),
                    CandidateAttributionAgent::Source,
                ),
                span: cited.map(CitationRef::Text),
                basis,
            }
        };
        let mut chain = vec![step(spoken, &who, basis)];
        let relay_path = path.field(RelayedBy)?;
        let relays = match self.relayed_by {
            Some(Relay::Single(relay)) => vec![relay],
            Some(Relay::Chain(relays)) if !relays.is_empty() => relays,
            Some(Relay::Chain(_)) => return Err(relay_path.refuse(ComposeReason::InvalidSource)),
            None => return Ok(chain),
        };
        let count = relays.len();
        let mut seen = HashSet::from([who]);
        for (index, relay) in relays.into_iter().enumerate() {
            let key = normalized(&relay);
            let invalid = key.is_empty()
                || (index + 1 == count
                    && author.is_some_and(|name| normalized(name) != key)
                    && creator.is_none_or(|name| normalized(name) != key))
                || !seen.insert(key.clone());
            if invalid {
                return Err(relay_path.refuse(ComposeReason::InvalidSource));
            }
            chain.push(step(relay, &key, AttributionBasis::Reported));
        }
        Ok(chain)
    }
}

#[cfg(test)]
mod tests;
