use brain_core::nodes::assertion_derivation::{
    CandidateOutcome, ComposeFailure, DetectedSpan, LabelGroupKind,
};
use brain_core::nodes::{
    AgentKind, CreatedAt, ReferenceBasis, SourceContext, SourceKind, Utterance, Zone,
};
use brain_core::time::TimePoint;
use serde_json::{json, Value};

use crate::framework::assertion_stages::{sentence_spans, CodePoints, ComposeInput};

pub const INSTRUCTION: &str = include_str!("compose-prompt.md");
const OUTPUT_CONVENTIONS: &str = "Link a stated subset to its total with relation subset_of when each fact has a single quantity. Use derived_quantity for a calculated quantity expressed as a resolved value. To retain meaningful quoted source material without asserting a predicate, use base_form mention and definition mention a subject.";

pub fn compose_memory(input: &ComposeInput<'_>) -> Result<String, ComposeFailure> {
    let text = input.memory_text();
    let offsets = CodePoints::new(text);
    let sentences: Vec<_> = (1..)
        .zip(sentence_spans(text))
        .filter_map(|(index, span)| {
            let [start, end] = offsets.span(span)?;
            Some([index, start, end])
        })
        .collect();
    let source = input.source();
    let reference = input.reference_time();
    let audience: Vec<_> = source
        .into_iter()
        .flat_map(|source| source.audience())
        .map(|member| json!({"agent": member.agent.name(), "primary": member.primary}))
        .collect();
    let utterance = source.map(SourceContext::utterance);
    let participants: Vec<_> = utterance
        .into_iter()
        .flat_map(Utterance::participants)
        .map(|agent| agent.name())
        .collect();
    let attachments: Vec<_> = source
        .into_iter()
        .flat_map(|source| source.attachment_spans(text))
        .map(|(span, attachment)| {
            json!({"span": offsets.span(span), "media_type": attachment.media_type})
        })
        .collect();
    let segments: Vec<_> = source
        .into_iter()
        .flat_map(|source| source.segments())
        .map(|segment| {
            json!({
                "span": offsets.span(segment.span()),
                "created_at": segment.created_at().and_then(created_at),
                "creator": segment.creator().map(|creator| creator.name()),
            })
        })
        .collect();
    serde_json::to_string(&json!({
        "text": text,
        "created_at": created_at(reference.at()),
        "created_at_basis": basis_name(reference.basis()),
        "creator": source.and_then(|source| source.creator()).map(|creator| creator.name()),
        "creator_kind": utterance.and_then(Utterance::creator_kind).map(AgentKind::as_str),
        "source_kind": utterance.and_then(Utterance::source_kind).map(SourceKind::as_str),
        "participants": participants,
        "on_behalf_of": utterance.and_then(Utterance::on_behalf_of).map(|agent| agent.name()),
        "organization": utterance.and_then(Utterance::organization).map(|agent| agent.name()),
        "audience_group": utterance.and_then(Utterance::audience_group).map(|agent| agent.name()),
        "audience": audience,
        "lang": source.and_then(|source| source.lang()),
        "source": source.and_then(|source| source.source()).map(|source| json!({
            "id": source.id, "title": source.title, "part_of": source.part_of,
        })),
        "region": source.and_then(|source| source.region()),
        "attachments": attachments,
        "segments": segments,
        "sentences": sentences,
    }))
    .map_err(|_| ComposeFailure::InvalidOutput)
}

pub fn compose_message(input: &ComposeInput<'_>) -> Result<String, ComposeFailure> {
    let offsets = CodePoints::new(input.memory_text());
    let mut task = if let Some(followup) = input.followup() {
        let prior: Vec<_> = followup
            .prior
            .iter()
            .filter_map(|row| {
                let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                    return None;
                };
                Some(prior_fact(input, candidate))
            })
            .collect();
        json!({
            "instruction": "Find missing source-grounded facts involving the target mentions. Return only additional facts. Use exact quotes. Cite already_admitted IDs as link targets where appropriate. Use fresh local IDs for new linked facts. Return an empty assertions array when no facts qualify.",
            "target_mentions": mention_values(input, &offsets, followup.targets),
            "already_admitted": prior,
        })
    } else {
        let mut instruction =
            String::from("Extract every independently meaningful fact from the memory.");
        let mut task = json!({});
        if let Some([start, end]) = input.window_span().and_then(|span| offsets.span(span)) {
            instruction.push_str(" The evidence for each assertion must fall entirely in extraction_window. Use the full memory to resolve context and provide exact quotes.");
            task["extraction_window"] = json!({ "start": start, "end": end });
        }
        let hints = mention_values(input, &offsets, input.window_findings());
        if !hints.is_empty() {
            task["hints"] = json!(hints);
            instruction.push_str(" The detected mentions are a detector's guesses at spans and kinds, offered as hints: each role's ref, name, description and kind follow from what the memory means, so a hinted pronoun is still a pro_form and a hinted word for several people is still no person.");
        }
        let misfiled = misfiled_values(input);
        if !misfiled.is_empty() {
            task["misfiled_objects"] = Value::Array(misfiled);
            instruction.push(' ');
            instruction.push_str(MISFILED_INSTRUCTION);
        }
        let unresolved = unresolved_values(input);
        if !unresolved.is_empty() {
            task["unresolved_references"] = Value::Array(unresolved);
            instruction.push(' ');
            instruction.push_str(UNRESOLVED_INSTRUCTION);
        }
        task["instruction"] = json!(instruction);
        task
    };
    task["output_conventions"] = json!(OUTPUT_CONVENTIONS);
    task["name_kinds"] = json!(name_kinds(input));
    let preceding = input.preceding_turns();
    if !preceding.is_empty() {
        task["preceding_turns"] = Value::Array(
            preceding
                .as_slice()
                .iter()
                .map(|turn| json!({"speaker": turn.speaker(), "text": turn.text()}))
                .collect(),
        );
    }
    let known = input.known_properties();
    if !known.is_empty() {
        task["known_properties"] = Value::Array(
            known
                .as_slice()
                .iter()
                .enumerate()
                .map(|(index, cell)| {
                    let mut offered = json!({
                        "id": brain_core::nodes::KnownProperties::key(index),
                        "holder": cell.holder(),
                        "property": cell.property().name(),
                        "value": cell.value(),
                    });
                    if let Some(kind) = cell.value_kind() {
                        offered["value_kind"] = json!(kind.as_str());
                    }
                    if cell.is_restated() {
                        offered["restated"] = json!(true);
                    }
                    offered
                })
                .collect(),
        );
        if known.as_slice().iter().any(|cell| cell.is_restated()) {
            let instruction = format!(
                "{} {}",
                task["instruction"].as_str().unwrap_or_default(),
                RESTATED_INSTRUCTION
            );
            task["instruction"] = json!(instruction);
        }
    }
    let relations = input.known_relations();
    if !relations.is_empty() {
        task["known_relations"] = Value::Array(
            relations
                .as_slice()
                .iter()
                .enumerate()
                .map(|(index, relation)| {
                    json!({
                        "id": brain_core::nodes::KnownRelations::key(index),
                        "base_form": relation.base_form(),
                        "definition": relation.offered_definition(),
                    })
                })
                .collect(),
        );
        let instruction = format!(
            "{} {}",
            task["instruction"].as_str().unwrap_or_default(),
            KNOWN_RELATIONS_INSTRUCTION
        );
        task["instruction"] = json!(instruction);
    }
    let entities = input.known_entities();
    if !entities.is_empty() {
        task["known_entities"] = Value::Array(
            entities
                .iter()
                .enumerate()
                .map(|(index, entity)| {
                    json!({
                        "id": brain_core::nodes::KnownEntities::key(index),
                        "name": entity.name(),
                        "kind": entity.kind(),
                        "also_called": entity.also_called(),
                    })
                })
                .collect(),
        );
        let instruction = format!(
            "{} {}",
            task["instruction"].as_str().unwrap_or_default(),
            KNOWN_ENTITIES_INSTRUCTION
        );
        task["instruction"] = json!(instruction);
    }
    if !input.schema().predicates().is_empty() {
        task["predicates"] = Value::Array(input.schema().predicates().iter().map(|predicate| json!({
            "id": predicate.id, "key": predicate.key, "definition": predicate.description, "aliases": predicate.aliases,
            "roles": predicate.roles.iter().map(|role| json!({
                "name": role.name,
                "slot": slot_name(role.structural_slot()),
                "required": role.multiplicity == brain_core::nodes::assertion_derivation::RoleMultiplicity::Required,
            })).collect::<Vec<_>>(),
            "relation": predicate.relation.map(|relation| json!({
                "from_role": relation.from_role, "to_role": relation.to_role,
            })),
        })).collect());
    }
    serde_json::to_string(&task).map_err(|_| ComposeFailure::InvalidOutput)
}

/// Told to a composition offered the relations the space already records:
/// one relation told in other words is filed under the relation it states.
const KNOWN_RELATIONS_INSTRUCTION: &str = "known_relations lists relations the memory store already records for the people and things this memory names. When a fact states one of them — the same relation in the same sense, whatever words the memory uses for it, including the same relation seen from the other participant's side with the roles kept as the relation defines them — set predicate.known to that relation's id. Set it to null when the fact states a relation none of them is, and give the fact its own base_form and definition as usual.";

/// Told to a composition offered the entities the space already records:
/// a role whose referent is one of them cites it, so the referent keeps one
/// identity whatever words the memory uses for it.
const KNOWN_ENTITIES_INSTRUCTION: &str = "known_entities lists people, places and things the memory store already records, each with its id, name, kind and the other names it is also_called. When a role's referent is the same individual as one of them, set that role's known to its id — also when the memory calls it by a nickname, an abbreviation, the singular or plural of its name, a description of it, or a pro_form standing for it. Set known to null when the referent is none of them, and never cite an entry for a different individual of the same kind: another draft, another site or another patient is not the one listed. Cite an entry for a speaker_group role or possessor only when that entry is the very group the speaker speaks for, never the speaker's own entry.";

/// Told to a composition of a memory whose earlier composition left a role
/// whose referent it could not place.
const UNRESOLVED_INSTRUCTION: &str = "Each entry of unresolved_references is a role an earlier composition of this memory could not tie to one referent, so that role was kept open under its own words. For each, give the role the name of the referent as this memory, preceding_turns or the source spell it, or a description of it in those words, or set known to the known_entities entry it refers to; when nothing names or describes it, give the role as before and it stays open. Never give the role's own words as the name.";

/// The roles an earlier composition left unresolved, as the memory's words:
/// the fact, the role, its words and what it lacked.
fn unresolved_values(input: &ComposeInput<'_>) -> Vec<Value> {
    let text = input.memory_text();
    input
        .unresolved_references()
        .iter()
        .filter_map(|unresolved| {
            Some(json!({
                "quote": unresolved.fact().slice(text).ok()?,
                "role": unresolved.role(),
                "words": unresolved.words(),
                "reason": format!(
                    "the {} quoted \u{201c}{}\u{201d} refers to a referent but names none: give that referent's name or description from this memory, preceding_turns or the source",
                    unresolved.role(),
                    unresolved.words()
                ),
            }))
        })
        .collect()
}

/// Told to a composition whose offer marks a known property restated: an
/// earlier composition of the same memory stated or denied that property's
/// current value for its holder under another property.
const RESTATED_INSTRUCTION: &str = "A known property marked restated had its current value stated, changed or denied for its holder by an earlier composition of this memory under another property name. For each fact about that holder whose object is that value, or which changes or denies it, decide whether it states the same property; when it does, set property.known to that id. When it states a different property of the holder, keep that property and null.";

/// Told to a composition of a memory whose earlier composition filed a
/// party or place as the object of an action while a thing the same words
/// name filled no role.
const MISFILED_INSTRUCTION: &str = "Each entry of misfiled_objects is a fact an earlier composition of this memory gave the party or place in object as its object, while the words in thing, inside the same fact, filled no role. Decide what the action acts on. When it acts on the thing, the thing is the object, and the party or place is the recipient when it receives the thing, the destination when the thing ends up there, or the origin when the thing comes from it. Keep the party or place as the object only when the action acts on it itself, as visiting, joining or leaving it does.";

/// The facts an earlier composition misfiled, as the memory's words: the
/// fact, its object and the thing no role held.
fn misfiled_values(input: &ComposeInput<'_>) -> Vec<Value> {
    let text = input.memory_text();
    input
        .misfiled_objects()
        .iter()
        .filter_map(|misfiled| {
            Some(json!({
                "quote": misfiled.fact().slice(text).ok()?,
                "object": misfiled.party().slice(text).ok()?,
                "thing": misfiled.thing().slice(text).ok()?,
            }))
        })
        .collect()
}

/// The referent label keys a compose call may give as a name's kind.
fn name_kinds<'a>(input: &ComposeInput<'a>) -> Vec<&'a str> {
    input
        .schema()
        .detection_labels()
        .groups()
        .iter()
        .filter(|group| group.kind == LabelGroupKind::Entity)
        .flat_map(|group| group.labels.iter())
        .filter_map(|label| label.key.rsplit(':').next())
        .fold(Vec::new(), |mut kinds, kind| {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
            kinds
        })
}

fn mention_values(
    input: &ComposeInput<'_>,
    offsets: &CodePoints,
    findings: &[DetectedSpan],
) -> Vec<Value> {
    let labels = input.schema().detection_labels();
    findings.iter().filter_map(|hit| {
        if input.window_span().is_some_and(|span| hit.span.end() > span.end()) {
            return None;
        }
        let label = labels.get(hit.label)?;
        let group = match labels.kind(hit.label)? {
            LabelGroupKind::Entity => "referents",
            LabelGroupKind::TimeExpression => "temporal",
            LabelGroupKind::Quantity => "measurements",
            _ => return None,
        };
        let [start, end] = offsets.span(hit.span)?;
        Some(json!({
            "text": hit.span.slice(input.memory_text()).ok()?,
            "span": {"start": start, "end": end},
            "group": group, "label": label.prompt, "confidence": hit.score, "entity_type": label.entity_type,
        }))
    }).collect()
}

fn created_at(created_at: &CreatedAt) -> Option<String> {
    let (date, clock, zone) = match created_at.value() {
        TimePoint::Civil(civil) => (civil.date(), civil.clock(), String::new()),
        TimePoint::Instant(nanos) => {
            let mut moment = time::OffsetDateTime::from_unix_timestamp_nanos(nanos).ok()?;
            if let Some(Zone::Offset(zone)) = created_at.zone() {
                let offset = time::UtcOffset::from_whole_seconds(zone.seconds_east()).ok()?;
                moment = moment.checked_to_offset(offset)?;
            }
            let zone = moment.offset().whole_seconds();
            let magnitude = zone.unsigned_abs();
            let sign = if zone < 0 { '-' } else { '+' };
            let zone = format!("{sign}{:02}:{:02}", magnitude / 3600, magnitude % 3600 / 60);
            (
                (moment.year(), u8::from(moment.month()), moment.day()),
                (
                    moment.hour(),
                    moment.minute(),
                    moment.second(),
                    moment.nanosecond(),
                ),
                zone,
            )
        }
    };
    let (year, month, day) = date;
    let (hour, minute, second, nanos) = clock;
    let fraction = if nanos == 0 {
        String::new()
    } else {
        format!(".{nanos:09}")
    };
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{fraction}{zone}"
    ))
}

fn basis_name(basis: ReferenceBasis) -> &'static str {
    match basis {
        ReferenceBasis::SaidAt => "said_at",
        ReferenceBasis::IngestedAt => "ingested_at",
    }
}

fn slot_name(slot: brain_core::nodes::StructuralSlot) -> &'static str {
    use brain_core::nodes::StructuralSlot::*;
    match slot {
        Subject => "subject",
        Object => "object",
        Recipient => "recipient",
        Participant => "participant",
        Content => "content",
        Origin => "origin",
        Destination => "destination",
        Qualifiers => "qualifiers",
        About => "about",
        Location => "location",
        Time => "time",
        Reason => "reason",
        Manner => "manner",
        Condition => "condition",
        Quantity => "quantity",
    }
}

fn prior_fact(
    input: &ComposeInput<'_>,
    candidate: &brain_core::nodes::assertion_derivation::AssertionCandidate,
) -> Value {
    use brain_core::nodes::assertion_derivation::{
        CandidateAttributionAgent, CandidateEntityRef, CandidateRole, CandidateSlot,
        CandidateSourceRole, CitationRef, ReferentKey,
    };
    use brain_core::nodes::{AttributionBasis, Modality, Polarity, PropertyValues, Recurrence};
    let parts = candidate.parts();
    let fields = |label: &str, slots: &[CandidateRole]| {
        slots
            .iter()
            .filter_map(|field| {
                let key = match field {
                    CandidateRole::Qualifier { label, .. } => label,
                    _ => slot_name(field.slot()),
                };
                let quote = field
                    .value()
                    .citation()
                    .and_then(|quote| input.verify_citation(quote).ok());
                let mut slot = match (field.value(), quote) {
                    (CandidateSlot::Literal { .. } | CandidateSlot::Quantity { .. }, Some(quote)) => {
                        json!({"quote": quote.text()})
                    }
                    (CandidateSlot::Literal { text, .. }, None) => json!({"value": text}),
                    (CandidateSlot::Entity(entity), Some(quote)) => match &entity.reference {
                        CandidateEntityRef::Described(described) => {
                            json!({"quote": quote.text(), "description": described.description()})
                        }
                        CandidateEntityRef::Open(open) => match open.key() {
                            Some(ReferentKey::Name { name, description }) => {
                                json!({"quote": quote.text(), "name": name, "description": description})
                            }
                            Some(ReferentKey::Description(description)) => {
                                json!({"quote": quote.text(), "description": description})
                            }
                            None => json!({"quote": quote.text()}),
                        },
                        CandidateEntityRef::Group(group) => {
                            json!({"quote": quote.text(), "ref": "speaker_group", "description": group.description()})
                        }
                        CandidateEntityRef::Finding(_)
                        | CandidateEntityRef::Source(_)
                        | CandidateEntityRef::Named(_) => match entity.resolved_name() {
                            Some(name) => json!({"quote": quote.text(), "name": name}),
                            None => return None,
                        },
                    },
                    (CandidateSlot::Quantity { value, .. }, None) => {
                        use brain_core::nodes::QuantityValue;
                        let parts = value.parts();
                        let amount = match &parts.value {
                            QuantityValue::Value(value) => value.to_string(),
                            QuantityValue::Range { low, high } => format!("{low}–{high}"),
                        };
                        json!({"value": format!("{amount} {} of {}", parts.unit.text, parts.property)})
                    }
                    _ => return None,
                };
                slot[label] = json!(key);
                Some(slot)
            })
            .collect::<Vec<_>>()
    };
    let time = parts.circumstances.iter().find_map(|field| {
        let CandidateSlot::Time(time) = field.value() else { return None };
        let time = time.value();
        let (precision, anchor) = time
            .explanation()
            .map_or(("unknown", None), |explanation| (explanation.precision, explanation.anchor));
        let rule = time.rule().map(ToString::to_string);
        Some(json!({"value": time.value(), "precision": precision, "anchor": anchor, "quote": time.text(), "rule": rule}))
    });
    let attribution_name =
        |step: &brain_core::nodes::assertion_derivation::CandidateAttribution| match &step.agent {
            CandidateAttributionAgent::Literal(name) => Some(name.to_string()),
            CandidateAttributionAgent::Entity(reference) => match reference {
                CandidateEntityRef::Finding(id) => input
                    .verify_citation(CitationRef::Finding(*id))
                    .ok()
                    .map(|citation| citation.text().to_owned()),
                CandidateEntityRef::Source(_)
                | CandidateEntityRef::Named(_)
                | CandidateEntityRef::Described(_)
                | CandidateEntityRef::Open(_)
                | CandidateEntityRef::Group(_) => None,
            },
            CandidateAttributionAgent::Source(role) => {
                let source = input.source()?;
                match role {
                    CandidateSourceRole::Creator => Some(source.creator()?.name().to_owned()),
                    CandidateSourceRole::Audience => {
                        let evidence = input.verify_citation(parts.span).ok()?.span();
                        Some(source.addressee(evidence)?.name().to_owned())
                    }
                    CandidateSourceRole::Organization => {
                        Some(source.utterance().organization()?.name().to_owned())
                    }
                    CandidateSourceRole::AudienceGroup => {
                        Some(source.utterance().audience_group()?.name().to_owned())
                    }
                    CandidateSourceRole::Source => {
                        let document = source.source()?;
                        document
                            .id
                            .as_deref()
                            .or(document.title.as_deref())
                            .map(str::to_owned)
                    }
                    CandidateSourceRole::SegmentCreator => {
                        let evidence = input
                            .verify_citation(step.span.unwrap_or(parts.span))
                            .ok()?
                            .span();
                        source.segments().iter().find_map(|segment| {
                            let span = segment.span();
                            (span.start() <= evidence.start() && evidence.end() <= span.end())
                                .then(|| segment.creator().map(|creator| creator.name().to_owned()))
                                .flatten()
                        })
                    }
                }
            }
        };
    let who = parts.attribution.first().and_then(attribution_name);
    let relays = parts
        .attribution
        .iter()
        .skip(1)
        .filter_map(attribution_name)
        .collect::<Vec<_>>();
    let relayed_by = match relays.as_slice() {
        [] => Value::Null,
        [relay] => json!(relay),
        _ => json!(relays),
    };
    let modality = match parts.modality {
        Modality::Actual => "actual",
        Modality::Possible => "possible",
        Modality::Expected => "expected",
        Modality::Intended => "intended",
        Modality::Scheduled => "scheduled",
        Modality::Recommended => "recommended",
        Modality::Desired => "desired",
        Modality::Required => "required",
        Modality::Permitted => "permitted",
        Modality::Counterfactual => "counterfactual",
        Modality::Asked => "asked",
    };
    json!({
        "id": format!("f{}", parts.id), "quote": parts.text,
        "predicate": parts.predicate.as_ref().map(|predicate| json!({
            "base_form": predicate.sense.base_form(), "definition": predicate.sense.definition(),
            "symmetric": predicate.sense.is_symmetric(),
        })),
        "roles": fields("role", &parts.roles),
        "circumstances": fields("kind", &parts.circumstances),
        "time": time,
        "polarity": match parts.polarity { Polarity::Positive => "positive", Polarity::Negative => "negative" },
        "modality": modality,
        "recurrence": match parts.recurrence { Recurrence::Single => "single", Recurrence::Recurring => "recurring" },
        "property": parts.property.as_ref().map(|property| json!({
            "name": property.name(),
            "values": match property.values() { PropertyValues::One => "one", PropertyValues::Many => "many" },
        })),
        "source": {"who": who, "relayed_by": relayed_by},
        "basis": if parts.attribution.first().is_some_and(|step| step.basis == AttributionBasis::Inferred) {
            "inferred"
        } else {
            "stated"
        },
    })
}

#[cfg(test)]
#[path = "response_shape_tests.rs"]
mod tests;
