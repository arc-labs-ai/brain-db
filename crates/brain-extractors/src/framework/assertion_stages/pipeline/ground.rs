use std::collections::HashMap;

use brain_core::nodes::assertion_derivation::{
    CandidateAttributionAgent, CandidateCitation, CandidateEntity, CandidateRole, CandidateSlot,
    CitationRef, RoleValueKind,
};
use brain_core::nodes::{AssertionEntityType, EntityTypeResolution, StructuralSlot};

use super::*;

pub fn bind(
    input: &ComposeInput<'_>,
    findings: &DetectedSpans,
    rows: &mut [ComposedCandidate],
    limit: usize,
) {
    let labels = input.schema().detection_labels();
    let text = input.memory_text();
    let mut by_name: HashMap<String, Vec<&DetectedSpan>> = HashMap::new();
    let typed_spans: HashSet<_> = findings
        .as_slice()
        .iter()
        .filter(|hit| {
            labels
                .get(hit.label)
                .is_some_and(|label| label.entity_type.is_some())
        })
        .map(|hit| (hit.span.start(), hit.span.end()))
        .collect();
    let referents: Vec<_> = findings
        .as_slice()
        .iter()
        .filter(|hit| labels.kind(hit.label) == Some(LabelGroupKind::Entity))
        .filter(|hit| {
            labels
                .get(hit.label)
                .is_some_and(|label| label.entity_type.is_some())
                || !typed_spans.contains(&(hit.span.start(), hit.span.end()))
        })
        .collect();
    for hit in &referents {
        if let Ok(surface) = hit.span.slice(text) {
            by_name.entry(sense(surface)).or_default().push(hit);
        }
    }
    let mut remaining = limit.saturating_sub(
        rows.iter()
            .filter_map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => Some(candidate.filler_count()),
                _ => None,
            })
            .sum::<usize>(),
    );
    for row in rows {
        let CandidateOutcome::Decoded(candidate) = &mut row.outcome else {
            continue;
        };
        let mut parts = candidate.parts().clone();
        let Ok(evidence) = parts.span.verify(findings, text) else {
            continue;
        };
        let mut used = HashSet::new();
        for step in &mut parts.attribution {
            let (CandidateAttributionAgent::Literal(agent), Some(CitationRef::Text(span))) =
                (&step.agent, step.span)
            else {
                continue;
            };
            let Some(hit) = inside(&referents, span)
                .filter(|hit| {
                    hit.span == span
                        && hit
                            .span
                            .slice(text)
                            .is_ok_and(|name| sense(name) == sense(agent))
                })
                .max_by(|left, right| left.score.total_cmp(&right.score))
            else {
                continue;
            };
            used.insert(hit.id);
            step.agent = CandidateAttributionAgent::Entity(CandidateEntityRef::Finding(hit.id));
        }
        let mut embedded = Vec::new();
        let entity = |hit: &DetectedSpan, alias: Option<&str>| {
            let proposed_type = labels.get(hit.label).and_then(|label| {
                AssertionEntityType::new(
                    label.key.clone(),
                    label.prompt.clone(),
                    label
                        .entity_type
                        .map_or(EntityTypeResolution::Open, EntityTypeResolution::Declared),
                )
                .ok()
            });
            let mut named =
                CandidateEntity::new(CandidateEntityRef::Finding(hit.id), proposed_type, false);
            if let Some(alias) = alias {
                let _ = named.record_resolved_name(alias);
            }
            CandidateSlot::Entity(named)
        };
        let declared = parts.predicate.as_ref().and_then(|predicate| {
            input.declared_predicate(predicate.sense.base_form(), predicate.sense.definition())
        });
        for field in parts.roles.iter_mut().chain(&mut parts.circumstances) {
            let slot = field.slot();
            let (name, value) = match field {
                CandidateRole::Slot { value, .. }
                    if matches!(
                        slot,
                        StructuralSlot::Subject
                            | StructuralSlot::Object
                            | StructuralSlot::Recipient
                            | StructuralSlot::Participant
                            | StructuralSlot::Origin
                            | StructuralSlot::Destination
                            | StructuralSlot::Location
                    ) =>
                {
                    (None, value)
                }
                CandidateRole::Qualifier { label, value } if label.as_ref() != "type" => {
                    (Some(&**label), value)
                }
                _ => continue,
            };
            let expected = |hit: &DetectedSpan| {
                let Some(kind) = labels.get(hit.label).and_then(|label| label.entity_type) else {
                    return false;
                };
                declared.is_some_and(|definition| {
                    definition.roles.iter().any(|role| {
                        name.map_or(role.structural_slot() == slot, |name| {
                            name == role.name.as_ref()
                        }) && role.value_kinds.contains(&RoleValueKind::Entity(kind))
                    })
                })
            };
            let role_type = |key: &str, prompt: &str| {
                let mut allowed = declared
                    .into_iter()
                    .flat_map(|definition| definition.roles.iter())
                    .filter(|role| {
                        name.map_or(role.structural_slot() == slot, |name| {
                            name == role.name.as_ref()
                        })
                    })
                    .flat_map(|role| role.value_kinds.iter())
                    .filter_map(|kind| match kind {
                        RoleValueKind::Entity(id) => Some(*id),
                        _ => None,
                    });
                let resolution = allowed
                    .next()
                    .filter(|first| allowed.all(|other| other == *first))
                    .map_or(EntityTypeResolution::Open, EntityTypeResolution::Declared);
                AssertionEntityType::new(key.into(), prompt.into(), resolution).ok()
            };
            let source_entity = |reference| {
                CandidateSlot::Entity(CandidateEntity::new(
                    CandidateEntityRef::Source(reference),
                    role_type("source agent", "agent identified in the memory envelope"),
                    false,
                ))
            };
            let rank = |hit: &DetectedSpan| {
                let declared = labels
                    .get(hit.label)
                    .is_some_and(|label| label.entity_type.is_some());
                (expected(hit), declared)
            };
            if let CandidateSlot::Entity(named) = value {
                let (CandidateEntityRef::Named(CitationRef::Text(quote)), Some(spelling)) =
                    (named.reference, named.resolved_name())
                else {
                    continue;
                };
                let matched: Vec<_> = inside(&referents, quote).collect();
                if let Some(hit) = spelling_hit(&matched, text, spelling, rank) {
                    used.insert(hit.id);
                    *value = entity(hit, None);
                } else if let Some(reference) = source_referent(input, evidence.span(), spelling) {
                    *value = source_entity(reference);
                } else {
                    named.proposed_type =
                        role_type("named referent", "referent the composer named")
                            .filter(|kind| kind.resolution() != EntityTypeResolution::Open);
                }
                for hit in matched {
                    if used.insert(hit.id) {
                        embedded.push(hit);
                    }
                }
                continue;
            }
            let CandidateSlot::Literal {
                text: literal,
                citation,
            } = value
            else {
                continue;
            };
            if *citation == CandidateCitation::Inferred {
                if let Some(reference) = source_referent(input, evidence.span(), literal) {
                    *value = source_entity(reference);
                    continue;
                }
            }
            let matched: Vec<_> = match citation {
                CandidateCitation::Quote(CitationRef::Text(span))
                | CandidateCitation::ResolvedQuote(CitationRef::Text(span)) => {
                    inside(&referents, *span).collect()
                }
                CandidateCitation::Inferred => {
                    let named = by_name
                        .get(&sense(literal))
                        .map(Vec::as_slice)
                        .unwrap_or_default();
                    let local: Vec<_> = named
                        .iter()
                        .copied()
                        .filter(|hit| contains(evidence.span(), hit.span))
                        .collect();
                    if !local.is_empty() {
                        local
                    } else {
                        named.to_vec()
                    }
                }
                _ => Vec::new(),
            };
            let cited_surface = match citation {
                CandidateCitation::ResolvedQuote(CitationRef::Text(span)) => span.slice(text).ok(),
                _ => None,
            };
            let witnessed = cited_surface.unwrap_or(literal);
            let exact = spelling_hit(&matched, text, witnessed, rank);
            if let Some(hit) = exact {
                used.insert(hit.id);
                let alias = (hit.span.slice(text).ok() != Some(literal.as_ref()))
                    .then_some(literal.as_ref());
                *value = entity(hit, alias);
            } else if let (Some(cited), CandidateCitation::ResolvedQuote(quote)) =
                (cited_surface, *citation)
            {
                *literal = cited.into();
                *citation = CandidateCitation::Quote(quote);
            }
            for hit in matched {
                if used.insert(hit.id) {
                    embedded.push(hit);
                }
            }
        }
        for hit in inside(&referents, evidence.span()) {
            if used.insert(hit.id) {
                embedded.push(hit);
            }
        }
        let added = embedded.len().min(remaining);
        parts.roles.extend(
            embedded
                .into_iter()
                .take(added)
                .map(|hit| CandidateRole::Qualifier {
                    label: "referent".into(),
                    value: entity(hit, None),
                }),
        );
        if candidate.replace_grounded_parts(parts).is_ok() {
            remaining -= added;
        }
    }
}

/// The finding among `matched` that spells `spelling`, preferring one the
/// role's declaration expects, then a declared label, then the higher score.
fn spelling_hit<'a>(
    matched: &[&'a DetectedSpan],
    text: &str,
    spelling: &str,
    rank: impl Fn(&DetectedSpan) -> (bool, bool),
) -> Option<&'a DetectedSpan> {
    matched
        .iter()
        .copied()
        .filter(|hit| {
            hit.span
                .slice(text)
                .is_ok_and(|name| sense(name) == sense(spelling))
        })
        .max_by(|left, right| {
            rank(left)
                .cmp(&rank(right))
                .then_with(|| left.score.total_cmp(&right.score))
        })
}

fn inside<'a>(
    referents: &'a [&'a DetectedSpan],
    span: Span,
) -> impl Iterator<Item = &'a DetectedSpan> + 'a {
    let start = referents.partition_point(|hit| hit.span.start() < span.start());
    referents[start..]
        .iter()
        .copied()
        .take_while(move |hit| hit.span.start() < span.end())
        .filter(move |hit| contains(span, hit.span))
}

fn source_referent(
    input: &ComposeInput<'_>,
    evidence: Span,
    value: &str,
) -> Option<brain_core::nodes::assertion_derivation::CandidateSourceRole> {
    use brain_core::nodes::assertion_derivation::CandidateSourceRole;

    let source = input.source()?;
    let name = sense(value);
    let matches = |identity: &brain_core::nodes::SourceIdentity| sense(identity.name()) == name;
    let role =
        if source.segments().iter().any(|segment| {
            contains(segment.span(), evidence) && segment.creator().is_some_and(matches)
        }) {
            CandidateSourceRole::SegmentCreator
        } else if source.creator().is_some_and(matches) {
            CandidateSourceRole::Creator
        } else if source
            .audience()
            .iter()
            .filter(|member| member.primary)
            .count()
            == 1
            && source
                .audience()
                .iter()
                .any(|member| member.primary && matches(&member.agent))
        {
            CandidateSourceRole::Audience
        } else {
            return None;
        };
    Some(role)
}
