use std::collections::HashMap;

use brain_core::nodes::assertion_derivation::{
    CandidateAttributionAgent, CandidateCitation, CandidateEntity, CandidateRole, CandidateSlot,
    CitationRef, DetectionLabelId, NamedMention, RoleValueKind,
};
use brain_core::nodes::{
    AssertionEntityType, EntityTypeResolution, RoleIdentity, StateProperty, StructuralSlot,
};

use super::*;

/// The qualifier label of a referent grounding found inside a fact's
/// evidence that no role of the fact holds.
// protocol-token: qualifier label of Brain's compose output schema
pub const EMBEDDED_REFERENT: &str = "referent";

/// One span that may name an entity: a detector finding, or a proper name the
/// compose call marked where no finding covers the same span.
#[derive(Clone)]
struct Referent {
    reference: CandidateEntityRef,
    span: Span,
    label: Option<DetectionLabelId>,
    score: f32,
}

/// The spans a compose call labelled as references to an agent of the
/// utterance, and their folded spellings. A detected span or listed name
/// inside one, or spelled the same as one in this memory, denotes that agent
/// and is never a referent of its own.
///
/// - Chat by Velk "I told you I won", both "I" labelled speaker and "you"
///   addressee → findings `I`, `you` and every other `I` are dropped.
pub struct Deixis<'a> {
    text: &'a str,
    spans: Vec<Span>,
    spellings: HashSet<String>,
}

impl<'a> Deixis<'a> {
    pub fn new(text: &'a str, spans: Vec<Span>) -> Self {
        let spellings = spans
            .iter()
            .filter_map(|span| span.slice(text).ok())
            .map(sense)
            .filter(|spelling| !spelling.is_empty())
            .collect();
        Self {
            text,
            spans,
            spellings,
        }
    }

    /// Whether `span` lies inside a labelled reference or spells one.
    pub fn covers(&self, span: Span) -> bool {
        self.spans.iter().any(|outer| contains(*outer, span))
            || span
                .slice(self.text)
                .is_ok_and(|surface| self.spellings.contains(&sense(surface)))
    }

    pub fn into_spans(self) -> Vec<Span> {
        self.spans
    }
}

/// Grounds role values and referents in detector findings and compose-marked
/// names. A value whose cited surface is a referent's name becomes that
/// referent's entity. A role the composer named becomes the referent inside
/// its quote that spells the name (keeping the composer's kind), else the
/// source identity of that name, else stays the named referent, and a
/// referent spanning exactly its quote as a part of that name ("Priya" named
/// Priya Raman) is that same referent. Every other
/// referent inside the fact's evidence is kept as a `referent` qualifier,
/// within the composed role budget `limit`; a detected span heading a quoted
/// description the composer left unnamed, holding no other referent ("The
/// deploy freeze", not "Aspirin plus metformin"), is kept without the
/// detector's kind, so identity weighs its name evidence
/// ([`super::identity`]). Every identifier no fact cites joins the memory's
/// mentions ([`super::floor`]). Every spelling of one referent then takes
/// that referent's canonical name and kind ([`super::identity`]).
pub fn bind(
    input: &ComposeInput<'_>,
    findings: &DetectedSpans,
    names: &[NamedMention],
    deictic: &Deixis<'_>,
    rows: &mut [ComposedCandidate],
    limit: usize,
) {
    let labels = input.schema().detection_labels();
    let text = input.memory_text();
    let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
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
    let mut referents: Vec<Referent> = findings
        .as_slice()
        .iter()
        .filter(|hit| labels.kind(hit.label) == Some(LabelGroupKind::Entity))
        .filter(|hit| !deictic.covers(hit.span))
        .filter(|hit| {
            labels
                .get(hit.label)
                .is_some_and(|label| label.entity_type.is_some())
                || !typed_spans.contains(&(hit.span.start(), hit.span.end()))
        })
        .map(|hit| Referent {
            reference: CandidateEntityRef::Finding(hit.id),
            span: hit.span,
            label: Some(hit.label),
            score: hit.score,
        })
        .collect();
    let detected: HashSet<_> = referents
        .iter()
        .map(|referent| (referent.span.start(), referent.span.end()))
        .collect();
    referents.extend(
        names
            .iter()
            .filter(|name| !detected.contains(&(name.span.start(), name.span.end())))
            .filter(|name| !deictic.covers(name.span))
            .filter(|name| {
                name.label
                    .is_none_or(|label| labels.kind(label) == Some(LabelGroupKind::Entity))
            })
            .map(|name| Referent {
                reference: CandidateEntityRef::Named(*name),
                span: name.span,
                label: name.label,
                score: 0.0,
            }),
    );
    referents.sort_by_key(|referent| (referent.span.start(), referent.span.end()));
    for (index, referent) in referents.iter().enumerate() {
        if let Ok(surface) = referent.span.slice(text) {
            by_name.entry(sense(surface)).or_default().push(index);
        }
    }
    let declared_label = |referent: &Referent| {
        referent
            .label
            .and_then(|label| labels.get(label))
            .is_some_and(|label| label.entity_type.is_some())
    };
    let mut remaining = limit.saturating_sub(
        rows.iter()
            .filter_map(|row| match &row.outcome {
                CandidateOutcome::Decoded(candidate) => Some(candidate.filler_count()),
                _ => None,
            })
            .sum::<usize>(),
    );
    for row in rows.iter_mut() {
        let CandidateOutcome::Decoded(candidate) = &mut row.outcome else {
            continue;
        };
        let mut parts = candidate.parts().clone();
        let Ok(evidence) = parts.span.verify(findings, text) else {
            continue;
        };
        // Words the composer declared to mean no individual.
        let generic: HashSet<Span> = candidate
            .labelled_references()
            .filter(|reference| {
                reference.agent.is_none() && reference.identity == RoleIdentity::Generic
            })
            .filter_map(|reference| reference.span)
            .collect();
        let mut used = HashSet::new();
        for step in &mut parts.attribution {
            let (CandidateAttributionAgent::Literal(agent), Some(CitationRef::Text(span))) =
                (&step.agent, step.span)
            else {
                continue;
            };
            let Some(index) = inside(&referents, span)
                .filter(|&index| {
                    let hit = &referents[index];
                    hit.span == span
                        && hit
                            .span
                            .slice(text)
                            .is_ok_and(|name| sense(name) == sense(agent))
                })
                .max_by(|&left, &right| referents[left].score.total_cmp(&referents[right].score))
            else {
                continue;
            };
            used.insert(index);
            step.agent = CandidateAttributionAgent::Entity(referents[index].reference.clone());
        }
        let mut embedded = Vec::new();
        let mut unnamed_heads = HashSet::new();
        // A detected span proposes no type: its label is a hint, never the
        // referent's kind. A name the composer listed proposes the kind it
        // listed.
        let entity = |referent: &Referent, alias: Option<&str>| {
            let proposed_type = matches!(referent.reference, CandidateEntityRef::Named(_))
                .then_some(referent.label)
                .flatten()
                .and_then(|label| labels.get(label))
                .and_then(|label| {
                    AssertionEntityType::new(
                        label.key.clone(),
                        label.prompt.clone(),
                        label
                            .entity_type
                            .map_or(EntityTypeResolution::Open, EntityTypeResolution::Declared),
                    )
                    .ok()
                });
            let mut named = CandidateEntity::new(referent.reference.clone(), proposed_type, false);
            if let Some(alias) = alias {
                let _ = named.record_resolved_name(alias);
            }
            CandidateSlot::Entity(named)
        };
        let mut property = parts.property.clone();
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
                // protocol-token: qualifier label of Brain's compose output schema
                CandidateRole::Qualifier { label, value } if label.as_ref() != "type" => {
                    (Some(&**label), value)
                }
                _ => continue,
            };
            let expected = |referent: &Referent| {
                let Some(kind) = referent
                    .label
                    .and_then(|label| labels.get(label))
                    .and_then(|label| label.entity_type)
                else {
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
            let spelling_hit = |matched: &[usize], spelling: &str| {
                matched
                    .iter()
                    .copied()
                    .filter(|&index| {
                        referents[index]
                            .span
                            .slice(text)
                            .is_ok_and(|name| sense(name) == sense(spelling))
                    })
                    .max_by(|&left, &right| {
                        let (left, right) = (&referents[left], &referents[right]);
                        expected(left)
                            .cmp(&expected(right))
                            .then_with(|| declared_label(left).cmp(&declared_label(right)))
                            .then_with(|| left.score.total_cmp(&right.score))
                    })
            };
            if let CandidateSlot::Entity(named) = value {
                // A described or open referent is identified by no detected
                // name: a finding spanning exactly its words, or heading them,
                // is its own words; any other finding inside them is a
                // referent of its own.
                let unnamed_words = match &named.reference {
                    CandidateEntityRef::Described(described) => Some(described.span()),
                    CandidateEntityRef::Open(open) => open.span(),
                    // The speaker's group is the speaker's reference to
                    // it: its words name no referent of their own.
                    CandidateEntityRef::Finding(_)
                    | CandidateEntityRef::Source(_)
                    | CandidateEntityRef::Named(_)
                    | CandidateEntityRef::Group(_) => None,
                };
                if let Some(quote) = unnamed_words {
                    for index in inside(&referents, quote).collect::<Vec<_>>() {
                        let span = referents[index].span;
                        if span == quote || heads(text, quote, span) {
                            used.insert(index);
                        } else if used.insert(index) {
                            embedded.push(index);
                        }
                    }
                    continue;
                }
                let (
                    &CandidateEntityRef::Named(NamedMention {
                        span: quote,
                        label: composer_kind,
                    }),
                    Some(spelling),
                ) = (&named.reference, named.resolved_name())
                else {
                    continue;
                };
                let matched: Vec<usize> = inside(&referents, quote).collect();
                let bound = spelling_hit(&matched, spelling)
                    .map(|index| (index, None))
                    .or_else(|| {
                        identified_by(&referents, text, quote, spelling)
                            .map(|index| (index, Some(spelling.to_owned())))
                    });
                if let Some((index, identifier)) = bound {
                    used.insert(index);
                    *value = entity(&referents[index], identifier.as_deref());
                    // The composer's kind for the referent travels with the
                    // detected span as its proposed type.
                    if let (Some(kind), CandidateSlot::Entity(grounded)) =
                        (composer_kind, &mut *value)
                    {
                        if let Some(kind) = entity_type_of(labels, kind) {
                            grounded.proposed_type = Some(kind);
                        }
                    }
                } else if let Some(reference) = source_referent(input, evidence.span(), spelling) {
                    *value = source_entity(reference);
                } else if let Some((index, described)) = (slot == StructuralSlot::Subject)
                    .then_some(property.as_ref())
                    .flatten()
                    .filter(|_| !named_in(names, text, spelling))
                    .and_then(|stated| {
                        let index = description_holder(&referents, text, quote, spelling)?;
                        Some((index, described_property(spelling, stated)?))
                    })
                {
                    used.insert(index);
                    *value = entity(&referents[index], None);
                    property = Some(described);
                } else {
                    // A detected or listed name spanning exactly the quoted
                    // words that is a part of the composer's name is the
                    // role's own referent, never another one.
                    used.extend(inside(&referents, quote).filter(|&index| {
                        referents[index].span == quote
                            && quote
                                .slice(text)
                                .is_ok_and(|part| spells_inside(&sense(spelling), &sense(part)))
                    }));
                    named.proposed_type =
                        role_type("named referent", "referent the composer named")
                            .filter(|kind| kind.resolution() != EntityTypeResolution::Open);
                }
                for index in matched {
                    if used.insert(index) {
                        embedded.push(index);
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
            let matched: Vec<usize> = match citation {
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
                        .filter(|&index| contains(evidence.span(), referents[index].span))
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
            // A literal declared generic stays a literal: a referent its
            // words spell is a referent of the fact beside it, never its
            // value.
            let declared_generic = match citation {
                CandidateCitation::Quote(CitationRef::Text(span))
                | CandidateCitation::ResolvedQuote(CitationRef::Text(span)) => {
                    generic.contains(span)
                }
                _ => false,
            };
            let exact = if declared_generic {
                None
            } else {
                spelling_hit(&matched, witnessed).or_else(|| match citation {
                    CandidateCitation::Quote(CitationRef::Text(span)) => {
                        identified_by(&referents, text, *span, literal)
                    }
                    _ => None,
                })
            };
            let head_quote = match citation {
                CandidateCitation::Quote(CitationRef::Text(quote))
                | CandidateCitation::ResolvedQuote(CitationRef::Text(quote))
                    if exact.is_none() =>
                {
                    Some(*quote)
                }
                _ => None,
            };
            if let Some(index) = exact {
                used.insert(index);
                let referent = &referents[index];
                let alias = (referent.span.slice(text).ok() != Some(literal.as_ref()))
                    .then_some(literal.as_ref());
                *value = entity(referent, alias);
            } else if let (Some(cited), CandidateCitation::ResolvedQuote(quote)) =
                (cited_surface, *citation)
            {
                *literal = cited.into();
                *citation = CandidateCitation::Quote(quote);
            }
            if let (Some(quote), [only]) = (head_quote, matched.as_slice()) {
                if heads(text, quote, referents[*only].span) {
                    unnamed_heads.insert(*only);
                }
            }
            for index in matched {
                if used.insert(index) {
                    embedded.push(index);
                }
            }
        }
        for index in inside(&referents, evidence.span()) {
            if used.insert(index) {
                embedded.push(index);
            }
        }
        let added = embedded.len().min(remaining);
        parts
            .roles
            .extend(embedded.into_iter().take(added).map(|index| {
                let value = if unnamed_heads.contains(&index) {
                    CandidateSlot::Entity(CandidateEntity::new(
                        CandidateEntityRef::Named(NamedMention {
                            span: referents[index].span,
                            label: None,
                        }),
                        None,
                        false,
                    ))
                } else {
                    entity(&referents[index], None)
                };
                CandidateRole::Qualifier {
                    label: EMBEDDED_REFERENT.into(),
                    value,
                }
            }));
        parts.property = property;
        if candidate.replace_grounded_parts(parts).is_ok() {
            remaining -= added;
        }
    }
    super::floor::identifiers(input, findings, names, rows, remaining);
    super::identity::unify(input, findings, names, rows);
}

/// Whether `span` is the last words of the longer `quote`: the head noun of a
/// description the quote cites ("deploy freeze" in "The deploy freeze").
fn heads(text: &str, quote: Span, span: Span) -> bool {
    let Ok(quoted) = quote.slice(text) else {
        return false;
    };
    let end = quote.start() as usize
        + quoted
            .trim_end_matches(|ch: char| !ch.is_alphanumeric())
            .len();
    span.end() as usize == end && span.start() > quote.start()
}

/// Whether the memory gives `spelling` as a proper name: a listed name spells
/// it, or [`super::identity::name_evidence`] marks it in the text.
fn named_in(names: &[NamedMention], text: &str, spelling: &str) -> bool {
    let wanted = sense(spelling);
    names.iter().any(|name| {
        name.span
            .slice(text)
            .is_ok_and(|listed| sense(listed) == wanted)
    }) || super::identity::name_evidence(text, spelling, false, std::iter::empty())
}

/// The one named referent a description's own quote holds besides the
/// description: the holder of a value the memory states of that description
/// ("Unit 2" in "the tenant in Unit 2", "Dataloop" in "our contract with
/// Dataloop"). The description's words occur in the quote outside that
/// referent, and the quote holds no other referent; a quote holding none or
/// several gives no holder.
fn description_holder(
    referents: &[Referent],
    text: &str,
    quote: Span,
    description: &str,
) -> Option<usize> {
    let description = sense(description);
    let mut outer = inside(referents, quote).filter(|&index| {
        let span = referents[index].span;
        span.slice(text)
            .is_ok_and(|name| sense(name) != description)
            && !inside(referents, quote).any(|other| {
                let around = referents[other].span;
                around != span && contains(around, span)
            })
    });
    let index = outer.next()?;
    if outer.any(|other| referents[other].span != referents[index].span) {
        return None;
    }
    let held = referents[index].span;
    let wanted: Vec<&str> = description.split(' ').collect();
    let quoted: Vec<String> = words(text)
        .filter(|word| contains(quote, word.span) && !overlaps(word.span, held))
        .map(|word| sense(word.text))
        .collect();
    quoted
        .windows(wanted.len())
        .any(|run| run.iter().map(String::as_str).eq(wanted.iter().copied()))
        .then_some(index)
}

fn overlaps(left: Span, right: Span) -> bool {
    left.start() < right.end() && right.start() < left.end()
}

/// The property a description's value is filed under once its holder is the
/// named referent the description belongs to: the description's words lead
/// the property name ("tenant notice period"), unless the name already holds
/// them. `None` when the longer name is not a property name.
fn described_property(description: &str, property: &StateProperty) -> Option<StateProperty> {
    let (description, name) = (sense(description), sense(property.name()));
    if name == description || spells_inside(&name, &description) {
        return Some(property.clone());
    }
    StateProperty::new(&format!("{description} {name}"), property.values()).ok()
}

/// The open entity type a referent label proposes.
pub fn entity_type_of(
    labels: &brain_core::nodes::assertion_derivation::DetectionLabels,
    label: DetectionLabelId,
) -> Option<AssertionEntityType> {
    let label = labels.get(label)?;
    AssertionEntityType::new(
        label.key.clone(),
        label.prompt.clone(),
        label
            .entity_type
            .map_or(EntityTypeResolution::Open, EntityTypeResolution::Declared),
    )
    .ok()
}

/// The one referent whose longer name spells, as whole words, the identifier
/// a role cites inside it, and that holds no other referent: the role names
/// that referent by its identifier ("Sensor T-12 … T-12", "Flight UA-917 …
/// UA-917", "Lot B12-7 … B12-7"). An identifier is a code mixing letters and
/// digits ([`is_identifier`]); a role whose words are anything else never
/// binds to a longer name around it, since words inside a name may name
/// another referent ("Leah" inside "Leah's bakery").
fn identified_by(referents: &[Referent], text: &str, cited: Span, words: &str) -> Option<usize> {
    if !is_identifier(words) {
        return None;
    }
    let words = sense(words);
    let mut around = (0..referents.len()).filter(|&index| {
        let outer = referents[index].span;
        outer != cited
            && contains(outer, cited)
            && outer
                .slice(text)
                .is_ok_and(|name| spells_inside(&sense(name), &words))
            && inside(referents, outer)
                .all(|other| other == index || contains(cited, referents[other].span))
    });
    let found = around.next()?;
    around.next().is_none().then_some(found)
}

/// Indices of the referents wholly inside `span`; `referents` is sorted by span.
fn inside(referents: &[Referent], span: Span) -> impl Iterator<Item = usize> + '_ {
    let start = referents.partition_point(|hit| hit.span.start() < span.start());
    (start..referents.len())
        .take_while(move |&index| referents[index].span.start() < span.end())
        .filter(move |&index| contains(span, referents[index].span))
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
