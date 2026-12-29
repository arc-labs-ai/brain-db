//! The identifier floor: every identifier a memory writes is a mention of the
//! memory, whether or not a fact cites it.
//!
//! An identifier is one word mixing letters and digits ([`is_identifier`]:
//! "INC-2041", "SKU-88-XL", "UA917", "v2"). It designates one thing, so the
//! memory mentions that thing even where the composer gives it no role (a
//! header label "INC-2041: …", a code in a description it left unnamed).
//! Each such word no entity slot cites becomes a `referent` qualifier of the
//! fact whose quote holds it, else of the nearest fact: a mention that links
//! nothing. Its kind is the composer's listed kind for it, else `thing`.
//! Admission binds a mention only to an entity the space holds or a role of
//! the memory creates; a mention alone creates no entity unless its words are
//! a role's or a holder's words.
//!
//! A word is not an identifier when the memory's structure makes it a value:
//! - a number with a unit written onto it ("4K", "10am", "5mg", "3B"): digits
//!   first, letters after, no digit among the letters;
//! - a word inside a quantity or time the composer or the detector cites
//!   ("91%", "at 10:05");
//! - the name of a measured property: a word of a quantity's or property
//!   fact's property name ("SpO2" of `SpO2`), or a word a property or
//!   quantity fact quotes outside all of its fillers ("Patient's SpO2 was
//!   91%").

use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateRole, CandidateSlot, CitationRef, NamedMention,
};

use super::*;

/// Adds every identifier of the memory no entity slot cites as a `referent`
/// qualifier, as the module documentation describes, within `budget` roles.
pub fn identifiers(
    input: &ComposeInput<'_>,
    findings: &DetectedSpans,
    names: &[NamedMention],
    rows: &mut [ComposedCandidate],
    budget: usize,
) {
    let labels = input.schema().detection_labels();
    let text = input.memory_text();
    let Some(thing) = labels
        .groups()
        .iter()
        .filter(|group| group.kind == LabelGroupKind::Entity)
        .flat_map(|group| group.labels.iter())
        // protocol-token: label key of Brain's built-in Thing entity type
        .find(|label| label.key.rsplit(':').next() == Some("thing"))
        .map(|label| label.id)
    else {
        return;
    };
    let cited = Cited::of(labels, text, findings, rows);
    let mut seen: HashSet<String> = HashSet::new();
    let mut added = Vec::new();
    for word in words(text) {
        if added.len() >= budget {
            break;
        }
        if !is_identifier(word.text) || unit_shaped(word.text) {
            continue;
        }
        let key = sense(word.text);
        if cited.excludes(word.span, &key) || !seen.insert(key.clone()) {
            continue;
        }
        let Some(row) = host(text, findings, rows, word.span) else {
            continue;
        };
        let label = names
            .iter()
            .find(|name| {
                name.span
                    .slice(text)
                    .is_ok_and(|listed| sense(listed) == key)
            })
            .and_then(|name| name.label)
            .filter(|&label| labels.kind(label) == Some(LabelGroupKind::Entity))
            .unwrap_or(thing);
        added.push((row, word.span, label));
    }
    for (row, span, label) in added {
        let CandidateOutcome::Decoded(candidate) = &mut rows[row].outcome else {
            continue;
        };
        let mut parts = candidate.parts().clone();
        parts.roles.push(CandidateRole::Qualifier {
            label: super::ground::EMBEDDED_REFERENT.into(),
            value: CandidateSlot::Entity(CandidateEntity::new(
                CandidateEntityRef::Named(NamedMention {
                    span,
                    label: Some(label),
                }),
                super::ground::entity_type_of(labels, label),
                false,
            )),
        });
        let _ = candidate.replace_grounded_parts(parts);
    }
}

/// A number with a unit written onto it: digits first, then letters only.
fn unit_shaped(word: &str) -> bool {
    let rest = word.trim_start_matches(|ch: char| ch.is_numeric() || matches!(ch, '.' | ','));
    rest.len() < word.len() && !rest.is_empty() && rest.chars().all(char::is_alphabetic)
}

/// What the composed facts and the detector already account for.
struct Cited {
    /// Spans of entity slots: a word inside one is already a mention.
    entities: Vec<Span>,
    /// Spans of values (quantities, times, detected measurements and times)
    /// and of property wording outside every filler of a property fact.
    values: Vec<Span>,
    /// Normalised words of property names.
    properties: HashSet<String>,
    /// Normalised names the composer resolved entity slots to.
    named: HashSet<String>,
}

impl Cited {
    fn of(
        labels: &DetectionLabels,
        text: &str,
        findings: &DetectedSpans,
        rows: &[ComposedCandidate],
    ) -> Self {
        let labels_of = |span: Option<CitationRef>| {
            span.and_then(|citation| citation.verify(findings, text).ok())
                .map(VerifiedCitation::span)
        };
        let mut cited = Self {
            entities: Vec::new(),
            values: Vec::new(),
            properties: HashSet::new(),
            named: HashSet::new(),
        };
        for row in rows {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                continue;
            };
            let parts = candidate.parts();
            let mut fillers = Vec::new();
            let mut measured = parts.property.is_some();
            if let Some(property) = &parts.property {
                cited.add_property(property.name());
            }
            for field in candidate.fields() {
                let value = field.value();
                let span = labels_of(value.citation());
                if let Some(span) = span {
                    fillers.push(span);
                }
                match value {
                    CandidateSlot::Entity(entity) => {
                        if let Some(span) = span {
                            cited.entities.push(span);
                        }
                        if let Some(name) = entity.resolved_name() {
                            cited.named.insert(sense(name));
                        }
                    }
                    CandidateSlot::Quantity { value, .. } => {
                        measured = true;
                        cited.add_property(&value.parts().property);
                        cited.values.extend(span);
                        cited.values.extend(
                            value
                                .citations()
                                .filter_map(|citation| labels_of(Some(citation))),
                        );
                    }
                    CandidateSlot::Time(time) => {
                        cited.values.extend(labels_of(time.citation()));
                    }
                    _ => {}
                }
            }
            if measured {
                if let Ok(evidence) = parts.span.verify(findings, text) {
                    cited.values.extend(outside(evidence.span(), &fillers));
                }
            }
        }
        for hit in findings.as_slice() {
            if matches!(
                labels.kind(hit.label),
                Some(LabelGroupKind::Quantity | LabelGroupKind::TimeExpression)
            ) {
                cited.values.push(hit.span);
            }
        }
        cited
    }

    fn add_property(&mut self, name: &str) {
        self.properties.extend(
            name.split_whitespace()
                .map(sense)
                .filter(|word| !word.is_empty()),
        );
    }

    /// Whether the identifier `key` at `span` is already a mention or a value.
    fn excludes(&self, span: Span, key: &str) -> bool {
        let overlaps = |other: &Span| other.start() < span.end() && span.start() < other.end();
        self.entities.iter().any(overlaps)
            || self.values.iter().any(overlaps)
            || self.properties.contains(key)
            || self.named.contains(key)
    }
}

/// The parts of `evidence` no filler span covers.
fn outside(evidence: Span, fillers: &[Span]) -> Vec<Span> {
    let mut covered: Vec<Span> = fillers
        .iter()
        .copied()
        .filter(|span| span.start() < evidence.end() && evidence.start() < span.end())
        .collect();
    covered.sort_unstable_by_key(|span| (span.start(), span.end()));
    let mut gaps = Vec::new();
    let mut at = evidence.start();
    for span in covered {
        if span.start() > at {
            gaps.extend(Span::new(at, span.start()).ok());
        }
        at = at.max(span.end());
    }
    if at < evidence.end() {
        gaps.extend(Span::new(at, evidence.end()).ok());
    }
    gaps
}

/// The fact that hosts a mention at `span`: a stand-alone fact whose quote
/// holds it, else the stand-alone fact whose quote is nearest, else any fact.
fn host(
    text: &str,
    findings: &DetectedSpans,
    rows: &[ComposedCandidate],
    span: Span,
) -> Option<usize> {
    let distance = |quote: Span| {
        if contains(quote, span) {
            0
        } else if span.end() <= quote.start() {
            quote.start() - span.end() + 1
        } else {
            span.start().saturating_sub(quote.end()) + 1
        }
    };
    rows.iter()
        .enumerate()
        .filter_map(|(index, row)| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => {
                let quote = candidate.parts().span.verify(findings, text).ok()?.span();
                Some((candidate.parts().nested, distance(quote), index))
            }
            CandidateOutcome::Rejected(_) => None,
        })
        .min()
        .map(|(_, _, index)| index)
}
