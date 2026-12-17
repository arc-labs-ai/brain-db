//! One referent, one identity within a memory.
//!
//! Every spelling a memory gives a referent — a detector finding, a proper
//! name the composer listed, a name the composer gave a role's quoted words —
//! is gathered into one group per referent, and every entity slot of the
//! group is given the group's canonical name and kind:
//!
//! - **Classifier words.** When the composer names a role's referent with
//!   words that lie inside a longer detected or listed name in the role's
//!   quote, and that longer name holds no other referent, the longer name is
//!   the same referent written with a classifier ("Sensor T-12" and "T-12",
//!   "Dr. Imani" and "Imani", "Defendant Northwind Holdings" and "Northwind
//!   Holdings"). Only referents inside the role's quote are candidates.
//! - **Naming facts.** A fact stating a property of its subject whose object
//!   the composer resolves to that same referent gives the referent the
//!   object's quoted words as a name ("Leah's bakery is called Rise and
//!   Crumb").
//! - **Canonical name.** The composer's own names that the text spells as a
//!   proper name outrank other proper names (detector spans, names given by
//!   a naming fact), which outrank descriptions the composer named a role by
//!   ("bakery"); among equals the first use in the text wins.
//! - **Kind.** The kind the composer lists for a proper name of the referent
//!   outranks the kind it gives a role's name, which outranks detector labels,
//!   since the composer classifies the referent against the whole memory;
//!   otherwise the highest-scoring detector label of any of the referent's
//!   spellings gives it.
//! - **Evidence.** A referent with no kind — no listed name, no kind beside
//!   the role's name, no detector span — is a description the text does not
//!   mark as an individual (an event, a change, an abstract noun), and
//!   admission keeps it as cited words.
//! - **Name evidence.** A referent known only by descriptions — every role
//!   naming it cites more words than the name ("the contract" named
//!   `contract`) and no listed name or detector span spells it — carries no
//!   kind unless the memory gives its name evidence ([`name_evidence`]): it
//!   then binds an entity the space already holds by that name, and creates
//!   none. A bare referent ("amlodipine" named `amlodipine`), a listed proper
//!   name and a detected name are unchanged.
//!
//! A slot is rewritten only when its referent has several spellings or its
//! own label differs from the referent's kind; the slot keeps its cited span,
//! so each spelling stays a mention of the one entity.

use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateRole, DetectionLabelId, DetectionLabels, NamedMention,
};
use brain_core::nodes::{AssertionEntityType, EntityTypeResolution, StructuralSlot};

use super::*;

/// How strongly the text establishes a spelling as the referent's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Standing {
    /// Words the composer named a role by that the text never marks as a name.
    Description,
    /// A detector span, or the name a naming fact gives its subject.
    Proper,
    /// A proper name the composer gives: listed in names, or the name part of
    /// a longer detected name.
    Named,
}

struct Spelling {
    text: Box<str>,
    first: u32,
    standing: Standing,
    /// The composer's listed kind, at its earliest listing.
    listed: Option<(u32, DetectionLabelId)>,
    /// The kind the composer gave a role it named by this spelling, at its
    /// earliest use.
    described: Option<(u32, DetectionLabelId)>,
    /// The highest-scoring detector label on this spelling.
    detected: Option<(f32, DetectionLabelId)>,
}

/// Spellings keyed by their normalised sense, joined into referents.
#[derive(Default)]
struct Spellings {
    index: HashMap<String, usize>,
    rows: Vec<Spelling>,
    parent: Vec<usize>,
}

impl Spellings {
    fn offer(&mut self, text: &str, first: u32, standing: Standing) -> usize {
        let key = sense(text);
        if let Some(&index) = self.index.get(&key) {
            let row = &mut self.rows[index];
            if first < row.first {
                row.first = first;
                row.text = text.into();
            }
            row.standing = row.standing.max(standing);
            return index;
        }
        let index = self.rows.len();
        self.index.insert(key, index);
        self.rows.push(Spelling {
            text: text.into(),
            first,
            standing,
            listed: None,
            described: None,
            detected: None,
        });
        self.parent.push(index);
        index
    }

    fn root(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            self.parent[index] = self.parent[self.parent[index]];
            index = self.parent[index];
        }
        index
    }

    fn join(&mut self, left: usize, right: usize) {
        let (left, right) = (self.root(left), self.root(right));
        if left != right {
            self.parent[left.max(right)] = left.min(right);
        }
    }
}

/// One referent of the memory: its canonical spelling, kind and size.
struct Referent {
    canonical: usize,
    label: Option<DetectionLabelId>,
    spellings: usize,
    /// Whether the memory gives the referent the evidence a new entity
    /// needs; a referent without it keeps no kind.
    evidenced: bool,
}

/// One entity slot of a decoded fact.
struct Occurrence {
    row: usize,
    field: usize,
    slot: StructuralSlot,
    spelling: usize,
    span: Span,
    label: Option<DetectionLabelId>,
    /// The composer's name for a role's quoted words, when it named them.
    named: Option<Box<str>>,
}

/// Gives every entity slot of `rows` the canonical name and kind of the
/// referent it denotes, as the module documentation describes.
pub fn unify(
    input: &ComposeInput<'_>,
    findings: &DetectedSpans,
    names: &[NamedMention],
    rows: &mut [ComposedCandidate],
) {
    let labels = input.schema().detection_labels();
    let text = input.memory_text();
    let mut spellings = Spellings::default();
    let mut referents: Vec<(Span, usize)> = Vec::new();
    for hit in findings.as_slice() {
        if labels.kind(hit.label) != Some(LabelGroupKind::Entity) {
            continue;
        }
        let Ok(surface) = hit.span.slice(text) else {
            continue;
        };
        let index = spellings.offer(surface, hit.span.start(), Standing::Proper);
        let detected = &mut spellings.rows[index].detected;
        if detected.is_none_or(|(score, _)| hit.score > score) {
            *detected = Some((hit.score, hit.label));
        }
        referents.push((hit.span, index));
    }
    for name in names {
        if name
            .label
            .is_some_and(|label| labels.kind(label) != Some(LabelGroupKind::Entity))
        {
            continue;
        }
        let Ok(surface) = name.span.slice(text) else {
            continue;
        };
        let index = spellings.offer(surface, name.span.start(), Standing::Named);
        if let Some(label) = name.label {
            let listed = &mut spellings.rows[index].listed;
            if listed.is_none_or(|(start, _)| name.span.start() < start) {
                *listed = Some((name.span.start(), label));
            }
        }
        referents.push((name.span, index));
    }
    referents.sort_by_key(|(span, _)| (span.start(), span.end()));

    let occurrences = occurrences(labels, text, findings, rows, &mut spellings);
    for occurrence in &occurrences {
        if let Some(name) = &occurrence.named {
            classifier_names(text, &referents, occurrence, name, &mut spellings);
        }
        identifier_names(text, &referents, occurrence, &mut spellings);
    }
    naming_facts(text, &referents, rows, &occurrences, &mut spellings);

    let mut referent_of = referents_of(&mut spellings);
    weigh_evidence(labels, text, &occurrences, &mut spellings, &mut referent_of);
    rewrite(labels, rows, &occurrences, &spellings, &referent_of);
}

/// Marks each referent known only by descriptions that has no name evidence.
/// A description is a role the composer named with more words than the name
/// (`quote ≠ name`), or a detected head of a description the composer left
/// unnamed (an occurrence grounding gave no kind and no name). A referent
/// with a listed name, a naming fact, a role citing a detected span, or a
/// role whose quote is its name is not one.
fn weigh_evidence(
    labels: &DetectionLabels,
    text: &str,
    occurrences: &[Occurrence],
    spellings: &mut Spellings,
    referent_of: &mut [Referent],
) {
    let count = spellings.rows.len();
    let roots: Vec<usize> = (0..count).map(|index| spellings.root(index)).collect();
    let mut bare = vec![false; count];
    let mut composed = vec![false; count];
    for (index, row) in spellings.rows.iter().enumerate() {
        if row.standing == Standing::Named
            || (row.standing == Standing::Proper && row.detected.is_none())
        {
            bare[roots[index]] = true;
        }
    }
    for occurrence in occurrences {
        let root = roots[occurrence.spelling];
        match occurrence.named.as_deref() {
            Some(name) => {
                let quoted = occurrence.span.slice(text).ok().map(sense);
                if quoted.as_deref() == Some(sense(name).as_str()) {
                    bare[root] = true;
                } else {
                    composed[root] = true;
                }
            }
            None if occurrence.label.is_some() => bare[root] = true,
            None => {}
        }
    }
    for index in 0..count {
        let root = roots[index];
        if bare[root] {
            continue;
        }
        let referent = &referent_of[index];
        let name = &spellings.rows[referent.canonical].text;
        let person = referent
            .label
            .and_then(|label| labels.get(label))
            .is_some_and(|label| label.key.rsplit(':').next() == Some("person"));
        let others = (0..count)
            .filter(|&other| roots[other] != root)
            .map(|other| &*spellings.rows[other].text);
        if !name_evidence(text, name, person, composed[root], others) {
            referent_of[index].evidenced = false;
        }
    }
}

/// Whether the memory marks `name` as one individual's name rather than a
/// common noun: the referent is a person; a word of the name holds a digit
/// ("dock 7", "build 4.12.7", "INC-2041"); a word of the name is written in
/// the memory, away from a sentence start, with an uppercase letter beside
/// lowercase ones or as a single capital ("Warehouse C", "Rise and Crumb"),
/// where an all-capital acronym ("MRI") marks nothing; the name holds
/// another referent's name ("payments-api connection pool"); or, for a name
/// the composer gave (`composed`), the name is a noun phrase of two or more
/// words ("weekly ops review"). A detector's span is no composed name: its
/// extent is the detector's, not a phrase the composer chose.
pub fn name_evidence<'a>(
    text: &str,
    name: &str,
    person: bool,
    composed: bool,
    mut others: impl Iterator<Item = &'a str>,
) -> bool {
    let words: Vec<&str> = name.split_whitespace().collect();
    person
        || (composed && words.len() >= 2)
        || name.chars().any(char::is_numeric)
        || words.iter().any(|word| marked_in(text, word))
        || others.any(|other| {
            let other = sense(other);
            !other.is_empty() && spells_inside(&sense(name), &other)
        })
}

/// Whether `word` occurs in `text`, away from a sentence start, written with
/// an uppercase letter beside a lowercase one or as a single capital letter.
fn marked_in(text: &str, word: &str) -> bool {
    let wanted = sense(word.trim_matches(|ch: char| !ch.is_alphanumeric()));
    !wanted.is_empty()
        && words(text).any(|word| {
            let upper = word.text.chars().filter(|ch| ch.is_uppercase()).count();
            let lower = word.text.chars().filter(|ch| ch.is_lowercase()).count();
            let letters = word.text.chars().filter(|ch| ch.is_alphabetic()).count();
            !word.sentence_start
                && sense(word.text) == wanted
                && upper > 0
                && (lower > 0 || letters == 1)
        })
}

fn occurrences(
    labels: &DetectionLabels,
    text: &str,
    findings: &DetectedSpans,
    rows: &[ComposedCandidate],
    spellings: &mut Spellings,
) -> Vec<Occurrence> {
    let mut occurrences = Vec::new();
    for (row, candidate) in rows.iter().enumerate() {
        let CandidateOutcome::Decoded(candidate) = &candidate.outcome else {
            continue;
        };
        for (field, role) in candidate.fields().enumerate() {
            let CandidateSlot::Entity(entity) = role.value() else {
                continue;
            };
            let (span, label, named, described) = match entity.reference {
                CandidateEntityRef::Finding(id) => {
                    let Some(hit) = findings.get(id) else {
                        continue;
                    };
                    let described = entity
                        .proposed_type
                        .as_ref()
                        .and_then(|kind| referent_label_keyed(labels, kind.base_form()))
                        .filter(|&kind| kind != hit.label);
                    (hit.span, Some(hit.label), None, described)
                }
                CandidateEntityRef::Named(mention) => {
                    let named = entity.resolved_name();
                    let described = mention.label;
                    (mention.span, mention.label, named, described)
                }
                CandidateEntityRef::Source(_) => continue,
            };
            let spelling = match named {
                Some(name) => spellings.offer(name, span.start(), Standing::Description),
                None => {
                    let Ok(surface) = span.slice(text) else {
                        continue;
                    };
                    spellings.offer(surface, span.start(), Standing::Proper)
                }
            };
            if let Some(kind) = described {
                let row = &mut spellings.rows[spelling];
                if row.described.is_none_or(|(start, _)| span.start() < start) {
                    row.described = Some((span.start(), kind));
                }
            }
            occurrences.push(Occurrence {
                row,
                field,
                slot: role.slot(),
                spelling,
                span,
                label,
                named: named.map(Into::into),
            });
        }
    }
    occurrences
}

/// Joins a role's composer name with each longer name inside the role's
/// quote that spells it as its last or inner words and holds no other
/// referent: the extra words classify the name.
fn classifier_names(
    text: &str,
    referents: &[(Span, usize)],
    occurrence: &Occurrence,
    name: &str,
    spellings: &mut Spellings,
) {
    let name = sense(name);
    for (span, spelling) in inside(referents, occurrence.span) {
        if spellings.root(spelling) == spellings.root(occurrence.spelling) {
            continue;
        }
        let Ok(surface) = span.slice(text) else {
            continue;
        };
        if !spells_inside(&sense(surface), &name) {
            continue;
        }
        let (outer, inner) = (
            spellings.root(spelling),
            spellings.root(occurrence.spelling),
        );
        let holds_another = inside(referents, span).iter().any(|&(_, other)| {
            let other = spellings.root(other);
            other != outer && other != inner
        });
        if holds_another {
            continue;
        }
        spellings.join(spelling, occurrence.spelling);
        let row = &mut spellings.rows[occurrence.spelling];
        row.standing = row.standing.max(Standing::Named);
    }
}

/// Joins a slot that cites an identifier inside a longer name with that name
/// when the name spells the identifier as whole words and holds no other
/// referent ("Sensor T-12" and the "T-12" inside it): an identifier
/// designates one thing, so the longer name is that thing with a classifier.
fn identifier_names(
    text: &str,
    referents: &[(Span, usize)],
    occurrence: &Occurrence,
    spellings: &mut Spellings,
) {
    let Ok(cited) = occurrence.span.slice(text) else {
        return;
    };
    if !is_identifier(cited) {
        return;
    }
    let cited = sense(cited);
    let mut around = referents.iter().filter(|&&(span, _)| {
        span != occurrence.span
            && contains(span, occurrence.span)
            && span
                .slice(text)
                .is_ok_and(|name| spells_inside(&sense(name), &cited))
            && inside(referents, span)
                .iter()
                .all(|&(hit, _)| hit == span || contains(occurrence.span, hit))
    });
    let (Some(&(_, outer)), None) = (around.next(), around.next()) else {
        return;
    };
    spellings.join(outer, occurrence.spelling);
}

/// A fact stating a property of its subject whose object is the same
/// referent gives that referent the object's quoted words as a name, unless
/// those words hold another referent.
fn naming_facts(
    text: &str,
    referents: &[(Span, usize)],
    rows: &[ComposedCandidate],
    occurrences: &[Occurrence],
    spellings: &mut Spellings,
) {
    for (row, candidate) in rows.iter().enumerate() {
        let CandidateOutcome::Decoded(candidate) = &candidate.outcome else {
            continue;
        };
        if candidate.parts().property.is_none() {
            continue;
        }
        let in_row = || {
            occurrences
                .iter()
                .filter(move |occurrence| occurrence.row == row)
        };
        for subject in in_row().filter(|occurrence| occurrence.slot == StructuralSlot::Subject) {
            for object in in_row().filter(|occurrence| occurrence.slot == StructuralSlot::Object) {
                let referent = spellings.root(subject.spelling);
                if spellings.root(object.spelling) != referent {
                    continue;
                }
                let Ok(cited) = object.span.slice(text) else {
                    continue;
                };
                let holds_another = inside(referents, object.span)
                    .iter()
                    .any(|&(hit, other)| hit != object.span && spellings.root(other) != referent);
                if holds_another || cited.trim().is_empty() {
                    continue;
                }
                let given = spellings.offer(cited, object.span.start(), Standing::Proper);
                spellings.join(given, referent);
            }
        }
    }
}

/// Each spelling's referent, indexed by spelling, in one pass over the
/// spellings: the best-ranked spelling names it, the earliest listed kind or
/// else the highest-scoring detected label gives its kind.
fn referents_of(spellings: &mut Spellings) -> Vec<Referent> {
    struct Gathered {
        canonical: usize,
        spellings: usize,
        listed: Option<(u32, DetectionLabelId)>,
        described: Option<(u32, DetectionLabelId)>,
        detected: Option<(f32, DetectionLabelId)>,
    }
    let count = spellings.rows.len();
    let roots: Vec<usize> = (0..count).map(|index| spellings.root(index)).collect();
    let rank = |index: usize| {
        let row = &spellings.rows[index];
        (std::cmp::Reverse(row.standing), row.first, index)
    };
    let mut gathered: Vec<Option<Gathered>> = (0..count).map(|_| None).collect();
    for (index, &root) in roots.iter().enumerate() {
        let row = &spellings.rows[index];
        let group = gathered[root].get_or_insert(Gathered {
            canonical: index,
            spellings: 0,
            listed: None,
            described: None,
            detected: None,
        });
        group.spellings += 1;
        if rank(index) < rank(group.canonical) {
            group.canonical = index;
        }
        if let Some(listed) = row.listed {
            if group.listed.is_none_or(|(start, _)| listed.0 < start) {
                group.listed = Some(listed);
            }
        }
        if let Some(described) = row.described {
            if group.described.is_none_or(|(start, _)| described.0 < start) {
                group.described = Some(described);
            }
        }
        if let Some(detected) = row.detected {
            if group.detected.is_none_or(|(score, _)| detected.0 > score) {
                group.detected = Some(detected);
            }
        }
    }
    roots
        .iter()
        .map(|&root| {
            let group = gathered[root]
                .as_ref()
                .expect("every root gathers its group");
            Referent {
                evidenced: true,
                canonical: group.canonical,
                label: group
                    .listed
                    .or(group.described)
                    .map(|(_, label)| label)
                    .or(group.detected.map(|(_, label)| label)),
                spellings: group.spellings,
            }
        })
        .collect()
}

fn rewrite(
    labels: &DetectionLabels,
    rows: &mut [ComposedCandidate],
    occurrences: &[Occurrence],
    spellings: &Spellings,
    referent_of: &[Referent],
) {
    let mut start = 0;
    while start < occurrences.len() {
        let row = occurrences[start].row;
        let end = start
            + occurrences[start..]
                .iter()
                .take_while(|occurrence| occurrence.row == row)
                .count();
        let in_row = &occurrences[start..end];
        start = end;
        let changes: Vec<(usize, &Referent, Span)> = in_row
            .iter()
            .filter_map(|occurrence| {
                let referent = &referent_of[occurrence.spelling];
                (referent.spellings > 1
                    || !referent.evidenced
                    || referent.label != occurrence.label)
                    .then_some((occurrence.field, referent, occurrence.span))
            })
            .collect();
        if changes.is_empty() {
            continue;
        }
        let CandidateOutcome::Decoded(candidate) = &mut rows[row].outcome else {
            continue;
        };
        let mut parts = candidate.parts().clone();
        let fields = parts.roles.iter_mut().chain(parts.circumstances.iter_mut());
        for (field, role) in fields.enumerate() {
            let Some(&(_, referent, span)) = changes.iter().find(|change| change.0 == field) else {
                continue;
            };
            let value = match role {
                CandidateRole::Slot { value, .. }
                | CandidateRole::Content { value, .. }
                | CandidateRole::Reason { value, .. }
                | CandidateRole::Qualifier { value, .. } => value,
            };
            let CandidateSlot::Entity(entity) = value else {
                continue;
            };
            let label = referent.label.filter(|_| referent.evidenced);
            let proposed_type = label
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
                })
                .or_else(|| {
                    entity.proposed_type.clone().filter(|kind| {
                        referent.evidenced || kind.resolution() != EntityTypeResolution::Open
                    })
                });
            let mut unified = CandidateEntity::new(
                CandidateEntityRef::Named(NamedMention { span, label }),
                proposed_type,
                false,
            );
            if unified
                .record_resolved_name(&spellings.rows[referent.canonical].text)
                .is_ok()
            {
                *entity = unified;
            }
        }
        let _ = candidate.replace_grounded_parts(parts);
    }
}

/// The referent label whose key, without its schema namespace, is `key`.
fn referent_label_keyed(labels: &DetectionLabels, key: &str) -> Option<DetectionLabelId> {
    let key = key.rsplit(':').next().unwrap_or(key);
    labels
        .groups()
        .iter()
        .filter(|group| group.kind == LabelGroupKind::Entity)
        .flat_map(|group| group.labels.iter())
        .find(|label| label.key.rsplit(':').next() == Some(key))
        .map(|label| label.id)
}

/// The referents wholly inside `span`; `referents` is sorted by span.
fn inside(referents: &[(Span, usize)], span: Span) -> Vec<(Span, usize)> {
    let from = referents.partition_point(|(hit, _)| hit.start() < span.start());
    referents[from..]
        .iter()
        .take_while(|(hit, _)| hit.start() < span.end())
        .filter(|(hit, _)| contains(span, *hit))
        .copied()
        .collect()
}

#[cfg(test)]
mod tests;
