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
//! - **Other names.** A role the composer names with words of a detected or
//!   listed name that spans exactly the role's quote gives the referent
//!   that name as another spelling: a nickname ("Robert Mensah, whom
//!   everyone calls Bobby": the quote "Bobby" named Robert Mensah) or a part
//!   of the name ("Priya and Tomasz have a call": the quote "Priya" named
//!   Priya Raman). Every occurrence of that spelling in the memory is then
//!   the referent, unless roles name the spelling as two referents ("Maria"
//!   named Maria Chen in one fact and Maria Lopez in another): such a
//!   spelling joins neither, and each role keeps the referent it names.
//! - **Naming facts.** A fact stating a property of its subject whose object
//!   the composer resolves to that same referent gives the referent the
//!   object's quoted words as a name ("Leah's bakery is called Rise and
//!   Crumb").
//! - **Canonical name.** The name the composer gives a role quoting a part
//!   of it as a detected or listed name is the referent's fuller name and
//!   outranks every other spelling ("Priya Raman" over the quoted "Priya"). The
//!   composer's own names that the text spells as a proper name outrank
//!   other proper names (detector spans, names given by a naming fact),
//!   which outrank descriptions the composer named a role by ("bakery");
//!   among equals the first use in the text wins.
//! - **A person and a non-person spelled alike.** A spelling the memory
//!   cites both as a person and as another kind is two referents ("Georgia
//!   moved to Georgia": a person and a place). A cited span takes the kind
//!   the composer gave the role quoting it, else the one kind every
//!   detector label on the span agrees on; the spelling splits when its
//!   spans hold a person and a non-person and the composer gave at least
//!   one of those kinds. Each split span joins the referent of its side; a
//!   span of the spelling with no kind of its own takes the one kind the
//!   composer listed for the name, else stays a referent of its own. Kinds
//!   other than person never split a spelling: an organization and its
//!   premises, a device and its maker are labelled either way.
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
//!   kind unless the memory gives its name evidence ([`name_evidence`]) or
//!   refers back to it: a role quoting other words ("both") names it by a
//!   name the memory or an earlier turn of its session spells ("turtles").
//!   Without either it binds an entity the space already holds by that
//!   name, and creates none. A bare referent ("amlodipine" named
//!   `amlodipine`), a listed proper name and a detected name are unchanged.
//! - **Reference words.** A spelling of the memory language's closed class
//!   of reference words — a pronoun, a demonstrative or locative pro-form, a
//!   determiner alone, a generic kinship noun ("he", "them", "here", "my
//!   brother") — is never a name: a detector span or listed name spelled so
//!   is no referent, and a role the composer names by one keeps its cited
//!   words instead of an entity.
//! - **Class mentions.** A name no word of which the memory or an earlier
//!   turn writes as a proper name, with no digit, is a common noun. A common
//!   noun the composer classes by its own noun ("allergic to pets" of class
//!   pet, "what game were you playing" of class game) names the class, not
//!   an individual, and its roles keep their cited words — unless the memory
//!   singles one out: a definite determiner, demonstrative or possessive
//!   opens its quote ("the turtles", "my pets"), the composer marks whose it
//!   is, the fact states its subject holds it ("I have two turtles"), or a
//!   role refers back to it by other words ("a plan … pitched it").
//! - **Short forms.** A one-word person name that begins exactly one word of
//!   the name of exactly one individual the source declares or an earlier
//!   turn's speaker names ("Jo" to Joanna) is that individual, unless the
//!   memory spells that individual's name as another referent, the short form
//!   is itself a declared individual's name, or several individuals' names
//!   begin with it.
//! - **Persons.** A person kind, whoever gave it, stands only for a name the
//!   writing grounds as a person's (a proper name written as one, a declared
//!   source agent, an earlier turn's speaker) or for a definite description
//!   of one individual ("the tenant"). A sentence-initial pronoun the text
//!   also writes in lowercase ("They … they") and a group noun ("friends",
//!   "people") carry no kind, though a composer or a detector labels them
//!   persons.
//!
//! A slot is rewritten only when its referent has several spellings or its
//! own label differs from the referent's kind; the slot keeps its cited span,
//! so each spelling stays a mention of the one entity.

use std::collections::hash_map::Entry;

use brain_core::nodes::EntityKind;

use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateEntity, CandidateRole, CitationRef, DetectionLabelId,
    DetectionLabels, NamedMention,
};
use brain_core::nodes::{AssertionEntityType, EntityTypeResolution, StructuralSlot};

use brain_index::tantivy_shard::{noun_stems, ReferenceWords};

use super::ground::EMBEDDED_REFERENT;
use super::*;

/// The closed-class reference words of the memory's language: the source's
/// declared language, else the process's lexical language.
pub fn reference_words(input: &ComposeInput<'_>) -> Option<&'static ReferenceWords> {
    match input.source().and_then(SourceContext::lang) {
        Some(language) => ReferenceWords::for_language(language),
        None => ReferenceWords::active(),
    }
}

/// Whether `surface` is, as a whole, a reference word of the memory language.
fn refers(words: Option<&ReferenceWords>, surface: &str) -> bool {
    words.is_some_and(|words| words.is_reference(surface))
}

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
    /// The name the composer gives a role whose quoted words are a detected
    /// or listed name written as a part of it.
    Given,
}

struct Spelling {
    text: Box<str>,
    first: u32,
    standing: Standing,
    /// The kind of the cited spans of a spelling split into a person and a
    /// non-person; it outranks every other kind evidence.
    split: Option<DetectionLabelId>,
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
    /// The row of `text`, on the side of `split` when the spelling is split
    /// into a person and a non-person.
    fn offer(
        &mut self,
        text: &str,
        first: u32,
        standing: Standing,
        split: Option<SplitKind>,
    ) -> usize {
        let key = match split {
            Some(kind) => format!("{}\u{1f}{}", sense(text), u8::from(kind.person)),
            None => sense(text),
        };
        let split = split.map(|kind| kind.label);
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
            split,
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
    /// A referent grounding found inside the fact's evidence that no role of
    /// the fact holds.
    embedded: bool,
    /// The class the composer gives the role quoting the referent, or the
    /// role whose quote holds it.
    class: Option<Box<str>>,
    /// Whether the memory singles the referent out: the composer marks whose
    /// it is, the fact states its subject holds it, or the quote opens with a
    /// definite determiner, a demonstrative or a possessive.
    singled: bool,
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
    let words = reference_words(input);
    let split = SplitKinds::of(labels, text, findings, names, rows);
    let mut spellings = Spellings::default();
    let mut referents: Vec<(Span, usize)> = Vec::new();
    for hit in findings.as_slice() {
        if labels.kind(hit.label) != Some(LabelGroupKind::Entity) {
            continue;
        }
        let Ok(surface) = hit.span.slice(text) else {
            continue;
        };
        if refers(words, surface) {
            continue;
        }
        let index = spellings.offer(
            surface,
            hit.span.start(),
            Standing::Proper,
            split.kind_at(surface, hit.span),
        );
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
        if refers(words, surface) {
            continue;
        }
        let kind = split.kind_at(surface, name.span);
        let index = spellings.offer(surface, name.span.start(), Standing::Named, kind);
        if let (Some(label), None) = (name.label, kind) {
            let listed = &mut spellings.rows[index].listed;
            if listed.is_none_or(|(start, _)| name.span.start() < start) {
                *listed = Some((name.span.start(), label));
            }
        }
        referents.push((name.span, index));
    }
    referents.sort_by_key(|(span, _)| (span.start(), span.end()));

    let (referring, occurrences): (Vec<Occurrence>, Vec<Occurrence>) =
        occurrences(labels, words, text, findings, rows, &split, &mut spellings)
            .into_iter()
            .partition(|occurrence| refers(words, &spellings.rows[occurrence.spelling].text));
    let ambiguous = ambiguous_spellings(text, &referents, &occurrences);
    for occurrence in &occurrences {
        if let Some(name) = &occurrence.named {
            classifier_names(text, &referents, occurrence, name, &mut spellings);
            other_names(
                text,
                &referents,
                &ambiguous,
                occurrence,
                name,
                &mut spellings,
            );
        }
        identifier_names(text, &referents, occurrence, &mut spellings);
    }
    naming_facts(text, &referents, rows, &occurrences, &mut spellings);
    let context = NameContext::of(input);
    short_forms(labels, &context, &occurrences, &mut spellings);

    let mut referent_of = referents_of(&mut spellings);
    let language = input.source().and_then(SourceContext::lang);
    let class_mentions = weigh_evidence(
        labels,
        &context,
        language,
        &occurrences,
        &mut spellings,
        &mut referent_of,
    );
    rewrite(labels, rows, &occurrences, &spellings, &referent_of);
    let mut words_only = referring;
    words_only.extend(
        occurrences
            .into_iter()
            .filter(|occurrence| class_mentions[occurrence.spelling]),
    );
    words_only.sort_unstable_by_key(|occurrence| (occurrence.row, occurrence.field));
    keep_words(text, rows, &words_only);
}

/// The kind a span of a split spelling takes, and its side of the split.
#[derive(Clone, Copy)]
struct SplitKind {
    label: DetectionLabelId,
    person: bool,
}

/// The kind of each cited span of the spellings the memory cites both as a
/// person and as another kind, as the module documentation describes.
#[derive(Default)]
struct SplitKinds {
    /// `(sense, start, end)` of a split spelling's span → the span's kind.
    spans: HashMap<(String, u32, u32), SplitKind>,
    /// A split spelling's sense → the one kind the composer listed for it.
    listed: HashMap<String, Option<SplitKind>>,
}

impl SplitKinds {
    fn of(
        labels: &DetectionLabels,
        text: &str,
        findings: &DetectedSpans,
        names: &[NamedMention],
        rows: &[ComposedCandidate],
    ) -> Self {
        // (sense, start, end) → (kind, whether the composer gave it).
        let mut cited: HashMap<(String, u32, u32), (DetectionLabelId, bool)> = HashMap::new();
        for candidate in rows.iter().filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        }) {
            for role in candidate.fields() {
                if matches!(role, CandidateRole::Qualifier { label, .. } if &**label == EMBEDDED_REFERENT)
                {
                    continue;
                }
                let CandidateSlot::Entity(entity) = role.value() else {
                    continue;
                };
                // Grounding carries the composer's kind for the role as the
                // proposed type of the referent it bound.
                let proposed = entity
                    .proposed_type
                    .as_ref()
                    .and_then(|kind| referent_label_keyed(labels, kind.base_form()));
                let (span, kind, named) = match entity.reference {
                    CandidateEntityRef::Finding(id) => {
                        let Some(hit) = findings.get(id) else {
                            continue;
                        };
                        (hit.span, proposed, None)
                    }
                    CandidateEntityRef::Named(mention) => (
                        mention.span,
                        proposed.or(mention.label),
                        entity.resolved_name(),
                    ),
                    CandidateEntityRef::Source(_) => continue,
                };
                let (Some(kind), Some(spelled)) = (kind, named.or_else(|| span.slice(text).ok()))
                else {
                    continue;
                };
                cited
                    .entry((sense(spelled), span.start(), span.end()))
                    .or_insert((kind, true));
            }
        }
        let mut detected: HashMap<(String, u32, u32), Option<DetectionLabelId>> = HashMap::new();
        for hit in findings.as_slice() {
            if labels.kind(hit.label) != Some(LabelGroupKind::Entity) {
                continue;
            }
            let Ok(surface) = hit.span.slice(text) else {
                continue;
            };
            detected
                .entry((sense(surface), hit.span.start(), hit.span.end()))
                .and_modify(|kind| {
                    if *kind != Some(hit.label) {
                        *kind = None;
                    }
                })
                .or_insert(Some(hit.label));
        }
        for (key, kind) in detected {
            if let (Some(kind), Entry::Vacant(slot)) = (kind, cited.entry(key)) {
                slot.insert((kind, false));
            }
        }
        let person = |label: DetectionLabelId| {
            labels
                .get(label)
                .is_some_and(|label| label.key.rsplit(':').next() == Some(EntityKind::PERSON))
        };
        // Per spelling: whether a span is a person, a non-person, and whether
        // the composer gave either kind.
        let mut sides: HashMap<&str, (bool, bool, bool)> = HashMap::new();
        for ((spelled, _, _), &(kind, composed)) in &cited {
            let side = sides.entry(spelled).or_default();
            if person(kind) {
                side.0 = true;
            } else {
                side.1 = true;
            }
            side.2 |= composed;
        }
        let split: HashSet<String> = sides
            .into_iter()
            .filter(|&(_, (person, other, composed))| person && other && composed)
            .map(|(spelled, _)| spelled.to_owned())
            .collect();
        if split.is_empty() {
            return Self::default();
        }
        let kind = |label: DetectionLabelId| SplitKind {
            label,
            person: person(label),
        };
        let mut listed: HashMap<String, Option<DetectionLabelId>> = HashMap::new();
        for name in names {
            let (Some(label), Ok(surface)) = (name.label, name.span.slice(text)) else {
                continue;
            };
            let spelled = sense(surface);
            if !split.contains(&spelled) {
                continue;
            }
            listed
                .entry(spelled)
                .and_modify(|one| {
                    if *one != Some(label) {
                        *one = None;
                    }
                })
                .or_insert(Some(label));
        }
        Self {
            spans: cited
                .into_iter()
                .filter(|((spelled, _, _), _)| split.contains(spelled))
                .map(|(key, (label, _))| (key, kind(label)))
                .collect(),
            listed: split
                .into_iter()
                .map(|spelled| {
                    let one = listed.get(&spelled).copied().flatten().map(kind);
                    (spelled, one)
                })
                .collect(),
        }
    }

    /// The kind `spelled` cited at `span` takes when its spelling is split;
    /// `None` when it is not split or the span's kind is unknown.
    fn kind_at(&self, spelled: &str, span: Span) -> Option<SplitKind> {
        if self.listed.is_empty() {
            return None;
        }
        let spelled = sense(spelled);
        self.spans
            .get(&(spelled.clone(), span.start(), span.end()))
            .copied()
            .or_else(|| self.listed.get(&spelled).copied().flatten())
    }
}

/// What a memory offers beside its cited spans as evidence of a name: its
/// own words, the earlier turns of its session, and the individuals its
/// source context declares together with the speakers of those turns.
struct NameContext<'a> {
    text: &'a str,
    turns: Vec<&'a str>,
    agents: Vec<&'a str>,
}

impl<'a> NameContext<'a> {
    fn of(input: &ComposeInput<'a>) -> Self {
        let preceding = input.preceding_turns().as_slice();
        let declared = input
            .source()
            .map(|source| source.declared_actors())
            .unwrap_or_default();
        Self {
            text: input.memory_text(),
            turns: preceding.iter().map(|turn| turn.text()).collect(),
            agents: declared
                .into_iter()
                .map(|(agent, _)| agent.name())
                .chain(preceding.iter().filter_map(|turn| turn.speaker()))
                .collect(),
        }
    }

    /// Whether the memory or an earlier turn spells `name` as whole words.
    fn spells(&self, name: &str) -> bool {
        let name = sense(name);
        !name.is_empty()
            && std::iter::once(self.text)
                .chain(self.turns.iter().copied())
                .any(|text| {
                    let text = sense(text);
                    text == name || spells_inside(&text, &name)
                })
    }

    /// Whether the writing marks `name` as a proper name rather than a common
    /// noun: a word of it holds a digit, the memory or an earlier turn writes
    /// a word of it with an uppercase letter away from a sentence start, or it
    /// is written in a script without letter case, where the writing marks
    /// nothing and a model's word for it stands.
    fn marks(&self, name: &str) -> bool {
        !name
            .chars()
            .any(|ch| ch.is_uppercase() || ch.is_lowercase())
            || name.chars().any(char::is_numeric)
            || std::iter::once(self.text)
                .chain(self.turns.iter().copied())
                .any(|text| words_mark_name(text, name))
    }

    /// Whether the writing of the memory and of its earlier turns lets
    /// `name` be a person's name, whatever kind a model gave it:
    /// - it names an individual the source declares or an earlier turn's
    ///   speaker;
    /// - a word of it is written with an uppercase letter away from a
    ///   sentence start ("Hey Nate!", "with Dr. Imani", "MK said");
    /// - the memory writes some word of it, and every word of it it writes
    ///   is always written with an uppercase letter, though only where any
    ///   word would be ("Kai hurt his knee"; "Priya and Tomasz …" for Priya
    ///   Raman);
    /// - it is written in a script without letter case, where the writing
    ///   marks nothing and the kind given beside it stands.
    ///
    /// A pronoun the text also writes in lowercase ("They sure look like
    /// they do") and a common noun ("friends", "people", "kids") are no
    /// person's name.
    fn grounds_person(&self, name: &str) -> bool {
        let texts = || std::iter::once(self.text).chain(self.turns.iter().copied());
        let wanted = sense(name);
        let cased: Vec<&str> = name
            .split_whitespace()
            .filter(|word| {
                word.chars()
                    .any(|ch| ch.is_uppercase() || ch.is_lowercase())
            })
            .collect();
        cased.is_empty()
            || self.agents.iter().any(|agent| sense(agent) == wanted)
            || cased
                .iter()
                .any(|word| texts().any(|text| written_in(text, word, Casing::Proper)))
            || (cased
                .iter()
                .any(|word| texts().any(|text| written_in(text, word, Casing::Any)))
                && !cased
                    .iter()
                    .any(|word| texts().any(|text| written_in(text, word, Casing::Lower))))
    }
}

/// Joins each one-word person name with the full name of the one individual
/// the source declares, or an earlier turn's speaker names, whose name has a
/// word it begins and is shorter than ("Jo" to Joanna), as the module
/// documentation describes. The full name becomes the referent's canonical
/// spelling.
fn short_forms(
    labels: &DetectionLabels,
    context: &NameContext<'_>,
    occurrences: &[Occurrence],
    spellings: &mut Spellings,
) {
    let person = |label: Option<DetectionLabelId>| {
        label
            .and_then(|label| labels.get(label))
            .is_some_and(|label| label.key.rsplit(':').next() == Some(EntityKind::PERSON))
    };
    let mut agents: Vec<(&str, String)> = Vec::new();
    for agent in &context.agents {
        let folded = sense(agent);
        if !folded.is_empty() && !agents.iter().any(|(_, known)| *known == folded) {
            agents.push((agent, folded));
        }
    }
    let mut joins: Vec<(usize, &str, u32)> = Vec::new();
    for index in 0..spellings.rows.len() {
        let row = &spellings.rows[index];
        let short = sense(&row.text);
        let named_person = person(row.split.or(row.listed.map(|(_, label)| label)))
            || person(row.described.map(|(_, label)| label))
            || person(row.detected.map(|(_, label)| label))
            || occurrences
                .iter()
                .any(|occurrence| occurrence.spelling == index && person(occurrence.label));
        if !named_person
            || short.contains(char::is_whitespace)
            || short.chars().filter(|ch| ch.is_alphabetic()).count() < 2
            || agents.iter().any(|(_, agent)| *agent == short)
        {
            continue;
        }
        let mut begun = agents.iter().filter(|(_, agent)| {
            agent
                .split_whitespace()
                .any(|word| word.len() > short.len() && word.starts_with(&short))
        });
        let (Some(&(agent, ref folded)), None) = (begun.next(), begun.next()) else {
            continue;
        };
        let root = spellings.root(index);
        let apart = (0..spellings.rows.len()).any(|other| {
            sense(&spellings.rows[other].text) == *folded && spellings.root(other) != root
        });
        if !apart {
            joins.push((index, agent, spellings.rows[index].first));
        }
    }
    for (index, agent, first) in joins {
        let full = spellings.offer(agent, first, Standing::Given, None);
        spellings.join(full, index);
    }
}

/// Turns each role of `occurrences` (sorted by row and field) into its cited
/// words, and drops each such referent found inside a fact's evidence that no
/// role holds: a reference word or a class mention refers, but names no
/// entity.
fn keep_words(text: &str, rows: &mut [ComposedCandidate], occurrences: &[Occurrence]) {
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
        let CandidateOutcome::Decoded(candidate) = &mut rows[row].outcome else {
            continue;
        };
        let mut parts = candidate.parts().clone();
        let roles = parts.roles.len();
        let mut dropped = Vec::new();
        for occurrence in in_row {
            if occurrence.embedded {
                dropped.push(occurrence.field);
                continue;
            }
            let Ok(words) = occurrence.span.slice(text) else {
                continue;
            };
            let field = if occurrence.field < roles {
                parts.roles.get_mut(occurrence.field)
            } else {
                parts.circumstances.get_mut(occurrence.field - roles)
            };
            let Some(
                CandidateRole::Slot { value, .. }
                | CandidateRole::Content { value, .. }
                | CandidateRole::Reason { value, .. }
                | CandidateRole::Qualifier { value, .. },
            ) = field
            else {
                continue;
            };
            *value = CandidateSlot::Literal {
                text: words.into(),
                citation: CandidateCitation::Quote(CitationRef::Text(occurrence.span)),
            };
        }
        dropped.sort_unstable();
        for field in dropped.into_iter().rev() {
            if field < roles {
                parts.roles.remove(field);
            } else {
                parts.circumstances.remove(field - roles);
            }
        }
        let _ = candidate.replace_grounded_parts(parts);
    }
}

/// Decides, per referent, whether the memory gives it the evidence a new
/// entity needs; a referent without it keeps no kind.
///
/// - **A person** needs its name grounded ([`NameContext::grounds_person`])
///   or a definite description of one individual: a role whose quote holds
///   the name among more words ("the tenant", "the night nurse"). The kind a
///   composer or a detector gives is no evidence by itself: both label a
///   sentence-initial "They" or the group noun "friends" a person.
/// - **Any other referent** is evidenced by a listed name, a naming fact, a
///   role citing a detected span, a role whose quote is its name, name
///   evidence in the memory ([`name_evidence`]) or a word an earlier turn
///   marks as a proper name, or a later reference back by other words ("both"
///   for "turtles"). A common noun the composer classes by its own noun, that
///   the writing does not mark ([`NameContext::marks`]) and the memory does
///   not single out ([`Occurrence::singled`]) or refer back to ("allergic to
///   pets", "what game"), is never evidenced: it names the class, and the
///   returned flag, per spelling, says its roles keep their words.
fn weigh_evidence(
    labels: &DetectionLabels,
    context: &NameContext<'_>,
    language: Option<&str>,
    occurrences: &[Occurrence],
    spellings: &mut Spellings,
    referent_of: &mut [Referent],
) -> Vec<bool> {
    let text = context.text;
    let count = spellings.rows.len();
    let roots: Vec<usize> = (0..count).map(|index| spellings.root(index)).collect();
    let mut bare = vec![false; count];
    let mut singled = vec![false; count];
    let mut composed = vec![false; count];
    let mut described = vec![false; count];
    let mut referred_back = vec![false; count];
    let mut self_classed = vec![false; count];
    for (index, row) in spellings.rows.iter().enumerate() {
        if row.standing >= Standing::Named
            || (row.standing == Standing::Proper && row.detected.is_none())
        {
            bare[roots[index]] = true;
        }
    }
    for occurrence in occurrences {
        let root = roots[occurrence.spelling];
        singled[root] |= occurrence.singled;
        if let Some(class) = occurrence.class.as_deref() {
            let named = &spellings.rows[occurrence.spelling].text;
            if noun_stems(language, named) == noun_stems(language, class) {
                self_classed[root] = true;
            }
        }
        match occurrence.named.as_deref() {
            Some(name) => {
                let quoted = occurrence.span.slice(text).ok().map(sense);
                let named = sense(name);
                match quoted {
                    Some(quoted) if quoted == named => bare[root] = true,
                    Some(quoted) if spells_inside(&quoted, &named) => {
                        composed[root] = true;
                        described[root] = true;
                    }
                    _ => {
                        composed[root] = true;
                        referred_back[root] |= context.spells(name);
                    }
                }
            }
            None if occurrence.label.is_some() => bare[root] = true,
            None => {}
        }
    }
    let mut grounded = vec![false; count];
    for index in 0..count {
        if context.grounds_person(&spellings.rows[index].text) {
            grounded[roots[index]] = true;
        }
    }
    let mut class_mentions = vec![false; count];
    for index in 0..count {
        let root = roots[index];
        let referent = &referent_of[index];
        let name = &spellings.rows[referent.canonical].text;
        let person = referent
            .label
            .and_then(|label| labels.get(label))
            .is_some_and(|label| label.key.rsplit(':').next() == Some(EntityKind::PERSON));
        let evidenced = if person {
            grounded[root] || described[root]
        } else {
            let others = || {
                (0..count)
                    .filter(|&other| roots[other] != root)
                    .map(|other| &*spellings.rows[other].text)
            };
            let marked = context.marks(name) || holds_another(name, others());
            class_mentions[index] =
                self_classed[root] && !singled[root] && !referred_back[root] && !marked;
            !class_mentions[index]
                && (bare[root]
                    || referred_back[root]
                    || name_evidence(text, name, composed[root], others())
                    || context.turns.iter().any(|turn| words_mark_name(turn, name)))
        };
        if !evidenced {
            referent_of[index].evidenced = false;
        }
    }
    class_mentions
}

/// Whether `name` holds another referent's name as whole words
/// ("payments-api connection pool").
fn holds_another<'a>(name: &str, mut others: impl Iterator<Item = &'a str>) -> bool {
    others.any(|other| {
        let other = sense(other);
        !other.is_empty() && spells_inside(&sense(name), &other)
    })
}

/// Whether the memory marks `name` as one individual's name rather than a
/// common noun: a word of the name holds a digit ("dock 7", "build 4.12.7",
/// "INC-2041"); a word of the name is written in the memory, away from a
/// sentence start, with an uppercase letter beside lowercase ones or as a
/// single capital ("Warehouse C", "Rise and Crumb"), where an all-capital
/// acronym ("MRI") marks nothing; the name holds another referent's name
/// ("payments-api connection pool"); or, for a name the composer gave
/// (`composed`), the name is a noun phrase of two or more words ("weekly ops
/// review"). A detector's span is no composed name: its extent is the
/// detector's, not a phrase the composer chose.
pub fn name_evidence<'a>(
    text: &str,
    name: &str,
    composed: bool,
    others: impl Iterator<Item = &'a str>,
) -> bool {
    let words: Vec<&str> = name.split_whitespace().collect();
    (composed && words.len() >= 2)
        || name.chars().any(char::is_numeric)
        || words.iter().any(|word| marked_in(text, word))
        || holds_another(name, others)
}

/// Whether `text` writes a word of `name` as a proper name, away from a
/// sentence start.
fn words_mark_name(text: &str, name: &str) -> bool {
    name.split_whitespace().any(|word| marked_in(text, word))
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

/// How a word is written where [`written_in`] looks for it.
#[derive(Clone, Copy)]
enum Casing {
    /// Anywhere, however written.
    Any,
    /// With no uppercase letter.
    Lower,
    /// With an uppercase letter, away from a sentence start.
    Proper,
}

/// Whether `text` writes `word` as `casing` says.
fn written_in(text: &str, word: &str, casing: Casing) -> bool {
    let wanted = sense(word.trim_matches(|ch: char| !ch.is_alphanumeric()));
    !wanted.is_empty()
        && words(text).any(|word| {
            let upper = word.text.chars().any(char::is_uppercase);
            sense(word.text) == wanted
                && match casing {
                    Casing::Any => true,
                    Casing::Lower => !upper,
                    Casing::Proper => upper && !word.sentence_start,
                }
        })
}

fn occurrences(
    labels: &DetectionLabels,
    words: Option<&ReferenceWords>,
    text: &str,
    findings: &DetectedSpans,
    rows: &[ComposedCandidate],
    split: &SplitKinds,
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
            let embedded = matches!(role, CandidateRole::Qualifier { label, .. } if &**label == EMBEDDED_REFERENT);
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
                Some(name) => spellings.offer(
                    name,
                    span.start(),
                    Standing::Description,
                    split.kind_at(name, span),
                ),
                None => {
                    let Ok(surface) = span.slice(text) else {
                        continue;
                    };
                    spellings.offer(
                        surface,
                        span.start(),
                        Standing::Proper,
                        split.kind_at(surface, span),
                    )
                }
            };
            if let Some(kind) = described {
                let row = &mut spellings.rows[spelling];
                if row.described.is_none_or(|(start, _)| span.start() < start) {
                    row.described = Some((span.start(), kind));
                }
            }
            let classed = candidate
                .classes()
                .find(|&(filler, _)| contains(filler, span));
            let class = candidate
                .class_of(span)
                .or(classed.map(|(_, class)| class))
                .map(|class| class.as_str().into());
            let quote = classed.map_or(span, |(filler, _)| filler);
            let singled = !embedded
                && (candidate
                    .holders()
                    .any(|holder| contains(holder.filler(), span))
                    || (candidate.holding() && role.slot() == StructuralSlot::Object)
                    || quote
                        .slice(text)
                        .is_ok_and(|quote| words.is_some_and(|words| words.opens_definite(quote))));
            occurrences.push(Occurrence {
                row,
                field,
                slot: role.slot(),
                spelling,
                span,
                label,
                named: named.map(Into::into),
                embedded,
                class,
                singled,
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

/// Joins a role the composer named with a detected or listed name that
/// spans exactly the role's quoted words, is not the composer's name with
/// extra words and holds no other referent: the composer states those words
/// are another name of its referent ("Bobby" named Robert Mensah, "Priya"
/// named Priya Raman). A composer's name holding the quoted name as a part
/// is the referent's fuller name and becomes its canonical spelling. A
/// spelling in `ambiguous` joins nothing.
fn other_names(
    text: &str,
    referents: &[(Span, usize)],
    ambiguous: &HashSet<String>,
    occurrence: &Occurrence,
    name: &str,
    spellings: &mut Spellings,
) {
    let Ok(cited) = occurrence.span.slice(text) else {
        return;
    };
    let (cited, name) = (sense(cited), sense(name));
    if cited == name || spells_inside(&cited, &name) || ambiguous.contains(&cited) {
        return;
    }
    let within = inside(referents, occurrence.span);
    if within.is_empty() || within.iter().any(|&(span, _)| span != occurrence.span) {
        return;
    }
    for (_, spelling) in within {
        spellings.join(spelling, occurrence.spelling);
    }
    if spells_inside(&name, &cited) {
        let row = &mut spellings.rows[occurrence.spelling];
        row.standing = row.standing.max(Standing::Given);
    }
}

/// The quoted spellings that roles of the memory name by two or more
/// different composer names, each role quoting exactly a detected or listed
/// name: the spelling is shared by several referents.
fn ambiguous_spellings(
    text: &str,
    referents: &[(Span, usize)],
    occurrences: &[Occurrence],
) -> HashSet<String> {
    let mut named_as: HashMap<String, String> = HashMap::new();
    let mut ambiguous = HashSet::new();
    for occurrence in occurrences {
        let (Some(name), Ok(cited)) = (&occurrence.named, occurrence.span.slice(text)) else {
            continue;
        };
        let (cited, name) = (sense(cited), sense(name));
        if cited == name
            || !inside(referents, occurrence.span)
                .iter()
                .any(|&(span, _)| span == occurrence.span)
        {
            continue;
        }
        match named_as.entry(cited) {
            Entry::Occupied(first) if *first.get() != name => {
                ambiguous.insert(first.key().clone());
            }
            Entry::Occupied(_) => {}
            Entry::Vacant(slot) => {
                slot.insert(name);
            }
        }
    }
    ambiguous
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
                let given = spellings.offer(cited, object.span.start(), Standing::Proper, None);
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
        split: Option<DetectionLabelId>,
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
            split: None,
            listed: None,
            described: None,
            detected: None,
        });
        group.spellings += 1;
        if rank(index) < rank(group.canonical) {
            group.canonical = index;
        }
        if group.split.is_none() {
            group.split = row.split;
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
                    .split
                    .or(group.listed.map(|(_, label)| label))
                    .or(group.described.map(|(_, label)| label))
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
