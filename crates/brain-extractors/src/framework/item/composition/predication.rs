//! A composed fact must be a predication the text asserts: a clause with its own predicate.
//! The internal structure of a noun phrase (a possessive, compound, modifier or appositive) is
//! part of the argument that contains it. It is a fact of its own only when it joins two
//! distinct named referents.
//!
//! A fact is noun-phrase internal when both hold:
//! - its whole quote lies inside one quoted argument (role or circumstance) of another fact
//!   composed for the same memory, and
//! - its quote has no wording outside its own quoted arguments, so the text gives it no
//!   predicate. A mark joined to an argument by punctuation (`'s`, `l'`, `-`) belongs to that
//!   argument.
//!
//! The text states no predicate for a noun-phrase internal fact, so it is only an association
//! of its arguments: decode replaces whatever relation compose named for it (own, operate,
//! employ) and any property with the association sense, which asserts that the referents are
//! related and never how.
//!
//! A noun-phrase internal fact stands when two of its quoted arguments do not overlap and each
//! names a referent: it contains a span detected in an entity label group or a proper name the
//! composer listed, or it is a role the composer named. Admission also counts an argument
//! naming an entity the space already knows and refuses the rest as
//! `noun_phrase_decomposition`: one side is a pronoun, determiner, generic noun or measured
//! attribute, or one side restates the other.
//!
//! "Acme flight 12 landed" keeps Acme related_to flight 12 when both names are detected or listed.
//! "Leah's bakery Rise and Crumb" keeps Leah related_to Rise and Crumb, never Leah owns it.
//! "Our team standup is at 9:30" refuses "Our team has Our team standup".
//! "Our team owns the standup" and "her friend Tom" are clauses: "owns" and "friend" are wording
//! outside their arguments, so the text states the relation.

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, CandidateEntityRef, CandidateOutcome, CandidateSlot, CitationRef,
    ComposedCandidate, NounPhraseArguments, ReferentKeyKind,
};
use brain_core::time::Span;

/// Turns every decoded candidate that only restates the inside of another fact's argument into
/// an association of its arguments, recording which arguments compose evidence names so
/// admission can keep it or refuse it. `prior` holds the facts already composed for this memory
/// by an earlier call; `named` holds the spans of detected referents and listed proper names.
pub fn associate_noun_phrase_decompositions(
    text: &str,
    candidates: &mut [ComposedCandidate],
    prior: &[ComposedCandidate],
    named: &[Span],
) {
    let arguments: Vec<Vec<Span>> = candidates
        .iter()
        .map(|row| decoded(row).map(quoted_arguments).unwrap_or_default())
        .collect();
    let prior_arguments: Vec<Span> = prior
        .iter()
        .filter_map(decoded)
        .flat_map(quoted_arguments)
        .collect();
    let deferred: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(index, row)| {
            let Some(CitationRef::Text(quote)) = decoded(row).map(|fact| fact.parts().span) else {
                return false;
            };
            let inside_another = arguments
                .iter()
                .enumerate()
                .filter(|(other, _)| other != index)
                .flat_map(|(_, spans)| spans)
                .chain(&prior_arguments)
                .any(|argument| contains(*argument, quote));
            inside_another && !has_own_wording(text, quote, &arguments[*index])
        })
        .map(|(index, _)| index)
        .collect();
    for index in deferred {
        let CandidateOutcome::Decoded(candidate) = &mut candidates[index].outcome else {
            continue;
        };
        let roles = named_roles(candidate);
        let arguments = NounPhraseArguments::new(arguments[index].iter().map(|&argument| {
            let names = named
                .iter()
                .chain(&roles)
                .any(|name| contains(argument, *name));
            (argument, names)
        }));
        candidate.associate_noun_phrase(arguments);
    }
}

/// The quotes of the roles the composer named as one identifiable referent:
/// a named referent, or a role kept open under its name. A description
/// names no referent.
fn named_roles(candidate: &AssertionCandidate) -> Vec<Span> {
    candidate
        .fields()
        .filter_map(|field| {
            let CandidateSlot::Entity(entity) = field.value() else {
                return None;
            };
            match &entity.reference {
                CandidateEntityRef::Named(named) => entity.resolved_name().map(|_| named.span),
                CandidateEntityRef::Open(open) => open
                    .key()
                    .filter(|key| key.kind() == ReferentKeyKind::Name)
                    .and(open.span()),
                CandidateEntityRef::Finding(_)
                | CandidateEntityRef::Source(_)
                | CandidateEntityRef::Described(_)
                | CandidateEntityRef::Group(_) => None,
            }
        })
        .collect()
}

fn decoded(row: &ComposedCandidate) -> Option<&AssertionCandidate> {
    match &row.outcome {
        CandidateOutcome::Decoded(candidate) => Some(candidate),
        CandidateOutcome::Rejected(_) => None,
    }
}

fn quoted_arguments(candidate: &AssertionCandidate) -> Vec<Span> {
    candidate
        .fields()
        .filter_map(|field| match field.value().citation() {
            Some(CitationRef::Text(span)) => Some(span),
            _ => None,
        })
        .collect()
}

const fn contains(outer: Span, inner: Span) -> bool {
    outer.start() <= inner.start() && inner.end() <= outer.end()
}

/// Whether the quote holds a word outside its own quoted arguments. A run of uncovered,
/// non-space characters counts unless it has no letter or digit, or it is joined to an
/// argument through a punctuation mark at that edge.
fn has_own_wording(text: &str, quote: Span, arguments: &[Span]) -> bool {
    let Ok(slice) = quote.slice(text) else {
        return true;
    };
    let covered = |offset: usize| {
        let at = quote.start() as usize + offset;
        arguments
            .iter()
            .any(|span| span.start() as usize <= at && at < span.end() as usize)
    };
    let mut chars = slice.char_indices().peekable();
    let mut previous_covered = false;
    while let Some((offset, ch)) = chars.next() {
        if ch.is_whitespace() || covered(offset) {
            previous_covered = !ch.is_whitespace();
            continue;
        }
        let joined_before = previous_covered && !ch.is_alphanumeric();
        let mut wording = ch.is_alphanumeric();
        let mut last = ch;
        let mut joined_after = false;
        while let Some(&(next_offset, next)) = chars.peek() {
            if next.is_whitespace() {
                break;
            }
            if covered(next_offset) {
                joined_after = !last.is_alphanumeric();
                break;
            }
            wording |= next.is_alphanumeric();
            last = next;
            chars.next();
        }
        if wording && !joined_before && !joined_after {
            return true;
        }
        previous_covered = false;
    }
    false
}
