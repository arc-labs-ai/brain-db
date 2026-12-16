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
//! A noun-phrase internal fact is kept when two of its quoted arguments do not overlap and each
//! contains a span the detector found in an entity label group (a named referent). Otherwise it
//! is refused as `noun_phrase_decomposition`: one side is a pronoun, determiner, generic noun or
//! measured attribute, or one side restates the other.
//!
//! "Acme flight 12 landed" keeps Acme operates flight 12 when both names are detected.
//! "Our team standup is at 9:30" refuses "Our team has Our team standup".
//! "Our team owns the standup" is a clause: "owns" is wording outside its arguments.

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, CandidateOutcome, CitationRef, ComposeReason, ComposedCandidate,
};
use brain_core::time::Span;

use super::{fact_path, Quote, ValidationPath};

/// Refuses every decoded candidate that only restates the inside of another fact's argument
/// without joining two named referents. `prior` holds the facts already composed for this
/// memory by an earlier call; `named` holds the spans detected as named referents.
pub fn refuse_noun_phrase_decompositions(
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
    let refused: Vec<usize> = candidates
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
            inside_another
                && !has_own_wording(text, quote, &arguments[*index])
                && !joins_named_referents(&arguments[*index], named)
        })
        .map(|(index, _)| index)
        .collect();
    for index in refused {
        let row = &mut candidates[index];
        row.outcome = CandidateOutcome::Rejected(
            fact_path(row.ordinal)
                .field(Quote)
                .refuse(ComposeReason::NounPhraseDecomposition),
        );
    }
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

/// Whether two non-overlapping arguments each contain a named referent span.
fn joins_named_referents(arguments: &[Span], named: &[Span]) -> bool {
    let names = |argument: &Span| named.iter().any(|name| contains(*argument, *name));
    arguments.iter().enumerate().any(|(index, left)| {
        names(left)
            && arguments[index + 1..]
                .iter()
                .any(|right| !overlaps(*left, *right) && names(right))
    })
}

const fn overlaps(left: Span, right: Span) -> bool {
    left.start() < right.end() && right.start() < left.end()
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
