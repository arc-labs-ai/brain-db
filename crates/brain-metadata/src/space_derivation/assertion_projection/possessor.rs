//! A fact whose cited words name its subject by an unnamed possessor and a
//! relational noun states no value of that subject: in "my sister Leah" the
//! possessor "my" is who Leah is a sister of, not a value Leah holds.

use brain_core::{
    nodes::{Assertion, Citation, CitedValue, Role, StructuralSlot, Value},
    time::Span,
};

use super::slot_filler;

/// Whether the fact's words are one possessor phrase about its subject, in
/// either clause order:
/// - noun phrase `<possessor> [one word] <noun> [,] <subject>`: "my sister
///   Leah", "our new hire Kofi Mensah", "Son kinésithérapeute, Julien";
/// - copular `<subject> [one word] <possessor> [one word] <noun>`: "Tomás is
///   my uncle", "Giulia è mia sorella".
///
/// The possessor is the fact's value, a literal citing exactly one word; the
/// noun is the word the fact's sense cites. A fact whose sense cites no words,
/// whose subject is no cited entity, or whose words hold anything beyond the
/// phrase never matches: "Two dogs live with Leah" and "Dogs live with Leah"
/// keep their value.
pub fn names_subject_by_possessor(assertion: &Assertion, text: &str) -> bool {
    let Some(CitedValue {
        value: Value::Literal(_),
        citation: Citation::Span(possessor),
        ..
    }) = [
        StructuralSlot::Destination,
        StructuralSlot::Object,
        StructuralSlot::Recipient,
        StructuralSlot::Participant,
    ]
    .into_iter()
    .find_map(|slot| slot_filler(assertion, slot))
    else {
        return false;
    };
    let Some(subject) = assertion.roles().iter().find_map(|role| match role {
        Role::Subject(CitedValue {
            value: Value::Entity { .. },
            citation: Citation::Span(span),
            ..
        }) => Some(*span),
        _ => None,
    }) else {
        return false;
    };
    let Some(noun) = assertion.predicate().and_then(|predicate| predicate.span()) else {
        return false;
    };
    if possessor
        .slice(text)
        .map_or(true, |cited| word_count(cited) != 1)
    {
        return false;
    }
    let Some(phrase) = phrase_bounds(assertion.span(), text) else {
        return false;
    };
    let words_between = |from: Span, to: Span| {
        (from.end() <= to.start())
            .then(|| text.get(from.end() as usize..to.start() as usize))
            .flatten()
            .map(word_count)
    };
    let noun_phrase = possessor.start() == phrase.start()
        && subject.end() == phrase.end()
        && words_between(*possessor, noun).is_some_and(|words| words <= 1)
        && words_between(noun, subject) == Some(0);
    let copular = subject.start() == phrase.start()
        && noun.end() == phrase.end()
        && words_between(subject, *possessor).is_some_and(|words| words <= 1)
        && words_between(*possessor, noun).is_some_and(|words| words <= 1);
    noun_phrase || copular
}

/// The fact's cited span without its leading whitespace and its trailing
/// whitespace and sentence punctuation.
fn phrase_bounds(quote: Span, text: &str) -> Option<Span> {
    let cited = quote.slice(text).ok()?;
    let lead = cited.len() - cited.trim_start().len();
    let trail = cited.len()
        - cited
            .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | '?'))
            .len();
    let start = quote.start() + u32::try_from(lead).ok()?;
    let end = quote.end() - u32::try_from(trail).ok()?;
    Span::new(start, end.max(start)).ok()
}

fn word_count(text: &str) -> usize {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .count()
}
