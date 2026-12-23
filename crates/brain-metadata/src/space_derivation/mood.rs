//! Whether a fact's own words are asked rather than stated, read from the
//! source's punctuation alone.

use brain_core::time::Span;

/// Whether the clause the fact cited at `span` in `text` is a question: the
/// first clause or sentence boundary at or after the end of its words is a
/// question mark. A question presupposes and asks; it states nothing about
/// the one it asks.
///
/// - "what about you – any projects you're working on?" citing "any projects
///   you're working on" → asked.
/// - "I won the tournament, can you believe it?" citing "I won the
///   tournament" → stated: a comma closes its clause first.
/// - "Did you finish the cake" with no closing mark → stated.
#[must_use]
pub fn asks(text: &str, span: Span) -> bool {
    let (Ok(start), Ok(end)) = (usize::try_from(span.start()), usize::try_from(span.end())) else {
        return false;
    };
    let (Some(words), Some(after)) = (text.get(start..end), text.get(end..)) else {
        return false;
    };
    words
        .trim_end()
        .chars()
        .last()
        .filter(|last| closes_clause(*last))
        .or_else(|| after.chars().find(|c| closes_clause(*c)))
        .is_some_and(is_question_mark)
}

fn is_question_mark(c: char) -> bool {
    matches!(c, '?' | '\u{FF1F}' | '\u{061F}' | '\u{037E}')
}

fn closes_clause(c: char) -> bool {
    is_question_mark(c)
        || matches!(
            c,
            '.' | '!'
                | ','
                | ';'
                | ':'
                | '\n'
                | '\u{2013}'
                | '\u{2014}'
                | '\u{3002}'
                | '\u{FF01}'
                | '\u{FF0C}'
                | '\u{3001}'
                | '\u{FF1B}'
                | '\u{FF1A}'
                | '\u{2026}'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cited(text: &str, words: &str) -> Span {
        let start = text.find(words).unwrap();
        Span::new(start as u32, (start + words.len()) as u32).unwrap()
    }

    #[test]
    fn a_fact_cited_from_a_question_is_asked() {
        for (text, words) in [
            (
                "what about you – any projects you're working on?",
                "any projects you're working on",
            ),
            ("Are you still writing?", "Are you still writing?"),
            ("Did you adopt a dog ?", "Did you adopt a dog"),
            ("你养狗了吗？", "你养狗了吗"),
        ] {
            assert!(asks(text, cited(text, words)), "{text}");
        }
    }

    #[test]
    fn a_fact_cited_from_a_statement_or_its_own_clause_is_stated() {
        for (text, words) in [
            ("I won the tournament!", "I won the tournament"),
            (
                "I won the tournament, can you believe it?",
                "I won the tournament",
            ),
            ("Did you finish the cake", "Did you finish the cake"),
            ("I adopted a dog. Do you like dogs?", "I adopted a dog"),
        ] {
            assert!(!asks(text, cited(text, words)), "{text}");
        }
    }
}
