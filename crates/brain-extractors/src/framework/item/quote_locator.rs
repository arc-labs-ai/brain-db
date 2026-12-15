use std::{cell::OnceCell, ops::Range};

use brain_core::{nodes::assertion_derivation::ComposeReason, time::Span};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

pub struct QuoteLocator<'a> {
    source: &'a str,
    normalized: OnceCell<NormalizedText>,
}

pub struct LocatedQuote {
    span: Span,
    normalized: bool,
}

impl LocatedQuote {
    pub const fn span(&self) -> Span {
        self.span
    }

    pub const fn normalized(&self) -> bool {
        self.normalized
    }
}

impl<'a> QuoteLocator<'a> {
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            normalized: OnceCell::new(),
        }
    }

    pub fn locate(&self, quote: &str, scopes: &[Span]) -> Result<LocatedQuote, ComposeReason> {
        let trimmed = quote.trim_matches(quote_whitespace);
        if trimmed.is_empty() || self.source.is_empty() {
            return Err(ComposeReason::QuoteNotFound);
        }
        let full;
        let scopes = if scopes.is_empty() {
            let end = u32::try_from(self.source.len()).map_err(|_| ComposeReason::LimitExceeded)?;
            full = [Span::new(0, end).map_err(|_| ComposeReason::MalformedCitation)?];
            &full
        } else {
            scopes
        };
        // Within each match mode the fact, window and memory scopes are searched in order.
        // Multiple matches in the first matching scope are ambiguous.
        for &scope in scopes {
            let text = scope
                .slice(self.source)
                .map_err(|_| ComposeReason::MalformedCitation)?;
            let offset = scope.start() as usize;
            if let Some(hit) = choose(
                occurrences(text, quote).map(|span| span.start + offset..span.end + offset),
                false,
            )? {
                return Ok(hit);
            }
        }
        let needle = NormalizedText::new(trimmed);
        let normalized = self
            .normalized
            .get_or_init(|| NormalizedText::new(self.source));
        for &scope in scopes {
            let matches = occurrences(&normalized.text, &needle.text)
                .filter_map(|span| normalized.original(span))
                .filter(|span| {
                    scope.start() as usize <= span.start && span.end <= scope.end() as usize
                });
            if let Some(hit) = choose(matches, true)? {
                return Ok(hit);
            }
        }
        Err(ComposeReason::QuoteNotFound)
    }
}

fn occurrences<'a>(text: &'a str, needle: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
    let mut start = 0;
    std::iter::from_fn(move || {
        let at = start + text.get(start..)?.find(needle)?;
        start = at + text[at..].chars().next()?.len_utf8();
        Some(at..at + needle.len())
    })
}

fn choose(
    mut matches: impl Iterator<Item = Range<usize>>,
    normalized: bool,
) -> Result<Option<LocatedQuote>, ComposeReason> {
    let Some(first) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        return Err(ComposeReason::QuoteAmbiguous);
    }
    let start = u32::try_from(first.start).map_err(|_| ComposeReason::LimitExceeded)?;
    let end = u32::try_from(first.end).map_err(|_| ComposeReason::LimitExceeded)?;
    let span = Span::new(start, end).map_err(|_| ComposeReason::MalformedCitation)?;
    Ok(Some(LocatedQuote { span, normalized }))
}

struct NormalizedText {
    text: String,
    boundaries: Vec<(usize, usize)>,
}

impl NormalizedText {
    fn new(source: &str) -> Self {
        let mut result = Self {
            text: String::with_capacity(source.len()),
            boundaries: vec![(0, 0)],
        };
        let mut chars = source.char_indices().peekable();
        while let Some((start, first)) = chars.next() {
            let whitespace = quote_whitespace(first);
            while chars.peek().is_some_and(|&(_, next)| {
                if whitespace {
                    quote_whitespace(next)
                } else {
                    is_combining_mark(next)
                }
            }) {
                chars.next();
            }
            let end = chars.peek().map_or(source.len(), |&(offset, _)| offset);
            if whitespace {
                result.text.push(' ');
            } else {
                result
                    .text
                    .extend(source[start..end].chars().map(fold_quotes).nfd());
            }
            result.boundaries.push((result.text.len(), end));
        }
        result
    }

    fn original(&self, range: Range<usize>) -> Option<Range<usize>> {
        let boundary = |position| {
            let index = self
                .boundaries
                .binary_search_by_key(&position, |&(normalized, _)| normalized)
                .ok()?;
            Some(self.boundaries[index].1)
        };
        Some(boundary(range.start)?..boundary(range.end)?)
    }
}

fn quote_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

fn fold_quotes(character: char) -> char {
    match character {
        '‘' | '’' | '‚' | '‛' | '‹' | '›' => '\'',
        '“' | '”' | '„' | '‟' | '«' | '»' => '"',
        _ => character,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_found_twice_is_rejected_as_ambiguous() {
        let locator = QuoteLocator::new("aaa");
        assert!(matches!(
            locator.locate("aa", &[Span::new(0, 3).unwrap()]),
            Err(ComposeReason::QuoteAmbiguous)
        ));
    }

    #[test]
    fn normalized_quote_projects_to_the_original_combining_cluster() {
        let text = "東京 «Cafe\u{301}\u{a0}du coin»।";
        let scope = Span::new(0, text.len() as u32).unwrap();
        let locator = QuoteLocator::new(text);
        let quote = locator.locate("\"Café du coin\"", &[scope]).unwrap();
        assert!(quote.normalized());
        assert_eq!(
            quote.span().slice(text).unwrap(),
            "«Cafe\u{301}\u{a0}du coin»"
        );
        assert!(matches!(
            locator.locate("Cafe", &[Span::new(0, 1).unwrap()]),
            Err(ComposeReason::MalformedCitation)
        ));
    }

    #[test]
    fn exact_quote_takes_precedence_over_normalized_matches() {
        let text = "“x” then \"x\".";
        let quote = QuoteLocator::new(text)
            .locate("\"x\"", &[Span::new(0, text.len() as u32).unwrap()])
            .unwrap();
        assert!(!quote.normalized());
        assert_eq!(quote.span().start() as usize, text.find('"').unwrap());
    }
}
