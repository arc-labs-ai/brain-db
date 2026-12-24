use std::{cell::OnceCell, collections::HashMap, ops::Range};

use brain_core::{nodes::assertion_derivation::ComposeReason, time::Span};
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use unicode_segmentation::{GraphemeCursor, UnicodeSegmentation};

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
        // Multiple matches in the first matching scope are ambiguous unless exactly one of
        // them stands as whole words ([`choose`]).
        for &scope in scopes {
            let text = scope
                .slice(self.source)
                .map_err(|_| ComposeReason::MalformedCitation)?;
            let offset = scope.start() as usize;
            if let Some(hit) = choose(
                self.source,
                exact_occurrences(self.source, text, quote, offset),
                false,
            )? {
                return Ok(hit);
            }
        }
        let needle = NormalizedText::new(trimmed);
        let needle = needle.text.trim_matches(' ');
        if needle.is_empty() {
            return Err(ComposeReason::QuoteNotFound);
        }
        let normalized = self
            .normalized
            .get_or_init(|| NormalizedText::new(self.source));
        for &scope in scopes {
            let matches = occurrences(&normalized.text, needle)
                .filter_map(|span| normalized.original(span))
                .filter(|span| {
                    scope.start() as usize <= span.start && span.end <= scope.end() as usize
                });
            if let Some(hit) = choose(self.source, matches, true)? {
                return Ok(hit);
            }
        }
        Err(ComposeReason::QuoteNotFound)
    }
}

/// Quotes that several roles of one fact cite. When `k` roles cite one quote
/// and the fact's own words hold it exactly `k` times, the roles take the
/// occurrences in role order ("Georgia moved to Georgia": subject, then
/// destination); any other count stays ambiguous.
#[derive(Default)]
pub struct SharedRoleQuotes {
    quotes: HashMap<Box<str>, RoleShare>,
}

#[derive(Default)]
struct RoleShare {
    roles: usize,
    taken: usize,
}

impl SharedRoleQuotes {
    /// The quotes cited by more than one of `role_quotes`, one entry per citing role.
    pub fn new<'q>(role_quotes: impl IntoIterator<Item = &'q str>) -> Self {
        let mut quotes: HashMap<Box<str>, RoleShare> = HashMap::new();
        for quote in role_quotes {
            quotes.entry(quote.into()).or_default().roles += 1;
        }
        quotes.retain(|_, share| share.roles > 1);
        Self { quotes }
    }

    /// The next role's occurrence of `quote` inside `fact`, or `None` when the
    /// quote is not shared or its occurrences do not match its roles one to one.
    pub fn next_occurrence(
        &mut self,
        locator: &QuoteLocator<'_>,
        quote: &str,
        fact: Span,
    ) -> Option<Span> {
        let share = self.quotes.get_mut(quote)?;
        if share.taken >= share.roles {
            return None;
        }
        let text = fact.slice(locator.source).ok()?;
        let offset = fact.start() as usize;
        let mut found = exact_occurrences(locator.source, text, quote, offset);
        let hit = found.by_ref().nth(share.taken)?;
        if share.taken + 1 + found.count() != share.roles {
            return None;
        }
        let (Ok(start), Ok(end)) = (u32::try_from(hit.start), u32::try_from(hit.end)) else {
            return None;
        };
        let span = Span::new(start, end).ok()?;
        share.taken += 1;
        Some(span)
    }
}

// Grapheme checks receive the entire citation source from byte zero, with match
// endpoints on UTF-8 character boundaries, so the cursor needs no other chunk.
fn exact_occurrences<'a>(
    source: &'a str,
    text: &'a str,
    needle: &'a str,
    offset: usize,
) -> impl Iterator<Item = Range<usize>> + 'a {
    occurrences(text, needle).filter_map(move |hit| {
        let start = offset + hit.start;
        let end = offset + hit.end;
        if !GraphemeCursor::new(start, source.len(), true)
            .is_boundary(source, 0)
            .expect("complete source")
        {
            return None;
        }
        let mut cursor = GraphemeCursor::new(end, source.len(), true);
        if cursor.is_boundary(source, 0).expect("complete source") {
            return Some(start..end);
        }
        let cluster_end = cursor.next_boundary(source, 0).expect("complete source")?;
        (cluster_end <= offset + text.len()
            && source[end..cluster_end].chars().all(is_combining_mark))
        .then_some(start..cluster_end)
    })
}

fn occurrences<'a>(text: &'a str, needle: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
    let mut start = 0;
    std::iter::from_fn(move || {
        let at = start + text.get(start..)?.find(needle)?;
        start = at + text[at..].chars().next()?.len_utf8();
        Some(at..at + needle.len())
    })
}

/// The one occurrence a quote cites among its `matches` in `source`: the
/// only match, else the only match standing as whole words — not run into a
/// letter or digit on either side the quote's own edge is one ("he is her
/// colleague": the quote "he" is the first word, not the start of "her").
/// Several whole-word matches, or several matches none of which is one, are
/// ambiguous.
fn choose(
    source: &str,
    matches: impl Iterator<Item = Range<usize>>,
    normalized: bool,
) -> Result<Option<LocatedQuote>, ComposeReason> {
    let matches: Vec<Range<usize>> = matches.collect();
    let first = match matches.as_slice() {
        [] => return Ok(None),
        [only] => only.clone(),
        _ => {
            let mut whole = matches.iter().filter(|range| stands_alone(source, range));
            match (whole.next(), whole.next()) {
                (Some(only), None) => only.clone(),
                _ => return Err(ComposeReason::QuoteAmbiguous),
            }
        }
    };
    let start = u32::try_from(first.start).map_err(|_| ComposeReason::LimitExceeded)?;
    let end = u32::try_from(first.end).map_err(|_| ComposeReason::LimitExceeded)?;
    let span = Span::new(start, end).map_err(|_| ComposeReason::MalformedCitation)?;
    Ok(Some(LocatedQuote { span, normalized }))
}

/// Whether `range` of `source` is not run into a word character on either
/// side where its own edge is a word character.
fn stands_alone(source: &str, range: &Range<usize>) -> bool {
    let quoted = &source[range.clone()];
    let word = |ch: Option<char>| ch.is_some_and(char::is_alphanumeric);
    let joins_before =
        word(quoted.chars().next()) && word(source[..range.start].chars().next_back());
    let joins_after = word(quoted.chars().next_back()) && word(source[range.end..].chars().next());
    !joins_before && !joins_after
}

struct NormalizedText {
    text: String,
    segments: Vec<NormalizedSegment>,
}

struct NormalizedSegment {
    start: usize,
    end: usize,
    original: Range<usize>,
}

impl NormalizedText {
    fn new(source: &str) -> Self {
        let mut result = Self {
            text: String::with_capacity(source.len()),
            segments: Vec::new(),
        };
        let mut in_whitespace = false;
        for (start, grapheme) in source.grapheme_indices(true) {
            let visible = grapheme.chars().filter(|&ch| !ignored_quote_format(ch));
            let end = start + grapheme.len();
            if visible.clone().next().is_none() {
                continue;
            }
            let whitespace = visible.clone().all(quote_whitespace);
            if whitespace && in_whitespace {
                if let Some(segment) = result.segments.last_mut() {
                    segment.original.end = end;
                }
                continue;
            }
            let normalized_start = result.text.len();
            if whitespace {
                result.text.push(' ');
            } else {
                result.text.extend(visible.map(fold_quotes).nfd());
            }
            result.segments.push(NormalizedSegment {
                start: normalized_start,
                end: result.text.len(),
                original: start..end,
            });
            in_whitespace = whitespace;
        }
        result
    }

    fn original(&self, range: Range<usize>) -> Option<Range<usize>> {
        let Ok(start) = self
            .segments
            .binary_search_by_key(&range.start, |segment| segment.start)
        else {
            return None;
        };
        let Ok(end) = self
            .segments
            .binary_search_by_key(&range.end, |segment| segment.end)
        else {
            return None;
        };
        Some(self.segments[start].original.start..self.segments[end].original.end)
    }
}

fn ignored_quote_format(character: char) -> bool {
    matches!(
        character,
        '\u{061c}' | '\u{200b}'..='\u{200f}' | '\u{2060}' | '\u{feff}'
    )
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
    fn a_quote_found_again_only_inside_longer_words_cites_its_whole_word() {
        // Chat, inventory and roster wording: the quote recurs only inside "her",
        // "fits"/"its" and "Anabel".
        for (text, quote, start) in [
            ("he is her colleague at Halcyon Robotics", "he", 0),
            ("the part fits its slot so it holds", "it", 26),
            ("Anabel thanked Ana", "Ana", 15),
        ] {
            let locator = QuoteLocator::new(text);
            let scope = Span::new(0, text.len() as u32).unwrap();
            let located = locator.locate(quote, &[scope]).unwrap();
            assert_eq!(located.span().start(), start, "{text}");
            assert_eq!(located.span().end() as usize, start as usize + quote.len());
        }
    }

    #[test]
    fn a_quote_standing_as_whole_words_twice_stays_ambiguous() {
        let text = "he said he left";
        let locator = QuoteLocator::new(text);
        assert!(matches!(
            locator.locate("he", &[Span::new(0, text.len() as u32).unwrap()]),
            Err(ComposeReason::QuoteAmbiguous)
        ));
    }

    #[test]
    fn roles_sharing_a_quote_take_its_occurrences_in_role_order() {
        // Travel, clinical and logistics wording; the fact scope holds each quote once per role.
        for (text, quote) in [
            ("Georgia moved to Georgia.", "Georgia"),
            ("Dr. Reyes referred the patient to Dr. Reyes.", "Dr. Reyes"),
            ("Depot 4 shipped the pallets back to Depot 4.", "Depot 4"),
        ] {
            let locator = QuoteLocator::new(text);
            let fact = Span::new(0, text.len() as u32).unwrap();
            let mut shared = SharedRoleQuotes::new([quote, quote]);
            let first = shared.next_occurrence(&locator, quote, fact).unwrap();
            let second = shared.next_occurrence(&locator, quote, fact).unwrap();
            assert_eq!(first.start() as usize, text.find(quote).unwrap(), "{text}");
            assert_eq!(
                second.start() as usize,
                text.rfind(quote).unwrap(),
                "{text}"
            );
            assert_eq!(
                shared.next_occurrence(&locator, quote, fact),
                None,
                "{text}"
            );
        }
    }

    #[test]
    fn a_shared_quote_whose_occurrences_differ_from_its_roles_stays_ambiguous() {
        let text = "Ana met Ana and Ana.";
        let locator = QuoteLocator::new(text);
        let fact = Span::new(0, text.len() as u32).unwrap();
        let mut two_roles = SharedRoleQuotes::new(["Ana", "Ana"]);
        assert_eq!(two_roles.next_occurrence(&locator, "Ana", fact), None);
        let mut one_role = SharedRoleQuotes::new(["Ana", "Leah"]);
        assert_eq!(one_role.next_occurrence(&locator, "Ana", fact), None);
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

    fn on_boundary(text: &str, at: usize) -> bool {
        at == text.len() || text.grapheme_indices(true).any(|(start, _)| start == at)
    }

    #[test]
    fn quote_starting_with_a_combining_mark_never_cites_mid_grapheme() {
        let text = "Ana visited Cafe\u{301} Rouge.";
        let scope = Span::new(0, text.len() as u32).unwrap();
        match QuoteLocator::new(text).locate("\u{301} Rouge", &[scope]) {
            Ok(hit) => {
                let (s, e) = (hit.span().start() as usize, hit.span().end() as usize);
                assert!(on_boundary(text, s) && on_boundary(text, e), "{s}..{e}");
            }
            Err(reason) => assert_eq!(reason, ComposeReason::QuoteNotFound),
        }
    }

    #[test]
    fn a_combining_mark_outside_the_scope_cannot_extend_a_quote() {
        let text = "Cafe\u{301} x";
        let located = QuoteLocator::new(text).locate("Cafe", &[Span::new(0, 4).unwrap()]);
        assert!(matches!(located, Err(ComposeReason::QuoteNotFound)));
    }

    #[test]
    fn every_substring_quote_cites_whole_graphemes_and_never_panics() {
        let sources = [
            "team 👨\u{200D}👩\u{200D}👧 rocks",
            "flags 🇫🇷🇩🇪 here",
            "line\r\nnext",
            "한국어 \u{1100}\u{1161}\u{11A8} x",
            "Cafe\u{301}\u{0327} and नमस्ते ok",
            "وصل أحمد\u{200F} إلى\u{061C} البيت",
            "a\u{200B}\u{FEFF} b \u{2060}c",
            "\u{0301}lead",
        ];
        for text in sources {
            let scope = Span::new(0, text.len() as u32).unwrap();
            let locator = QuoteLocator::new(text);
            let cuts: Vec<usize> = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect();
            for &a in &cuts {
                for &b in &cuts {
                    if b <= a {
                        continue;
                    }
                    let quote = &text[a..b];
                    if let Ok(hit) = locator.locate(quote, &[scope]) {
                        let (s, e) = (hit.span().start() as usize, hit.span().end() as usize);
                        assert!(
                            on_boundary(text, s) && on_boundary(text, e),
                            "{text:?} quote {quote:?} cites {s}..{e} {:?}",
                            &text[s..e]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn roles_sharing_a_quote_each_cite_their_whole_graphemes() {
        let text = "Cafe\u{301} met Cafe\u{301}.";
        let locator = QuoteLocator::new(text);
        let fact = Span::new(0, text.len() as u32).unwrap();
        let mut shared = SharedRoleQuotes::new(["Cafe", "Cafe"]);

        assert_eq!(
            shared.next_occurrence(&locator, "Cafe", fact),
            Some(Span::new(0, 6).unwrap())
        );
        assert_eq!(
            shared.next_occurrence(&locator, "Cafe", fact),
            Some(Span::new(11, 17).unwrap())
        );
        assert_eq!(shared.next_occurrence(&locator, "Cafe", fact), None);
    }
}
