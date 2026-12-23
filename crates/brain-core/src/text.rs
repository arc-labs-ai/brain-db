//! Words of free text by Unicode word segmentation (UAX #29).
//!
//! Scripts written without spaces (Japanese, Chinese, Thai) separate their
//! words by segmentation boundaries, not by spacing, so every whole-word
//! judgement over stored text goes through these boundaries.

use std::{collections::HashSet, ops::Range};

use unicode_segmentation::UnicodeSegmentation;

/// Whether `text[from..to]` stands as whole words: neither end cuts through a
/// word of `text`. A word continues across an edge only through a letter or
/// digit.
/// - "Mariah" holds `Maria` → no; "Maria's" → yes.
/// - "マリア・ロペスは" holds `マリア・ロペス` → yes; the particle is its own word.
#[must_use]
pub fn stands_as_words(text: &str, from: usize, to: usize) -> bool {
    stands_as_words_by(text, from, to, char::is_alphanumeric)
}

/// Whether `text[from..to]` stands as whole words, where a word continues
/// across an edge only through a character `word` accepts.
#[must_use]
pub fn stands_as_words_by(text: &str, from: usize, to: usize, word: fn(char) -> bool) -> bool {
    let before = text[..from].chars().next_back();
    let after = text[to..].chars().next();
    !cuts_word(text, from, before, word) && !cuts_word(text, to, after, word)
}

/// The words of `text`, case-folded: "Dr. Lena Brandt" → {dr, lena, brandt}.
#[must_use]
pub fn word_set(text: &str) -> HashSet<String> {
    text.unicode_words().map(str::to_lowercase).collect()
}

/// The byte range of every word of `text`, in text order: the segments
/// holding a letter or digit. "Maria's chart" → `0..7`, `8..13`; an unspaced
/// script yields its segmentation words, "ルフォを" → `0..9` (ルフォ), `9..12` (を).
pub fn word_ranges(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    text.unicode_word_indices()
        .map(|(start, word)| start..start + word.len())
}

/// Whether a span edge at byte `at` of `text` cuts through a word: the
/// character `outside` the edge is a `word` character and segmentation places
/// no boundary at `at`.
fn cuts_word(text: &str, at: usize, outside: Option<char>, word: fn(char) -> bool) -> bool {
    outside.is_some_and(word)
        && !text
            .split_word_bound_indices()
            .map(|(start, _)| start)
            .take_while(|start| *start <= at)
            .any(|start| start == at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `inner` and `outer` name the same thing at different lengths:
    /// the words of one contain the other's.
    fn nest(inner: &str, outer: &str) -> bool {
        let (inner, outer) = (word_set(inner), word_set(outer));
        inner.is_subset(&outer) || outer.is_subset(&inner)
    }

    fn whole(text: &str, name: &str) -> bool {
        text.match_indices(name)
            .any(|(from, _)| stands_as_words(text, from, from + name.len()))
    }

    #[test]
    fn bridge_spellings_nest_by_unicode_words() {
        // A name written against a particle or the next word in an unspaced
        // script is found and nests with its own spelling.
        for (text, name) in [
            ("マリア・ロペスはメトホルミンを始めた", "マリア・ロペス"),
            ("มาเรียเริ่มกินเมตฟอร์มินแล้ว", "มาเรีย"),
        ] {
            assert!(whole(text, name), "{name} in {text}");
            assert!(nest(name, name), "{name}");
        }
        assert!(!whole("Mariah started metformin", "Maria"));
        assert!(whole("Maria's chart", "Maria"));
        assert!(nest("Lena Brandt", "Dr. Lena Brandt"));
        assert!(!nest("Depot 4", "Depot 7"));
        assert!(!nest("Mariah", "Maria"));
    }

    #[test]
    fn a_word_continues_across_an_edge_only_through_the_characters_named() {
        let text = "work_from home";
        let (from, to) = (0, "work".len());
        assert!(stands_as_words(text, from, to));
        assert!(!stands_as_words_by(text, from, to, |ch| {
            ch.is_alphanumeric() || ch == '_'
        }));
    }

    #[test]
    fn word_ranges_cut_spaced_and_unspaced_text_at_the_same_boundaries() {
        let words = |text: &str| -> Vec<String> {
            word_ranges(text)
                .map(|range| text[range].to_owned())
                .collect()
        };
        assert_eq!(
            words("Maria's chart, K. Priya?"),
            ["Maria's", "chart", "K", "Priya"]
        );
        assert_eq!(words("ルフォを引き取った"), words("ルフォ を 引き取った"));
        assert_eq!(words("ルフォを")[0], "ルフォ");
    }

    #[test]
    fn words_are_case_folded() {
        assert_eq!(
            word_set("Ledger DB"),
            HashSet::from(["ledger".to_owned(), "db".to_owned()])
        );
    }
}
