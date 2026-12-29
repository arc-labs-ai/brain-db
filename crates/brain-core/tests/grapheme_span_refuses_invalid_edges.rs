//! A byte span stands on grapheme boundaries only when it is ordered and both
//! edges are character boundaries inside the text; any other span is refused,
//! never a panic, and never stands as whole words.

use brain_core::{on_grapheme_boundaries, stands_as_words};

#[test]
fn a_reversed_span_is_refused_even_between_boundaries() {
    assert!(!on_grapheme_boundaries("ab", 2, 1));
    assert!(!stands_as_words("a b", 2, 1));
    assert!(on_grapheme_boundaries("ab", 1, 1));
}

#[test]
fn an_edge_inside_a_character_or_past_the_text_is_refused() {
    // "é" precomposed is two bytes: offset 1 is inside it.
    assert!(!on_grapheme_boundaries("\u{e9}", 0, 1));
    assert!(!on_grapheme_boundaries("\u{e9}", 1, 2));
    assert!(!stands_as_words("x \u{e9}", 3, 4));
    assert!(!on_grapheme_boundaries("ab", 0, 3));
    assert!(!on_grapheme_boundaries("ab", 3, 3));
    assert!(on_grapheme_boundaries("\u{e9}", 0, 2));
}
