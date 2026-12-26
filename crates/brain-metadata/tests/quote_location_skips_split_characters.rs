//! A quote is located at its first occurrence whose edges fall on grapheme
//! boundaries. An earlier occurrence that would split a character is skipped,
//! whatever the width of the quote's first character.

use brain_metadata::{CandidateRefusal, SourceSpan};

#[test]
fn a_skipped_occurrence_starting_with_a_multibyte_character_resumes_past_it() {
    // "Ñ" is two bytes; the first "Ñe" ends before a combining acute accent.
    let turn = "\u{d1}e\u{301} y \u{d1}e.";
    let quote = "\u{d1}e";
    let span = SourceSpan::locate(turn, quote).unwrap();
    assert_eq!(span.text(turn), Some(quote));
    let range = span.byte_range();
    assert_eq!(range.start as usize, turn.rfind(quote).unwrap());
}

#[test]
fn a_quote_found_only_inside_split_characters_is_absent() {
    assert_eq!(
        SourceSpan::locate("\u{d1}e\u{301} \u{d1}e\u{301}", "\u{d1}e"),
        Err(CandidateRefusal::QuoteAbsent)
    );
}
