//! Deep analyzer tests: the terms the Brain lexical analyzer emits for text
//! that sits at the edge of what it was written for.
//!
//! Guarantees this file proves (or, for an `#[ignore = "bug: …"]` test,
//! states as the correct behaviour the code does not yet have):
//!
//! - `token_length`: no emitted term is longer than tantivy's
//!   `MAX_TOKEN_LEN`, so the index can hold every term the analyzer emits,
//!   and the ordinary words around an over-long token are still emitted.
//! - `scripts`: halfwidth and fullwidth compatibility forms analyse to the
//!   same terms as their normal-width forms, halfwidth katakana are cut into
//!   bigrams like fullwidth katakana, and the ideographic iteration mark
//!   stays inside the Han run it repeats.
//! - `case`: a cased word and its case-folded spelling analyse to the same
//!   terms (dotted capital I, sharp s, final sigma).
//! - `joiners`: a zero-width joiner or non-joiner inside a word does not
//!   split it, and a sentence that lacks a space after its full stop still
//!   yields each of its words.
//!
//! The oracle is always the analyzer's own output for the other spelling:
//! two spellings of one word match in the index exactly when their term
//! sequences are equal (or one is a contiguous run of the other).

use brain_index::tantivy_shard::BrainTokenizer;
use brain_index::{is_unsegmented_script, lexical_terms};
use tantivy::tokenizer::{TokenStream, Tokenizer, MAX_TOKEN_LEN};

/// The terms `text` analyses to under an explicit stemming language.
fn terms_in(language: &str, text: &str) -> Vec<String> {
    let mut tokenizer = BrainTokenizer::for_language(language);
    let mut stream = tokenizer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    out
}

/// Whether `needle` occurs as a contiguous run of `haystack`: a query whose
/// terms are such a run matches the document as a phrase.
fn contains_run(haystack: &[String], needle: &[String]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

mod token_length {
    use super::*;

    /// Bytes past tantivy's per-token cap.
    const OVER_LONG: usize = 70_000;

    fn over_long_url() -> String {
        format!("https://example.com/{}", "a".repeat(OVER_LONG))
    }

    #[test]
    fn no_term_emitted_for_an_over_long_url_exceeds_max_token_len() {
        let text = format!("see {} now", over_long_url());
        let terms = lexical_terms(&text);
        let longest = terms.iter().map(String::len).max().unwrap_or(0);
        assert!(
            longest <= MAX_TOKEN_LEN,
            "every emitted term fits the index; the longest is {longest} bytes"
        );
    }

    #[test]
    fn no_term_emitted_for_an_over_long_word_exceeds_max_token_len() {
        let text = format!("before {} after", "q".repeat(OVER_LONG));
        for language in ["english", "none"] {
            let terms = terms_in(language, &text);
            let longest = terms.iter().map(String::len).max().unwrap_or(0);
            assert!(
                longest <= MAX_TOKEN_LEN,
                "{language}: every emitted term fits the index; the longest is {longest} bytes"
            );
        }
    }

    #[test]
    fn the_words_around_an_over_long_token_are_still_emitted() {
        let text = format!(
            "zebra {} quilt {} marsh",
            over_long_url(),
            "q".repeat(OVER_LONG)
        );
        let terms = lexical_terms(&text);
        for word in ["zebra", "quilt", "marsh"] {
            assert!(
                terms.iter().any(|term| term == word),
                "{word} is emitted next to the over-long tokens: {:?}",
                terms
                    .iter()
                    .map(|term| term.chars().take(24).collect::<String>())
                    .collect::<Vec<_>>()
            );
        }
    }
}

mod scripts {
    use super::*;

    #[test]
    fn fullwidth_katakana_is_cut_into_overlapping_bigrams() {
        assert_eq!(lexical_terms("カタカナ"), ["カタ", "タカ", "カナ"]);
        assert!(contains_run(
            &lexical_terms("カタカナ"),
            &lexical_terms("タカ")
        ));
    }

    #[test]
    fn halfwidth_katakana_is_an_unsegmented_script() {
        for ch in "ｶﾀｶﾅ".chars() {
            assert!(is_unsegmented_script(ch), "{ch:?} is unsegmented");
        }
    }

    #[test]
    fn a_halfwidth_katakana_run_is_reachable_by_a_two_character_substring() {
        let document = lexical_terms("ｶﾀｶﾅ");
        let query = lexical_terms("ﾀｶ");
        assert!(
            contains_run(&document, &query),
            "query {query:?} is a run of document {document:?}"
        );
    }

    #[test]
    fn halfwidth_and_fullwidth_katakana_analyse_alike() {
        assert_eq!(lexical_terms("ｶﾀｶﾅ"), lexical_terms("カタカナ"));
    }

    #[test]
    fn fullwidth_latin_analyses_like_normal_width_latin() {
        assert_eq!(lexical_terms("ＡＢＣ"), lexical_terms("abc"));
        assert_eq!(lexical_terms("ＡＢＣ"), ["abc"]);
    }

    #[test]
    fn the_iteration_mark_stays_inside_its_han_run() {
        assert!(is_unsegmented_script('々'));
        assert_eq!(lexical_terms("人々"), ["人々"]);
    }
}

mod case {
    use super::*;

    #[test]
    fn dotted_capital_i_folds_to_plain_i() {
        for language in ["english", "turkish"] {
            assert_eq!(
                terms_in(language, "İstanbul"),
                terms_in(language, "istanbul"),
                "{language}"
            );
        }
    }

    #[test]
    fn sharp_s_folds_to_ss_in_every_language() {
        for language in ["english", "none"] {
            assert_eq!(
                terms_in(language, "Straße"),
                terms_in(language, "strasse"),
                "{language}"
            );
        }
    }

    #[test]
    fn the_german_stemmer_reads_sharp_s_as_ss() {
        assert_eq!(terms_in("german", "Straße"), terms_in("german", "strasse"));
    }

    #[test]
    fn a_capital_final_sigma_folds_like_the_lowercase_word() {
        for language in ["english", "none"] {
            assert_eq!(
                terms_in(language, "ΟΔΟΣ"),
                terms_in(language, "οδος"),
                "{language}"
            );
        }
    }

    #[test]
    fn plain_ascii_case_is_folded() {
        assert_eq!(terms_in("none", "ZeBrA"), terms_in("none", "zebra"));
        assert_eq!(
            terms_in("english", "RUNNING"),
            terms_in("english", "running")
        );
    }
}

mod joiners {
    use super::*;

    /// Persian "I want", written with the zero-width non-joiner it takes.
    const PERSIAN_WITH_ZWNJ: &str = "می\u{200C}خواهم";
    const PERSIAN_JOINED: &str = "میخواهم";

    #[test]
    fn a_zero_width_non_joiner_does_not_split_a_word() {
        assert_eq!(
            lexical_terms(PERSIAN_WITH_ZWNJ),
            lexical_terms(PERSIAN_JOINED)
        );
        assert_eq!(lexical_terms(PERSIAN_WITH_ZWNJ).len(), 1);
    }

    #[test]
    fn a_zero_width_joiner_does_not_split_a_word() {
        assert_eq!(lexical_terms("क्\u{200D}ष"), lexical_terms("क्ष"));
        assert_eq!(lexical_terms("क्\u{200D}ष").len(), 1);
    }

    #[test]
    fn a_missing_space_after_a_full_stop_still_yields_each_word() {
        let document = lexical_terms("I like cats.Dogs bark.");
        for word in ["cats", "dogs"] {
            let query = lexical_terms(word);
            assert!(
                contains_run(&document, &query),
                "{word} ({query:?}) is found in {document:?}"
            );
        }
    }

    #[test]
    fn a_word_after_an_unspaced_full_stop_is_reachable_by_itself() {
        let document = lexical_terms("We met at the end_of.Day it rained.");
        let query = lexical_terms("day");
        assert!(
            contains_run(&document, &query),
            "day ({query:?}) is found in {document:?}"
        );
    }

    #[test]
    fn a_dotted_identifier_with_a_space_after_it_stays_whole() {
        let document = lexical_terms("call brain_storage.open then stop");
        assert!(document.iter().any(|term| term == "brain_storage.open"));
        assert!(contains_run(&document, &lexical_terms("then")));
    }
}
