//! Unit tests for the brain tantivy analyzer.

use std::collections::HashSet;

use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Schema, TEXT};
use tantivy::tokenizer::{TokenStream, Tokenizer};
use tantivy::{Index, TantivyDocument};

use super::{
    active_lexical_language, build_analyzer, is_unsegmented_script, lexical_query_terms,
    lexical_terms, BrainTokenizer, BRAIN_TOKENIZER_NAME,
};

#[test]
fn lexical_query_terms_sorted_distinct_and_unstemmed() {
    assert_eq!(
        lexical_query_terms("coffees AND tea"),
        ["and", "coffees", "tea"]
    );
    assert_eq!(
        lexical_query_terms("Running coffees AND tea NOT TEA"),
        ["and", "coffees", "not", "running", "tea"]
    );
}

#[test]
fn lexical_query_terms_drops_syntax() {
    assert_eq!(
        lexical_query_terms("coffee <3 /x/ subject_name:coffee"),
        ["3", "coffee", "subject_name", "x"]
    );
}

#[test]
fn lexical_query_terms_keeps_protected_tokens() {
    assert_eq!(
        lexical_query_terms("see ACME-1247 in brain_storage.arena and https://example.com/foo"),
        [
            "acme-1247",
            "and",
            "arena",
            "brain_storage",
            "brain_storage.arena",
            "https://example.com/foo",
            "in",
            "see"
        ]
    );
}

#[test]
fn lexical_query_terms_empty() {
    assert!(lexical_query_terms("").is_empty());
    assert!(lexical_query_terms(" \t\n").is_empty());
}

#[test]
fn lexical_query_terms_syntax_only() {
    assert!(lexical_query_terms(r#"<> / : () [] {} + - ^ ~ * ? ! " \ _ ."#).is_empty());
}

fn tokens(input: &str) -> Vec<String> {
    let mut tk = BrainTokenizer::new();
    let mut stream = tk.token_stream(input);
    let mut out = Vec::new();
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    out
}

#[test]
fn lowercase_and_stem_residue() {
    assert_eq!(tokens("Running Quickly"), vec!["run", "quick"]);
}

#[test]
fn preserves_url_token_verbatim() {
    let out = tokens("see https://example.com/foo for details");
    assert!(
        out.contains(&"https://example.com/foo".to_string()),
        "URL should survive verbatim, got {out:?}",
    );
    assert!(out.contains(&"see".to_string()));
    assert!(
        out.contains(&"detail".to_string()),
        "`details` should stem to `detail`"
    );
}

#[test]
fn preserves_code_id_lowercased() {
    let out = tokens("ticket ACME-1247 broke");
    assert!(
        out.contains(&"acme-1247".to_string()),
        "code ID should survive lowercased, got {out:?}",
    );
    // Plain residue words still stem.
    assert!(out.contains(&"ticket".to_string()));
    assert!(out.contains(&"broke".to_string()));
}

#[test]
fn preserves_dotted_identifier() {
    let out = tokens("call brain_storage.arena.Arena now");
    let set: HashSet<_> = out.iter().cloned().collect();
    assert!(
        set.contains("brain_storage.arena.arena"),
        "dotted identifier should survive (lowercased), got {out:?}",
    );
    assert!(set.contains("call"));
    assert!(set.contains("now"));
}

#[test]
fn no_stopword_removal() {
    let out = tokens("the quick brown fox");
    // All four tokens (stemmed) must be present — no stop-word filter.
    let set: HashSet<_> = out.iter().cloned().collect();
    assert!(set.contains("the"), "stop-word `the` must be preserved");
    assert!(set.contains("quick"));
    assert!(set.contains("brown"));
    assert!(set.contains("fox"));
}

#[test]
fn nfc_normalises_decomposed_form() {
    // U+0065 U+0301 (e + combining acute) -> "é" in NFC.
    let out = tokens("cafe\u{0301}");
    assert_eq!(out, vec!["café"]);
}

#[test]
fn register_overrides_default_through_writer() {
    // End-to-end smoke: register the analyzer on a fresh Index
    // under the literal name `"default"`, write a doc whose text
    // contains a protected token, then query for that token and
    // assert the doc matches. Verifies the override actually
    // routes through to the BM25 path.

    let mut sb = Schema::builder();
    let text_field = sb.add_text_field("text", TEXT);
    let schema = sb.build();

    let index = Index::create_in_ram(schema);
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    let mut writer = index
        .writer_with_num_threads(1, 50_000_000)
        .expect("index writer");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, "ticket ACME-1247 broke production");
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(&index, vec![text_field]);
    let q = qp.parse_query("acme-1247").expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(10).order_by_score())
        .expect("search");
    assert_eq!(
        top.len(),
        1,
        "exact-ID query for `acme-1247` must match the indexed doc; got {top:?}",
    );
}

#[test]
fn empty_input_yields_no_tokens() {
    assert!(tokens("").is_empty());
}

#[test]
fn whitespace_only_yields_no_tokens() {
    assert!(tokens("   \t  \n").is_empty());
}

// ---------------------------------------------------------------------------
// Unsegmented scripts. A run with no word delimiters becomes overlapping
// character bigrams, so a phrase is retrievable by any two-character stretch
// of itself.
// ---------------------------------------------------------------------------

fn tokens_for(language: &str, input: &str) -> Vec<String> {
    let mut tk = BrainTokenizer::for_language(language);
    let mut stream = tk.token_stream(input);
    let mut out = Vec::new();
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    out
}

#[test]
fn chinese_run_yields_overlapping_bigrams() {
    assert_eq!(
        tokens("北京大学"),
        vec!["北京", "京大", "大学"],
        "a Han run must be cut into overlapping bigrams, not kept whole"
    );
}

#[test]
fn japanese_run_yields_overlapping_bigrams_across_kana_and_han() {
    // Han and Kana are both unsegmented, so one stretch spans them.
    assert_eq!(
        tokens("日本語の勉強"),
        vec!["日本", "本語", "語の", "の勉", "勉強"]
    );
}

#[test]
fn thai_run_yields_overlapping_bigrams() {
    assert_eq!(tokens("กรุงเทพ"), vec!["กร", "รุ", "ุง", "งเ", "เท", "ทพ"]);
}

#[test]
fn korean_run_yields_overlapping_bigrams() {
    assert_eq!(tokens("서울특별시"), vec!["서울", "울특", "특별", "별시"]);
}

#[test]
fn single_unsegmented_character_is_emitted_alone() {
    assert_eq!(
        tokens("年"),
        vec!["年"],
        "a one-character run must still be retrievable"
    );
}

#[test]
fn mixed_script_run_splits_at_every_script_boundary() {
    // `2024年5月` is one `[\p{L}\p{N}]+` match: Han ideographs are word
    // characters, so the digits abut them with no boundary. The run is split
    // at each boundary between an unsegmented script and a delimited one.
    assert_eq!(tokens("2024年5月"), vec!["2024", "年", "5", "月"]);
}

#[test]
fn mixed_latin_and_unsegmented_run_stems_only_the_latin_stretch() {
    assert_eq!(
        tokens("studies日本語"),
        vec!["studi", "日本", "本語"],
        "the Latin stretch stems; the unsegmented stretch is bigrammed verbatim"
    );
}

#[test]
fn unsegmented_bigrams_are_identical_under_every_stemming_language() {
    // The bigram path takes no stemmer: no language's morphology reaches an
    // unsegmented token.
    let under_english = tokens_for("english", "北京大学");
    let under_turkish = tokens_for("turkish", "北京大学");
    let under_none = tokens_for("none", "北京大学");
    assert_eq!(under_english, vec!["北京", "京大", "大学"]);
    assert_eq!(under_english, under_turkish);
    assert_eq!(under_english, under_none);
}

#[test]
fn unsegmented_positions_are_consecutive() {
    // Query-side bigrams match as a phrase over consecutive positions, so the
    // index side must not leave gaps.
    let mut tk = BrainTokenizer::new();
    let mut stream = tk.token_stream("2024年5月の日本語");
    let mut positions = Vec::new();
    while stream.advance() {
        positions.push(stream.token().position);
    }
    let expected: Vec<usize> = (0..positions.len()).collect();
    assert_eq!(positions, expected, "positions must be gapless and ordered");
}

#[test]
fn script_classification_covers_the_unsegmented_set() {
    for ch in ['中', '語', 'の', 'ア', '한', '글', 'ก', 'ລ', 'ក', 'မ'] {
        assert!(
            is_unsegmented_script(ch),
            "{ch} is written without word delimiters"
        );
    }
    for ch in ['a', 'Z', '7', 'é', 'ж', 'α', 'ا', 'अ'] {
        assert!(
            !is_unsegmented_script(ch),
            "{ch} belongs to a delimited script"
        );
    }
}

// ---------------------------------------------------------------------------
// Stemming language. Configured process-wide as `[retrieval]
// lexical_language`; `"none"` and any unsupported name stem nothing.
// ---------------------------------------------------------------------------

#[test]
fn no_stem_language_keeps_the_surface_form() {
    assert_eq!(
        tokens_for("none", "Running Quickly"),
        vec!["running", "quickly"]
    );
}

#[test]
fn configured_language_stems_in_that_language() {
    // French: "chevaux" is reduced by the French stemmer and left whole by
    // the English one.
    let french = tokens_for("french", "chevaux");
    let english = tokens_for("english", "chevaux");
    assert_ne!(
        french, english,
        "the configured language must select the stemmer, got {french:?} / {english:?}"
    );
}

#[test]
fn unsupported_language_name_stems_nothing() {
    assert_eq!(
        tokens_for("klingon", "Running Quickly"),
        vec!["running", "quickly"],
        "an unrecognised language must not fall back to another language's morphology"
    );
}

#[test]
fn active_language_is_the_canonical_name() {
    // The process default; recorded in lexical index commit payloads.
    assert_eq!(active_lexical_language(), "english");
}

// ---------------------------------------------------------------------------
// Index side and query side. Both resolve the analyzer from the index's
// tokenizer manager, so a query run is cut into the terms the index holds.
// ---------------------------------------------------------------------------

#[test]
fn registered_analyzer_matches_the_index_side_tokenisation() {
    let mut sb = Schema::builder();
    let text_field = sb.add_text_field("text", TEXT);
    let schema = sb.build();
    let index = Index::create_in_ram(schema);
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let _ = text_field;

    let mut registered = index
        .tokenizers()
        .get(BRAIN_TOKENIZER_NAME)
        .expect("brain analyzer is registered under the default name");

    for input in [
        "2024年5月の日本語",
        "Running Quickly",
        "ticket ACME-1247 broke",
        "กรุงเทพ",
        "see https://example.com/foo now",
        "Joanna's favorite movie",
        "Joanna\u{2019}s favorite movie",
    ] {
        let mut stream = registered.token_stream(input);
        let mut query_side = Vec::new();
        while stream.advance() {
            query_side.push(stream.token().text.clone());
        }
        assert_eq!(
            query_side,
            lexical_terms(input),
            "query-side and index-side terms must agree for {input:?}"
        );
    }
}

#[test]
fn japanese_phrase_is_retrievable_by_a_substring_of_itself() {
    let mut sb = Schema::builder();
    let text_field = sb.add_text_field("text", TEXT);
    let schema = sb.build();

    let index = Index::create_in_ram(schema);
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    let mut writer = index
        .writer_with_num_threads(1, 50_000_000)
        .expect("index writer");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, "明日は日本語の勉強をします");
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(&index, vec![text_field]);

    // A substring of the indexed run, which shares no whitespace boundary
    // with it: reachable only because both sides are bigrammed.
    let q = qp.parse_query("日本語").expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(10).order_by_score())
        .expect("search");
    assert_eq!(
        top.len(),
        1,
        "a substring query must reach the indexed Japanese phrase; got {top:?}"
    );

    // A run of the same characters in an order the document does not contain
    // must not match: bigrams are ordered, not a bag of characters.
    let q = qp.parse_query("語日本").expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(10).order_by_score())
        .expect("search");
    assert!(
        top.is_empty(),
        "a reordered run must not match; got {top:?}"
    );
}

#[test]
fn dotted_parts_use_standalone_analysis_and_share_the_whole_position() {
    let mut tokenizer = BrainTokenizer::for_language("english");
    for (input, expected) in [
        (
            "end_of.Day it",
            &[(0, "end_of.day"), (0, "end_of"), (1, "day"), (2, "it")][..],
        ),
        (
            "running_jobs.list",
            &[(0, "running_jobs.list"), (0, "running_jobs"), (1, "list")],
        ),
        ("_foo.bar", &[(0, "_foo.bar"), (0, "foo"), (1, "bar")]),
    ] {
        let mut stream = tokenizer.token_stream(input);
        let mut actual = Vec::new();
        while stream.advance() {
            let token = stream.token();
            actual.push((token.position, token.text.clone()));
        }
        let actual: Vec<_> = actual
            .iter()
            .map(|(position, text)| (*position, text.as_str()))
            .collect();
        assert_eq!(actual, expected, "{input}");
    }
}

#[test]
fn dotted_parts_match_adjacent_phrases_and_the_whole_identifier() {
    let mut schema = Schema::builder();
    let text_field = schema.add_text_field("text", TEXT);
    let index = Index::create_in_ram(schema.build());
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    let mut writer = index
        .writer_with_num_threads(1, 50_000_000)
        .expect("index writer");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, "I like cats.Dogs bark.");
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let parser = QueryParser::for_index(&index, vec![text_field]);
    for phrase in [r#""like cats""#, r#""dogs bark""#, r#""cats.dogs""#] {
        let query = parser.parse_query(phrase).expect("parse query");
        let hits = searcher
            .search(&query, &TopDocs::with_limit(10).order_by_score())
            .expect("search");
        assert_eq!(hits.len(), 1, "{phrase}");
    }
}

#[test]
fn latin_query_still_matches_through_stemming() {
    let mut sb = Schema::builder();
    let text_field = sb.add_text_field("text", TEXT);
    let schema = sb.build();

    let index = Index::create_in_ram(schema);
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    let mut writer = index
        .writer_with_num_threads(1, 50_000_000)
        .expect("index writer");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, "she was running quickly");
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(&index, vec![text_field]);
    let q = qp.parse_query("run").expect("parse query");
    let top = searcher
        .search(&q, &TopDocs::with_limit(10).order_by_score())
        .expect("search");
    assert_eq!(
        top.len(),
        1,
        "an inflected Latin query must still reach its stem; got {top:?}"
    );
}

#[test]
fn mixed_script_document_is_reachable_by_either_side_of_the_boundary() {
    let mut sb = Schema::builder();
    let text_field = sb.add_text_field("text", TEXT);
    let schema = sb.build();

    let index = Index::create_in_ram(schema);
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());

    let mut writer = index
        .writer_with_num_threads(1, 50_000_000)
        .expect("index writer");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, "リリースは2024年5月です");
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");

    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(&index, vec![text_field]);

    for probe in ["2024", "2024年", "5月です", "リリース"] {
        let q = qp.parse_query(probe).expect("parse query");
        let top = searcher
            .search(&q, &TopDocs::with_limit(10).order_by_score())
            .expect("search");
        assert_eq!(top.len(), 1, "{probe} must reach the document; got {top:?}");
    }
}

// ---------------------------------------------------------------------------
// Unicode word boundaries (UAX #29 WB6/WB7, WB11/WB12).
// ---------------------------------------------------------------------------

#[test]
fn a_possessive_is_one_word_stemmed_to_its_owner() {
    assert_eq!(
        tokens_for("english", "Joanna's favorite movie"),
        ["joanna", "favorit", "movi"]
    );
    assert_eq!(
        tokens_for("english", "Joanna\u{2019}s favorite movie"),
        ["joanna", "favorit", "movi"],
        "a typographic apostrophe reads as the ASCII one"
    );
}

#[test]
fn query_terms_keep_a_possessive_whole() {
    let terms = lexical_query_terms("Joanna's favorite movie");
    assert_eq!(terms, ["favorite", "joanna's", "movie"]);
    assert!(!terms.contains(&"s".to_owned()), "{terms:?}");
    assert_eq!(
        lexical_query_terms("Joanna\u{2019}s"),
        ["joanna's"],
        "every apostrophe form is indexed as U+0027"
    );
}

#[test]
fn letters_join_across_an_apostrophe_or_middle_dot_but_not_a_colon() {
    assert_eq!(tokens_for("none", "l'eau don't"), ["l'eau", "don't"]);
    assert_eq!(
        tokens_for("none", "col\u{00B7}lecció"),
        ["col\u{00B7}lecció"]
    );
    assert_eq!(tokens_for("none", "time:noon"), ["time", "noon"]);
}

#[test]
fn digits_join_across_a_numeric_separator() {
    assert_eq!(
        tokens_for("none", "3.5 kg of 1,000"),
        ["3.5", "kg", "of", "1,000"]
    );
}

#[test]
fn a_separator_at_a_word_edge_or_between_kinds_breaks_the_word() {
    assert_eq!(
        tokens_for("none", "the students' books"),
        ["the", "students", "books"]
    );
    assert_eq!(tokens_for("none", "Joanna 's"), ["joanna", "s"]);
    assert_eq!(tokens_for("none", "v'2 7'x"), ["v", "2", "7", "x"]);
    assert_eq!(tokens_for("none", "end. Start"), ["end", "start"]);
    assert_eq!(tokens_for("none", "a''b"), ["a", "b"]);
}

#[test]
fn an_unsegmented_run_never_joins_across_an_apostrophe() {
    assert_eq!(tokens_for("none", "東京's"), ["東京", "s"]);
}

#[test]
fn case_fold_is_unicode_full_case_folding_with_dotted_capital_i_as_i() {
    use std::collections::HashMap;

    fn scalar(hex: &str) -> char {
        char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap()
    }

    let mut folds = HashMap::new();
    for line in include_str!("CaseFolding.txt").lines() {
        let entry = line.split('#').next().unwrap().trim();
        if entry.is_empty() {
            continue;
        }
        let mut fields = entry.split(';').map(str::trim);
        let source = scalar(fields.next().unwrap());
        let status = fields.next().unwrap();
        if matches!(status, "C" | "F") {
            let mapping: String = fields
                .next()
                .unwrap()
                .split_ascii_whitespace()
                .map(scalar)
                .collect();
            assert!(folds.insert(source, mapping).is_none());
        }
    }
    assert_eq!(
        folds.insert('İ', "i".to_owned()).as_deref(),
        Some("i\u{307}")
    );

    for ch in '\0'..=char::MAX {
        let mut utf8 = [0; 4];
        let original = ch.encode_utf8(&mut utf8);
        let expected = folds.get(&ch).map_or(&*original, String::as_str);
        assert_eq!(
            super::case_fold(original),
            expected,
            "U+{:04X}",
            u32::from(ch)
        );
    }
}

#[test]
fn overlong_multibyte_word_chunks_reassemble_the_folded_word() {
    let input = "ᚠß".repeat(20_000);
    let mut tokenizer = BrainTokenizer::for_language("none");
    let mut stream = tokenizer.token_stream(&input);
    let mut joined = String::new();
    let mut position = 0;
    while stream.advance() {
        let token = stream.token();
        assert!(token.text.len() <= super::MAX_TOKEN_LEN);
        assert_eq!(token.position, position);
        joined.push_str(&token.text);
        position += 1;
    }
    assert!(position > 1);
    assert_eq!(joined, "ᚠss".repeat(20_000));
}

#[test]
fn overlong_dotted_identifier_chunks_and_parts_are_ordered() {
    let identifier = format!("alpha.{}", "b".repeat(70_000));
    let input = format!("{identifier} tail");
    let mut tokenizer = BrainTokenizer::for_language("none");
    let mut stream = tokenizer.token_stream(&input);
    let mut previous_position = 0;
    let mut first_part_position = None;
    let mut tail_position = None;
    let mut whole_chunks = Vec::new();
    let whole_prefix_end = identifier.floor_char_boundary(super::MAX_TOKEN_LEN);
    let whole_prefix = &identifier[..whole_prefix_end];
    let whole_suffix = &identifier[whole_prefix_end..];

    while stream.advance() {
        let token = stream.token();
        assert!(token.text.len() <= super::MAX_TOKEN_LEN);
        assert!(token.position >= previous_position);
        previous_position = token.position;
        match token.text.as_str() {
            "alpha" => first_part_position = Some(token.position),
            "tail" => tail_position = Some(token.position),
            text if text == whole_prefix || text == whole_suffix => {
                whole_chunks.push(token.position);
            }
            _ => {}
        }
    }
    let start = first_part_position.expect("first identifier part");
    assert_eq!(whole_chunks, [start, start + 1]);
    assert!(tail_position.expect("term after identifier") > start + 1);
}
