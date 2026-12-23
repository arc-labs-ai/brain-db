//! Brain-side tantivy analyzer.
//!
//! The pipeline:
//!
//! 1. Unicode NFC normalisation.
//! 2. Lowercase (Unicode-aware).
//! 3. Sublanguage preservation — URL, ticket-style code IDs, and
//!    dot/underscore-joined identifiers survive as single tokens.
//! 4. Generic tokenisation of the residue, by script:
//!    - words are cut at Unicode word boundaries (UAX #29): letters joined
//!      by an apostrophe, a full stop or a middle dot (`Joanna's`, `l'eau`)
//!      and digits joined by a separator (`3.5`, `1,000`) stay one word, and
//!      every apostrophe form is indexed as U+0027;
//!    - a run in a whitespace-delimited script becomes one token, stemmed
//!      in the configured language;
//!    - a run in an unsegmented script (see [`is_unsegmented_script`])
//!      becomes overlapping character bigrams, never stemmed.
//! 5. NO stop-word removal.
//!
//! Registered on each per-shard [`tantivy::Index`] under the name
//! [`BRAIN_TOKENIZER_NAME`] (`"default"`), so the `TEXT` fields
//! pick it up automatically. Query parsing runs through the same
//! registration, so a query is cut into the terms the index holds: an
//! unsegmented query run becomes the same bigram sequence and matches as
//! a phrase over consecutive positions.
//!
//! Stemming language is the process-wide `[retrieval] lexical_language`
//! setting; `"none"` indexes every word token in its lowercased surface
//! form. Bigram tokens are never stemmed in any language.

use std::sync::{Arc, LazyLock};

use regex::Regex;
use rust_stemmers::{Algorithm, Stemmer};
use tantivy::tokenizer::{TextAnalyzer, Token, TokenStream, Tokenizer};
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

mod noun_stems;
mod person_deixis;
mod reference_words;

pub use noun_stems::noun_stems;
pub use person_deixis::{GrammaticalPerson, PersonDeixis};
pub use reference_words::ReferenceWords;

/// Registered analyzer for both lexical schemas' `TEXT` fields.
pub const BRAIN_TOKENIZER_NAME: &str = "default";

/// `\bhttps?://\S+`.
const URL_RE: &str = r"\bhttps?://\S+";

/// Ticket-style code IDs (uppercase prefix + dash + digits) —
/// matches `ACME-1247`. Case is preserved at match time; we
/// lowercase before emission.
const CODE_ID_RE: &str = r"\b[A-Za-z][A-Za-z0-9]+-\d+\b";

/// Identifiers with an internal `.` or `_` separator. Matches
/// `brain_storage`, `foo.bar.baz`, `module.fn`. Plain English
/// words DON'T match (no internal separator) so they fall
/// through to the residue path and get stemmed.
const DOTTED_ID_RE: &str = r"\b[a-zA-Z_][a-zA-Z0-9_]*[._][a-zA-Z0-9_.]+\b";

/// Alphanumeric-run regex for residue (between protected matches).
/// `\p{L}` = letter, `\p{M}` = combining mark, `\p{N}` = number. One match
/// is a run of adjacent letters, marks and digits in any script; the script
/// split inside a match is what decides how many tokens it yields. Combining
/// marks belong to the run they attach to, so the vowel signs and tone marks
/// that carry Thai, Lao, Khmer and Myanmar words stay with their base
/// characters.
const WORD_RE: &str = r"[\p{L}\p{M}\p{N}]+";

/// Single combined regex over the three protected patterns.
///
/// Compiled once for the process. Both patterns are static literals,
/// so every `BrainTokenizer` would otherwise compile byte-identical
/// automata; the compile is milliseconds and the analyzer is built on
/// the synchronous write path, where it dominated apply latency.
static PROTECTED_REGEX: LazyLock<Arc<Regex>> = LazyLock::new(|| {
    Arc::new(
        Regex::new(&format!("(?:{URL_RE})|(?:{CODE_ID_RE})|(?:{DOTTED_ID_RE})"))
            .expect("invariant: protected regex is a static literal"),
    )
});

/// Residue word regex, compiled once for the process for the same
/// reason as [`PROTECTED_REGEX`].
static WORD_REGEX: LazyLock<Arc<Regex>> = LazyLock::new(|| {
    Arc::new(Regex::new(WORD_RE).expect("invariant: word regex is a static literal"))
});

/// Canonical name of the no-stemming mode.
const NO_STEMMING: &str = "none";

/// Snowball stemming languages the analyzer accepts, by the name an
/// operator writes in `[retrieval] lexical_language`. `"none"` is
/// accepted too and selects no stemming.
const STEMMING_LANGUAGES: &[(&str, Algorithm)] = &[
    ("arabic", Algorithm::Arabic),
    ("danish", Algorithm::Danish),
    ("dutch", Algorithm::Dutch),
    ("english", Algorithm::English),
    ("finnish", Algorithm::Finnish),
    ("french", Algorithm::French),
    ("german", Algorithm::German),
    ("greek", Algorithm::Greek),
    ("hungarian", Algorithm::Hungarian),
    ("italian", Algorithm::Italian),
    ("norwegian", Algorithm::Norwegian),
    ("portuguese", Algorithm::Portuguese),
    ("romanian", Algorithm::Romanian),
    ("russian", Algorithm::Russian),
    ("spanish", Algorithm::Spanish),
    ("swedish", Algorithm::Swedish),
    ("tamil", Algorithm::Tamil),
    ("turkish", Algorithm::Turkish),
];

/// Resolve a configured language name to its canonical spelling and
/// stemmer. An unrecognised name resolves to no stemming: word tokens
/// keep their lowercased surface form rather than being rewritten by the
/// morphology of a language the operator did not ask for.
fn resolve_language(name: &str) -> (&'static str, Option<Algorithm>) {
    let wanted = name.trim().to_ascii_lowercase();
    if wanted == NO_STEMMING {
        return (NO_STEMMING, None);
    }
    for (canonical, algo) in STEMMING_LANGUAGES {
        if *canonical == wanted {
            return (canonical, Some(*algo));
        }
    }
    (NO_STEMMING, None)
}

/// Process-wide language, resolved once from `[retrieval] lexical_language`.
static ACTIVE_LANGUAGE: LazyLock<(&'static str, Option<Algorithm>)> = LazyLock::new(|| {
    let configured = brain_core::RetrievalTuning::active()
        .lexical_language
        .clone();
    let resolved = resolve_language(&configured);
    if resolved.0 == NO_STEMMING && configured.trim().to_ascii_lowercase() != NO_STEMMING {
        tracing::warn!(
            configured = %configured,
            "lexical_language is not a supported stemming language; word tokens are indexed unstemmed"
        );
    }
    resolved
});

/// Canonical name of the stemming language this process indexes and
/// queries with — one of the names in `[retrieval] lexical_language`, or
/// `"none"`. Rebuild lexical indexes and postings when this setting changes.
#[must_use]
pub fn active_lexical_language() -> &'static str {
    ACTIVE_LANGUAGE.0
}

/// True for a character in a script that does not delimit words with
/// spaces: Han (including the ideograph extensions and compatibility
/// blocks), Hiragana, Katakana, Hangul, Thai, Lao, Khmer and Myanmar.
///
/// Text in these scripts is indexed as overlapping character bigrams, so
/// a phrase is retrievable by any two-character stretch of itself. Every
/// other script is indexed one token per alphanumeric run.
#[must_use]
pub fn is_unsegmented_script(ch: char) -> bool {
    matches!(ch as u32,
        // Han
        0x3400..=0x4DBF      // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF    // CJK Unified Ideographs
        | 0xF900..=0xFAFF    // CJK Compatibility Ideographs
        | 0x20000..=0x323AF  // Extensions B-I and the compatibility supplement
        // Kana
        | 0x3040..=0x309F    // Hiragana
        | 0x30A0..=0x30FF    // Katakana
        | 0x31F0..=0x31FF    // Katakana Phonetic Extensions
        // Hangul
        | 0x1100..=0x11FF    // Hangul Jamo
        | 0x3130..=0x318F    // Hangul Compatibility Jamo
        | 0xA960..=0xA97F    // Hangul Jamo Extended-A
        | 0xAC00..=0xD7FF    // Hangul Syllables and Jamo Extended-B
        // Southeast Asian abugidas
        | 0x0E00..=0x0E7F    // Thai
        | 0x0E80..=0x0EFF    // Lao
        | 0x1780..=0x17FF    // Khmer
        | 0x1000..=0x109F    // Myanmar
        | 0xA9E0..=0xA9FF    // Myanmar Extended-B
        | 0xAA60..=0xAA7F    // Myanmar Extended-A
    )
}

/// Brain analyzer.
///
/// `Clone` so tantivy can hand out one instance per
/// `token_stream` call without rebuilding regexes — the inner
/// `Arc<Regex>` makes that cheap.
#[derive(Clone)]
pub struct BrainTokenizer {
    protected: Arc<Regex>,
    word: Arc<Regex>,
    stemmer_algo: Option<Algorithm>,
}

impl BrainTokenizer {
    /// Analyzer for the process-wide `[retrieval] lexical_language`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            protected: Arc::clone(&PROTECTED_REGEX),
            word: Arc::clone(&WORD_REGEX),
            stemmer_algo: ACTIVE_LANGUAGE.1,
        }
    }

    /// Analyzer for an explicit stemming language. `"none"`, and any name
    /// that is not a supported language, stems nothing.
    #[must_use]
    pub fn for_language(language: &str) -> Self {
        Self {
            protected: Arc::clone(&PROTECTED_REGEX),
            word: Arc::clone(&WORD_REGEX),
            stemmer_algo: resolve_language(language).1,
        }
    }
}

impl Default for BrainTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for BrainTokenizer {
    type TokenStream<'a> = BrainTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        // Step 1: NFC normalisation. Allocates a new String;
        // the resulting offsets refer into the normalised buffer.
        // We use those offsets in the emitted Token so call sites
        // that read offsets get consistent positions w.r.t. the
        // analyzed text.
        let normalized: String = text.nfc().collect();

        let mut tokens: Vec<Token> = Vec::new();
        let stemmer = self.stemmer_algo.map(Stemmer::create);
        let mut last_end = 0usize;
        let mut position: u32 = 0;

        for m in self.protected.find_iter(&normalized) {
            if m.start() > last_end {
                emit_residue(
                    &normalized[last_end..m.start()],
                    last_end,
                    &self.word,
                    stemmer.as_ref(),
                    &mut tokens,
                    &mut position,
                );
            }
            tokens.push(Token {
                position: position as usize,
                offset_from: m.start(),
                offset_to: m.end(),
                text: m.as_str().to_lowercase(),
                position_length: 1,
            });
            position = position.saturating_add(1);
            last_end = m.end();
        }
        if last_end < normalized.len() {
            emit_residue(
                &normalized[last_end..],
                last_end,
                &self.word,
                stemmer.as_ref(),
                &mut tokens,
                &mut position,
            );
        }

        BrainTokenStream { tokens, cursor: 0 }
    }
}

fn emit_residue(
    text: &str,
    offset_base: usize,
    word_re: &Regex,
    stemmer: Option<&Stemmer>,
    out: &mut Vec<Token>,
    position: &mut u32,
) {
    for (start, end) in word_spans(text, word_re) {
        emit_run(
            &text[start..end],
            offset_base + start,
            stemmer,
            out,
            position,
        );
    }
}

/// Byte spans of the words of `text`: runs of letters, marks and digits,
/// joined across one mid-word separator where Unicode word segmentation
/// (UAX #29 WB6/WB7 and WB11/WB12) places no boundary — a letter, then
/// MidLetter, MidNumLet or Single_Quote, then a letter; or a digit, then
/// MidNum, MidNumLet or Single_Quote, then a digit. A run in an unsegmented
/// script is never joined, since it is cut into bigrams rather than words.
/// The colon forms of MidLetter are tailored out: a colon separates words,
/// as it separates a field from its value in a lexical query.
fn word_spans<'t>(text: &'t str, word_re: &'t Regex) -> impl Iterator<Item = (usize, usize)> + 't {
    let mut runs = word_re.find_iter(text).peekable();
    std::iter::from_fn(move || {
        let first = runs.next()?;
        let (start, mut end) = (first.start(), first.end());
        while let Some(next) = runs.peek() {
            let mut between = text[end..next.start()].chars();
            let joined = match (between.next(), between.next()) {
                (Some(mid), None) => joins_word(&text[start..end], mid, next.as_str()),
                _ => false,
            };
            if !joined {
                break;
            }
            end = next.end();
            runs.next();
        }
        Some((start, end))
    })
}

/// Whether `mid` continues the word ending `before` into the run `after`.
fn joins_word(before: &str, mid: char, after: &str) -> bool {
    let Some(last) = before.chars().rev().find(|ch| !is_combining_mark(*ch)) else {
        return false;
    };
    let Some(first) = after.chars().next() else {
        return false;
    };
    let letter = |ch: char| ch.is_alphabetic() && !is_unsegmented_script(ch);
    if letter(last) && letter(first) {
        return is_mid_letter(mid) || is_mid_num_let(mid);
    }
    if last.is_numeric() && first.is_numeric() {
        return is_mid_num(mid) || is_mid_num_let(mid);
    }
    false
}

/// UAX #29 MidLetter without its colon forms.
fn is_mid_letter(ch: char) -> bool {
    matches!(
        ch,
        '\u{00B7}' | '\u{0387}' | '\u{055F}' | '\u{05F4}' | '\u{2027}'
    )
}

/// UAX #29 MidNumLet and Single_Quote.
fn is_mid_num_let(ch: char) -> bool {
    is_apostrophe(ch) || matches!(ch, '.' | '\u{2024}' | '\u{FE52}' | '\u{FF0E}')
}

/// UAX #29 MidNum: the infix numeric separators.
fn is_mid_num(ch: char) -> bool {
    matches!(
        ch,
        ',' | ';'
            | '\u{037E}'
            | '\u{0589}'
            | '\u{060C}'
            | '\u{060D}'
            | '\u{066C}'
            | '\u{07F8}'
            | '\u{2044}'
            | '\u{FE10}'
            | '\u{FE14}'
            | '\u{FE50}'
            | '\u{FE54}'
            | '\u{FF0C}'
            | '\u{FF1B}'
    )
}

/// The apostrophe forms of UAX #29 Single_Quote and MidNumLet. Each is
/// indexed as U+0027, the form stemmers read a possessive or contraction in.
fn is_apostrophe(ch: char) -> bool {
    matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{FF07}')
}

/// Cut one alphanumeric run into tokens.
///
/// The run is split at every boundary between an unsegmented script and a
/// whitespace-delimited one, so a mixed run yields a token sequence per
/// stretch: `2024年5月` yields `2024`, `年`, `5`, `月`. Each unsegmented
/// stretch becomes overlapping character bigrams; each whitespace-delimited
/// stretch becomes one stemmed token.
fn emit_run(
    run: &str,
    offset_base: usize,
    stemmer: Option<&Stemmer>,
    out: &mut Vec<Token>,
    position: &mut u32,
) {
    let mut stretch_start = 0usize;
    let mut stretch_unsegmented: Option<bool> = None;

    for (byte_idx, ch) in run.char_indices() {
        let unsegmented = is_unsegmented_script(ch);
        match stretch_unsegmented {
            None => stretch_unsegmented = Some(unsegmented),
            Some(previous) if previous != unsegmented => {
                emit_stretch(
                    &run[stretch_start..byte_idx],
                    offset_base + stretch_start,
                    previous,
                    stemmer,
                    out,
                    position,
                );
                stretch_start = byte_idx;
                stretch_unsegmented = Some(unsegmented);
            }
            Some(_) => {}
        }
    }

    if let Some(previous) = stretch_unsegmented {
        emit_stretch(
            &run[stretch_start..],
            offset_base + stretch_start,
            previous,
            stemmer,
            out,
            position,
        );
    }
}

fn emit_stretch(
    stretch: &str,
    offset_base: usize,
    unsegmented: bool,
    stemmer: Option<&Stemmer>,
    out: &mut Vec<Token>,
    position: &mut u32,
) {
    if unsegmented {
        emit_bigrams(stretch, offset_base, out, position);
    } else {
        let lowered: String = stretch
            .chars()
            .map(|ch| if is_apostrophe(ch) { '\'' } else { ch })
            .flat_map(char::to_lowercase)
            .collect();
        let text = match stemmer {
            Some(s) => s.stem(&lowered).into_owned(),
            None => lowered,
        };
        push_token(
            out,
            position,
            offset_base,
            offset_base + stretch.len(),
            text,
        );
    }
}

/// Emit overlapping character bigrams over `stretch`, windowed on code
/// points. A one-character stretch is emitted as that character, so it is
/// still retrievable.
fn emit_bigrams(stretch: &str, offset_base: usize, out: &mut Vec<Token>, position: &mut u32) {
    let chars: Vec<(usize, char)> = stretch.char_indices().collect();
    if chars.len() == 1 {
        let (idx, ch) = chars[0];
        push_token(
            out,
            position,
            offset_base + idx,
            offset_base + idx + ch.len_utf8(),
            ch.to_lowercase().collect(),
        );
        return;
    }
    for window in chars.windows(2) {
        let (first_idx, first) = window[0];
        let (second_idx, second) = window[1];
        let mut text = String::new();
        text.extend(first.to_lowercase());
        text.extend(second.to_lowercase());
        push_token(
            out,
            position,
            offset_base + first_idx,
            offset_base + second_idx + second.len_utf8(),
            text,
        );
    }
}

fn push_token(
    out: &mut Vec<Token>,
    position: &mut u32,
    offset_from: usize,
    offset_to: usize,
    text: String,
) {
    out.push(Token {
        position: *position as usize,
        offset_from,
        offset_to,
        text,
        position_length: 1,
    });
    *position = position.saturating_add(1);
}

/// Owned-vector token stream. `text` is consumed at construction
/// time (NFC normalisation makes the input non-shareable anyway),
/// so the stream carries no borrow.
pub struct BrainTokenStream {
    tokens: Vec<Token>,
    cursor: usize,
}

impl TokenStream for BrainTokenStream {
    fn advance(&mut self) -> bool {
        if self.cursor < self.tokens.len() {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        debug_assert!(self.cursor > 0, "token() called before advance()");
        &self.tokens[self.cursor - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        debug_assert!(self.cursor > 0, "token_mut() called before advance()");
        &mut self.tokens[self.cursor - 1]
    }
}

/// Build the brain `TextAnalyzer`. No additional filters because
/// `BrainTokenizer` does its own lowercase + stem with protected-
/// token bypass.
#[must_use]
pub fn build_analyzer() -> TextAnalyzer {
    TextAnalyzer::builder(BrainTokenizer::new()).build()
}

/// The terms a lexical index holds for `text`, in order and with
/// duplicates, under this process's analyzer. Any caller that needs to
/// compare text against indexed terms — or to split text the way the
/// lexical lane does, across scripts — reads them from here rather than
/// re-implementing the split.
#[must_use]
pub fn lexical_terms(text: &str) -> Vec<String> {
    let mut tokenizer = BrainTokenizer::new();
    let mut stream = tokenizer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        out.push(stream.token().text.clone());
    }
    out
}

/// The index analyzer's terms with stemming disabled, lowercased, sorted, and distinct.
/// Protected tokens such as URLs, ticket IDs, and dotted or underscore identifiers
/// stay whole. All other punctuation separates words.
#[must_use]
pub fn lexical_query_terms(text: &str) -> Vec<String> {
    let mut tokenizer = BrainTokenizer::for_language("none");
    let mut stream = tokenizer.token_stream(text);
    let mut terms = Vec::new();
    while stream.advance() {
        terms.push(stream.token().text.clone());
    }
    terms.sort_unstable();
    terms.dedup();
    terms
}

#[cfg(test)]
mod tests;
