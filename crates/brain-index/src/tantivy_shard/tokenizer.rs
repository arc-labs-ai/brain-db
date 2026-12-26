//! Brain-side tantivy analyzer.
//!
//! The pipeline:
//!
//! 1. Unicode NFKC normalisation and removal of zero-width joiners.
//! 2. Sublanguage preservation — URL, ticket-style code IDs, and
//!    dot/underscore-joined identifiers survive as whole tokens.
//!    Dotted identifiers also emit their dot-separated parts.
//! 3. Generic tokenisation of the residue, by script:
//!    - words are cut at Unicode word boundaries (UAX #29): letters joined
//!      by an apostrophe, a full stop or a middle dot (`Joanna's`, `l'eau`)
//!      and digits joined by a separator (`3.5`, `1,000`) stay one word, and
//!      every apostrophe form is indexed as U+0027;
//!    - a run in a whitespace-delimited script becomes one token, stemmed
//!      in the configured language after full Unicode case folding;
//!    - a run in an unsegmented script (see [`is_unsegmented_script`])
//!      becomes overlapping character bigrams, never stemmed.
//! 4. Case-fold protected terms and bigrams. Split oversized terms at UTF-8 boundaries. No stop-word removal.
//!
//! Registered on each per-shard [`tantivy::Index`] under the name
//! [`BRAIN_TOKENIZER_NAME`] (`"default"`), so the `TEXT` fields
//! pick it up automatically. Query parsing runs through the same
//! registration, so a query is cut into the terms the index holds: an
//! unsegmented query run becomes the same bigram sequence and matches as
//! a phrase over consecutive positions.
//!
//! Stemming language is the process-wide `[retrieval] lexical_language`
//! setting; `"none"` indexes every word token in its case-folded surface
//! form. Bigram tokens are never stemmed in any language.

use std::sync::{Arc, LazyLock};

use regex::Regex;
use rust_stemmers::{Algorithm, Stemmer};
use tantivy::tokenizer::{TextAnalyzer, Token, TokenStream, Tokenizer, MAX_TOKEN_LEN};
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

/// Registered analyzer for both lexical schemas' `TEXT` fields.
pub const BRAIN_TOKENIZER_NAME: &str = "default";

/// `\bhttps?://\S+`.
const URL_RE: &str = r"\bhttps?://\S+";

/// Ticket-style code IDs (letter prefix + dash + digits) —
/// matches `ACME-1247`.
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
        Regex::new(&format!(
            "(?:{URL_RE})|(?:{CODE_ID_RE})|(?P<identifier>{DOTTED_ID_RE})"
        ))
        .expect("invariant: protected regex is a static literal"),
    )
});

/// Residue word regex, compiled once for the process for the same
/// reason as [`PROTECTED_REGEX`].
static WORD_REGEX: LazyLock<Arc<Regex>> = LazyLock::new(|| {
    Arc::new(Regex::new(WORD_RE).expect("invariant: word regex is a static literal"))
});

/// Canonical name of the no-stemming mode.
const NO_STEMMING: &str = "none"; // protocol-token: lexical_language config value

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
/// keep their case-folded surface form rather than being rewritten by the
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
        0x3005              // Ideographic iteration mark
        | 0x3400..=0x4DBF    // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF    // CJK Unified Ideographs
        | 0xF900..=0xFAFF    // CJK Compatibility Ideographs
        | 0x20000..=0x323AF  // Extensions B-I and the compatibility supplement
        // Kana
        | 0x3040..=0x309F    // Hiragana
        | 0x30A0..=0x30FF    // Katakana
        | 0x31F0..=0x31FF    // Katakana Phonetic Extensions
        | 0xFF65..=0xFF9F    // Halfwidth Katakana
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
        // Token offsets refer to the normalized text.
        let normalized: String = text
            .chars()
            .filter(|ch| !matches!(ch, '\u{200c}' | '\u{200d}'))
            .nfkc()
            .collect();

        let mut tokens: Vec<Token> = Vec::new();
        let stemmer = self.stemmer_algo.map(Stemmer::create);
        let mut position = 0;
        self.emit_text(&normalized, 0, stemmer.as_ref(), &mut tokens, &mut position);

        BrainTokenStream { tokens, cursor: 0 }
    }
}

impl BrainTokenizer {
    fn emit_text(
        &self,
        text: &str,
        offset_base: usize,
        stemmer: Option<&Stemmer>,
        out: &mut Vec<Token>,
        position: &mut u32,
    ) {
        let mut last_end = 0;
        for captures in self.protected.captures_iter(text) {
            let m = captures.get_match();
            emit_residue(
                &text[last_end..m.start()],
                offset_base + last_end,
                &self.word,
                stemmer,
                out,
                position,
            );
            let start_position = *position;
            let first_token = out.len();
            push_token(
                out,
                position,
                offset_base + m.start(),
                offset_base + m.end(),
                case_fold(m.as_str()),
            );
            let next_position = *position;
            if let Some(identifier) = captures.name("identifier") {
                let identifier = identifier.as_str();
                if identifier.contains('.') {
                    *position = start_position;
                    let mut offset = offset_base + m.start();
                    for part in identifier.split('.') {
                        self.emit_text(part, offset, stemmer, out, position);
                        offset += part.len() + 1;
                    }
                    if next_position > start_position.saturating_add(1) {
                        out[first_token..].sort_by_key(|token| token.position);
                    }
                }
            }
            // The whole identifier shares its position with the first part.
            *position = (*position).max(next_position);
            last_end = m.end();
        }
        emit_residue(
            &text[last_end..],
            offset_base + last_end,
            &self.word,
            stemmer,
            out,
            position,
        );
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
        let mut folded = case_fold(stretch);
        if folded.contains(|ch| ch != '\'' && is_apostrophe(ch)) {
            folded = folded.replace(is_apostrophe, "'");
        }
        let text = match stemmer {
            Some(s) => match s.stem(&folded) {
                std::borrow::Cow::Borrowed(stemmed) if stemmed.len() == folded.len() => folded,
                std::borrow::Cow::Borrowed(stemmed) => stemmed.to_owned(),
                std::borrow::Cow::Owned(stemmed) => stemmed,
            },
            None => folded,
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
            case_fold(stretch),
        );
        return;
    }
    for window in chars.windows(2) {
        let (first_idx, _) = window[0];
        let (second_idx, second) = window[1];
        let end = second_idx + second.len_utf8();
        push_token(
            out,
            position,
            offset_base + first_idx,
            offset_base + end,
            case_fold(&stretch[first_idx..end]),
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
    let mut remaining = text.as_str();
    // Chunks of a folded or stemmed term share its source span.
    while remaining.len() > MAX_TOKEN_LEN {
        let (chunk, tail) = remaining.split_at(remaining.floor_char_boundary(MAX_TOKEN_LEN));
        out.push(Token {
            position: *position as usize,
            offset_from,
            offset_to,
            text: chunk.into(),
            position_length: 1,
        });
        *position = position.saturating_add(1);
        remaining = tail;
    }
    let text = if remaining.len() == text.len() {
        text
    } else {
        remaining.into()
    };
    out.push(Token {
        position: *position as usize,
        offset_from,
        offset_to,
        text,
        position_length: 1,
    });
    *position = position.saturating_add(1);
}

/// Unicode 18.0 full case folding with dotted capital I mapped to plain i.
/// CaseFolding.txt (C and F) supplies the mappings that differ from
/// UnicodeData.txt lowercase, with the dotted-I mapping tailored for search.
/// https://www.unicode.org/Public/18.0.0/ucd/CaseFolding.txt
fn case_fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            // Cherokee case folding uses the uppercase forms.
            '\u{13a0}'..='\u{13f5}' => folded.push(ch),
            '\u{13f8}'..='\u{13fd}' => {
                folded.push(char::from_u32(u32::from(ch) - 8).expect("Cherokee uppercase scalar"))
            }
            '\u{ab70}'..='\u{abbf}' => folded
                .push(char::from_u32(u32::from(ch) - 0x97d0).expect("Cherokee uppercase scalar")),
            '\u{130}' => folded.push('i'),
            '\u{b5}' => folded.push('\u{3bc}'),
            '\u{df}' | '\u{1e9e}' => folded.push_str("\u{73}\u{73}"),
            '\u{149}' => folded.push_str("\u{2bc}\u{6e}"),
            '\u{17f}' => folded.push('\u{73}'),
            '\u{1f0}' => folded.push_str("\u{6a}\u{30c}"),
            '\u{345}' | '\u{1fbe}' => folded.push('\u{3b9}'),
            '\u{390}' | '\u{1fd3}' => folded.push_str("\u{3b9}\u{308}\u{301}"),
            '\u{3b0}' | '\u{1fe3}' => folded.push_str("\u{3c5}\u{308}\u{301}"),
            '\u{3c2}' => folded.push('\u{3c3}'),
            '\u{3d0}' => folded.push('\u{3b2}'),
            '\u{3d1}' => folded.push('\u{3b8}'),
            '\u{3d5}' => folded.push('\u{3c6}'),
            '\u{3d6}' => folded.push('\u{3c0}'),
            '\u{3f0}' => folded.push('\u{3ba}'),
            '\u{3f1}' => folded.push('\u{3c1}'),
            '\u{3f5}' => folded.push('\u{3b5}'),
            '\u{587}' => folded.push_str("\u{565}\u{582}"),
            '\u{1c80}' => folded.push('\u{432}'),
            '\u{1c81}' => folded.push('\u{434}'),
            '\u{1c82}' => folded.push('\u{43e}'),
            '\u{1c83}' => folded.push('\u{441}'),
            '\u{1c84}' | '\u{1c85}' => folded.push('\u{442}'),
            '\u{1c86}' => folded.push('\u{44a}'),
            '\u{1c87}' => folded.push('\u{463}'),
            '\u{1c88}' => folded.push('\u{a64b}'),
            '\u{1e96}' => folded.push_str("\u{68}\u{331}"),
            '\u{1e97}' => folded.push_str("\u{74}\u{308}"),
            '\u{1e98}' => folded.push_str("\u{77}\u{30a}"),
            '\u{1e99}' => folded.push_str("\u{79}\u{30a}"),
            '\u{1e9a}' => folded.push_str("\u{61}\u{2be}"),
            '\u{1e9b}' => folded.push('\u{1e61}'),
            '\u{1f50}' => folded.push_str("\u{3c5}\u{313}"),
            '\u{1f52}' => folded.push_str("\u{3c5}\u{313}\u{300}"),
            '\u{1f54}' => folded.push_str("\u{3c5}\u{313}\u{301}"),
            '\u{1f56}' => folded.push_str("\u{3c5}\u{313}\u{342}"),
            '\u{1f80}' | '\u{1f88}' => folded.push_str("\u{1f00}\u{3b9}"),
            '\u{1f81}' | '\u{1f89}' => folded.push_str("\u{1f01}\u{3b9}"),
            '\u{1f82}' | '\u{1f8a}' => folded.push_str("\u{1f02}\u{3b9}"),
            '\u{1f83}' | '\u{1f8b}' => folded.push_str("\u{1f03}\u{3b9}"),
            '\u{1f84}' | '\u{1f8c}' => folded.push_str("\u{1f04}\u{3b9}"),
            '\u{1f85}' | '\u{1f8d}' => folded.push_str("\u{1f05}\u{3b9}"),
            '\u{1f86}' | '\u{1f8e}' => folded.push_str("\u{1f06}\u{3b9}"),
            '\u{1f87}' | '\u{1f8f}' => folded.push_str("\u{1f07}\u{3b9}"),
            '\u{1f90}' | '\u{1f98}' => folded.push_str("\u{1f20}\u{3b9}"),
            '\u{1f91}' | '\u{1f99}' => folded.push_str("\u{1f21}\u{3b9}"),
            '\u{1f92}' | '\u{1f9a}' => folded.push_str("\u{1f22}\u{3b9}"),
            '\u{1f93}' | '\u{1f9b}' => folded.push_str("\u{1f23}\u{3b9}"),
            '\u{1f94}' | '\u{1f9c}' => folded.push_str("\u{1f24}\u{3b9}"),
            '\u{1f95}' | '\u{1f9d}' => folded.push_str("\u{1f25}\u{3b9}"),
            '\u{1f96}' | '\u{1f9e}' => folded.push_str("\u{1f26}\u{3b9}"),
            '\u{1f97}' | '\u{1f9f}' => folded.push_str("\u{1f27}\u{3b9}"),
            '\u{1fa0}' | '\u{1fa8}' => folded.push_str("\u{1f60}\u{3b9}"),
            '\u{1fa1}' | '\u{1fa9}' => folded.push_str("\u{1f61}\u{3b9}"),
            '\u{1fa2}' | '\u{1faa}' => folded.push_str("\u{1f62}\u{3b9}"),
            '\u{1fa3}' | '\u{1fab}' => folded.push_str("\u{1f63}\u{3b9}"),
            '\u{1fa4}' | '\u{1fac}' => folded.push_str("\u{1f64}\u{3b9}"),
            '\u{1fa5}' | '\u{1fad}' => folded.push_str("\u{1f65}\u{3b9}"),
            '\u{1fa6}' | '\u{1fae}' => folded.push_str("\u{1f66}\u{3b9}"),
            '\u{1fa7}' | '\u{1faf}' => folded.push_str("\u{1f67}\u{3b9}"),
            '\u{1fb2}' => folded.push_str("\u{1f70}\u{3b9}"),
            '\u{1fb3}' | '\u{1fbc}' => folded.push_str("\u{3b1}\u{3b9}"),
            '\u{1fb4}' => folded.push_str("\u{3ac}\u{3b9}"),
            '\u{1fb6}' => folded.push_str("\u{3b1}\u{342}"),
            '\u{1fb7}' => folded.push_str("\u{3b1}\u{342}\u{3b9}"),
            '\u{1fc2}' => folded.push_str("\u{1f74}\u{3b9}"),
            '\u{1fc3}' | '\u{1fcc}' => folded.push_str("\u{3b7}\u{3b9}"),
            '\u{1fc4}' => folded.push_str("\u{3ae}\u{3b9}"),
            '\u{1fc6}' => folded.push_str("\u{3b7}\u{342}"),
            '\u{1fc7}' => folded.push_str("\u{3b7}\u{342}\u{3b9}"),
            '\u{1fd2}' => folded.push_str("\u{3b9}\u{308}\u{300}"),
            '\u{1fd6}' => folded.push_str("\u{3b9}\u{342}"),
            '\u{1fd7}' => folded.push_str("\u{3b9}\u{308}\u{342}"),
            '\u{1fe2}' => folded.push_str("\u{3c5}\u{308}\u{300}"),
            '\u{1fe4}' => folded.push_str("\u{3c1}\u{313}"),
            '\u{1fe6}' => folded.push_str("\u{3c5}\u{342}"),
            '\u{1fe7}' => folded.push_str("\u{3c5}\u{308}\u{342}"),
            '\u{1ff2}' => folded.push_str("\u{1f7c}\u{3b9}"),
            '\u{1ff3}' | '\u{1ffc}' => folded.push_str("\u{3c9}\u{3b9}"),
            '\u{1ff4}' => folded.push_str("\u{3ce}\u{3b9}"),
            '\u{1ff6}' => folded.push_str("\u{3c9}\u{342}"),
            '\u{1ff7}' => folded.push_str("\u{3c9}\u{342}\u{3b9}"),
            '\u{1df95}' => folded.push_str("ss"),
            '\u{fb00}' => folded.push_str("\u{66}\u{66}"),
            '\u{fb01}' => folded.push_str("\u{66}\u{69}"),
            '\u{fb02}' => folded.push_str("\u{66}\u{6c}"),
            '\u{fb03}' => folded.push_str("\u{66}\u{66}\u{69}"),
            '\u{fb04}' => folded.push_str("\u{66}\u{66}\u{6c}"),
            '\u{fb05}' | '\u{fb06}' => folded.push_str("\u{73}\u{74}"),
            '\u{fb13}' => folded.push_str("\u{574}\u{576}"),
            '\u{fb14}' => folded.push_str("\u{574}\u{565}"),
            '\u{fb15}' => folded.push_str("\u{574}\u{56b}"),
            '\u{fb16}' => folded.push_str("\u{57e}\u{576}"),
            '\u{fb17}' => folded.push_str("\u{574}\u{56d}"),
            _ => folded.extend(ch.to_lowercase()),
        }
    }
    folded
}

/// Owned-vector token stream with offsets into the normalized text.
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
/// `BrainTokenizer` does its own case folding and stemming with protected-
/// token bypass.
#[must_use]
pub fn build_analyzer() -> TextAnalyzer {
    TextAnalyzer::builder(BrainTokenizer::new()).build()
}

static ACTIVE_ANALYZER_FINGERPRINT: LazyLock<[u8; 32]> =
    LazyLock::new(|| analyzer_fingerprint(&mut build_analyzer()));

/// Fingerprint of the process-wide analyzer registered on lexical indexes.
#[must_use]
pub fn active_analyzer_fingerprint() -> [u8; 32] {
    *ACTIVE_ANALYZER_FINGERPRINT
}

/// Digest the ordered tokens and their metadata for the lexical analyzer probe.
#[must_use]
pub fn analyzer_fingerprint(analyzer: &mut TextAnalyzer) -> [u8; 32] {
    let probe = format!(
        "Running diagnostics STRAẞE Straße İ I ı Σ σ ς cafe\u{0301} \
         l’eau l'eau co\u{200d}operate a\u{200c}b a_b a.b running_jobs.list U.S.A. 3.141 \
         ＡＢＣ１２３ Ａ．Ｂ ｶﾀｶﾅ ｶﾞ カタカナ 中文 人々 한국어 ไทย \
         ACME-1247 https://example.com/{long_word} {long_word} {} a{}",
        "界".repeat(1024),
        "ᚠ".repeat(MAX_TOKEN_LEN / 3 + 2),
        long_word = "x".repeat(1024),
    );
    let mut digest = blake3::Hasher::new();
    let mut stream = analyzer.token_stream(&probe);
    while stream.advance() {
        let token = stream.token();
        for value in [
            token.position,
            token.position_length,
            token.offset_from,
            token.offset_to,
            token.text.len(),
        ] {
            digest.update(&(value as u64).to_le_bytes());
        }
        digest.update(token.text.as_bytes());
    }
    *digest.finalize().as_bytes()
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

/// The index analyzer's terms with stemming disabled, case-folded, sorted, and distinct.
/// Protected tokens such as URLs, ticket IDs, and dotted or underscore identifiers
/// stay whole within the term length limit. Dotted identifiers also contribute
/// their dot-separated parts.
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
