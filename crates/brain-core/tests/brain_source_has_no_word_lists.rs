//! Brain decides from declared schema, stored structure and model labels, never
//! from lists of words of a natural language. This test reads every crate's
//! non-test source and fails on any of these shapes:
//!
//! - a list of string literals (array, slice, tuple table, `matches!` or match
//!   pattern) holding two or more closed-class words of any language;
//! - a match or `matches!` alternation (`"a" | "b"`) of two or more words: one
//!   outcome spelled by several words is a synonym list;
//! - a `const`, `static` or `phf` table whose keys are three or more words,
//!   plain (`&[&str]`) or as the first element of tuples (`&[(&str, …)]`);
//! - a regular expression alternating two or more words (`\b(?:a|b)\b`);
//! - a comparison or containment test of a string against one word: `== "of"`,
//!   `!= Some("of")`, `.eq("of")`, `.starts_with("the ")`, `.contains("of")`,
//!   `.strip_prefix(…)`, `.split(…)`, a match arm or `matches!` pattern of one
//!   word, and the same against a `const`/`static` that holds one word. Each
//!   comparison of a chain (`||`, `&&`, `else if`) is its own hit.
//!
//! A word is structural: a literal of letters of any script and case, single
//! spaces between words and apostrophes, optionally padded with spaces. No
//! list decides it.
//!
//! A list hit is allowed only by an entry of [`ALLOWED`] (a protocol or
//! standard token set, with its reason) or of [`KNOWN_DEBT`] (a list the
//! no-word-lists design removes in a named later shard). Every entry must
//! still match a hit, so a removed list takes its entry with it. A comparison
//! hit is allowed only by a `// protocol-token: <why>` line comment on its
//! line or the line above (for a const, also on the const's definition).

// closure: workspace

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Closed-class words of several languages and scripts — pronouns, articles,
/// demonstratives, prepositions, conjunctions, question words, kinship,
/// deictic time and place, hedges and polarity. The probe lives in this test
/// only: it detects a list in Brain source, it is not one Brain uses.
const PROBES: &[&str] = &[
    // en
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "you",
    "your",
    "yours",
    "we",
    "us",
    "our",
    "ours",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "they",
    "them",
    "their",
    "it",
    "its",
    "the",
    "a",
    "an",
    "this",
    "that",
    "these",
    "those",
    "someone",
    "something",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "at",
    "from",
    "with",
    "within",
    "is",
    "are",
    "was",
    "were",
    "be",
    "do",
    "does",
    "did",
    "have",
    "has",
    "can",
    "will",
    "who",
    "whom",
    "whose",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "here",
    "there",
    "yesterday",
    "today",
    "tomorrow",
    "about",
    "around",
    "approximately",
    "roughly",
    "nearly",
    "at least",
    "at most",
    "up to",
    "between",
    "yes",
    "no",
    "mother",
    "father",
    "brother",
    "sister",
    "son",
    "daughter",
    "wife",
    "husband",
    "partner",
    "friend",
    // de
    "ich",
    "mich",
    "mir",
    "mein",
    "du",
    "dich",
    "dein",
    "wir",
    "uns",
    "unser",
    "ihr",
    "er",
    "sie",
    "es",
    "der",
    "die",
    "das",
    "ein",
    "eine",
    "und",
    "oder",
    "wer",
    "was",
    "wann",
    "wo",
    "mutter",
    "vater",
    // es / pt / it
    "yo",
    "mi",
    "tú",
    "tu",
    "nosotros",
    "usted",
    "él",
    "ella",
    "ellos",
    "el",
    "la",
    "los",
    "las",
    "un",
    "una",
    "y",
    "de",
    "que",
    "quién",
    "dónde",
    "eu",
    "você",
    "nós",
    "ele",
    "io",
    "lui",
    "lei",
    "noi",
    "il",
    "lo",
    // fr
    "je",
    "j'",
    "moi",
    "mon",
    "ma",
    "toi",
    "ton",
    "nous",
    "notre",
    "vous",
    "votre",
    "elle",
    "le",
    "les",
    "une",
    "et",
    "qui",
    // nl
    "ik",
    "jij",
    "wij",
    "hij",
    "zij",
    "het",
    "een",
    // hi
    "मैं",
    "मैंने",
    "मुझे",
    "मेरा",
    "तुम",
    "आप",
    "हम",
    // ja
    "私",
    "僕",
    "俺",
    "あなた",
    "君",
    "私たち",
    "彼",
    "彼女",
    // zh
    "我",
    "你",
    "您",
    "我们",
    "他",
    "她",
    "的",
    // ko
    "나",
    "너",
    "우리",
    // ar
    "أنا",
    "أنت",
    "نحن",
    "هو",
    "هي",
    // ru
    "я",
    "ты",
    "мы",
    "он",
    "она",
];

/// A hit Brain may keep: a protocol or standard token set, not natural
/// language. Matched by the source path's suffix and the hit's first word.
struct Allowed {
    path: &'static str,
    first: &'static str,
    reason: &'static str,
}

const ALLOWED: &[Allowed] = &[
    Allowed {
        path: "brain-index/src/tantivy_shard/tokenizer.rs",
        first: "arabic",
        reason: "Snowball stemmer algorithm names an operator configures as \
                 `lexical_language`; the stemmer is a ranking and lexical-key \
                 analyzer only (design §1e, D7)",
    },
    Allowed {
        path: "brain-llm/src/providers/anthropic/schema.rs",
        first: "time",
        reason: "JSON Schema `format` keywords the provider's structured output accepts",
    },
    Allowed {
        path: "brain-llm/src/providers/anthropic/schema.rs",
        first: "title",
        reason: "JSON Schema annotation keywords stripped before the provider sees a schema",
    },
    Allowed {
        path: "brain-llm/src/providers/openai.rs",
        first: "messages",
        reason: "OpenAI request body fields whose presence marks an over-long prompt",
    },
    Allowed {
        path: "brain-extractors/src/framework/item/composition/schema_validation.rs",
        first: "string",
        reason: "JSON Schema `type` keywords",
    },
    Allowed {
        path: "brain-extractors/src/llm/extractor.rs",
        first: "null",
        reason: "JSON value type names a model writes for an empty type field",
    },
    Allowed {
        path: "brain-protocol/src/schema/locate.rs",
        first: "slot",
        reason: "keywords of Brain's schema language (`slot`/`of` role clauses)",
    },
    Allowed {
        path: "brain-ops/src/error.rs",
        first: "entity",
        reason: "Brain's own not-found subject labels mapped to wire error codes",
    },
    Allowed {
        path: "brain-server/src/admin/handlers/rebuild.rs",
        first: "memory",
        reason: "admin `?index=` target names of Brain's own rebuild API",
    },
    Allowed {
        path: "brain-extractors/src/framework/item/fact_time.rs",
        first: "nanosecond",
        reason: "time precision labels of Brain's compose output schema",
    },
    Allowed {
        path: "brain-extractors/src/framework/item/composition/schema_validation.rs",
        first: "holder",
        reason: "optional hint fields of Brain's compose output schema",
    },
    Allowed {
        path: "brain-protocol/src/schema/locate.rs",
        first: "predicate",
        reason: "definition keywords of Brain's schema language",
    },
    Allowed {
        path: "brain-protocol/src/schema/locate.rs",
        first: "roles",
        reason: "predicate field keywords of Brain's schema language",
    },
    Allowed {
        path: "brain-protocol/src/schema/validator.rs",
        first: "fact",
        reason: "built-in statement kind names of Brain's schema language",
    },
    Allowed {
        path: "brain-protocol/src/receipt.rs",
        first: "queue",
        reason: "stage labels of Brain's request receipt wire format",
    },
    Allowed {
        path: "brain-server/src/admin/handlers/config/get.rs",
        first: "token",
        reason: "configuration key names whose values the admin API redacts",
    },
    Allowed {
        path: "brain-ops/src/metrics/histograms.rs",
        first: "pattern",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-ops/src/metrics/histograms.rs",
        first: "ran",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-ops/src/metrics/histograms.rs",
        first: "exact",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-ops/src/metrics/histograms.rs",
        first: "entity",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-ops/src/metrics/query.rs",
        first: "single",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-ops/src/metrics/retriever.rs",
        first: "semantic",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-server/src/metrics/request.rs",
        first: "encode",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-server/src/metrics/request.rs",
        first: "success",
        reason: METRIC_LABELS,
    },
    Allowed {
        path: "brain-server/src/network/connection.rs",
        first: "bye",
        reason: METRIC_LABELS,
    },
];

/// Label values of a Brain metric family: Brain's own exposition vocabulary.
const METRIC_LABELS: &str = "label values of a Brain metric family";

/// A word list the no-word-lists design (`.work/scratchpad/no-word-lists/design.md`)
/// removes in a later shard, or a protocol-token comparison whose annotation
/// waits for a file another change holds. Listed so the test passes today
/// and any new hit still fails it.
struct Debt {
    path: &'static str,
    first: &'static str,
    shard: &'static str,
}

/// The annotation each entry waits for.
const AWAITS_ANNOTATION: &str = "protocol token; annotate with `// protocol-token:` \
                                 once the file's in-flight change lands";

const KNOWN_DEBT: &[Debt] = &[
    Debt {
        path: "brain-metadata/src/space_derivation/admission_bind.rs",
        first: "type",
        shard: AWAITS_ANNOTATION,
    },
    Debt {
        path: "brain-planner/src/executor/resident_exact_recall_statements.rs",
        first: "hype",
        shard: AWAITS_ANNOTATION,
    },
    Debt {
        path: "brain-planner/src/executor/resident_exact_recall_statements.rs",
        first: "subject",
        shard: AWAITS_ANNOTATION,
    },
    Debt {
        path: "brain-planner/src/executor/resident_exact_recall.rs",
        first: "hype",
        shard: AWAITS_ANNOTATION,
    },
];

/// One string literal: its content and its byte span in the source.
struct Literal {
    content: String,
    start: usize,
    end: usize,
}

/// The string literals of `source`, skipping comments and char literals.
fn literals(source: &str) -> Vec<Literal> {
    let bytes = source.as_bytes();
    let mut found = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'/' if bytes.get(index + 1) == Some(&b'/') => {
                index = source[index..]
                    .find('\n')
                    .map_or(bytes.len(), |end| index + end);
            }
            b'/' if bytes.get(index + 1) == Some(&b'*') => {
                index = source[index + 2..]
                    .find("*/")
                    .map_or(bytes.len(), |end| index + 2 + end + 2);
            }
            b'\'' => {
                // A char literal is 'x' or '\x..'; anything else is a lifetime.
                let rest = &source[index + 1..];
                let mut chars = rest.char_indices();
                index += match chars.next() {
                    Some((_, '\\')) => rest[1..].find('\'').map_or(1, |end| end + 3),
                    Some((_, ch)) if rest[ch.len_utf8()..].starts_with('\'') => ch.len_utf8() + 2,
                    _ => 1,
                };
            }
            b'r' if matches!(bytes.get(index + 1), Some(b'"' | b'#'))
                && (index == 0 || !(bytes[index - 1] as char).is_alphanumeric()) =>
            {
                let hashes = bytes[index + 1..]
                    .iter()
                    .take_while(|&&b| b == b'#')
                    .count();
                let open = index + 1 + hashes;
                if bytes.get(open) != Some(&b'"') {
                    index += 1;
                    continue;
                }
                let close = format!("\"{}", "#".repeat(hashes));
                let end = source[open + 1..]
                    .find(&close)
                    .map_or(bytes.len(), |end| open + 1 + end);
                found.push(Literal {
                    content: source[open + 1..end].to_owned(),
                    start: index,
                    end: (end + close.len()).min(bytes.len()),
                });
                index = end + close.len();
            }
            b'"' => {
                let mut end = index + 1;
                while end < bytes.len() && bytes[end] != b'"' {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                found.push(Literal {
                    content: source[index + 1..end.min(bytes.len())].to_owned(),
                    start: index,
                    end: (end + 1).min(bytes.len()),
                });
                index = end + 1;
            }
            _ => index += 1,
        }
    }
    found
}

/// Whether byte `at` lies inside one of `spans`, which are in source order.
fn quoted(spans: &[Literal], at: usize) -> bool {
    let next = spans.partition_point(|literal| literal.start <= at);
    next > 0 && at < spans[next - 1].end
}

/// The source with every test-only item blanked: the braced item (`mod`,
/// `fn`, `impl`, …) under `#[cfg(test)]` or `#[cfg(all(test, …))]`, after any
/// further attributes. Blanked bytes become spaces, so offsets and line
/// numbers hold. An out-of-line `mod tests;` hides nothing; its file is
/// skipped by name.
fn production(source: &str) -> String {
    let mut bytes = source.as_bytes().to_vec();
    let spans = literals(source);
    let quoted = |at: usize| quoted(&spans, at);
    let mut search = 0;
    while let Some(found) = ["#[cfg(test)]", "#[cfg(all(test,"]
        .iter()
        .filter_map(|attribute| source[search..].find(attribute).map(|at| search + at))
        .min()
    {
        search = found + 1;
        let Some(close) = source[found..].find(']').map(|end| found + end + 1) else {
            break;
        };
        let mut after = source[close..].trim_start();
        while after.starts_with("#[") {
            after = after
                .find(']')
                .map_or("", |end| after[end + 1..].trim_start());
        }
        let rest = after;
        let start = source.len() - rest.len();
        let Some((open, '{')) = rest
            .char_indices()
            .find(|(offset, ch)| matches!(ch, '{' | ';' | '}') && !quoted(start + offset))
        else {
            continue;
        };
        let open = start + open;
        let mut depth = 0usize;
        let mut end = source.len();
        let mut at = open;
        while at < source.len() {
            let byte = source.as_bytes()[at];
            if quoted(at) {
                at += 1;
                continue;
            }
            if byte == b'/' && source.as_bytes().get(at + 1) == Some(&b'/') {
                at = source.as_bytes()[at..]
                    .iter()
                    .position(|&byte| byte == b'\n')
                    .map_or(source.len(), |end| at + end);
                continue;
            }
            let char_literal = at > 0
                && source.as_bytes()[at - 1] == b'\''
                && source.as_bytes().get(at + 1) == Some(&b'\'');
            match byte {
                b'{' if !char_literal => depth += 1,
                b'}' if !char_literal => {
                    depth -= 1;
                    if depth == 0 {
                        end = at + 1;
                        break;
                    }
                }
                _ => {}
            }
            at += 1;
        }
        for byte in &mut bytes[found..end] {
            if *byte != b'\n' {
                *byte = b' ';
            }
        }
        search = end;
    }
    // Blanking whole multi-byte characters keeps the text valid UTF-8.
    String::from_utf8(bytes).unwrap_or_default()
}

/// `text` with its line comments removed.
fn without_comments(text: &str) -> String {
    text.lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

/// How two adjacent literals are joined, when they belong to one list.
#[derive(Clone, Copy, PartialEq)]
enum Join {
    /// `, ` or `& ` between items of one array or call.
    Item,
    /// `|` between alternatives of one pattern.
    Alternative,
    /// `, X), (` between the tuples of a tuple table.
    Tuple,
}

fn join(separator: &str) -> Option<Join> {
    let separator = without_comments(separator);
    let separator = separator.trim();
    if separator
        .chars()
        .all(|ch| ch.is_whitespace() || matches!(ch, ',' | '|' | '&'))
    {
        return Some(if separator.contains('|') {
            Join::Alternative
        } else {
            Join::Item
        });
    }
    let close = separator.find(')')?;
    let (head, tail) = separator.split_at(close);
    let head_in_tuple = head.is_empty()
        || (head.starts_with(',') && !head.contains(['(', '[', '{', '}', ';', '=']));
    let tail = tail[1..].trim();
    let next_tuple = tail.starts_with(',') && tail[1..].trim() == "(";
    (head_in_tuple && next_tuple).then_some(Join::Tuple)
}

/// A literal that spells words of a natural language: letters (lower case or
/// uncased scripts), spaces and apostrophes only.
fn is_word(content: &str) -> bool {
    let content = content.trim();
    content.chars().any(char::is_alphabetic)
        && content.chars().all(|ch| {
            (ch.is_alphabetic() && !ch.is_uppercase()) || matches!(ch, ' ' | '\'' | '\u{2019}')
        })
}

fn is_probe(content: &str) -> bool {
    PROBES.contains(&content.trim().to_lowercase().as_str())
}

/// The words a regular expression alternates between, when it is one.
fn regex_words(pattern: &str) -> Vec<String> {
    if !pattern.contains('|') || !(pattern.contains("\\b") || pattern.contains("(?")) {
        return Vec::new();
    }
    let pattern = pattern
        .replace("\\s+", " ")
        .replace("\\s*", " ")
        .replace("\\s", " ")
        .replace("\\b", "")
        .replace("(?i)", "");
    pattern
        .split('|')
        .map(|branch| {
            let mut branch = branch.trim();
            loop {
                let before = branch;
                branch = branch.trim_start_matches(['(', '?', ':', '^', ' ']);
                if let Some(rest) = branch.strip_prefix('<').or(branch.strip_prefix("P<")) {
                    branch = rest.split_once('>').map_or("", |(_, rest)| rest);
                }
                if branch == before {
                    break;
                }
            }
            branch.trim_end_matches([')', '$', ' ']).to_owned()
        })
        .filter(|word| word.chars().count() >= 2 && is_word(word))
        .collect()
}

/// One list of words in Brain source.
struct Hit {
    file: String,
    line: usize,
    shape: &'static str,
    words: Vec<String>,
}

impl Hit {
    fn first(&self) -> &str {
        self.words.first().map_or("", String::as_str)
    }

    /// Whether an entry of [`ALLOWED`] or [`KNOWN_DEBT`] names this hit.
    fn matches(&self, path: &str, first: &str) -> bool {
        self.file.ends_with(path) && self.first() == first
    }

    /// Whether an entry of [`ALLOWED`] names this hit. It names lists only;
    /// a comparison stands by its annotation.
    fn allowed_by(&self, entry: &Allowed) -> bool {
        !self.compares() && self.matches(entry.path, entry.first)
    }

    fn compares(&self) -> bool {
        self.shape == COMPARED_LITERAL || self.shape == COMPARED_CONST
    }
}

impl std::fmt::Display for Hit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{} {} {:?}",
            self.file, self.line, self.shape, self.words
        )
    }
}

/// Whether `item` holds the keyword `word` (`const `, `static `), not a
/// lifetime spelled like it (`&'static`).
fn declares(item: &str, word: &str) -> bool {
    item.match_indices(word).any(|(at, _)| {
        at == 0 || !item[..at].ends_with(|ch: char| ch == '\'' || ch.is_alphanumeric())
    })
}

/// The marker that lets a comparison with a word stand as a protocol token.
const PROTOCOL_TOKEN: &str = "protocol-token:";

/// Shape of a comparison hit against a literal.
const COMPARED_LITERAL: &str = "comparison with a word";

/// Shape of a comparison hit against a const holding one word.
const COMPARED_CONST: &str = "comparison with a one-word const";

/// Rust's `str`, `String` and slice methods that compare a string with their
/// argument or search for it.
const COMPARING_METHODS: &[&str] = &[
    "eq",
    "ne",
    "eq_ignore_ascii_case",
    "starts_with",
    "ends_with",
    "contains",
    "strip_prefix",
    "strip_suffix",
    "find",
    "rfind",
    "matches",
    "rmatches",
    "match_indices",
    "rmatch_indices",
    "split",
    "rsplit",
    "split_once",
    "rsplit_once",
    "split_terminator",
    "split_inclusive",
    "trim_start_matches",
    "trim_end_matches",
    "trim_matches",
    "replace",
    "binary_search",
];

/// A literal that spells words of a natural language, in any script or case:
/// letters and apostrophes, single spaces between words, optionally padded
/// with spaces (`"the "`).
fn is_natural_word(content: &str) -> bool {
    let words = content.trim_matches(' ');
    !words.is_empty()
        && words.split(' ').all(|word| {
            word.chars().any(char::is_alphabetic)
                && word
                    .chars()
                    .all(|ch| ch.is_alphabetic() || matches!(ch, '\'' | '\u{2019}'))
        })
}

/// Whether `ch` continues a Rust identifier.
fn is_ident(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// The code up to `at`, a few lines of it, line comments removed and trailing
/// whitespace trimmed.
fn code_before(source: &str, at: usize) -> String {
    let mut from = at.saturating_sub(512);
    while !source.is_char_boundary(from) {
        from += 1;
    }
    without_comments(&source[from..at]).trim_end().to_owned()
}

/// The code from `at`, a few lines of it, line comments removed and leading
/// whitespace trimmed.
fn code_after(source: &str, at: usize) -> String {
    let mut to = (at + 256).min(source.len());
    while !source.is_char_boundary(to) {
        to -= 1;
    }
    without_comments(&source[at..to]).trim_start().to_owned()
}

/// Whether the operand between `before` and `after` is compared with a string
/// or searched for in one: an operand of `==`/`!=`, the argument of a
/// comparing method, the receiver of one, a match arm or a `matches!`
/// pattern. `Some(…)` and `&` around the operand are looked through.
/// `literal` says the operand is a string literal, not a const's name.
fn compared(before: &str, after: &str, literal: bool) -> bool {
    let mut before = before.trim_end_matches('&').trim_end();
    let mut after = after;
    if let (Some(head), Some(tail)) = (before.strip_suffix("Some("), after.strip_prefix(')')) {
        before = head.trim_end().trim_end_matches('&').trim_end();
        after = tail.trim_start();
    }
    if !literal {
        // A path to the const (`words::OF`, `Self::OF`) is part of it.
        while let Some(head) = before.strip_suffix("::") {
            before = head.trim_end_matches(is_ident);
        }
        before = before.trim_end().trim_end_matches('&').trim_end();
    }
    let operator = |text: &str| text.starts_with("==") || text.starts_with("!=");
    if before.ends_with("==") || before.ends_with("!=") || operator(after) {
        return true;
    }
    let method = |head: &str| {
        let name_at = head.trim_end_matches(is_ident).len();
        head[..name_at].ends_with('.') && COMPARING_METHODS.contains(&&head[name_at..])
    };
    if let Some(head) = before.strip_suffix('(') {
        if method(head.trim_end()) {
            return true;
        }
    }
    if let Some(call) = after.strip_prefix('.') {
        let name = &call[..call.len() - call.trim_start_matches(is_ident).len()];
        if call[name.len()..].starts_with('(') && COMPARING_METHODS.contains(&name) {
            return true;
        }
    }
    let alternative = |text: &str| text.starts_with('|') && !text.starts_with("||");
    if after.starts_with("=>") || alternative(after) {
        return true;
    }
    // The last alternative of a pattern follows another literal; a closure's
    // `|args|` does not.
    if literal && before.ends_with('|') && !before.ends_with("||") {
        let head = before[..before.len() - 1].trim_end();
        if head.ends_with('"') || head.ends_with("\")") {
            return true;
        }
    }
    // `matches!(expr, "word")` and the last alternative of `matches!(expr, … | "word")`.
    if (before.ends_with(',') || before.ends_with('|')) && after.starts_with(')') {
        let statement = before
            .rfind([';', '{', '}'])
            .map_or(before, |at| &before[at + 1..]);
        // The operand is a pattern only while `matches!(` is still open.
        if let Some(open) = statement.rfind("matches!(") {
            let inside = &statement[open + "matches!(".len()..];
            if inside.matches('(').count() == inside.matches(')').count() {
                return true;
            }
        }
    }
    false
}

/// Whether the line holding `at` or the line above carries the
/// `// protocol-token: <why>` marker with a reason.
fn annotated(source: &str, at: usize) -> bool {
    let line_start = source[..at].rfind('\n').map_or(0, |newline| newline + 1);
    let line_end = source[at..].find('\n').map_or(source.len(), |end| at + end);
    let above_start = source[..line_start.saturating_sub(1)]
        .rfind('\n')
        .map_or(0, |newline| newline + 1);
    let marked = |line: &str| {
        line.find("//").is_some_and(|comment| {
            line[comment..]
                .split_once(PROTOCOL_TOKEN)
                .is_some_and(|(_, why)| !why.trim().is_empty())
        })
    };
    marked(&source[line_start..line_end])
        || (line_start > 0 && marked(&source[above_start..line_start - 1]))
}

/// A `const` or `static` whose value is one string literal of words.
#[derive(Clone)]
struct WordConst {
    word: String,
    annotated: bool,
}

/// The consts and statics of `source` that hold one word, by name.
fn word_consts(source: &str) -> HashMap<String, WordConst> {
    let source = &production(source);
    let mut consts = HashMap::new();
    for literal in literals(source) {
        if !is_natural_word(&literal.content) {
            continue;
        }
        let before = code_before(source, literal.start);
        let Some(head) = before.strip_suffix('=') else {
            continue;
        };
        if head.ends_with(['=', '!', '<', '>']) || !code_after(source, literal.end).starts_with(';')
        {
            continue;
        }
        let statement = head
            .rfind([';', '{', '}'])
            .map_or(head, |at| &head[at + 1..]);
        let Some(declared) = ["const ", "static "]
            .iter()
            .filter_map(|keyword| {
                statement
                    .match_indices(keyword)
                    .filter(|(at, _)| {
                        *at == 0
                            || !statement[..*at].ends_with(|ch: char| ch == '\'' || is_ident(ch))
                    })
                    .last()
                    .map(|(at, _)| &statement[at + keyword.len()..])
            })
            .next()
        else {
            continue;
        };
        let declared = declared.trim_start().trim_start_matches("mut ");
        let name: String = declared.chars().take_while(|&ch| is_ident(ch)).collect();
        if name.is_empty() || !declared[name.len()..].trim_start().starts_with(':') {
            continue;
        }
        consts.insert(
            name,
            WordConst {
                word: literal.content.trim_matches(' ').to_owned(),
                annotated: annotated(source, literal.start),
            },
        );
    }
    consts
}

/// Every comparison of a string with one word in `source`, skipping the
/// literals `listed` already reports, and every one annotated as a protocol
/// token. `consts` names the one-word consts the source may compare against.
fn word_comparisons(
    path: &Path,
    source: &str,
    literals: &[Literal],
    listed: &[usize],
    consts: &HashMap<String, WordConst>,
) -> Vec<Hit> {
    let newlines: Vec<usize> = source.match_indices('\n').map(|(at, _)| at).collect();
    let line = |at: usize| newlines.partition_point(|&newline| newline < at) + 1;
    let file = path.display().to_string();
    let mut hits = Vec::new();
    for literal in literals {
        if listed.contains(&literal.start)
            || !is_natural_word(&literal.content)
            || annotated(source, literal.start)
        {
            continue;
        }
        let before = code_before(source, literal.start);
        if compared(&before, &code_after(source, literal.end), true) {
            hits.push(Hit {
                file: file.clone(),
                line: line(literal.start),
                shape: COMPARED_LITERAL,
                words: vec![literal.content.trim_matches(' ').to_owned()],
            });
        }
    }
    if consts.is_empty() {
        return hits;
    }
    let inside_literal = |at: usize| quoted(literals, at);
    let mut at = 0;
    while at < source.len() {
        let rest = &source[at..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if !is_ident(ch) {
            at += ch.len_utf8();
            continue;
        }
        let len = rest.len() - rest.trim_start_matches(is_ident).len();
        let name = &rest[..len];
        let start = at;
        at += len;
        let Some(word) = consts.get(name) else {
            continue;
        };
        let line_start = source[..start].rfind('\n').map_or(0, |newline| newline + 1);
        if word.annotated
            || source[line_start..start].contains("//")
            || inside_literal(start)
            || annotated(source, start)
        {
            continue;
        }
        if compared(&code_before(source, start), &code_after(source, at), false) {
            hits.push(Hit {
                file: file.clone(),
                line: line(start),
                shape: COMPARED_CONST,
                words: vec![word.word.clone()],
            });
        }
    }
    hits
}

/// Every list of words and every comparison with a word in `source`, which
/// may compare against its own one-word consts.
fn word_lists(path: &Path, source: &str) -> Vec<Hit> {
    scan(path, source, &word_consts(source))
}

/// Every list of words and every comparison with a word in `source`, given
/// the one-word consts of every Brain crate.
fn scan(path: &Path, source: &str, consts: &HashMap<String, WordConst>) -> Vec<Hit> {
    let source = &production(source);
    let literals = literals(source);
    let newlines: Vec<usize> = source.match_indices('\n').map(|(at, _)| at).collect();
    let line = |at: usize| newlines.partition_point(|&newline| newline < at) + 1;
    let file = path.display().to_string();
    let mut hits = Vec::new();

    for literal in &literals {
        let words = regex_words(&literal.content);
        if words.len() >= 2 {
            hits.push(Hit {
                file: file.clone(),
                line: line(literal.start),
                shape: "regex alternation of words",
                words,
            });
        }
    }

    let mut listed: Vec<usize> = Vec::new();
    let mut groups: Vec<(Vec<&Literal>, Vec<Join>)> = Vec::new();
    for literal in &literals {
        let joined = groups
            .last()
            .and_then(|(group, _)| group.last())
            .and_then(|previous| join(&source[previous.end..literal.start]));
        match (joined, groups.last_mut()) {
            (Some(how), Some((group, joins))) => {
                group.push(literal);
                joins.push(how);
            }
            _ => groups.push((vec![literal], Vec::new())),
        }
    }

    for (group, joins) in groups {
        // The item that opens a list starts within a few lines above it.
        let mut from = group[0].start.saturating_sub(4096);
        while !source.is_char_boundary(from) {
            from += 1;
        }
        let item = &source[from..group[0].start];
        let opener = without_comments(item);
        let opener = opener.trim_end();
        let tuples = opener.ends_with('(') || joins.contains(&Join::Tuple);
        // In a tuple table only the first element of each tuple is a key.
        let keys: Vec<&Literal> = group
            .iter()
            .enumerate()
            .filter(|(at, _)| !tuples || *at == 0 || joins[at - 1] == Join::Tuple)
            .map(|(_, literal)| *literal)
            .collect();
        let words = |from: &[&Literal]| -> Vec<String> {
            from.iter()
                .filter(|literal| is_word(&literal.content))
                .map(|literal| literal.content.trim().to_owned())
                .collect()
        };
        let all = words(&group);
        let at = line(group[0].start);
        if group
            .iter()
            .filter(|literal| is_probe(&literal.content))
            .count()
            >= 2
        {
            hits.push(Hit {
                file: file.clone(),
                line: at,
                shape: "list of closed-class words",
                words: all,
            });
            listed.extend(group.iter().map(|literal| literal.start));
            continue;
        }
        if joins.contains(&Join::Alternative) && all.len() >= 2 {
            hits.push(Hit {
                file: file.clone(),
                line: at,
                shape: "alternation of words",
                words: all,
            });
            listed.extend(group.iter().map(|literal| literal.start));
            continue;
        }
        let table = {
            let head = opener.trim_end_matches('(').trim_end();
            // The enclosing item starts after the previous statement or
            // block; a `;` inside an array type (`[&str; 3]`) does not end one.
            let declared = [";\n", "}\n"]
                .iter()
                .filter_map(|end| item.rfind(end).map(|at| at + end.len()))
                .max()
                .map_or(item, |start| &item[start..]);
            (head.ends_with('[') || head.ends_with('{'))
                && (declares(declared, "const ")
                    || declares(declared, "static ")
                    || declared.contains("phf_"))
        };
        let key_words = words(&keys);
        if table && key_words.len() >= 3 {
            hits.push(Hit {
                file: file.clone(),
                line: at,
                shape: "table keyed by words",
                words: key_words,
            });
            listed.extend(group.iter().map(|literal| literal.start));
        }
    }
    hits.extend(word_comparisons(path, source, &literals, &listed, consts));
    hits
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if name != "tests" {
                sources(&path, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") {
            out.push(path);
        }
    }
}

/// The files of every out-of-line module `path` declares under
/// `#[cfg(test)]` or `#[cfg(all(test, …))]` (`mod name;` after any further
/// attributes): `name.rs` and the `name/` directory beside the declaring
/// module. Such a module compiles only into tests, wherever its file lives.
fn test_only_modules(path: &Path, source: &str) -> Vec<PathBuf> {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("");
    let parent = path.parent().unwrap_or(Path::new(""));
    let dir = if matches!(stem, "mod" | "lib" | "main") {
        parent.to_path_buf()
    } else {
        parent.join(stem)
    };
    let mut modules = Vec::new();
    for attribute in ["#[cfg(test)]", "#[cfg(all(test,"] {
        for (found, _) in source.match_indices(attribute) {
            let Some(close) = source[found..].find(']').map(|end| found + end + 1) else {
                continue;
            };
            let mut rest = source[close..].trim_start();
            while rest.starts_with("#[") {
                rest = rest
                    .find(']')
                    .map_or("", |end| rest[end + 1..].trim_start());
            }
            let rest = rest.strip_prefix("pub ").unwrap_or(rest);
            let Some(declared) = rest.strip_prefix("mod ") else {
                continue;
            };
            let Some(name) = declared.split(';').next().map(str::trim) else {
                continue;
            };
            if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                modules.push(dir.join(format!("{name}.rs")));
                modules.push(dir.join(name));
            }
        }
    }
    modules
}

/// Every list of words and every comparison with a word in the production
/// source of every Brain crate.
fn brain_word_lists() -> Vec<Hit> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in fs::read_dir(&crates).unwrap().flatten() {
        if entry.file_name() != "vendor" {
            sources(&entry.path().join("src"), &mut files);
        }
    }
    assert!(files.len() > 100, "scanned only {} files", files.len());
    let test_only: Vec<PathBuf> = files
        .iter()
        .flat_map(|path| test_only_modules(path, &fs::read_to_string(path).unwrap()))
        .collect();
    files.retain(|path| !test_only.iter().any(|module| path.starts_with(module)));
    files.sort();
    let sources: Vec<(&PathBuf, String)> = files
        .iter()
        .map(|path| (path, fs::read_to_string(path).unwrap()))
        .collect();
    // A name defined more than once is annotated only when every definition is.
    let mut consts: HashMap<String, WordConst> = HashMap::new();
    for (_, source) in &sources {
        for (name, word) in word_consts(source) {
            consts
                .entry(name)
                .and_modify(|known| known.annotated &= word.annotated)
                .or_insert(word);
        }
    }
    sources
        .iter()
        .flat_map(|(path, source)| scan(path, source, &consts))
        .collect()
}

#[test]
fn brain_source_holds_no_list_of_natural_language_words() {
    let hits = brain_word_lists();
    let unlisted: Vec<String> = hits
        .iter()
        .filter(|hit| {
            !ALLOWED.iter().any(|entry| hit.allowed_by(entry))
                && !KNOWN_DEBT
                    .iter()
                    .any(|debt| hit.matches(debt.path, debt.first))
        })
        .map(ToString::to_string)
        .collect();
    assert!(
        unlisted.is_empty(),
        "word lists in Brain source: {unlisted:#?}"
    );
}

#[test]
fn every_allowed_and_debt_entry_still_names_a_list() {
    let hits = brain_word_lists();
    let stale: Vec<String> = ALLOWED
        .iter()
        .filter(|entry| !hits.iter().any(|hit| hit.allowed_by(entry)))
        .map(|entry| (entry.path, entry.first, entry.reason))
        .chain(
            KNOWN_DEBT
                .iter()
                .filter(|debt| !hits.iter().any(|hit| hit.matches(debt.path, debt.first)))
                .map(|debt| (debt.path, debt.first, debt.shard)),
        )
        .map(|(path, first, why)| format!("{path} {first:?}: {why}"))
        .collect();
    assert!(
        stale.is_empty(),
        "entries naming no list; delete them: {stale:#?}"
    );
}

#[test]
fn the_scan_finds_every_shape_of_word_list_and_ignores_comments_and_tests() {
    let path = Path::new("probe.rs");
    let shapes = [
        "fn f(n: &str) { for a in [\"the \", \"a \", \"an \"] {} }",
        "fn f(n: &str) -> bool { matches!(n, \"ich\" | \"du\") }",
        "static P: &[(&str, u8)] = &[\n    (\"i\", 1),\n    // first person\n    (\"me\", 1),\n];",
        "const UNITS: &[&str] = &[\"week\", \"month\", \"year\"];",
        "static K: phf::Set<&str> = phf_set! { \"mother\", \"brother\", \"sister\" };",
        "fn f(s: &str) -> u8 { match s { \"location\" | \"place\" => 1, _ => 0 } }",
        "const T: &str = r\"(?i)\\b(?:yesterday|last\\s+week)\\b\";",
        "const B: &str = r\"^(?<bound>at\\s+least|up\\s+to)\\b\";",
    ];
    for shape in shapes {
        assert_eq!(word_lists(path, shape).len(), 1, "missed {shape}");
    }
    let allowed = [
        "fn f() -> &'static str { \"you\" }",
        "// [\"the\", \"a\"]\nfn f() {}",
        "fn f() {}\n#[cfg(test)]\nmod tests { const W: [&str; 2] = [\"我\", \"你\"]; }",
        "enum Failure { #[cfg(test)] Fixture, #[error(\"row {0}\")] Row(u32), }",
        "fn f() {}\n#[cfg(test)]\n#[allow(unused)]\nmod tests { const W: &[&str] = &[\"he\", \"she\"]; }",
        "const FIELDS: &[&str] = &[\"subject_id\", \"object_id\", \"space_id\"];",
        "fn f(s: &str) -> u8 {\n    // protocol-token: Brain's own index names\n    match s { \"memory\" => 1, \"entity\" => 2, _ => 0 }\n}",
        "const R: &str = r\"^[a-z]+(?:_[a-z]+)*$\";",
        "fn f() { g(\"acme\", \"owns\"); }",
    ];
    for source in allowed {
        let hits: Vec<String> = word_lists(path, source)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert!(hits.is_empty(), "{source} → {hits:?}");
    }
}

#[test]
fn the_scan_finds_every_comparison_with_one_word_in_any_script() {
    let path = Path::new("probe.rs");
    let shapes: &[(&str, usize)] = &[
        ("fn f(x: &str) -> bool { x == \"of\" }", 1),
        ("fn f(x: &str) -> bool { \"of\" != x }", 1),
        ("fn f(x: Option<&str>) -> bool { x == Some(\"of\") }", 1),
        ("fn f(x: &str) -> bool { x.eq(\"of\") }", 1),
        ("fn f(x: &str) -> bool { x.eq_ignore_ascii_case(\"Of\") }", 1),
        ("fn f(x: &str) -> bool { x.starts_with(\"the \") }", 1),
        ("fn f(x: &str) -> bool { x.ends_with(\" of\") }", 1),
        ("fn f(x: &str) -> bool { x.contains(\"at least\") }", 1),
        ("fn f(x: &str) -> Option<&str> { x.strip_prefix(\"the \") }", 1),
        ("fn f(x: &str) -> Option<(&str, &str)> { x.split_once(\" and \") }", 1),
        ("fn f(x: &str) -> u8 { match x { \"of\" => 1, _ => 0 } }", 1),
        ("fn f(x: Option<&str>) -> u8 { match x { Some(\"of\") => 1, _ => 0 } }", 1),
        ("fn f(x: Option<&str>) -> bool { matches!(x, Some(\"of\")) }", 1),
        ("fn f(x: &str) -> bool { x == \"of\" || x == \"the\" }", 2),
        ("fn f(x: &str) -> bool { x.len() > 2 && x.ends_with(\"s\") }", 1),
        (
            "fn f(x: &str) -> u8 {\n    if x == \"of\" {\n        1\n    } else if x.starts_with(\"the \") {\n        2\n    } else {\n        0\n    }\n}",
            2,
        ),
        (
            "const OF: &str = \"of\";\nconst THE: &'static str = \"the\";\nfn f(x: &str) -> bool { x == OF || x.starts_with(THE) }",
            2,
        ),
        (
            "mod words { pub const OF: &str = \"of\"; }\nfn f(x: &str) -> u8 { match x { words::OF => 1, _ => 0 } }",
            1,
        ),
        ("fn f(x: &str) -> bool { x == \"の\" }", 1),
        ("fn f(x: &str) -> bool { x.ends_with(\"का\") }", 1),
        ("fn f(x: &str) -> u8 { match x { \"и\" => 1, _ => 0 } }", 1),
        ("fn f(x: &str) -> bool { x.starts_with(\"ال\") }", 1),
        ("fn f(x: &str) -> bool { x == \"of\" } // protocol-token:", 1),
    ];
    for (source, count) in shapes {
        let hits: Vec<String> = word_lists(path, source)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(hits.len(), *count, "{source} → {hits:?}");
    }
    let allowed = [
        "fn f(x: &str) -> bool { x == \"mention\" } // protocol-token: the composer's own output kind",
        "fn f(x: &str) -> bool {\n    // protocol-token: a CLI flag\n    x == \"verbose\"\n}",
        "// protocol-token: a wire kind name\nconst KIND: &str = \"mention\";\nfn f(x: &str) -> bool { x == KIND }",
        "#[derive(serde::Deserialize)]\n#[serde(rename_all = \"lowercase\")]\nenum Kind {\n    Mention,\n    #[serde(rename = \"entity\")]\n    Entity,\n}\nfn f(kind: Kind) -> u8 { match kind { Kind::Mention => 1, Kind::Entity => 0 } }",
        "fn f(x: &str) -> bool { x == \"subject_id\" || x.ends_with(\".rs\") || x.starts_with(\"--\") }",
        "fn f(x: &str) -> bool { x == \"v1\" || x.is_empty() || x == \"\" }",
        "fn f(a: &str) -> String { format!(\"{a} of {a}\") }",
        "fn f() -> Vec<&'static str> { g(\"of\"); let a = \"of\"; [1].iter().map(|_| \"word\").collect() }",
        "fn f(x: &str) -> &str { match x { \"\" => \"none\", _ => \"some\" } }",
        "fn f(x: Option<u8>) { tracing::debug!(\n    some = matches!(x, Some(1)),\n    \"worker finished\"\n); }",
        "fn f() {}\n#[cfg(test)]\nmod tests { fn g(x: &str) -> bool { x == \"of\" } }",
    ];
    for source in allowed {
        let hits: Vec<String> = word_lists(path, source)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert!(hits.is_empty(), "{source} → {hits:?}");
    }
}
