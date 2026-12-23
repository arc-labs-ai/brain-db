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
//! - a regular expression alternating two or more words (`\b(?:a|b)\b`).
//!
//! A hit is allowed only by an entry of [`ALLOWED`] (a protocol or standard
//! token set, with its reason) or of [`KNOWN_DEBT`] (a list the no-word-lists
//! design removes in a named later shard). Every entry must still match a hit,
//! so a removed list takes its entry with it.

// closure: workspace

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
/// removes in a later shard. Listed so the test passes today and any new list
/// still fails it.
struct Debt {
    path: &'static str,
    first: &'static str,
    shard: &'static str,
}

const KNOWN_DEBT: &[Debt] = &[
    Debt {
        path: "brain-extractors/src/framework/item/fact_quantity.rs",
        first: "about",
        shard: "L5/R13 typed quantities from the composer (later task)",
    },
    Debt {
        path: "brain-extractors/src/framework/item/fact_quantity.rs",
        first: "at least",
        shard: "L5/R13 typed quantities from the composer (later task)",
    },
    Debt {
        path: "brain-extractors/src/framework/item/composition.rs",
        first: "location",
        shard: "L8/R13 one label spelling per schema role (later task)",
    },
    Debt {
        path: "brain-extractors/src/framework/item/composition.rs",
        first: "reason",
        shard: "L8/R13 one label spelling per schema role (later task)",
    },
    Debt {
        path: "brain-extractors/src/framework/item/composition.rs",
        first: "origin",
        shard: "L8/R13 one label spelling per schema role (later task)",
    },
    Debt {
        path: "brain-extractors/src/framework/item/composition.rs",
        first: "destination",
        shard: "L8/R13 one label spelling per schema role (later task)",
    },
    Debt {
        path: "brain-workers/src/workers/extractor.rs",
        first: "true",
        shard: "L9/D9 a declared boolean is a JSON boolean (later task)",
    },
    Debt {
        path: "brain-workers/src/workers/extractor.rs",
        first: "false",
        shard: "L9/D9 a declared boolean is a JSON boolean (later task)",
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

/// The source without its inline test module: everything from the first
/// `#[cfg(test)]` that, after any further attributes, opens a `mod … {`. An
/// out-of-line `mod tests;` hides nothing; its file is skipped by name.
fn production(source: &str) -> &str {
    let mut search = 0;
    while let Some(at) = source[search..].find("#[cfg(test)]") {
        let at = search + at;
        let mut after = source[at + "#[cfg(test)]".len()..].trim_start();
        while after.starts_with("#[") {
            after = after
                .find(']')
                .map_or("", |end| after[end + 1..].trim_start());
        }
        let inline = after.strip_prefix("mod ").and_then(|rest| {
            rest.find(['{', ';'])
                .map(|end| rest[end..].starts_with('{'))
        });
        if inline == Some(true) {
            return &source[..at];
        }
        search = at + 1;
    }
    source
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

    fn matches(&self, path: &str, first: &str) -> bool {
        self.file.ends_with(path) && self.first() == first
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

/// Every list of words in `source`.
fn word_lists(path: &Path, source: &str) -> Vec<Hit> {
    let source = production(source);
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
            continue;
        }
        if joins.contains(&Join::Alternative) && all.len() >= 2 {
            hits.push(Hit {
                file: file.clone(),
                line: at,
                shape: "alternation of words",
                words: all,
            });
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
        }
    }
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

/// Every list of words in the production source of every Brain crate.
fn brain_word_lists() -> Vec<Hit> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in fs::read_dir(&crates).unwrap().flatten() {
        if entry.file_name() != "vendor" {
            sources(&entry.path().join("src"), &mut files);
        }
    }
    assert!(files.len() > 100, "scanned only {} files", files.len());
    files.sort();
    files
        .iter()
        .flat_map(|path| word_lists(path, &fs::read_to_string(path).unwrap()))
        .collect()
}

#[test]
fn brain_source_holds_no_list_of_natural_language_words() {
    let hits = brain_word_lists();
    let unlisted: Vec<String> = hits
        .iter()
        .filter(|hit| {
            !ALLOWED
                .iter()
                .any(|entry| hit.matches(entry.path, entry.first))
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
        .map(|entry| (entry.path, entry.first, entry.reason))
        .chain(
            KNOWN_DEBT
                .iter()
                .map(|debt| (debt.path, debt.first, debt.shard)),
        )
        .filter(|(path, first, _)| !hits.iter().any(|hit| hit.matches(path, first)))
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
        "fn f() {}\n#[cfg(test)]\n#[allow(unused)]\nmod tests { const W: &[&str] = &[\"he\", \"she\"]; }",
        "const FIELDS: &[&str] = &[\"subject_id\", \"object_id\", \"space_id\"];",
        "fn f(s: &str) -> u8 { match s { \"memory\" => 1, \"entity\" => 2, _ => 0 } }",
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
