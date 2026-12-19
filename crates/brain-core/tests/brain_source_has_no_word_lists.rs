//! Brain decides references from structured metadata and model labels, never
//! from lists of words of a language. This test reads every crate's non-test
//! source and fails on any list of string literals (an array, slice or match
//! pattern) holding two or more function words — pronouns, articles,
//! conjunctions — of any language.

use std::fs;
use std::path::{Path, PathBuf};

/// Function words of several languages and scripts. The probe lives in this
/// test only: it detects a list in Brain source, it is not one Brain uses.
const PROBES: &[&str] = &[
    // en
    "i",
    "me",
    "my",
    "mine",
    "you",
    "your",
    "yours",
    "we",
    "us",
    "our",
    "he",
    "him",
    "his",
    "she",
    "her",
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
    "of",
    "and",
    "or",
    "to",
    "in",
    "is",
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
    "der",
    "die",
    "das",
    "ein",
    "eine",
    "und",
    // es
    "yo",
    "mi",
    "tú",
    "tu",
    "nosotros",
    "usted",
    "el",
    "la",
    "los",
    "las",
    "un",
    "una",
    "y",
    "de",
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
    "le",
    "les",
    "une",
    "et",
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
    // zh
    "我",
    "你",
    "您",
    "我们",
    "他",
    "她",
    "的",
    // ar
    "أنا",
    "أنت",
    "نحن",
    "هو",
    "هي",
];

/// One string literal: its unescaped-enough content and where it ends.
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

/// The source without its trailing test module.
fn production(source: &str) -> &str {
    let mut search = 0;
    while let Some(at) = source[search..].find("#[cfg(test)]") {
        let at = search + at;
        let after = source[at + "#[cfg(test)]".len()..].trim_start();
        if after.starts_with("mod ") {
            return &source[..at];
        }
        search = at + 1;
    }
    source
}

/// Each list of adjacent literals with two or more function words, as `file:line`.
fn word_lists(path: &Path, source: &str) -> Vec<String> {
    let source = production(source);
    let literals = literals(source);
    let probe =
        |literal: &Literal| PROBES.contains(&literal.content.trim().to_lowercase().as_str());
    let mut lists = Vec::new();
    let mut group: Vec<&Literal> = Vec::new();
    let mut flush = |group: &mut Vec<&Literal>| {
        if group.iter().filter(|literal| probe(literal)).count() >= 2 {
            let line = source[..group[0].start].matches('\n').count() + 1;
            lists.push(format!("{}:{line}", path.display()));
        }
        group.clear();
    };
    for literal in &literals {
        let joined = group.last().is_some_and(|previous| {
            source[previous.end..literal.start]
                .chars()
                .all(|ch| ch.is_whitespace() || matches!(ch, ',' | '|' | '&'))
        });
        if !joined {
            flush(&mut group);
        }
        group.push(literal);
    }
    flush(&mut group);
    lists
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

#[test]
fn brain_source_holds_no_list_of_function_words_in_any_language() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in fs::read_dir(&crates).unwrap().flatten() {
        if entry.file_name() != "vendor" {
            sources(&entry.path().join("src"), &mut files);
        }
    }
    assert!(files.len() > 100, "scanned only {} files", files.len());
    let lists: Vec<String> = files
        .iter()
        .flat_map(|path| word_lists(path, &fs::read_to_string(path).unwrap()))
        .collect();
    assert!(lists.is_empty(), "word lists in Brain source: {lists:#?}");
}

#[test]
fn the_scan_finds_a_list_of_articles_and_ignores_comments_and_tests() {
    let path = Path::new("probe.rs");
    let list = "fn f(n: &str) { for a in [\"the \", \"a \", \"an \"] {} }";
    assert_eq!(word_lists(path, list).len(), 1);
    let pattern = "fn f(n: &str) -> bool { matches!(n, \"ich\" | \"du\") }";
    assert_eq!(word_lists(path, pattern).len(), 1);
    let single = "fn f() -> &'static str { \"you\" }";
    assert!(word_lists(path, single).is_empty());
    let comment = "// [\"the\", \"a\"]\nfn f() {}";
    assert!(word_lists(path, comment).is_empty());
    let test = "fn f() {}\n#[cfg(test)]\nmod tests { const W: [&str; 2] = [\"我\", \"你\"]; }";
    assert!(word_lists(path, test).is_empty());
}
