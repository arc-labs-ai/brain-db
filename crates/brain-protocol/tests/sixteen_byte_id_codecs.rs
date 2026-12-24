//! Every 16-byte id a wire type carries decodes only from a 16-byte CBOR byte
//! string.
//!
//! Serde's own codec for a `[u8; 16]` writes and reads a CBOR array of 16
//! integers, and `serde_bytes` on a `[u8; 16]` accepts both that array and a
//! byte string, so one id would have two wire shapes. The strict family in
//! `cbor` (`byte_array16` and its `Option`/`Vec` wrappers) writes and accepts
//! the byte string only. This checks every 16-byte field of every type in the
//! crate that serde encodes field by field, requests and responses alike, and
//! requires each one to name a strict codec: a field added or edited later is
//! held to the same rule. A 16-byte id in a declaration this parser does not
//! recognise fails the check rather than passing unexamined.

use std::path::{Path, PathBuf};

/// Every 16-byte id spelling folds to this token before a type is matched.
const ID: &str = "Id16";

/// The codec each 16-byte field shape must name, by the codec's module name.
fn strict_codecs(shape: &str) -> Option<&'static [&'static str]> {
    match shape {
        "Id16" => Some(&["byte_array16"]),
        "Option<Id16>" => Some(&["opt_byte_array16", "opt_strict_byte_array16"]),
        "Vec<Id16>" | "&[Id16]" => Some(&["vec_byte_array16"]),
        "Option<Vec<Id16>>" => Some(&["opt_vec_byte_array16"]),
        _ => None,
    }
}

/// Every module-level alias of a 16-byte array declared in `text`
/// (`type X = [u8; 16];`, or an alias of such an alias), added to `aliases`.
/// An associated type inside an impl is indented and is not an alias.
fn collect_aliases(text: &str, aliases: &mut Vec<String>) -> bool {
    let mut grew = false;
    for line in text.lines() {
        let rest = line.strip_prefix("pub ").unwrap_or(line);
        let Some(rest) = rest.strip_prefix("type ") else {
            continue;
        };
        let Some((name, ty)) = rest.split_once('=') else {
            continue;
        };
        let name = name.trim();
        let ty = ty.trim().trim_end_matches(';').trim();
        let is_id = ty.replace(' ', "") == "[u8;16]" || aliases.iter().any(|a| a == ty);
        if is_id && is_ident(name) && !aliases.iter().any(|a| a == name) {
            aliases.push(name.to_string());
            grew = true;
        }
    }
    grew
}

fn is_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// `text` with every 16-byte id spelling (`[u8; 16]` or an alias, as a whole
/// word) folded to [`ID`] and spaces removed.
fn fold(text: &str, aliases: &[String]) -> String {
    let compact = text.replace(' ', "").replace("[u8;16]", ID);
    let mut out = String::with_capacity(compact.len());
    let mut word = String::new();
    for c in compact.chars().chain(std::iter::once('\0')) {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if aliases.contains(&word) {
            out.push_str(ID);
        } else {
            out.push_str(&word);
        }
        word.clear();
        if c != '\0' {
            out.push(c);
        }
    }
    out
}

/// The field's folded type with a reference's lifetime dropped.
fn shape(folded_ty: &str) -> String {
    match folded_ty.strip_prefix("&'") {
        Some(rest) => {
            let ty = rest.trim_start_matches(|c: char| c.is_alphanumeric() || c == '_');
            format!("&{ty}")
        }
        None => folded_ty.to_string(),
    }
}

/// Leading `#[...]` attributes of `s`: `(attributes, rest, still_open)`.
fn split_attributes(s: &str) -> (String, &str, bool) {
    let mut rest = s.trim_start();
    let mut attributes = String::new();
    while rest.starts_with("#[") {
        let mut depth = 0usize;
        let mut end = None;
        for (i, c) in rest.char_indices() {
            match c {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        match end {
            Some(end) => {
                attributes.push_str(&rest[..end]);
                attributes.push(' ');
                rest = rest[end..].trim_start();
            }
            None => {
                attributes.push_str(rest);
                attributes.push(' ');
                return (attributes, "", true);
            }
        }
    }
    (attributes, rest, false)
}

/// `<vis> <name>: <type>,` → `(name, type)`.
fn field(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("pub ").unwrap_or(trimmed);
    let (name, after) = rest.split_once(':')?;
    let name = name.trim();
    if !is_ident(name) {
        return None;
    }
    let ty = after.trim().strip_suffix(',')?;
    Some((name.to_string(), ty.to_string()))
}

/// The elements of a tuple struct or tuple variant declared on one line
/// (`Name(<elem>, <elem>)`), split at top-level commas.
fn tuple_elements(line: &str) -> Option<Vec<String>> {
    let open = line.find('(')?;
    let head = line[..open].trim();
    let name = head.rsplit(' ').next().unwrap_or(head);
    let name = name.split('<').next().unwrap_or(name);
    if !is_ident(name) {
        return None;
    }
    let mut depth = 0i32;
    let mut elements = Vec::new();
    let mut current = String::new();
    for c in line[open + 1..].chars() {
        match c {
            '(' | '[' | '<' => depth += 1,
            ')' if depth == 0 => {
                if !current.trim().is_empty() {
                    elements.push(current.trim().to_string());
                }
                return Some(elements);
            }
            ')' | ']' | '>' => depth -= 1,
            ',' if depth == 0 => {
                elements.push(current.trim().to_string());
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    None
}

/// The module path a `with = "..."` or `deserialize_with = "..."` names.
fn codec(attributes: &str) -> Option<&str> {
    for key in ["deserialize_with", "with"] {
        let mut rest = attributes;
        while let Some(at) = rest.find(key) {
            let after = rest[at + key.len()..].trim_start();
            if preceded_by_boundary(rest, at) {
                if let Some(value) = after.strip_prefix('=') {
                    let value = value.trim_start().strip_prefix('"')?;
                    return value.split('"').next();
                }
            }
            rest = &rest[at + key.len()..];
        }
    }
    None
}

fn preceded_by_boundary(text: &str, at: usize) -> bool {
    text[..at]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_alphanumeric() && c != '_')
}

/// Whether `attributes` holds `word` as a whole identifier.
fn has_word(attributes: &str, word: &str) -> bool {
    attributes
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w == word)
}

/// Whether `attributes` sets the serde container key `key = ...`.
fn sets_key(attributes: &str, key: &str) -> bool {
    let mut rest = attributes;
    while let Some(at) = rest.find(key) {
        let after = rest[at + key.len()..].trim_start();
        let followed = !after.starts_with(|c: char| c.is_alphanumeric() || c == '_');
        if preceded_by_boundary(rest, at) && followed && after.starts_with('=') {
            return true;
        }
        rest = &rest[at + key.len()..];
    }
    false
}

/// Whether the item these attributes precede is encoded field by field by a
/// serde derive: it derives `Serialize` without `into`, or `Deserialize`
/// without `from`/`try_from`.
fn encodes_fields(attributes: &str) -> bool {
    let serializes = has_word(attributes, "Serialize") && !sets_key(attributes, "into");
    let deserializes = has_word(attributes, "Deserialize")
        && !sets_key(attributes, "from")
        && !sets_key(attributes, "try_from");
    serializes || deserializes
}

/// The declared item a line opens, when it is a struct or enum.
fn opens_item(line: &str) -> bool {
    let rest = line.strip_prefix("pub ").unwrap_or(line);
    rest.starts_with("struct ") || rest.starts_with("enum ")
}

/// A serde-encoded struct or enum being read.
struct Item {
    depth: i32,
    opened: bool,
}

struct Checker<'a> {
    aliases: &'a [String],
    checked: usize,
    failures: String,
}

impl Checker<'_> {
    /// Check one 16-byte declaration of `ty` under `attributes`.
    fn check(&mut self, at: &str, name: &str, ty: &str, attributes: &str) {
        if has_word(attributes, "skip") {
            return;
        }
        let shape = shape(ty);
        let Some(strict) = strict_codecs(&shape) else {
            self.failures.push_str(&format!(
                "\n    {at} `{name}: {ty}` has no strict byte-string codec for its shape"
            ));
            return;
        };
        self.checked += 1;
        match codec(attributes) {
            Some(path) => {
                let module = path.rsplit("::").next().unwrap_or(path);
                if !strict.contains(&module) {
                    self.failures.push_str(&format!(
                        "\n    {at} `{name}: {ty}` uses `{path}`; expected one of {strict:?}"
                    ));
                }
            }
            None => self.failures.push_str(&format!(
                "\n    {at} `{name}: {ty}` names no codec; expected one of {strict:?}"
            )),
        }
    }

    /// Check one declaration line of a serde-encoded item.
    fn check_line(&mut self, at: &str, declaration: &str, attributes: &str) {
        let folded = fold(declaration, self.aliases);
        if !folded.contains(ID) {
            return;
        }
        if let Some((name, _)) = field(declaration) {
            if let Some((_, ty)) = field(&folded) {
                self.check(at, &name, &ty, attributes);
                return;
            }
        }
        if let Some(elements) = tuple_elements(declaration) {
            let mut recognised = false;
            for (index, element) in elements.iter().enumerate() {
                let (inline, rest, _) = split_attributes(element);
                let rest = rest.strip_prefix("pub ").unwrap_or(rest);
                let ty = fold(rest, self.aliases);
                if ty.contains(ID) {
                    recognised = true;
                    self.check(at, &format!(".{index}"), &ty, &inline);
                }
            }
            if recognised {
                return;
            }
        }
        self.failures.push_str(&format!(
            "\n    {at} `{}` declares a 16-byte id this check cannot read",
            declaration.trim()
        ));
    }
}

#[test]
fn every_sixteen_byte_id_a_wire_type_carries_names_the_strict_byte_string_codec() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files: Vec<(PathBuf, String)> = rust_files(&src)
        .into_iter()
        .map(|file| {
            let text = std::fs::read_to_string(&file).expect("read source");
            (file, text)
        })
        .collect();
    let mut aliases = Vec::new();
    while files.iter().fold(false, |grew, (_, text)| {
        collect_aliases(text, &mut aliases) || grew
    }) {}
    assert!(
        aliases.iter().any(|a| a == "WireUuid"),
        "the `WireUuid` alias was not found; the parser is broken, not the protocol"
    );

    let mut checker = Checker {
        aliases: &aliases,
        checked: 0,
        failures: String::new(),
    };
    for (file, text) in &files {
        let name = file.strip_prefix(&src).unwrap_or(file).display();
        let mut attributes = String::new();
        let mut open_attribute = false;
        let mut item: Option<Item> = None;
        for (lineno, line) in text.lines().enumerate() {
            let at = format!("{name}:{}", lineno + 1);
            let trimmed = line.trim();
            let declaration = if open_attribute {
                attributes.push_str(trimmed);
                attributes.push(' ');
                open_attribute = attributes.matches('[').count() > attributes.matches(']').count();
                continue;
            } else if trimmed.starts_with("#[") {
                let (leading, rest, open) = split_attributes(trimmed);
                attributes.push_str(&leading);
                open_attribute = open;
                if rest.is_empty() {
                    continue;
                }
                rest
            } else {
                trimmed
            };
            if declaration.starts_with("//") {
                continue;
            }
            if item.is_none() && opens_item(declaration) && encodes_fields(&attributes) {
                item = Some(Item {
                    depth: 0,
                    opened: false,
                });
                let header = declaration.split('{').next().unwrap_or(declaration);
                if header.contains('(') {
                    checker.check_line(&at, header, "");
                }
            } else if item.is_some() {
                checker.check_line(&at, declaration, &attributes);
            }
            if let Some(open) = item.as_mut() {
                let opens = declaration.matches('{').count() as i32;
                let closes = declaration.matches('}').count() as i32;
                open.depth += opens - closes;
                open.opened |= opens > 0;
                let unit_or_tuple = !open.opened && declaration.ends_with(';');
                if unit_or_tuple || (open.opened && open.depth <= 0) {
                    item = None;
                }
            }
            attributes.clear();
        }
    }

    assert!(
        checker.checked > 100,
        "only {} 16-byte fields were found; the parser is broken, not the protocol",
        checker.checked
    );
    assert!(
        checker.failures.is_empty(),
        "a 16-byte id is not held to the strict byte-string codec:{}",
        checker.failures
    );
}

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(rust_files(&path));
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
    out.sort();
    out
}
