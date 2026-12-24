//! A 16-byte id that names a serde codec decodes only from a 16-byte CBOR
//! byte string.
//!
//! `serde_bytes` on a `[u8; 16]` also accepts a CBOR array of 16 integers,
//! so one id would have two accepted wire shapes. The strict family in
//! `cbor` (`byte_array16` and its `Option`/`Vec` wrappers) accepts the byte
//! string only. This checks every 16-byte field declaration in the crate's
//! source, requests and responses alike, so a field added or edited later is
//! held to the same rule.

use std::path::{Path, PathBuf};

/// The codec each 16-byte field shape must name, by the codec's module name.
fn strict_codecs(shape: &str) -> Option<&'static [&'static str]> {
    match shape {
        "id" => Some(&["byte_array16"]),
        "Option<id>" => Some(&["opt_byte_array16", "opt_strict_byte_array16"]),
        "Vec<id>" => Some(&["vec_byte_array16"]),
        "Option<Vec<id>>" => Some(&["opt_vec_byte_array16"]),
        _ => None,
    }
}

/// The field's type with every 16-byte id spelling folded to `id`.
fn shape(ty: &str) -> String {
    ty.replace("[u8; 16]", "id")
        .replace("WireUuid", "id")
        .replace(' ', "")
}

/// `<vis> <name>: <type>,` → `(name, type)`.
fn field(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("pub ").unwrap_or(trimmed);
    let (name, after) = rest.split_once(':')?;
    let name = name.trim();
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return None;
    }
    let ty = after.trim().strip_suffix(',')?;
    Some((name.to_string(), ty.to_string()))
}

/// The module path a `with = "..."` or `deserialize_with = "..."` names.
fn codec(attributes: &str) -> Option<&str> {
    for key in ["deserialize_with", "with"] {
        let mut rest = attributes;
        while let Some(at) = rest.find(key) {
            let after = rest[at + key.len()..].trim_start();
            let preceded = rest[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric() && c != '_');
            if preceded {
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

#[test]
fn every_sixteen_byte_id_with_a_serde_codec_names_the_strict_byte_string_codec() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0;
    let mut failures = String::new();
    for file in rust_files(&src) {
        let text = std::fs::read_to_string(&file).expect("read source");
        let name = file.strip_prefix(&src).unwrap_or(&file).display();
        let mut attributes = String::new();
        let mut open_attribute = false;
        for (lineno, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if open_attribute || trimmed.starts_with("#[") {
                attributes.push_str(trimmed);
                attributes.push(' ');
                let opened = attributes.matches('[').count();
                let closed = attributes.matches(']').count();
                open_attribute = opened > closed;
                continue;
            }
            if trimmed.starts_with("//") {
                continue;
            }
            if let Some((field_name, ty)) = field(line) {
                let shape = shape(&ty);
                if let Some(strict) = strict_codecs(&shape) {
                    if let Some(path) = codec(&attributes) {
                        checked += 1;
                        let module = path.rsplit("::").next().unwrap_or(path);
                        if !strict.contains(&module) {
                            failures.push_str(&format!(
                                "\n    {name}:{} `{field_name}: {ty}` uses `{path}`; \
                                 expected one of {strict:?}",
                                lineno + 1
                            ));
                        }
                    }
                }
            }
            attributes.clear();
        }
    }

    assert!(
        checked > 100,
        "only {checked} 16-byte fields with a codec were found; the parser is broken, \
         not the protocol"
    );
    assert!(
        failures.is_empty(),
        "a 16-byte id names a codec that also accepts an array of integers:{failures}"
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
