//! Source positions for validator errors.
//!
//! Locations refer to the submitted DSL. A document-wide rejection or an
//! issue in a composed schema can have no location in that document.

use std::cell::Cell;

use super::ast::Schema;
use super::validator::{
    validate_with, DeclaredContext, SourceSpan, ValidatedSchema, ValidationError,
    ValidationErrorCode, ValidationErrors,
};

/// [`validate`](super::validator::validate), with each error's `source_span`
/// resolved against `source` (the
/// text `schema` was parsed from) when the validator left it empty.
///
/// # Errors
/// The same errors as [`validate`](super::validator::validate), now positioned.
pub fn validate_located(
    source: &str,
    schema: &Schema,
) -> Result<ValidatedSchema, ValidationErrors> {
    validate_located_with(source, schema, &DeclaredContext::default())
}

/// [`validate_located`], resolving type references against `ctx` as well as
/// the document's own declarations. Spans still point into `source`, because
/// every error is about the uploaded document.
pub fn validate_located_with(
    source: &str,
    schema: &Schema,
    ctx: &DeclaredContext,
) -> Result<ValidatedSchema, ValidationErrors> {
    validate_with(schema, ctx).map_err(|mut errors| {
        locate_spans(source, &mut errors);
        errors
    })
}

/// Fill in `source_span` for every error that lacks one and can be placed.
pub fn locate_spans(source: &str, errors: &mut ValidationErrors) {
    if errors.iter().all(|error| error.source_span.is_some()) {
        return;
    }
    let lines: Vec<&str> = source.lines().collect();
    for e in errors.iter_mut().filter(|e| e.source_span.is_none()) {
        e.source_span = locate(&lines, e);
    }
}

const DEF_KINDS: [&str; 6] = [
    "entity_type",
    "predicate",
    "relation_type",
    "extractor",
    "kind",
    "label_group",
];

fn locate(lines: &[&str], error: &ValidationError) -> Option<SourceSpan> {
    if error.code == ValidationErrorCode::NamespaceMissing {
        return Some(SourceSpan {
            line: 1,
            column: 1,
            length: 0,
        });
    }
    let message = error.message.as_str();
    // protocol-token: schema language keyword or validator message
    if message.starts_with("namespace ") {
        let line = lines
            .iter()
            // protocol-token: schema language keyword or validator message
            .position(|line| line.split_whitespace().next() == Some("namespace"))?;
        let name = definition_prefix(lines[line]).split_whitespace().nth(1)?;
        // protocol-token: schema language keyword or validator message
        let at = lines[line].find("namespace")? + "namespace".len();
        return token_span_from(lines, line, at, name);
    }
    // protocol-token: schema language keyword or validator message
    if let Some(rest) = message.strip_prefix("kind name ") {
        let name = first_quoted(rest)?;
        return def_span(lines, "kind", name, 1);
    }

    // A duplicate is located at the repeated declaration.
    // protocol-token: schema language keyword or validator message
    if let Some(rest) = message.strip_prefix("duplicate ") {
        let (kind, rest) = split_kind(rest)?;
        let name = first_quoted(rest)?;
        return def_span(lines, kind, name, 2);
    }

    if let Some((kind, rest)) = split_kind(message) {
        // protocol-token: schema language keyword or validator message
        let rest = rest.strip_prefix("name ").unwrap_or(rest);
        let name = first_quoted(rest)?;
        let (start, end) = def_block(lines, Some(kind), name, 1)?;
        let detail = rest.split_once(": ").map_or("", |(_, d)| d);
        return field_span(lines, start, end, detail).or_else(|| def_name_span(lines, start, name));
    }

    let (head, _) = message.split_once(": ")?;
    let (owner, attr) = head.split_once('.')?;
    let (start, end) = def_block(lines, None, owner, 1)?;
    find_token_in_line_starting(lines, start + 1, end, attr, attr)
        .or_else(|| def_name_span(lines, start, owner))
}

/// Refine to the field a detail message names.
fn field_span(lines: &[&str], start: usize, end: usize, detail: &str) -> Option<SourceSpan> {
    // protocol-token: schema language keyword or validator message
    let entry = if let Some(entry) = detail.strip_prefix("label ") {
        Some(("labels", entry, "duplicates another label key"))
    } else {
        detail
            // protocol-token: schema language keyword or validator message
            .strip_prefix("roles name ")
            .map(|entry| ("roles", entry, "must be valid and distinct"))
    };
    if let Some((field, entry, duplicate_detail)) = entry {
        let name = first_quoted(entry)?;
        // protocol-token: schema language keyword or validator message
        let clause = if field == "roles" {
            let rest = entry.strip_prefix('"')?.get(name.len() + 1..)?;
            match rest.split_whitespace().next() {
                Some(clause @ ("slot" | "of")) => Some(clause),
                _ => None,
            }
        } else {
            None
        };
        let position = |occurrence| {
            declaration_field_span(
                lines,
                start,
                end,
                field,
                Some(FieldEntry {
                    name,
                    occurrence,
                    clause,
                }),
            )
        };
        if entry.ends_with(duplicate_detail) {
            return position(2).or_else(|| position(1));
        }
        return position(1);
    }

    let field = match detail.split_whitespace().next()? {
        "alias" => Some("aliases"), // protocol-token: schema language keyword or validator message
        // protocol-token: schema language keyword or validator message
        "role" if detail.starts_with("role ordinals") => Some("roles"),
        field @ ("gliner_label" | "roles" | "inverse" | "relation" | "fact_types") => Some(field),
        _ => None,
    };
    if let Some(field) = field {
        return declaration_field_span(lines, start, end, field, None);
    }

    let quoted = first_quoted(detail);
    let at = |key: &str| match quoted {
        Some(tok) => find_token_in_line_starting(lines, start + 1, end, key, tok),
        None => find_token_in_line_starting(lines, start + 1, end, key, key),
    };
    if detail.starts_with("from_type") {
        return at("from:");
    }
    if detail.starts_with("to_type") {
        return at("to:");
    }
    if detail.starts_with("subject Entity<") {
        return at("subject:");
    }
    // protocol-token: schema language keyword or validator message
    if detail.starts_with("object Entity<") || detail.starts_with("kind ") {
        return find_token_in_line_starting(
            lines,
            start + 1,
            end,
            "object:",
            quoted.unwrap_or("object"),
        );
    }
    if detail.starts_with("`symmetric") {
        return find_token_in_line_starting(lines, start + 1, end, "symmetric:", "symmetric");
    }
    if detail.starts_with("`hierarchy") {
        return find_token_in_line_starting(lines, start + 1, end, "hierarchy:", "hierarchy");
    }
    // protocol-token: schema language keyword or validator message
    if detail.starts_with("target ") {
        return at("target:");
    }
    // protocol-token: schema language keyword or validator message
    if let Some(r) = detail.strip_prefix("field ") {
        // A repeated field: point at its second occurrence.
        let field = r.split_whitespace().next()?;
        let key = format!("{field}:");
        let first = find_line_starting(lines, start + 1, end, &key)?;
        return find_token_in_line_starting(lines, first + 1, end, &key, field);
    }
    for key in ["confidence_threshold", "confidence"] {
        if detail.starts_with(key) {
            return find_token_in_line_starting(lines, start + 1, end, &format!("{key}:"), key);
        }
    }
    None
}

struct FieldEntry<'a> {
    name: &'a str,
    occurrence: usize,
    clause: Option<&'a str>,
}

fn declaration_field_span(
    lines: &[&str],
    start: usize,
    end: usize,
    field: &str,
    entry: Option<FieldEntry<'_>>,
) -> Option<SourceSpan> {
    let in_string = Cell::new(false);
    let mut tokens =
        (start..end).flat_map(|line| declaration_tokens(lines[line], &in_string, line));
    tokens.find(|(_, _, token)| *token == "{")?;
    let mut braces = 1;
    let (line, offset) = loop {
        let (line, offset, token) = tokens.next()?;
        match token {
            "{" => braces += 1,
            "}" if braces == 1 => return None,
            "}" => braces -= 1,
            token if braces == 1 && token == field => break (line, offset),
            _ => {}
        }
    };
    if tokens.next()?.2 != ":" {
        return None;
    }
    let Some(FieldEntry {
        name,
        mut occurrence,
        clause,
    }) = entry
    else {
        return token_span_from(lines, line, offset, field);
    };
    if tokens.next()?.2 != "[" {
        return None;
    }

    let mut depth = 1;
    let mut in_type_reference = false;
    let mut entry_start = true;
    let mut matched = false;
    while let Some((line, offset, token)) = tokens.next() {
        if entry_start && token == name {
            occurrence -= 1;
            if occurrence == 0 {
                if clause.is_none() {
                    return token_span_from(lines, line, offset, name);
                }
                matched = true;
            }
        } else if matched && depth == 1 && !in_type_reference && clause == Some(token) {
            let (line, offset, value) = tokens.next()?;
            return token_span_from(lines, line, offset, value);
        }
        entry_start = depth == 1 && token == ",";
        if entry_start && matched {
            break;
        }
        match token {
            "[" => depth += 1,
            "]" if depth == 1 => break,
            "]" => depth -= 1,
            "<" => in_type_reference = true,
            ">" => in_type_reference = false,
            _ => {}
        }
    }
    None
}

fn declaration_tokens<'a>(
    source: &'a str,
    in_string: &'a Cell<bool>,
    line: usize,
) -> impl Iterator<Item = (usize, usize, &'a str)> {
    let mut chars = source.char_indices().peekable();
    std::iter::from_fn(move || {
        while let Some((offset, ch)) = chars.next() {
            match ch {
                '\\' if in_string.get() => {
                    chars.next();
                }
                '"' => in_string.set(!in_string.get()),
                _ if in_string.get() || ch.is_whitespace() => {}
                '#' => return None,
                _ => {
                    if ch.is_ascii_alphanumeric() || ch == '_' {
                        while chars
                            .next_if(|(_, ch)| ch.is_ascii_alphanumeric() || *ch == '_')
                            .is_some()
                        {}
                    }
                    let end = chars.peek().map_or(source.len(), |&(offset, _)| offset);
                    return Some((line, offset, &source[offset..end]));
                }
            }
        }
        None
    })
}

/// Split a leading definition keyword off `s` (`"predicate \"x\": …"`).
fn split_kind(s: &str) -> Option<(&'static str, &str)> {
    DEF_KINDS.iter().find_map(|k| {
        s.strip_prefix(k)
            .and_then(|r| r.strip_prefix(' '))
            .map(|r| (*k, r))
    })
}

/// The first `"…"` in `s` (validator messages quote names with `{:?}`).
fn first_quoted(s: &str) -> Option<&str> {
    let start = s.find('"')? + 1;
    let len = s[start..].find('"')?;
    Some(&s[start..start + len])
}

/// `[start, end)` line range of the `nth` definition of `name` (of `kind`, or
/// of any kind), ending before the next `define`.
fn def_block(lines: &[&str], kind: Option<&str>, name: &str, nth: usize) -> Option<(usize, usize)> {
    let mut seen = 0;
    let start = lines.iter().position(|line| {
        let hit = def_head(line).is_some_and(|(def_kind, def_name)| {
            kind.is_none_or(|kind| kind == def_kind) && name == def_name
        });
        if hit {
            seen += 1;
        }
        hit && seen == nth
    })?;
    let end = lines[start + 1..]
        .iter()
        .position(|line| def_head(line).is_some())
        .map_or(lines.len(), |p| start + 1 + p);
    Some((start, end))
}

fn def_span(lines: &[&str], kind: &str, name: &str, nth: usize) -> Option<SourceSpan> {
    let (start, _) = def_block(lines, Some(kind), name, nth)?;
    def_name_span(lines, start, name)
}

fn def_head(line: &str) -> Option<(&str, &str)> {
    let mut words = definition_prefix(line).split_whitespace();
    // protocol-token: schema language keyword or validator message
    if words.next()? != "define" {
        return None;
    }
    let kind = words.next()?;
    let name = words.next()?;
    (DEF_KINDS.contains(&kind) && words.next().is_none()).then_some((kind, name))
}

fn def_name_span(lines: &[&str], start: usize, name: &str) -> Option<SourceSpan> {
    let head = definition_prefix(lines[start]);
    let at = head.trim_end().len().checked_sub(name.len())?;
    token_span_from(lines, start, at, name)
}

fn definition_prefix(line: &str) -> &str {
    line.split_once(['{', '#'])
        .map_or(line, |(prefix, _)| prefix)
}

fn find_line_starting(lines: &[&str], from: usize, to: usize, prefix: &str) -> Option<usize> {
    (from..to.min(lines.len())).find(|&i| lines[i].trim_start().starts_with(prefix))
}

fn find_token_in_line_starting(
    lines: &[&str],
    from: usize,
    to: usize,
    prefix: &str,
    token: &str,
) -> Option<SourceSpan> {
    let i = find_line_starting(lines, from, to, prefix)?;
    token_span(lines, i, token)
}

/// Span of the first whole-word `token` on line `i` (1-based line and column,
/// counted in characters).
fn token_span(lines: &[&str], i: usize, token: &str) -> Option<SourceSpan> {
    token_span_from(lines, i, 0, token)
}

fn token_span_from(lines: &[&str], i: usize, mut from: usize, token: &str) -> Option<SourceSpan> {
    if token.is_empty() {
        return None;
    }
    let line = lines.get(i)?;
    while let Some(off) = line[from..].find(token) {
        let at = from + off;
        let before = line[..at].chars().next_back();
        let after = line[at + token.len()..].chars().next();
        let boundary = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric() && c != '_');
        if boundary(before) && boundary(after) {
            return Some(SourceSpan {
                line: u32::try_from(i + 1).ok()?,
                column: u32::try_from(line[..at].chars().count() + 1).ok()?,
                length: u32::try_from(token.chars().count()).ok()?,
            });
        }
        from = at + token.len();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::parser::parse_schema;
    use crate::schema::validator::ValidationErrorCode as C;

    fn validate_text(source: &str) -> Result<ValidatedSchema, ValidationErrors> {
        let schema = parse_schema(source).expect("parses");
        validate_located(source, &schema)
    }

    fn spans(src: &str) -> Vec<(C, u32, u32, u32)> {
        let errs = validate_text(src).expect_err("invalid");
        errs.iter()
            .map(|e| {
                let s = e
                    .source_span
                    .unwrap_or_else(|| panic!("unplaced: {}", e.message));
                (e.code, s.line, s.column, s.length)
            })
            .collect()
    }

    #[test]
    fn unresolved_relation_endpoint_points_at_the_bad_type() {
        let src = "namespace acme\ndefine entity_type Env { }\ndefine relation_type clones {\n    from: Env\n    to: TargetAp\n}\n";
        assert_eq!(spans(src), vec![(C::UnresolvedTypeRef, 5, 9, 8)]);
    }

    #[test]
    fn predicate_kind_object_mismatch_points_at_the_object() {
        let src = "namespace acme\ndefine entity_type Env { }\ndefine predicate best {\n    kind: Preference\n    object: Entity<Env>\n}\n";
        assert_eq!(spans(src), vec![(C::PredicateKindObjectMismatch, 5, 20, 3)]);
    }

    #[test]
    fn unresolved_predicate_object_points_at_the_type() {
        let src =
            "namespace acme\ndefine predicate p {\n    kind: Fact\n    object: Entity<Nope>\n}\n";
        assert_eq!(spans(src), vec![(C::UnresolvedTypeRef, 4, 20, 4)]);
    }

    #[test]
    fn symmetric_on_one_to_many_points_at_symmetric() {
        let src = "namespace acme\ndefine entity_type E { }\ndefine relation_type r {\n    from: E\n    to: E\n    cardinality: one-to-many\n    symmetric: true\n}\n";
        assert_eq!(
            spans(src),
            vec![(C::RelationCardinalitySymmetricInvalid, 7, 5, 9)]
        );
    }

    /// A hierarchy declared below `asserted` is refused, and the error points
    /// at the `hierarchy:` line rather than at the definition.
    #[test]
    fn hierarchy_below_asserted_points_at_hierarchy() {
        let src = "namespace acme\ndefine entity_type E { }\ndefine relation_type within {\n    from: E\n    to: E\n    cardinality: many-to-one\n    hierarchy: observed\n}\n";
        assert_eq!(spans(src), vec![(C::RelationHierarchyTierTooLow, 7, 5, 9)]);
    }

    #[test]
    fn duplicate_points_at_the_second_definition() {
        let src = "namespace acme\ndefine entity_type E { }\ndefine entity_type E { }\n";
        assert_eq!(spans(src), vec![(C::DuplicateDefinition, 3, 20, 1)]);
    }

    #[test]
    fn attribute_errors_point_at_the_attribute() {
        let src = "namespace acme\ndefine entity_type E {\n    attributes {\n        boss: ref<E> unique\n        n: number default \"x\"\n    }\n}\n";
        assert_eq!(
            spans(src),
            vec![
                (C::AttributeUniqueOnRefType, 4, 9, 4),
                (C::DefaultIncompatibleWithType, 5, 9, 1),
            ]
        );
    }

    #[test]
    fn namespace_errors_point_at_the_namespace() {
        assert_eq!(
            spans("namespace brain\n"),
            vec![(C::NamespaceInvalidIdentifier, 1, 11, 5)]
        );
        assert_eq!(spans("# nothing\n"), vec![(C::NamespaceMissing, 1, 1, 0)]);
    }

    #[test]
    fn extractor_errors_point_at_the_definition_or_field() {
        let src =
            "namespace acme\ndefine extractor x {\n    kind: pattern\n    target: entity Nope\n}\n";
        let got = spans(src);
        assert!(got.contains(&(C::UnresolvedTypeRef, 4, 20, 4)), "{got:?}");
        assert!(
            got.contains(&(C::ExtractorMissingRequired, 2, 18, 1)),
            "{got:?}"
        );
    }

    #[test]
    fn located_is_identity_on_valid_schemas() {
        assert!(validate_text("namespace acme\ndefine entity_type E { }\n").is_ok());
    }
}
