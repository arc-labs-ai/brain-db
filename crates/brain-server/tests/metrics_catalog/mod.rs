//! Shared catalog of the metric families Brain exposes, read from the
//! `Family` tables and `Exposition` calls in `src/metrics/format/`.

#![cfg(target_os = "linux")]
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

pub const SCRAPE_INJECTED_LABELS: &[&str] = &["instance", "job"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricKind {
    Counter,
    Gauge,
    Histogram,
    Summary,
}

#[derive(Debug)]
pub struct MetricFamily {
    pub name: String,
    pub kind: MetricKind,
    pub labels: BTreeSet<String>,
    pub site_count: usize,
}

#[derive(Debug)]
pub struct Catalog {
    families: BTreeMap<String, MetricFamily>,
    sites: BTreeSet<String>,
    unrecognized: Vec<(String, usize)>,
}

/// Exposition methods that write one sample: `out.<method>(&FAMILY, labels, ..)`.
const SAMPLE_METHODS: &[&str] = &[
    "counter",
    "gauge_i64",
    "gauge_u64",
    "gauge_f64",
    "histogram",
    "info",
];

/// One `let <ident> = [("key", value), ..];` label array in a format file.
#[derive(Clone)]
struct LabelAssignment {
    offset: usize,
    ident: String,
    labels: BTreeSet<String>,
}

impl Catalog {
    /// Reads every file of `src/metrics/format/`, up to its `#[cfg(test)]`
    /// module. A family is declared by a `const NAME: Family` that an
    /// `out.family(&NAME)` header call names; a site is an
    /// `out.<sample method>(&NAME, labels, ..)` call whose labels are an
    /// inline `&[("key", ..)]` array or a `let` binding of one.
    pub fn parse() -> Catalog {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("metrics")
            .join("format");
        let mut paths: Vec<_> = fs::read_dir(&dir)
            .expect("read metrics format directory")
            .map(|entry| entry.expect("format directory entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
            .collect();
        paths.sort();

        let mut sources = Vec::new();
        for path in paths {
            let mut text = fs::read_to_string(&path).expect("read metrics format file");
            if let Some(end) = text.find("#[cfg(test)]") {
                text.truncate(end);
            }
            let file = path
                .file_name()
                .expect("format file name")
                .to_string_lossy()
                .into_owned();
            sources.push((file, text));
        }

        let mut constants = BTreeMap::new();
        for (_, text) in &sources {
            constants.extend(family_constants(text));
        }

        let mut families = BTreeMap::new();
        for (_, text) in &sources {
            for (_, start, end) in method_calls(text, "family") {
                let args = split_args(&text[start + 1..end]);
                let Some((name, kind)) = args
                    .first()
                    .and_then(|arg| constant_ident(arg))
                    .and_then(|ident| constants.get(ident))
                else {
                    continue;
                };
                families.insert(
                    name.clone(),
                    MetricFamily {
                        name: name.clone(),
                        kind: *kind,
                        labels: BTreeSet::new(),
                        site_count: 0,
                    },
                );
            }
        }

        let mut sites = BTreeSet::new();
        let mut unrecognized = Vec::new();
        for (file, text) in &sources {
            let assignments = label_assignments(text);
            let mut calls = Vec::new();
            for method in SAMPLE_METHODS {
                calls.extend(method_calls(text, method));
            }
            calls.sort_by_key(|(_, start, _)| *start);
            for (method, start, end) in calls {
                let args = split_args(&text[start + 1..end]);
                let line = text[..start].bytes().filter(|b| *b == b'\n').count() + 1;
                let name = args
                    .first()
                    .and_then(|arg| constant_ident(arg))
                    .and_then(|ident| constants.get(ident))
                    .map(|(name, _)| name.clone());
                let labels = args.get(1).and_then(|arg| {
                    let arg = arg.trim();
                    let ident = arg.strip_prefix('&').unwrap_or(arg).trim();
                    if ident.starts_with('[') {
                        label_keys(ident)
                    } else if is_ident(ident) {
                        resolve_assignment(&assignments, ident, start).map(|a| a.labels)
                    } else {
                        None
                    }
                });
                match (name, labels) {
                    (Some(name), Some(labels)) => {
                        if let Some(family) = families.get_mut(&name) {
                            family.site_count += 1;
                            family.labels.extend(labels);
                            sites.insert(name);
                        } else {
                            unrecognized.push((format!("{file}: {name}"), line));
                        }
                    }
                    (name, _) => unrecognized.push((
                        format!(
                            "{file}: {method} {}",
                            name.unwrap_or_else(|| "<unresolved>".to_string())
                        ),
                        line,
                    )),
                }
            }
        }

        Catalog {
            families,
            sites,
            unrecognized,
        }
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.families.keys().cloned().collect()
    }

    pub fn family(&self, name: &str) -> Option<&MetricFamily> {
        self.families.get(name)
    }

    pub fn resolve(&self, referenced: &str) -> Option<(&MetricFamily, Option<&'static str>)> {
        if let Some(family) = self.families.get(referenced) {
            return Some((family, None));
        }
        for suffix in ["_bucket", "_sum", "_count"] {
            if let Some(stem) = referenced.strip_suffix(suffix) {
                if let Some(family) = self.families.get(stem) {
                    if family.kind == MetricKind::Histogram {
                        return Some((family, Some(suffix)));
                    }
                }
            }
        }
        None
    }

    pub fn allowed_labels(&self, referenced: &str) -> Option<BTreeSet<String>> {
        let (family, suffix) = self.resolve(referenced)?;
        let mut labels = family.labels.clone();
        labels.extend(
            SCRAPE_INJECTED_LABELS
                .iter()
                .map(|label| (*label).to_string()),
        );
        if suffix == Some("_bucket") {
            labels.insert("le".to_string());
        }
        Some(labels)
    }

    pub fn unrecognized_sites(&self) -> &[(String, usize)] {
        &self.unrecognized
    }
}

pub fn expr_metrics(expr: &str) -> Vec<String> {
    identifiers(expr)
        .into_iter()
        .filter(|name| name.starts_with("brain_") || name.starts_with("process_"))
        .collect()
}

pub fn expr_grouping_labels(expr: &str) -> Vec<String> {
    clause_labels(expr, &["by", "without", "on", "ignoring"])
}

pub fn expr_selector_labels(expr: &str) -> Vec<(String, Vec<String>)> {
    let ids = expr.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == b'{' {
            let mut start = i;
            while start > 0 && (ids[start - 1].is_ascii_alphanumeric() || ids[start - 1] == b'_') {
                start -= 1;
            }
            let name = &expr[start..i];
            if !name.is_empty() {
                if let Some(end) = balanced_end(expr, i, b'{', b'}') {
                    let mut labels = Vec::new();
                    let body = &expr[i + 1..end];
                    for part in body.split(',') {
                        let key = part.trim().split_once('=').map(|(key, _)| key.trim());
                        if let Some(key) = key.filter(|key| is_ident(key)) {
                            labels.push(key.to_string());
                        }
                    }
                    out.push((name.to_string(), labels));
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

pub fn expr_range_functions(expr: &str) -> Vec<(String, Vec<String>)> {
    const FUNCTIONS: &[&str] = &[
        "rate",
        "irate",
        "increase",
        "resets",
        "delta",
        "idelta",
        "deriv",
        "predict_linear",
        "holt_winters",
    ];
    let mut out = Vec::new();
    for (name, start, end) in function_calls(expr) {
        if FUNCTIONS.contains(&name.as_str()) {
            out.push((name, expr_metrics(&expr[start + 1..end])));
        }
    }
    out
}

fn function_calls(text: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if text.as_bytes()[i] == b'"' {
            i = string_end(text, i).map(|end| end + 1).unwrap_or(text.len());
            continue;
        }
        if text.as_bytes()[i].is_ascii_alphabetic() || text.as_bytes()[i] == b'_' {
            let start = i;
            i += 1;
            while i < text.len()
                && (text.as_bytes()[i].is_ascii_alphanumeric() || text.as_bytes()[i] == b'_')
            {
                i += 1;
            }
            let name = &text[start..i];
            let mut open = i;
            while open < text.len() && text.as_bytes()[open].is_ascii_whitespace() {
                open += 1;
            }
            if open < text.len() && text.as_bytes()[open] == b'(' {
                if let Some(close) = balanced_end(text, open, b'(', b')') {
                    out.push((name.to_string(), open, close));
                    i = close + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

/// Every `.<method>(..)` call in `text` outside string literals, as
/// (method, open paren offset, close paren offset).
fn method_calls(text: &str, method: &str) -> Vec<(String, usize, usize)> {
    let wanted = format!(".{method}(");
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if text.as_bytes()[i] == b'"' {
            i = string_end(text, i).map(|end| end + 1).unwrap_or(text.len());
            continue;
        }
        if text.as_bytes()[i..].starts_with(wanted.as_bytes()) {
            let open = i + wanted.len() - 1;
            if let Some(close) = balanced_end(text, open, b'(', b')') {
                out.push((method.to_string(), open, close));
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn split_args(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    let mut i = 0;
    while i < text.len() {
        if text.as_bytes()[i] == b'"' {
            i = string_end(text, i).map(|end| end + 1).unwrap_or(text.len());
            continue;
        }
        match text.as_bytes()[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                out.push(text[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < text.len() {
        out.push(text[start..].trim().to_string());
    }
    out
}

fn literal(text: &str) -> Option<&str> {
    let text = text.trim();
    if !text.starts_with('"') {
        return None;
    }
    let end = string_end(text, 0)?;
    Some(&text[1..end])
}

/// Every `const NAME: Family = Family { name: "..", kind: Kind::.., .. };`
/// in `text`, keyed by `NAME`, with the family name and exposed type.
fn family_constants(text: &str) -> BTreeMap<String, (String, MetricKind)> {
    let mut out = BTreeMap::new();
    let mut from = 0;
    while let Some(pos) = text[from..].find("const ") {
        let start = from + pos + "const ".len();
        from = start;
        let rest = &text[start..];
        let ident_end = rest
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(rest.len());
        let ident = &rest[..ident_end];
        let Some(body) = rest[ident_end..]
            .trim_start()
            .strip_prefix(": Family = Family")
        else {
            continue;
        };
        let open = text.len() - body.len() + body.find('{').unwrap_or(0);
        let Some(close) = balanced_end(text, open, b'{', b'}') else {
            continue;
        };
        let fields = split_args(&text[open + 1..close]);
        let field = |key: &str| {
            fields
                .iter()
                .find_map(|field| field.strip_prefix(key)?.trim_start().strip_prefix(':'))
                .map(str::trim)
        };
        let name = field("name").and_then(literal);
        let kind = match field("kind") {
            Some("Kind::Counter") => Some(MetricKind::Counter),
            Some("Kind::Gauge" | "Kind::Info") => Some(MetricKind::Gauge),
            Some("Kind::Histogram") => Some(MetricKind::Histogram),
            _ => None,
        };
        if let (Some(name), Some(kind)) = (name, kind) {
            out.insert(ident.to_string(), (name.to_string(), kind));
        }
    }
    out
}

/// The `NAME` of a `&NAME` family argument.
fn constant_ident(arg: &str) -> Option<&str> {
    let ident = arg.trim().strip_prefix('&')?.trim();
    (is_ident(ident) && ident.bytes().all(|b| !b.is_ascii_lowercase())).then_some(ident)
}

/// The keys of a `[("key", value), ..]` label array; `None` when any
/// entry's key is not a string literal.
fn label_keys(array: &str) -> Option<BTreeSet<String>> {
    let close = balanced_end(array, 0, b'[', b']')?;
    let mut out = BTreeSet::new();
    for entry in split_args(&array[1..close]) {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let inner = entry.strip_prefix('(')?.strip_suffix(')')?;
        let key = split_args(inner).into_iter().next()?;
        out.insert(literal(&key)?.to_string());
    }
    Some(out)
}

/// Every `let <ident> = [("key", ..), ..];` label array in `text`.
fn label_assignments(text: &str) -> Vec<LabelAssignment> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(pos) = text[from..].find("let ") {
        let start = from + pos;
        from = start + "let ".len();
        let rest = &text[from..];
        let ident_end = rest
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(rest.len());
        let ident = &rest[..ident_end];
        let Some(value) = rest[ident_end..].trim_start().strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        if !value.starts_with('[') {
            continue;
        }
        if let Some(labels) = label_keys(value) {
            out.push(LabelAssignment {
                offset: start,
                ident: ident.to_string(),
                labels,
            });
        }
    }
    out
}

fn resolve_assignment(
    assignments: &[LabelAssignment],
    ident: &str,
    offset: usize,
) -> Option<LabelAssignment> {
    assignments
        .iter()
        .filter(|a| a.ident == ident && a.offset < offset)
        .max_by_key(|a| a.offset)
        .cloned()
}

fn identifiers(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(text[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn clause_labels(expr: &str, clauses: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for clause in clauses {
        let mut from = 0;
        while let Some(pos) = expr[from..].find(clause) {
            let clause_start = from + pos;
            let clause_end = clause_start + clause.len();
            if clause_start > 0 && is_ident_char(expr.as_bytes()[clause_start - 1]) {
                from = clause_end;
                continue;
            }
            let start = clause_end;
            let rest = &expr[start..];
            let whitespace = rest.len() - rest.trim_start().len();
            if rest[whitespace..].starts_with('(') {
                let open = start + whitespace;
                if let Some(end) = balanced_end(expr, open, b'(', b')') {
                    out.extend(identifiers(&expr[open + 1..end]));
                    from = end + 1;
                    continue;
                }
            }
            from = start;
        }
    }
    out
}

fn balanced_end(text: &str, open: usize, left: u8, right: u8) -> Option<usize> {
    let mut depth = 0;
    let mut i = open;
    while i < text.len() {
        if text.as_bytes()[i] == b'"' {
            i = string_end(text, i).map(|end| end + 1).unwrap_or(text.len());
            continue;
        }
        if text.as_bytes()[i] == left {
            depth += 1;
        }
        if text.as_bytes()[i] == right {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn string_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
        } else if bytes[i] == b'"' {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

fn is_ident(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(is_ident_char)
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

#[test]
fn catalog_resolves_known_families() {
    let c = Catalog::parse();
    for (name, kind, labels) in [
        (
            "brain_request_total",
            MetricKind::Counter,
            &["op", "status"][..],
        ),
        ("brain_request_active", MetricKind::Gauge, &["op"][..]),
        (
            "brain_request_duration_ms",
            MetricKind::Histogram,
            &["op"][..],
        ),
        (
            "brain_worker_cycles_total",
            MetricKind::Counter,
            &["shard", "worker"][..],
        ),
        (
            "brain_frame_size_bytes",
            MetricKind::Histogram,
            &["direction"][..],
        ),
        (
            "brain_connections_closed_total",
            MetricKind::Counter,
            &["reason"][..],
        ),
        ("brain_frame_recv_total", MetricKind::Counter, &[][..]),
        ("brain_connections_active", MetricKind::Gauge, &[][..]),
        ("process_memory_resident_bytes", MetricKind::Gauge, &[][..]),
        ("process_memory_virtual_bytes", MetricKind::Gauge, &[][..]),
        (
            "brain_writer_stage_duration_ms",
            MetricKind::Histogram,
            &["shard", "stage"][..],
        ),
        (
            "brain_query_latency_ms",
            MetricKind::Histogram,
            &["shard"][..],
        ),
        (
            "brain_extraction_queue_depth",
            MetricKind::Gauge,
            &["shard"][..],
        ),
        ("brain_hnsw_node_count", MetricKind::Gauge, &["shard"][..]),
        (
            "brain_writer_submit_total",
            MetricKind::Counter,
            &["shard", "phase", "outcome"][..],
        ),
        ("brain_query_total", MetricKind::Counter, &["shard"][..]),
    ] {
        let family = c.family(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(family.kind, kind, "kind for {name}");
        assert_eq!(
            family.labels,
            labels.iter().map(|s| (*s).to_string()).collect()
        );
    }
    assert!(c.resolve("brain_schema_version").is_none());
}

#[test]
fn catalog_has_no_unrecognized_emission_sites() {
    let catalog = Catalog::parse();
    assert!(
        catalog.unrecognized_sites().is_empty(),
        "unrecognized sites: {:?}",
        catalog.unrecognized_sites()
    );
}

#[test]
fn every_declared_family_is_emitted_and_every_emitted_family_is_declared() {
    let c = Catalog::parse();
    let declared = c.names();
    let emitted = c.sites.clone();
    let diff: BTreeSet<_> = declared.symmetric_difference(&emitted).cloned().collect();
    assert!(
        diff.is_empty(),
        "header/site symmetric difference: {diff:?}"
    );
}

#[test]
fn catalog_is_not_vacuous() {
    let c = Catalog::parse();
    assert!(c.names().len() >= 90);
    assert!(c
        .allowed_labels("brain_request_duration_ms_bucket")
        .unwrap()
        .contains("le"));
    assert!(!c
        .allowed_labels("brain_request_total")
        .unwrap()
        .contains("le"));
}
