//! Constrain the provider grammar and validate the result against the original contract.

use std::collections::HashSet;

use jsonschema::{output::BasicOutput, JSONSchema};
use serde_json::{json, Map, Value};

use crate::client::ProviderCallDiagnostics;
use crate::error::LlmError;

const SCHEMA_MAPS: [&str; 3] = ["properties", "$defs", "definitions"];
const BRANCHES: [&str; 2] = ["anyOf", "allOf"];
const STRING_FORMATS: [&str; 10] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];
const MAX_REPAIRS: usize = 128;

pub fn sanitize(original: &Value) -> Result<Value, LlmError> {
    let schema = transform(original).map_err(invalid_schema)?;
    check_refs(&schema, &schema, &mut HashSet::new(), &mut HashSet::new())
        .map_err(invalid_schema)?;
    Ok(schema)
}

fn invalid_schema(reason: &'static str) -> LlmError {
    LlmError::InvalidRequest {
        reason: format!("anthropic response schema: {reason}"),
    }
}

fn transform(node: &Value) -> Result<Value, &'static str> {
    let fields = node.as_object().ok_or("schema nodes must be objects")?;
    if ["oneOf", "not", "if", "then", "else", "patternProperties"]
        .iter()
        .any(|key| fields.contains_key(*key))
    {
        return Err("unsupported schema composition");
    }
    let mut result = Map::new();
    for key in [
        "type",
        "title",
        "description",
        "default",
        "enum",
        "const",
        "$ref",
    ] {
        if let Some(value) = fields.get(key) {
            result.insert(key.into(), value.clone());
        }
    }
    let scalar = |value: &Value| !value.is_array() && !value.is_object();
    if fields.get("const").is_some_and(|value| !scalar(value))
        || fields.get("enum").is_some_and(|value| {
            !value
                .as_array()
                .is_some_and(|values| values.iter().all(scalar))
        })
    {
        return Err("enum and const values must be scalars");
    }
    if fields
        .get("format")
        .and_then(Value::as_str)
        .is_some_and(|format| STRING_FORMATS.contains(&format))
    {
        result.insert("format".into(), fields["format"].clone());
    }
    for key in SCHEMA_MAPS {
        if let Some(map) = fields.get(key) {
            let children = map.as_object().ok_or("schema map must be an object")?;
            let transformed = children
                .iter()
                .map(|(name, child)| Ok((name.clone(), transform(child)?)))
                .collect::<Result<Map<_, _>, &'static str>>()?;
            result.insert(key.into(), transformed.into());
        }
    }
    for key in BRANCHES {
        if let Some(branches) = fields.get(key) {
            let transformed = branches
                .as_array()
                .ok_or("schema branches must be an array")?
                .iter()
                .map(transform)
                .collect::<Result<Vec<_>, _>>()?;
            result.insert(key.into(), transformed.into());
        }
    }
    if let Some(branches) = result.get("allOf").and_then(Value::as_array) {
        let mut kinds = branches.iter().filter_map(|branch| branch.get("type"));
        if let Some(first) = kinds.next() {
            if kinds.any(|kind| kind != first) {
                return Err("allOf branches have conflicting types");
            }
        }
    }
    if let Some(items) = fields.get("items").filter(|items| items.is_object()) {
        result.insert("items".into(), transform(items)?);
    }
    if matches!(fields.get("minItems").and_then(Value::as_u64), Some(0 | 1)) {
        result.insert("minItems".into(), fields["minItems"].clone());
    }
    if let Some(types) = result.get("type").and_then(Value::as_array).cloned() {
        if result.contains_key("anyOf") {
            return Err("a type union cannot have anyOf siblings");
        }
        let mut union = Map::new();
        for key in ["$defs", "definitions", "title", "description", "default"] {
            if let Some(value) = result.remove(key) {
                union.insert(key.into(), value);
            }
        }
        let branches = types
            .into_iter()
            .map(|kind| {
                let mut branch = result.clone();
                branch.insert("type".into(), kind);
                // protocol-token: JSON Schema type keyword
                if branch["type"] == "object" {
                    close_object(&mut branch, fields.get("required"))?;
                } else {
                    branch.remove("properties");
                }
                // protocol-token: JSON Schema type keyword
                if branch["type"] != "array" {
                    branch.remove("items");
                    branch.remove("minItems");
                }
                Ok(Value::Object(branch))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        union.insert("anyOf".into(), branches.into());
        return Ok(union.into());
    }
    if result.contains_key("anyOf")
        && result.keys().any(|key| {
            !matches!(
                key.as_str(),
                "anyOf" | "title" | "description" | "default" | "$defs" | "definitions"
            )
        })
    {
        return Err("anyOf cannot have sibling constraints");
    }
    // protocol-token: JSON Schema type keyword
    if result.get("type").is_some_and(|kind| kind == "object")
        || ["properties", "required", "additionalProperties"]
            .iter()
            .any(|key| fields.contains_key(*key))
    {
        close_object(&mut result, fields.get("required"))?;
    }
    Ok(result.into())
}

fn close_object(
    schema: &mut Map<String, Value>,
    required: Option<&Value>,
) -> Result<(), &'static str> {
    let mut properties = match schema.remove("properties") {
        Some(Value::Object(properties)) => properties,
        _ => Map::new(),
    };
    let required = match required {
        Some(Value::Array(required)) => required.as_slice(),
        Some(_) => return Err("required must be an array"),
        None => &[],
    };
    for key in required {
        if !key
            .as_str()
            .is_some_and(|name| properties.contains_key(name))
        {
            return Err("required property is missing from properties");
        }
    }
    let null = json!({"type": "null"});
    for (name, child) in &mut properties {
        if required.iter().any(|key| key == name.as_str())
            || *child == null
            || child["anyOf"]
                .as_array()
                .is_some_and(|branches| branches.contains(&null))
        {
            continue;
        }
        if let Some(branches) = child.get_mut("anyOf").and_then(Value::as_array_mut) {
            branches.push(null.clone());
        } else {
            *child = json!({"anyOf": Value::Array(vec![child.take(), null.clone()])});
        }
    }
    schema.insert("type".into(), "object".into());
    // Every property is required, listed in name order whatever order the
    // property map iterates in.
    let mut names: Vec<&String> = properties.keys().collect();
    names.sort_unstable();
    schema.insert(
        "required".into(),
        names
            .into_iter()
            .map(|key| Value::String(key.clone()))
            .collect::<Vec<_>>()
            .into(),
    );
    schema.insert("properties".into(), properties.into());
    schema.insert("additionalProperties".into(), false.into());
    Ok(())
}

fn check_refs(
    node: &Value,
    root: &Value,
    active: &mut HashSet<*const Value>,
    visited: &mut HashSet<*const Value>,
) -> Result<(), &'static str> {
    let identity = std::ptr::from_ref(node);
    if visited.contains(&identity) {
        return Ok(());
    }
    if !active.insert(identity) {
        return Err("recursive schemas are unsupported");
    }
    if active.len() > 128 {
        return Err("schema reference depth exceeds 128");
    }
    if let Some(reference) = node.get("$ref") {
        let path = reference
            .as_str()
            .and_then(|value| value.strip_prefix('#'))
            .ok_or("only document-local schema references are supported")?;
        let target = root
            .pointer(path)
            .filter(|target| target.is_object())
            .ok_or("unresolved schema reference")?;
        check_refs(target, root, active, visited)?;
    }
    for key in SCHEMA_MAPS {
        if let Some(map) = node[key].as_object() {
            for child in map.values() {
                check_refs(child, root, active, visited)?;
            }
        }
    }
    for key in BRANCHES {
        if let Some(branches) = node[key].as_array() {
            for child in branches {
                check_refs(child, root, active, visited)?;
            }
        }
    }
    if let Some(items) = node.get("items") {
        check_refs(items, root, active, visited)?;
    }
    active.remove(&identity);
    visited.insert(identity);
    Ok(())
}

#[derive(Debug)]
pub struct Violation {
    pub path: String,
    pub reason: &'static str,
}

impl Violation {
    pub fn root(reason: &'static str) -> Self {
        Self {
            path: String::new(),
            reason,
        }
    }
}

pub fn compile(original: &Value) -> Result<JSONSchema, LlmError> {
    JSONSchema::options()
        .with_resolver(LocalReferences)
        .should_validate_formats(true)
        .compile(original)
        .map_err(|_| invalid_schema("invalid JSON Schema"))
}

struct LocalReferences;

impl jsonschema::SchemaResolver for LocalReferences {
    fn resolve(
        &self,
        _: &Value,
        _: &reqwest::Url,
        _: &str,
    ) -> Result<std::sync::Arc<Value>, jsonschema::SchemaResolverError> {
        Err(std::io::Error::other("external schema reference").into())
    }
}

/// Revalidate the repaired document against the original, including constraints
/// absent from the provider grammar.
pub fn validate(
    validator: &JSONSchema,
    value: &mut Value,
    allow_null_placeholder: bool,
    diagnostics: Option<&ProviderCallDiagnostics>,
) -> Result<(), Violation> {
    let mut edits = Vec::new();
    let mut tried = HashSet::new();
    while !validator.is_valid(value) {
        let BasicOutput::Invalid(errors) = validator.apply(value).basic() else {
            return Err(Violation::root("does not match response schema"));
        };
        let mut paths: Vec<_> = errors
            .iter()
            .map(|error| error.instance_location().to_string())
            .collect();
        paths.sort_unstable_by_key(|path| std::cmp::Reverse(path.len()));
        paths.dedup();
        let failure = paths.first().cloned().unwrap_or_default();
        let mut changed = false;
        for path in paths {
            if edits.len() == MAX_REPAIRS || path.is_empty() || !tried.insert(path.clone()) {
                continue;
            }
            // Only object fields can be encoded as JSON strings or represented
            // by the grammar's null placeholder for an omitted property.
            let Some((parent, key)) = path.rsplit_once('/') else {
                continue;
            };
            let key = key.replace("~1", "/").replace("~0", "~");
            let Some(object) = value.pointer_mut(parent).and_then(Value::as_object_mut) else {
                continue;
            };
            let Some(field) = object.get_mut(&key) else {
                continue;
            };
            let (previous, kind) = if let Some(decoded) = field
                .as_str()
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
            {
                (std::mem::replace(field, decoded), "decoded_json_string")
            } else if field.is_null() && allow_null_placeholder {
                (
                    object.remove(&key).expect("field exists"),
                    "omitted_null_placeholder",
                )
            } else {
                continue;
            };
            edits.push((path, previous, kind));
            changed = true;
        }
        if !changed {
            return Err(Violation {
                path: failure,
                reason: "does not match response schema",
            });
        }
    }
    // An unsuccessful union branch may suggest repairs to already valid fields.
    // Keep only edits required for the final document to validate.
    let mut receipts = Vec::new();
    for (path, original, kind) in edits.into_iter().rev() {
        let (parent, key) = path.rsplit_once('/').expect("object field path");
        let key = key.replace("~1", "/").replace("~0", "~");
        let object = value
            .pointer_mut(parent)
            .and_then(Value::as_object_mut)
            .expect("repaired parent");
        let repaired = object.insert(key.clone(), original);
        if !validator.is_valid(value) {
            let object = value
                .pointer_mut(parent)
                .and_then(Value::as_object_mut)
                .expect("repaired parent");
            match repaired {
                Some(repaired) => {
                    object.insert(key, repaired);
                }
                None => {
                    object.remove(&key);
                }
            }
            receipts.push((path, kind));
        }
    }
    if let Some(diagnostics) = diagnostics {
        receipts.reverse();
        diagnostics.record_repairs(receipts);
    } else if !receipts.is_empty() {
        tracing::warn!(
            target: "brain_llm::anthropic",
            repaired_fields = receipts.len(),
            "anthropic response repaired",
        );
    }
    Ok(())
}

pub fn merge(target: &mut Value, next: Value, path: &mut String) -> Result<(), Violation> {
    match (target, next) {
        (Value::Object(target), Value::Object(next)) => {
            for (key, value) in next {
                match target.entry(key) {
                    serde_json::map::Entry::Vacant(entry) => {
                        entry.insert(value);
                    }
                    serde_json::map::Entry::Occupied(mut entry) => {
                        let start = path.len();
                        path.push('/');
                        path.push_str(&entry.key().replace('~', "~0").replace('/', "~1"));
                        merge(entry.get_mut(), value, path)?;
                        path.truncate(start);
                    }
                }
            }
            Ok(())
        }
        (Value::Array(target), Value::Array(mut next)) => {
            target.append(&mut next);
            Ok(())
        }
        (target, next) if *target == next => Ok(()),
        _ => Err(Violation {
            path: path.clone(),
            reason: "tool results disagree",
        }),
    }
}
