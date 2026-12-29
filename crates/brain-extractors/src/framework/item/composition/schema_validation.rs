use brain_core::derivation_timing::{known_entity_citation, KnownEntityCitation};
use brain_core::nodes::assertion_derivation::{
    ComposeReason, ComposeRefusal, FactField, FactFieldPath, MAX_SLOT_DOWNGRADES,
};
use serde_json::Value;

use super::response_schema;
use crate::framework::fact_validation::ValidationPath;

#[cfg(test)]
mod tests;

/// Labels the provider schema requires but a decoded fact may omit: an absent
/// `ref` leaves the role unlabelled (grounding resolves its words), an absent
/// `speech_act` reads as a claim and an absent time `approximate` reads as a
/// time stated as such.
const UNLABELLED_WHEN_ABSENT: [&str; 3] = ["ref", "speech_act", "approximate"];

/// What the composer may add to a fact or a role beyond its claim: a role's
/// holder and class, its referent's declared identity and members, whether
/// the fact states a holding, the predicate's own words, and the known
/// relation or property the fact cites. A hint that is absent, or that does
/// not fit its schema, is dropped and the fact decodes as one without it — a
/// fact citing nothing keeps its own relation and property; a referring role
/// left with no identity is unplaced by the placement gate, which refuses its
/// fact.
pub const HINTS: [&str; 8] = [
    "holder", "class", "holding", "text", "known", "identity", "members", "same_as",
];

/// Labels checked whole against their schema, whose inner fields have no fact
/// field path of their own: a typed quantity. One that does not fit refuses
/// its role or circumstance at the label.
pub const CHECKED_WHOLE: [&str; 1] = ["quantity"];

pub fn check(
    schema: &Value,
    value: &mut Value,
    path: FactFieldPath,
    named: bool,
    repairs: &mut Option<&mut Vec<FactFieldPath>>,
) -> Result<(), ComposeRefusal> {
    let invalid = || path.refuse(ComposeReason::InvalidSchema);
    if let Some(reference) = schema["$ref"].as_str() {
        let target = reference
            .strip_prefix('#')
            .and_then(|pointer| response_schema().pointer(pointer))
            .ok_or_else(invalid)?;
        return check(target, value, path, named, repairs);
    }
    if let Some(choices) = schema["anyOf"].as_array() {
        let mut fault = invalid();
        for branch in choices {
            match check(branch, value, path, named, &mut None) {
                Ok(()) => return Ok(()),
                Err(error) if error.path().depth() > fault.path().depth() => fault = error,
                Err(_) => {}
            }
        }
        if let Some(repairs) = repairs {
            for branch in choices {
                let mut candidate = value.clone();
                let start = repairs.len();
                match check(branch, &mut candidate, path, named, &mut Some(repairs)) {
                    Ok(()) => {
                        *value = candidate;
                        return Ok(());
                    }
                    Err(error) => {
                        repairs.truncate(start);
                        if error.reason() == ComposeReason::LimitExceeded {
                            return Err(error);
                        }
                        if error.path().depth() > fault.path().depth() {
                            fault = error;
                        }
                    }
                }
            }
        }
        return Err(fault);
    }
    if let Some(kind) = schema["type"].as_str() {
        if !matches!(kind, "string" | "object" | "array" | "null" | "boolean") {
            return Err(invalid());
        }
        let matches = |value: &Value| match kind {
            "string" => value.is_string(), // protocol-token: JSON Schema type keyword
            "object" => value.is_object(), // protocol-token: JSON Schema type keyword
            "array" => value.is_array(),   // protocol-token: JSON Schema type keyword
            "null" => value.is_null(),     // protocol-token: JSON Schema type keyword
            _ => value.is_boolean(),
        };
        if !matches(value) {
            let Some(repairs) = repairs.as_mut().filter(|_| named) else {
                return Err(invalid());
            };
            while !matches(value) {
                let decoded = value
                    .as_str()
                    .and_then(|text| serde_json::from_str::<Value>(text).ok())
                    .ok_or_else(invalid)?;
                if repairs.len() == MAX_SLOT_DOWNGRADES {
                    return Err(path.refuse(ComposeReason::LimitExceeded));
                }
                *value = decoded;
                repairs.push(path);
            }
        }
    }
    if let Some(allowed) = schema["enum"].as_array() {
        return allowed.contains(value).then_some(()).ok_or_else(invalid);
    }
    if let (Some(properties), Some(fields)) =
        (schema["properties"].as_object(), value.as_object_mut())
    {
        let mut unfit = Vec::new();
        for (name, value) in fields.iter_mut() {
            if let Some(child) = properties.get(name) {
                let (field, field_path) = property_path(path, name)?;
                if HINTS.contains(&name.as_str()) {
                    if !fits(child, value) {
                        tracing::debug!(path = %field_path, "compose hint dropped");
                        if field_path.is_role_field(FactField::Known) {
                            // A role's known-entity citation that does not fit
                            // cites nothing.
                            known_entity_citation(KnownEntityCitation::Dropped);
                        }
                        unfit.push(name.clone());
                    }
                    continue;
                }
                if CHECKED_WHOLE.contains(&name.as_str()) {
                    if !fits(child, value) {
                        return Err(field_path.refuse(ComposeReason::InvalidSchema));
                    }
                    continue;
                }
                // The link binder owns relation aliases and invalid-link diagnostics.
                if field == FactField::Relation && value.is_string() {
                    continue;
                }
                check(child, value, field_path, true, repairs)?;
            }
        }
        for name in unfit {
            fields.remove(&name);
        }
        if let Some(name) = properties.keys().find(|name| {
            !fields.contains_key(*name)
                && !UNLABELLED_WHEN_ABSENT.contains(&name.as_str())
                && !HINTS.contains(&name.as_str())
        }) {
            let (_, field_path) = property_path(path, name)?;
            return Err(field_path.refuse(ComposeReason::InvalidSchema));
        }
        fields.retain(|name, _| properties.contains_key(name) || !HINTS.contains(&name.as_str()));
        if fields.keys().any(|name| !properties.contains_key(name)) {
            return Err(invalid());
        }
    }
    if let Some(items) = value.as_array_mut() {
        let item_schema = &schema["items"];
        for (index, value) in items.iter_mut().enumerate() {
            // protocol-token: JSON Schema type keyword
            let item_path = if item_schema["type"] == "string" {
                path
            } else {
                path.item(index)?
            };
            check(item_schema, value, item_path, false, repairs)?;
        }
    }
    Ok(())
}

/// Whether `value` fits `schema` as it stands: every declared property
/// present unless it may be absent (a hint, an unlabelled label, or a
/// nullable value, which reads as null), no undeclared one, and every value
/// of its declared type or enum. Nothing is repaired.
fn fits(schema: &Value, value: &Value) -> bool {
    if let Some(reference) = schema["$ref"].as_str() {
        return reference
            .strip_prefix('#')
            .and_then(|pointer| response_schema().pointer(pointer))
            .is_some_and(|target| fits(target, value));
    }
    if let Some(choices) = schema["anyOf"].as_array() {
        return choices.iter().any(|branch| fits(branch, value));
    }
    let typed = match schema["type"].as_str() {
        None => true,
        Some("string") => value.is_string(), // protocol-token: JSON Schema type keyword
        Some("object") => value.is_object(), // protocol-token: JSON Schema type keyword
        Some("array") => value.is_array(),   // protocol-token: JSON Schema type keyword
        Some("null") => value.is_null(),     // protocol-token: JSON Schema type keyword
        Some("boolean") => value.is_boolean(), // protocol-token: JSON Schema type keyword
        Some(_) => false,
    };
    if !typed
        || schema["enum"]
            .as_array()
            .is_some_and(|allowed| !allowed.contains(value))
    {
        return false;
    }
    if let (Some(properties), Some(fields)) = (schema["properties"].as_object(), value.as_object())
    {
        let declared = fields
            .iter()
            .all(|(name, value)| properties.get(name).is_some_and(|child| fits(child, value)));
        let complete = properties.iter().all(|(name, child)| {
            fields.contains_key(name)
                || HINTS.contains(&name.as_str())
                || UNLABELLED_WHEN_ABSENT.contains(&name.as_str())
                || fits(child, &Value::Null)
        });
        return declared && complete;
    }
    if let Some(items) = value.as_array() {
        return items.iter().all(|item| fits(&schema["items"], item));
    }
    true
}

/// The location of a schema property under `path`. A property no fact field
/// path can name refuses the fact as an invalid schema at `path`.
fn property_path(
    path: FactFieldPath,
    name: &str,
) -> Result<(FactField, FactFieldPath), ComposeRefusal> {
    let field =
        FactField::from_name(name).ok_or_else(|| path.refuse(ComposeReason::InvalidSchema))?;
    Ok((field, path.field(field)?))
}
