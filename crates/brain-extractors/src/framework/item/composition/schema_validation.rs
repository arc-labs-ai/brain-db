use brain_core::nodes::assertion_derivation::{
    ComposeReason, ComposeRefusal, FactField, FactFieldPath, MAX_SLOT_DOWNGRADES,
};
use serde_json::Value;

use super::response_schema;
use crate::framework::fact_validation::ValidationPath;

/// Labels the provider schema requires but a decoded fact may omit: an absent
/// `ref` leaves the role unlabelled (grounding resolves its words) and an
/// absent `speech_act` reads as a claim.
const UNLABELLED_WHEN_ABSENT: [&str; 2] = ["ref", "speech_act"];

pub fn check(
    schema: &Value,
    value: &mut Value,
    path: FactFieldPath,
    named: bool,
    repairs: &mut Option<&mut Vec<FactFieldPath>>,
) -> Result<(), ComposeRefusal> {
    let invalid = || path.refuse(ComposeReason::InvalidSchema);
    if let Some(reference) = schema["$ref"].as_str() {
        let target = response_schema()
            .pointer(reference.strip_prefix('#').expect("local schema ref"))
            .expect("embedded schema reference");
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
        let matches = |value: &Value| match kind {
            "string" => value.is_string(),
            "object" => value.is_object(),
            "array" => value.is_array(),
            "null" => value.is_null(),
            "boolean" => value.is_boolean(),
            _ => unreachable!("embedded compose schema type"),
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
        for (name, value) in fields.iter_mut() {
            if let Some(child) = properties.get(name) {
                let field = FactField::from_name(name).expect("embedded compose property");
                // The link binder owns relation aliases and invalid-link diagnostics.
                if field == FactField::Relation && value.is_string() {
                    continue;
                }
                check(child, value, path.field(field), true, repairs)?;
            }
        }
        if let Some(name) = properties.keys().find(|name| {
            !fields.contains_key(*name) && !UNLABELLED_WHEN_ABSENT.contains(&name.as_str())
        }) {
            let field = FactField::from_name(name).expect("embedded compose property");
            return Err(path.field(field).refuse(ComposeReason::InvalidSchema));
        }
        if fields.keys().any(|name| !properties.contains_key(name)) {
            return Err(invalid());
        }
    }
    if let Some(items) = value.as_array_mut() {
        let item_schema = &schema["items"];
        for (index, value) in items.iter_mut().enumerate() {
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
