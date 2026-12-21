use brain_core::nodes::assertion_derivation::{
    ComposeReason, FactField, FactFieldPath, FactPathSegment,
};
use serde_json::{json, Value};

use super::{check, response_schema};
use crate::framework::fact_validation::{fact_path, ValidationPath};

/// Walks `schema` the way `check` does, recording the path of every property
/// it declares and failing on one no fact field path can name.
fn walk(schema: &Value, segments: &mut Vec<FactPathSegment>, visited: &mut Vec<String>) {
    if let Some(reference) = schema["$ref"].as_str() {
        let target = reference
            .strip_prefix('#')
            .and_then(|pointer| response_schema().pointer(pointer))
            .unwrap_or_else(|| panic!("compose schema reference {reference} resolves"));
        return walk(target, segments, visited);
    }
    for branch in schema["anyOf"].as_array().into_iter().flatten() {
        walk(branch, segments, visited);
    }
    for (name, child) in schema["properties"].as_object().into_iter().flatten() {
        let field = FactField::from_name(name).unwrap_or_else(|| {
            panic!("compose property {name} under {segments:?} names a fact field")
        });
        segments.push(FactPathSegment::Field(field));
        let path = FactFieldPath::new(0, segments)
            .unwrap_or_else(|_| panic!("compose property path {segments:?} is a fact field path"));
        visited.push(path.to_string());
        walk(child, segments, visited);
        segments.pop();
    }
    let items = &schema["items"];
    if items.is_null() {
        return;
    }
    if items["type"] == "string" {
        walk(items, segments, visited);
    } else {
        segments.push(FactPathSegment::Index(0));
        FactFieldPath::new(0, segments)
            .unwrap_or_else(|_| panic!("compose array path {segments:?} is a fact field path"));
        walk(items, segments, visited);
        segments.pop();
    }
}

#[test]
fn every_property_the_compose_schema_declares_has_a_fact_field_path() {
    let mut visited = Vec::new();
    walk(
        &response_schema()["$defs"]["assertion"],
        &mut Vec::new(),
        &mut visited,
    );
    for expected in [
        "facts[0].time.rule",
        "facts[0].value_time.rule",
        "facts[0].roles[0].ref",
        "facts[0].speech_act",
    ] {
        assert!(
            visited.iter().any(|path| path == expected),
            "{expected} in {visited:?}"
        );
    }
}

#[test]
fn a_time_without_its_rule_is_refused_at_the_rule() {
    let time_schema = &response_schema()["$defs"]["assertion"]["properties"]["time"];
    let mut time =
        json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null});
    let refusal = check(
        time_schema,
        &mut time,
        fact_path(0).field(FactField::Time),
        true,
        &mut None,
    )
    .expect_err("a time without rule is refused");
    assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
    assert_eq!(refusal.path().to_string(), "facts[0].time.rule");
}

#[test]
fn a_time_with_a_null_rule_is_accepted() {
    let time_schema = &response_schema()["$defs"]["assertion"]["properties"]["time"];
    let mut time = json!({"value": null, "precision": "unknown", "anchor": "time unstated",
        "quote": null, "rule": null});
    check(
        time_schema,
        &mut time,
        fact_path(0).field(FactField::Time),
        true,
        &mut None,
    )
    .expect("a time with every required property is accepted");
}

#[test]
fn a_property_no_fact_field_names_is_refused_not_panicked() {
    let schema = json!({
        "type": "object",
        "properties": {"undeclared_field": {"type": "string"}},
        "required": ["undeclared_field"]
    });
    for mut value in [json!({}), json!({"undeclared_field": "text"})] {
        let refusal = check(&schema, &mut value, fact_path(0), false, &mut None)
            .expect_err("a property no fact field names is refused");
        assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
        assert_eq!(refusal.path().to_string(), "facts[0]");
    }
}

#[test]
fn an_array_where_no_path_holds_an_index_is_refused_not_panicked() {
    let schema = json!({"type": "array", "items": {"type": "object"}});
    let mut value = json!([{}]);
    let path = fact_path(0).field(FactField::Time).field(FactField::Value);
    let refusal = check(&schema, &mut value, path, false, &mut None)
        .expect_err("an index past the path bound is refused");
    assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
    assert_eq!(refusal.path(), path);
}
