//! The compose schema and instruction expose a referring role's name and
//! description as two separate, explicitly nullable fields.

use serde_json::Value;

use super::INSTRUCTION;
use crate::framework::item::composition::response_schema;

/// The role shapes whose quoted words carry a reference label.
fn quoted_referring_roles() -> Vec<&'static Value> {
    response_schema()["$defs"]["role"]["anyOf"]
        .as_array()
        .expect("the role schema is a choice of shapes")
        .iter()
        .filter(|shape| {
            let properties = &shape["properties"];
            properties.get("quote").is_some() && properties.get("ref").is_some()
        })
        .collect()
}

fn required(shape: &Value) -> Vec<&str> {
    shape["required"]
        .as_array()
        .expect("every role shape lists its required fields")
        .iter()
        .filter_map(Value::as_str)
        .collect()
}

/// The JSON types a field schema admits, from `type` or an `anyOf` of types.
fn admitted_types(field: &Value) -> Vec<&str> {
    match field["anyOf"].as_array() {
        Some(choices) => choices
            .iter()
            .filter_map(|choice| choice["type"].as_str())
            .collect(),
        None => field["type"].as_str().into_iter().collect(),
    }
}

#[test]
fn every_quoted_referring_role_requires_a_description_given_as_text_or_explicit_null() {
    let shapes = quoted_referring_roles();
    assert!(
        shapes.len() >= 2,
        "a named and an unnamed quoted referring shape"
    );
    for shape in shapes {
        let description = &shape["properties"]["description"];
        let mut types = admitted_types(description);
        types.sort_unstable();
        assert_eq!(types, ["null", "string"], "{shape}");
        assert!(
            required(shape).contains(&"description"),
            "an absent description is written as null: {shape}"
        );
        assert!(
            description["description"]
                .as_str()
                .is_some_and(|meaning| !meaning.trim().is_empty()),
            "the field states its meaning: {shape}"
        );
    }
}

#[test]
fn a_named_quoted_role_requires_its_name_beside_an_optional_description() {
    let named: Vec<_> = quoted_referring_roles()
        .into_iter()
        .filter(|shape| shape["properties"].get("name").is_some())
        .collect();
    assert_eq!(named.len(), 1, "one quoted shape carries a name");
    let shape = named[0];
    assert_eq!(admitted_types(&shape["properties"]["name"]), ["string"]);
    let required = required(shape);
    assert!(required.contains(&"name"), "{shape}");
    assert!(required.contains(&"description"), "{shape}");
    assert_ne!(
        shape["properties"]["name"]["description"],
        shape["properties"]["description"]["description"],
        "a name and a description mean different things"
    );
}

#[test]
fn the_description_field_states_which_reference_labels_carry_which_field() {
    for shape in quoted_referring_roles() {
        let meaning = shape["properties"]["description"]["description"]
            .as_str()
            .expect("the description field states its meaning");
        for label in shape["properties"]["ref"]["enum"]
            .as_array()
            .expect("ref is a closed set")
            .iter()
            .filter_map(Value::as_str)
        {
            assert!(
                meaning.contains(label),
                "the description field says what a {label} role carries"
            );
        }
    }
}

#[test]
fn the_instruction_never_lets_a_speaker_group_collapse_to_the_speaker() {
    for clause in [
        "never the speaker alone",
        "leave members empty when the memory identifies no other member",
        "the very group the speaker speaks for, never the speaker's own entry",
        "is a speaker_group possessor",
    ] {
        assert!(INSTRUCTION.contains(clause), "{clause}");
    }
    let schema = response_schema().to_string();
    for clause in [
        "never the speaker alone",
        "speaker_group carries no name and may carry a description",
    ] {
        assert!(schema.contains(clause), "{clause}");
    }
}

#[test]
fn the_instruction_separates_what_a_referent_is_called_from_what_it_is() {
    for clause in [
        "say what it is called and what it is in two separate fields",
        "never an empty string",
        "A description never identifies a referent and is never given as a name",
        "carrying its description and never a name",
        "Give no name and no description for speaker",
    ] {
        assert!(INSTRUCTION.contains(clause), "{clause}");
    }
}
