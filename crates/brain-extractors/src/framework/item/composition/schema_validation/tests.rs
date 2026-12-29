use brain_core::nodes::assertion_derivation::{
    ComposeReason, FactField, FactFieldPath, FactPathSegment,
};
use serde_json::{json, Value};

use super::{check, response_schema, CHECKED_WHOLE, HINTS};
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
        let parent = FactFieldPath::new(0, segments).expect("walked parent path");
        let path = parent
            .field(field)
            .unwrap_or_else(|_| panic!("compose property {name} under {parent} has a field path"));
        visited.push(path.to_string());
        // A hint or a typed quantity is checked whole, so its inner
        // properties need no path of their own.
        if HINTS.contains(&name.as_str()) || CHECKED_WHOLE.contains(&name.as_str()) {
            continue;
        }
        segments.push(FactPathSegment::Field(field));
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
        let parent = FactFieldPath::new(0, segments).expect("walked parent path");
        parent
            .item(0)
            .unwrap_or_else(|_| panic!("compose array under {parent} has an item path"));
        segments.push(FactPathSegment::Index(0));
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
        "facts[0].holding",
        "facts[0].roles[0].holder",
        "facts[0].roles[0].class",
        "facts[0].predicate.text",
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
        fact_path(0).field(FactField::Time).unwrap(),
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
        fact_path(0).field(FactField::Time).unwrap(),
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
    let path = fact_path(0)
        .field(FactField::Time)
        .and_then(|time| time.field(FactField::Value))
        .unwrap();
    let refusal = check(&schema, &mut value, path, false, &mut None)
        .expect_err("an index past the path bound is refused");
    assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
    assert_eq!(refusal.path(), path);
}

/// Every field name under every location a fact path can hold either extends
/// the location or is refused at it as an invalid schema; none panics.
#[test]
fn every_field_under_every_fact_location_is_a_path_or_a_refusal() {
    let fields: Vec<_> = response_schema_field_names()
        .iter()
        .filter_map(|name| FactField::from_name(name))
        .collect();
    let mut frontier = vec![fact_path(0)];
    let mut locations = 0;
    while let Some(path) = frontier.pop() {
        locations += 1;
        for &field in &fields {
            match path.field(field) {
                Ok(child) => {
                    assert_eq!(child.depth(), path.depth() + 1);
                    frontier.push(child);
                }
                Err(refusal) => {
                    assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
                    assert_eq!(refusal.path(), path);
                }
            }
        }
        for index in [0, usize::from(u16::MAX)] {
            match path.item(index) {
                Ok(child) => frontier.push(child),
                Err(refusal) => {
                    assert_eq!(refusal.reason(), ComposeReason::InvalidSchema);
                    assert_eq!(refusal.path(), path);
                }
            }
        }
        let past = path
            .item(usize::from(u16::MAX) + 1)
            .expect_err("an index past the bound is refused");
        assert_eq!(refusal_parts(past), (ComposeReason::LimitExceeded, path));
    }
    assert!(locations > fields.len(), "{locations} locations walked");
    let value_time = fact_path(0).field(FactField::ValueTime).unwrap();
    let refusal = value_time
        .field(FactField::Anchor)
        .expect_err("a value time has no anchor");
    assert_eq!(
        refusal_parts(refusal),
        (ComposeReason::InvalidSchema, value_time)
    );
    assert_eq!(
        value_time
            .refuse_at(FactField::Anchor, ComposeReason::MalformedTime)
            .path(),
        value_time
    );
}

fn refusal_parts(
    refusal: brain_core::nodes::assertion_derivation::ComposeRefusal,
) -> (ComposeReason, FactFieldPath) {
    (refusal.reason(), refusal.path())
}

/// Every property name the compose response schema declares, at any depth.
fn response_schema_field_names() -> Vec<String> {
    fn collect(value: &Value, names: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                if let Some(Value::Object(properties)) = map.get("properties") {
                    names.extend(properties.keys().cloned());
                }
                map.values().for_each(|child| collect(child, names));
            }
            Value::Array(items) => items.iter().for_each(|child| collect(child, names)),
            _ => {}
        }
    }
    let mut names = Vec::new();
    collect(response_schema(), &mut names);
    names.sort();
    names.dedup();
    names
}

/// A schema the validator cannot read refuses the fact at its location.
#[test]
fn an_unreadable_schema_is_refused_not_panicked() {
    for schema in [
        json!({"$ref": "https://example.com/schema"}),
        json!({"$ref": "#/$defs/missing"}),
        json!({"type": "integer"}),
    ] {
        let refusal = check(&schema, &mut json!(1), fact_path(0), false, &mut None)
            .expect_err("an unreadable schema is refused");
        assert_eq!(
            refusal_parts(refusal),
            (ComposeReason::InvalidSchema, fact_path(0)),
            "{schema}"
        );
    }
}

fn role_schema() -> &'static Value {
    &response_schema()["$defs"]["role"]
}

fn role_path() -> FactFieldPath {
    fact_path(0)
        .field(FactField::Roles)
        .and_then(|roles| roles.item(0))
        .unwrap()
}

#[test]
fn a_role_with_a_holder_and_a_class_keeps_both() {
    let mut role = json!({"role": "object", "quote": "the lessee's deposit", "description": null, "name": "deposit",
        "kind": "thing", "ref": "described", "identity": "particular", "class": "deposit",
        "holder": {"quote": "lessee", "ref": "described", "name": "lessee"}});
    let expected = role.clone();
    check(role_schema(), &mut role, role_path(), false, &mut None).expect("a holder fits");
    assert_eq!(role, expected);
}

#[test]
fn a_holder_keeps_its_description_and_its_cited_offered_entity() {
    // Clinical "our ward's monitor", ops "our cluster's node" cited as an
    // offered organization, and a lease with a described possessor.
    for holder in [
        json!({"quote": "our ward", "ref": "speaker_group", "name": null, "description": "ward", "known": null}),
        json!({"quote": "our", "ref": "speaker_group", "name": null, "description": null, "known": "e1"}),
        json!({"quote": "lessee", "ref": "described", "name": null, "description": "lessee", "known": null}),
    ] {
        let mut role = json!({"role": "object", "quote": "the monitor", "description": "monitor",
            "ref": "described", "identity": "particular", "class": null, "holder": holder});
        let expected = role.clone();
        check(role_schema(), &mut role, role_path(), false, &mut None).expect("a holder fits");
        assert_eq!(role, expected);
    }
}

#[test]
fn a_role_without_hints_or_with_a_holder_missing_its_nullable_name_is_accepted() {
    for mut role in [
        json!({"role": "object", "quote": "the deposit", "description": null, "ref": "described", "identity": "generic"}),
        json!({"role": "object", "quote": "my ferrets", "description": null, "ref": "described", "identity": "generic",
            "holder": {"quote": "my", "ref": "speaker"}, "class": null}),
    ] {
        let expected = role.clone();
        check(role_schema(), &mut role, role_path(), false, &mut None)
            .expect("absent hints read as none");
        assert_eq!(role, expected);
    }
}

#[test]
fn a_garbled_hint_is_dropped_and_never_refuses_its_role_or_fact() {
    for (garbled, dropped) in [
        (json!({"holder": "my"}), "holder"),
        (
            json!({"holder": {"quote": 3, "ref": "speaker", "name": null}}),
            "holder",
        ),
        (
            json!({"holder": {"quote": "my", "ref": "owner", "name": null}}),
            "holder",
        ),
        (
            json!({"holder": {"quote": "my", "ref": "speaker", "name": null, "kind": "person"}}),
            "holder",
        ),
        (json!({"class": 7}), "class"),
        (json!({"class": ["ferret"]}), "class"),
    ] {
        let mut role = json!({"role": "object", "quote": "my ferrets", "description": null, "ref": "described", "identity": "generic"});
        let (key, value) = garbled.as_object().unwrap().iter().next().unwrap();
        role[key] = value.clone();
        check(role_schema(), &mut role, role_path(), false, &mut None)
            .unwrap_or_else(|refusal| panic!("{garbled}: refused {refusal:?}"));
        assert!(role.get(dropped).is_none(), "{garbled}: {role}");
        assert_eq!(role["quote"], "my ferrets");
    }
    // A hint on a value role, which declares none, is dropped too.
    let mut role = json!({"role": "subject", "value": "", "ref": "speaker", "class": "person"});
    check(role_schema(), &mut role, role_path(), false, &mut None)
        .expect("a stray hint on a value role is dropped");
    assert!(role.get("class").is_none());
    let fact_schema = &response_schema()["$defs"]["assertion"];
    for holding in [json!("yes"), json!(null), json!(1)] {
        let mut probe = json!({"holding": holding});
        // Only the hint is under test: a fact missing its required fields is
        // refused at one of them, never at the hint.
        let refusal = check(fact_schema, &mut probe, fact_path(0), false, &mut None)
            .expect_err("a fact without its claim fields is refused");
        assert_ne!(refusal.path().to_string(), "facts[0].holding", "{holding}");
        assert!(probe.get("holding").is_none(), "{holding}");
    }
}

#[test]
fn a_role_citing_a_known_entity_keeps_its_citation_and_a_garbled_one_is_dropped() {
    // Clinical nickname and ops abbreviation.
    for quote in ["Jo", "the NOC"] {
        for known in [json!("e1"), Value::Null] {
            let mut role = json!({"role": "subject", "quote": quote, "description": null, "ref": "named", "identity": "known", "known": known});
            check(role_schema(), &mut role, role_path(), false, &mut None)
                .unwrap_or_else(|refusal| panic!("{quote} {known}: refused {refusal:?}"));
            assert_eq!(role["known"], known, "{quote}");
        }
        for garbled in [json!(1), json!(["e1"]), json!({"id": "e1"})] {
            let mut role = json!({"role": "subject", "quote": quote, "description": null, "ref": "named", "identity": "known", "known": garbled});
            check(role_schema(), &mut role, role_path(), false, &mut None)
                .unwrap_or_else(|refusal| panic!("{quote} {garbled}: refused {refusal:?}"));
            assert!(role.get("known").is_none(), "{quote} {garbled}: {role}");
        }
    }
}

#[test]
fn a_role_declaring_identity_and_members_keeps_them_and_a_garbled_or_absent_one_is_dropped() {
    // Court record, clinical note, ops handover and retail chat.
    for (quote, identity, members) in [
        ("The defendant", json!("particular"), Value::Null),
        ("a nurse", json!("generic"), Value::Null),
        ("both replicas", json!("members"), json!(["e1", "e2"])),
        ("Mara", json!("known"), Value::Null),
    ] {
        let mut role = json!({
            "role": "subject", "quote": quote, "description": null, "ref": "described",
            "identity": identity, "members": members,
        });
        check(role_schema(), &mut role, role_path(), false, &mut None)
            .unwrap_or_else(|refusal| panic!("{quote}: refused {refusal:?}"));
        assert_eq!(role["identity"], identity, "{quote}");
        assert_eq!(role["members"], members, "{quote}");
    }
    // An identity outside the four kinds, or members that are no list of
    // keys, is dropped and never refuses the role.
    for (quote, garbled, dropped) in [
        (
            "the backup generator",
            json!({"identity": "plural"}),
            "identity",
        ),
        ("the backup generator", json!({"identity": 2}), "identity"),
        ("customers", json!({"members": "e1"}), "members"),
        ("customers", json!({"members": [1]}), "members"),
    ] {
        let mut role =
            json!({"role": "object", "quote": quote, "description": null, "ref": "described"});
        let (key, value) = garbled.as_object().unwrap().iter().next().unwrap();
        role[key] = value.clone();
        check(role_schema(), &mut role, role_path(), false, &mut None)
            .unwrap_or_else(|refusal| panic!("{quote} {garbled}: refused {refusal:?}"));
        assert!(role.get(dropped).is_none(), "{quote} {garbled}: {role}");
        assert_eq!(role["quote"], quote);
    }
}

#[test]
fn a_quoted_role_states_its_description_as_words_or_null_and_a_missing_one_is_refused() {
    // Clinical note, court record and ops log, named and described.
    for (role, description) in [
        (
            json!({"role": "subject", "quote": "Dr. Imre Hal", "name": "Imre Hal", "kind": "person", "ref": "named", "identity": "known"}),
            json!("attending physician"),
        ),
        (
            json!({"role": "subject", "quote": "The defendant", "ref": "described", "identity": "particular"}),
            json!("defendant"),
        ),
        (
            json!({"role": "object", "quote": "it", "ref": "pro_form", "identity": "known"}),
            Value::Null,
        ),
    ] {
        let mut missing = role.clone();
        let refusal = check(role_schema(), &mut missing, role_path(), false, &mut None)
            .expect_err("a quoted role without its description");
        assert_eq!(refusal.reason(), ComposeReason::InvalidSchema, "{role}");
        for given in [description.clone(), Value::Null] {
            let mut stated = role.clone();
            stated["description"] = given.clone();
            check(role_schema(), &mut stated, role_path(), false, &mut None)
                .unwrap_or_else(|refusal| panic!("{role} {given}: refused {refusal:?}"));
            assert_eq!(stated["description"], given, "{role}");
        }
    }
}
