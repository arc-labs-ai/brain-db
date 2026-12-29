use brain_core::nodes::{QuantityBound, QuantityValue};

use super::*;

fn quantity_label(value: &str, unit: &str, bound: &str, duration: Option<&str>) -> Value {
    json!({"value": value, "high": null, "unit": unit, "bound": bound, "property": null, "duration": duration})
}

fn quantities(
    candidate: &AssertionCandidate,
) -> Vec<&brain_core::nodes::assertion_derivation::CandidateQuantityParts> {
    candidate
        .fields()
        .filter_map(|field| match field.value() {
            CandidateSlot::Quantity { value, .. } => Some(value.parts()),
            _ => None,
        })
        .collect()
}

#[test]
fn an_address_the_composer_names_as_a_place_stays_a_place_never_an_amount() {
    let text = "Ana moved to 12 Harbor Road.";
    let named = fact_with_roles(
        "Ana moved to 12 Harbor Road",
        json!([
            {"role": "subject", "quote": "Ana", "description": null, "name": "Ana", "kind": "person", "ref": "named", "identity": "known",
                "class": null, "holder": null},
            {"role": "destination", "quote": "12 Harbor Road", "description": null, "name": "12 Harbor Road",
                "kind": "place", "ref": "named", "identity": "known", "class": null, "holder": null}
        ]),
    );
    let described = fact_with_roles(
        "Ana moved to 12 Harbor Road",
        json!([
            {"role": "destination", "quote": "12 Harbor Road", "description": null, "ref": "described", "identity": "generic",
                "class": null, "holder": null}
        ]),
    );
    let output = fixture(text, json!({"assertions": [named, described]}));
    assert!(rejections(&output).is_empty(), "{:?}", rejections(&output));
    let named = decoded(&output, 0);
    assert!(quantities(named).is_empty());
    let destination = named
        .fields()
        .find(|field| field.slot() == StructuralSlot::Destination)
        .expect("the destination role");
    assert!(
        matches!(destination.value(), CandidateSlot::Entity(_)),
        "{:?}",
        destination.value()
    );
    // Words the composer did not type as an amount are never read as one.
    let described = decoded(&output, 1);
    assert!(quantities(described).is_empty());
    assert!(matches!(
        described.fields().find(|field| field.slot() == StructuralSlot::Destination).map(CandidateRole::value),
        Some(CandidateSlot::Literal { text, .. }) if text.as_ref() == "12 Harbor Road"
    ));
}

#[test]
fn an_amount_typed_as_approximate_is_an_approximate_quantity() {
    let text = "The nurse gave Ana about 5 mg.";
    let row = fact_with_roles(
        "The nurse gave Ana about 5 mg",
        json!([
            {"role": "object", "quote": "about 5 mg",
                "quantity": quantity_label("5", "mg", "approx", None)}
        ]),
    );
    let output = fixture(text, json!({"assertions": [row]}));
    let found = quantities(decoded(&output, 0));
    let [dose] = found.as_slice() else {
        panic!("one quantity, got {found:?}")
    };
    assert_eq!(dose.value, QuantityValue::Value("5".into()));
    assert_eq!(dose.unit.text.as_ref(), "mg");
    assert_eq!(dose.bound, QuantityBound::Approximate);
}

#[test]
fn a_lower_bound_in_german_comes_from_the_composer_label() {
    let text = "Die Lieferung dauert mindestens 3 Tage.";
    let mut row = fact("Die Lieferung dauert mindestens 3 Tage");
    row["circumstances"] = json!([{
        "kind": "duration", "quote": "mindestens 3 Tage",
        "quantity": quantity_label("3", "Tage", "min", Some("P3D"))
    }]);
    let output = fixture(text, json!({"assertions": [row]}));
    let found = quantities(decoded(&output, 0));
    let [days] = found.as_slice() else {
        panic!("one quantity, got {found:?}")
    };
    assert_eq!(days.value, QuantityValue::Value("3".into()));
    assert_eq!(days.unit.text.as_ref(), "Tage");
    assert_eq!(days.bound, QuantityBound::AtLeast);
}

#[test]
fn a_malformed_typed_amount_keeps_the_quoted_words_as_a_literal() {
    let text = "Ana paid twelve euros.";
    let row = fact_with_roles(
        "Ana paid twelve euros",
        json!([
            {"role": "object", "quote": "twelve euros",
                "quantity": quantity_label("twelve", "euros", "exact", None)}
        ]),
    );
    let output = fixture(text, json!({"assertions": [row]}));
    let fact = decoded(&output, 0);
    assert!(quantities(fact).is_empty());
    assert!(fact.fields().any(|field| matches!(
        field.value(),
        CandidateSlot::Literal { text, .. } if text.as_ref() == "twelve euros"
    )));
}

#[test]
fn a_boolean_role_is_a_typed_flag_and_yes_text_stays_text() {
    let text = "Is Ana on call? Yes.";
    let flagged = fact_with_roles("Yes", json!([{"role": "on_call", "flag": true}]));
    let worded = fact_with_roles(
        "Yes",
        json!([{"role": "on_call", "quote": "Yes", "description": null, "ref": "described", "identity": "generic", "class": null, "holder": null}]),
    );
    let output = fixture(text, json!({"assertions": [flagged, worded]}));
    assert!(rejections(&output).is_empty(), "{:?}", rejections(&output));
    let label = |index| {
        decoded(&output, index)
            .fields()
            .find_map(|field| match field {
                CandidateRole::Qualifier { label, value } if label.as_ref() == "on_call" => {
                    Some(value.clone())
                }
                _ => None,
            })
            .expect("the on_call qualifier")
    };
    assert!(matches!(
        label(0),
        CandidateSlot::Literal { text, citation: CandidateCitation::Inferred } if text.as_ref() == "true"
    ));
    assert!(matches!(
        label(1),
        CandidateSlot::Literal { text, citation: CandidateCitation::Quote(_) } if text.as_ref() == "Yes"
    ));
}

#[test]
fn a_role_label_is_its_own_key_and_never_a_synonym_of_a_schema_role() {
    let text = "Ana flew from Lisbon to Oslo.";
    let mut row = fact_with_roles(
        "Ana flew from Lisbon to Oslo",
        json!([
            {"role": "from", "quote": "Lisbon", "description": null, "ref": "described", "identity": "generic", "class": null, "holder": null},
            {"role": "to", "quote": "Oslo", "description": null, "ref": "described", "identity": "generic", "class": null, "holder": null}
        ]),
    );
    row["circumstances"] = json!([{"kind": "place", "quote": "flew"}]);
    let output = fixture(text, json!({"assertions": [row]}));
    let fact = decoded(&output, 0);
    for slot in [
        StructuralSlot::Origin,
        StructuralSlot::Destination,
        StructuralSlot::Location,
    ] {
        assert!(fact.fields().all(|field| field.slot() != slot), "{slot:?}");
    }
    let labels: Vec<_> = fact
        .fields()
        .filter_map(|field| match field {
            CandidateRole::Qualifier { label, .. } => Some(label.as_ref()),
            _ => None,
        })
        .collect();
    for label in ["from", "to", "place"] {
        assert!(labels.contains(&label), "{label} in {labels:?}");
    }
}
