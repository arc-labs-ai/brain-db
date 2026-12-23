use brain_core::nodes::assertion_derivation::CandidateQuantityParts;
use serde_json::json;

use super::*;

fn typed(label: serde_json::Value) -> TypedQuantity {
    serde_json::from_value(label).unwrap()
}

fn quoted(text: &str, quote: &str) -> CandidateSlot {
    let start = u32::try_from(text.find(quote).unwrap()).unwrap();
    let end = start + u32::try_from(quote.len()).unwrap();
    CandidateSlot::Literal {
        text: quote.into(),
        citation: CandidateCitation::Quote(CitationRef::Text(Span::new(start, end).unwrap())),
    }
}

fn parts(slot: Option<CandidateSlot>) -> CandidateQuantityParts {
    match slot {
        Some(CandidateSlot::Quantity { value, .. }) => value.parts().clone(),
        other => panic!("expected a quantity, got {other:?}"),
    }
}

fn cited(text: &str, reference: Option<CitationRef>) -> Option<&str> {
    match reference {
        Some(CitationRef::Text(span)) => Some(span.slice(text).unwrap()),
        _ => None,
    }
}

#[test]
fn an_approximate_dose_keeps_its_amount_unit_and_bound() {
    let text = "Give about 5 mg at night.";
    let label = typed(
        json!({"value": "5", "high": null, "unit": "mg", "bound": "approx", "property": null, "duration": null}),
    );
    let quantity = parts(label.bind("dose", &quoted(text, "about 5 mg"), None));
    assert_eq!(quantity.value, QuantityValue::Value("5".into()));
    assert_eq!(quantity.unit.text.as_ref(), "mg");
    assert_eq!(quantity.bound, QuantityBound::Approximate);
    assert_eq!(quantity.property.as_ref(), "dose");
    assert_eq!(cited(text, quantity.spans.value), Some("5"));
    assert_eq!(cited(text, quantity.spans.unit), Some("mg"));
}

#[test]
fn a_lower_bound_in_any_language_comes_from_the_composer_label() {
    let text = "Die Kündigungsfrist beträgt mindestens 3 Tage.";
    let label = typed(
        json!({"value": "3", "high": null, "unit": "Tage", "bound": "min", "property": "Kündigungsfrist", "duration": "P3D"}),
    );
    let quantity = parts(label.bind("quantity", &quoted(text, "mindestens 3 Tage"), None));
    assert_eq!(quantity.value, QuantityValue::Value("3".into()));
    assert_eq!(quantity.bound, QuantityBound::AtLeast);
    assert_eq!(quantity.unit.text.as_ref(), "Tage");
    assert_eq!(quantity.property.as_ref(), "Kündigungsfrist");
    assert_eq!(cited(text, quantity.spans.value), Some("3"));
    assert_eq!(cited(text, quantity.spans.unit), Some("Tage"));
    // A lower bound states no exact span of time.
    assert_eq!(label.duration_nanos("quantity"), None);
    let exact = typed(
        json!({"value": "3", "high": null, "unit": "Tage", "bound": "exact", "property": null, "duration": "P3D"}),
    );
    assert_eq!(
        exact.duration_nanos("quantity"),
        Some(3 * 86_400 * 1_000_000_000)
    );
}

#[test]
fn a_range_cites_both_ends_however_the_numerals_are_grouped_or_signed() {
    let cases = [
        (
            "Clearance is 0.125–0.250 millimetres.",
            "0.125–0.250 millimetres",
            "0.125",
            Some("0.250"),
            "millimetres",
            "0.125–0.250",
        ),
        ("Rent rose to $1,850.", "$1,850", "1850", None, "$", "1,850"),
        (
            "Stored at −80 °C overnight.",
            "−80 °C",
            "-80",
            None,
            "°C",
            "−80",
        ),
        (
            "Dose 5-10mg daily.",
            "5-10mg",
            "5",
            Some("10"),
            "mg",
            "5-10",
        ),
        (
            "Miete 1.850,50 EUR.",
            "1.850,50 EUR",
            "1850.50",
            None,
            "EUR",
            "1.850,50",
        ),
    ];
    for (text, quote, low, high, unit, amount) in cases {
        let label = typed(json!({
            "value": low, "high": high, "unit": unit,
            "bound": if high.is_some() { "range" } else { "exact" },
            "property": null, "duration": null
        }));
        let quantity = parts(label.bind("quantity", &quoted(text, quote), None));
        assert_eq!(cited(text, quantity.spans.value), Some(amount), "{text}");
        assert_eq!(cited(text, quantity.spans.unit), Some(unit), "{text}");
        assert_eq!(quantity.bound, QuantityBound::Exact, "{text}");
    }
}

#[test]
fn a_typed_amount_the_quote_does_not_spell_in_digits_keeps_its_value_uncited() {
    let text = "We waited two minutes.";
    let label = typed(
        json!({"value": "2", "high": null, "unit": "minutes", "bound": "exact", "property": null, "duration": "PT2M"}),
    );
    let quantity = parts(label.bind("duration", &quoted(text, "two minutes"), None));
    assert_eq!(quantity.value, QuantityValue::Value("2".into()));
    assert_eq!(quantity.spans.value, None);
    assert_eq!(cited(text, quantity.spans.unit), Some("minutes"));
    assert_eq!(label.duration_nanos("duration"), Some(120 * 1_000_000_000));
}

#[test]
fn a_malformed_typed_amount_leaves_the_filler_a_literal() {
    let text = "Bay 12 holds the spare stock.";
    let slot = quoted(text, "Bay 12");
    for label in [
        json!({"value": "twelve", "high": null, "unit": "bay", "bound": "exact", "property": null, "duration": null}),
        json!({"value": "12", "high": null, "unit": " ", "bound": "exact", "property": null, "duration": null}),
        json!({"value": "12", "high": null, "unit": "x", "bound": "range", "property": null, "duration": null}),
        json!({"value": "12", "high": "14", "unit": "x", "bound": "min", "property": null, "duration": null}),
        json!({"value": "14", "high": "12", "unit": "x", "bound": "range", "property": null, "duration": null}),
    ] {
        assert!(
            typed(label.clone()).bind("quantity", &slot, None).is_none(),
            "{label}"
        );
    }
}

#[test]
fn only_fixed_length_iso_durations_count_as_an_exact_span_of_time() {
    for (duration, seconds) in [
        ("P3D", Some(259_200)),
        ("P2W", Some(1_209_600)),
        ("PT10M", Some(600)),
        ("P1DT2H", Some(93_600)),
        ("PT1.5H", Some(5_400)),
        ("P1Y", None),
        ("P2M", None),
        ("P", None),
        ("PT", None),
        ("3 days", None),
        ("PT5H2D", None),
    ] {
        assert_eq!(
            iso_duration_nanos(duration),
            seconds.map(|seconds: i128| seconds * 1_000_000_000),
            "{duration}"
        );
    }
    let total = typed(
        json!({"value": "5", "high": null, "unit": "days", "bound": "exact", "property": null, "duration": "P5D"}),
    );
    assert_eq!(total.duration_nanos("total_duration"), None);
}
