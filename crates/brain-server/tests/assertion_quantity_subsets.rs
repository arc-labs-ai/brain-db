#![cfg(target_os = "linux")]

use brain_core::nodes::assertion_derivation::{AdmissionDiagnosticKind, AdmissionDisposition};
use brain_core::nodes::{Citation, QuantityValue, StructuralSlot};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionInspectRow, AssertionValueView, ComposeReceiptView,
    QuantityBoundView, QuantityOfView, QuantityRefView, QuantityView,
};
use brain_server::config;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{assertions, encode, quote, settled, Script, SPACE};

fn fact(text: &str, predicate: &str, circumstances: Value) -> Value {
    json!({
        "id": null,
        "quote": text,
        "predicate": {"base_form": predicate, "definition": predicate, "symmetric": false},
        "roles": [],
        "circumstances": circumstances,
        "polarity": "positive", "modality": "actual", "recurrence": "single", "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null},
        "basis": "stated",
        "links": [], "value_time": null,
    })
}

/// The composer's typed reading of an amount.
fn amount(
    value: &str,
    high: Option<&str>,
    unit: &str,
    bound: &str,
    property: Option<&str>,
) -> Value {
    json!({"value": value, "high": high, "unit": unit, "bound": bound, "property": property, "duration": null})
}

/// "<value> <unit> of <property>" typed as the composer reads it.
fn measured(text: &str) -> Value {
    let words: Vec<_> = text.split_whitespace().collect();
    amount(words[0], None, words[1], "exact", words.get(3).copied())
}

fn inspected_quantity(row: &AssertionInspectRow) -> (&QuantityView, Citation) {
    let mut quantities = row
        .circumstances()
        .iter()
        .filter(|filler| filler.slot == StructuralSlot::Quantity);
    let filler = quantities.next().expect("quantity");
    assert!(quantities.next().is_none());
    let AssertionValueView::Quantity(quantity) = &filler.value else {
        panic!("expected a typed quantity: {filler:?}");
    };
    (quantity, filler.citation)
}

#[tokio::test]
async fn quantity_preserves_n_of_m() {
    const TOTAL: &str = "There were 1,200 tenants";
    const RENEWED: &str = "46 renewed";
    const CLEARANCE: &str = "Rotor R4 had about 0.125–0.250 millimetres of clearance";
    const ALERT: &str = "The second alert sounded";
    const REMAINING: &str = "Of 900 seats, 100 sold and the rest remained";
    const TEXT: &str = concat!(
        "There were 1,200 tenants, of whom 46 renewed. ",
        "Rotor R4 had about 0.125–0.250 millimetres of clearance. ",
        "The second alert sounded. Of 900 seats, 100 sold and the rest remained."
    );

    let script = Script::new().await;
    script.set(TEXT, &[("Rotor R4", "item")], |_| {
        let mut total = fact(
            TOTAL,
            "exist",
            json!([{"kind": "quantity", "quote": "1,200 tenants",
                "quantity": amount("1200", None, "tenants", "exact", None)}]),
        );
        total["id"] = json!("all-tenants");
        let mut subset = fact(
            RENEWED,
            "renew",
            json!([{"kind": "quantity", "value": "46 tenants",
                "quantity": amount("46", None, "tenants", "exact", None)}]),
        );
        subset["links"] = json!([{"relation": "subset_of", "target": "all-tenants"}]);
        let mut range = fact(
            CLEARANCE,
            "have",
            json!([
                {"kind": "quantity", "quote": "about 0.125–0.250 millimetres of clearance",
                    "quantity": amount("0.125", Some("0.250"), "millimetres", "range", Some("clearance"))},
                {"kind": "quantity_of", "value": "subject"},
                {"kind": "quantity_referent", "quote": "Rotor R4"},
            ]),
        );
        range["roles"] = json!([{"role": "subject", "quote": "Rotor R4", "description": null}]);
        vec![
            total,
            subset,
            range,
            fact(
                ALERT,
                "sound",
                json!([{"kind": "quantity", "value": "2 alerts",
                    "quantity": amount("2", None, "alerts", "exact", None)}]),
            ),
            fact(
                REMAINING,
                "remain",
                json!([{"kind": "derived_quantity", "value": "800 seats",
                    "quantity": amount("800", None, "seats", "exact", None)}]),
            ),
        ]
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let view = assertions(&response);
    let [total, subset, range, inferred, derived] = view.assertions() else {
        panic!("expected all five quantity assertions: {view:?}");
    };
    assert_eq!(view.assertions.total(), 5);
    assert!(view.assertions.next().is_none());
    let receipt = view.receipt.as_ref().unwrap();
    let AdmitReceiptView::Completed { outcomes, .. } = &receipt.admit else {
        panic!("expected completed admission: {receipt:?}");
    };
    let key = total.assertion_id.key();
    assert_eq!(key.memory_id(), memory);
    assert_eq!(outcomes.total(), view.assertions.total());
    assert_eq!(outcomes.rows().len(), view.assertions().len());
    for (ordinal, ((row, outcome), text)) in (1..).zip(
        view.assertions()
            .iter()
            .zip(outcomes.rows())
            .zip([TOTAL, RENEWED, CLEARANCE, ALERT, REMAINING]),
    ) {
        assert_eq!(row.assertion_id, key.assertion_id(ordinal));
        assert_eq!(row.text.as_ref(), text);
        assert_eq!(row.span.slice(TEXT).unwrap(), text);
        assert_eq!(outcome.ordinal, ordinal);
        assert_eq!(
            outcome.disposition,
            AdmissionDisposition::Admitted(row.assertion_id)
        );
    }

    let total_id = total.assertion_id;
    let (total, citation) = inspected_quantity(total);
    assert_eq!(citation, Citation::Span(quote(TEXT, "1,200 tenants")));
    assert_eq!(total.value, QuantityValue::Value("1200".into()));
    assert_eq!(total.unit.text.as_ref(), "tenants");
    assert_eq!(total.spans.value, Some(quote(TEXT, "1,200")));
    assert_eq!(total.spans.unit, Some(quote(TEXT, "tenants")));
    assert_eq!(total.subset_of, None);
    assert!(!total.inferred);

    let (subset, citation) = inspected_quantity(subset);
    assert_eq!(citation, Citation::Inferred);
    assert_eq!(subset.value, QuantityValue::Value("46".into()));
    assert_eq!(subset.unit, total.unit);
    assert_eq!(subset.property, total.property);
    assert_eq!(
        subset.subset_of,
        Some(QuantityRefView {
            assertion: total_id,
            ordinal: 0
        })
    );

    let rotor = client.extracted_entity(SPACE, "Rotor R4").await.0;
    assert!(
        matches!(range.roles()[0].value, AssertionValueView::Entity { id, .. } if id.to_bytes() == rotor)
    );
    let (range, citation) = inspected_quantity(range);
    assert_eq!(
        citation,
        Citation::Span(quote(TEXT, "about 0.125–0.250 millimetres of clearance"))
    );
    assert_eq!(
        range.value,
        QuantityValue::Range {
            low: "0.125".into(),
            high: "0.250".into()
        }
    );
    assert_eq!(range.unit.text.as_ref(), "millimetres");
    assert_eq!(range.property.as_ref(), "clearance");
    assert_eq!(range.of, Some(QuantityOfView::Role("subject".into())));
    assert_eq!(range.spans.value, Some(quote(TEXT, "0.125–0.250")));
    assert_eq!(range.spans.unit, Some(quote(TEXT, "millimetres")));
    assert_eq!(range.spans.of, Some(quote(TEXT, "Rotor R4")));
    assert_eq!(range.bound, QuantityBoundView::Exact);

    let (inferred, _) = inspected_quantity(inferred);
    assert_eq!(inferred.value, QuantityValue::Value("2".into()));
    assert!(inferred.inferred);
    assert!(!inferred.derived);
    let (derived, _) = inspected_quantity(derived);
    assert_eq!(derived.value, QuantityValue::Value("800".into()));
    assert_eq!(derived.spans.value, None);
    assert!(derived.derived);
    assert!(!derived.inferred);
    server.stop().await;
}

#[tokio::test]
async fn quantity_rejects_bad_subset_reference() {
    const TOTAL: &str = "recorded 100 metres of cable";
    const TEXT: &str = concat!(
        "Élan recorded 100 metres of cable, marked 101 metres of cable and flagged 90 metres of cable. ",
        "The estimates were 95 metres of cable, 96 metres of width, 97 centimetres of cable, ",
        "99 metres of cable and 99.0 metres of cable. The cable occupied 20–10 metres ",
        "and weighed 7 kilograms of cable."
    );

    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let mut total = fact(
            TOTAL,
            "record",
            json!([{"kind": "quantity", "quote": "100 metres of cable",
                "quantity": measured("100 metres of cable")}]),
        );
        total["id"] = json!("total");
        let subset = |text: &str, target: &str| {
            let mut row = fact(
                text,
                "measure",
                json!([{"kind": "quantity", "quote": text, "quantity": measured(text)}]),
            );
            row["links"] = json!([{"relation": "subset_of", "target": target}]);
            row
        };
        let mut without_amount = fact("The estimates were", "estimate", json!([]));
        without_amount["id"] = json!("without-amount");
        let mut first = subset("99 metres of cable and", "second");
        first["circumstances"][0]["quote"] = json!("99 metres of cable");
        first["id"] = json!("first");
        let mut second = subset("99.0 metres of cable", "first");
        second["id"] = json!("second");
        vec![
            total,
            subset("101 metres of cable", "total"),
            subset("90 metres of cable", "missing"),
            subset("95 metres of cable", "without-amount"),
            subset("96 metres of width", "total"),
            subset("97 centimetres of cable", "total"),
            subset("7 kilograms of cable", "total"),
            first,
            second,
            fact(
                "20–10 metres",
                "occupy",
                json!([{"kind": "quantity", "quote": "20–10 metres",
                    "quantity": amount("20", Some("10"), "metres", "range", None)}]),
            ),
            fact(
                "lan recorded",
                "record",
                json!([{"kind": "quantity", "quote": "Élan split",
                    "quantity": amount("1", None, "split", "exact", None)}]),
            ),
            without_amount,
        ]
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let view = assertions(&response);
    let receipt = view.receipt.as_ref().unwrap();
    let ComposeReceiptView::Completed {
        outcomes: compose, ..
    } = &receipt.compose
    else {
        panic!("expected completed composition: {receipt:?}");
    };
    let AdmitReceiptView::Completed {
        outcomes: admit,
        diagnostics,
        ..
    } = &receipt.admit
    else {
        panic!("expected completed admission: {receipt:?}");
    };
    let total = &view.assertions()[0];
    let total_id = total.assertion_id;
    assert_eq!(total_id.ordinal(), 1);
    assert_eq!(total_id.memory_id(), memory);
    assert_eq!(total.text.as_ref(), TOTAL);

    let admitted = |ordinal| {
        (
            None,
            AdmissionDisposition::Admitted(total_id.key().assertion_id(ordinal)),
        )
    };
    let expected = [
        (
            "valid total",
            (None, AdmissionDisposition::Admitted(total_id)),
        ),
        ("subset exceeds total", admitted(2)),
        ("missing assertion", admitted(3)),
        ("missing target quantity", admitted(4)),
        ("mismatched property", admitted(5)),
        ("mismatched metric unit", admitted(6)),
        ("mismatched unit text", admitted(7)),
        ("first member of cycle", admitted(8)),
        ("second member of cycle", admitted(9)),
        ("reversed range kept as its words", admitted(10)),
        ("missing optional Unicode value quote", admitted(11)),
        ("ordinary fact without an amount", admitted(12)),
    ];
    for count in [
        compose.total(),
        compose.returned(),
        admit.total(),
        admit.returned(),
    ] {
        assert_eq!(count as usize, expected.len());
    }
    for (ordinal, ((composed, admitted), (case, (composition, admission)))) in
        (1..).zip(compose.rows().iter().zip(admit.rows()).zip(expected))
    {
        assert_eq!(composed.ordinal, ordinal, "{case}");
        assert_eq!(admitted.ordinal, ordinal, "{case}");
        assert_eq!(
            composed.outcome.refusal().map(|refusal| refusal.reason()),
            composition,
            "{case}"
        );
        assert_eq!(admitted.disposition, admission, "{case}");
    }
    assert_eq!(
        diagnostics
            .rows()
            .iter()
            .filter(|row| row.0.kind == AdmissionDiagnosticKind::InvalidFactLink)
            .map(|row| (row.0.ordinal, row.0.path.unwrap().to_string()))
            .collect::<Vec<_>>(),
        (2..=9)
            .map(|ordinal| (ordinal, format!("facts[{}].links[0].target", ordinal - 1)))
            .collect::<Vec<_>>()
    );
    for row in &view.assertions()[1..9] {
        assert!(inspected_quantity(row).0.subset_of.is_none());
    }
    assert!(diagnostics.rows().iter().any(|row| {
        row.0.ordinal == 11
            && row.0.kind == AdmissionDiagnosticKind::SlotQuoteNotFound
            && row.0.path == Some("facts[10].circumstances[0].quote".parse().unwrap())
    }));
    for (index, ordinal) in [(9, 10), (10, 11)] {
        let unquantified = &view.assertions()[index];
        assert_eq!(unquantified.assertion_id.ordinal(), ordinal);
        assert!(unquantified
            .circumstances()
            .iter()
            .all(|filler| filler.slot != StructuralSlot::Quantity));
    }
    assert_eq!(view.assertions.total(), 12);
    assert!(view.assertions.next().is_none());
    server.stop().await;
}
