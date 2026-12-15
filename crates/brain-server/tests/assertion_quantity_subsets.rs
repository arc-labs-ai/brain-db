#![cfg(target_os = "linux")]

use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, ComposeDisposition, ComposeReason,
};
use brain_core::nodes::{
    AssertionKind, Citation, QuantitySpans, QuantityUnit, QuantityValue, StructuralSlot,
};
use brain_core::time::Span;
use brain_core::EntityId;
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionInspectRow, AssertionValueView, ComposeReceiptView, QuantityOfView,
    QuantityRefView, QuantityView,
};
use brain_server::config;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assertions, candidate, encode, finding, literal, quote, settled, Script, SPACE,
};

fn quantity(source: &str, citation: &str, unit: &str, property: &str) -> Value {
    json!({
        "unit": {"text": unit, "code": null},
        "property": property,
        "of": null,
        "approximate": false,
        "subset_of": null,
        "inferred": false,
        "derived": false,
        "spans": {"value": null, "unit": quote(source, unit), "of": null},
        "citation": quote(source, citation)
    })
}

fn clause(source: &str, text: &str, predicate: &str, quantity: Value) -> Value {
    let mut row = candidate(source, predicate, AssertionKind::State);
    row["text"] = json!(text);
    row["span"] = json!(quote(source, text));
    row["circumstances"] = json!([{"slot": "quantity", "value": {"quantity": quantity}}]);
    row
}

fn inspected_quantity<'a>(
    row: &'a AssertionInspectRow,
    source: &str,
    citation: &str,
) -> &'a QuantityView {
    let [filler] = row.circumstances() else {
        panic!("expected one quantity circumstance: {row:?}");
    };
    assert_eq!(filler.slot, StructuralSlot::Quantity);
    assert_eq!(filler.citation, Citation::Span(quote(source, citation)));
    let AssertionValueView::Quantity(quantity) = &filler.value else {
        panic!("expected a typed quantity: {filler:?}");
    };
    quantity
}

#[tokio::test]
async fn quantity_preserves_n_of_m() {
    const TEXT: &str = concat!(
        "There were 1,200 tenants, of whom 46 renewed. ",
        "Rotor R4 had about 0.125–0.250 millimetres of clearance. ",
        "The second alert sounded. Of 900 seats, 100 sold and the rest remained."
    );
    const TOTAL: &str = "There were 1,200 tenants";
    const RENEWED: &str = "46 renewed";
    const CLEARANCE: &str = "Rotor R4 had about 0.125–0.250 millimetres of clearance";
    const RANGE: &str = "0.125–0.250";
    const ALERT: &str = "The second alert sounded";
    const REMAINING: &str = "Of 900 seats, 100 sold and the rest remained";

    let script = Script::new().await;
    script.set(TEXT, &[("Rotor R4", "item")], |prompt| {
        let mut total = quantity(TEXT, "1,200 tenants", "tenants", "tenant count");
        total["value"] = json!("1200");
        total["of"] = json!({"role": "subject"});
        total["spans"]["value"] = json!(quote(TEXT, "1,200"));
        total["spans"]["of"] = json!(quote(TEXT, "tenants"));
        let mut subset = total.clone();
        subset["value"] = json!("46");
        subset["spans"]["value"] = json!(quote(TEXT, "46"));
        subset["citation"] = json!(quote(TEXT, RENEWED));
        subset["subset_of"] = json!({"assertion": 1, "ordinal": 0});
        let mut total = clause(TEXT, TOTAL, "were", total);
        let mut subset = clause(TEXT, RENEWED, "renewed", subset);
        let subject = json!([{"slot": "subject", "value": literal(TEXT, "tenants")}]);
        total["roles"] = subject.clone();
        subset["roles"] = subject;

        let mut range = quantity(TEXT, "0.125–0.250 millimetres", "millimetres", "clearance");
        range["range"] = json!({"low": "0.125", "high": "0.250"});
        range["unit"]["code"] = json!("mm");
        range["of"] = json!({"entity": finding(prompt, "Rotor R4")});
        range["approximate"] = json!(true);
        range["spans"]["value"] = json!(quote(TEXT, RANGE));
        range["spans"]["of"] = json!(quote(TEXT, "Rotor R4"));

        let mut inferred = quantity(TEXT, "second alert", "alert", "alert count");
        inferred["value"] = json!("2");
        inferred["inferred"] = json!(true);
        inferred["spans"]["value"] = json!(quote(TEXT, "second"));

        let mut derived = quantity(TEXT, REMAINING, "seats", "remaining capacity");
        derived["value"] = json!("800");
        derived["derived"] = json!(true);

        vec![
            total,
            subset,
            clause(TEXT, CLEARANCE, "had", range),
            clause(TEXT, ALERT, "sounded", inferred),
            clause(TEXT, REMAINING, "remained", derived),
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
    assert_eq!(view.total_assertions(), 5);
    assert!(!view.truncated());
    let receipt = view.receipt.as_ref().unwrap();
    let AdmitReceiptView::Completed { outcomes, .. } = &receipt.admit else {
        panic!("expected completed admission: {receipt:?}");
    };
    let key = total.assertion_id.key();
    assert_eq!(key.memory_id(), memory);
    assert_eq!(outcomes.total(), view.total_assertions());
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

    for (row, value, surface, citation, subset_of) in [
        (total, "1200", "1,200", "1,200 tenants", None),
        (
            subset,
            "46",
            "46",
            RENEWED,
            Some(QuantityRefView {
                assertion: total.assertion_id,
                ordinal: 0,
            }),
        ),
    ] {
        assert_eq!(
            inspected_quantity(row, TEXT, citation),
            &QuantityView {
                value: QuantityValue::Value(value.into()),
                unit: QuantityUnit {
                    text: "tenants".into(),
                    code: None
                },
                property: "tenant count".into(),
                of: Some(QuantityOfView::Role("subject".into())),
                approximate: false,
                subset_of,
                inferred: false,
                derived: false,
                spans: QuantitySpans {
                    value: Some(quote(TEXT, surface)),
                    unit: Some(quote(TEXT, "tenants")),
                    of: Some(quote(TEXT, "tenants")),
                },
            }
        );
    }

    let rotor = EntityId::from_bytes(client.extracted_entity(SPACE, "Rotor R4").await.0);
    assert_eq!(
        inspected_quantity(range, TEXT, "0.125–0.250 millimetres"),
        &QuantityView {
            value: QuantityValue::Range {
                low: "0.125".into(),
                high: "0.250".into()
            },
            unit: QuantityUnit {
                text: "millimetres".into(),
                code: Some("mm".into())
            },
            property: "clearance".into(),
            of: Some(QuantityOfView::Entity(rotor)),
            approximate: true,
            subset_of: None,
            inferred: false,
            derived: false,
            spans: QuantitySpans {
                value: Some(quote(TEXT, RANGE)),
                unit: Some(quote(TEXT, "millimetres")),
                of: Some(quote(TEXT, "Rotor R4")),
            },
        }
    );

    let inferred = inspected_quantity(inferred, TEXT, "second alert");
    assert_eq!(inferred.value, QuantityValue::Value("2".into()));
    assert_eq!(inferred.spans.value, Some(quote(TEXT, "second")));
    assert!(inferred.inferred);
    assert!(!inferred.derived);
    let derived = inspected_quantity(derived, TEXT, REMAINING);
    assert_eq!(derived.value, QuantityValue::Value("800".into()));
    assert_eq!(derived.spans.value, None);
    assert!(derived.derived);
    assert!(!derived.inferred);
    server.stop().await;
}

#[tokio::test]
async fn quantity_rejects_bad_subset_reference() {
    const TEXT: &str = concat!(
        "Élan recorded 100 metres of cable, marked 101 metres and flagged 90 metres. ",
        "The remaining estimates were 95, 96, 97, 98, 99 and 99.0 metres. ",
        "The cable occupied 10–20 metres and weighed 7 kilograms."
    );
    const TOTAL: &str = "recorded 100 metres of cable";

    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let mut total = quantity(TEXT, "100 metres", "metres", "length");
        total["value"] = json!("100");
        total["unit"]["code"] = json!("m");
        total["spans"]["value"] = json!(quote(TEXT, "100"));
        let subset = |value: &str, target, ordinal| {
            let mut quantity = total.clone();
            quantity["value"] = json!(value);
            quantity["subset_of"] = json!({"assertion": target, "ordinal": ordinal});
            quantity["spans"]["value"] = json!(quote(TEXT, value));
            quantity["citation"] = json!(quote(TEXT, value));
            quantity
        };
        let mut property = subset("96", 1, 0);
        property["property"] = json!("width");
        let mut code = subset("97", 1, 0);
        code["unit"]["code"] = json!("cm");
        let mut unit = quantity(TEXT, "7 kilograms", "kilograms", "length");
        unit["value"] = json!("7");
        unit["subset_of"] = json!({"assertion": 1, "ordinal": 0});
        unit["spans"]["value"] = json!(quote(TEXT, "7"));
        let mut reversed = quantity(TEXT, "10–20 metres", "metres", "length");
        reversed["range"] = json!({"low": "20", "high": "10"});
        reversed["spans"]["value"] = json!(quote(TEXT, "10–20"));
        let mut split_utf8 = quantity(TEXT, "Élan", "metres", "length");
        split_utf8["value"] = json!("98");
        split_utf8["spans"]["value"] = json!(Span::new(1, quote(TEXT, "Élan").end()).unwrap());

        vec![
            clause(TEXT, TOTAL, "recorded", total.clone()),
            clause(TEXT, "marked 101 metres", "marked", subset("101", 1, 0)),
            clause(TEXT, "flagged 90 metres", "flagged", subset("90", 99, 0)),
            clause(TEXT, "95", "estimates", subset("95", 1, 1)),
            clause(TEXT, "96", "estimates", property),
            clause(TEXT, "97", "estimates", code),
            clause(TEXT, "weighed 7 kilograms", "weighed", unit),
            clause(TEXT, "99 and", "estimates", subset("99", 9, 0)),
            clause(TEXT, "99.0 metres", "estimates", subset("99.0", 8, 0)),
            clause(TEXT, "occupied 10–20 metres", "occupied", reversed),
            clause(TEXT, "98", "estimates", split_utf8),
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
        outcomes: admit, ..
    } = &receipt.admit
    else {
        panic!("expected completed admission: {receipt:?}");
    };
    let total_id = view.assertions()[0].assertion_id;
    assert_eq!(total_id.ordinal(), 1);
    assert_eq!(total_id.memory_id(), memory);
    assert_eq!(view.assertions()[0].text.as_ref(), TOTAL);

    let invalid_reference =
        AdmissionDisposition::Dropped(AdmissionReason::InvalidQuantityReference);
    let cyclic_reference = AdmissionDisposition::Dropped(AdmissionReason::CyclicReference);
    let rejected = |reason| {
        (
            ComposeDisposition::Rejected(reason),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(reason)),
        )
    };
    let expected = [
        (
            "valid total",
            (
                ComposeDisposition::Decoded,
                AdmissionDisposition::Admitted(total_id),
            ),
        ),
        (
            "subset exceeds total",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "missing assertion",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "missing quantity ordinal",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "mismatched property",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "mismatched unit code",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "mismatched unit text",
            (ComposeDisposition::Decoded, invalid_reference),
        ),
        (
            "first member of cycle",
            (ComposeDisposition::Decoded, cyclic_reference),
        ),
        (
            "second member of cycle",
            (ComposeDisposition::Decoded, cyclic_reference),
        ),
        ("reversed range", rejected(ComposeReason::MalformedQuantity)),
        (
            "split UTF-8 span",
            rejected(ComposeReason::MalformedCitation),
        ),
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
        assert_eq!(composed.outcome, composition, "{case}");
        assert_eq!(admitted.disposition, admission, "{case}");
    }
    assert_eq!(view.total_assertions(), 1);
    assert!(!view.truncated());
    server.stop().await;
}
