use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionRole, AssertionRoleBinding, AssertionSchema, ComposeLimits, SchemaGenerationId,
    SchemaViewLimits,
};
use brain_core::nodes::{AssertionTime, CreatedAt, SourceContext, SourceContextParts, Zone};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use serde_json::json;

use super::*;
use crate::framework::assertion_stages::{ComposeStageLimits, DetectInput, DetectLimits};

fn fact(quote: &str) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": "arrive", "definition": "reach a place"},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single",
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null},
        "source": {"who": "Ana", "relayed_by": null}, "basis": "stated", "links": []
    })
}

fn fixture(text: &str, document: Value) -> ComposedAssertions {
    fixture_with_roles(text, document, Box::default())
}

fn fixture_with_roles(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
) -> ComposedAssertions {
    let created_at = CreatedAt::new(
        TimePoint::Instant(1_749_721_200_000_000_000),
        TimePrecision::Minute,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap();
    fixture_at(text, document, roles, Some(created_at))
}

fn fixture_at(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    created_at: Option<CreatedAt>,
) -> ComposedAssertions {
    let predicates = if roles.is_empty() {
        Box::default()
    } else {
        vec![AssertionPredicateDef {
            id: brain_core::PredicateId::from(1),
            key: "arrive".into(),
            description: Some("reach a place".into()),
            aliases: Box::default(),
            roles,
            kinds: vec![AssertionKind::Event].into_boxed_slice(),
            relation: None,
        }]
        .into_boxed_slice()
    };
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::default(),
        predicates,
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 512,
        },
    )
    .unwrap();
    let mut source: SourceContextParts = SourceContextParts {
        created_at,
        creator: Some(
            brain_core::nodes::source_context::SourceIdentity::new("Ana".into()).unwrap(),
        ),
        submitter: None,
        audience: Vec::new(),
        source: None,
        attachments: Vec::new(),
        lang: None,
        region: None,
        segments: Vec::new(),
    };
    if text.is_empty() {
        source.creator = None;
    }
    let source = SourceContext::new(source, text).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let input = ComposeInput::new(
        text,
        Some(&source),
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 32,
                max_roles: 100,
            },
        },
    )
    .unwrap();
    decode(input, &document.to_string()).unwrap().into_value()
}

fn rejections(output: &ComposedAssertions) -> Vec<ComposeReason> {
    output
        .as_slice()
        .iter()
        .filter_map(|row| match row.outcome {
            CandidateOutcome::Rejected(refusal) => Some(refusal.reason()),
            CandidateOutcome::Decoded(_) => None,
        })
        .collect()
}

#[test]
fn repair_and_partial_rejection_keep_the_admitted_fact_and_receipts() {
    let mut row = fact("Ana arrived");
    row["roles"] = json!(json!([{"role": "subject", "quote": "Ana"}]).to_string());
    let payload = json!({"assertions": json!({"assertions": [row, fact("missing"), {"extra": 1}]}).to_string()});
    let output = fixture("Ana arrived. Lee departed.", payload);
    assert_eq!(
        rejections(&output),
        [ComposeReason::QuoteNotFound, ComposeReason::InvalidSchema]
    );
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!()
    };
    assert_eq!(
        candidate.fields().next().unwrap().value().citation(),
        Some(CitationRef::Text(Span::new(0, 3).unwrap()))
    );
    assert!(output.diagnostics().iter().any(
        |row| row.ordinal == 1 && row.kind == AdmissionDiagnosticKind::StringifiedFieldRepaired
    ));
}

#[test]
fn a_repeated_fact_quote_is_ambiguous_but_its_slot_can_be_scoped() {
    let mut row = fact("Ana arrived");
    row["roles"] = json!([{"role": "subject", "quote": "Ana"}]);
    let output = fixture(
        "Ana arrived. Ana left. Ana left.",
        json!({"assertions": [fact("Ana left"), row]}),
    );
    assert_eq!(rejections(&output), [ComposeReason::QuoteAmbiguous]);
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[1].outcome else {
        panic!()
    };
    assert_eq!(
        candidate.fields().next().unwrap().value().citation(),
        Some(CitationRef::Text(Span::new(0, 3).unwrap()))
    );
}

#[test]
fn required_fields_and_nonempty_predicate_and_source_are_checked_and_an_unexplained_unknown_time_degrades(
) {
    let mut rows = vec![];
    for key in ["predicate", "source", "time", "basis"] {
        let mut row = fact("Ana arrived");
        row.as_object_mut().unwrap().remove(key);
        rows.push(row);
    }
    let mut predicate = fact("Ana arrived");
    predicate["predicate"]["base_form"] = json!(" ");
    let mut source = fact("Ana arrived");
    source["source"]["relayed_by"] = json!("Pat");
    let mut time = fact("Ana arrived");
    time["time"]["anchor"] = json!(null);
    rows.extend([predicate, source, time]);
    let output = fixture("Ana arrived.", json!({"assertions": rows}));
    assert_eq!(
        rejections(&output),
        [
            ComposeReason::InvalidSchema,
            ComposeReason::InvalidSchema,
            ComposeReason::InvalidSchema,
            ComposeReason::InvalidSchema,
            ComposeReason::InvalidPredicate,
            ComposeReason::InvalidSource,
        ]
    );
    assert_time_degraded(
        &output,
        6,
        AdmissionDiagnosticKind::TimePrecisionMismatch,
        "facts[6].time.anchor",
    );
}

#[test]
fn malformed_ordered_relays_are_refused_at_the_source_field() {
    let mut blank = fact("Lee arrived.");
    blank["source"] = json!({"who": "Lee", "relayed_by": ["Pat", " ", "Ana"]});
    let mut repeated = blank.clone();
    repeated["source"]["relayed_by"][1] = json!("lee");
    let mut wrong_creator = blank.clone();
    wrong_creator["source"]["relayed_by"] = json!(["Pat", "Jo"]);
    let mut wrong_type = blank.clone();
    wrong_type["source"]["relayed_by"][1] = json!(17);
    let output = fixture(
        "Lee arrived.",
        json!({"assertions": [blank, repeated, wrong_creator, wrong_type]}),
    );
    for (row, reason) in output.as_slice().iter().zip([
        ComposeReason::InvalidSource,
        ComposeReason::InvalidSource,
        ComposeReason::InvalidSource,
        ComposeReason::InvalidSchema,
    ]) {
        let CandidateOutcome::Rejected(refusal) = row.outcome else {
            panic!("{row:?}")
        };
        assert_eq!(refusal.reason(), reason);
        assert_eq!(
            refusal.path().to_string(),
            format!("facts[{}].source.relayed_by", row.ordinal - 1)
        );
    }
}

#[test]
fn source_inference_and_the_time_quote_are_preserved_and_an_unlocated_time_quote_is_dropped() {
    let quote = "Lee says the lamp should stay on during June 1–3";
    let mut row = fact(quote);
    row["source"] = json!({"who": "Lee", "relayed_by": "Ana"});
    row["basis"] = json!("inferred");
    row["modality"] = json!("recommended");
    row["time"] = json!({"value": "2025-06-01/2025-06-03", "precision": "unknown_within_range", "anchor": null, "quote": "June 1–3"});
    let mut uncited = row.clone();
    uncited["time"]["quote"] = json!("June 1–4");
    let output = fixture(quote, json!({"assertions": [row, uncited]}));
    assert!(rejections(&output).is_empty());
    let CandidateOutcome::Decoded(kept) = &output.as_slice()[1].outcome else {
        panic!("a time quote that is not in the text keeps the fact")
    };
    let CandidateSlot::Time(kept) = kept.parts().circumstances[0].value() else {
        panic!()
    };
    assert_eq!(kept.value().text(), None);
    assert_eq!(kept.value().value(), Some("2025-06-01/2025-06-03"));
    assert_eq!(
        output
            .diagnostics()
            .iter()
            .map(|row| (row.ordinal, row.kind, row.path.unwrap().to_string()))
            .collect::<Vec<_>>(),
        [(
            2,
            AdmissionDiagnosticKind::SlotQuoteNotFound,
            "facts[1].time.quote".to_owned()
        )]
    );
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!()
    };
    assert_eq!(candidate.parts().modality, Modality::Recommended);
    assert_eq!(
        candidate.parts().attribution[0].basis,
        AttributionBasis::Inferred
    );
    assert_eq!(
        candidate.parts().attribution[1].basis,
        AttributionBasis::Reported
    );
    let CandidateSlot::Time(time) = candidate.parts().circumstances[0].value() else {
        panic!()
    };
    assert_eq!(time.value().text(), Some("June 1–3"));
}

#[test]
fn a_time_disagreeing_with_its_duration_or_modality_degrades_and_keeps_the_fact() {
    let rows: Vec<_> = [
        ("2025-05-01/2025-05-02", "actual", "2 days"),
        ("2025-05-01/2025-05-03", "actual", "2 days"),
        ("2025-05-01/2025-05-03", "actual", "around 2 days"),
        ("2025-02-30", "actual", "2 days"),
        ("2025-06-12/2025-06-13", "actual", "2 days"),
        (
            "2025-06-12T08:00Z/2025-06-12T10:00Z",
            "scheduled",
            "2 hours",
        ),
        (
            "2025-06-12T09:40Z/2025-06-12T10:00Z",
            "intended",
            "20 minutes",
        ),
    ]
    .into_iter()
    .map(|(value, modality, duration)| {
        let mut row = fact("Ana worked");
        row["modality"] = json!(modality);
        row["time"] = json!({"value": value, "precision": "day", "anchor": null, "quote": null});
        row["circumstances"] = json!([{"kind": "quantity", "value": duration}]);
        row
    })
    .collect();
    let output = fixture("Ana worked.", json!({"assertions": rows}));
    assert!(rejections(&output).is_empty());
    for (index, kind) in [
        (1, AdmissionDiagnosticKind::TimeDurationMismatch),
        (3, AdmissionDiagnosticKind::TimeInvalidEdtf),
        (4, AdmissionDiagnosticKind::TimeActualAfterCreatedAt),
        (5, AdmissionDiagnosticKind::TimeUnsplitRange),
    ] {
        assert_time_degraded(&output, index, kind, &format!("facts[{index}].time.value"));
    }
    for index in [0, 2, 6] {
        assert!(time_of(&output, index).value().is_some());
    }
    assert_eq!(output.diagnostics().len(), 4);
}

#[test]
fn duration_ranges_are_preserved_without_asserting_an_exact_elapsed_amount() {
    let text = "Ana worked for 2–4 days.";
    let mut row = fact(text);
    row["time"] = json!({"value": "2025-05-01/2025-05-03", "precision": "day", "anchor": null, "quote": null});
    row["circumstances"] = json!([{"kind": "quantity", "quote": "2–4 days"}]);
    let output = fixture(text, json!({"assertions": [row]}));
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!()
    };
    let CandidateSlot::Quantity { value, citation } = candidate.parts().circumstances[0].value()
    else {
        panic!()
    };
    assert!(
        matches!(&value.parts().value, brain_core::nodes::QuantityValue::Range { low, high } if low.as_ref() == "2" && high.as_ref() == "4")
    );
    assert!(
        matches!(citation, CandidateCitation::Quote(CitationRef::Text(span)) if span.slice(text).unwrap() == "2–4 days")
    );
}

#[test]
fn measurement_quote_cites_amount_and_unit_after_multibyte_text() {
    let text = "The café measured roughly −8.5 °C exhaust temperature.";
    let quote = "roughly −8.5 °C exhaust temperature";
    let mut row = fact(text);
    row["circumstances"] = json!([{"kind": "measurement", "quote": quote}]);
    let output = fixture(text, json!({"assertions": [row]}));
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("the cited measurement should decode");
    };
    let CandidateSlot::Quantity { value, citation } = candidate.parts().circumstances[0].value()
    else {
        panic!("the measurement should bind structurally");
    };
    let cited = |reference| match reference {
        Some(CitationRef::Text(span)) => span.slice(text).unwrap(),
        _ => panic!("the quantity component should cite its source"),
    };
    let parts = value.parts();
    assert_eq!(
        parts.value,
        brain_core::nodes::QuantityValue::Value("-8.5".into())
    );
    assert_eq!(parts.unit.text.as_ref(), "°C");
    assert_eq!(parts.property.as_ref(), "exhaust temperature");
    assert!(parts.approximate);
    assert_eq!(cited(parts.spans.value), "−8.5");
    assert_eq!(cited(parts.spans.unit), "°C");
    assert!(
        matches!(citation, CandidateCitation::Quote(CitationRef::Text(span)) if span.slice(text).unwrap() == quote)
    );
}

#[test]
fn a_measurement_without_a_stated_unit_keeps_its_quote() {
    let text = "The operator set aside 3 of them.";
    let mut row = fact(text);
    row["circumstances"] = json!([{"kind": "quantity", "quote": "3 of them"}]);
    let output = fixture(text, json!({"assertions": [row]}));
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("the original measurement should be retained");
    };
    assert!(matches!(
        candidate.parts().roles[0].value(),
        CandidateSlot::Literal { text: surface, citation: CandidateCitation::Quote(CitationRef::Text(span)) }
            if surface.as_ref() == "3 of them" && span.slice(text).unwrap() == "3 of them"
    ));
}

fn assert_refusal(output: &ComposedAssertions, index: usize, reason: ComposeReason, path: &str) {
    let CandidateOutcome::Rejected(refusal) = output.as_slice()[index].outcome else {
        panic!("expected a candidate refusal")
    };
    assert_eq!(refusal.reason(), reason);
    assert_eq!(refusal.path().to_string(), path);
}

fn time_of(output: &ComposedAssertions, index: usize) -> &AssertionTime {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!(
            "fact {index} should be admitted: {:?}",
            output.as_slice()[index]
        );
    };
    candidate
        .parts()
        .circumstances
        .iter()
        .find_map(|field| match field.value() {
            CandidateSlot::Time(time) => Some(time.value()),
            _ => None,
        })
        .expect("every fact carries a time")
}

fn assert_time_degraded(
    output: &ComposedAssertions,
    index: usize,
    kind: AdmissionDiagnosticKind,
    path: &str,
) {
    let time = time_of(output, index);
    assert_eq!(time.value(), None);
    assert_eq!(time.precision(), TimePrecision::Unknown);
    assert_eq!(time.explanation().map(|(label, _)| label), Some("unknown"));
    assert!(output.diagnostics().iter().any(|row| {
        row.ordinal == index as u32 + 1
            && row.kind == kind
            && row.path.map(|path| path.to_string()).as_deref() == Some(path)
    }));
}

/// The cited text of every non-time role and circumstance of an admitted fact.
fn cited_fields(output: &ComposedAssertions, index: usize, text: &str) -> Vec<String> {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!("fact {index} should be admitted");
    };
    candidate
        .fields()
        .filter(|field| !matches!(field.value(), CandidateSlot::Time(_)))
        .filter_map(|field| match field.value().citation() {
            Some(CitationRef::Text(span)) => Some(span.slice(text).unwrap().to_owned()),
            _ => None,
        })
        .collect()
}

fn timed_fact(quote: &str, roles: Value, time: Value, modality: &str) -> Value {
    let mut row = fact(quote);
    row["roles"] = roles;
    row["time"] = time;
    row["modality"] = json!(modality);
    row
}

#[test]
fn a_bad_time_value_keeps_the_fact_and_names_the_value_field() {
    let mut row = fact("Ana arrived");
    row["time"]["value"] = json!("2025-02-30");
    let output = fixture(
        "Ana arrived",
        json!({"assertions": [fact("Ana arrived"), row]}),
    );
    assert!(rejections(&output).is_empty());
    assert_time_degraded(
        &output,
        1,
        AdmissionDiagnosticKind::TimeInvalidEdtf,
        "facts[1].time.value",
    );
}

#[test]
fn an_invalid_time_degrades_to_its_cited_text_across_domains_and_keeps_every_role() {
    struct Case {
        text: &'static str,
        quote: &'static str,
        roles: Value,
        time: Value,
        path: &'static str,
        kind: AdmissionDiagnosticKind,
    }
    let cases = [
        // Contract: a signing date with no year, written in a non-EDTF form.
        Case {
            text: "Acme Corp agreed to renew the contract; Maria Chen signed it on March 3.",
            quote: "Maria Chen signed it on March 3",
            roles: json!([{"role": "subject", "quote": "Maria Chen"}, {"role": "object", "quote": "it"}]),
            time: json!({"value": "--03-03", "precision": "day", "anchor": "signing date", "quote": "March 3"}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // Clinical: a weekday-relative start with no reference date to resolve it.
        Case {
            text: "Patient reports chest pain since Tuesday.",
            quote: "Patient reports chest pain since Tuesday",
            roles: json!([{"role": "subject", "quote": "Patient"}, {"role": "object", "quote": "chest pain"}]),
            time: json!({"value": "Tuesday/..", "precision": "day", "anchor": "since Tuesday", "quote": "since Tuesday"}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // System log: a malformed timestamp on an error line.
        Case {
            text: "2026-13-45T25:61Z ERROR disk sda1 full on host db-7",
            quote: "2026-13-45T25:61Z ERROR disk sda1 full on host db-7",
            roles: json!([{"role": "subject", "quote": "disk sda1"}, {"role": "location", "quote": "host db-7"}]),
            time: json!({"value": "2026-13-45T25:61Z", "precision": "minute", "anchor": null, "quote": "2026-13-45T25:61Z"}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // Ticket: no value and a precision that claims one.
        Case {
            text: "Lee closed ticket T-12 sometime.",
            quote: "Lee closed ticket T-12",
            roles: json!([{"role": "subject", "quote": "Lee"}, {"role": "object", "quote": "ticket T-12"}]),
            time: json!({"value": null, "precision": "day", "anchor": "unstated", "quote": "sometime"}),
            path: "facts[0].time.precision",
            kind: AdmissionDiagnosticKind::TimePrecisionMismatch,
        },
    ];
    for case in cases {
        let quotes: Vec<String> = case
            .roles
            .as_array()
            .unwrap()
            .iter()
            .map(|role| role["quote"].as_str().unwrap().to_owned())
            .collect();
        let row = timed_fact(case.quote, case.roles, case.time.clone(), "actual");
        let output = fixture_at(
            case.text,
            json!({"assertions": [row]}),
            Box::default(),
            None,
        );
        assert!(rejections(&output).is_empty(), "{}", case.text);
        assert_time_degraded(&output, 0, case.kind, case.path);
        let time = time_of(&output, 0);
        let quote = case.time["quote"].as_str().unwrap();
        assert_eq!(time.text(), Some(quote));
        assert_eq!(
            time.span().map(|span| span.slice(case.text).unwrap()),
            Some(quote)
        );
        assert_eq!(
            time.explanation().and_then(|(_, anchor)| anchor),
            case.time["anchor"].as_str()
        );
        assert_eq!(cited_fields(&output, 0, case.text), quotes, "{}", case.text);
    }
}

#[test]
fn a_yearless_date_is_kept_unresolved_without_a_reference_time() {
    let text = "Acme Corp agreed to renew the contract; Maria Chen signed it on March 3.";
    let row = timed_fact(
        "Maria Chen signed it on March 3",
        json!([{"role": "subject", "quote": "Maria Chen"}, {"role": "object", "quote": "it"}]),
        json!({"value": "XXXX-03-03", "precision": "day", "anchor": "signing date", "quote": "March 3"}),
        "actual",
    );
    let output = fixture_at(text, json!({"assertions": [row]}), Box::default(), None);
    let time = time_of(&output, 0);
    assert_eq!(time.value(), Some("XXXX-03-03"));
    assert_eq!(time.precision(), TimePrecision::Day);
    assert_eq!(time.text(), Some("March 3"));
    assert_eq!(
        time.resolve(|_| None).start(),
        brain_core::nodes::AssertionTimeBound::Unresolved
    );
    assert!(output.diagnostics().is_empty());
    assert_eq!(cited_fields(&output, 0, text), ["Maria Chen", "it"]);
}

#[test]
fn a_yearless_date_takes_its_year_from_the_reference_time_on_the_modality_side() {
    // Reference: 2025-06-12T09:40Z.
    for (text, quote, value, modality, expected) in [
        (
            "Maria Chen signed the lease on March 3.",
            "Maria Chen signed the lease on March 3",
            "XXXX-03-03",
            "actual",
            "2025-03-03?",
        ),
        (
            "Dr. Rao noted the rash began on 08-14.",
            "the rash began on 08-14",
            "XXXX-08-14",
            "actual",
            "2024-08-14?",
        ),
        (
            "Mia's party is booked for May 2.",
            "Mia's party is booked for May 2",
            "XXXX-05-02",
            "scheduled",
            "2026-05-02?",
        ),
        (
            "The audit is due in September.",
            "The audit is due in September",
            "XXXX-09",
            "required",
            "2025-09?",
        ),
    ] {
        let row = timed_fact(
            quote,
            json!([]),
            json!({"value": value, "precision": "day", "anchor": "year unstated", "quote": null}),
            modality,
        );
        let output = fixture(text, json!({"assertions": [row]}));
        let time = time_of(&output, 0);
        assert_eq!(time.value(), Some(expected), "{text}");
        assert!(matches!(
            time.resolve(|_| None).start(),
            brain_core::nodes::AssertionTimeBound::Uncertain(_)
        ));
        assert_eq!(
            output
                .diagnostics()
                .iter()
                .map(|row| (row.kind, row.path.unwrap().to_string()))
                .collect::<Vec<_>>(),
            [(
                AdmissionDiagnosticKind::TimeYearFromReference,
                "facts[0].time.value".to_owned()
            )],
            "{text}"
        );
    }
}

#[test]
fn bad_optional_role_quotes_keep_the_fact_with_typed_downgrades() {
    for (quote, kind) in [
        ("Ana", AdmissionDiagnosticKind::SlotQuoteAmbiguous),
        ("Pat", AdmissionDiagnosticKind::SlotQuoteNotFound),
    ] {
        let output = role_quote_fixture(quote, RoleMultiplicity::Optional);
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("a valid fact survives a bad optional filler");
        };
        assert_eq!(candidate.parts().roles.len(), 1);
        assert_eq!(candidate.parts().roles[0].slot(), StructuralSlot::Subject);
        assert_eq!(output.diagnostics().len(), 1);
        let diagnostic = output.diagnostics()[0];
        assert_eq!(diagnostic.kind, kind);
        assert_eq!(diagnostic.ordinal, 1);
        assert_eq!(
            diagnostic.path.unwrap().to_string(),
            "facts[0].roles[1].quote"
        );
    }
}

#[test]
fn bad_required_role_quotes_refuse_the_fact() {
    for (quote, reason) in [
        ("Ana", ComposeReason::QuoteAmbiguous),
        ("Pat", ComposeReason::QuoteNotFound),
    ] {
        let output = role_quote_fixture(quote, RoleMultiplicity::Required);
        assert_refusal(&output, 0, reason, "facts[0].roles[1].quote");
    }
}

#[test]
fn aliases_for_required_slots_cannot_lose_their_only_filler() {
    let text = "Ana arrived.";
    for (field, label_field, label, name, slot) in [
        ("roles", "role", "from", "origin", StructuralSlot::Origin),
        (
            "circumstances",
            "kind",
            "place",
            "location",
            StructuralSlot::Location,
        ),
    ] {
        let mut row = fact(text);
        row[field] = json!([{(label_field): label, "quote": "elsewhere"}]);
        let output = fixture_with_roles(
            text,
            json!({"assertions": [row]}),
            Box::new([AssertionRole {
                name: name.into(),
                multiplicity: RoleMultiplicity::Required,
                value_kinds: Box::new([RoleValueKind::Scalar(
                    brain_core::nodes::assertion_derivation::ScalarKind::Text,
                )]),
                binding: Some(AssertionRoleBinding {
                    slot,
                    quantity_of: None,
                }),
            }]),
        );
        assert_refusal(
            &output,
            0,
            ComposeReason::QuoteNotFound,
            &format!("facts[0].{field}[0].quote"),
        );
    }
}

fn role_quote_fixture(quote: &str, multiplicity: RoleMultiplicity) -> ComposedAssertions {
    let mut row = fact("Ana and Ana waited.");
    row["roles"] = json!([
        {"role": "subject", "value": "Ana"},
        {"role": "object", "quote": quote}
    ]);
    fixture_with_roles(
        "Ana and Ana waited.",
        json!({"assertions": [row]}),
        Box::new([AssertionRole {
            name: "object".into(),
            multiplicity,
            value_kinds: Box::new([RoleValueKind::Scalar(
                brain_core::nodes::assertion_derivation::ScalarKind::Text,
            )]),
            binding: Some(AssertionRoleBinding {
                slot: StructuralSlot::Object,
                quantity_of: None,
            }),
        }]),
    )
}

#[test]
fn bad_circumstance_quotes_keep_the_fact_with_the_original_path() {
    let mut row = fact("Ana waited there and then stood there.");
    row["circumstances"] = json!([
        {"kind": "location", "quote": "there"},
        {"kind": "duration", "quote": "two minutes"},
    ]);
    let output = fixture(
        "Ana waited there and then stood there.",
        json!({"assertions": [row]}),
    );
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("a valid fact survives bad circumstance quotes");
    };
    assert!(candidate.parts().roles.is_empty());
    assert_eq!(candidate.parts().circumstances.len(), 1);
    assert_eq!(
        candidate.parts().circumstances[0].slot(),
        StructuralSlot::Time
    );
    let receipts: Vec<_> = output
        .diagnostics()
        .iter()
        .map(|row| (row.kind, row.path.unwrap().to_string()))
        .collect();
    assert_eq!(
        receipts,
        [
            (
                AdmissionDiagnosticKind::SlotQuoteAmbiguous,
                "facts[0].circumstances[0].quote".into()
            ),
            (
                AdmissionDiagnosticKind::SlotQuoteNotFound,
                "facts[0].circumstances[1].quote".into()
            ),
        ]
    );
}

#[test]
fn an_ambiguous_fact_quote_names_the_fact_quote_field() {
    let output = fixture(
        "Ana arrived. Ana arrived.",
        json!({"assertions": [fact("Ana arrived")]}),
    );
    assert_refusal(&output, 0, ComposeReason::QuoteAmbiguous, "facts[0].quote");
}

#[test]
fn each_stringified_layer_reports_the_same_field_path() {
    let mut row = fact("Ana arrived");
    let encoded = json!(row["time"].to_string());
    row["time"] = json!(encoded.to_string());
    let output = fixture("Ana arrived", json!({"assertions": [row]}));
    assert!(rejections(&output).is_empty());
    let paths: Vec<_> = output
        .diagnostics()
        .iter()
        .filter(|row| row.kind == AdmissionDiagnosticKind::StringifiedFieldRepaired)
        .map(|row| row.path.unwrap().to_string())
        .collect();
    assert_eq!(paths, ["facts[0].time", "facts[0].time"]);
}

#[test]
fn two_normalized_quotes_report_their_own_paths() {
    let mut row = fact("Ana  Lee arrived");
    row["roles"] = json!([{"role": "subject", "quote": "Ana  Lee"}]);
    let output = fixture("Ana Lee arrived", json!({"assertions": [row]}));
    let paths: Vec<_> = output
        .diagnostics()
        .iter()
        .filter(|row| row.kind == AdmissionDiagnosticKind::QuoteNormalized)
        .map(|row| row.path.unwrap().to_string())
        .collect();
    assert_eq!(paths, ["facts[0].quote", "facts[0].roles[0].quote"]);
}

#[test]
fn compose_keeps_self_supported_facts_when_link_targets_are_rejected_or_missing() {
    let mut broken = fact("absent text");
    broken["id"] = json!("broken");
    let mut report = fact("the technician reported a stoppage");
    report["id"] = json!("report");
    report["links"] = json!([
        {"relation": "content", "target": "broken"},
        {"relation": "supports", "target": "missing"},
    ]);
    let mut observation = fact("the motor stopped");
    observation["links"] = json!([{"relation": "content_of", "target": "report"}]);
    let output = fixture(
        "the technician reported a stoppage; the motor stopped",
        json!({"assertions": [broken, report, observation]}),
    );
    assert_eq!(rejections(&output), [ComposeReason::QuoteNotFound]);
    let mut diagnostics = output
        .diagnostics()
        .iter()
        .map(|row| (row.kind, row.path.unwrap().to_string()))
        .collect::<Vec<_>>();
    diagnostics.sort_by(|left, right| left.1.cmp(&right.1));
    assert_eq!(
        diagnostics,
        [
            (
                AdmissionDiagnosticKind::InvalidFactLink,
                "facts[1].links[0].target".into()
            ),
            (
                AdmissionDiagnosticKind::InvalidFactLink,
                "facts[1].links[1].target".into()
            ),
        ]
    );
    let CandidateOutcome::Decoded(child) = &output.as_slice()[2].outcome else {
        panic!()
    };
    assert!(child.parts().nested);
}

fn nested_flags(text: &str, document: Value) -> Vec<bool> {
    let output = fixture(text, document);
    assert!(rejections(&output).is_empty(), "{output:?}");
    output
        .as_slice()
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => candidate.parts().nested,
            CandidateOutcome::Rejected(_) => panic!("{output:?}"),
        })
        .collect()
}

#[test]
fn a_stated_fact_another_fact_gives_as_its_reason_stays_asserted() {
    let mut win = fact("I won my first video game tournament last week");
    win["id"] = json!("win");
    let mut excite = fact("so exciting");
    excite["links"] = json!([{"relation": "reason", "target": "win"}]);
    assert_eq!(
        nested_flags(
            "I won my first video game tournament last week - so exciting!",
            json!({"assertions": [win, excite]}),
        ),
        [false, false]
    );
}

#[test]
fn reported_believed_and_conditional_complements_stay_nested() {
    for (relation, text, frame, complement) in [
        (
            "content",
            "Lee says the lift works",
            "Lee says",
            "the lift works",
        ),
        (
            "content",
            "Ana believes the lift works",
            "Ana believes",
            "the lift works",
        ),
        (
            "condition",
            "if the lift works we ride",
            "we ride",
            "the lift works",
        ),
        (
            "whether",
            "Ana asked whether the lift works",
            "Ana asked",
            "the lift works",
        ),
    ] {
        let mut parent = fact(frame);
        let mut child = fact(complement);
        child["id"] = json!("child");
        parent["links"] = json!([{"relation": relation, "target": "child"}]);
        assert_eq!(
            nested_flags(text, json!({"assertions": [parent, child]})),
            [false, true],
            "{relation}: {text}"
        );
    }
}

#[test]
fn compose_admits_every_nested_relation_alongside_cited_literal_content() {
    for (relation, question, slot) in [
        ("content", None, StructuralSlot::Content),
        ("content_of", None, StructuralSlot::Content),
        ("condition", None, StructuralSlot::Condition),
        ("reason", None, StructuralSlot::Reason),
        (
            "whether",
            Some(brain_core::nodes::Question::Whether),
            StructuralSlot::Content,
        ),
    ]
    .into_iter()
    .chain(
        [
            ("which_subject", StructuralSlot::Subject),
            ("which_object", StructuralSlot::Object),
            ("which_recipient", StructuralSlot::Recipient),
            ("which_participant", StructuralSlot::Participant),
            ("which_content", StructuralSlot::Content),
            ("which_origin", StructuralSlot::Origin),
            ("which_destination", StructuralSlot::Destination),
            ("which_location", StructuralSlot::Location),
            ("which_time", StructuralSlot::Time),
            ("which_reason", StructuralSlot::Reason),
            ("which_manner", StructuralSlot::Manner),
            ("which_condition", StructuralSlot::Condition),
            ("which_quantity", StructuralSlot::Quantity),
        ]
        .map(|(label, slot)| {
            (
                label,
                Some(brain_core::nodes::Question::Which(slot)),
                StructuralSlot::Content,
            )
        }),
    ) {
        let mut parent = fact("the technician reported a stoppage");
        parent["id"] = json!("report");
        parent["roles"] = json!([{"role": "content", "quote": "a stoppage"}]);
        let mut child = fact("the motor stopped");
        child["id"] = json!("motor");
        let mut detail = fact("the backup kicked in");
        detail["id"] = json!("backup");
        parent["links"] = json!([{"relation": "content", "target": "backup"}]);
        if relation == "content_of" {
            child["links"] = json!([{"relation": relation, "target": "report"}]);
        } else {
            parent["links"]
                .as_array_mut()
                .unwrap()
                .push(json!({"relation": relation, "target": "motor"}));
        }
        let output = fixture(
            "the technician reported a stoppage; the motor stopped; the backup kicked in",
            json!({"assertions": [parent, child, detail]}),
        );
        assert!(rejections(&output).is_empty(), "{relation}: {output:?}");
        let CandidateOutcome::Decoded(parent) = &output.as_slice()[0].outcome else {
            panic!()
        };
        let field = parent
            .fields()
            .find(|field| {
                matches!(
                    field.value(),
                    CandidateSlot::Assertion {
                        target: CandidateRef::Local(2),
                        ..
                    }
                )
            })
            .unwrap();
        assert_eq!(field.slot(), slot, "{relation}");
        if let CandidateRole::Content {
            question: actual, ..
        } = field
        {
            assert_eq!(*actual, question, "{relation}");
        }
    }
}

#[test]
fn compose_repeated_role_quote_uses_the_occurrence_in_the_fact_scope() {
    let text =
        "Élan arrived. Élan\u{1c}Rao reported a stoppage. Élan  Rao left. Élan\tRao returned.";
    let mut row = fact("Élan\u{1c}Rao reported a stoppage");
    row["roles"] = json!([{"role": "subject", "quote": "Élan Rao"}]);
    let output = fixture(text, json!({"assertions": [row]}));
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("{output:?}")
    };
    let span = candidate
        .fields()
        .next()
        .unwrap()
        .value()
        .citation()
        .unwrap();
    let CitationRef::Text(span) = span else {
        panic!()
    };
    assert_eq!(span.slice(text).unwrap(), "Élan\u{1c}Rao");
}

#[test]
fn compose_repeated_role_quote_outside_fact_scope_is_ambiguous() {
    for text in [
        "Élan Rao arrived; the motor stopped; Élan Rao left",
        "Élan\u{1c}Rao arrived; the motor stopped; Élan\u{1f}Rao left",
    ] {
        let mut row = fact("the motor stopped");
        row["roles"] = json!([{"role": "subject", "quote": "Élan Rao"}]);
        let output = fixture(text, json!({"assertions": [row]}));
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("a bad optional quote cannot refuse the fact");
        };
        assert!(candidate.parts().roles.is_empty());
        let diagnostic = output.diagnostics()[0];
        assert_eq!(diagnostic.kind, AdmissionDiagnosticKind::SlotQuoteAmbiguous);
        assert_eq!(
            diagnostic.path.unwrap().to_string(),
            "facts[0].roles[0].quote"
        );
    }
}

#[test]
fn compose_keeps_the_questions_a_memory_answers_with_located_answers() {
    let text = "Ana arrived in Paris.";
    let composed = fixture(
        text,
        json!({
            "assertions": [fact("Ana arrived in Paris.")],
            "questions": [
                {"question": "Where did Ana arrive?", "answer": "Paris"},
                {"question": "Who arrived?", "answer": "Berlin"},
                {"question": "Not a question", "answer": "Ana"},
                {"question": "Where did Ana arrive?", "answer": "Paris"}
            ]
        }),
    );
    let questions = composed.questions().as_slice();
    assert_eq!(
        questions.len(),
        1,
        "unlocated, malformed and repeated questions drop"
    );
    assert_eq!(questions[0].text(), "Where did Ana arrive?");
    assert_eq!(questions[0].answer().slice(text).unwrap(), "Paris");
    let without = fixture(text, json!({"assertions": [fact("Ana arrived in Paris.")]}));
    assert!(without.questions().is_empty());
}
