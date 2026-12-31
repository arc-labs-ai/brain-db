use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionRole, AssertionRoleBinding, AssertionSchema, ComposeLimits, DetectedMatch,
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, ReferentKeyKind, SchemaGenerationId,
    SchemaViewLimits,
};
use brain_core::nodes::{
    AssertionTime, CreatedAt, ReferenceBasis, SourceContext, SourceContextParts, Zone,
};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use serde_json::json;

use super::*;
use crate::framework::assertion_stages::{ComposeStageLimits, DetectInput, DetectLimits};

mod antecedent_words;
mod asked;
mod attachment_source;
mod open_referents;
mod refusal_detail;
mod same_as;
mod speaker_groups;
mod typed_values;

fn fact(quote: &str) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": "arrive", "definition": "reach a place", "symmetric": false},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single", "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "Ana", "relayed_by": null}, "basis": "stated", "links": [], "value_time": null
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
    fixture_detected(text, document, roles, &[])
}

/// Composes with `named` surfaces detected in an entity label group.
fn fixture_named(text: &str, document: Value, named: &[&str]) -> ComposedAssertions {
    fixture_detected(text, document, Box::default(), named)
}

fn fixture_detected(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    named: &[&str],
) -> ComposedAssertions {
    let created_at = CreatedAt::new(
        TimePoint::Instant(1_749_721_200_000_000_000),
        TimePrecision::Minute,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap();
    compose_with_origin(text, document, roles, Some(created_at), 0, named)
}

/// Composes with `created_at` as the memory's said-at; without one, relative times resolve
/// against the recorded ingestion time.
fn fixture_at(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    created_at: Option<CreatedAt>,
) -> ComposedAssertions {
    compose_with_origin(
        text,
        document,
        roles,
        created_at,
        INGESTED_WEDNESDAY_2026_12_16,
        &[],
    )
}

fn compose_with_origin(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    created_at: Option<CreatedAt>,
    ingested_at: u64,
    named: &[&str],
) -> ComposedAssertions {
    compose_knowing(
        text,
        document,
        roles,
        created_at,
        ingested_at,
        named,
        brain_core::nodes::KnownProperties::none(),
    )
}

fn compose_knowing(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    created_at: Option<CreatedAt>,
    ingested_at: u64,
    named: &[&str],
    known: &brain_core::nodes::KnownProperties,
) -> ComposedAssertions {
    compose_in_session(
        text,
        document,
        roles,
        created_at,
        ingested_at,
        named,
        known,
        brain_core::nodes::KnownRelations::none(),
        brain_core::nodes::KnownEntities::none(),
        brain_core::nodes::PrecedingTurns::none(),
    )
}

/// Composes a memory whose session held `preceding` before it.
#[allow(clippy::too_many_arguments)]
fn compose_in_session(
    text: &str,
    document: Value,
    roles: Box<[AssertionRole]>,
    created_at: Option<CreatedAt>,
    ingested_at: u64,
    named: &[&str],
    known: &brain_core::nodes::KnownProperties,
    relations: &brain_core::nodes::KnownRelations,
    entities: &brain_core::nodes::KnownEntities,
    preceding: &brain_core::nodes::PrecedingTurns,
) -> ComposedAssertions {
    let groups = if named.is_empty() {
        Box::default()
    } else {
        vec![DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: vec![DetectionLabel {
                id: DetectionLabelId(0),
                key: "thing".into(),
                prompt: "named thing".into(),
                entity_type: None,
            }]
            .into_boxed_slice(),
        }]
        .into_boxed_slice()
    };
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
        groups,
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
            max_findings: named.len().max(1),
        },
    }
    .complete(
        named
            .iter()
            .map(|surface| {
                let start = text.find(surface).unwrap();
                DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(start as u32, (start + surface.len()) as u32).unwrap(),
                    score: 0.9,
                }
            })
            .collect(),
    )
    .unwrap();
    let input = ComposeInput::new(
        text,
        crate::framework::assertion_stages::MemoryOrigin {
            source: Some(&source),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(ingested_at),
            known,
            relations,
            entities,
            preceding,
        },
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
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Rejected(refusal) => Some(refusal.reason()),
            CandidateOutcome::Decoded(_) => None,
        })
        .collect()
}

#[test]
fn repair_and_partial_rejection_keep_the_admitted_fact_and_receipts() {
    let mut row = fact("Ana arrived");
    row["roles"] =
        json!(json!([{"role": "subject", "quote": "Ana", "description": null}]).to_string());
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
    row["roles"] = json!([{"role": "subject", "quote": "Ana", "description": null}]);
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
    wrong_creator["source"]["relayed_by"] = json!(["Pat", "Ji"]);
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
        let CandidateOutcome::Rejected(refusal) = &row.outcome else {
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
    row["time"] = json!({"value": "2025-06-01/2025-06-03", "precision": "unknown_within_range", "anchor": null, "quote": "June 1–3", "rule": null});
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
        ("2025-05-01/2025-05-02", "actual", ("2", "days", "exact", "P2D")),
        ("2025-05-01/2025-05-04", "actual", ("2", "days", "exact", "P2D")),
        ("2025-05-01/2025-05-03", "actual", ("2", "days", "approx", "P2D")),
        ("2025-02-30", "actual", ("2", "days", "exact", "P2D")),
        ("2025-06-13/2025-06-14", "actual", ("2", "days", "exact", "P2D")),
        (
            "2025-06-12T08:00Z/2025-06-12T10:00Z",
            "scheduled",
            ("2", "hours", "exact", "PT2H"),
        ),
        (
            "2025-06-12T09:40Z/2025-06-12T10:00Z",
            "intended",
            ("20", "minutes", "exact", "PT20M"),
        ),
    ]
    .into_iter()
    .map(|(value, modality, (amount, unit, bound, duration))| {
        let mut row = fact("Ana worked");
        row["modality"] = json!(modality);
        row["time"] = json!({"value": value, "precision": "day", "anchor": null, "quote": null, "rule": null});
        row["circumstances"] = json!([{
            "kind": "duration", "value": format!("{amount} {unit}"),
            "quantity": {"value": amount, "high": null, "unit": unit, "bound": bound, "property": null, "duration": duration}
        }]);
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

/// A period that has begun when it is said and runs past it is actual with
/// its stated end: pool "closed until Friday" (`../2025-06-13`), clinic
/// "from yesterday until Sunday", German "bis Freitag". One that begins
/// after it was said is not actual.
#[test]
fn an_actual_period_is_judged_by_its_start_and_keeps_its_end() {
    let rows: Vec<_> = [
        ("../2025-06-13", true),
        ("2025-06-11/2025-06-15", true),
        ("2025-06-12/2025-06-20", true),
        ("2025-06-13/2025-06-20", false),
    ]
    .into_iter()
    .map(|(value, _)| {
        let mut row = fact("Ana worked");
        row["time"] = json!({"value": value, "precision": "day", "anchor": null, "quote": null, "rule": null});
        row
    })
    .collect();
    let output = fixture("Ana worked.", json!({"assertions": rows}));
    for (index, kept) in [true, true, true, false].into_iter().enumerate() {
        assert_eq!(
            time_of(&output, index).value().is_some(),
            kept,
            "fact {index}"
        );
    }
    assert_time_degraded(
        &output,
        3,
        AdmissionDiagnosticKind::TimeActualAfterCreatedAt,
        "facts[3].time.value",
    );
}

#[test]
fn duration_ranges_are_preserved_without_asserting_an_exact_elapsed_amount() {
    let text = "Ana worked for 2–4 days.";
    let mut row = fact(text);
    row["time"] = json!({"value": "2025-05-01/2025-05-03", "precision": "day", "anchor": null, "quote": null, "rule": null});
    row["circumstances"] = json!([{
        "kind": "duration", "quote": "2–4 days",
        "quantity": {"value": "2", "high": "4", "unit": "days", "bound": "range", "property": null, "duration": null}
    }]);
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
    row["circumstances"] = json!([{
        "kind": "measurement", "quote": quote,
        "quantity": {"value": "-8.5", "high": null, "unit": "°C", "bound": "approx", "property": "exhaust temperature", "duration": null}
    }]);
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
    assert_eq!(parts.bound, brain_core::nodes::QuantityBound::Approximate);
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
    let CandidateOutcome::Rejected(refusal) = &output.as_slice()[index].outcome else {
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
    assert_eq!(
        time.explanation().map(|explanation| explanation.precision),
        Some("unknown")
    );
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
            text: "Acme Corp agreed to renew the contract; Neria Chen signed it on March 3.",
            quote: "Neria Chen signed it on March 3",
            roles: json!([{"role": "subject", "quote": "Neria Chen", "description": null}, {"role": "object", "quote": "it", "description": null}]),
            time: json!({"value": "--03-03", "precision": "day", "anchor": "signing date", "quote": "March 3", "rule": null}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // Clinical: a weekday-relative start with no reference date to resolve it.
        Case {
            text: "Patient reports chest pain since Tuesday.",
            quote: "Patient reports chest pain since Tuesday",
            roles: json!([{"role": "subject", "quote": "Patient", "description": null}, {"role": "object", "quote": "chest pain", "description": null}]),
            time: json!({"value": "Tuesday/..", "precision": "day", "anchor": "since Tuesday", "quote": "since Tuesday", "rule": null}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // System log: a malformed timestamp on an error line.
        Case {
            text: "2026-13-45T25:61Z ERROR disk sda1 full on host db-7",
            quote: "2026-13-45T25:61Z ERROR disk sda1 full on host db-7",
            roles: json!([{"role": "subject", "quote": "disk sda1", "description": null}, {"role": "location", "quote": "host db-7", "description": null}]),
            time: json!({"value": "2026-13-45T25:61Z", "precision": "minute", "anchor": null, "quote": "2026-13-45T25:61Z", "rule": null}),
            path: "facts[0].time.value",
            kind: AdmissionDiagnosticKind::TimeInvalidEdtf,
        },
        // Ticket: no value and a precision that claims one.
        Case {
            text: "Lee closed ticket T-12 sometime.",
            quote: "Lee closed ticket T-12",
            roles: json!([{"role": "subject", "quote": "Lee", "description": null}, {"role": "object", "quote": "ticket T-12", "description": null}]),
            time: json!({"value": null, "precision": "day", "anchor": "unstated", "quote": "sometime", "rule": null}),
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
            time.explanation()
                .and_then(|explanation| explanation.anchor),
            case.time["anchor"].as_str()
        );
        assert_eq!(cited_fields(&output, 0, case.text), quotes, "{}", case.text);
    }
}

#[test]
fn a_yearless_date_without_a_said_at_takes_its_year_from_the_ingestion_time() {
    // No said-at: the reference is the recorded ingestion time, 2026-12-16.
    let text = "Acme Corp agreed to renew the contract; Neria Chen signed it on March 3.";
    let row = timed_fact(
        "Neria Chen signed it on March 3",
        json!([{"role": "subject", "quote": "Neria Chen", "description": null}, {"role": "object", "quote": "it", "description": null}]),
        json!({"value": "XXXX-03-03", "precision": "day", "anchor": "signing date", "quote": "March 3", "rule": null}),
        "actual",
    );
    let output = fixture_at(text, json!({"assertions": [row]}), Box::default(), None);
    let time = time_of(&output, 0);
    assert_eq!(time.value(), Some("2026-03-03?"));
    assert_eq!(time.precision(), TimePrecision::Day);
    assert_eq!(time.text(), Some("March 3"));
    assert_eq!(
        time.explanation().unwrap().reference,
        Some(ReferenceBasis::IngestedAt)
    );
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
        )]
    );
    assert_eq!(cited_fields(&output, 0, text), ["Neria Chen", "it"]);
}

#[test]
fn a_yearless_date_takes_its_year_from_the_reference_time_on_the_modality_side() {
    // Reference: 2025-06-12T09:40Z.
    for (text, quote, value, modality, expected) in [
        (
            "Neria Chen signed the lease on March 3.",
            "Neria Chen signed the lease on March 3",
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
            json!({"value": value, "precision": "day", "anchor": "year unstated", "quote": null, "rule": null}),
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
fn a_day_named_by_its_weekday_is_dated_from_the_reference_on_the_modality_side() {
    // Reference: Thursday 2025-06-12T09:40Z. The reference day is never the named day.
    for (text, quote, weekday, modality, expected) in [
        (
            "The pump was serviced on Thursday.",
            "The pump was serviced on Thursday",
            "XXXX-WXX-4",
            "actual",
            "2025-06-05",
        ),
        (
            "Dr. Rao saw the patient on Monday.",
            "Dr. Rao saw the patient on Monday",
            "XXXX-WXX-1",
            "actual",
            "2025-06-09",
        ),
        (
            "The truck is booked for Monday.",
            "The truck is booked for Monday",
            "XXXX-WXX-1",
            "scheduled",
            "2025-06-16",
        ),
    ] {
        let row = timed_fact(
            quote,
            json!([]),
            json!({"value": weekday, "precision": "day", "anchor": "weekday", "quote": null, "rule": null}),
            modality,
        );
        let output = fixture(text, json!({"assertions": [row]}));
        let time = time_of(&output, 0);
        assert_eq!(time.value(), Some(expected), "{text}");
        assert!(matches!(
            time.resolve(|_| None).start(),
            brain_core::nodes::AssertionTimeBound::Known(_)
        ));
        assert!(output.diagnostics().is_empty(), "{text}");
    }
}

#[test]
fn a_weekday_with_a_clock_or_qualifier_is_dated_from_the_reference_like_a_yearless_date() {
    // Reference: Thursday 2025-06-12T09:40Z. The clock and qualifier stay on the dated day.
    for (text, quote, weekday, modality, expected) in [
        (
            "The pump was serviced on Monday at 10:00.",
            "The pump was serviced on Monday at 10:00",
            "XXXX-WXX-1T10:00",
            "actual",
            "2025-06-09T10:00",
        ),
        (
            "The patient fell on Tuesday, I think.",
            "The patient fell on Tuesday",
            "XXXX-WXX-2?",
            "actual",
            "2025-06-10?",
        ),
        (
            "The truck is booked for Monday at 07:30.",
            "The truck is booked for Monday at 07:30",
            "XXXX-WXX-1T07:30",
            "scheduled",
            "2025-06-16T07:30",
        ),
    ] {
        let row = timed_fact(
            quote,
            json!([]),
            json!({"value": weekday, "precision": "day", "anchor": "weekday", "quote": null, "rule": null}),
            modality,
        );
        let output = fixture(text, json!({"assertions": [row]}));
        assert_eq!(time_of(&output, 0).value(), Some(expected), "{text}");
        assert!(output.diagnostics().is_empty(), "{text}");
    }
}

#[test]
fn a_day_of_the_month_without_its_month_is_stored_unplaced_and_unbounded() {
    // Reference: Thursday 2025-06-12. Lease "rent was paid on the 15th" names some month's
    // 15th; it is kept as written and never bounded.
    let text = "Rent was paid on the 15th.";
    let row = timed_fact(
        text.trim_end_matches('.'),
        json!([]),
        json!({"value": "XXXX-XX-15", "precision": "day", "anchor": "day of month", "quote": null, "rule": null}),
        "actual",
    );
    let output = fixture(text, json!({"assertions": [row]}));
    let time = time_of(&output, 0);
    assert_eq!(time.value(), Some("XXXX-XX-15"));
    assert_eq!(
        time.resolve(|_| None).start(),
        brain_core::nodes::AssertionTimeBound::Unresolved
    );
    assert!(output.diagnostics().is_empty());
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
fn a_required_slot_cannot_lose_its_only_filler() {
    let text = "Ana arrived.";
    for (field, label_field, label, name, slot) in [
        ("roles", "role", "origin", "origin", StructuralSlot::Origin),
        (
            "circumstances",
            "kind",
            "location",
            "location",
            StructuralSlot::Location,
        ),
    ] {
        let mut row = fact(text);
        let mut filler = json!({(label_field): label, "quote": "elsewhere"});
        if field == "roles" {
            // A quoted role states its description, as words or null.
            filler["description"] = Value::Null;
        }
        row[field] = json!([filler]);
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
        {"role": "object", "quote": quote, "description": null}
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
    row["roles"] = json!([{"role": "subject", "quote": "Ana  Lee", "description": null}]);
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
    let mut win = fact("I won my first table game tournament last week");
    win["id"] = json!("win");
    let mut excite = fact("quite a finish");
    excite["links"] = json!([{"relation": "reason", "target": "win"}]);
    assert_eq!(
        nested_flags(
            "I won my first table game tournament last week - quite a finish!",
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
        parent["roles"] = json!([{"role": "content", "quote": "a stoppage", "description": null}]);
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
    row["roles"] = json!([{"role": "subject", "quote": "Élan Rao", "description": null}]);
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
        row["roles"] = json!([{"role": "subject", "quote": "Élan Rao", "description": null}]);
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

#[test]
fn compose_keeps_contrast_questions_on_subjects_the_memory_does_not_mention() {
    let text = "Ana arrived in Paris.";
    let composed = fixture(
        text,
        json!({
            "assertions": [fact("Ana arrived in Paris.")],
            "questions": [],
            "contrast_questions": [
                "How tall is Mount Kenya?",
                "Not a question",
                7,
                "How tall is Mount Kenya?",
                "Who painted the Night Watch?",
                "When does the ferry leave?",
                "What is the boiling point of tin?",
                "Who founded Carthage?",
                "How deep is Lake Baikal?"
            ]
        }),
    );
    let contrast: Vec<&str> = composed
        .contrast()
        .as_slice()
        .iter()
        .map(|text| &**text)
        .collect();
    assert_eq!(
        contrast,
        [
            "How tall is Mount Kenya?",
            "Who painted the Night Watch?",
            "When does the ferry leave?"
        ],
        "malformed and repeated contrast questions drop; three are kept"
    );
    assert_eq!(composed.as_slice().len(), 1);
    let without = fixture(text, json!({"assertions": [fact("Ana arrived in Paris.")]}));
    assert!(without.contrast().is_empty());
}

fn predication(quote: &str, base_form: &str, roles: &[(&str, &str)]) -> Value {
    let mut row = fact(quote);
    row["predicate"] = json!({"base_form": base_form, "definition": base_form, "symmetric": false});
    row["roles"] = roles
        .iter()
        .map(|(role, quote)| json!({"role": role, "quote": quote, "description": null}))
        .collect();
    row
}

/// The facts decode keeps as standing: decoded and either a clause or a
/// noun-phrase association whose arguments compose evidence already names.
fn decoded_count(output: &ComposedAssertions) -> usize {
    output
        .as_slice()
        .iter()
        .filter(|row| {
            matches!(&row.outcome, CandidateOutcome::Decoded(candidate) if candidate
                .noun_phrase()
                .is_none_or(|arguments| arguments.joins_named_referents(|_| false)))
        })
        .count()
}

/// A noun-phrase internal fact decode could not confirm stays decoded and
/// carries its arguments for admission, which refuses it unless the space
/// knows the unnamed sides.
fn assert_noun_phrase_deferred(output: &ComposedAssertions, index: usize) {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!("{:?}", output.as_slice()[index]);
    };
    let arguments = candidate.noun_phrase().expect("noun-phrase internal");
    assert!(!arguments.joins_named_referents(|_| false), "{candidate:?}");
}

/// The sense and property decode kept for the fact at `index`.
fn sense(output: &ComposedAssertions, index: usize) -> (String, String, bool, bool) {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!("{:?}", output.as_slice()[index]);
    };
    let predicate = candidate.parts().predicate.as_ref().expect("predicate");
    (
        predicate.sense.base_form().to_owned(),
        predicate.sense.definition().to_owned(),
        predicate.sense.is_association() && predicate.citation.is_none(),
        candidate.parts().property.is_some(),
    )
}

#[test]
fn a_noun_phrase_relation_never_asserts_a_relation_the_text_does_not_state() {
    // Chat, flight log, legal filing and German plant notice: the composer named an
    // ownership, operation or tenancy and a property the possessive or compound never states.
    for (text, clause, argument, part, named) in [
        (
            "Leah's bakery in Denver is called Rise and Crumb.",
            "Leah's bakery in Denver is called Rise and Crumb",
            "Leah's bakery in Denver",
            ("Leah's bakery", "Leah", "bakery"),
            ["Leah", "Denver"],
        ),
        (
            "Acme flight 12 landed in Oslo.",
            "Acme flight 12 landed in Oslo",
            "Acme flight 12",
            ("Acme flight 12", "Acme", "flight 12"),
            ["Acme", "flight 12"],
        ),
        (
            "The Northwind Holdings Vega lease expired.",
            "The Northwind Holdings Vega lease expired",
            "The Northwind Holdings Vega lease",
            (
                "Northwind Holdings Vega lease",
                "Northwind Holdings",
                "Vega lease",
            ),
            ["Northwind Holdings", "Vega lease"],
        ),
        (
            "Das Siemens-Werk Erlangen schließt im Mai.",
            "Das Siemens-Werk Erlangen schließt im Mai",
            "Das Siemens-Werk Erlangen",
            ("Siemens-Werk Erlangen", "Siemens", "Erlangen"),
            ["Siemens", "Erlangen"],
        ),
    ] {
        let (part, holder, held) = part;
        let mut owns = predication(part, "own", &[("subject", holder), ("object", held)]);
        owns["property"] = json!({"name": "business owned", "values": "many", "known": null});
        if held == "bakery" {
            // The composer names the bakery by its proper name, as a role it identified.
            owns["roles"][1]["name"] = json!("Rise and Crumb");
            owns["roles"][1]["kind"] = json!("");
        }
        let output = fixture_named(
            text,
            json!({"assertions": [
                predication(clause, "change", &[("subject", argument)]),
                owns,
            ]}),
            &named,
        );
        assert_eq!(decoded_count(&output), 2, "{text}");
        let (base_form, definition, association, property) = sense(&output, 1);
        assert!(association, "{text}: {base_form} ({definition})");
        assert!(!property, "{text}: a possessive states no property value");
        assert_eq!(
            sense(&output, 0).0,
            "change",
            "{text}: the clause keeps its sense"
        );
    }
}

#[test]
fn a_relational_noun_states_the_relation_between_two_referents() {
    // Personal chat, company news and a ticket: "friend", "CEO" and "reviewer" are wording
    // outside the referents, so the text states the relation and its sense stands.
    for (text, clause, argument, part, holder, held, noun) in [
        (
            "She works there with her friend Tom.",
            "She works there with her friend Tom",
            "her friend Tom",
            "her friend Tom",
            "her",
            "Tom",
            "friend",
        ),
        (
            "Acme's CEO Dana Ruiz resigned.",
            "Acme's CEO Dana Ruiz resigned",
            "Acme's CEO Dana Ruiz",
            "Acme's CEO Dana Ruiz",
            "Acme",
            "Dana Ruiz",
            "CEO",
        ),
        (
            "PR 42 waits on its reviewer Priya.",
            "PR 42 waits on its reviewer Priya",
            "its reviewer Priya",
            "its reviewer Priya",
            "its",
            "Priya",
            "reviewer",
        ),
    ] {
        let output = fixture(
            text,
            json!({"assertions": [
                predication(clause, "work", &[("participant", argument)]),
                predication(part, noun, &[("subject", holder), ("object", held)]),
            ]}),
        );
        assert_eq!(decoded_count(&output), 2, "{text}");
        let (base_form, _, association, _) = sense(&output, 1);
        assert_eq!(base_form, noun, "{text}");
        assert!(!association, "{text}");
    }
}

/// A clause over `argument` plus a noun-phrase internal fact `part` joining `holder` and `held`.
fn inner_relation(
    text: &str,
    clause: &str,
    argument: &str,
    (part, holder, held): (&str, &str, &str),
    named: &[&str],
) -> ComposedAssertions {
    fixture_named(
        text,
        json!({"assertions": [
            predication(clause, "change", &[("subject", argument)]),
            predication(part, "relate", &[("subject", holder), ("object", held)]),
        ]}),
        named,
    )
}

#[test]
fn chat_possessive_with_a_pronoun_side_or_a_restated_phrase_is_left_for_admission() {
    let text = "Our team standup is at 9:30, not 9:00.";
    let subject = ("subject", "Our team standup");
    let output = fixture_named(
        text,
        json!({"assertions": [
            predication("Our team standup is at 9:30", "be", &[subject, ("object", "9:30")]),
            predication("not 9:00", "be", &[subject, ("object", "9:00")]),
            predication("Our team standup", "have", &[("subject", "Our team"), ("object", "Our team standup")]),
            predication("Our team", "belong to", &[("subject", "Our"), ("object", "Our team")]),
        ]}),
        &["team standup"],
    );
    assert_eq!(decoded_count(&output), 2);
    for row in &output.as_slice()[..2] {
        assert!(matches!(row.outcome, CandidateOutcome::Decoded(_)));
    }
    for index in [2, 3] {
        assert_noun_phrase_deferred(&output, index);
    }
}

#[test]
fn a_noun_phrase_relation_between_two_named_referents_stays_a_fact() {
    let cases = [
        (
            "Acme flight 12 landed in Oslo.",
            "Acme flight 12 landed in Oslo",
            "Acme flight 12",
            ("Acme flight 12", "Acme", "flight 12"),
            ["Acme", "flight 12"],
        ),
        (
            "Leah's bakery Rise and Crumb opened today.",
            "Leah's bakery Rise and Crumb opened",
            "Leah's bakery Rise and Crumb",
            ("Leah's bakery Rise and Crumb", "Leah", "Rise and Crumb"),
            ["Leah", "Rise and Crumb"],
        ),
        (
            "Das Siemens-Werk Erlangen schließt im Mai.",
            "Das Siemens-Werk Erlangen schließt im Mai",
            "Das Siemens-Werk Erlangen",
            ("Siemens-Werk Erlangen", "Siemens", "Erlangen"),
            ["Siemens", "Erlangen"],
        ),
    ];
    for (text, clause, argument, part, named) in cases {
        let output = inner_relation(text, clause, argument, part, &named);
        assert_eq!(decoded_count(&output), 2, "{text}");
    }
}

#[test]
fn a_noun_phrase_relation_with_a_generic_or_measured_side_is_left_for_admission() {
    let cases = [
        (
            "The checkout service's p99 latency rose to 900 ms.",
            "The checkout service's p99 latency rose to 900 ms",
            "The checkout service's p99 latency",
            (
                "checkout service's p99 latency",
                "checkout service",
                "p99 latency",
            ),
            &["checkout service"][..],
        ),
        (
            "The patient's left knee is swollen.",
            "The patient's left knee is swollen",
            "The patient's left knee",
            ("patient's left knee", "patient", "left knee"),
            &[][..],
        ),
        (
            "Der Server-Lüfter fiel um 03:14 aus.",
            "Der Server-Lüfter fiel um 03:14 aus",
            "Der Server-Lüfter",
            ("Server-Lüfter", "Server", "Lüfter"),
            &[][..],
        ),
        (
            "Acme flight 12 landed in Oslo.",
            "Acme flight 12 landed in Oslo",
            "Acme flight 12",
            ("Acme flight 12", "Acme flight 12", "flight 12"),
            &["Acme", "flight 12"][..],
        ),
    ];
    for (text, clause, argument, part, named) in cases {
        let output = inner_relation(text, clause, argument, part, named);
        assert_eq!(decoded_count(&output), 1, "{text}");
        assert_noun_phrase_deferred(&output, 1);
    }
}

#[test]
fn possession_the_text_states_with_its_own_predicate_stays_a_fact() {
    let stated = fixture(
        "Our team owns the standup.",
        json!({"assertions": [
            predication("Our team owns the standup", "own", &[("subject", "Our team"), ("object", "the standup")]),
        ]}),
    );
    assert_eq!(decoded_count(&stated), 1);
    let relative = fixture(
        "The standup our team owns moved to 9:30.",
        json!({"assertions": [
            predication("The standup our team owns moved to 9:30", "move", &[("subject", "The standup our team owns"), ("object", "9:30")]),
            predication("standup our team owns", "own", &[("subject", "our team"), ("object", "standup")]),
        ]}),
    );
    assert_eq!(decoded_count(&relative), 2);
    let japanese = fixture(
        "昨日買った本は面白い。",
        json!({"assertions": [
            predication("昨日買った本は面白い", "面白い", &[("subject", "昨日買った本")]),
            predication("昨日買った本", "買う", &[("object", "本")]),
        ]}),
    );
    assert_eq!(decoded_count(&japanese), 2);
}

#[test]
fn a_verbless_fact_that_is_no_other_facts_argument_stays_a_fact() {
    let output = fixture(
        "Standup: 9:30.",
        json!({"assertions": [
            predication("Standup: 9:30", "be scheduled", &[("subject", "Standup"), ("object", "9:30")]),
        ]}),
    );
    assert_eq!(decoded_count(&output), 1);
}

#[test]
fn a_stated_property_is_decoded_with_its_normalized_name_and_cardinality() {
    let mut reading = fact("Ana arrived");
    reading["property"] = json!({"name": " Arrival  Gate ", "values": "one", "known": null});
    let mut hobby = fact("Lee departed");
    hobby["property"] = json!({"name": "hobby", "values": "many", "known": null});
    let mut blank = fact("Kim waited");
    blank["property"] = json!({"name": "  ", "values": "one", "known": null});
    let output = fixture(
        "Ana arrived. Lee departed. Kim waited.",
        json!({"assertions": [reading, hobby, blank]}),
    );
    assert_eq!(rejections(&output), []);
    let properties: Vec<_> = output
        .as_slice()
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => candidate
                .parts()
                .property
                .as_ref()
                .map(|property| (property.name().to_owned(), property.values())),
            CandidateOutcome::Rejected(refusal) => panic!("{refusal}"),
        })
        .collect();
    assert_eq!(
        properties,
        [
            Some(("arrival gate".to_owned(), PropertyValues::One)),
            Some(("hobby".to_owned(), PropertyValues::Many)),
            None,
        ]
    );
}

#[test]
fn a_fact_without_its_property_field_is_refused_at_that_field() {
    let mut row = fact("Ana arrived");
    row.as_object_mut().unwrap().remove("property");
    let output = fixture("Ana arrived.", json!({"assertions": [row]}));
    assert_eq!(rejections(&output), [ComposeReason::InvalidSchema]);
}

const INGESTED_WEDNESDAY_2026_12_16: u64 = 1_797_415_200_000_000_000;
const SAID_THURSDAY_2026_04_02: i128 = 1_775_120_400_000_000_000;

/// One fact per domain whose time is relative or partial: (quote, modality, model value, precision).
fn relative_facts(values: [&str; 4]) -> Vec<(String, Value)> {
    [
        ("I paid the rent last month", "actual", "last month", "month"),
        ("Deploy the billing fix next Monday", "scheduled", "next Monday", "day"),
        ("The valve has been stuck since Tuesday", "actual", "since Tuesday", "day"),
        ("She started amlodipine last month", "actual", "last month", "month"),
    ]
    .into_iter()
    .zip(values)
    .map(|((quote, modality, phrase, precision), value)| {
        let mut row = fact(quote);
        row["modality"] = json!(modality);
        row["time"] = json!({"value": value, "precision": precision, "anchor": "relative to the reference time", "quote": phrase, "rule": null});
        (quote.to_owned(), row)
    })
    .collect()
}

fn decoded_times(output: &ComposedAssertions) -> Vec<brain_core::nodes::AssertionTime> {
    output
        .as_slice()
        .iter()
        .map(|row| {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                panic!("{:?}", row.outcome)
            };
            let CandidateSlot::Time(time) = candidate.parts().circumstances[0].value() else {
                panic!()
            };
            time.value().clone()
        })
        .collect()
}

fn compose_relative(
    values: [&str; 4],
    created_at: Option<CreatedAt>,
) -> (Vec<brain_core::nodes::AssertionTime>, ComposedAssertions) {
    let facts = relative_facts(values);
    let text = facts
        .iter()
        .map(|(quote, _)| format!("{quote}."))
        .collect::<Vec<_>>()
        .join(" ");
    let rows: Vec<_> = facts.into_iter().map(|(_, row)| row).collect();
    let output = compose_with_origin(
        &text,
        json!({"assertions": rows}),
        Box::default(),
        created_at,
        INGESTED_WEDNESDAY_2026_12_16,
        &[],
    );
    (decoded_times(&output), output)
}

#[test]
fn relative_times_without_a_said_at_resolve_against_the_ingestion_time() {
    let (times, _) = compose_relative(["2026-11", "2026-12-21", "2026-12-15/..", "2026-11"], None);
    let expected = [
        ("2026-11", TimePrecision::Month),
        ("2026-12-21", TimePrecision::Day),
        ("2026-12-15/..", TimePrecision::Day),
        ("2026-11", TimePrecision::Month),
    ];
    for (time, (value, precision)) in times.iter().zip(expected) {
        assert_eq!(time.value(), Some(value));
        assert_eq!(time.precision(), precision);
        assert_eq!(time.zone(), &Zone::Offset(ZoneOffset::UTC));
        assert_eq!(
            time.explanation().unwrap().reference,
            Some(ReferenceBasis::IngestedAt)
        );
    }
}

#[test]
fn relative_times_with_a_said_at_resolve_against_the_said_at() {
    let said_at = CreatedAt::new(
        TimePoint::Instant(SAID_THURSDAY_2026_04_02),
        TimePrecision::Minute,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap();
    let (times, _) = compose_relative(
        ["2026-03", "2026-04-06", "2026-03-31/..", "2026-03"],
        Some(said_at),
    );
    assert_eq!(times.len(), 4);
    for time in &times {
        assert_eq!(
            time.explanation().unwrap().reference,
            Some(ReferenceBasis::SaidAt)
        );
    }
}

#[test]
fn an_actual_fact_after_the_ingestion_time_degrades_its_time_without_a_said_at() {
    let rows: Vec<_> = relative_facts(["2026-11", "2026-12-21", "2026-12-15/..", "2026-11"])
        .into_iter()
        .map(|(quote, mut row)| {
            row["modality"] = json!("actual");
            (quote, row)
        })
        .collect();
    let text = rows
        .iter()
        .map(|(quote, _)| format!("{quote}."))
        .collect::<Vec<_>>()
        .join(" ");
    let output = compose_with_origin(
        &text,
        json!({"assertions": rows.into_iter().map(|(_, row)| row).collect::<Vec<_>>()}),
        Box::default(),
        None,
        INGESTED_WEDNESDAY_2026_12_16,
        &[],
    );
    assert!(rejections(&output).is_empty());
    assert_time_degraded(
        &output,
        1,
        AdmissionDiagnosticKind::TimeActualAfterCreatedAt,
        "facts[1].time.value",
    );
}

#[test]
fn recomposing_with_the_recorded_ingestion_time_yields_identical_times() {
    let values = ["2026-11", "2026-12-21", "2026-12-15/..", "2026-11"];
    let (first, _) = compose_relative(values, None);
    let (replayed, _) = compose_relative(values, None);
    assert_eq!(first, replayed);
}

#[test]
fn a_noun_phrase_relation_between_listed_or_role_named_referents_stays_a_fact() {
    // Detector-silent names the composer listed, in a flight log and a German plant notice.
    for (text, clause, argument, part, names) in [
        (
            "Acme flight 12 landed in Oslo.",
            "Acme flight 12 landed in Oslo",
            "Acme flight 12",
            ("Acme flight 12", "Acme", "flight 12"),
            json!([{"name": "Acme", "kind": "organization"}, {"name": "flight 12", "kind": "thing"}]),
        ),
        (
            "Das Siemens-Werk Erlangen schließt im Mai.",
            "Das Siemens-Werk Erlangen schließt im Mai",
            "Das Siemens-Werk Erlangen",
            ("Siemens-Werk Erlangen", "Siemens", "Erlangen"),
            json!([{"name": "Siemens", "kind": "organization"}, {"name": "Erlangen", "kind": "place"}]),
        ),
    ] {
        let (part, holder, held) = part;
        let output = fixture(
            text,
            json!({"assertions": [
                predication(clause, "change", &[("subject", argument)]),
                predication(part, "relate", &[("subject", holder), ("object", held)]),
            ], "names": names}),
        );
        assert_eq!(decoded_count(&output), 2, "{text}");
    }
    // A bakery chat: both sides of the possessive are roles the composer named.
    let text = "Leah's bakery Rise and Crumb opened today.";
    let mut owns = predication(
        "Leah's bakery Rise and Crumb",
        "own",
        &[("subject", "Leah"), ("object", "bakery Rise and Crumb")],
    );
    owns["roles"] = json!([
        {"role": "subject", "quote": "Leah", "description": null, "name": "Leah", "kind": ""},
        {"role": "object", "quote": "bakery Rise and Crumb", "description": null, "name": "Rise and Crumb", "kind": ""},
    ]);
    let output = fixture(
        text,
        json!({"assertions": [
            predication("Leah's bakery Rise and Crumb opened", "open", &[("subject", "Leah's bakery Rise and Crumb")]),
            owns,
        ]}),
    );
    assert_eq!(decoded_count(&output), 2);
}

fn decoded(output: &ComposedAssertions, index: usize) -> &AssertionCandidate {
    match &output.as_slice()[index].outcome {
        CandidateOutcome::Decoded(candidate) => candidate,
        CandidateOutcome::Rejected(refusal) => panic!("fact {index} refused: {refusal:?}"),
    }
}

fn diagnostics(output: &ComposedAssertions) -> Vec<(u32, AdmissionDiagnosticKind, String)> {
    output
        .diagnostics()
        .iter()
        .map(|row| (row.ordinal, row.kind, row.path.unwrap().to_string()))
        .collect()
}

#[test]
fn an_uncited_participant_the_memory_never_names_is_left_out_and_receipted() {
    for (text, quote, placeholder, kept) in [
        (
            "Blood pressure 150/95.",
            "Blood pressure 150/95",
            "Patient (inferred)",
            "150/95",
        ),
        (
            "Rolled back to v3.8.1 at 10:05.",
            "Rolled back to v3.8.1",
            "unspecified initiator",
            "v3.8.1",
        ),
        (
            "Rent is due on the first of each month.",
            "Rent is due on the first of each month",
            "unknown tenant",
            "Rent",
        ),
    ] {
        let mut row = fact(quote);
        row["roles"] = json!([
            {"role": "subject", "value": placeholder},
            {"role": "object", "quote": kept, "description": null},
        ]);
        let output = fixture(text, json!({"assertions": [row]}));
        let candidate = decoded(&output, 0);
        let roles: Vec<_> = candidate
            .parts()
            .roles
            .iter()
            .map(|role| (role.slot(), role.value().citation()))
            .collect();
        let start = text.find(kept).unwrap() as u32;
        assert_eq!(
            roles,
            [(
                StructuralSlot::Object,
                Some(CitationRef::Text(
                    Span::new(start, start + kept.len() as u32).unwrap()
                ))
            )],
            "{text}: the placeholder is never the subject"
        );
        assert_eq!(
            diagnostics(&output),
            [(
                1,
                AdmissionDiagnosticKind::UngroundedValue,
                "facts[0].roles[0].value".to_owned()
            )],
            "{text}"
        );
    }
}

#[test]
fn an_uncited_participant_the_memory_names_is_cited_at_the_memory_words() {
    for (text, quote, value, cited) in [
        (
            "Patient reports chest pain. Started amlodipine 5 mg once daily.",
            "Started amlodipine 5 mg once daily",
            "patient",
            "Patient",
        ),
        (
            "The tenant signed the lease. Paid the deposit on Monday.",
            "Paid the deposit on Monday",
            "Tenant",
            "tenant",
        ),
        (
            "payments-api restarted at 10:04. Recovered by 10:05.",
            "Recovered by 10:05",
            "payments-api",
            "payments-api",
        ),
    ] {
        let mut row = fact(quote);
        row["roles"] = json!([{"role": "subject", "value": value}]);
        let output = fixture(text, json!({"assertions": [row]}));
        let candidate = decoded(&output, 0);
        let start = text.find(cited).unwrap() as u32;
        let [CandidateRole::Slot {
            slot: StructuralSlot::Subject,
            value:
                CandidateSlot::Literal {
                    text: surface,
                    citation,
                },
        }] = candidate.parts().roles.as_slice()
        else {
            panic!("{text}: one cited subject: {:?}", candidate.parts().roles);
        };
        assert_eq!(&**surface, cited);
        assert_eq!(
            *citation,
            CandidateCitation::Quote(CitationRef::Text(
                Span::new(start, start + cited.len() as u32).unwrap()
            ))
        );
        assert!(diagnostics(&output).is_empty(), "{text}");
    }
}

#[test]
fn a_source_agent_or_the_resolution_of_a_quoted_role_stays_an_uncited_participant() {
    let text = "Arrived late. My first tournament went well.";
    let mut creator = fact("Arrived late");
    creator["roles"] = json!([{"role": "subject", "value": "Ana"}]);
    let mut resolved = fact("My first tournament went well");
    resolved["roles"] = json!([
        {"role": "subject", "quote": "My first tournament", "description": null},
        {"role": "subject", "value": "Ana's first tournament"},
    ]);
    let output = fixture(text, json!({"assertions": [creator, resolved]}));
    let uncited = |index| {
        decoded(&output, index)
            .parts()
            .roles
            .iter()
            .filter_map(|role| match role.value() {
                CandidateSlot::Literal {
                    text,
                    citation: CandidateCitation::Inferred,
                } => Some(text.to_string()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(uncited(0), ["Ana"]);
    assert_eq!(uncited(1), ["Ana's first tournament"]);
    assert!(diagnostics(&output).is_empty());
}

#[test]
fn a_fact_with_no_relay_and_no_named_speaker_is_attributed_to_the_creator() {
    let text = "The gate is open.";
    let mut rows = Vec::new();
    for who in [
        json!(null),
        json!("unknown creator"),
        json!("the night guard"),
    ] {
        let mut row = fact("The gate is open");
        row["source"] = json!({"who": who, "relayed_by": null});
        row["basis"] = json!("inferred");
        rows.push(row);
    }
    let mut reported = fact("The gate is open");
    reported["source"] = json!({"who": "the night guard", "relayed_by": "Ana"});
    let mut relayed_unknown = fact("The gate is open");
    relayed_unknown["source"] = json!({"who": null, "relayed_by": "Ana"});
    rows.extend([reported, relayed_unknown]);
    let output = fixture(text, json!({"assertions": rows}));
    for index in 0..3 {
        assert_eq!(
            decoded(&output, index).parts().attribution,
            [CandidateAttribution {
                agent: CandidateAttributionAgent::Source(CandidateSourceRole::Creator),
                span: None,
                basis: AttributionBasis::Inferred,
            }],
            "fact {index}: the creator states it"
        );
    }
    let chain: Vec<_> = decoded(&output, 3)
        .parts()
        .attribution
        .iter()
        .map(|step| (step.agent.clone(), step.basis))
        .collect();
    assert_eq!(
        chain,
        [
            (
                CandidateAttributionAgent::Literal("the night guard".into()),
                AttributionBasis::Stated
            ),
            (
                CandidateAttributionAgent::Source(CandidateSourceRole::Creator),
                AttributionBasis::Reported
            ),
        ]
    );
    assert_refusal(
        &output,
        4,
        ComposeReason::InvalidSource,
        "facts[4].source.who",
    );
}

fn polarity_of(output: &ComposedAssertions, index: usize) -> brain_core::nodes::Polarity {
    decoded(output, index).parts().polarity
}

/// The value a memory gives in place of another — a departure point and the
/// one it is not, a dose and the dose it replaces, an option and the one passed
/// over — keeps the replaced value as a denied fact even when the composer
/// marked it affirmed, and receipts the repair at that fact's polarity.
#[test]
fn a_value_another_fact_corrects_or_replaces_is_kept_denied() {
    for (text, held, replaced, relation) in [
        (
            "The ferry leaves from pier 4, not pier 2.",
            "The ferry leaves from pier 4",
            "not pier 2",
            "corrects",
        ),
        (
            "Give the patient 5 ml instead of 10 ml.",
            "Give the patient 5 ml",
            "instead of 10 ml",
            "instead_of",
        ),
        (
            "We chose the oak floor over the tile.",
            "We chose the oak floor",
            "over the tile",
            "instead_of",
        ),
    ] {
        let mut holds = fact(held);
        holds["links"] = json!([{"relation": relation, "target": "replaced"}]);
        let mut ruled_out = fact(replaced);
        ruled_out["id"] = json!("replaced");
        let output = fixture(text, json!({"assertions": [holds, ruled_out]}));
        assert_eq!(
            polarity_of(&output, 0),
            brain_core::nodes::Polarity::Positive,
            "{text}"
        );
        assert_eq!(
            polarity_of(&output, 1),
            brain_core::nodes::Polarity::Negative,
            "{text}"
        );
        assert_eq!(
            diagnostics(&output),
            [(
                2,
                AdmissionDiagnosticKind::ReplacedValueDenied,
                "facts[1].polarity".to_owned()
            )],
            "{text}"
        );
    }
}

/// One update that words its holder and property differently from the cell
/// the space already records.
struct Update {
    text: &'static str,
    subject: &'static str,
    name: Option<&'static str>,
    value: &'static str,
    property: &'static str,
    holder: &'static str,
    known: &'static str,
}

const UPDATES: [Update; 3] = [
    Update {
        text: "Our team standup is at 9:30, not 9:00.",
        subject: "Our team standup",
        name: Some("team standup"),
        value: "9:30",
        property: "scheduled time",
        holder: "team standup",
        known: "start time",
    },
    Update {
        text: "Acme Corp later reduced the renewal to $45,000 per year.",
        subject: "the renewal",
        name: None,
        value: "$45,000 per year",
        property: "renewal price",
        holder: "contract",
        known: "annual price",
    },
    Update {
        text: "The landlord agreed to accept 30 days notice from this tenant.",
        subject: "this tenant",
        name: Some("tenant"),
        value: "30 days",
        property: "agreed notice period",
        holder: "tenant",
        known: "notice period",
    },
];

fn stated_value(update: &Update, known: Value) -> Value {
    let mut row = fact(update.text.trim_end_matches('.'));
    let subject = match update.name {
        Some(name) => {
            json!({"role": "subject", "quote": update.subject, "description": null, "name": name, "kind": ""})
        }
        None => json!({"role": "subject", "quote": update.subject, "description": null}),
    };
    row["roles"] = json!([subject, {"role": "object", "quote": update.value, "description": null}]);
    row["property"] = json!({"name": update.property, "values": "one", "known": known});
    row
}

fn decoded_subject_and_property(output: &ComposedAssertions) -> (Option<String>, String) {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("decoded: {:?}", output.as_slice()[0].outcome)
    };
    let subject = candidate
        .fields()
        .find(|field| field.slot() == StructuralSlot::Subject)
        .and_then(|field| match field.value() {
            CandidateSlot::Entity(entity) => entity.resolved_name().map(str::to_owned),
            _ => None,
        });
    let property = candidate
        .parts()
        .property
        .as_ref()
        .unwrap()
        .name()
        .to_owned();
    (subject, property)
}

#[test]
fn an_update_citing_a_known_property_takes_that_cells_holder_and_property_in_each_domain() {
    for update in &UPDATES {
        let known = brain_core::nodes::KnownProperties::new([
            brain_core::nodes::KnownProperty::new("unrelated holder", "colour", None).unwrap(),
            brain_core::nodes::KnownProperty::new(update.holder, update.known, Some("old"))
                .unwrap(),
        ]);
        let output = compose_knowing(
            update.text,
            json!({"assertions": [stated_value(update, json!("p2"))]}),
            Box::default(),
            None,
            0,
            &[],
            &known,
        );
        assert_eq!(
            decoded_subject_and_property(&output),
            (Some(update.holder.to_owned()), update.known.to_owned()),
            "{}",
            update.text
        );
    }
}

/// A replaced value the composer already denied needs no repair; a denied fact
/// linking to an affirmed one rules nothing out; and links that do not replace
/// their target (an exception, evidence, a part) leave its polarity alone.
#[test]
fn only_an_affirmed_correction_or_replacement_denies_its_target() {
    let text = "The ferry leaves from pier 4, not pier 2.";
    let mut holds = fact("The ferry leaves from pier 4");
    holds["links"] = json!([{"relation": "corrects", "target": "replaced"}]);
    let mut ruled_out = fact("not pier 2");
    ruled_out["id"] = json!("replaced");
    ruled_out["polarity"] = json!("negative");
    let output = fixture(text, json!({"assertions": [holds, ruled_out]}));
    assert_eq!(
        polarity_of(&output, 1),
        brain_core::nodes::Polarity::Negative
    );
    assert!(diagnostics(&output).is_empty());

    let mut denial = fact("not pier 2");
    denial["polarity"] = json!("negative");
    denial["links"] = json!([{"relation": "corrects", "target": "held"}]);
    let mut held = fact("The ferry leaves from pier 4");
    held["id"] = json!("held");
    let output = fixture(text, json!({"assertions": [denial, held]}));
    assert_eq!(
        polarity_of(&output, 1),
        brain_core::nodes::Polarity::Positive
    );
    assert!(diagnostics(&output).is_empty());

    for relation in ["exception_to", "supports", "part_of"] {
        let mut source = fact("The ferry leaves from pier 4");
        source["links"] = json!([{"relation": relation, "target": "other"}]);
        let mut other = fact("not pier 2");
        other["id"] = json!("other");
        let output = fixture(text, json!({"assertions": [source, other]}));
        assert_eq!(
            polarity_of(&output, 1),
            brain_core::nodes::Polarity::Positive,
            "{relation}"
        );
        assert!(diagnostics(&output).is_empty(), "{relation}");
    }
}

#[test]
fn a_fact_citing_no_offered_property_keeps_its_own_holder_and_property() {
    for update in &UPDATES {
        let known =
            brain_core::nodes::KnownProperties::new([brain_core::nodes::KnownProperty::new(
                update.holder,
                update.known,
                None,
            )
            .unwrap()]);
        for cited in [Value::Null, json!("p9"), json!(update.known)] {
            let output = compose_knowing(
                update.text,
                json!({"assertions": [stated_value(update, cited)]}),
                Box::default(),
                None,
                0,
                &[],
                &known,
            );
            assert_eq!(
                decoded_subject_and_property(&output),
                (update.name.map(str::to_owned), update.property.to_owned()),
                "{}",
                update.text
            );
        }
    }
}

/// Friendship, a marriage and a reporting line: the composer marks whether
/// the relation reads the same with its participants swapped, and decode
/// keeps that reading on the sense.
#[test]
fn the_composer_marks_whether_a_relation_reads_the_same_both_ways() {
    for (text, quote, base_form, roles, marked) in [
        (
            "Tom is Leah's friend.",
            "Tom is Leah's friend",
            "friend",
            [("subject", "Tom"), ("object", "Leah")],
            true,
        ),
        (
            "Ana married Kai in May.",
            "Ana married Kai",
            "marry",
            [("subject", "Ana"), ("object", "Kai")],
            true,
        ),
        (
            "Neria reports to David.",
            "Neria reports to David",
            "report to",
            [("subject", "Neria"), ("object", "David")],
            false,
        ),
    ] {
        let mut row = predication(quote, base_form, &roles);
        row["predicate"]["symmetric"] = json!(marked);
        let composed = fixture(text, json!({"assertions": [row]}));
        let CandidateOutcome::Decoded(candidate) = &composed.as_slice()[0].outcome else {
            panic!("{text}: {:?}", composed.as_slice()[0]);
        };
        let sense = &candidate.parts().predicate.as_ref().unwrap().sense;
        assert_eq!(sense.is_symmetric(), marked, "{text}");
    }
}

/// A time a fact states as its value takes its own typed slot, so the fact's
/// time stays when the value holds: ops "Starting Monday the standup moves to
/// 10:00", clinic (German) "Ab Montag öffnet die Praxis um 8 Uhr", legal
/// "the filing deadline moved to March 3" (a yearless date keeps no year).
#[test]
fn a_time_valued_value_is_typed_beside_the_time_it_holds_from() {
    for (text, value_quote, value, precision, time_quote, time_value) in [
        (
            "Starting Monday the standup moves to 10:00.",
            "10:00",
            "T10:00",
            "minute",
            Some("Starting Monday"),
            Some("2025-06-16"),
        ),
        (
            "Ab Montag öffnet die Praxis um 8 Uhr.",
            "8 Uhr",
            "T08:00",
            "hour",
            Some("Ab Montag"),
            Some("2025-06-16"),
        ),
        (
            "The court moved the filing deadline to March 3.",
            "March 3",
            "XXXX-03-03",
            "day",
            None,
            None,
        ),
    ] {
        let mut row = fact(text);
        row["roles"] = json!([{"role": "subject", "value": "Ana"}, {"role": "object", "quote": value_quote, "description": null}]);
        row["time"] = json!({"value": time_value, "precision": if time_value.is_some() { "day" } else { "unknown" },
            "anchor": null, "quote": time_quote, "rule": null});
        row["value_time"] =
            json!({"value": value, "precision": precision, "quote": value_quote, "rule": null});
        if time_value.is_some() {
            row["modality"] = json!("scheduled");
        }
        let output = fixture(text, json!({"assertions": [row]}));
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("{text}: the fact is admitted: {:?}", output.as_slice()[0]);
        };
        let stated: Vec<_> = candidate
            .parts()
            .roles
            .iter()
            .filter_map(|role| match role {
                CandidateRole::Qualifier {
                    label,
                    value: CandidateSlot::Time(time),
                } => Some((label.to_string(), time.value().value().map(str::to_owned))),
                _ => None,
            })
            .collect();
        assert!(
            stated.contains(&(STATED_TIME_VALUE.to_owned(), Some(value.to_owned()))),
            "{text}: {stated:?}"
        );
        assert!(
            !candidate.parts().roles.iter().any(|role| matches!(
                role,
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    ..
                }
            )),
            "{text}: the quoted value is typed, never a literal object"
        );
        assert_eq!(
            time_of(&output, 0).value(),
            time_value,
            "{text}: the fact's own time"
        );
    }
}

/// A stated value time with neither a value nor a rule states nothing: the
/// fact is kept without it, and the receipt names the value, since a value
/// time has no anchor.
#[test]
fn a_value_time_without_value_or_rule_is_receipted_at_its_value_never_a_panic() {
    let text = "Ana arrived in Lima.";
    for precision in ["unknown", "day", ""] {
        let mut row = fact(text);
        row["value_time"] =
            json!({"value": null, "precision": precision, "quote": null, "rule": null});
        let output = fixture(text, json!({"assertions": [row]}));
        assert!(rejections(&output).is_empty(), "{precision}: {output:?}");
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("{precision}: admitted");
        };
        assert!(!candidate.parts().roles.iter().any(
            |role| matches!(role, CandidateRole::Qualifier { label, .. } if label.as_ref() == STATED_TIME_VALUE)
        ), "{precision}: no value qualifier");
        let paths: Vec<_> = output
            .diagnostics()
            .iter()
            .filter(|row| row.kind == AdmissionDiagnosticKind::TimePrecisionMismatch)
            .filter_map(|row| row.path.map(|path| path.to_string()))
            .collect();
        let expected = if precision == "unknown" {
            "facts[0].value_time.value"
        } else {
            "facts[0].value_time.precision"
        };
        assert_eq!(paths, [expected], "{precision}");
    }
}

/// A fact whose value is no time states none: `value_time` null adds nothing.
#[test]
fn a_fact_without_a_time_value_has_no_value_qualifier() {
    let text = "Ana arrived in Lima.";
    let output = fixture(text, json!({"assertions": [fact(text)]}));
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("admitted");
    };
    assert!(!candidate.parts().roles.iter().any(
        |role| matches!(role, CandidateRole::Qualifier { label, .. } if label.as_ref() == STATED_TIME_VALUE)
    ));
}

#[test]
fn roles_citing_one_name_twice_keep_both_occurrences_in_role_order() {
    // Travel, clinical and logistics: the same name fills two roles of one fact.
    for (text, quote, second_role) in [
        ("Georgia moved to Georgia.", "Georgia", "destination"),
        (
            "Dr. Reyes referred the patient to Dr. Reyes.",
            "Dr. Reyes",
            "recipient",
        ),
        (
            "Depot 4 shipped the pallets back to Depot 4.",
            "Depot 4",
            "destination",
        ),
    ] {
        let mut row = fact(text.trim_end_matches('.'));
        row["roles"] = json!([
            {"role": "subject", "quote": quote, "description": null},
            {"role": second_role, "quote": quote, "description": null}
        ]);
        let output = fixture(text, json!({"assertions": [row]}));
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("{text}: {output:?}");
        };
        let cited: Vec<usize> = candidate
            .fields()
            .filter_map(|field| match field.value().citation() {
                Some(CitationRef::Text(span)) if span.slice(text).unwrap() == quote => {
                    Some(span.start() as usize)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            cited,
            [text.find(quote).unwrap(), text.rfind(quote).unwrap()],
            "{text}"
        );
        assert!(
            output
                .diagnostics()
                .iter()
                .all(|row| row.kind != AdmissionDiagnosticKind::SlotQuoteAmbiguous),
            "{text}"
        );
    }
}

/// The rule of an admitted fact's own time, in its canonical form.
fn rule_of(output: &ComposedAssertions, index: usize) -> Option<String> {
    time_of(output, index).rule().map(ToString::to_string)
}

fn has_diagnostic(output: &ComposedAssertions, kind: AdmissionDiagnosticKind, path: &str) -> bool {
    output.diagnostics().iter().any(|row| {
        row.kind == kind && row.path.map(|path| path.to_string()).as_deref() == Some(path)
    })
}

#[test]
fn a_repeating_time_keeps_its_rule_and_is_never_dated_to_one_occurrence() {
    // Reference: Thursday 2025-06-12T09:40Z. Team calendar (monthly by ordinal weekday),
    // ward rota (weekly on a day), wound care (every N days) and licensing (a yearly date),
    // each with the date a composer might wrongly give it.
    for (text, time_quote, value, rule, expected) in [
        (
            "Our design review now happens on the first Monday of each month.",
            "on the first Monday of each month",
            Some("2025-06-12"),
            Some("FREQ=MONTHLY;BYDAY=1MO"),
            "FREQ=MONTHLY;BYDAY=1MO",
        ),
        (
            "The ward runs physio every Tuesday.",
            "every Tuesday",
            Some("XXXX-WXX-2"),
            None,
            "FREQ=WEEKLY;BYDAY=TU",
        ),
        (
            "The dressing is changed every 3 days.",
            "every 3 days",
            Some("2025-06-12"),
            Some("freq=daily;interval=3"),
            "FREQ=DAILY;INTERVAL=3",
        ),
        (
            "The licence renews every year on March 3.",
            "every year on March 3",
            Some("XXXX-03-03"),
            None,
            "FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3",
        ),
        (
            "The clinic holds a vaccination day every other Wednesday.",
            "every other Wednesday",
            None,
            Some("FREQ=WEEKLY;INTERVAL=2;BYDAY=WE"),
            "FREQ=WEEKLY;INTERVAL=2;BYDAY=WE",
        ),
    ] {
        let mut row = timed_fact(
            text.trim_end_matches('.'),
            json!([]),
            json!({"value": value, "precision": "day", "anchor": "repeats", "quote": time_quote, "rule": rule}),
            "actual",
        );
        row["recurrence"] = json!("recurring");
        let output = fixture(text, json!({"assertions": [row]}));
        let time = time_of(&output, 0);
        assert_eq!(time.value(), None, "{text}: no single date");
        assert_eq!(time.text(), Some(time_quote), "{text}: the words are kept");
        assert_eq!(rule_of(&output, 0).as_deref(), Some(expected), "{text}");
        assert_eq!(
            time.resolve(|_| None).start(),
            brain_core::nodes::AssertionTimeBound::Unresolved,
            "{text}: matched as no event on any one day"
        );
        assert!(
            !has_diagnostic(
                &output,
                AdmissionDiagnosticKind::TimeYearFromReference,
                "facts[0].time.value"
            ),
            "{text}: never dated from the reference time"
        );
        assert_eq!(
            has_diagnostic(
                &output,
                AdmissionDiagnosticKind::TimeRecurringPoint,
                "facts[0].time.value"
            ),
            value.is_some(),
            "{text}: a dropped date is noted"
        );
    }
}

#[test]
fn a_repeating_time_keeps_its_time_of_day_and_the_period_it_holds_over() {
    for (text, value, precision, rule) in [
        // Ops runbook: the clock stays beside the rule.
        (
            "Backups run every Sunday at 02:00.",
            "T02:00",
            "minute",
            "FREQ=WEEKLY;BYDAY=SU",
        ),
        // Clinical note: the period the repetition holds over stays.
        (
            "Since June 2 the patient walks every morning.",
            "2025-06-02/..",
            "day",
            "FREQ=DAILY",
        ),
    ] {
        let mut row = timed_fact(
            text.trim_end_matches('.'),
            json!([]),
            json!({"value": value, "precision": precision, "anchor": "repeats", "quote": null, "rule": rule}),
            "actual",
        );
        row["recurrence"] = json!("recurring");
        let output = fixture(text, json!({"assertions": [row]}));
        assert_eq!(time_of(&output, 0).value(), Some(value), "{text}");
        assert_eq!(rule_of(&output, 0).as_deref(), Some(rule), "{text}");
    }
}

#[test]
fn a_repeating_value_is_stated_as_its_rule_never_as_a_date() {
    // Team calendar: the object quotes the repeating time the fact cites; the lease: the
    // value is the repeating due date. Neither states the day it was written.
    let text = "Our design review now happens on the first Monday of each month.";
    let mut row = fact(text.trim_end_matches('.'));
    row["roles"] = json!([
        {"role": "subject", "quote": "design review", "description": null},
        {"role": "object", "quote": "the first Monday of each month", "description": null}
    ]);
    row["recurrence"] = json!("recurring");
    row["property"] = json!({"name": "schedule", "values": "one", "known": null});
    row["time"] = json!({"value": "2025-06-12", "precision": "day", "anchor": "as of creation",
        "quote": "the first Monday of each month", "rule": "FREQ=MONTHLY;BYDAY=1MO"});
    let lease = "Rent is due on the 1st of every month.";
    let mut due = fact(lease.trim_end_matches('.'));
    due["roles"] = json!([
        {"role": "subject", "quote": "Rent", "description": null},
        {"role": "object", "quote": "the 1st of every month", "description": null}
    ]);
    due["recurrence"] = json!("recurring");
    due["value_time"] = json!({"value": "2025-07-01", "precision": "day",
        "quote": "the 1st of every month", "rule": "FREQ=MONTHLY;BYMONTHDAY=1"});
    for (text, row, expected) in [
        (text, row, "FREQ=MONTHLY;BYDAY=1MO"),
        (lease, due, "FREQ=MONTHLY;BYMONTHDAY=1"),
    ] {
        let output = fixture(text, json!({"assertions": [row]}));
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
            panic!("{text}: the fact is admitted: {:?}", output.as_slice()[0]);
        };
        let values: Vec<_> = candidate
            .parts()
            .roles
            .iter()
            .filter_map(|role| match role {
                CandidateRole::Qualifier {
                    value: CandidateSlot::Time(time),
                    ..
                } => Some(time.value()),
                _ => None,
            })
            .collect();
        assert!(!values.is_empty(), "{text}: the value is typed as a time");
        for time in values {
            assert_eq!(time.value(), None, "{text}: the value names no date");
            assert_eq!(
                brain_core::StatedTime::of(time)
                    .map(|stated| stated.to_string())
                    .as_deref(),
                Some(expected),
                "{text}"
            );
        }
    }
}

#[test]
fn a_one_off_relative_day_still_resolves_against_the_reference_time() {
    // Reference: Thursday 2025-06-12. Logistics "next Tuesday" happens once.
    let text = "The truck arrives next Tuesday.";
    let row = timed_fact(
        text.trim_end_matches('.'),
        json!([]),
        json!({"value": "XXXX-WXX-2", "precision": "day", "anchor": "next Tuesday after writing",
            "quote": "next Tuesday", "rule": null}),
        "scheduled",
    );
    let output = fixture(text, json!({"assertions": [row]}));
    assert_eq!(time_of(&output, 0).value(), Some("2025-06-17"));
    assert_eq!(rule_of(&output, 0), None);
}

#[test]
fn an_unresolvable_or_repeating_time_never_takes_the_write_date() {
    // Maintenance log: a time the text never states keeps no value. Habit: a repeating fact
    // the composer dated to the day of writing, with no rule, keeps no date either.
    let text = "The pump failed.";
    let output = fixture(text, json!({"assertions": [fact("The pump failed")]}));
    assert_eq!(time_of(&output, 0).value(), None);
    let text = "Mia jogs before work.";
    let mut row = timed_fact(
        "Mia jogs before work",
        json!([]),
        json!({"value": "2025-06-12", "precision": "day", "anchor": "as of creation", "quote": null, "rule": null}),
        "actual",
    );
    row["recurrence"] = json!("recurring");
    let output = fixture(text, json!({"assertions": [row]}));
    assert_eq!(time_of(&output, 0).value(), None);
    assert_eq!(rule_of(&output, 0), None);
    assert!(has_diagnostic(
        &output,
        AdmissionDiagnosticKind::TimeRecurringPoint,
        "facts[0].time.value"
    ));
}

#[test]
fn a_rule_that_is_not_rfc_5545_is_noted_and_the_time_kept() {
    let text = "The standup is at 09:00 every weekday.";
    let mut row = timed_fact(
        text.trim_end_matches('.'),
        json!([]),
        json!({"value": "T09:00", "precision": "minute", "anchor": "repeats", "quote": "09:00",
            "rule": "every weekday"}),
        "actual",
    );
    row["recurrence"] = json!("recurring");
    let output = fixture(text, json!({"assertions": [row]}));
    assert_eq!(time_of(&output, 0).value(), Some("T09:00"));
    assert_eq!(rule_of(&output, 0), None);
    assert!(has_diagnostic(
        &output,
        AdmissionDiagnosticKind::TimeInvalidRecurrence,
        "facts[0].time.rule"
    ));
}

/// Composes `text` from `roles` of one fact quoting `quote`, in a session
/// whose earlier turns were `turns`.
fn compose_after_turns(
    text: &str,
    quote: &str,
    roles: Value,
    turns: &[&str],
) -> ComposedAssertions {
    let mut row = fact(quote);
    row["predicate"] =
        json!({"base_form": "have", "definition": "own or keep", "symmetric": false});
    row["roles"] = roles;
    let preceding = brain_core::nodes::PrecedingTurns::new(
        turns
            .iter()
            .filter_map(|turn| brain_core::nodes::PrecedingTurn::new(Some("Velk"), turn)),
    );
    compose_in_session(
        text,
        json!({"assertions": [row]}),
        Box::default(),
        None,
        0,
        &[],
        brain_core::nodes::KnownProperties::none(),
        brain_core::nodes::KnownRelations::none(),
        brain_core::nodes::KnownEntities::none(),
        &preceding,
    )
}

/// The roles the decoded fact at `index` keeps open: the role's words and
/// the kind of key its referent waits under.
fn opened_roles(
    output: &ComposedAssertions,
    index: usize,
) -> Vec<(String, Option<ReferentKeyKind>)> {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!("fact {index} is decoded: {output:?}")
    };
    candidate
        .fields()
        .filter_map(|field| match field.value() {
            CandidateSlot::Entity(CandidateEntity {
                reference: CandidateEntityRef::Open(open),
                ..
            }) => Some((open.words().to_owned(), open.key().map(ReferentKey::kind))),
            _ => None,
        })
        .collect()
}

/// The referent names the decoded fact at `index` holds in its roles.
fn role_names(output: &ComposedAssertions, index: usize) -> Vec<String> {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[index].outcome else {
        panic!("fact {index} is decoded")
    };
    candidate
        .fields()
        .filter_map(|field| match field.value() {
            CandidateSlot::Entity(entity) => entity.resolved_name().map(str::to_owned),
            _ => None,
        })
        .collect()
}

#[test]
fn a_pro_form_takes_the_name_an_earlier_turn_of_its_session_spells() {
    let text = "I've kept them for 3 years.";
    let output = compose_after_turns(
        text,
        "I've kept them for 3 years",
        json!([
            {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
            {"role": "object", "quote": "them", "description": null, "name": "ferrets", "kind": "thing", "ref": "pro_form", "identity": "known"}
        ]),
        &["Here is a sketch of my ferrets!"],
    );
    assert!(rejections(&output).is_empty());
    assert_eq!(role_names(&output, 0), ["ferrets"]);
    assert!(opened_roles(&output, 0).is_empty());
}

#[test]
fn a_pro_form_no_turn_names_keeps_its_fact_open_under_its_words_never_under_the_unspelled_name() {
    let text = "I've kept them for 3 years.";
    // No earlier turn, and a name neither this memory nor any turn spells.
    for (turns, name) in [
        (&[][..], "ferrets"),
        (&["Here is a sketch of my ferrets!"][..], "tortoises"),
    ] {
        let output = compose_after_turns(
            text,
            "I've kept them for 3 years",
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": "them", "description": null, "name": name, "kind": "thing", "ref": "pro_form", "identity": "known"}
            ]),
            turns,
        );
        assert!(rejections(&output).is_empty(), "{name}");
        assert!(role_names(&output, 0).is_empty(), "{name}");
        assert_eq!(
            opened_roles(&output, 0),
            [("them".to_owned(), None)],
            "{name}"
        );
    }
}

#[test]
fn a_pro_form_subject_named_by_its_own_words_or_unnamed_is_kept_open_as_its_words() {
    let text = "They are so cute.";
    // Live-dumped shape: the composer named the pronoun by itself.
    for subject in [
        json!({"role": "subject", "quote": "They", "description": null, "name": "They", "kind": "person", "ref": "pro_form", "identity": "known"}),
        json!({"role": "subject", "quote": "They", "description": null, "ref": "pro_form", "identity": "known"}),
    ] {
        let output = compose_after_turns(
            text,
            "They are so cute",
            json!([subject]),
            &["Here is a sketch of my ferrets!"],
        );
        assert!(rejections(&output).is_empty(), "{subject}");
        assert!(role_names(&output, 0).is_empty(), "{subject}");
        assert_eq!(
            opened_roles(&output, 0),
            [("They".to_owned(), None)],
            "{subject}"
        );
    }
}

#[test]
fn a_pro_form_subject_whose_antecedent_no_memory_or_turn_spells_is_kept_open_in_any_domain() {
    // Ward note, service log and a Spanish chat: the composer names a referent
    // that neither the memory nor its earlier turns spell.
    for (text, words, name, turns) in [
        (
            "She reports less pain today.",
            "She",
            "Neria Lopez",
            &["The ward round starts at nine."][..],
        ),
        ("We restarted it at noon.", "it", "payments-api", &[][..]),
        (
            "Ayer él perdió el tren.",
            "él",
            "Javier",
            &["Llegó tarde a la oficina."][..],
        ),
    ] {
        let quote = text.trim_end_matches('.');
        let output = compose_after_turns(
            text,
            quote,
            json!([{"role": "subject", "quote": words, "description": null, "name": name, "kind": "person", "ref": "pro_form", "identity": "known"}]),
            turns,
        );
        assert!(rejections(&output).is_empty(), "{text}");
        assert!(role_names(&output, 0).is_empty(), "{text}");
        assert_eq!(
            opened_roles(&output, 0),
            [(words.to_owned(), None)],
            "{text}"
        );
    }
}

#[test]
fn a_pro_form_may_name_a_referent_this_memory_spells_or_a_source_agent() {
    // The antecedent in the same memory; and the creator, Ana, in the third person.
    for (text, quote, words, name) in [
        (
            "Kai bought a kayak and I've had it for 3 years.",
            "I've had it for 3 years",
            "it",
            "kayak",
        ),
        (
            "She has kept them for 3 years.",
            "She has kept them for 3 years",
            "She",
            "Ana",
        ),
    ] {
        let output = compose_after_turns(
            text,
            quote,
            json!([{"role": "subject", "quote": words, "description": null, "name": name, "kind": "thing", "ref": "pro_form", "identity": "known"}]),
            &[],
        );
        assert_eq!(role_names(&output, 0), [name], "{text}");
    }
}

/// The span of the first occurrence of `words` in `text`.
fn span_of(text: &str, words: &str) -> Span {
    let start = text
        .find(words)
        .unwrap_or_else(|| panic!("{words} in {text}"));
    Span::new(start as u32, (start + words.len()) as u32).unwrap()
}

fn fact_with_roles(quote: &str, roles: Value) -> Value {
    let mut row = fact(quote);
    row["roles"] = roles;
    row
}

#[test]
fn a_possessive_holder_a_class_and_a_stated_holding_are_carried_on_the_fact() {
    let text =
        "I took my kayaks to the lake. The lessee's deposit was returned. I have two kayaks.";
    let mut holding = fact_with_roles(
        "I have two kayaks",
        json!([
            {"role": "subject", "quote": "I", "description": null, "ref": "speaker", "holder": null, "class": null},
            {"role": "object", "quote": "two kayaks", "description": null, "ref": "described", "identity": "generic", "holder": null, "class": "kayak"}
        ]),
    );
    holding["holding"] = json!(true);
    let output = fixture(
        text,
        json!({"assertions": [
            fact_with_roles("I took my kayaks to the lake", json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker", "holder": null, "class": null},
                {"role": "object", "quote": "my kayaks", "description": null, "ref": "described", "identity": "generic", "class": "kayak",
                    "holder": {"quote": "my", "ref": "speaker", "name": null}}
            ])),
            // The possessor's words lie outside the filler, inside the fact.
            fact_with_roles("The lessee's deposit was returned", json!([
                {"role": "object", "quote": "deposit", "description": "deposit", "ref": "described", "identity": "particular", "class": "deposit",
                    "holder": {"quote": "lessee's", "ref": "described", "name": null, "description": "lessee"}}
            ])),
            holding
        ]}),
    );
    assert!(rejections(&output).is_empty(), "{:?}", rejections(&output));

    let took = decoded(&output, 0);
    let filler = span_of(text, "my kayaks");
    let holder = took.holder_of(filler).expect("my kayaks has a holder");
    assert_eq!(holder.quote(), span_of(text, "my"));
    assert_eq!(
        holder.holder().reference,
        CandidateEntityRef::Source(CandidateSourceRole::Creator)
    );
    assert_eq!(
        took.class_of(filler).map(EntityClass::as_str),
        Some("kayak")
    );
    assert!(!took.holding());

    let returned = decoded(&output, 1);
    let holder = returned
        .holder_of(span_of(text, "deposit"))
        .expect("the deposit has a holder");
    assert_eq!(holder.quote(), span_of(text, "lessee's"));
    let CandidateEntityRef::Described(described) = &holder.holder().reference else {
        panic!("a described possessor: {holder:?}");
    };
    assert_eq!(described.description(), "lessee");
    assert_eq!(holder.holder().resolved_name(), None);

    let had = decoded(&output, 2);
    assert!(had.holding());
    assert_eq!(had.holders().count(), 0);
    assert_eq!(
        had.class_of(span_of(text, "two kayaks"))
            .map(EntityClass::as_str),
        Some("kayak")
    );
}

#[test]
fn a_possessor_is_carried_wherever_the_fact_places_it_in_each_language() {
    // Prefix, post-nominal and predicative possessors, with and without
    // spaces between words: the composer's holder is kept by the fact's own
    // quote, never by how many words lie between it and the held thing.
    for (text, quote, filler) in [
        (
            "Jivara walked Velk's dog.",
            "Jivara walked Velk's dog",
            "dog",
        ),
        (
            "Jivara walked the dog of Velk.",
            "Jivara walked the dog of Velk",
            "the dog",
        ),
        (
            "Jivara paseó el perro de Velk.",
            "Jivara paseó el perro de Velk",
            "el perro",
        ),
        ("犬はヴェクのです。", "犬はヴェクのです", "犬"),
    ] {
        let holder = if text.contains("ヴェク") {
            "ヴェク"
        } else {
            "Velk"
        };
        // The possessor's name is spelled in the memory it is cited from.
        let name = holder;
        let output = fixture(
            text,
            json!({"assertions": [fact_with_roles(quote, json!([
                {"role": "object", "quote": filler, "description": filler, "ref": "described", "identity": "particular", "class": null,
                    "holder": {"quote": holder, "ref": "named", "name": name}}
            ]))]}),
        );
        assert!(
            rejections(&output).is_empty(),
            "{text}: {:?}",
            rejections(&output)
        );
        let marked = decoded(&output, 0)
            .holder_of(span_of(text, filler))
            .unwrap_or_else(|| panic!("{text}: {filler} has a holder"));
        assert_eq!(marked.quote(), span_of(text, holder), "{text}");
        assert_eq!(marked.holder().resolved_name(), Some(name), "{text}");
    }
}

proptest::proptest! {
    /// The composer's holder is carried iff its words stand in the fact's
    /// quote: the fact's word order, its script and the words between the
    /// holder and the held role never change it.
    #[test]
    fn a_holder_the_fact_quotes_is_carried_whatever_the_word_order(
        (words, joiner) in proptest::prop_oneof![
            (proptest::collection::hash_set("[a-zàâçéèêëîïôûùüÿñ]{3,8}", 4..8), proptest::strategy::Just(" ")),
            (proptest::collection::hash_set("[ァ-ヶ]{2,5}", 4..8), proptest::strategy::Just("の")),
        ],
        order in proptest::prelude::any::<u64>(),
    ) {
        let mut words: Vec<String> = words.into_iter().collect();
        proptest::prop_assume!(words.iter().all(|word| {
            words.iter().filter(|other| other.contains(word.as_str())).count() == 1
        }));
        let (owner, held) = (words[0].clone(), words[1].clone());
        let mut seed = order;
        for index in (1..words.len()).rev() {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            words.swap(index, (seed >> 33) as usize % (index + 1));
        }
        let quote = words.join(joiner);
        let text = format!("{quote}.");
        let output = fixture(
            &text,
            json!({"assertions": [fact_with_roles(&quote, json!([
                {"role": "object", "quote": held, "description": null, "ref": "described", "identity": "generic", "class": null,
                    "holder": {"quote": owner, "ref": "named", "name": owner}}
            ]))]}),
        );
        proptest::prop_assert!(rejections(&output).is_empty(), "{:?}", rejections(&output));
        let marked = decoded(&output, 0).holder_of(span_of(&text, &held));
        proptest::prop_assert!(marked.is_some(), "{text}");
        proptest::prop_assert_eq!(marked.unwrap().quote(), span_of(&text, &owner));
    }
}

#[test]
fn a_pro_form_holder_binds_the_name_an_earlier_turn_spells() {
    let text = "His car conked out.";
    let output = compose_after_turns(
        text,
        "His car conked out",
        json!([{"role": "subject", "quote": "His car", "description": "car", "ref": "described", "identity": "particular", "class": "car",
            "holder": {"quote": "His", "ref": "pro_form", "name": "Omar"}}]),
        &["Omar drove to work today."],
    );
    let holder = decoded(&output, 0)
        .holder_of(span_of(text, "His car"))
        .expect("his car has a holder");
    assert_eq!(holder.holder().resolved_name(), Some("Omar"));
}

#[test]
fn a_holder_outside_its_filler_holding_itself_or_naming_no_one_is_dropped_and_the_fact_kept() {
    let text =
        "Omar sold the boat. Leah waved. His car broke. Your plan worked. Omar fixed the boat.";
    let mut garbled = fact_with_roles(
        "Omar fixed the boat",
        json!([{"role": "object", "quote": "the boat", "description": null, "ref": "described", "identity": "generic",
            "holder": "Omar", "class": 3}]),
    );
    garbled["holding"] = json!("yes");
    let output = fixture(
        text,
        json!({"assertions": [
            // The possessor's words lie outside the fact's quote.
            fact_with_roles("Omar sold the boat", json!([
                {"role": "object", "quote": "the boat", "description": "boat", "ref": "described", "identity": "particular", "class": null,
                    "holder": {"quote": "Leah", "ref": "named", "name": "Leah"}}
            ])),
            // A referent never holds itself.
            fact_with_roles("Leah waved", json!([
                {"role": "subject", "quote": "Leah", "description": null, "name": "Leah", "kind": "person", "ref": "named", "identity": "known",
                    "class": null, "holder": {"quote": "Leah", "ref": "named", "name": "Leah"}}
            ])),
            // A pro-form whose name nothing spells.
            fact_with_roles("His car broke", json!([
                {"role": "subject", "quote": "His car", "description": "car", "ref": "described", "identity": "particular", "class": null,
                    "holder": {"quote": "His", "ref": "pro_form", "name": "Priya"}}
            ])),
            // An addressee the source does not declare.
            fact_with_roles("Your plan worked", json!([
                {"role": "subject", "quote": "Your plan", "description": null, "ref": "described", "identity": "generic", "class": null,
                    "holder": {"quote": "Your", "ref": "addressee", "name": null}}
            ])),
            garbled
        ]}),
    );
    assert!(rejections(&output).is_empty(), "{:?}", rejections(&output));
    for index in 0..5 {
        let fact = decoded(&output, index);
        assert_eq!(fact.holders().count(), 0, "fact {index}");
        assert!(!fact.holding(), "fact {index}");
        assert_eq!(fact.classes().count(), 0, "fact {index}");
        assert!(
            fact.fields().next().is_some(),
            "fact {index} keeps its role"
        );
    }
}

/// Composes `quote` as one fact whose predicate is `predicate`, offered
/// `relations`.
fn compose_relating(
    text: &str,
    predicate: Value,
    relations: &brain_core::nodes::KnownRelations,
) -> ComposedAssertions {
    let mut row = fact(text.trim_end_matches('.'));
    row["predicate"] = predicate;
    compose_in_session(
        text,
        json!({"assertions": [row]}),
        Box::default(),
        None,
        0,
        &[],
        brain_core::nodes::KnownProperties::none(),
        relations,
        brain_core::nodes::KnownEntities::none(),
        brain_core::nodes::PrecedingTurns::none(),
    )
}

fn decoded_sense(output: &ComposedAssertions) -> (String, String) {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("decoded: {:?}", output.as_slice()[0].outcome)
    };
    let sense = &candidate
        .parts()
        .predicate
        .as_ref()
        .expect("a predicate")
        .sense;
    (sense.base_form().to_owned(), sense.definition().to_owned())
}

/// One relation told in new words, with the relation the space records.
struct Retold {
    text: &'static str,
    base_form: &'static str,
    definition: &'static str,
    known_base_form: &'static str,
    known_definition: &'static str,
}

const RETOLD: [Retold; 3] = [
    Retold {
        text: "Leah is allergic to cockroaches as well.",
        base_form: "allergen",
        definition: "substance that triggers an allergy",
        known_base_form: "allergy trigger",
        known_definition: "substance or animal that causes an allergic reaction",
    },
    Retold {
        text: "The patient is on lisinopril too.",
        base_form: "be on",
        definition: "regularly use a medication",
        known_base_form: "take",
        known_definition: "use a medication regularly",
    },
    Retold {
        text: "The outage held up the release.",
        base_form: "hold up",
        definition: "delay or stop from going ahead",
        known_base_form: "block",
        known_definition: "prevent from proceeding",
    },
];

#[test]
fn a_fact_citing_a_known_relation_is_filed_under_that_relation_in_each_domain() {
    for retold in &RETOLD {
        let relations = brain_core::nodes::KnownRelations::new([
            brain_core::nodes::KnownRelation::new("visit", "go to see a place").unwrap(),
            brain_core::nodes::KnownRelation::new(retold.known_base_form, retold.known_definition)
                .unwrap(),
        ]);
        let output = compose_relating(
            retold.text,
            json!({"base_form": retold.base_form, "definition": retold.definition,
                   "text": null, "symmetric": false, "known": "r2"}),
            &relations,
        );
        assert_eq!(
            decoded_sense(&output),
            (
                retold.known_base_form.to_owned(),
                retold.known_definition.to_owned()
            ),
            "{}",
            retold.text
        );
    }
}

#[test]
fn a_fact_citing_no_offered_relation_keeps_its_own_relation() {
    for retold in &RETOLD {
        let relations =
            brain_core::nodes::KnownRelations::new([brain_core::nodes::KnownRelation::new(
                retold.known_base_form,
                retold.known_definition,
            )
            .unwrap()]);
        for cited in [
            Value::Null,
            json!("r9"),
            json!("p1"),
            json!(retold.known_base_form),
        ] {
            let output = compose_relating(
                retold.text,
                json!({"base_form": retold.base_form, "definition": retold.definition,
                       "text": null, "symmetric": false, "known": cited}),
                &relations,
            );
            assert_eq!(
                decoded_sense(&output),
                (retold.base_form.to_owned(), retold.definition.to_owned()),
                "{} {cited}",
                retold.text
            );
        }
    }
}

/// Composes `text` as one fact quoting `quote` with `roles`, offered
/// `entities`.
fn compose_citing(
    text: &str,
    quote: &str,
    roles: Value,
    entities: &brain_core::nodes::KnownEntities,
) -> ComposedAssertions {
    let mut row = fact(quote);
    row["roles"] = roles;
    compose_in_session(
        text,
        json!({"assertions": [row]}),
        Box::default(),
        None,
        0,
        &[],
        brain_core::nodes::KnownProperties::none(),
        brain_core::nodes::KnownRelations::none(),
        entities,
        brain_core::nodes::PrecedingTurns::none(),
    )
}

/// One referent the memory calls by other words than the name the space
/// records for it.
struct Recalled {
    text: &'static str,
    words: &'static str,
    reference: &'static str,
    known_name: &'static str,
    known_kind: &'static str,
    also_called: &'static [&'static str],
}

const RECALLED: [Recalled; 4] = [
    // Clinical note: a nickname.
    Recalled {
        text: "Jo started physiotherapy.",
        words: "Jo",
        reference: "named",
        known_name: "Joanna Reyes",
        known_kind: "person",
        also_called: &["Jo"],
    },
    // Ops log: an abbreviation.
    Recalled {
        text: "The NOC started a failover.",
        words: "The NOC",
        reference: "described",
        known_name: "Network Operations Center",
        known_kind: "organization",
        also_called: &[],
    },
    // Retail stock note: the plural of the recorded name.
    Recalled {
        text: "Pallet jacks started arriving.",
        words: "Pallet jacks",
        reference: "described",
        known_name: "pallet jack",
        known_kind: "thing",
        also_called: &[],
    },
    // Legal filing: a pro-form whose referent the space records.
    Recalled {
        text: "It started an appeal.",
        words: "It",
        reference: "pro_form",
        known_name: "Northwind Holdings",
        known_kind: "organization",
        also_called: &["Northwind"],
    },
];

fn known_entities(recalled: &Recalled) -> brain_core::nodes::KnownEntities {
    brain_core::nodes::KnownEntities::new(vec![
        brain_core::nodes::KnownEntity::new("Kestrel Instruments", "organization", Vec::new()),
        brain_core::nodes::KnownEntity::new(
            recalled.known_name,
            recalled.known_kind,
            recalled
                .also_called
                .iter()
                .map(|alias| Box::<str>::from(*alias))
                .collect(),
        ),
    ])
}

fn citing_role(recalled: &Recalled, known: Value) -> Value {
    let mut role = json!({"role": "subject", "quote": recalled.words, "description": null,
                          "ref": recalled.reference, "identity": "known", "known": known});
    let own_words = recalled.words.trim_start_matches("The ");
    match recalled.reference {
        "named" => {
            role["name"] = json!(own_words);
            role["kind"] = json!(recalled.known_kind);
        }
        "described" => role["description"] = json!(own_words),
        _ => {}
    }
    json!([role])
}

/// What the subject of the decoded fact at `index` holds when it cites no
/// offered entity: the name of a named role, the description of a described
/// one, or the words of a pro-form kept open.
fn uncited_subject(output: &ComposedAssertions, recalled: &Recalled) -> String {
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("{}: decoded: {output:?}", recalled.text)
    };
    candidate
        .fields()
        .find_map(|field| match field.value() {
            CandidateSlot::Entity(entity) => match &entity.reference {
                CandidateEntityRef::Described(described) => {
                    Some(described.description().to_owned())
                }
                CandidateEntityRef::Open(open) => Some(open.words().to_owned()),
                _ => entity.resolved_name().map(str::to_owned),
            },
            _ => None,
        })
        .unwrap_or_else(|| panic!("{}: a subject referent: {output:?}", recalled.text))
}

#[test]
fn a_role_citing_a_known_entity_is_filed_under_that_entity_in_each_domain() {
    for recalled in &RECALLED {
        let entities = known_entities(recalled);
        let output = compose_citing(
            recalled.text,
            recalled.text.trim_end_matches('.'),
            citing_role(recalled, json!("e2")),
            &entities,
        );
        assert!(rejections(&output).is_empty(), "{}", recalled.text);
        assert_eq!(
            role_names(&output, 0),
            [recalled.known_name],
            "{}",
            recalled.text
        );
        assert!(opened_roles(&output, 0).is_empty(), "{}", recalled.text);
    }
}

#[test]
fn a_role_citing_no_offered_entity_keeps_its_own_name_or_description_and_a_pro_form_stays_open() {
    for recalled in &RECALLED {
        let entities = known_entities(recalled);
        // Absent, null, an unknown id, another kind of key and a name instead
        // of an id cite nothing.
        for cited in [
            None,
            Some(Value::Null),
            Some(json!("e9")),
            Some(json!("r1")),
            Some(json!(recalled.known_name)),
        ] {
            let mut roles = citing_role(recalled, Value::Null);
            match &cited {
                Some(cited) => roles[0]["known"] = cited.clone(),
                None => {
                    roles[0].as_object_mut().unwrap().remove("known");
                }
            }
            let output = compose_citing(
                recalled.text,
                recalled.text.trim_end_matches('.'),
                roles,
                &entities,
            );
            if recalled.reference == "pro_form" {
                assert_eq!(
                    opened_roles(&output, 0),
                    [(recalled.words.to_owned(), None)],
                    "{} {cited:?}",
                    recalled.text
                );
            } else {
                assert_eq!(
                    uncited_subject(&output, recalled),
                    recalled.words.trim_start_matches("The "),
                    "{} {cited:?}",
                    recalled.text
                );
            }
        }
        // Offered nothing, the same citation cites nothing.
        let output = compose_citing(
            recalled.text,
            recalled.text.trim_end_matches('.'),
            citing_role(recalled, json!("e2")),
            brain_core::nodes::KnownEntities::none(),
        );
        if recalled.reference == "pro_form" {
            assert_eq!(
                opened_roles(&output, 0),
                [(recalled.words.to_owned(), None)],
                "{}",
                recalled.text
            );
        } else {
            assert_eq!(
                uncited_subject(&output, recalled),
                recalled.words.trim_start_matches("The "),
                "{}",
                recalled.text
            );
        }
    }
}

#[test]
fn known_entity_citations_count_each_filed_and_dropped_citation_in_each_domain() {
    use brain_core::derivation_timing::{known_entity_citations, KnownEntityCitation};

    // Clinical nickname and ops abbreviation: named and described roles.
    for recalled in &RECALLED[..2] {
        let entities = known_entities(recalled);
        let compose_with = |known: Value| {
            compose_citing(
                recalled.text,
                recalled.text.trim_end_matches('.'),
                citing_role(recalled, known),
                &entities,
            )
        };

        let filed = known_entity_citations(KnownEntityCitation::Filed);
        let _composed = compose_with(json!("e2"));
        assert!(
            known_entity_citations(KnownEntityCitation::Filed) > filed,
            "{}: a citation of an offered entity is filed",
            recalled.text
        );

        // A key naming no offered entity, and a key of another kind.
        for unknown in [json!("e9"), json!("r1")] {
            let dropped = known_entity_citations(KnownEntityCitation::Dropped);
            let _composed = compose_with(unknown.clone());
            assert!(
                known_entity_citations(KnownEntityCitation::Dropped) > dropped,
                "{} {unknown}: an unknown key is dropped",
                recalled.text
            );
        }

        // A citation that does not fit its schema is dropped at validation.
        let dropped = known_entity_citations(KnownEntityCitation::Dropped);
        let _composed = compose_with(json!(2));
        assert!(
            known_entity_citations(KnownEntityCitation::Dropped) > dropped,
            "{}: an unfit citation is dropped",
            recalled.text
        );
    }
}
