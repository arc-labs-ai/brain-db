use std::cell::{Cell, RefCell};
use std::future::pending;

use brain_core::nodes::assertion_derivation::{
    DetectReceipt, DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use futures_lite::future::{block_on, yield_now};
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

const TEXT: &str = "Ana arrived. Lee departed.";

fn schema() -> AssertionSchema {
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "person".into(),
                prompt: "named person".into(),
                entity_type: None,
            }]),
        }]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 1024,
        },
    )
    .unwrap()
}

fn fact(quote: &str, name: &str) -> Value {
    json!({
        "id": "model-local", "quote": quote, "predicate": {"base_form": "move", "definition": "change location"},
        "roles": [{"role": "subject", "value": name}], "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "basis": "stated", "links": [],
        "source": {"who": "unknown creator", "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null},
    })
}

struct ScriptedDetector<'a> {
    started: &'a Cell<bool>,
    result: Option<Result<(), DetectFailure>>,
}

impl DetectPort for ScriptedDetector<'_> {
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
        Box::pin(async move {
            self.started.set(true);
            let Some(result) = self.result else {
                return pending().await;
            };
            result?;
            input.complete(vec![
                DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(0, 3).unwrap(),
                    score: 0.9,
                },
                DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(13, 16).unwrap(),
                    score: 0.8,
                },
            ])
        })
    }
}

type ComposeCall = (Option<Span>, Vec<Span>, String);

struct ScriptedComposer<'a> {
    started: &'a Cell<bool>,
    calls: RefCell<Vec<ComposeCall>>,
    all_cited: bool,
}

impl ComposePort for ScriptedComposer<'_> {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        Box::pin(async move {
            assert!(self.started.get());
            yield_now().await;
            let targets = input
                .followup()
                .map(|task| task.targets.iter().map(|hit| hit.span).collect())
                .unwrap_or_default();
            self.calls.borrow_mut().push((
                input.window_span(),
                targets,
                input.memory_text().into(),
            ));
            let mut base = if self.all_cited {
                fact(TEXT, "Ana")
            } else {
                fact("Ana arrived", "Ana")
            };
            let rows = if let Some(task) = input.followup() {
                let mut added = fact("Lee departed", "LEE");
                added["links"] = json!([{"relation": "supports", "target": format!("f{}", task.prior[0].ordinal)}]);
                base["id"] = Value::Null;
                vec![added, base]
            } else {
                vec![base]
            };
            composition::decode(input, &json!({"assertions": rows}).to_string())
        })
    }
}

fn run(
    result: Option<Result<(), DetectFailure>>,
    all_cited: bool,
    budget: usize,
) -> (DetectedSpans, ComposedAssertions, Vec<ComposeCall>) {
    run_observed(result, all_cited, budget, None)
}

fn run_observed(
    result: Option<Result<(), DetectFailure>>,
    all_cited: bool,
    budget: usize,
    observation: Option<ExtractionObservation<'_>>,
) -> (DetectedSpans, ComposedAssertions, Vec<ComposeCall>) {
    let schema = schema();
    let started = Cell::new(false);
    let detector = ScriptedDetector {
        started: &started,
        result,
    };
    let composer = ScriptedComposer {
        started: &started,
        calls: RefCell::default(),
        all_cited,
    };
    let (findings, composed) = block_on(extract_assertions_observed(
        Some(&detector),
        DetectInput {
            memory_id: MemoryId::NULL,
            text: TEXT,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 2,
            },
        },
        &composer,
        None,
        ExtractionPlan {
            compose: ComposeStageLimits {
                max_document_bytes: 8192,
                candidates: ComposeLimits {
                    max_candidates: 16,
                    max_roles: 32,
                },
            },
            windows: ComposeWindowLimits::for_prompt(budget, 1),
            timeout: Duration::from_secs(30),
        },
        |_| pending(),
        observation,
    ))
    .unwrap();
    (
        findings.into_value(),
        composed.unwrap().into_value(),
        composer.calls.into_inner(),
    )
}

#[test]
fn stage_outcomes_capture_detector_failure_and_a_separate_safety_net_call() {
    let provider = ProviderCallDiagnostics::timing_only();
    let failed = Attempt::new();
    run_observed(
        Some(Err(DetectFailure::Deferred)),
        false,
        4096,
        Some(ExtractionObservation {
            timing: &failed,
            provider: &provider,
        }),
    );
    assert_eq!(failed.sample(Stage::Detect).outcome, Outcome::Deferred);
    assert_eq!(failed.sample(Stage::SafetyNet).outcome, Outcome::Skipped);
    let completed = Attempt::new();
    let (_, _, calls) = run_observed(
        Some(Ok(())),
        false,
        4096,
        Some(ExtractionObservation {
            timing: &completed,
            provider: &provider,
        }),
    );
    assert_eq!(calls.len(), 2);
    for stage in [
        Stage::Segment,
        Stage::Detect,
        Stage::HintWait,
        Stage::Compose,
        Stage::SafetyNet,
        Stage::LocateValidate,
        Stage::Ground,
    ] {
        assert_eq!(
            completed.sample(stage).outcome,
            Outcome::Success,
            "{}",
            stage.label()
        );
    }
}

#[test]
fn pending_and_failed_detection_leave_compose_results_available() {
    for (result, cause) in [
        (None, DetectFailure::Deadline),
        (Some(Err(DetectFailure::Deferred)), DetectFailure::Deferred),
    ] {
        let (findings, output, calls) = run(result, false, 4096);
        assert_eq!(calls.len(), 1);
        assert_eq!(findings.into_receipt(), DetectReceipt::Failed(cause));
        assert!(matches!(
            output.as_slice()[0].outcome,
            CandidateOutcome::Decoded(_)
        ));
    }
}

#[test]
fn uncovered_mention_triggers_one_followup_and_duplicate_facts_merge() {
    let (findings, output, calls) = run(Some(Ok(())), false, 4096);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].1, [Span::new(13, 16).unwrap()]);
    assert_eq!(output.as_slice().len(), 2);
    assert_eq!(output.receipt_rows(&findings).unwrap().used().len(), 2);
    let CandidateOutcome::Decoded(second) = &output.as_slice()[1].outcome else {
        panic!()
    };
    let brain_core::nodes::assertion_derivation::CandidateSlot::Entity(entity) =
        second.parts().roles[0].value()
    else {
        panic!("resolved role should be grounded");
    };
    assert_eq!(entity.resolved_name(), Some("LEE"));
    assert_eq!(
        second.parts().links[0].target,
        CandidateRef::Local(output.as_slice()[0].ordinal)
    );
}

#[test]
fn a_followup_quantity_can_refer_to_a_prior_total() {
    let text = "Ana booked 20 seats. Lee used 5 seats.";
    let schema = schema();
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
        None,
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 16,
                max_roles: 32,
            },
        },
    )
    .unwrap();
    let mut total = fact("Ana booked 20 seats", "Ana");
    total["circumstances"] = json!([{"kind": "quantity", "quote": "20 seats"}]);
    let prior = composition::decode(input, &json!({"assertions": [total]}).to_string())
        .unwrap()
        .into_value();
    let followup = ComposeInput {
        followup: Some(Followup {
            prior: prior.as_slice(),
            targets: &[],
        }),
        ..input
    };
    let mut subset = fact("Lee used 5 seats", "Lee");
    subset["circumstances"] = json!([{"kind": "quantity", "quote": "5 seats"}]);
    subset["links"] = json!([{"relation": "subset_of", "target": "f1"}]);
    let output = composition::decode(followup, &json!({"assertions": [subset]}).to_string())
        .unwrap()
        .into_value();
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("{output:?}");
    };
    assert_eq!(
        candidate.references().collect::<Vec<_>>(),
        [CandidateRef::Carried(1)]
    );
    assert!(candidate.parts().links.is_empty());
}

#[test]
fn a_fact_quote_covering_all_mentions_skips_followup() {
    let (_, output, calls) = run(Some(Ok(())), true, 4096);
    assert_eq!(calls.len(), 1);
    assert_eq!(output.as_slice().len(), 1);
}

#[test]
fn windows_share_context_and_reject_a_quote_outside_the_unit() {
    let (_, output, calls) = run(None, false, 4);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].2, calls[1].2);
    assert_eq!(calls[1].0.unwrap().slice(TEXT).unwrap(), "Lee departed.");
    assert!(matches!(
        output.as_slice()[1].outcome,
        CandidateOutcome::Rejected(refusal) if refusal.reason() == ComposeReason::QuoteNotFound
    ));
}

#[test]
fn window_detection_rebases_the_same_source_spans() {
    struct Detector;

    impl DetectPort for Detector {
        fn detect<'a>(
            &'a self,
            input: DetectInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
            Box::pin(async move {
                assert!(matches!(input.text, "Ana arrived." | "Lee departed."));
                input.complete(vec![DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(0, 3).unwrap(),
                    score: 0.8,
                }])
            })
        }
    }
    let schema = schema();
    let windows = plan(TEXT, ComposeWindowLimits::for_prompt(4, 1)).unwrap();
    let findings = block_on(detect_windows(
        &Detector,
        DetectInput {
            memory_id: MemoryId::NULL,
            text: TEXT,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: 2,
                max_findings: 2,
            },
        },
        &windows,
    ))
    .unwrap();
    let names = findings
        .value()
        .as_slice()
        .iter()
        .map(|hit| hit.span.slice(TEXT).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, ["Ana", "Lee"]);
}

/// The system schema's three detection groups, in their compiled order.
fn value_schema() -> AssertionSchema {
    let label = |id, key: &str, prompt: &str| DetectionLabel {
        id: DetectionLabelId(id),
        key: key.into(),
        prompt: prompt.into(),
        entity_type: None,
    };
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([
            DetectionLabelGroup {
                key: "measurements".into(),
                kind: LabelGroupKind::Quantity,
                labels: Box::new([label(0, "quantity", "quantity")]),
            },
            DetectionLabelGroup {
                key: "referents".into(),
                kind: LabelGroupKind::Entity,
                labels: Box::new([
                    label(1, "place", "named place"),
                    label(2, "thing", "named thing or product"),
                ]),
            },
            DetectionLabelGroup {
                key: "temporal".into(),
                kind: LabelGroupKind::TimeExpression,
                labels: Box::new([label(3, "time_expression", "date or time expression")]),
            },
        ]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 1024,
        },
    )
    .unwrap()
}

const QUANTITY: DetectionLabelId = DetectionLabelId(0);
const PLACE: DetectionLabelId = DetectionLabelId(1);
const THING: DetectionLabelId = DetectionLabelId(2);
const WHEN: DetectionLabelId = DetectionLabelId(3);

fn at(text: &str, quote: &str) -> Span {
    let start = text.find(quote).unwrap();
    Span::new(start as u32, (start + quote.len()) as u32).unwrap()
}

/// One memory from a domain: its text, the detector's labelled spans (a value
/// also scored under an entity label, as a classifier does), the composed
/// facts, and the value spans that must not be grounded as entities.
struct ValueCase {
    text: &'static str,
    detected: Vec<(DetectionLabelId, &'static str)>,
    facts: Vec<Value>,
    values: Vec<&'static str>,
}

fn value_fact(quote: &str, roles: Value, circumstances: Value, time: Value) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": "be", "definition": "have a stated value"},
        "roles": roles, "circumstances": circumstances, "polarity": "positive",
        "modality": "actual", "recurrence": "recurring", "basis": "stated", "links": [],
        "source": {"who": "unknown creator", "relayed_by": null}, "time": time,
    })
}

fn unstated() -> Value {
    json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null})
}

fn clock(value: &str, quote: &str) -> Value {
    json!({"value": value, "precision": "minute", "anchor": "stated clock time", "quote": quote})
}

fn value_cases() -> Vec<ValueCase> {
    vec![
        // Chat: a recurring meeting time and its correction.
        ValueCase {
            text: "Our team standup is at 9:30, not 9:00.",
            detected: vec![
                (PLACE, "9:30"),
                (WHEN, "9:30"),
                (PLACE, "9:00"),
                (WHEN, "9:00"),
            ],
            facts: vec![
                value_fact(
                    "Our team standup is at 9:30",
                    json!([{"role": "subject", "quote": "Our team standup"},
                           {"role": "object", "quote": "9:30"}]),
                    json!([]),
                    clock("T09:30", "9:30"),
                ),
                value_fact(
                    "not 9:00",
                    json!([{"role": "subject", "value": "Our team standup"}]),
                    json!([{"kind": "time", "quote": "9:00"}]),
                    clock("T09:00", "9:00"),
                ),
            ],
            values: vec!["9:30", "9:00"],
        },
        // Transaction: an invoice amount.
        ValueCase {
            text: "The invoice was 420 EUR.",
            detected: vec![(THING, "420 EUR"), (QUANTITY, "420 EUR")],
            facts: vec![value_fact(
                "The invoice was 420 EUR",
                json!([{"role": "subject", "quote": "The invoice"},
                       {"role": "object", "quote": "420 EUR"}]),
                json!([]),
                unstated(),
            )],
            values: vec!["420 EUR"],
        },
        // Sensor: a named probe, its reading and the clock time it is taken.
        ValueCase {
            text: "Probe T2 read 37.5 C at 06:15.",
            detected: vec![
                (THING, "Probe T2"),
                (THING, "37.5 C"),
                (QUANTITY, "37.5 C"),
                (PLACE, "06:15"),
                (WHEN, "at 06:15"),
            ],
            facts: vec![value_fact(
                "Probe T2 read 37.5 C at 06:15",
                json!([{"role": "subject", "quote": "Probe T2"},
                       {"role": "object", "quote": "37.5 C"}]),
                json!([]),
                clock("T06:15", "06:15"),
            )],
            values: vec!["37.5 C", "06:15"],
        },
        // Legal filing: a notice period.
        ValueCase {
            text: "The notice period is 30 days.",
            detected: vec![(PLACE, "30 days"), (QUANTITY, "30 days")],
            facts: vec![value_fact(
                "The notice period is 30 days",
                json!([{"role": "subject", "quote": "The notice period"}]),
                json!([{"kind": "length", "quote": "30 days"}]),
                unstated(),
            )],
            values: vec!["30 days"],
        },
    ]
}

struct ValueDetector<'a>(&'a ValueCase);

impl DetectPort for ValueDetector<'_> {
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
        Box::pin(async move {
            let text = self.0.text;
            input.complete(
                self.0
                    .detected
                    .iter()
                    .map(|&(label, quote)| DetectedMatch {
                        label,
                        span: at(text, quote),
                        score: 0.9,
                    })
                    .collect(),
            )
        })
    }
}

struct ValueComposer<'a>(&'a ValueCase);

impl ComposePort for ValueComposer<'_> {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        Box::pin(async move {
            let rows = if input.followup().is_some() {
                Vec::new()
            } else {
                self.0.facts.clone()
            };
            composition::decode(input, &json!({"assertions": rows}).to_string())
        })
    }
}

fn extract_values(case: &ValueCase) -> (DetectedSpans, ComposedAssertions) {
    let schema = value_schema();
    let (findings, composed) = block_on(extract_assertions(
        Some(&ValueDetector(case)),
        DetectInput {
            memory_id: MemoryId::NULL,
            text: case.text,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: 4,
                max_findings: 16,
            },
        },
        &ValueComposer(case),
        None,
        ExtractionPlan {
            compose: ComposeStageLimits {
                max_document_bytes: 8192,
                candidates: ComposeLimits {
                    max_candidates: 16,
                    max_roles: 32,
                },
            },
            windows: ComposeWindowLimits::for_prompt(4096, 1),
            timeout: Duration::from_secs(30),
        },
        |_| pending(),
    ))
    .unwrap();
    (findings.into_value(), composed.unwrap().into_value())
}

#[test]
fn times_dates_and_amounts_stay_values_and_never_ground_as_entities_in_any_domain() {
    use brain_core::nodes::assertion_derivation::{CandidateSlot, ProposedTime};
    use brain_core::time::TimePrecision;

    let schema = value_schema();
    let labels = schema.detection_labels();
    for case in value_cases() {
        let (findings, output) = extract_values(&case);
        let value_spans: Vec<Span> = case
            .values
            .iter()
            .map(|quote| at(case.text, quote))
            .collect();
        for finding in findings.as_slice() {
            assert!(
                labels.kind(finding.label) != Some(LabelGroupKind::Entity)
                    || !value_spans.contains(&finding.span),
                "{}: a value kept an entity finding: {finding:?}",
                case.text
            );
        }
        let mut times = Vec::new();
        let mut quantities = 0;
        for row in output.as_slice() {
            let CandidateOutcome::Decoded(candidate) = &row.outcome else {
                panic!("{}: {:?}", case.text, row.outcome);
            };
            for field in candidate.fields() {
                match field.value() {
                    CandidateSlot::Entity(entity) => {
                        let CandidateEntityRef::Finding(id) = entity.reference else {
                            continue;
                        };
                        let span = findings.get(id).unwrap().span;
                        assert!(
                            !value_spans.contains(&span),
                            "{}: {:?} grounded as an entity",
                            case.text,
                            span.slice(case.text)
                        );
                    }
                    CandidateSlot::Time(time) => {
                        let time: &ProposedTime = time;
                        if let Some(value) = time.value().value() {
                            times.push((value.to_owned(), time.value().precision()));
                        }
                    }
                    CandidateSlot::Quantity { .. } => quantities += 1,
                    CandidateSlot::Literal { text, .. } => assert!(
                        !case.values.contains(&text.as_ref()),
                        "{}: {text} stayed untyped in {:?}",
                        case.text,
                        field
                    ),
                    CandidateSlot::Assertion { .. } => {}
                }
            }
        }
        match case.text {
            "Our team standup is at 9:30, not 9:00." => assert_eq!(
                times,
                [
                    ("T09:30".to_owned(), TimePrecision::Minute),
                    ("T09:30".to_owned(), TimePrecision::Minute),
                    ("T09:00".to_owned(), TimePrecision::Minute),
                    ("T09:00".to_owned(), TimePrecision::Minute),
                ],
                "the role and the fact time both carry the clock time"
            ),
            "Probe T2 read 37.5 C at 06:15." => {
                assert_eq!(times, [("T06:15".to_owned(), TimePrecision::Minute)]);
                assert_eq!(quantities, 1);
                let named = output.as_slice().iter().any(|row| {
                    matches!(&row.outcome, CandidateOutcome::Decoded(candidate)
                        if candidate.fields().any(|field| matches!(field.value(),
                            CandidateSlot::Entity(entity) if matches!(entity.reference,
                                CandidateEntityRef::Finding(id)
                                    if findings.get(id).unwrap().span == at(case.text, "Probe T2")))))
                });
                assert!(named, "the named probe stays a referent");
            }
            _ => assert_eq!(quantities, 1, "{}", case.text),
        }
        // Replaying the same detections and composition writes the same result.
        assert_eq!(extract_values(&case), (findings, output), "{}", case.text);
    }
}
