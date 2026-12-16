use std::cell::{Cell, RefCell};
use std::future::pending;

use brain_core::nodes::assertion_derivation::{
    DetectReceipt, DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use futures_lite::future::{block_on, yield_now};
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;
use brain_core::nodes::StructuralSlot;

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

struct NamingComposer(Value);

impl ComposePort for NamingComposer {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        let reply = if input.followup().is_some() {
            json!({"assertions": [], "names": []})
        } else {
            self.0.clone()
        };
        Box::pin(async move { composition::decode(input, &reply.to_string()) })
    }
}

fn referent_schema() -> AssertionSchema {
    let label = |id, key: &str| DetectionLabel {
        id: DetectionLabelId(id),
        key: key.into(),
        prompt: format!("named {key}").into(),
        entity_type: None,
    };
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([
                label(0, "person"),
                label(1, "organization"),
                label(2, "thing"),
            ]),
        }]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 1024,
        },
    )
    .unwrap()
}

fn compose_named(text: &str, reply: Value) -> ComposedAssertions {
    let schema = referent_schema();
    let (_, composed) = block_on(extract_assertions(
        None,
        DetectInput {
            memory_id: MemoryId::NULL,
            text,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 8,
            },
        },
        &NamingComposer(reply),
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
    composed.unwrap().into_value()
}

fn named_entities(
    candidate: &AssertionCandidate,
) -> Vec<(StructuralSlot, Span, Option<DetectionLabelId>)> {
    candidate
        .fields()
        .filter_map(|field| match field.value() {
            brain_core::nodes::assertion_derivation::CandidateSlot::Entity(entity) => {
                match entity.reference {
                    CandidateEntityRef::Named(named) => {
                        Some((field.slot(), named.span, named.label))
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

#[test]
fn names_compose_marks_ground_inside_longer_phrases_with_their_referent_label() {
    // Ticket, clinical and contract text with no detector findings at all.
    let text = "The payments-api connection-pool leak was fixed. \
                Dr. Imani's follow-up plan starts Monday. \
                The Novum Ltd renewal clause expires.";
    let subject = |quote: &str, subject: Value| {
        let mut row = fact(quote, "");
        row["id"] = Value::Null;
        row["roles"] = json!([subject]);
        row
    };
    let reply = json!({
        "assertions": [
            subject(
                "The payments-api connection-pool leak was fixed",
                json!({"role": "subject", "quote": "The payments-api connection-pool leak"}),
            ),
            subject(
                "Dr. Imani's follow-up plan starts Monday",
                json!({"role": "subject", "quote": "Dr. Imani's follow-up plan"}),
            ),
            subject(
                "The Novum Ltd renewal clause expires",
                json!({"role": "subject", "value": "Novum Ltd"}),
            ),
        ],
        "questions": [],
        "names": [
            {"name": "payments-api", "kind": "thing"},
            {"name": "Dr. Imani", "kind": "Person"},
            {"name": "Novum Ltd", "kind": "organization"},
            {"name": "leak", "kind": "unknown-kind"},
            {"name": "Absent Name", "kind": "thing"},
        ],
    });
    use brain_core::nodes::StructuralSlot::{Qualifiers, Subject};
    let output = compose_named(text, reply);
    let span = |surface: &str| {
        let start = text.find(surface).unwrap() as u32;
        Span::new(start, start + surface.len() as u32).unwrap()
    };
    let rows: Vec<_> = output
        .as_slice()
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => named_entities(candidate),
            CandidateOutcome::Rejected(refusal) => panic!("{refusal:?}"),
        })
        .collect();
    assert_eq!(
        rows,
        [
            vec![
                (Qualifiers, span("payments-api"), Some(DetectionLabelId(2))),
                (Qualifiers, span("leak"), None),
            ],
            vec![(Qualifiers, span("Dr. Imani"), Some(DetectionLabelId(0)))],
            vec![(Subject, span("Novum Ltd"), Some(DetectionLabelId(1)))],
        ]
    );
    assert_eq!(output.names().len(), 4);
}
