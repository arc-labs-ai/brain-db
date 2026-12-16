use std::cell::{Cell, RefCell};
use std::future::pending;

use brain_core::nodes::assertion_derivation::{
    CandidateSlot, DetectReceipt, DetectionLabel, DetectionLabelGroup, DetectionLabelId,
    SchemaViewLimits,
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

/// Grounds one composed fact quoting all of `text`, whose subject quotes
/// `subject` and, when given, names its referent `name`, against detections
/// of `detected`. Renders each role as `slot=text` for a detected entity,
/// `slot#name` for a named entity no detection spells, or `slot:'text'` for
/// a literal.
fn ground_subject(text: &str, subject: &str, name: Option<&str>, detected: &[&str]) -> Vec<String> {
    let schema = schema();
    let deadline = Instant::now() + Duration::from_secs(30);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 8,
        },
    }
    .complete(
        detected
            .iter()
            .map(|found| {
                let start = text.find(found).unwrap() as u32;
                DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(start, start + found.len() as u32).unwrap(),
                    score: 0.9,
                }
            })
            .collect(),
    )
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
    let mut composed = fact(text, "unused");
    composed["roles"] = match name {
        Some(name) => json!([{"role": "subject", "quote": subject, "name": name}]),
        None => json!([{"role": "subject", "quote": subject}]),
    };
    let mut rows = composition::decode(input, &json!({"assertions": [composed]}).to_string())
        .unwrap()
        .into_value()
        .into_candidates()
        .into_vec();
    ground::bind(&input, findings.value(), &mut rows, 32);
    let CandidateOutcome::Decoded(candidate) = &rows[0].outcome else {
        panic!("{rows:?}");
    };
    candidate
        .parts()
        .roles
        .iter()
        .map(|role| match role.value() {
            CandidateSlot::Entity(entity) => match entity.reference {
                CandidateEntityRef::Finding(id) => {
                    let span = findings.value().get(id).unwrap().span;
                    format!("{:?}={}", role.slot(), span.slice(text).unwrap())
                }
                CandidateEntityRef::Named(_) => {
                    format!("{:?}#{}", role.slot(), entity.resolved_name().unwrap())
                }
                CandidateEntityRef::Source(_) => panic!("{entity:?}"),
            },
            CandidateSlot::Literal { text, .. } => format!("{:?}:'{text}'", role.slot()),
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn a_role_the_composer_names_holds_that_referent_in_any_domain_and_language() {
    for (text, subject, name, detected, expected) in [
        // The detector spells the name: the role holds the detected entity.
        (
            "Our team standup is at 9:30.",
            "Our team standup",
            "team standup",
            &["team standup"][..],
            &["Subject=team standup"][..],
        ),
        (
            "Patient's lisinopril was stopped.",
            "Patient's lisinopril",
            "lisinopril",
            &["lisinopril"][..],
            &["Subject=lisinopril"][..],
        ),
        (
            "Defendant Northwind Holdings filed a motion.",
            "Defendant Northwind Holdings",
            "Northwind Holdings",
            &["Northwind Holdings"][..],
            &["Subject=Northwind Holdings"][..],
        ),
        // A determiner and a modifier around the name.
        (
            "The new Atlas dashboard is down.",
            "The new Atlas dashboard",
            "Atlas dashboard",
            &["Atlas dashboard"][..],
            &["Subject=Atlas dashboard"][..],
        ),
        // No detection spells the name: the role holds the named entity.
        (
            "service auth-gateway restarted at 03:12",
            "service auth-gateway",
            "auth-gateway",
            &[][..],
            &["Subject#auth-gateway"][..],
        ),
        (
            "Your Q3 invoice is overdue.",
            "Your Q3 invoice",
            "Q3 invoice",
            &[][..],
            &["Subject#Q3 invoice"][..],
        ),
        // A resolved name the text never spells; a detected name inside the
        // quote stays a referent qualifier.
        (
            "I won my first video game tournament last week.",
            "my first video game tournament",
            "Nate’s first video game tournament",
            &["video game tournament"][..],
            &[
                "Subject#Nate’s first video game tournament",
                "Qualifiers=video game tournament",
            ][..],
        ),
        // Other languages and word orders.
        (
            "हमारी टीम की स्टैंडअप 9:30 बजे है।",
            "हमारी टीम की स्टैंडअप",
            "टीम की स्टैंडअप",
            &["टीम"][..],
            &["Subject#टीम की स्टैंडअप", "Qualifiers=टीम"][..],
        ),
        (
            "La réunion de l'équipe commence à 9h.",
            "La réunion de l'équipe",
            "réunion de l'équipe",
            &[][..],
            &["Subject#réunion de l'équipe"][..],
        ),
    ] {
        assert_eq!(
            ground_subject(text, subject, Some(name), detected),
            expected,
            "{text}"
        );
    }
}

#[test]
fn a_quote_naming_its_own_referent_never_collapses_to_a_name_inside_it() {
    for (text, subject, name, detected, expected) in [
        (
            "The CEO of Fabrikam resigned.",
            "The CEO of Fabrikam",
            Some("Fabrikam’s CEO"),
            &["Fabrikam"][..],
            &["Subject#Fabrikam’s CEO", "Qualifiers=Fabrikam"][..],
        ),
        (
            "The Atlas dashboard is down.",
            "The Atlas dashboard",
            Some("Atlas dashboard"),
            &["Atlas"][..],
            &["Subject#Atlas dashboard", "Qualifiers=Atlas"][..],
        ),
        // Unnamed words stay words, with every name inside them.
        (
            "Ward 4 nurses noted a fever.",
            "Ward 4 nurses",
            None,
            &["Ward 4"][..],
            &["Subject:'Ward 4 nurses'", "Qualifiers=Ward 4"][..],
        ),
        (
            "Aspirin plus metformin was prescribed.",
            "Aspirin plus metformin",
            None,
            &["Aspirin", "metformin"][..],
            &[
                "Subject:'Aspirin plus metformin'",
                "Qualifiers=Aspirin",
                "Qualifiers=metformin",
            ][..],
        ),
    ] {
        assert_eq!(
            ground_subject(text, subject, name, detected),
            expected,
            "{text}"
        );
    }
}
