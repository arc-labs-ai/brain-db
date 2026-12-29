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
use brain_core::nodes::StructuralSlot;

const TEXT: &str = "Ana arrived. Lee departed.";

#[test]
fn a_name_never_spells_inside_another_by_splitting_a_character() {
    assert!(!super::spells_inside("Dr. Jose\u{301} Ruiz", "Jose"));
    assert!(super::spells_inside(
        "Dr. Jose\u{301} Ruiz",
        "Jose\u{301} Ruiz"
    ));
    assert!(!super::spells_inside("👩‍💻 team", "👩"));
}

/// One referent label, for things: grounding is judged apart from the
/// evidence a person's name needs.
fn schema() -> AssertionSchema {
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "thing".into(),
                prompt: "named thing or product".into(),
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
        "id": "model-local", "quote": quote, "predicate": {"base_form": "move", "definition": "change location", "symmetric": false},
        "roles": [{"role": "subject", "value": name}], "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": "unknown creator", "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

struct ScriptedDetector<'a> {
    started: &'a Cell<bool>,
    result: Option<Result<(), DetectFailure>>,
    /// Polls that stay pending before the result, so a detection can settle
    /// after composition's requests have answered.
    late_by: usize,
}

impl DetectPort for ScriptedDetector<'_> {
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
        Box::pin(async move {
            self.started.set(true);
            for _ in 0..self.late_by {
                yield_now().await;
            }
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
    run_detected(result, 0, all_cited, budget, observation)
}

/// A detection that never settles meets its deadline at once; every other
/// timer stays pending.
fn run_detected(
    result: Option<Result<(), DetectFailure>>,
    late_by: usize,
    all_cited: bool,
    budget: usize,
    observation: Option<ExtractionObservation<'_>>,
) -> (DetectedSpans, ComposedAssertions, Vec<ComposeCall>) {
    let schema = schema();
    let started = Cell::new(false);
    let detect_within = if result.is_some() {
        Duration::from_secs(30)
    } else {
        Duration::ZERO
    };
    let detector = ScriptedDetector {
        started: &started,
        result,
        late_by,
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
            deadline: Instant::now() + detect_within,
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 2,
            },
        },
        &composer,
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
        |remaining: Duration| async move {
            if !remaining.is_zero() {
                pending::<()>().await;
            }
        },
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
fn a_detection_settling_after_composition_still_reaches_the_safety_net_and_grounding() {
    let (findings, output, calls) = run_detected(Some(Ok(())), 8, false, 4096, None);
    assert_eq!(calls.len(), 2, "the late findings start the safety net");
    assert_eq!(calls[0].1, [], "the window request did not wait for them");
    assert_eq!(calls[1].1, [Span::new(13, 16).unwrap()]);
    assert_eq!(
        findings.as_slice().len(),
        2,
        "the findings reach the receipt"
    );
    assert_eq!(output.receipt_rows(&findings).unwrap().used().len(), 2);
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
    // The composer's uncited "LEE" is the memory's own "Lee": the role is
    // grounded at the detected name, not kept as the composer's spelling.
    assert!(
        matches!(
            entity.reference,
            brain_core::nodes::assertion_derivation::CandidateEntityRef::Finding(_)
        ),
        "{entity:?}"
    );
    assert_eq!(entity.resolved_name(), None);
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
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
    total["circumstances"] = json!([{"kind": "quantity", "quote": "20 seats",
        "quantity": exact_amount("20", "seats", None)}]);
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
    subset["circumstances"] = json!([{"kind": "quantity", "quote": "5 seats",
        "quantity": exact_amount("5", "seats", None)}]);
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
fn a_followup_fact_with_an_invalid_time_is_admitted_with_its_time_degraded() {
    let text = "Acme Corp agreed to renew; Neria Chen signed it on March 3.";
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
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
    let prior = composition::decode(
        input,
        &json!({"assertions": [fact("Acme Corp agreed to renew", "Acme Corp")]}).to_string(),
    )
    .unwrap()
    .into_value();
    let followup = ComposeInput {
        followup: Some(Followup {
            prior: prior.as_slice(),
            targets: &[],
        }),
        ..input
    };
    let mut signed = fact("Neria Chen signed it on March 3", "Neria Chen");
    signed["time"] = json!({"value": "--03-03", "precision": "day", "anchor": "signing date", "quote": "March 3", "rule": null});
    let output = composition::decode(followup, &json!({"assertions": [signed]}).to_string())
        .unwrap()
        .into_value();
    let CandidateOutcome::Decoded(candidate) = &output.as_slice()[0].outcome else {
        panic!("{output:?}");
    };
    assert_eq!(candidate.parts().roles.len(), 1);
    let time = candidate
        .fields()
        .find_map(|field| match field.value() {
            brain_core::nodes::assertion_derivation::CandidateSlot::Time(time) => {
                Some(time.value())
            }
            _ => None,
        })
        .unwrap();
    assert_eq!((time.text(), time.value()), (Some("March 3"), None));
    let diagnostic = output.diagnostics()[0];
    assert_eq!(
        diagnostic.kind,
        brain_core::nodes::assertion_derivation::AdmissionDiagnosticKind::TimeInvalidEdtf
    );
    assert_eq!(diagnostic.path.unwrap().to_string(), "facts[0].time.value");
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
        &output.as_slice()[1].outcome,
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
    ground_fact(text, subject, name, None, detected).0
}

/// Grounds one composed fact over `text` whose subject role quotes `subject`
/// with the composer's `name`, stating a single value of `property` when
/// given; renders the roles as [`ground_subject`] does, with the fact's
/// grounded property name.
fn ground_fact(
    text: &str,
    subject: &str,
    name: Option<&str>,
    property: Option<&str>,
    detected: &[&str],
) -> (Vec<String>, Option<String>) {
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
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
        Some(name) => {
            json!([{"role": "subject", "quote": subject, "description": null, "name": name, "kind": ""}])
        }
        None => json!([{"role": "subject", "quote": subject, "description": null}]),
    };
    if let Some(property) = property {
        composed["property"] = json!({"name": property, "values": "one", "known": null});
    }
    let mut rows = composition::decode(input, &json!({"assertions": [composed]}).to_string())
        .unwrap()
        .into_value()
        .into_candidates()
        .into_vec();
    ground::bind(
        &input,
        findings.value(),
        &[],
        &ground::Deixis::new(input.memory_text(), Vec::new()),
        &mut rows,
        32,
    );
    let CandidateOutcome::Decoded(candidate) = &rows[0].outcome else {
        panic!("{rows:?}");
    };
    let roles = candidate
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
                CandidateEntityRef::Source(_)
                | CandidateEntityRef::Described(_)
                | CandidateEntityRef::Open(_)
                | CandidateEntityRef::Group(_) => panic!("{entity:?}"),
            },
            CandidateSlot::Literal { text, .. } => format!("{:?}:'{text}'", role.slot()),
            other => panic!("{other:?}"),
        })
        .collect();
    let property = candidate
        .parts()
        .property
        .as_ref()
        .map(|property| property.name().to_owned());
    (roles, property)
}

#[test]
fn a_value_of_a_description_is_held_by_the_one_named_referent_its_quote_holds_in_any_domain() {
    for (text, subject, name, property, detected, roles, filed) in [
        // Two tenants' notice periods stay two cells: each is held by its unit.
        (
            "The tenant in Unit 2 must give 60 days notice.",
            "The tenant in Unit 2",
            "tenant",
            "notice period",
            &["Unit 2"][..],
            &["Subject=Unit 2"][..],
            "tenant notice period",
        ),
        (
            "Our contract with Dataloop is billed at $15 per seat.",
            "Our contract with Dataloop",
            "contract",
            "price per seat",
            &["Dataloop"][..],
            &["Subject=Dataloop"][..],
            "contract price per seat",
        ),
        // A property name that already says what the value is of keeps it.
        (
            "The on-call owner for Search Cluster is Priya.",
            "The on-call owner for Search Cluster",
            "on-call owner",
            "on-call owner",
            &["Search Cluster"][..],
            &["Subject=Search Cluster"][..],
            "on-call owner",
        ),
    ] {
        assert_eq!(
            ground_fact(text, subject, Some(name), Some(property), detected),
            (
                roles.iter().map(|role| (*role).to_owned()).collect(),
                Some(filed.to_owned())
            ),
            "{text}"
        );
    }
}

#[test]
fn a_description_keeps_its_value_when_its_quote_names_no_single_holder_or_it_is_a_name() {
    for (text, subject, name, property, detected, roles, filed) in [
        // Two named parties: the description belongs to neither alone.
        (
            "The contract between Acme and Globex is worth $9,000.",
            "The contract between Acme and Globex",
            "contract",
            Some("contract value"),
            &["Acme", "Globex"][..],
            &["Subject#contract", "Qualifiers=Acme", "Qualifiers=Globex"][..],
            Some("contract value"),
        ),
        // No named referent in the quote.
        (
            "The patient weighs 82 kg.",
            "The patient",
            "patient",
            Some("weight"),
            &[][..],
            &["Subject#patient"][..],
            Some("weight"),
        ),
        // A fact stating no property value keeps its subject.
        (
            "The tenant in Unit 2 moved out.",
            "The tenant in Unit 2",
            "tenant",
            None,
            &["Unit 2"][..],
            &["Subject#tenant", "Qualifiers=Unit 2"][..],
            None,
        ),
        // A name the text marks as one is no description.
        (
            "The Harbor Lease for Unit 9 runs at $2,100 per month.",
            "The Harbor Lease for Unit 9",
            "Harbor Lease",
            Some("monthly rent"),
            &["Unit 9"][..],
            &["Subject#Harbor Lease", "Qualifiers=Unit 9"][..],
            Some("monthly rent"),
        ),
    ] {
        assert_eq!(
            ground_fact(text, subject, Some(name), property, detected),
            (
                roles.iter().map(|role| (*role).to_owned()).collect(),
                filed.map(str::to_owned)
            ),
            "{text}"
        );
    }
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
            "I won my first table game tournament last week.",
            "my first table game tournament",
            "Velk’s first table game tournament",
            &["table game tournament"][..],
            &[
                "Subject#Velk’s first table game tournament",
                "Qualifiers=table game tournament",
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
        "id": null, "quote": quote, "predicate": {"base_form": "be", "definition": "have a stated value", "symmetric": false},
        "roles": roles, "circumstances": circumstances, "polarity": "positive",
        "modality": "actual", "recurrence": "recurring", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": "unknown creator", "relayed_by": null}, "time": time,
    })
}

/// The composer's typed reading of an exact amount: Brain types a filler as a
/// quantity only from this reading, never from the quote's words.
fn exact_amount(value: &str, unit: &str, duration: Option<&str>) -> Value {
    json!({"value": value, "high": null, "unit": unit, "bound": "exact", "property": null, "duration": duration})
}

fn unstated() -> Value {
    json!({"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null})
}

fn clock(value: &str, quote: &str) -> Value {
    json!({"value": value, "precision": "minute", "anchor": "stated clock time", "quote": quote, "rule": null})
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
                    json!([{"role": "subject", "quote": "Our team standup", "description": null},
                           {"role": "object", "quote": "9:30", "description": null}]),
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
                json!([{"role": "subject", "quote": "The invoice", "description": null},
                       {"role": "object", "quote": "420 EUR",
                        "quantity": exact_amount("420", "EUR", None)}]),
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
                json!([{"role": "subject", "quote": "Probe T2", "description": null},
                       {"role": "object", "quote": "37.5 C",
                        "quantity": exact_amount("37.5", "C", None)}]),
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
                json!([{"role": "subject", "quote": "The notice period", "description": null}]),
                json!([{"kind": "length", "quote": "30 days",
                         "quantity": exact_amount("30", "days", Some("P30D"))}]),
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
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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

/// A composer whose reply decoding faults: the decoder panics on the reply.
struct FaultingDecoder;

impl ComposePort for FaultingDecoder {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        Box::pin(async move {
            input.locate_and_validate(|| -> Result<StageOutput<ComposedAssertions>, _> {
                panic!("decoder fault on a composer reply")
            })
        })
    }
}

fn compose_through(composer: &dyn ComposePort, text: &str) -> AttemptOutput {
    let schema = referent_schema();
    block_on(extract_assertions(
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
        composer,
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
    .unwrap()
}

#[test]
fn a_decoder_fault_on_a_composer_reply_fails_the_compose_as_invalid_output_and_the_thread_keeps_composing(
) {
    let (_, faulted) = compose_through(&FaultingDecoder, TEXT);
    assert_eq!(
        faulted.map(|_| ()).map_err(|error| error.reason()),
        Err(ComposeFailure::InvalidOutput)
    );
    let (_, composed) = compose_through(
        &NamingComposer(json!({"assertions": [], "names": []})),
        TEXT,
    );
    assert!(composed.is_ok(), "the same thread composes the next reply");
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
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
                json!({"role": "subject", "quote": "The payments-api connection-pool leak", "description": null}),
            ),
            subject(
                "Dr. Imani's follow-up plan starts Monday",
                json!({"role": "subject", "quote": "Dr. Imani's follow-up plan", "description": null}),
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

/// Grounds one composed fact whose roles are `roles` over `text`, written by
/// `creator` when there is one, and renders each role as `Slot=detected`,
/// `Slot#named`, `Slot@Creator` for the memory's creator, or `Slot:'literal'`.
fn ground_roles(text: &str, creator: Option<&str>, roles: Value, detected: &[&str]) -> Vec<String> {
    use brain_core::nodes::assertion_derivation::CandidateSourceRole;
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{SourceContext, SourceContextParts};

    let schema = schema();
    let deadline = Instant::now() + Duration::from_secs(30);
    let source = creator.map(|creator| {
        SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(SourceIdentity::new(creator.into()).unwrap()),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            text,
        )
        .unwrap()
    });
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
        MemoryOrigin {
            source: source.as_ref(),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
    composed["roles"] = roles;
    let mut rows = composition::decode(input, &json!({"assertions": [composed]}).to_string())
        .unwrap()
        .into_value()
        .into_candidates()
        .into_vec();
    ground::bind(
        &input,
        findings.value(),
        &[],
        &ground::Deixis::new(input.memory_text(), Vec::new()),
        &mut rows,
        32,
    );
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
                CandidateEntityRef::Source(CandidateSourceRole::Creator) => {
                    format!("{:?}@Creator", role.slot())
                }
                CandidateEntityRef::Source(other) => format!("{:?}@{other:?}", role.slot()),
                CandidateEntityRef::Described(_)
                | CandidateEntityRef::Open(_)
                | CandidateEntityRef::Group(_) => {
                    panic!("{entity:?}")
                }
            },
            CandidateSlot::Literal { text, .. } => format!("{:?}:'{text}'", role.slot()),
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn a_first_person_kin_role_named_as_the_creator_binds_to_the_creator_in_any_domain() {
    for (text, creator, kin, first_person) in [
        ("My sister Leah moved to Denver.", "Ana", "Leah", "My"),
        (
            "My manager Tom approved the deploy.",
            "Priya Nair",
            "Tom",
            "My",
        ),
        ("मेरी बहन लीला दिल्ली गई।", "अना", "लीला", "मेरी"),
    ] {
        let roles = json!([
            {"role": "subject", "quote": kin, "description": null, "name": kin, "kind": ""},
            {"role": "object", "quote": first_person, "description": null, "name": creator, "kind": ""},
        ]);
        assert_eq!(
            ground_roles(text, Some(creator), roles, &[kin]),
            [format!("Subject={kin}"), "Object@Creator".to_owned()],
            "{text}"
        );
    }
}

#[test]
fn a_first_person_role_without_a_creator_binds_no_one_and_keeps_its_words() {
    let roles = json!([
        {"role": "subject", "quote": "Leah", "description": null, "name": "Leah", "kind": ""},
        {"role": "object", "quote": "My", "description": null},
    ]);
    assert_eq!(
        ground_roles("My sister Leah moved to Denver.", None, roles, &["Leah"]),
        ["Subject=Leah", "Object:'My'"]
    );
}
