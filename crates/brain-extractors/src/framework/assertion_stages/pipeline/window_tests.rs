//! A memory's windows are composed at once up to the composer's window
//! parallelism; what depends on them waits for all of them.

use std::cell::{Cell, RefCell};
use std::future::pending;

use brain_core::nodes::assertion_derivation::{
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use brain_llm::providers::limiter::ProviderSlots;
use futures_lite::future::{block_on, yield_now};
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

/// Five sentences; a one-token window budget makes each its own window.
const TEXT: &str = "Ana arrived. Lee departed. Kim stayed. Bo left. Cy ran.";
const WINDOWS: usize = 5;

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

/// One fact quoting `quote`, its first word the subject.
fn fact(quote: &str) -> Value {
    let name = quote.split(' ').next().unwrap();
    json!({
        "id": "model-local", "quote": quote, "predicate": {"base_form": "move", "definition": "change location", "symmetric": false},
        "roles": [{"role": "subject", "value": name}], "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": "unknown creator", "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// What one composition saw: when each call started and ended, relative to
/// the others.
#[derive(Default)]
struct Ledger {
    in_flight: Cell<usize>,
    peak: Cell<usize>,
    windows_done: Cell<usize>,
    /// Windows in flight and windows answered when the follow-up started.
    followup_started: Cell<Option<(usize, usize)>>,
    answered: RefCell<Vec<usize>>,
    deadlines: RefCell<Vec<Instant>>,
}

/// Answers window `i` of `WINDOWS` after `delay(i)` polls with one fact
/// quoting its sentence. `failing` answers its window with a provider fault.
/// `provider`, when given, is the key's call window every call waits for.
struct WindowComposer<'a> {
    parallelism: usize,
    delay: fn(usize) -> usize,
    failing: Option<usize>,
    ledger: &'a Ledger,
    provider: Option<&'a ProviderSlots>,
}

impl ComposePort for WindowComposer<'_> {
    fn window_parallelism(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.parallelism).unwrap()
    }

    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        Box::pin(async move {
            let _slot = match self.provider {
                Some(provider) => Some(provider.admit().await.unwrap()),
                None => None,
            };
            let ledger = self.ledger;
            ledger.deadlines.borrow_mut().push(input.deadline());
            if input.followup().is_some() {
                ledger
                    .followup_started
                    .set(Some((ledger.in_flight.get(), ledger.windows_done.get())));
                return composition::decode(input, &json!({"assertions": []}).to_string());
            }
            ledger.in_flight.set(ledger.in_flight.get() + 1);
            ledger
                .peak
                .set(ledger.peak.get().max(ledger.in_flight.get()));
            let span = input.window_span().unwrap();
            let index = sentence_spans(TEXT).position(|s| s == span).unwrap();
            for _ in 0..(self.delay)(index) {
                yield_now().await;
            }
            ledger.in_flight.set(ledger.in_flight.get() - 1);
            ledger.windows_done.set(ledger.windows_done.get() + 1);
            ledger.answered.borrow_mut().push(index);
            if self.failing == Some(index) {
                return Err(ComposeFailure::Unavailable);
            }
            let sentence = span.slice(TEXT).unwrap().trim_end_matches('.');
            composition::decode(input, &json!({"assertions": [fact(sentence)]}).to_string())
        })
    }
}

/// Finds "Cy ran." whole in the window that holds it, so its period stays
/// uncovered by the facts' quotes and the safety net runs once the windows
/// answer.
struct Detector;

impl DetectPort for Detector {
    fn detect<'a>(
        &'a self,
        input: DetectInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
        Box::pin(async move {
            let hits = input
                .text
                .find("Cy ran.")
                .map(|start| DetectedMatch {
                    label: DetectionLabelId(0),
                    span: Span::new(start as u32, start as u32 + 7).unwrap(),
                    score: 0.9,
                })
                .into_iter()
                .collect();
            input.complete(hits)
        })
    }
}

fn plan_settings() -> ExtractionPlan {
    plan_capped(16)
}

/// Windows of one sentence each, keeping at most `max_candidates` facts.
fn plan_capped(max_candidates: usize) -> ExtractionPlan {
    ExtractionPlan {
        compose: ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates,
                max_roles: 32,
            },
        },
        windows: ComposeWindowLimits::for_prompt(1, 1),
        timeout: Duration::from_secs(30),
    }
}

fn origin() -> MemoryOrigin<'static> {
    MemoryOrigin {
        source: None,
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
        known: brain_core::nodes::KnownProperties::none(),
        relations: brain_core::nodes::KnownRelations::none(),
        entities: brain_core::nodes::KnownEntities::none(),
        preceding: brain_core::nodes::PrecedingTurns::none(),
    }
}

async fn never_fires(remaining: Duration) {
    if !remaining.is_zero() {
        pending::<()>().await;
    }
}

/// Composes `TEXT` through `composer`, with the detector when `detected`.
async fn compose(
    composer: &WindowComposer<'_>,
    detected: bool,
) -> Result<ComposedAssertions, ComposeFailure> {
    compose_capped(composer, detected, plan_settings()).await
}

async fn compose_capped(
    composer: &WindowComposer<'_>,
    detected: bool,
    settings: ExtractionPlan,
) -> Result<ComposedAssertions, ComposeFailure> {
    let schema = schema();
    let (_, composed) = extract_assertions(
        detected.then_some(&Detector as &dyn DetectPort),
        DetectInput {
            memory_id: MemoryId::NULL,
            text: TEXT,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: WINDOWS,
                max_findings: 4,
            },
        },
        composer,
        origin(),
        settings,
        never_fires,
    )
    .await
    .unwrap();
    composed
        .map(StageOutput::into_value)
        .map_err(|error| error.reason())
}

fn composer<'a>(
    parallelism: usize,
    delay: fn(usize) -> usize,
    ledger: &'a Ledger,
) -> WindowComposer<'a> {
    WindowComposer {
        parallelism,
        delay,
        failing: None,
        ledger,
        provider: None,
    }
}

fn steady(_: usize) -> usize {
    3
}

/// The first window answers last.
fn reversed(index: usize) -> usize {
    (WINDOWS - index) * 4
}

#[test]
fn every_compose_window_and_followup_share_one_deadline() {
    for parallelism in 1..=WINDOWS {
        let ledger = Ledger::default();
        let output = block_on(compose(&composer(parallelism, reversed, &ledger), true)).unwrap();
        assert_eq!(output.as_slice().len(), WINDOWS);
        let deadlines = ledger.deadlines.borrow();
        assert_eq!(deadlines.len(), WINDOWS + 1);
        assert!(deadlines.iter().all(|deadline| *deadline == deadlines[0]));
    }
}

#[test]
fn settled_detection_and_composition_share_the_attempt_deadline() {
    struct RecordingDetector {
        deadline: Cell<Option<Instant>>,
        detector: Detector,
    }

    impl DetectPort for RecordingDetector {
        fn detect<'a>(
            &'a self,
            input: DetectInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
            self.deadline.set(Some(input.deadline));
            self.detector.detect(input)
        }
    }

    let schema = schema();
    let ledger = Ledger::default();
    let detector = RecordingDetector {
        deadline: Cell::new(None),
        detector: Detector,
    };
    let settings = plan_settings();
    let (findings, composed) = block_on(extract_with_settled_detection(
        Some(&detector),
        DetectInput {
            memory_id: MemoryId::pack(1, 1, 1),
            text: TEXT,
            schema: &schema,
            deadline: Instant::now() + settings.timeout.saturating_mul(2),
            limits: DetectLimits {
                max_group_windows: WINDOWS,
                max_findings: WINDOWS,
            },
        },
        &composer(WINDOWS, reversed, &ledger),
        origin(),
        settings,
        never_fires,
        None,
    ))
    .unwrap();
    assert_eq!(findings.value().as_slice().len(), 1);
    assert_eq!(composed.unwrap().value().as_slice().len(), WINDOWS);
    let attempts = ledger.deadlines.borrow();
    assert_eq!(attempts.len(), WINDOWS + 1);
    assert!(attempts
        .iter()
        .all(|deadline| Some(*deadline) == detector.deadline.get()));
}

#[test]
fn the_plan_gives_every_sentence_its_own_window() {
    assert_eq!(
        plan(TEXT, ComposeWindowLimits::for_prompt(1, 1))
            .unwrap()
            .len(),
        WINDOWS
    );
}

#[test]
fn a_memorys_windows_are_composed_at_once_up_to_the_composers_parallelism() {
    for (parallelism, peak) in [(3, 3), (8, WINDOWS)] {
        let ledger = Ledger::default();
        let composed = block_on(compose(&composer(parallelism, steady, &ledger), false)).unwrap();
        assert_eq!(ledger.peak.get(), peak, "parallelism {parallelism}");
        assert_eq!(composed.as_slice().len(), WINDOWS);
    }
}

#[test]
fn a_composer_allowing_one_window_composes_them_one_after_another() {
    let ledger = Ledger::default();
    block_on(compose(&composer(1, reversed, &ledger), false)).unwrap();
    assert_eq!(ledger.peak.get(), 1);
    assert_eq!(*ledger.answered.borrow(), [0, 1, 2, 3, 4]);
}

#[test]
fn windows_answering_out_of_order_compose_what_a_sequential_pass_composes() {
    let sequential = Ledger::default();
    let one_by_one = block_on(compose(&composer(1, reversed, &sequential), true)).unwrap();
    let concurrent = Ledger::default();
    let at_once = block_on(compose(&composer(WINDOWS, reversed, &concurrent), true)).unwrap();
    assert_eq!(*concurrent.answered.borrow(), [4, 3, 2, 1, 0]);
    assert_eq!(at_once, one_by_one);
    let quotes: Vec<_> = at_once
        .as_slice()
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => match candidate.parts().span {
                CitationRef::Text(span) => span.slice(TEXT).unwrap(),
                CitationRef::Finding(id) => panic!("finding {id:?}"),
            },
            CandidateOutcome::Rejected(refusal) => panic!("rejected: {refusal:?}"),
        })
        .collect();
    assert_eq!(
        quotes,
        [
            "Ana arrived",
            "Lee departed",
            "Kim stayed",
            "Bo left",
            "Cy ran"
        ]
    );
}

#[test]
fn a_memory_over_its_fact_cap_keeps_its_first_windows_whatever_order_they_answer_in() {
    let capped = |parallelism| {
        let ledger = Ledger::default();
        let composed = block_on(compose_capped(
            &composer(parallelism, reversed, &ledger),
            false,
            plan_capped(3),
        ))
        .unwrap();
        (composed, ledger.answered.into_inner())
    };
    let (at_once, answered) = capped(WINDOWS);
    let (one_by_one, _) = capped(1);
    assert_eq!(answered, [4, 3, 2, 1, 0]);
    assert_eq!(at_once, one_by_one);
    let kept: Vec<_> = at_once
        .as_slice()
        .iter()
        .map(|row| row.ordinal / COMPOSE_ORDINAL_STRIDE)
        .collect();
    assert_eq!(kept, [0, 1, 2]);
}

#[test]
fn the_safety_net_starts_only_after_every_window_answered() {
    let ledger = Ledger::default();
    block_on(compose(&composer(WINDOWS, reversed, &ledger), true)).unwrap();
    assert_eq!(ledger.followup_started.get(), Some((0, WINDOWS)));
}

#[test]
fn a_failed_window_is_recorded_alone_and_the_other_windows_still_commit() {
    let run = |parallelism| {
        let ledger = Ledger::default();
        let failing = WindowComposer {
            failing: Some(2),
            ..composer(parallelism, reversed, &ledger)
        };
        let composed = block_on(compose(&failing, false)).unwrap();
        (composed, ledger.windows_done.get())
    };
    let (at_once, answered) = run(WINDOWS);
    let (one_by_one, _) = run(1);
    assert_eq!(answered, WINDOWS);
    assert_eq!(at_once.as_slice().len(), WINDOWS - 1);
    assert_eq!(at_once, one_by_one);
    assert!(format!("{at_once:?}").contains("window: 2"));
}

#[test]
fn every_window_failing_fails_the_composition_with_each_window_named() {
    struct Down;

    impl ComposePort for Down {
        fn window_parallelism(&self) -> NonZeroUsize {
            NonZeroUsize::new(WINDOWS).unwrap()
        }

        fn compose<'a>(
            &'a self,
            _: ComposeInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
            Box::pin(async { Err(ComposeFailure::Unavailable) })
        }
    }

    let schema = schema();
    let (_, composed) = block_on(extract_assertions(
        None,
        DetectInput {
            memory_id: MemoryId::NULL,
            text: TEXT,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: WINDOWS,
                max_findings: 4,
            },
        },
        &Down,
        origin(),
        plan_settings(),
        never_fires,
    ))
    .unwrap();
    let (reason, windows) = composed.unwrap_err().into_parts();
    assert_eq!(reason, ComposeFailure::Unavailable);
    assert_eq!(
        windows.iter().map(|row| row.window).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
}

#[test]
fn the_providers_call_window_bounds_every_memorys_windows_together() {
    let provider = ProviderSlots::fixed(3);
    let shared = Ledger::default();
    let memory = || WindowComposer {
        provider: Some(&provider),
        ..composer(WINDOWS, steady, &shared)
    };
    let (first, second) = (memory(), memory());
    let (a, b) = block_on(futures_util::future::join(
        compose(&first, false),
        compose(&second, false),
    ));
    assert_eq!(a.unwrap().as_slice().len(), WINDOWS);
    assert_eq!(b.unwrap().as_slice().len(), WINDOWS);
    assert_eq!(shared.peak.get(), 3);
    assert_eq!(shared.windows_done.get(), 2 * WINDOWS);
}
