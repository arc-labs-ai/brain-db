//! Each role a memory's first composition cannot place is counted once:
//! re-asked, then resolved by the committed further composition, or kept
//! open in its fact.

use std::future::pending;

use brain_core::derivation_timing::{unresolved_pro_forms, UnresolvedProForm};
use brain_core::nodes::assertion_derivation::{
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use futures_lite::future::block_on;
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

fn tally(reasked: usize, resolved: usize, opened: usize) -> UnresolvedTally {
    UnresolvedTally {
        reasked,
        resolved,
        opened,
    }
}

#[test]
fn a_committed_reask_counts_what_it_resolved_and_what_it_keeps_open() {
    // Ward note: "She" and "them" both placed on the re-ask.
    assert_eq!(UnresolvedTally::of(2, Some(0)), tally(2, 2, 0));
    // Incident log: three re-asked, one still unplaced.
    assert_eq!(UnresolvedTally::of(3, Some(1)), tally(3, 2, 1));
    // A further composition that leaves more than it was asked about resolves
    // none and keeps open every role it leaves unplaced.
    assert_eq!(UnresolvedTally::of(1, Some(2)), tally(1, 0, 2));
}

#[test]
fn an_unusable_reask_counts_the_first_compositions_open_roles() {
    // Legal brief and retail order note.
    assert_eq!(UnresolvedTally::of(2, None), tally(2, 0, 2));
    assert_eq!(UnresolvedTally::of(1, None), tally(1, 0, 1));
}

#[test]
fn a_memory_with_nothing_unresolved_counts_nothing() {
    assert_eq!(UnresolvedTally::of(0, None), UnresolvedTally::default());
    // Composed again for a misfiled object only.
    assert_eq!(UnresolvedTally::of(0, Some(0)), UnresolvedTally::default());
}

/// A composer answering a memory's first composition with `first` and every
/// later one with `again`.
struct ReaskedComposer {
    first: Value,
    again: Value,
    calls: std::cell::Cell<usize>,
}

impl ComposePort for ReaskedComposer {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        let reply = if input.followup().is_some() {
            json!({"assertions": []})
        } else {
            let calls = self.calls.get();
            self.calls.set(calls + 1);
            if calls == 0 {
                self.first.clone()
            } else {
                self.again.clone()
            }
        };
        Box::pin(async move { composition::decode(input, &reply.to_string()) })
    }
}

fn schema() -> AssertionSchema {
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

fn compose(composer: &ReaskedComposer, text: &str) -> ComposedAssertions {
    let schema = schema();
    let composed = block_on(extract_assertions(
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
    .1
    .unwrap();
    composed.into_value()
}

/// Whether a decoded fact holds `words` as a role kept open under no key.
fn keeps_open(output: &ComposedAssertions, words: &str, text: &str) -> bool {
    output.as_slice().iter().any(|row| match &row.outcome {
        CandidateOutcome::Decoded(candidate) => candidate.fields().any(|field| {
            matches!(field.value(), CandidateSlot::Entity(entity)
                if matches!(&entity.reference, CandidateEntityRef::Open(open)
                    if open.key().is_none()
                        && open.span().and_then(|span| span.slice(text).ok()) == Some(words)))
        }),
        CandidateOutcome::Rejected(_) => false,
    })
}

/// One memory whose action's object is a pro-form, with the named actor and
/// the referent the object stands in for.
struct Case {
    text: &'static str,
    quote: &'static str,
    actor: (&'static str, &'static str),
    words: &'static str,
    referent: &'static str,
}

const CASES: [Case; 2] = [
    // Service log.
    Case {
        text: "payments-api failed its health check. Kestrel Ops restarted it.",
        quote: "Kestrel Ops restarted it",
        actor: ("Kestrel Ops", "organization"),
        words: "it",
        referent: "payments-api",
    },
    // Court docket.
    Case {
        text: "The settlement motion reached the clerk. Counsel Ibarra withdrew it.",
        quote: "Counsel Ibarra withdrew it",
        actor: ("Counsel Ibarra", "person"),
        words: "it",
        referent: "settlement motion",
    },
];

impl Case {
    fn reply(&self, name: Option<&str>) -> Value {
        let mut object = json!({"role": "object", "quote": self.words, "description": null, "ref": "pro_form", "identity": "known"});
        if let Some(name) = name {
            object["name"] = json!(name);
            object["kind"] = json!("thing");
        }
        let (actor, kind) = self.actor;
        json!({"assertions": [{
            "id": null, "quote": self.quote,
            "predicate": {"base_form": "report", "definition": "state or describe", "symmetric": false},
            "roles": [
                {"role": "subject", "quote": actor, "name": actor, "description": null, "kind": kind, "ref": "named", "identity": "known"},
                object,
            ],
            "circumstances": [], "polarity": "positive",
            "modality": "actual", "recurrence": "single", "property": null, "basis": "stated",
            "links": [], "value_time": null, "source": {"who": null, "relayed_by": null},
            "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
        }]})
    }
}

/// The re-asked and resolved counters.
fn counts() -> [u64; 2] {
    [UnresolvedProForm::Reasked, UnresolvedProForm::Resolved].map(unresolved_pro_forms)
}

#[test]
fn reasked_pro_forms_advance_the_resolved_counter_or_stay_open_in_each_domain() {
    for case in &CASES {
        let before = counts();
        let composer = ReaskedComposer {
            first: case.reply(None),
            again: case.reply(Some(case.referent)),
            calls: std::cell::Cell::new(0),
        };
        compose(&composer, case.text);
        assert_eq!(composer.calls.get(), 2, "{}", case.text);
        let after = counts();
        assert!(after[0] > before[0], "{}: re-asked", case.text);
        assert!(after[1] > before[1], "{}: resolved", case.text);

        let before = counts();
        // The further answer names the pro-form by its own words.
        let composer = ReaskedComposer {
            first: case.reply(None),
            again: case.reply(Some(case.words)),
            calls: std::cell::Cell::new(0),
        };
        let output = compose(&composer, case.text);
        let after = counts();
        assert!(after[0] > before[0], "{}: re-asked", case.text);
        assert!(
            keeps_open(&output, case.words, case.text),
            "{}: the role stays open in its fact: {output:?}",
            case.text
        );
    }
}

#[test]
fn a_composition_resolving_every_pro_form_is_composed_once_with_nothing_to_tally() {
    for case in &CASES {
        let composer = ReaskedComposer {
            first: case.reply(Some(case.referent)),
            again: json!({"assertions": []}),
            calls: std::cell::Cell::new(0),
        };
        compose(&composer, case.text);
        assert_eq!(composer.calls.get(), 1, "{}: composed once", case.text);
    }
}

/// Memories whose only fact's subject is a pro-form: `(text, quote, words)`.
const SUBJECT_CASES: [(&str, &str, &str); 2] = [
    // Service log.
    (
        "payments-api failed its health check. It restarted twice.",
        "It restarted twice",
        "It",
    ),
    // Court docket.
    (
        "The clerk docketed the motion. She sealed the record.",
        "She sealed the record",
        "She",
    ),
];

/// One fact quoting `quote` whose subject is the unnamed pro-form `words`.
fn subject_reply(quote: &str, words: &str) -> Value {
    json!({"assertions": [{
        "id": null, "quote": quote,
        "predicate": {"base_form": "act", "definition": "do something", "symmetric": false},
        "roles": [{"role": "subject", "quote": words, "description": null, "ref": "pro_form", "identity": "known"}],
        "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated",
        "links": [], "value_time": null, "source": {"who": null, "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    }]})
}

#[test]
fn an_unresolved_subject_pro_form_is_reasked_once_then_kept_open_in_each_domain() {
    for (text, quote, words) in SUBJECT_CASES {
        let before = counts();
        // Neither composition names the subject, so it stays open.
        let composer = ReaskedComposer {
            first: subject_reply(quote, words),
            again: subject_reply(quote, words),
            calls: std::cell::Cell::new(0),
        };
        let output = compose(&composer, text);
        assert_eq!(composer.calls.get(), 2, "{text}: re-asked once");
        let after = counts();
        assert!(after[0] > before[0], "{text}: re-asked");
        assert!(keeps_open(&output, words, text), "{text}: {output:?}");
    }
}
