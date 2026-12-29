//! A pro-form the composition names nothing for is recorded, the memory is
//! composed once more asking for its referent, and a role still unresolved
//! after that is kept open in its fact under its own words. The pro-form's
//! words are never stored as a value or as a name.

use std::cell::RefCell;
use std::future::pending;

use brain_core::nodes::assertion_derivation::{
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use futures_lite::future::block_on;
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

/// A composer answering the memory's first composition with `first` and
/// every later one with `again`, recording the unresolved references each
/// composition is told about.
struct ReaskedComposer {
    first: Value,
    again: Value,
    told: RefCell<Vec<Vec<UnresolvedReference>>>,
}

impl ComposePort for ReaskedComposer {
    fn compose<'a>(
        &'a self,
        input: ComposeInput<'a>,
    ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
        let reply = if input.followup().is_some() {
            json!({"assertions": []})
        } else {
            let mut told = self.told.borrow_mut();
            let reply = if told.is_empty() {
                self.first.clone()
            } else {
                self.again.clone()
            };
            told.push(input.unresolved_references().to_vec());
            reply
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

fn fact(quote: &str, roles: Value) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "report", "definition": "state or describe", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": null, "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// Composes `text` through `composer`.
fn compose(composer: &ReaskedComposer, text: &str) -> ComposedAssertions {
    let schema = schema();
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
    .unwrap();
    composed.unwrap().into_value()
}

fn decoded(output: &ComposedAssertions) -> Vec<&AssertionCandidate> {
    output
        .as_slice()
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        })
        .collect()
}

/// Whether any decoded fact holds `words` as a value or a referent's name.
fn stores_words(output: &ComposedAssertions, words: &str) -> bool {
    decoded(output).iter().any(|candidate| {
        candidate.fields().any(|field| match field.value() {
            CandidateSlot::Literal { text, .. } => text.as_ref() == words,
            CandidateSlot::Entity(entity) => entity.resolved_name() == Some(words),
            _ => false,
        })
    })
}

fn resolves(output: &ComposedAssertions, name: &str) -> bool {
    decoded(output).iter().any(|candidate| {
        candidate.fields().any(|field| {
            matches!(field.value(), CandidateSlot::Entity(entity) if entity.resolved_name() == Some(name))
        })
    })
}

fn span_of(text: &str, words: &str) -> Span {
    let start = text.find(words).expect("words in text");
    Span::new(start as u32, (start + words.len()) as u32).unwrap()
}

/// One memory whose fact holds a pro-form, the role it fills and the name
/// that resolves it.
struct Case {
    text: &'static str,
    quote: &'static str,
    role: &'static str,
    words: &'static str,
    name: &'static str,
    kind: &'static str,
    /// A named subject beside the pro-form, with its kind.
    named: Option<(&'static str, &'static str)>,
}

const CASES: [Case; 2] = [
    // Ward note: the subject stands in for the patient.
    Case {
        text: "Neria Lopez was admitted on Monday. She reports less pain today.",
        quote: "She reports less pain today",
        role: "subject",
        words: "She",
        name: "Neria Lopez",
        kind: "person",
        named: None,
    },
    // Service log: the object stands in for the service.
    Case {
        text: "payments-api failed its health check. Kestrel Ops restarted it.",
        quote: "Kestrel Ops restarted it",
        role: "object",
        words: "it",
        name: "payments-api",
        kind: "thing",
        named: Some(("Kestrel Ops", "organization")),
    },
];

impl Case {
    fn reply(&self, name: Option<&str>) -> Value {
        let mut role = json!({"role": self.role, "quote": self.words, "description": null, "ref": "pro_form", "identity": "known"});
        if let Some(name) = name {
            role["name"] = json!(name);
            role["kind"] = json!(self.kind);
        }
        let mut roles: Vec<Value> = self
            .named
            .map(|(name, kind)| {
                json!({"role": "subject", "quote": name, "name": name, "description": null, "kind": kind, "ref": "named", "identity": "known"})
            })
            .into_iter()
            .collect();
        roles.push(role);
        json!({"assertions": [fact(self.quote, Value::Array(roles))]})
    }
}

#[test]
fn an_unresolved_pro_form_is_asked_for_once_and_the_answer_names_its_referent_in_each_domain() {
    for case in &CASES {
        let composer = ReaskedComposer {
            first: case.reply(None),
            again: case.reply(Some(case.name)),
            told: RefCell::default(),
        };
        let output = compose(&composer, case.text);
        let told = composer.told.into_inner();
        assert_eq!(
            told,
            [
                Vec::new(),
                vec![UnresolvedReference::new(
                    span_of(case.text, case.quote),
                    case.role,
                    case.words
                )]
            ],
            "{}: composed once more, told the role, its words and its fact",
            case.text
        );
        assert_eq!(decoded(&output).len(), 1, "{}", case.text);
        assert!(resolves(&output, case.name), "{}: {output:?}", case.text);
        assert!(!stores_words(&output, case.words), "{}", case.text);
    }
}

/// Whether a decoded fact holds `words` as a role kept open under no key.
fn keeps_open(output: &ComposedAssertions, text: &str, words: &str) -> bool {
    decoded(output).iter().any(|candidate| {
        candidate.fields().any(|field| {
            matches!(field.value(), CandidateSlot::Entity(entity)
                if matches!(&entity.reference, CandidateEntityRef::Open(open)
                    if open.key().is_none()
                        && open.span().and_then(|span| span.slice(text).ok()) == Some(words)))
        })
    })
}

#[test]
fn a_pro_form_still_unplaced_after_its_one_reask_is_kept_open_in_its_fact_in_each_domain() {
    for case in &CASES {
        // The second answer names the pro-form by its own words.
        let composer = ReaskedComposer {
            first: case.reply(None),
            again: case.reply(Some(case.words)),
            told: RefCell::default(),
        };
        let output = compose(&composer, case.text);
        assert_eq!(
            composer.told.into_inner().len(),
            2,
            "{}: asked once more, never again",
            case.text
        );
        assert!(!stores_words(&output, case.words), "{}", case.text);
        assert_eq!(decoded(&output).len(), 1, "{}: the fact stands", case.text);
        assert!(
            keeps_open(&output, case.text, case.words),
            "{}: the unplaced {} is kept open under its words: {output:?}",
            case.text,
            case.role
        );
    }
}

#[test]
fn a_composition_that_resolves_every_pro_form_is_composed_once() {
    for case in &CASES {
        let composer = ReaskedComposer {
            first: case.reply(Some(case.name)),
            again: json!({"assertions": []}),
            told: RefCell::default(),
        };
        let output = compose(&composer, case.text);
        assert_eq!(composer.told.into_inner(), [Vec::new()], "{}", case.text);
        assert!(resolves(&output, case.name), "{}", case.text);
    }
    // An empty memory leaves nothing unresolved.
    let composer = ReaskedComposer {
        first: json!({"assertions": []}),
        again: json!({"assertions": []}),
        told: RefCell::default(),
    };
    let output = compose(&composer, "Nothing happened.");
    assert!(decoded(&output).is_empty());
    assert_eq!(composer.told.into_inner().len(), 1);
}
