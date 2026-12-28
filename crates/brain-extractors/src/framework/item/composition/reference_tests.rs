//! Every role the composer labels keeps its reference record, and a fact's
//! predicate keeps its own words, in any domain and language. The records
//! decide nothing by spelling: the same labels give the same records whatever
//! words carry them.

use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionSchema, CandidateEntityRef, CandidateOutcome, CandidateReference,
    CandidateSlot, CandidateSourceRole, ComposeLimits, ComposedCandidate, SchemaGenerationId,
    SchemaViewLimits,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, Determination, KnownProperties, PrecedingTurns, ReferenceLabel, ReferentNumber,
    SourceContext, SourceContextParts,
};
use brain_core::time::Span;
use brain_core::MemoryId;
use serde_json::{json, Value};

use super::super::{decode, ComposeInput};
use crate::framework::assertion_stages::{
    ComposeStageLimits, DetectInput, DetectLimits, MemoryOrigin,
};

fn span(text: &str, words: &str) -> Span {
    let start = text.find(words).expect("words in text");
    Span::new(start as u32, (start + words.len()) as u32).unwrap()
}

fn fact(quote: &str, predicate: Value, roles: Value) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": predicate,
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": null, "relayed_by": null}, "speech_act": false,
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// Every composed row of `facts` over `text` written by `creator` to
/// `audience`, in order.
fn compose_rows(
    text: &str,
    creator: &str,
    audience: &[&str],
    facts: Vec<Value>,
) -> Vec<ComposedCandidate> {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::default(),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 1024,
        },
    )
    .unwrap();
    let agent = |name: &str| SourceIdentity::new(name.into()).unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(agent(creator)),
            submitter: None,
            audience: audience
                .iter()
                .map(|name| AudienceMember {
                    agent: agent(name),
                    primary: true,
                })
                .collect(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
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
            source: Some(&source),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: PrecedingTurns::none(),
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
    let document = json!({ "assertions": facts }).to_string();
    decode(input, &document)
        .unwrap()
        .into_value()
        .as_slice()
        .to_vec()
}

/// Composes `facts` over `text` written by `creator` to `audience`; the last
/// fact decodes.
fn compose(text: &str, creator: &str, audience: &[&str], facts: Vec<Value>) -> AssertionCandidate {
    let rows = compose_rows(text, creator, audience, facts);
    let Some(CandidateOutcome::Decoded(candidate)) = rows.last().map(|row| &row.outcome) else {
        panic!("{text}: the last fact decodes: {rows:?}");
    };
    candidate.clone()
}

fn records(candidate: &AssertionCandidate) -> Vec<CandidateReference> {
    candidate.labelled_references().copied().collect()
}

/// A memory that names a referent and then stands in for it.
struct ProForm {
    domain: &'static str,
    text: &'static str,
    first: &'static str,
    quote: &'static str,
    words: &'static str,
    name: &'static str,
    predicate: (&'static str, &'static str),
}

const PRO_FORMS: [ProForm; 3] = [
    ProForm {
        domain: "medical",
        text: "Neria Lopez was seen today. She started metformin.",
        first: "Neria Lopez was seen today.",
        quote: "She started metformin.",
        words: "She",
        name: "Neria Lopez",
        predicate: ("start", "started"),
    },
    ProForm {
        domain: "code",
        text: "payments-api failed again. It leaks connections.",
        first: "payments-api failed again.",
        quote: "It leaks connections.",
        words: "It",
        name: "payments-api",
        predicate: ("leak", "leaks"),
    },
    ProForm {
        domain: "spanish",
        text: "Javier llegó tarde. Él ganó la carrera.",
        first: "Javier llegó tarde.",
        quote: "Él ganó la carrera.",
        words: "Él",
        name: "Javier",
        predicate: ("ganar", "ganó"),
    },
];

fn pro_form_facts(case: &ProForm, name: Option<&str>) -> Vec<Value> {
    let (base_form, written) = case.predicate;
    vec![
        fact(
            case.first,
            json!({"base_form": "be", "definition": "exist", "text": null, "symmetric": false}),
            json!([{"role": "subject", "quote": case.name.split(' ').next().unwrap(),
                    "name": case.name, "kind": "person", "ref": "named"}]),
        ),
        fact(
            case.quote,
            json!({"base_form": base_form, "definition": "fixture sense",
                   "text": written, "symmetric": false}),
            pro_form_role(case.words, name),
        ),
    ]
}

/// A subject role quoting `words` as a pro-form, naming `name` when given.
fn pro_form_role(words: &str, name: Option<&str>) -> Value {
    match name {
        Some(name) => {
            json!([{"role": "subject", "quote": words, "name": name, "kind": "person", "ref": "pro_form"}])
        }
        None => json!([{"role": "subject", "quote": words, "ref": "pro_form"}]),
    }
}

#[test]
fn a_pro_form_keeps_its_words_and_label_in_every_domain_and_language() {
    for case in &PRO_FORMS {
        let candidate = compose(case.text, "Ana", &[], pro_form_facts(case, Some(case.name)));
        let words = span(case.text, case.words);
        assert_eq!(
            records(&candidate),
            [CandidateReference {
                span: Some(words),
                label: ReferenceLabel::ProForm,
                agent: None,
                determination: Determination::UNSTATED,
            }],
            "{}",
            case.domain
        );
        let subject = candidate.parts().roles[0].value();
        let CandidateSlot::Entity(entity) = subject else {
            panic!(
                "{}: the pro-form binds its antecedent: {subject:?}",
                case.domain
            );
        };
        assert_eq!(entity.resolved_name(), Some(case.name), "{}", case.domain);
        assert_eq!(
            entity.reference,
            CandidateEntityRef::Named(brain_core::nodes::assertion_derivation::NamedMention {
                span: words,
                label: None,
            }),
            "{}",
            case.domain
        );
    }
}

#[test]
fn an_unresolved_pro_form_subject_refuses_its_fact_and_is_never_kept_as_its_words() {
    for case in &PRO_FORMS {
        let rows = compose_rows(case.text, "Ana", &[], pro_form_facts(case, None));
        assert!(
            matches!(rows[0].outcome, CandidateOutcome::Decoded(_)),
            "{}: the antecedent's own fact decodes",
            case.domain
        );
        let CandidateOutcome::Rejected(refusal) = &rows[1].outcome else {
            panic!(
                "{}: a fact whose subject names nothing is refused: {:?}",
                case.domain, rows[1].outcome
            );
        };
        assert_eq!(
            refusal.reason(),
            brain_core::nodes::assertion_derivation::ComposeReason::InvalidReference,
            "{}",
            case.domain
        );
        assert_eq!(
            refusal.path().to_string(),
            "facts[1].roles[0]",
            "{}",
            case.domain
        );
    }
}

#[test]
fn a_predicate_keeps_the_words_its_quote_writes() {
    for case in &PRO_FORMS {
        let candidate = compose(case.text, "Ana", &[], pro_form_facts(case, Some(case.name)));
        let (base_form, written) = case.predicate;
        let predicate = &candidate.parts().predicate.as_ref().unwrap().sense;
        assert_eq!(predicate.base_form(), base_form, "{}", case.domain);
        assert_eq!(predicate.text(), Some(written), "{}", case.domain);
        assert_eq!(
            predicate.span(),
            Some(span(case.text, written)),
            "{}",
            case.domain
        );
    }
    // Without its own words the predicate is cited only where the base form is written.
    let text = "I won the final";
    let candidate = compose(
        text,
        "Velk",
        &[],
        vec![fact(
            text,
            json!({"base_form": "win", "definition": "be victorious", "text": null, "symmetric": false}),
            json!([{"role": "subject", "quote": "I", "ref": "speaker"}]),
        )],
    );
    let predicate = &candidate.parts().predicate.as_ref().unwrap().sense;
    assert_eq!((predicate.text(), predicate.span()), (None, None));
}

#[test]
fn a_deictic_role_records_the_declared_agent_or_keeps_its_words_unresolved() {
    let text = "I told you the valve failed";
    let roles = json!([
        {"role": "subject", "quote": "I", "ref": "speaker"},
        {"role": "recipient", "quote": "you", "ref": "addressee"},
    ]);
    let tell =
        json!({"base_form": "tell", "definition": "inform", "text": "told", "symmetric": false});
    let declared = compose(
        text,
        "Velk",
        &["Jivara"],
        vec![fact(text, tell.clone(), roles.clone())],
    );
    assert_eq!(
        records(&declared),
        [
            CandidateReference {
                span: Some(span(text, "I")),
                label: ReferenceLabel::Speaker,
                agent: Some(CandidateSourceRole::Creator),
                determination: Determination::UNSTATED,
            },
            CandidateReference {
                span: Some(span(text, "you")),
                label: ReferenceLabel::Addressee,
                agent: Some(CandidateSourceRole::Audience),
                determination: Determination::UNSTATED,
            },
        ]
    );

    // No audience is declared: "you" stays its words, labelled and unresolved.
    let undeclared = compose(text, "Velk", &[], vec![fact(text, tell, roles)]);
    assert!(undeclared.parts().roles.iter().any(|role| matches!(
        role.value(),
        CandidateSlot::Literal { text, .. } if text.as_ref() == "you"
    )));
    assert!(records(&undeclared).contains(&CandidateReference {
        span: Some(span(text, "you")),
        label: ReferenceLabel::Addressee,
        agent: None,
        determination: Determination::UNSTATED,
    }));
}

#[test]
fn a_role_keeps_the_number_and_definiteness_the_composer_states_in_each_domain() {
    let one = Some(ReferentNumber::One);
    let several = Some(ReferentNumber::Several);
    for (domain, text, words, role, determination) in [
        (
            "clinical",
            "a nurse checked the drip",
            "a nurse",
            json!({"role": "subject", "quote": "a nurse", "ref": "described",
                   "number": "one", "definite": false}),
            Determination {
                number: one,
                definite: Some(false),
            },
        ),
        (
            "legal",
            "The defendant appealed",
            "The defendant",
            json!({"role": "subject", "quote": "The defendant", "name": "defendant",
                   "kind": "person", "ref": "described", "number": "one", "definite": true}),
            Determination {
                number: one,
                definite: Some(true),
            },
        ),
        (
            "ops",
            "some engineers restarted the cluster",
            "some engineers",
            json!({"role": "subject", "quote": "some engineers", "ref": "described",
                   "number": "several", "definite": null}),
            Determination {
                number: several,
                definite: None,
            },
        ),
        (
            "retail",
            "Mara restocked the shelf",
            "Mara",
            json!({"role": "subject", "quote": "Mara", "name": "Mara", "kind": "person",
                   "ref": "named"}),
            Determination::UNSTATED,
        ),
    ] {
        let candidate = compose(
            text,
            "Ana",
            &[],
            vec![fact(
                text,
                json!({"base_form": "act", "definition": "fixture sense", "text": null,
                       "symmetric": false}),
                json!([role]),
            )],
        );
        assert_eq!(
            records(&candidate),
            [CandidateReference {
                span: Some(span(text, words)),
                label: if domain == "retail" {
                    ReferenceLabel::Named
                } else {
                    ReferenceLabel::Described
                },
                agent: None,
                determination,
            }],
            "{domain}"
        );
    }
}

#[test]
fn a_deictic_role_states_no_determination_whatever_the_composer_marks() {
    // Chat and ops handover: the speaker's own words describe no referent.
    for text in ["I moved the meeting", "I paged the on-call"] {
        let candidate = compose(
            text,
            "Velk",
            &[],
            vec![fact(
                text,
                json!({"base_form": "act", "definition": "fixture sense", "text": null,
                       "symmetric": false}),
                json!([{"role": "subject", "quote": "I", "ref": "speaker",
                        "number": "one", "definite": true}]),
            )],
        );
        assert!(
            records(&candidate)
                .iter()
                .all(|record| record.determination == Determination::UNSTATED),
            "{text}: {:?}",
            records(&candidate)
        );
    }
}
