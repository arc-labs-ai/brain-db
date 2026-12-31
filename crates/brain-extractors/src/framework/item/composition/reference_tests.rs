//! Every role the composer labels keeps its reference record, and a fact's
//! predicate keeps its own words, in any domain and language. The records
//! decide nothing by spelling: the same labels give the same records whatever
//! words carry them.

use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionSchema, CandidateEntityRef, CandidateOutcome, CandidateReference,
    CandidateSlot, CandidateSourceRole, ComposeLimits, ComposedCandidate, GroupMember,
    OpenReferent, SchemaGenerationId, SchemaViewLimits,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, KnownProperties, PrecedingTurns, ReferenceLabel, RoleIdentity, SourceContext,
    SourceContextParts, StructuralSlot,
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
            json!([{"role": "subject", "quote": case.name.split(' ').next().unwrap(), "description": null,
                    "name": case.name, "kind": "person", "ref": "named", "identity": "known"}]),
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
            json!([{"role": "subject", "quote": words, "description": null, "name": name, "kind": "person",
                    "ref": "pro_form", "identity": "known"}])
        }
        None => {
            json!([{"role": "subject", "quote": words, "description": null, "ref": "pro_form", "identity": "known"}])
        }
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
                identity: RoleIdentity::Known,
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

/// The open referent the subject of `candidate` waits as, if any.
fn open_subject(candidate: &AssertionCandidate) -> Option<&OpenReferent> {
    candidate.fields().find_map(|field| match field.value() {
        CandidateSlot::Entity(entity) if field.slot() == StructuralSlot::Subject => {
            match &entity.reference {
                CandidateEntityRef::Open(open) => Some(open),
                _ => None,
            }
        }
        _ => None,
    })
}

#[test]
fn an_unresolved_pro_form_subject_keeps_its_fact_open_and_never_names_its_words() {
    for case in &PRO_FORMS {
        let rows = compose_rows(case.text, "Ana", &[], pro_form_facts(case, None));
        assert!(
            matches!(rows[0].outcome, CandidateOutcome::Decoded(_)),
            "{}: the antecedent's own fact decodes",
            case.domain
        );
        let CandidateOutcome::Decoded(candidate) = &rows[1].outcome else {
            panic!(
                "{}: a fact whose subject names nothing is kept: {:?}",
                case.domain, rows[1].outcome
            );
        };
        let open = open_subject(candidate)
            .unwrap_or_else(|| panic!("{}: the subject is open: {candidate:?}", case.domain));
        assert_eq!(open.key(), None, "{}", case.domain);
        assert_eq!(open.label(), ReferenceLabel::ProForm, "{}", case.domain);
        assert_eq!(
            open.span(),
            Some(span(case.text, case.words)),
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
            json!([{"role": "subject", "quote": "I", "description": null, "ref": "speaker"}]),
        )],
    );
    let predicate = &candidate.parts().predicate.as_ref().unwrap().sense;
    assert_eq!((predicate.text(), predicate.span()), (None, None));
}

#[test]
fn a_deictic_role_records_the_declared_agent_or_stays_open() {
    let text = "I told you the valve failed";
    let roles = json!([
        {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
        {"role": "recipient", "quote": "you", "description": null, "ref": "addressee"},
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
                identity: RoleIdentity::Known,
            },
            CandidateReference {
                span: Some(span(text, "you")),
                label: ReferenceLabel::Addressee,
                agent: Some(CandidateSourceRole::Audience),
                identity: RoleIdentity::Known,
            },
        ]
    );

    // No audience is declared: "you" names no one, so the listener is kept
    // open as its words under no key, and the fact stands.
    let rows = compose_rows(text, "Velk", &[], vec![fact(text, tell, roles)]);
    let CandidateOutcome::Decoded(candidate) = &rows[0].outcome else {
        panic!("an unplaced listener keeps its fact: {rows:?}");
    };
    let opened: Vec<_> = candidate
        .fields()
        .filter_map(|field| match field.value() {
            CandidateSlot::Entity(entity) => match &entity.reference {
                CandidateEntityRef::Open(open) => Some((open.words(), open.label(), open.key())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(opened, [("you", ReferenceLabel::Addressee, None)]);
}

#[test]
fn a_role_keeps_the_identity_the_composer_declares_in_each_domain() {
    for (domain, text, words, role, label, identity, entity) in [
        (
            "clinical",
            "a nurse checked the drip",
            "a nurse",
            json!({"role": "subject", "quote": "a nurse", "description": "nurse",
                   "ref": "described", "identity": "generic"}),
            ReferenceLabel::Described,
            RoleIdentity::Generic,
            None,
        ),
        (
            "legal",
            "The defendant appealed",
            "The defendant",
            json!({"role": "subject", "quote": "The defendant", "description": "defendant",
                   "ref": "described", "identity": "particular"}),
            ReferenceLabel::Described,
            RoleIdentity::Particular,
            Some("defendant"),
        ),
        (
            "ops",
            "the replica database failed over",
            "the replica database",
            json!({"role": "subject", "quote": "the replica database",
                   "description": "replica database", "ref": "described",
                   "identity": "particular"}),
            ReferenceLabel::Described,
            RoleIdentity::Particular,
            Some("replica database"),
        ),
        (
            "retail",
            "Mara restocked the shelf",
            "Mara",
            json!({"role": "subject", "quote": "Mara", "description": null, "name": "Mara", "kind": "person",
                   "ref": "named", "identity": "known"}),
            ReferenceLabel::Named,
            RoleIdentity::Known,
            Some("Mara"),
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
                label,
                agent: None,
                identity,
            }],
            "{domain}"
        );
        // A generic mention names no individual; a particular one is held
        // by its description, a named one by its name.
        let subject = candidate.parts().roles[0].value();
        match (entity, subject) {
            (Some(held), CandidateSlot::Entity(entity)) => match &entity.reference {
                CandidateEntityRef::Described(described) => {
                    assert_eq!(described.description(), held, "{domain}");
                    assert_eq!(entity.resolved_name(), None, "{domain}");
                }
                _ => assert_eq!(entity.resolved_name(), Some(held), "{domain}"),
            },
            (None, CandidateSlot::Literal { text, .. }) => {
                assert_eq!(text.as_ref(), words, "{domain}");
            }
            (expected, subject) => panic!("{domain}: {expected:?} but {subject:?}"),
        }
    }
}

#[test]
fn a_deictic_role_is_known_whatever_identity_the_composer_marks() {
    // Chat and ops handover: the speaker's own words name the speaker.
    for text in ["I moved the meeting", "I paged the on-call"] {
        let candidate = compose(
            text,
            "Velk",
            &[],
            vec![fact(
                text,
                json!({"base_form": "act", "definition": "fixture sense", "text": null,
                       "symmetric": false}),
                json!([{"role": "subject", "quote": "I", "description": null, "ref": "speaker",
                        "identity": "generic"}]),
            )],
        );
        assert!(
            records(&candidate)
                .iter()
                .all(|record| record.identity == RoleIdentity::Known),
            "{text}: {:?}",
            records(&candidate)
        );
    }
}

#[test]
fn a_group_the_speaker_speaks_for_is_stored_as_one_group_entity_in_each_domain() {
    // Chat to a listener the group includes; clinical handover by a ward
    // nurse whose group names no other member; retail chat describing the
    // group as a store team.
    for (text, words, description, members, expected) in [
        (
            "we hiked the ridge",
            "we",
            json!(null),
            json!(["addressee"]),
            vec![
                GroupMember::Speaker,
                GroupMember::Agent(CandidateSourceRole::Audience),
            ],
        ),
        (
            "They told us the ward closes",
            "us",
            json!(null),
            json!(null),
            vec![GroupMember::Speaker],
        ),
        (
            "our store team restocked the shelf",
            "our store team",
            json!("store team"),
            json!(null),
            vec![GroupMember::Speaker],
        ),
    ] {
        let candidate = compose(
            text,
            "Velk",
            &["Jivara"],
            vec![fact(
                text,
                json!({"base_form": "act", "definition": "fixture sense", "text": null,
                       "symmetric": false}),
                json!([{"role": "subject", "quote": words, "description": description, "ref": "speaker_group",
                        "members": members}]),
            )],
        );
        let groups: Vec<_> = candidate
            .parts()
            .roles
            .iter()
            .filter_map(|role| match role.value() {
                CandidateSlot::Entity(entity) => match &entity.reference {
                    CandidateEntityRef::Group(group) => Some(group.clone()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let [group] = groups.as_slice() else {
            panic!("{text}: one group subject: {:?}", candidate.parts().roles);
        };
        assert_eq!(group.members(), expected.as_slice(), "{text}");
        assert_eq!(group.speaker(), CandidateSourceRole::Creator, "{text}");
        assert_eq!(group.description(), description.as_str(), "{text}");
        assert_eq!(group.span(), Some(span(text, words)), "{text}");
        assert!(
            !candidate.parts().roles.iter().any(|role| matches!(
                role.value(),
                CandidateSlot::Entity(entity) if matches!(entity.reference, CandidateEntityRef::Source(_))
            )),
            "{text}: the group is never stored as the speaker alone"
        );
        assert_eq!(
            records(&candidate),
            [CandidateReference {
                span: Some(span(text, words)),
                label: ReferenceLabel::SpeakerGroup,
                agent: None,
                identity: RoleIdentity::Members,
            }],
            "{text}"
        );
        assert!(
            !candidate.parts().roles.iter().any(|role| matches!(
                role.value(),
                CandidateSlot::Literal { text, .. } if text.as_ref() == words
            )),
            "{text}: the group's words are never stored as a value"
        );
    }
}
