use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, CandidateSlot, CandidateSourceRole, DetectionLabel,
    DetectionLabelGroup, DetectionLabelId, SchemaViewLimits,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, SegmentSource, SourceContext, SourceContextParts, SourceKind, Utterance,
    UtteranceParts,
};
use serde_json::{json, Value};

use super::*;
use crate::framework::item::composition;

fn agent(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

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

fn fact(quote: &str, roles: Value) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": "win", "definition": "be victorious", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": null, "relayed_by": null}, "speech_act": false,
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// A source context for `text` with `creator`, `audience` and `utterance`.
fn source(
    text: &str,
    creator: Option<&str>,
    audience: &[&str],
    segments: Vec<SegmentSource>,
    utterance: UtteranceParts,
) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: creator.map(agent),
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
            segments,
        },
        text,
    )
    .unwrap()
    .with_utterance(Utterance::new(utterance).unwrap())
}

/// What a grounded role holds: the source agent, a detected or named
/// referent's spelling, or a literal.
#[derive(Debug, PartialEq)]
enum Held {
    Agent(CandidateSourceRole),
    Referent(String),
    Literal(String),
}

struct Grounded {
    /// One entry per fact: `None` for a rejected fact, else its roles.
    facts: Vec<Option<Vec<Held>>>,
    /// Who each fact's composed holders bind, in fact order.
    holders: Vec<CandidateEntityRef>,
    rejected: Vec<ComposeReason>,
    unresolved: usize,
}

/// Composes `facts` over `text` under `source`, with the detector marking
/// every surface in `detected` as a person, then grounds them as the stage does.
fn ground(text: &str, source: &SourceContext, facts: Vec<Value>, detected: &[&str]) -> Grounded {
    let schema = schema();
    let deadline = Instant::now() + Duration::from_secs(30);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 16,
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
            source: Some(source),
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
            max_document_bytes: 16384,
            candidates: ComposeLimits {
                max_candidates: 16,
                max_roles: 64,
            },
        },
    )
    .unwrap();
    let composed = composition::decode(input, &json!({"assertions": facts}).to_string())
        .unwrap()
        .into_value();
    let deixis = ground::Deixis::new(text, composed.deictic().to_vec());
    let unresolved = composed
        .diagnostics()
        .iter()
        .filter(|diagnostic| diagnostic.kind == AdmissionDiagnosticKind::UnresolvedReference)
        .count();
    let mut rows = composed.into_candidates().into_vec();
    ground::bind(&input, findings.value(), &[], &deixis, &mut rows, 64);
    let mut rejected = Vec::new();
    let holders = rows
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        })
        .flat_map(|candidate| candidate.holders().map(|holder| holder.holder().reference))
        .collect();
    let facts = rows
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Rejected(refusal) => {
                rejected.push(refusal.reason());
                None
            }
            CandidateOutcome::Decoded(candidate) => Some(
                candidate
                    .fields()
                    .filter_map(|field| match field.value() {
                        CandidateSlot::Entity(entity) => Some(match entity.reference {
                            CandidateEntityRef::Source(role) => {
                                assert!(
                                    entity.proposed_type.is_some(),
                                    "a declared agent binds to the entity its identity names"
                                );
                                Held::Agent(role)
                            }
                            CandidateEntityRef::Finding(id) => Held::Referent(
                                findings
                                    .value()
                                    .get(id)
                                    .unwrap()
                                    .span
                                    .slice(text)
                                    .unwrap()
                                    .to_owned(),
                            ),
                            CandidateEntityRef::Named(named) => {
                                Held::Referent(entity.resolved_name().map_or_else(
                                    || named.span.slice(text).unwrap().to_owned(),
                                    str::to_owned,
                                ))
                            }
                        }),
                        CandidateSlot::Literal { text, .. } => {
                            Some(Held::Literal(text.to_string()))
                        }
                        _ => None,
                    })
                    .collect(),
            ),
        })
        .collect();
    Grounded {
        facts,
        holders,
        rejected,
        unresolved,
    }
}

fn chat(text: &str, speaker: &str, others: &[&str]) -> SourceContext {
    let mut participants: Vec<_> = others.iter().map(|name| agent(name)).collect();
    participants.push(agent(speaker));
    source(
        text,
        Some(speaker),
        &[],
        Vec::new(),
        UtteranceParts {
            source_kind: Some(SourceKind::ConversationTurn),
            participants,
            ..UtteranceParts::default()
        },
    )
}

#[test]
fn a_first_person_subject_in_any_language_is_the_turn_speaker_and_never_an_entity() {
    // (text, the first-person words, or None when the language drops the subject)
    for (text, pronoun) in [
        ("I won my first tournament", Some("I")),
        ("Ich habe mein erstes Turnier gewonnen", Some("Ich")),
        ("Gané mi primer torneo", None),
        ("J'ai gagné mon premier tournoi", Some("J'")),
        ("मैंने अपना पहला टूर्नामेंट जीता", Some("मैंने")),
        ("初めての大会で優勝した", None),
        ("我赢了我的第一场比赛", Some("我")),
        ("فزت ببطولتي الأولى", None),
    ] {
        let source = chat(text, "Velk", &["Jivara"]);
        let subject = match pronoun {
            Some(quote) => json!({"role": "subject", "quote": quote, "ref": "speaker"}),
            None => json!({"role": "subject", "value": "", "ref": "speaker"}),
        };
        let detected: Vec<&str> = pronoun.into_iter().collect();
        let grounded = ground(text, &source, vec![fact(text, json!([subject]))], &detected);
        let roles = grounded.facts[0].as_ref().unwrap();
        assert_eq!(
            roles,
            &[Held::Agent(CandidateSourceRole::Creator)],
            "{text}"
        );
    }
}

#[test]
fn a_composer_name_for_a_reference_to_the_speaker_is_ignored() {
    let text = "I moved to Lyon";
    let source = chat(text, "Velk", &["Jivara"]);
    let grounded = ground(
        text,
        &source,
        vec![fact(
            text,
            json!([{"role": "subject", "quote": "I", "name": "I", "kind": "person", "ref": "speaker"}]),
        )],
        &["I"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Creator)]
    );
}

#[test]
fn second_person_words_are_the_single_other_participant_and_every_spelling_of_them_is_suppressed() {
    let text = "You won the race and you earned it";
    let source = chat(text, "Velk", &["Jivara"]);
    // Only the first "You" is a role; the detector also marked both spellings.
    let grounded = ground(
        text,
        &source,
        vec![fact(
            text,
            json!([{"role": "subject", "quote": "You", "ref": "addressee"}]),
        )],
        &["You", "you"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Audience)]
    );
}

#[test]
fn second_person_words_among_several_participants_refuse_their_fact_and_are_counted() {
    let text = "You won the race";
    let source = chat(text, "Velk", &["Jivara", "Li"]);
    let grounded = ground(
        text,
        &source,
        vec![fact(
            text,
            json!([
                {"role": "subject", "quote": "You", "ref": "addressee"},
                {"role": "object", "quote": "the race", "ref": "described", "identity": "generic"}
            ]),
        )],
        &["You"],
    );
    assert_eq!(grounded.facts[0], None);
    assert_eq!(grounded.rejected, [ComposeReason::InvalidReference]);
    assert_eq!(grounded.unresolved, 1);
}

#[test]
fn a_reader_is_the_declared_audience_group_and_otherwise_refuses_its_fact() {
    let text = "You must reset the valve before startup";
    let roles = json!([
        {"role": "subject", "quote": "You", "ref": "reader"},
        {"role": "object", "quote": "the valve", "ref": "described", "identity": "generic"}
    ]);
    let manual = |group: Option<&str>| {
        source(
            text,
            Some("Plant Engineering"),
            &[],
            Vec::new(),
            UtteranceParts {
                source_kind: Some(SourceKind::Document),
                audience_group: group.map(agent),
                ..UtteranceParts::default()
            },
        )
    };
    let declared = ground(
        text,
        &manual(Some("operators")),
        vec![fact(text, roles.clone())],
        &["You"],
    );
    assert_eq!(
        declared.facts[0].as_ref().unwrap(),
        &[
            Held::Agent(CandidateSourceRole::AudienceGroup),
            Held::Literal("the valve".into())
        ]
    );
    let open = ground(text, &manual(None), vec![fact(text, roles)], &["You"]);
    assert_eq!(open.facts[0], None);
    assert_eq!(open.rejected, [ComposeReason::InvalidReference]);
    assert_eq!(open.unresolved, 1);
}

#[test]
fn a_speaker_group_is_the_declared_organization_and_otherwise_the_speaker_it_includes() {
    let text = "We require badges in the lab";
    let roles = json!([{"role": "subject", "quote": "We", "ref": "speaker_group"}]);
    let policy = |organization: Option<&str>| {
        source(
            text,
            Some("HR"),
            &[],
            Vec::new(),
            UtteranceParts {
                source_kind: Some(SourceKind::Document),
                organization: organization.map(agent),
                ..UtteranceParts::default()
            },
        )
    };
    let declared = ground(
        text,
        &policy(Some("Acme")),
        vec![fact(text, roles.clone())],
        &["We"],
    );
    assert_eq!(
        declared.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Organization)]
    );
    let undeclared = ground(text, &policy(None), vec![fact(text, roles)], &["We"]);
    assert_eq!(
        undeclared.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Creator)]
    );
    assert_eq!(undeclared.unresolved, 0);
}

#[test]
fn a_story_narrator_is_not_its_author_and_refuses_its_fact_but_a_document_narrator_is() {
    let text = "I walked home through the snow";
    let roles = json!([{"role": "subject", "quote": "I", "ref": "narrator"}]);
    let written = |kind| {
        source(
            text,
            Some("Mira Holt"),
            &[],
            Vec::new(),
            UtteranceParts {
                source_kind: Some(kind),
                ..UtteranceParts::default()
            },
        )
    };
    let story = ground(
        text,
        &written(SourceKind::Narrative),
        vec![fact(text, roles.clone())],
        &["I"],
    );
    assert_eq!(story.facts[0], None);
    assert_eq!(story.rejected, [ComposeReason::InvalidReference]);
    assert_eq!(story.unresolved, 1);
    let memoir = ground(
        text,
        &written(SourceKind::Document),
        vec![fact(text, roles)],
        &["I"],
    );
    assert_eq!(
        memoir.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Creator)]
    );
}

#[test]
fn forwarded_content_carries_its_own_speaker() {
    let text = "Fwd from Ana: I signed the lease";
    let start = text.find("I signed").unwrap() as u32;
    let segment = SegmentSource::new(
        Span::new(start, text.len() as u32).unwrap(),
        None,
        Some(agent("Ana")),
    );
    let mail = source(
        text,
        Some("Omar"),
        &["Li"],
        vec![segment],
        UtteranceParts {
            source_kind: Some(SourceKind::Email),
            ..UtteranceParts::default()
        },
    );
    let grounded = ground(
        text,
        &mail,
        vec![fact(
            "I signed the lease",
            json!([{"role": "subject", "quote": "I", "ref": "speaker"}]),
        )],
        &["I"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::SegmentCreator)]
    );
}

#[test]
fn an_anonymous_first_person_claim_is_refused_never_given_an_invented_subject() {
    let text = "I paid the rent";
    let anonymous = source(text, None, &[], Vec::new(), UtteranceParts::default());
    let grounded = ground(
        text,
        &anonymous,
        vec![fact(
            text,
            json!([
                {"role": "subject", "quote": "I", "ref": "speaker"},
                {"role": "object", "quote": "the rent", "ref": "described", "identity": "generic"}
            ]),
        )],
        &["I"],
    );
    assert_eq!(grounded.facts[0], None);
    assert_eq!(grounded.rejected, [ComposeReason::InvalidReference]);
    assert_eq!(grounded.unresolved, 1);
}

#[test]
fn a_speech_act_is_not_a_fact_and_its_second_person_words_never_become_an_entity() {
    let text = "Thank you, Velk! I finished my manuscript";
    let source = chat(text, "Jivara", &["Velk"]);
    let mut thanks = fact(
        "Thank you, Velk!",
        json!([
            {"role": "subject", "value": "", "ref": "speaker"},
            {"role": "object", "quote": "you", "ref": "addressee"}
        ]),
    );
    thanks["speech_act"] = json!(true);
    let finish = fact(
        "I finished my manuscript",
        json!([
            {"role": "subject", "quote": "I", "ref": "speaker"},
            {"role": "object", "quote": "my manuscript", "ref": "described", "identity": "generic"}
        ]),
    );
    let grounded = ground(text, &source, vec![thanks, finish], &["you", "Velk", "I"]);
    assert_eq!(grounded.rejected, [ComposeReason::SpeechAct]);
    let roles = grounded.facts[1].as_ref().unwrap();
    assert_eq!(roles[0], Held::Agent(CandidateSourceRole::Creator));
    assert!(
        !roles.contains(&Held::Referent("you".into()))
            && !roles.contains(&Held::Referent("I".into())),
        "{roles:?}"
    );
}

/// A fact in `text` of the claim kind `predicate` names, with `modality`.
fn kind_of(text: &str, base_form: &str, modality: &str, roles: Value) -> Value {
    let mut row = fact(text, roles);
    row["predicate"]["base_form"] = json!(base_form);
    row["modality"] = json!(modality);
    row
}

#[test]
fn first_person_words_bind_the_speaker_and_second_person_words_the_addressee_in_every_claim_kind() {
    let text = "I hosted the cooking show. I am a nurse. I plan to visit Kyoto. \
                I have a dog. You won the tournament. I fed your cat.";
    let source = chat(text, "Jivara", &["Velk"]);
    let facts = vec![
        // An act, labelled as composed.
        kind_of(
            "I hosted the cooking show",
            "host",
            "actual",
            json!([
                {"role": "subject", "quote": "I", "ref": "speaker"},
                {"role": "object", "quote": "the cooking show", "ref": "described", "identity": "generic"}
            ]),
        ),
        // An attribute, a job title.
        kind_of(
            "I am a nurse",
            "work as",
            "actual",
            json!([
                {"role": "subject", "quote": "I", "ref": "speaker"},
                {"role": "job title", "quote": "a nurse", "ref": "described", "identity": "generic"}
            ]),
        ),
        // A plan.
        kind_of(
            "I plan to visit Kyoto",
            "visit",
            "intended",
            json!([
                {"role": "subject", "quote": "I", "ref": "speaker"},
                {"role": "destination", "quote": "Kyoto", "name": "Kyoto", "kind": "place", "ref": "named", "identity": "known"}
            ]),
        ),
        // A holding.
        {
            let mut held = kind_of(
                "I have a dog",
                "have",
                "actual",
                json!([
                    {"role": "subject", "quote": "I", "ref": "speaker"},
                    {"role": "object", "quote": "a dog", "ref": "described", "identity": "generic"}
                ]),
            );
            held["holding"] = json!(true);
            held
        },
        // The addressee's act.
        kind_of(
            "You won the tournament",
            "win",
            "actual",
            json!([
                {"role": "subject", "quote": "You", "ref": "addressee"},
                {"role": "object", "quote": "the tournament", "ref": "described", "identity": "generic"}
            ]),
        ),
        // The speaker's act on the addressee's possession.
        kind_of(
            "I fed your cat",
            "feed",
            "actual",
            json!([
                {"role": "subject", "quote": "I", "ref": "speaker"},
                {"role": "object", "quote": "your cat", "ref": "described", "identity": "generic",
                    "holder": {"quote": "your", "ref": "addressee", "name": null}}
            ]),
        ),
    ];
    let grounded = ground(text, &source, facts, &["Kyoto"]);
    assert!(grounded.rejected.is_empty(), "{:?}", grounded.rejected);
    let subjects: Vec<&Held> = grounded
        .facts
        .iter()
        .map(|roles| &roles.as_ref().unwrap()[0])
        .collect();
    let speaker = Held::Agent(CandidateSourceRole::Creator);
    let addressee = Held::Agent(CandidateSourceRole::Audience);
    assert_eq!(
        subjects,
        [&speaker, &speaker, &speaker, &speaker, &addressee, &speaker]
    );
    assert_eq!(
        grounded.holders,
        [CandidateEntityRef::Source(CandidateSourceRole::Audience)]
    );
    assert_eq!(grounded.unresolved, 0);
}

#[test]
fn a_named_label_binds_the_named_referent() {
    let text = "Velk moved to Lyon";
    let source = chat(text, "Jivara", &["Velk"]);
    let grounded = ground(
        text,
        &source,
        vec![fact(
            text,
            json!([
                {"role": "subject", "quote": "Velk", "name": "Velk", "kind": "person", "ref": "named", "identity": "known"},
                {"role": "destination", "quote": "Lyon", "name": "Lyon", "kind": "place", "ref": "named", "identity": "known"}
            ]),
        )],
        &["Velk", "Lyon"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap()[0],
        Held::Referent("Velk".into())
    );
}

/// Two facts of one chat turn by Velk to Jivara whose first-person subjects
/// the composer labels `first` and `second`; the detector marks both "I".
fn labelled_twice(first: &str, second: &str) -> Grounded {
    let text = "I won the race. I thanked the crew.";
    let source = chat(text, "Velk", &["Jivara"]);
    ground(
        text,
        &source,
        vec![
            fact(
                "I won the race",
                json!([{"role": "subject", "quote": "I", "ref": first}]),
            ),
            fact(
                "I thanked the crew",
                json!([{"role": "subject", "quote": "I", "ref": second}]),
            ),
        ],
        &["I"],
    )
}

#[test]
fn words_labelled_as_two_different_utterance_agents_in_one_memory_refuse_both_facts_and_are_counted(
) {
    let conflicting = labelled_twice("speaker", "addressee");
    assert_eq!(
        conflicting.rejected,
        [
            ComposeReason::InvalidReference,
            ComposeReason::InvalidReference
        ]
    );
    assert!(conflicting.facts.iter().all(Option::is_none));
    assert_eq!(conflicting.unresolved, 2);

    let consistent = labelled_twice("speaker", "speaker");
    for roles in &consistent.facts {
        assert_eq!(
            roles.as_ref().unwrap(),
            &[Held::Agent(CandidateSourceRole::Creator)]
        );
    }
    assert_eq!(consistent.unresolved, 0);
}

#[test]
fn a_possessive_labelled_as_two_different_utterance_agents_holds_nothing() {
    // Support ticket by Velk to Jivara; "Your" marks the holder in both facts.
    let text = "Your order shipped. Your refund arrives Friday.";
    let source = chat(text, "Velk", &["Jivara"]);
    let holders = |first: &str, second: &str| {
        ground(
            text,
            &source,
            vec![
                fact(
                    "Your order shipped",
                    json!([{"role": "subject", "quote": "Your order", "ref": "described", "identity": "generic",
                        "holder": {"quote": "Your", "ref": first}}]),
                ),
                fact(
                    "Your refund arrives Friday",
                    json!([{"role": "subject", "quote": "Your refund", "ref": "described", "identity": "generic",
                        "holder": {"quote": "Your", "ref": second}}]),
                ),
            ],
            &["Your"],
        )
        .holders
    };
    assert!(holders("addressee", "speaker").is_empty());
    assert_eq!(
        holders("addressee", "addressee"),
        [CandidateEntityRef::Source(CandidateSourceRole::Audience); 2]
    );
}
