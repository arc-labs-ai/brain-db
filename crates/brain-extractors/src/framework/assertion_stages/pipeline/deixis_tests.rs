use brain_core::nodes::assertion_derivation::{
    CandidateSlot, CandidateSourceRole, DetectionLabel, DetectionLabelGroup, DetectionLabelId,
    GroupMember, GroupReferent, SchemaViewLimits,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, ReferenceLabel, SegmentSource, SourceContext, SourceContextParts, SourceKind,
    Utterance, UtteranceParts,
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

/// What a grounded role holds: the source agent, the speaker's group with
/// its description and members, a detected or named referent's spelling, a
/// described referent's description, the words of a role kept open, or a
/// literal.
#[derive(Debug, PartialEq)]
enum Held {
    Agent(CandidateSourceRole),
    Group(Option<String>, Vec<GroupMember>),
    Referent(String),
    Described(String),
    Open(String),
    Literal(String),
}

struct Grounded {
    /// One entry per fact: `None` for a rejected fact, else its roles.
    facts: Vec<Option<Vec<Held>>>,
    /// Who each fact's composed holders bind, in fact order.
    holders: Vec<CandidateEntityRef>,
    rejected: Vec<ComposeReason>,
    /// How many roles the decoded facts keep open.
    opened: usize,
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
    let opened = composed
        .as_slice()
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate.openings().count()),
            CandidateOutcome::Rejected(_) => None,
        })
        .sum();
    let mut rows = composed.into_candidates().into_vec();
    ground::bind(&input, findings.value(), &[], &deixis, &mut rows, 64);
    let mut rejected = Vec::new();
    let holders = rows
        .iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        })
        .flat_map(|candidate| {
            candidate
                .holders()
                .map(|holder| holder.holder().reference.clone())
        })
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
                        CandidateSlot::Entity(entity) => Some(match &entity.reference {
                            CandidateEntityRef::Source(role) => {
                                assert!(
                                    entity.proposed_type.is_some(),
                                    "a declared agent binds to the entity its identity names"
                                );
                                Held::Agent(*role)
                            }
                            CandidateEntityRef::Finding(id) => Held::Referent(
                                findings
                                    .value()
                                    .get(*id)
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
                            CandidateEntityRef::Described(described) => {
                                Held::Described(described.description().to_owned())
                            }
                            CandidateEntityRef::Open(open) => Held::Open(open.words().to_owned()),
                            CandidateEntityRef::Group(group) => Held::Group(
                                group.description().map(str::to_owned),
                                group.members().to_vec(),
                            ),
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
        opened,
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
            Some(quote) => {
                json!({"role": "subject", "quote": quote, "description": null, "ref": "speaker"})
            }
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
            json!([{"role": "subject", "quote": "I", "description": null, "name": "I", "kind": "person", "ref": "speaker"}]),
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
            json!([{"role": "subject", "quote": "You", "description": null, "ref": "addressee"}]),
        )],
        &["You", "you"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::Audience)]
    );
}

#[test]
fn second_person_words_among_several_participants_are_kept_open_and_counted() {
    let text = "You won the race";
    let source = chat(text, "Velk", &["Jivara", "Li"]);
    let grounded = ground(
        text,
        &source,
        vec![fact(
            text,
            json!([
                {"role": "subject", "quote": "You", "description": null, "ref": "addressee"},
                {"role": "object", "quote": "the race", "description": null, "ref": "described", "identity": "generic"}
            ]),
        )],
        &["You"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Open("You".into()), Held::Literal("the race".into())]
    );
    assert!(grounded.rejected.is_empty());
    assert_eq!(grounded.opened, 1);
}

#[test]
fn a_reader_is_the_declared_audience_group_and_otherwise_stays_open() {
    let text = "You must reset the valve before startup";
    let roles = json!([
        {"role": "subject", "quote": "You", "description": null, "ref": "reader"},
        {"role": "object", "quote": "the valve", "description": null, "ref": "described", "identity": "generic"}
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
    assert_eq!(
        open.facts[0].as_ref().unwrap(),
        &[Held::Open("You".into()), Held::Literal("the valve".into())]
    );
    assert!(open.rejected.is_empty());
    assert_eq!(open.opened, 1);
}

#[test]
fn a_speaker_group_is_the_declared_organization_and_otherwise_the_speakers_own_group() {
    let text = "We require badges in the lab";
    let roles =
        json!([{"role": "subject", "quote": "We", "description": null, "ref": "speaker_group"}]);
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
        &[Held::Group(None, vec![GroupMember::Speaker])]
    );
    assert_eq!(undeclared.opened, 0);
}

#[test]
fn us_with_no_listed_member_is_the_speakers_group_and_never_the_speaker_alone() {
    // Chat, clinical handover and ops log: "us" and "we" with no member the
    // composer lists.
    for (text, words, creator) in [
        ("Tomas told us the news", "us", "Velk"),
        ("The surgeon briefed us at noon", "us", "Nurse Adaeze"),
        ("We rolled the deploy back", "We", "oncall"),
    ] {
        let roles = json!([{"role": "object", "quote": words, "description": null, "ref": "speaker_group"}]);
        let grounded = ground(
            text,
            &chat(text, creator, &[]),
            vec![fact(text, roles)],
            &[words],
        );
        assert!(
            grounded.rejected.is_empty(),
            "{text}: {:?}",
            grounded.rejected
        );
        let held = grounded.facts[0].as_ref().unwrap();
        assert_eq!(
            held,
            &[Held::Group(None, vec![GroupMember::Speaker])],
            "{text}"
        );
        assert!(
            !held.contains(&Held::Agent(CandidateSourceRole::Creator)),
            "{text}"
        );
        assert_eq!(grounded.opened, 0, "{text}");
    }
}

#[test]
fn our_possession_is_held_by_the_speakers_group_and_the_held_referent_is_kept() {
    // Chat, ops log and retail note: "our" marks the possessor; the held
    // referent keeps its own description, and a described group keeps the
    // memory's words for it.
    for (text, filler, holder, description, held) in [
        ("our cell is charged", "our cell", "our", None, "cell"),
        (
            "our pager rotation changed",
            "our pager rotation",
            "our",
            None,
            "pager rotation",
        ),
        (
            "our store's freezer failed",
            "our store's freezer",
            "our store",
            Some("store"),
            "freezer",
        ),
    ] {
        let roles = json!([{"role": "subject", "quote": filler, "description": held, "ref": "described",
            "identity": "particular",
            "holder": {"quote": holder, "ref": "speaker_group", "name": null, "description": description}}]);
        let grounded = ground(text, &chat(text, "Velk", &[]), vec![fact(text, roles)], &[]);
        assert!(
            grounded.rejected.is_empty(),
            "{text}: {:?}",
            grounded.rejected
        );
        assert_eq!(
            grounded.facts[0].as_ref().unwrap(),
            &[Held::Described(held.into())],
            "{text}"
        );
        let start = text.find(holder).unwrap() as u32;
        let words = Span::new(start, start + holder.len() as u32).unwrap();
        let group = GroupReferent::new(
            Some(words),
            ReferenceLabel::SpeakerGroup,
            CandidateSourceRole::Creator,
            description,
            [],
        )
        .unwrap();
        assert_eq!(
            grounded.holders,
            [CandidateEntityRef::Group(group)],
            "{text}"
        );
    }
}

#[test]
fn a_story_group_stays_open_as_its_words_and_keeps_its_fact() {
    let text = "We walked home through the snow";
    let roles =
        json!([{"role": "subject", "quote": "We", "description": null, "ref": "speaker_group"}]);
    let story = source(
        text,
        Some("Mira Holt"),
        &[],
        Vec::new(),
        UtteranceParts {
            source_kind: Some(SourceKind::Narrative),
            ..UtteranceParts::default()
        },
    );
    let grounded = ground(text, &story, vec![fact(text, roles)], &["We"]);
    assert!(grounded.rejected.is_empty(), "{:?}", grounded.rejected);
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Open("We".into())]
    );
    assert_eq!(grounded.opened, 1);
}

#[test]
fn a_story_narrator_is_not_its_author_and_stays_open_but_a_document_narrator_is() {
    let text = "I walked home through the snow";
    let roles = json!([{"role": "subject", "quote": "I", "description": null, "ref": "narrator"}]);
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
    assert_eq!(story.facts[0].as_ref().unwrap(), &[Held::Open("I".into())]);
    assert!(story.rejected.is_empty());
    assert_eq!(story.opened, 1);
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
            json!([{"role": "subject", "quote": "I", "description": null, "ref": "speaker"}]),
        )],
        &["I"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Agent(CandidateSourceRole::SegmentCreator)]
    );
}

#[test]
fn an_anonymous_first_person_claim_stays_open_never_given_an_invented_subject() {
    let text = "I paid the rent";
    let anonymous = source(text, None, &[], Vec::new(), UtteranceParts::default());
    let grounded = ground(
        text,
        &anonymous,
        vec![fact(
            text,
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": "the rent", "description": null, "ref": "described", "identity": "generic"}
            ]),
        )],
        &["I"],
    );
    assert_eq!(
        grounded.facts[0].as_ref().unwrap(),
        &[Held::Open("I".into()), Held::Literal("the rent".into())]
    );
    assert!(grounded.rejected.is_empty());
    assert_eq!(grounded.opened, 1);
}

#[test]
fn a_speech_act_is_not_a_fact_and_its_second_person_words_never_become_an_entity() {
    let text = "Thank you, Velk! I finished my manuscript";
    let source = chat(text, "Jivara", &["Velk"]);
    let mut thanks = fact(
        "Thank you, Velk!",
        json!([
            {"role": "subject", "value": "", "ref": "speaker"},
            {"role": "object", "quote": "you", "description": null, "ref": "addressee"}
        ]),
    );
    thanks["speech_act"] = json!(true);
    let finish = fact(
        "I finished my manuscript",
        json!([
            {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
            {"role": "object", "quote": "my manuscript", "description": null, "ref": "described", "identity": "generic"}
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
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": "the cooking show", "description": null, "ref": "described", "identity": "generic"}
            ]),
        ),
        // An attribute, a job title.
        kind_of(
            "I am a nurse",
            "work as",
            "actual",
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "job title", "quote": "a nurse", "description": null, "ref": "described", "identity": "generic"}
            ]),
        ),
        // A plan.
        kind_of(
            "I plan to visit Kyoto",
            "visit",
            "intended",
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "destination", "quote": "Kyoto", "description": null, "name": "Kyoto", "kind": "place", "ref": "named", "identity": "known"}
            ]),
        ),
        // A holding.
        {
            let mut held = kind_of(
                "I have a dog",
                "have",
                "actual",
                json!([
                    {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                    {"role": "object", "quote": "a dog", "description": null, "ref": "described", "identity": "generic"}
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
                {"role": "subject", "quote": "You", "description": null, "ref": "addressee"},
                {"role": "object", "quote": "the tournament", "description": null, "ref": "described", "identity": "generic"}
            ]),
        ),
        // The speaker's act on the addressee's possession.
        kind_of(
            "I fed your cat",
            "feed",
            "actual",
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": "your cat", "description": null, "ref": "described", "identity": "generic",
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
    assert_eq!(grounded.opened, 0);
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
                {"role": "subject", "quote": "Velk", "description": null, "name": "Velk", "kind": "person", "ref": "named", "identity": "known"},
                {"role": "destination", "quote": "Lyon", "description": null, "name": "Lyon", "kind": "place", "ref": "named", "identity": "known"}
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
                json!([{"role": "subject", "quote": "I", "description": null, "ref": first}]),
            ),
            fact(
                "I thanked the crew",
                json!([{"role": "subject", "quote": "I", "description": null, "ref": second}]),
            ),
        ],
        &["I"],
    )
}

#[test]
fn words_labelled_as_two_different_utterance_agents_in_one_memory_stay_open_in_both_facts() {
    let conflicting = labelled_twice("speaker", "addressee");
    assert!(conflicting.rejected.is_empty());
    for roles in &conflicting.facts {
        assert_eq!(roles.as_ref().unwrap(), &[Held::Open("I".into())]);
    }
    assert_eq!(conflicting.opened, 2);

    let consistent = labelled_twice("speaker", "speaker");
    for roles in &consistent.facts {
        assert_eq!(
            roles.as_ref().unwrap(),
            &[Held::Agent(CandidateSourceRole::Creator)]
        );
    }
    assert_eq!(consistent.opened, 0);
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
                    json!([{"role": "subject", "quote": "Your order", "description": null, "ref": "described", "identity": "generic",
                        "holder": {"quote": "Your", "ref": first}}]),
                ),
                fact(
                    "Your refund arrives Friday",
                    json!([{"role": "subject", "quote": "Your refund", "description": null, "ref": "described", "identity": "generic",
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
        [
            CandidateEntityRef::Source(CandidateSourceRole::Audience),
            CandidateEntityRef::Source(CandidateSourceRole::Audience),
        ]
    );
}
