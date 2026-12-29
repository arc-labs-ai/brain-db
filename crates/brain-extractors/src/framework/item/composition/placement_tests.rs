//! The gate places every referring role under one declared identity or says
//! why it cannot, and a role it cannot place is opened under the name or
//! description it gives, in any domain, deciding nothing by the words
//! themselves.

use brain_core::nodes::assertion_derivation::{CandidateSourceRole, MAX_GROUP_MEMBERS};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, KnownEntities, KnownEntity, RoleIdentity, SourceContext, SourceContextParts,
    SourceKind, Utterance, UtteranceParts,
};
use brain_core::time::Span;

use super::*;

fn source(text: &str, creator: &str, audience: &[&str]) -> SourceContext {
    let agent = |name: &str| SourceIdentity::new(name.into()).unwrap();
    SourceContext::new(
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
    .unwrap()
}

fn known(entities: &[(&str, &str)]) -> KnownEntities {
    KnownEntities::new(
        entities
            .iter()
            .map(|(name, kind)| KnownEntity::new(*name, *kind, Vec::new()))
            .collect(),
    )
}

/// Where `words` first occur in `text`.
fn span_of(text: &str, words: &str) -> Option<Span> {
    let start = text.find(words)?;
    Span::new(
        u32::try_from(start).ok()?,
        u32::try_from(start + words.len()).ok()?,
    )
    .ok()
}

/// A role's designation in a memory of `text`, validated as the composer's
/// output is.
fn designation<'a>(
    text: &str,
    reference: Reference,
    identity: Option<WireIdentity>,
    name: Option<&'a str>,
    description: Option<&'a str>,
) -> Designation<'a> {
    Designation::decode(
        WireDesignation {
            reference,
            words: "",
            identity,
            name,
            description,
        },
        &|words| {
            if span_of(text, words).is_some() {
                Spelling::Memory
            } else {
                Spelling::Nowhere
            }
        },
    )
    .unwrap_or_else(|reason| panic!("{text}: {reference:?} {name:?} {description:?}: {reason:?}"))
}

fn claim<'a>(
    designation: Designation<'a>,
    key: Option<&'a str>,
    members: &'a [Box<str>],
) -> RoleClaim<'a> {
    RoleClaim {
        designation,
        quoted: true,
        known: key,
        members,
        conflicting: false,
    }
}

/// A role carrying `reference` and `identity` and no name or description.
fn bare<'a>(
    text: &str,
    reference: Reference,
    identity: Option<WireIdentity>,
    key: Option<&'a str>,
    members: &'a [Box<str>],
) -> RoleClaim<'a> {
    claim(
        designation(text, reference, identity, None, None),
        key,
        members,
    )
}

/// Places `claim` in a memory of `text` by `creator` to `audience`, where a
/// pro-form may take any name in `spelled`.
fn place_in<'a>(
    claim: &RoleClaim<'a>,
    source: Option<&'a SourceContext>,
    known: &'a KnownEntities,
    text: &str,
    spelled: &[&str],
) -> Result<Placement<'a>, Unplaced> {
    let spelled = |name: &str| spelled.contains(&name);
    let context = PlacementContext {
        source,
        known,
        fact: Span::new(0, text.len() as u32).unwrap(),
        names_antecedent: &spelled,
    };
    place(claim, &context)
}

#[test]
fn every_identity_kind_places_its_role_in_each_domain() {
    // Clinical, ops, legal and retail memories, each with one offered entity.
    for (text, creator, entity, kind, description) in [
        (
            "she was discharged by the attending surgeon",
            "Dr. Osei",
            "Mrs. Lind",
            "person",
            "attending surgeon",
        ),
        (
            "it failed over to the replica database",
            "oncall",
            "payments-api",
            "thing",
            "replica database",
        ),
        (
            "they appealed for the defendant",
            "clerk",
            "Northwind Holdings",
            "organization",
            "defendant",
        ),
        (
            "it sold out from the display shelf",
            "store",
            "winter blend",
            "thing",
            "display shelf",
        ),
    ] {
        let offered = known(&[(entity, kind)]);
        let context = source(text, creator, &[]);
        let source = Some(&context);
        let known_role = bare(
            text,
            Reference::ProForm,
            Some(WireIdentity::Known),
            Some("e1"),
            &[],
        );
        let placed = place_in(&known_role, source, &offered, text, &[]).unwrap();
        assert_eq!(
            placed,
            Placement::Known(offered.cited("e1").unwrap()),
            "{text}"
        );
        assert_eq!(placed.identity(), RoleIdentity::Known);

        let described = claim(
            designation(
                text,
                Reference::Described,
                Some(WireIdentity::Particular),
                None,
                Some(description),
            ),
            None,
            &[],
        );
        let placed = place_in(&described, source, &offered, text, &[]).unwrap();
        assert_eq!(
            placed,
            Placement::Described {
                identity: RoleIdentity::Particular,
                description,
            },
            "{text}"
        );
        assert_eq!(placed.identity(), RoleIdentity::Particular);

        let generic = bare(
            text,
            Reference::Described,
            Some(WireIdentity::Generic),
            None,
            &[],
        );
        let placed = place_in(&generic, source, &offered, text, &[]).unwrap();
        assert_eq!(placed, Placement::Generic, "{text}");
        assert_eq!(placed.identity(), RoleIdentity::Generic);

        let keys: [Box<str>; 2] = ["e1".into(), "speaker".into()];
        let group = bare(
            text,
            Reference::ProForm,
            Some(WireIdentity::Members),
            None,
            &keys,
        );
        let placed = place_in(&group, source, &offered, text, &[]).unwrap();
        assert_eq!(
            placed,
            Placement::Members(vec![
                Member::Known(offered.cited("e1").unwrap()),
                Member::Agent(CandidateSourceRole::Creator),
            ]),
            "{text}"
        );
        assert_eq!(placed.identity(), RoleIdentity::Members);
    }
}

#[test]
fn a_name_with_a_description_places_one_named_referent_carrying_the_description_in_each_domain() {
    // The description says what the named referent is; it never becomes a
    // second referent identified by its own words.
    for (text, name, description) in [
        (
            "Dr. Imre Hal, the attending physician, signed",
            "Imre Hal",
            "attending physician",
        ),
        ("the solid-state cell for the Aria drone", "Aria", "drone"),
        (
            "Corvel, our north warehouse, is full",
            "Corvel",
            "north warehouse",
        ),
        ("Ilse Varga, the trustee, objected", "Ilse Varga", "trustee"),
    ] {
        let offered = known(&[]);
        let context = source(text, "author", &[]);
        for declared in [None, Some(WireIdentity::Particular)] {
            let named = claim(
                designation(
                    text,
                    Reference::Named,
                    declared,
                    Some(name),
                    Some(description),
                ),
                None,
                &[],
            );
            assert_eq!(
                place_in(&named, Some(&context), &offered, text, &[]),
                Ok(Placement::Named {
                    identity: RoleIdentity::Particular,
                    description: Some(description),
                }),
                "{text}: declared {declared:?}"
            );
        }
        let known_name = claim(
            designation(
                text,
                Reference::Named,
                Some(WireIdentity::Known),
                Some(name),
                Some(description),
            ),
            None,
            &[],
        );
        assert_eq!(
            place_in(&known_name, Some(&context), &offered, text, &[]),
            Ok(Placement::Named {
                identity: RoleIdentity::Known,
                description: Some(description),
            }),
            "{text}"
        );
    }
}

#[test]
fn a_description_alone_places_a_described_referent_never_a_named_one_in_each_domain() {
    for (text, description) in [
        (
            "the attending physician signed the chart",
            "attending physician",
        ),
        ("the returned blender was refunded", "returned blender"),
        ("the standby generator tripped", "standby generator"),
        ("the presiding judge recused", "presiding judge"),
    ] {
        let offered = known(&[]);
        let context = source(text, "author", &[]);
        for declared in [WireIdentity::Particular, WireIdentity::Known] {
            let described = claim(
                designation(
                    text,
                    Reference::Described,
                    Some(declared),
                    None,
                    Some(description),
                ),
                None,
                &[],
            );
            let placed = place_in(&described, Some(&context), &offered, text, &[]).unwrap();
            assert!(
                !matches!(placed, Placement::Named { .. }),
                "{text}: a description is never a name"
            );
            assert_eq!(
                placed,
                Placement::Described {
                    identity: declared.identity(),
                    description,
                },
                "{text}: declared {declared:?}"
            );
        }
    }
}

#[test]
fn a_cited_offered_entity_outranks_a_description_of_it() {
    let text = "the attending physician signed the chart";
    let offered = known(&[("Dr. Imre Hal", "person")]);
    let context = source(text, "ward", &[]);
    let described = claim(
        designation(
            text,
            Reference::Described,
            Some(WireIdentity::Known),
            None,
            Some("attending physician"),
        ),
        Some("e1"),
        &[],
    );
    assert_eq!(
        place_in(&described, Some(&context), &offered, text, &[]),
        Ok(Placement::Known(offered.cited("e1").unwrap()))
    );
}

#[test]
fn a_group_the_speaker_speaks_for_is_its_own_group_with_the_members_the_composer_adds() {
    // Chat "we hiked" to the listener; ops "we rolled it back" with a known
    // teammate; clinical "we discharged her" with no member named: each is
    // the speaker's own group, never the speaker alone.
    let offered = known(&[("Priya", "person")]);
    let chat = source("we hiked", "Velk", &["Jivara"]);
    let listener: [Box<str>; 1] = ["addressee".into()];
    let placed = place_in(
        &bare("we hiked", Reference::SpeakerGroup, None, None, &listener),
        Some(&chat),
        &offered,
        "we hiked",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: vec![Companion::Agent(CandidateSourceRole::Audience)],
        }
    );
    assert_eq!(placed.identity(), RoleIdentity::Members);

    let ops = source("we rolled it back", "oncall", &[]);
    let teammate: [Box<str>; 2] = ["e1".into(), "speaker".into()];
    let placed = place_in(
        &bare(
            "we rolled it back",
            Reference::SpeakerGroup,
            None,
            None,
            &teammate,
        ),
        Some(&ops),
        &offered,
        "we rolled it back",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: vec![Companion::Known(offered.cited("e1").unwrap())],
        }
    );

    let ward = source("they told us", "Dr. Osei", &[]);
    let placed = place_in(
        &bare("they told us", Reference::SpeakerGroup, None, None, &[]),
        Some(&ward),
        &offered,
        "they told us",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: Vec::new(),
        }
    );
    assert_ne!(placed, Placement::Agent(CandidateSourceRole::Creator));
}

#[test]
fn a_speaker_group_keeps_the_description_the_memory_spells_in_each_domain() {
    // Clinical handover, retail chat and lab note: the description is the
    // memory's own words for what kind of group it is.
    let offered = known(&[]);
    for (text, creator, description) in [
        ("our ward is short-staffed tonight", "Nurse Adaeze", "ward"),
        ("our store team restocked the shelf", "Ama", "store team"),
        ("our lab sequenced the sample", "Dr. Ilse Varga", "lab"),
    ] {
        let memory = source(text, creator, &[]);
        let group = claim(
            designation(text, Reference::SpeakerGroup, None, None, Some(description)),
            None,
            &[],
        );
        assert_eq!(
            place_in(&group, Some(&memory), &offered, text, &[]),
            Ok(Placement::SpeakerGroup {
                speaker: CandidateSourceRole::Creator,
                description: Some(description),
                members: Vec::new(),
            }),
            "{text}"
        );
    }
}

#[test]
fn a_declared_organization_is_the_speakers_group_whatever_else_the_composer_says() {
    let offered = known(&[("Corvel Labs", "organization")]);
    for (text, creator, organization, description) in [
        ("our team ships on Friday", "Mina", "Corvel Labs", "team"),
        ("we require badges in the lab", "HR", "Acme", "lab"),
        (
            "our clinic opens at eight",
            "front desk",
            "Linden Health",
            "clinic",
        ),
    ] {
        let memory = source(text, creator, &[]).with_utterance(
            Utterance::new(UtteranceParts {
                organization: Some(SourceIdentity::new(organization.into()).unwrap()),
                ..UtteranceParts::default()
            })
            .unwrap(),
        );
        let listener: [Box<str>; 1] = ["e1".into()];
        let group = claim(
            designation(text, Reference::SpeakerGroup, None, None, Some(description)),
            Some("e1"),
            &listener,
        );
        assert_eq!(
            place_in(&group, Some(&memory), &offered, text, &[]),
            Ok(Placement::Agent(CandidateSourceRole::Organization)),
            "{text}"
        );
    }
}

#[test]
fn an_offered_entity_is_the_group_only_when_quoted_words_cite_it_and_it_is_not_the_speaker() {
    // Ops log, legal filing and retail chat: a cited offered entity is the
    // group; an unquoted, unknown or self citation is ignored and the words
    // stay the speaker's own group, never refused.
    let offered = known(&[
        ("Corvel Labs", "organization"),
        ("Northwind Holdings", "organization"),
        ("Velk", "person"),
    ]);
    for (text, creator, key, cited) in [
        ("we shipped the fix", "oncall", "e1", "Corvel Labs"),
        ("we filed the appeal", "clerk", "e2", "Northwind Holdings"),
    ] {
        let memory = source(text, creator, &[]);
        let quoted = bare(text, Reference::SpeakerGroup, None, Some(key), &[]);
        assert_eq!(
            place_in(&quoted, Some(&memory), &offered, text, &[]),
            Ok(Placement::Known(offered.cited(key).unwrap())),
            "{text}"
        );
        assert_eq!(offered.cited(key).unwrap().name(), cited);
        let mut unquoted = bare(text, Reference::SpeakerGroup, None, Some(key), &[]);
        unquoted.quoted = false;
        let own = Ok(Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: Vec::new(),
        });
        assert_eq!(
            place_in(&unquoted, Some(&memory), &offered, text, &[]),
            own,
            "{text}"
        );
        let stranger = bare(text, Reference::SpeakerGroup, None, Some("e9"), &[]);
        assert_eq!(
            place_in(&stranger, Some(&memory), &offered, text, &[]),
            own,
            "{text}"
        );
    }
    let chat = source("our cell is charged", "Velk", &[]);
    let itself = bare(
        "our cell is charged",
        Reference::SpeakerGroup,
        None,
        Some("e3"),
        &[],
    );
    assert_eq!(
        place_in(&itself, Some(&chat), &offered, "our cell is charged", &[]),
        Ok(Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: Vec::new(),
        })
    );
}

#[test]
fn a_group_member_nothing_identifies_is_left_out_and_a_spelled_name_is_kept() {
    // Clinical "Dana and I covered the ward": Dana is spelled but not
    // offered; a key nothing offers, an undeclared listener and the speaker
    // listed by name are left out without unplacing the group.
    let offered = known(&[("Priya", "person")]);
    let text = "Dana and I covered the ward";
    let ward = source(text, "Dr. Osei", &[]);
    let listed: [Box<str>; 6] = [
        "Dana".into(),
        "e9".into(),
        "addressee".into(),
        "Dr. Osei".into(),
        "Marisol".into(),
        "Dana".into(),
    ];
    assert_eq!(
        place_in(
            &bare(text, Reference::SpeakerGroup, None, None, &listed),
            Some(&ward),
            &offered,
            text,
            &["Dana", "Dr. Osei"],
        ),
        Ok(Placement::SpeakerGroup {
            speaker: CandidateSourceRole::Creator,
            description: None,
            members: vec![Companion::Named("Dana")],
        })
    );
}

#[test]
fn a_group_lists_at_most_its_bounded_members() {
    let text = "we all signed it";
    let names: Vec<String> = (0..MAX_GROUP_MEMBERS + 4)
        .map(|index| format!("member {index}"))
        .collect();
    let listed: Vec<Box<str>> = names.iter().map(|name| name.as_str().into()).collect();
    let spelled: Vec<&str> = names.iter().map(String::as_str).collect();
    let memory = source(text, "Mina", &[]);
    let offered = known(&[]);
    let Ok(Placement::SpeakerGroup { members, .. }) = place_in(
        &bare(text, Reference::SpeakerGroup, None, None, &listed),
        Some(&memory),
        &offered,
        text,
        &spelled,
    ) else {
        panic!("the speaker's own group");
    };
    assert_eq!(members.len(), MAX_GROUP_MEMBERS - 1);
}

#[test]
fn a_story_group_and_a_group_with_no_declared_speaker_are_unplaced_and_opened_as_words() {
    let offered = known(&[]);
    let text = "we walked home through the snow";
    let story = source(text, "Mira Holt", &[]).with_utterance(
        Utterance::new(UtteranceParts {
            source_kind: Some(SourceKind::Narrative),
            ..UtteranceParts::default()
        })
        .unwrap(),
    );
    let group = bare(text, Reference::SpeakerGroup, None, None, &[]);
    for memory in [Some(&story), None] {
        assert_eq!(
            place_in(&group, memory, &offered, text, &[]),
            Err(Unplaced::NoAgent)
        );
        let context = PlacementContext {
            source: memory,
            known: &offered,
            fact: Span::new(0, text.len() as u32).unwrap(),
            names_antecedent: &|_: &str| false,
        };
        assert_eq!(open(&group, &context, Unplaced::NoAgent), Opening::Words);
    }
}

#[test]
fn a_role_the_composer_cannot_place_is_unplaced_with_its_reason() {
    let offered = known(&[("payments-api", "thing")]);
    let ticket = source("it leaks", "oncall", &[]);
    let source = Some(&ticket);
    // No declared identity for a description.
    let undeclared = claim(
        designation(
            "the leak recurs",
            Reference::Described,
            None,
            None,
            Some("leak"),
        ),
        None,
        &[],
    );
    assert_eq!(
        place_in(&undeclared, source, &offered, "the leak recurs", &[]),
        Err(Unplaced::NoIdentity)
    );
    // A known pro-form with no key and a name nothing spells.
    let unnamed = claim(
        designation(
            "it leaks",
            Reference::ProForm,
            Some(WireIdentity::Known),
            Some("Omar"),
            None,
        ),
        None,
        &[],
    );
    assert_eq!(
        place_in(&unnamed, source, &offered, "it leaks", &["Ana"]),
        Err(Unplaced::NoReferent)
    );
    // The same pro-form whose name the memory spells is placed, with no
    // description of its own.
    assert_eq!(
        place_in(&unnamed, source, &offered, "it leaks", &["Omar"]),
        Ok(Placement::Named {
            identity: RoleIdentity::Known,
            description: None,
        })
    );
    // A particular pro-form with no name and no key.
    let nameless = bare(
        "it leaks",
        Reference::ProForm,
        Some(WireIdentity::Particular),
        None,
        &[],
    );
    assert_eq!(
        place_in(&nameless, source, &offered, "it leaks", &[]),
        Err(Unplaced::NoReferent)
    );
    // A plural referent with an unknown key, or with no member.
    let stranger: [Box<str>; 1] = ["e9".into()];
    let group = bare(
        "they left",
        Reference::ProForm,
        Some(WireIdentity::Members),
        None,
        &stranger,
    );
    assert_eq!(
        place_in(&group, source, &offered, "they left", &[]),
        Err(Unplaced::NoMembers)
    );
    let empty = bare(
        "they left",
        Reference::ProForm,
        Some(WireIdentity::Members),
        None,
        &[],
    );
    assert_eq!(
        place_in(&empty, source, &offered, "they left", &[]),
        Err(Unplaced::NoMembers)
    );
    // A listener the memory declares none of, and words labelled as two agents.
    let manual = bare("you must reset it", Reference::Addressee, None, None, &[]);
    assert_eq!(
        place_in(&manual, source, &offered, "you must reset it", &[]),
        Err(Unplaced::NoAgent)
    );
    let mut conflicting = bare("I signed", Reference::Speaker, None, None, &[]);
    conflicting.conflicting = true;
    assert_eq!(
        place_in(&conflicting, source, &offered, "I signed", &[]),
        Err(Unplaced::NoAgent)
    );
    // No source context declares any agent.
    assert_eq!(
        place_in(
            &bare("we filed", Reference::SpeakerGroup, None, None, &[]),
            None,
            &offered,
            "we filed",
            &[]
        ),
        Err(Unplaced::NoAgent)
    );
}

#[test]
fn an_offered_entity_is_cited_only_by_quoted_words_of_a_known_role() {
    let offered = known(&[("Mrs. Lind", "person")]);
    let note = source("she was discharged", "Dr. Osei", &[]);
    let mut value = bare(
        "she was discharged",
        Reference::ProForm,
        Some(WireIdentity::Known),
        Some("e1"),
        &[],
    );
    value.quoted = false;
    assert_eq!(
        place_in(&value, Some(&note), &offered, "she was discharged", &[]),
        Err(Unplaced::NoReferent)
    );
    let text = "the second contract draft was signed";
    let particular = claim(
        designation(
            text,
            Reference::Described,
            Some(WireIdentity::Particular),
            None,
            Some("second contract draft"),
        ),
        Some("e1"),
        &[],
    );
    assert_eq!(
        place_in(&particular, Some(&note), &offered, text, &[]),
        Ok(Placement::Described {
            identity: RoleIdentity::Particular,
            description: "second contract draft",
        })
    );
}

#[test]
fn a_role_its_label_already_identifies_is_placed_without_a_declaration_in_each_domain() {
    // Clinical, ops, legal and retail memories naming one referent each.
    for (text, creator, name, kind) in [
        (
            "Neria Lopez started metformin",
            "Dr. Osei",
            "Neria Lopez",
            "person",
        ),
        (
            "payments-api failed over",
            "oncall",
            "payments-api",
            "thing",
        ),
        (
            "Northwind Holdings appealed",
            "clerk",
            "Northwind Holdings",
            "organization",
        ),
        ("Winter Blend sold out", "store", "Winter Blend", "thing"),
    ] {
        let offered = known(&[(name, kind)]);
        let context = source(text, creator, &[]);
        let source = Some(&context);
        // A proper name.
        let named = claim(
            designation(text, Reference::Named, None, Some(name), None),
            None,
            &[],
        );
        assert_eq!(
            place_in(&named, source, &offered, text, &[]),
            Ok(Placement::Named {
                identity: RoleIdentity::Particular,
                description: None,
            }),
            "{text}"
        );
        // A cited offered entity, whatever its words.
        let cited = bare(text, Reference::ProForm, None, Some("e1"), &[]);
        assert_eq!(
            place_in(&cited, source, &offered, text, &[]),
            Ok(Placement::Known(offered.cited("e1").unwrap())),
            "{text}"
        );
        // A declaration the stated name allows is kept.
        let known_name = claim(
            designation(
                text,
                Reference::Named,
                Some(WireIdentity::Known),
                Some(name),
                None,
            ),
            None,
            &[],
        );
        assert_eq!(
            place_in(&known_name, source, &offered, text, &[]),
            Ok(Placement::Named {
                identity: RoleIdentity::Known,
                description: None,
            }),
            "{text}"
        );
    }
}

#[test]
fn a_role_its_label_leaves_open_is_unplaced_without_a_declaration_in_each_domain() {
    // A pro-form and a description in clinical, ops, legal and retail
    // memories; every name is spelled, so only the missing identity leaves
    // them unplaced.
    for (text, creator, pro_form, name, description) in [
        (
            "Mrs. Lind left; she was seen by the attending surgeon",
            "Dr. Osei",
            "she",
            "Mrs. Lind",
            "attending surgeon",
        ),
        (
            "payments-api lagged; it failed over to the replica database",
            "oncall",
            "it",
            "payments-api",
            "replica database",
        ),
        (
            "Northwind Holdings lost; they appealed as defendant",
            "clerk",
            "they",
            "Northwind Holdings",
            "defendant",
        ),
        (
            "Winter Blend is back; it sold out on the display shelf",
            "store",
            "it",
            "Winter Blend",
            "display shelf",
        ),
    ] {
        let offered = known(&[]);
        let context = source(text, creator, &[]);
        let source = Some(&context);
        let standing_in = claim(
            designation(text, Reference::ProForm, None, Some(name), None),
            None,
            &[],
        );
        assert_eq!(
            place_in(&standing_in, source, &offered, text, &[name]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        // A pro-form spelled as its own name names no one.
        let self_named = claim(
            designation(text, Reference::ProForm, None, Some(pro_form), None),
            None,
            &[],
        );
        assert_eq!(
            place_in(&self_named, source, &offered, text, &[pro_form]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        // A description states no identity of its own.
        let described = claim(
            designation(text, Reference::Described, None, None, Some(description)),
            None,
            &[],
        );
        assert_eq!(
            place_in(&described, source, &offered, text, &[]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
    }
}

#[test]
fn a_declaration_contradicting_what_the_label_states_is_unplaced_in_each_domain() {
    let them: [Box<str>; 1] = ["addressee".into()];
    for (text, creator, name, kind, description) in [
        (
            "Neria Lopez, the patient, started metformin",
            "Dr. Osei",
            "Neria Lopez",
            "person",
            "patient",
        ),
        (
            "payments-api, the primary, failed over",
            "oncall",
            "payments-api",
            "thing",
            "primary",
        ),
        (
            "Northwind Holdings, the appellant, appealed",
            "clerk",
            "Northwind Holdings",
            "organization",
            "appellant",
        ),
        (
            "Winter Blend, the house coffee, sold out",
            "store",
            "Winter Blend",
            "thing",
            "house coffee",
        ),
    ] {
        let offered = known(&[(name, kind)]);
        let context = source(text, creator, &["Jivara"]);
        let source = Some(&context);
        for declared in [WireIdentity::Generic, WireIdentity::Members] {
            for described in [None, Some(description)] {
                let named = claim(
                    designation(
                        text,
                        Reference::Named,
                        Some(declared),
                        Some(name),
                        described,
                    ),
                    None,
                    &them,
                );
                assert_eq!(
                    place_in(&named, source, &offered, text, &[]),
                    Err(Unplaced::Contradicted),
                    "{text}: a name declared {declared:?}"
                );
            }
            let cited = bare(text, Reference::ProForm, Some(declared), Some("e1"), &them);
            assert_eq!(
                place_in(&cited, source, &offered, text, &[]),
                Err(Unplaced::Contradicted),
                "{text}: a cited entity declared {declared:?}"
            );
        }
        // The same declarations on words the label leaves open are placed;
        // a generic description stays generic whether or not it is given.
        for given in [None, Some(description)] {
            let generic = claim(
                designation(
                    text,
                    Reference::Described,
                    Some(WireIdentity::Generic),
                    None,
                    given,
                ),
                None,
                &[],
            );
            assert_eq!(
                place_in(&generic, source, &offered, text, &[]),
                Ok(Placement::Generic),
                "{text}"
            );
        }
        let group = bare(
            text,
            Reference::ProForm,
            Some(WireIdentity::Members),
            None,
            &them,
        );
        assert!(
            matches!(
                place_in(&group, source, &offered, text, &[]),
                Ok(Placement::Members(_))
            ),
            "{text}"
        );
    }
}

/// Opens `claim`, which the gate left `unplaced`, in a memory of `text`
/// where a pro-form may take any antecedent words in `spelled`.
fn open_in<'a>(
    claim: &RoleClaim<'a>,
    text: &str,
    spelled: &[&str],
    unplaced: Unplaced,
) -> Opening<'a> {
    let spelled = |words: &str| spelled.contains(&words);
    let offered = known(&[]);
    let context = PlacementContext {
        source: None,
        known: &offered,
        fact: Span::new(0, text.len() as u32).unwrap(),
        names_antecedent: &spelled,
    };
    open(claim, &context, unplaced)
}

#[test]
fn a_pro_form_whose_antecedent_is_only_described_places_a_described_referent_in_each_domain() {
    // The description of the referent the pro-form stands for is spelled in
    // the memory, its earlier turns or its source.
    for (text, description) in [
        (
            "The night nurse checked the drip. She left at six.",
            "night nurse",
        ),
        (
            "It tripped again after the standby generator was serviced",
            "standby generator",
        ),
        (
            "He appealed; the defendant was sentenced in May",
            "defendant",
        ),
    ] {
        let offered = known(&[]);
        let context = source(text, "author", &[]);
        let standing_in = claim(
            designation(
                text,
                Reference::ProForm,
                Some(WireIdentity::Known),
                None,
                Some(description),
            ),
            None,
            &[],
        );
        assert_eq!(
            place_in(&standing_in, Some(&context), &offered, text, &[description]),
            Ok(Placement::Described {
                identity: RoleIdentity::Known,
                description,
            }),
            "{text}"
        );
        // A spelled antecedent name outranks the description, which then
        // says what the named referent is.
        let named = claim(
            designation(
                text,
                Reference::ProForm,
                Some(WireIdentity::Known),
                Some("Ana Ruiz"),
                Some(description),
            ),
            None,
            &[],
        );
        assert_eq!(
            place_in(
                &named,
                Some(&context),
                &offered,
                text,
                &["Ana Ruiz", description]
            ),
            Ok(Placement::Named {
                identity: RoleIdentity::Known,
                description: Some(description),
            }),
            "{text}"
        );
    }
}

#[test]
fn an_unplaced_role_opens_under_its_name_else_its_description_else_its_words_in_each_domain() {
    // A name the role gives, under a declaration that contradicts it.
    for (text, name, description) in [
        (
            "Neria Lopez, the patient, started metformin",
            "Neria Lopez",
            Some("patient"),
        ),
        ("payments-api failed over", "payments-api", None),
        (
            "Northwind Holdings, the appellant, appealed",
            "Northwind Holdings",
            Some("appellant"),
        ),
    ] {
        let named = claim(
            designation(
                text,
                Reference::Named,
                Some(WireIdentity::Generic),
                Some(name),
                description,
            ),
            None,
            &[],
        );
        assert_eq!(
            open_in(&named, text, &[], Unplaced::Contradicted),
            Opening::Name { name, description },
            "{text}"
        );
    }
    // A description with no declared identity.
    for (text, description) in [
        ("the attending surgeon signed", "attending surgeon"),
        ("the standby generator tripped", "standby generator"),
        ("the presiding judge recused", "presiding judge"),
    ] {
        let described = claim(
            designation(text, Reference::Described, None, None, Some(description)),
            None,
            &[],
        );
        assert_eq!(
            open_in(&described, text, &[], Unplaced::NoIdentity),
            Opening::Description(description),
            "{text}"
        );
    }
    // A pro-form: under its antecedent's spelled name, else its spelled
    // description, else its words.
    let text = "she was discharged from the ward";
    let both = claim(
        designation(
            text,
            Reference::ProForm,
            None,
            Some("Mrs. Lind"),
            Some("ward"),
        ),
        None,
        &[],
    );
    assert_eq!(
        open_in(&both, text, &["Mrs. Lind", "ward"], Unplaced::NoIdentity),
        Opening::Name {
            name: "Mrs. Lind",
            description: Some("ward"),
        }
    );
    assert_eq!(
        open_in(&both, text, &["ward"], Unplaced::NoIdentity),
        Opening::Description("ward")
    );
    assert_eq!(
        open_in(&both, text, &[], Unplaced::NoIdentity),
        Opening::Words
    );
    let bare_pro_form = bare(
        "it leaks",
        Reference::ProForm,
        Some(WireIdentity::Known),
        None,
        &[],
    );
    assert_eq!(
        open_in(&bare_pro_form, "it leaks", &[], Unplaced::NoReferent),
        Opening::Words
    );
}

#[test]
fn an_unplaced_agent_or_plural_referent_opens_as_its_words_whatever_it_is_called() {
    // An agent the memory declares none of, whatever name it was given.
    let manual = claim(
        designation(
            "you must reset it",
            Reference::Addressee,
            None,
            Some("Velk"),
            None,
        ),
        None,
        &[],
    );
    assert_eq!(
        open_in(&manual, "you must reset it", &["Velk"], Unplaced::NoAgent),
        Opening::Words
    );
    // A plural referent never opens under one name.
    let stranger: [Box<str>; 1] = ["e9".into()];
    for (text, name) in [
        ("they left the Lind ward", "Lind"),
        ("both replicas of db-7 lagged", "db-7"),
        ("they appealed for Northwind", "Northwind"),
    ] {
        let group = claim(
            designation(
                text,
                Reference::ProForm,
                Some(WireIdentity::Members),
                Some(name),
                None,
            ),
            None,
            &stranger,
        );
        assert_eq!(
            open_in(&group, text, &[name], Unplaced::NoMembers),
            Opening::Words,
            "{text}"
        );
    }
}
