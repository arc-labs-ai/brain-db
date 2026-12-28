//! The gate places every referring role under one declared identity or
//! refuses it, in any domain, deciding nothing by the words themselves.

use brain_core::nodes::assertion_derivation::CandidateSourceRole;
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AudienceMember, KnownEntities, KnownEntity, RoleIdentity, SourceContext, SourceContextParts,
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

fn claim<'a>(
    reference: Reference,
    identity: Option<WireIdentity>,
    name: Option<&'a str>,
    key: Option<&'a str>,
    members: &'a [Box<str>],
) -> RoleClaim<'a> {
    RoleClaim {
        reference,
        identity,
        quoted: true,
        name,
        words: "",
        kinded: false,
        known: key,
        members,
        conflicting: false,
    }
}

/// Places `claim` in a memory of `text` by `creator` to `audience`, where a
/// pro-form may take any name in `spelled`.
fn place_in<'a>(
    claim: &RoleClaim<'_>,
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
    for (text, creator, entity, kind, name) in [
        (
            "she was discharged",
            "Dr. Osei",
            "Mrs. Lind",
            "person",
            "attending surgeon",
        ),
        (
            "it failed over",
            "oncall",
            "payments-api",
            "thing",
            "replica database",
        ),
        (
            "they appealed",
            "clerk",
            "Northwind Holdings",
            "organization",
            "defendant",
        ),
        (
            "it sold out",
            "store",
            "winter blend",
            "thing",
            "display shelf",
        ),
    ] {
        let offered = known(&[(entity, kind)]);
        let context = source(text, creator, &[]);
        let source = Some(&context);
        let known_role = claim(
            Reference::ProForm,
            Some(WireIdentity::Known),
            None,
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

        let named = claim(
            Reference::Described,
            Some(WireIdentity::Particular),
            Some(name),
            None,
            &[],
        );
        let placed = place_in(&named, source, &offered, text, &[]).unwrap();
        assert_eq!(placed, Placement::Named(RoleIdentity::Particular), "{text}");

        let generic = claim(
            Reference::Described,
            Some(WireIdentity::Generic),
            None,
            None,
            &[],
        );
        let placed = place_in(&generic, source, &offered, text, &[]).unwrap();
        assert_eq!(placed, Placement::Generic, "{text}");
        assert_eq!(placed.identity(), RoleIdentity::Generic);

        let keys: [Box<str>; 2] = ["e1".into(), "speaker".into()];
        let group = claim(
            Reference::ProForm,
            Some(WireIdentity::Members),
            None,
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
fn a_group_the_speaker_speaks_for_is_the_speaker_and_the_members_the_composer_adds() {
    // Chat "we hiked" to the listener; ops "we rolled it back" with a known
    // teammate; clinical "we discharged her" with no member named.
    let offered = known(&[("Priya", "person")]);
    let chat = source("we hiked", "Velk", &["Jivara"]);
    let listener: [Box<str>; 1] = ["addressee".into()];
    let placed = place_in(
        &claim(Reference::SpeakerGroup, None, None, None, &listener),
        Some(&chat),
        &offered,
        "we hiked",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::Members(vec![
            Member::Agent(CandidateSourceRole::Creator),
            Member::Agent(CandidateSourceRole::Audience),
        ])
    );

    let ops = source("we rolled it back", "oncall", &[]);
    let teammate: [Box<str>; 2] = ["e1".into(), "speaker".into()];
    let placed = place_in(
        &claim(Reference::SpeakerGroup, None, None, None, &teammate),
        Some(&ops),
        &offered,
        "we rolled it back",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::Members(vec![
            Member::Agent(CandidateSourceRole::Creator),
            Member::Known(offered.cited("e1").unwrap()),
        ])
    );

    let ward = source("we discharged her", "Dr. Osei", &[]);
    let placed = place_in(
        &claim(Reference::SpeakerGroup, None, None, None, &[]),
        Some(&ward),
        &offered,
        "we discharged her",
        &[],
    )
    .unwrap();
    assert_eq!(
        placed,
        Placement::Members(vec![Member::Agent(CandidateSourceRole::Creator)])
    );
}

#[test]
fn a_role_the_composer_cannot_place_is_refused_with_its_reason() {
    let offered = known(&[("payments-api", "thing")]);
    let ticket = source("it leaks", "oncall", &[]);
    let source = Some(&ticket);
    // No declared identity for a description.
    let bare = claim(Reference::Described, None, Some("leak"), None, &[]);
    assert_eq!(
        place_in(&bare, source, &offered, "it leaks", &[]),
        Err(Unplaced::NoIdentity)
    );
    // A known pro-form with no key and a name nothing spells.
    let unnamed = claim(
        Reference::ProForm,
        Some(WireIdentity::Known),
        Some("Omar"),
        None,
        &[],
    );
    assert_eq!(
        place_in(&unnamed, source, &offered, "it leaks", &["Ana"]),
        Err(Unplaced::NoReferent)
    );
    // The same pro-form whose name the memory spells is placed.
    assert_eq!(
        place_in(&unnamed, source, &offered, "it leaks", &["Omar"]),
        Ok(Placement::Named(RoleIdentity::Known))
    );
    // A particular description with no name.
    let nameless = claim(
        Reference::Described,
        Some(WireIdentity::Particular),
        None,
        None,
        &[],
    );
    assert_eq!(
        place_in(&nameless, source, &offered, "it leaks", &[]),
        Err(Unplaced::NoReferent)
    );
    // A plural referent with an unknown key, or with no member.
    let stranger: [Box<str>; 1] = ["e9".into()];
    let group = claim(
        Reference::ProForm,
        Some(WireIdentity::Members),
        None,
        None,
        &stranger,
    );
    assert_eq!(
        place_in(&group, source, &offered, "they left", &[]),
        Err(Unplaced::NoMembers)
    );
    let empty = claim(
        Reference::ProForm,
        Some(WireIdentity::Members),
        None,
        None,
        &[],
    );
    assert_eq!(
        place_in(&empty, source, &offered, "they left", &[]),
        Err(Unplaced::NoMembers)
    );
    // A listener the memory declares none of, and words labelled as two agents.
    let manual = claim(Reference::Addressee, None, None, None, &[]);
    assert_eq!(
        place_in(&manual, source, &offered, "you must reset it", &[]),
        Err(Unplaced::NoAgent)
    );
    let mut conflicting = claim(Reference::Speaker, None, None, None, &[]);
    conflicting.conflicting = true;
    assert_eq!(
        place_in(&conflicting, source, &offered, "I signed", &[]),
        Err(Unplaced::NoAgent)
    );
    // No source context declares any agent.
    assert_eq!(
        place_in(
            &claim(Reference::SpeakerGroup, None, None, None, &[]),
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
    let mut value = claim(
        Reference::ProForm,
        Some(WireIdentity::Known),
        None,
        Some("e1"),
        &[],
    );
    value.quoted = false;
    assert_eq!(
        place_in(&value, Some(&note), &offered, "she was discharged", &[]),
        Err(Unplaced::NoReferent)
    );
    let particular = claim(
        Reference::Described,
        Some(WireIdentity::Particular),
        Some("second contract draft"),
        Some("e1"),
        &[],
    );
    assert_eq!(
        place_in(&particular, Some(&note), &offered, "the second draft", &[]),
        Ok(Placement::Named(RoleIdentity::Particular))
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
        // A proper name, with or without its kind.
        for kinded in [false, true] {
            let mut named = claim(Reference::Named, None, Some(name), None, &[]);
            named.words = name;
            named.kinded = kinded;
            let placed = place_in(&named, source, &offered, text, &[]).unwrap();
            assert_eq!(placed, Placement::Named(RoleIdentity::Particular), "{text}");
        }
        // A name literal given a kind, whatever its label says otherwise.
        let mut literal = claim(Reference::Described, None, Some(name), None, &[]);
        literal.words = name;
        literal.kinded = true;
        assert_eq!(
            place_in(&literal, source, &offered, text, &[]),
            Ok(Placement::Named(RoleIdentity::Particular)),
            "{text}"
        );
        // A cited offered entity, whatever its words.
        let cited = claim(Reference::ProForm, None, None, Some("e1"), &[]);
        assert_eq!(
            place_in(&cited, source, &offered, text, &[]),
            Ok(Placement::Known(offered.cited("e1").unwrap())),
            "{text}"
        );
        // A declaration the stated name allows is kept.
        let known_name = claim(
            Reference::Named,
            Some(WireIdentity::Known),
            Some(name),
            None,
            &[],
        );
        assert_eq!(
            place_in(&known_name, source, &offered, text, &[]),
            Ok(Placement::Named(RoleIdentity::Known)),
            "{text}"
        );
    }
}

#[test]
fn a_role_its_label_leaves_open_is_refused_without_a_declaration_in_each_domain() {
    // A pro-form and descriptions in clinical, ops, legal and retail
    // memories; every name is spelled, so only the missing identity refuses.
    for (text, creator, pro_form, name, words, description) in [
        (
            "Mrs. Lind left; she was discharged",
            "Dr. Osei",
            "she",
            "Mrs. Lind",
            "the surgeon",
            "attending surgeon",
        ),
        (
            "payments-api lagged; it failed over",
            "oncall",
            "it",
            "payments-api",
            "the replica",
            "replica database",
        ),
        (
            "Northwind Holdings lost; they appealed",
            "clerk",
            "they",
            "Northwind Holdings",
            "the defendant",
            "defendant",
        ),
        (
            "Winter Blend is back; it sold out",
            "store",
            "it",
            "Winter Blend",
            "the shelf",
            "display shelf",
        ),
    ] {
        let offered = known(&[]);
        let context = source(text, creator, &[]);
        let source = Some(&context);
        let mut standing_in = claim(Reference::ProForm, None, Some(name), None, &[]);
        standing_in.words = pro_form;
        standing_in.kinded = true;
        assert_eq!(
            place_in(&standing_in, source, &offered, text, &[name]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        // A pro-form spelled as its own name names no one.
        let mut self_named = claim(Reference::ProForm, None, Some(pro_form), None, &[]);
        self_named.words = pro_form;
        self_named.kinded = true;
        assert_eq!(
            place_in(&self_named, source, &offered, text, &[pro_form]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        // A description given a name other than its words, or no name.
        let mut described = claim(Reference::Described, None, Some(description), None, &[]);
        described.words = words;
        described.kinded = true;
        assert_eq!(
            place_in(&described, source, &offered, text, &[]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        let mut nameless = claim(Reference::Described, None, None, None, &[]);
        nameless.words = words;
        assert_eq!(
            place_in(&nameless, source, &offered, text, &[]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
        // A name literal with no kind leaves its identity open.
        let mut kindless = claim(Reference::Described, None, Some(name), None, &[]);
        kindless.words = name;
        assert_eq!(
            place_in(&kindless, source, &offered, text, &[]),
            Err(Unplaced::NoIdentity),
            "{text}"
        );
    }
}

#[test]
fn a_declaration_contradicting_what_the_label_states_is_refused_in_each_domain() {
    let them: [Box<str>; 1] = ["addressee".into()];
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
        let context = source(text, creator, &["Jivara"]);
        let source = Some(&context);
        for declared in [WireIdentity::Generic, WireIdentity::Members] {
            let named = claim(Reference::Named, Some(declared), Some(name), None, &them);
            assert_eq!(
                place_in(&named, source, &offered, text, &[]),
                Err(Unplaced::Contradicted),
                "{text}: a name declared {declared:?}"
            );
            let mut literal = claim(
                Reference::Described,
                Some(declared),
                Some(name),
                None,
                &them,
            );
            literal.words = name;
            literal.kinded = true;
            assert_eq!(
                place_in(&literal, source, &offered, text, &[]),
                Err(Unplaced::Contradicted),
                "{text}: a name literal declared {declared:?}"
            );
            let cited = claim(Reference::ProForm, Some(declared), None, Some("e1"), &them);
            assert_eq!(
                place_in(&cited, source, &offered, text, &[]),
                Err(Unplaced::Contradicted),
                "{text}: a cited entity declared {declared:?}"
            );
        }
        // The same declarations on words the label leaves open are placed.
        let generic = claim(
            Reference::Described,
            Some(WireIdentity::Generic),
            Some(name),
            None,
            &[],
        );
        assert_eq!(
            place_in(&generic, source, &offered, text, &[]),
            Ok(Placement::Generic),
            "{text}"
        );
        let group = claim(
            Reference::ProForm,
            Some(WireIdentity::Members),
            None,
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
