//! Words referring to the speaker's group are the speaker's own group, an
//! offered entity the composer cites as that group, or the declared
//! organization, never the speaker alone; a possessor is placed as a role's
//! words are, so "our" holds by the speaker's group, a description holds by
//! the one referent it describes, and a name nothing spells keeps the
//! possessor open under its own words, in any domain.

use brain_core::nodes::assertion_derivation::{
    GroupMember, GroupReferent, OpenReferent, ReferentKey,
};
use brain_core::nodes::{KnownEntities, KnownEntity, ReferenceLabel};

use super::*;

fn offered(entities: &[(&str, &str)]) -> KnownEntities {
    KnownEntities::new(
        entities
            .iter()
            .map(|(name, kind)| KnownEntity::new(*name, *kind, Vec::new()))
            .collect(),
    )
}

/// One fact quoting all of `text` with `roles`, written by Ana and offered
/// `entities`, after the session turns `turns`.
fn compose_offering(
    text: &str,
    roles: Value,
    entities: &KnownEntities,
    turns: &[&str],
) -> ComposedAssertions {
    let row = fact_with_roles(text.trim_end_matches('.'), roles);
    let preceding = brain_core::nodes::PrecedingTurns::new(
        turns
            .iter()
            .filter_map(|turn| brain_core::nodes::PrecedingTurn::new(Some("Velk"), turn)),
    );
    compose_in_session(
        text,
        json!({"assertions": [row]}),
        Box::default(),
        None,
        0,
        &[],
        brain_core::nodes::KnownProperties::none(),
        brain_core::nodes::KnownRelations::none(),
        entities,
        &preceding,
    )
}

/// The entity the first role of the decoded first fact holds.
fn subject(output: &ComposedAssertions) -> &CandidateEntity {
    assert!(rejections(output).is_empty(), "{:?}", rejections(output));
    match decoded(output, 0).fields().next().map(CandidateRole::value) {
        Some(CandidateSlot::Entity(entity)) => entity,
        other => panic!("an entity role: {other:?}"),
    }
}

/// The holder the decoded first fact marks on the filler at `filler`.
fn holder_of<'o>(output: &'o ComposedAssertions, text: &str, filler: &str) -> &'o CandidateEntity {
    assert!(rejections(output).is_empty(), "{:?}", rejections(output));
    decoded(output, 0)
        .holder_of(span_of(text, filler))
        .unwrap_or_else(|| panic!("{text}: {filler} has a holder"))
        .holder()
}

fn own_group(words: Option<Span>, description: Option<&str>) -> CandidateEntityRef {
    CandidateEntityRef::Group(
        GroupReferent::new(
            words,
            ReferenceLabel::SpeakerGroup,
            CandidateSourceRole::Creator,
            description,
            [],
        )
        .unwrap(),
    )
}

#[test]
fn an_offered_entity_cited_as_the_group_is_that_entity_in_each_domain() {
    // Ops log, clinic note and co-op newsletter by Ana, each citing the
    // offered organization she speaks for.
    let entities = offered(&[
        ("Corvel Labs", "organization"),
        ("Linden Clinic", "organization"),
        ("Harbor Co-op", "organization"),
    ]);
    for (text, key, name) in [
        ("we shipped the fix.", "e1", "Corvel Labs"),
        ("we vaccinated forty patients.", "e2", "Linden Clinic"),
        ("we restocked the pantry.", "e3", "Harbor Co-op"),
    ] {
        let output = compose_offering(
            text,
            json!([{"role": "subject", "quote": "we", "description": null, "ref": "speaker_group", "known": key}]),
            &entities,
            &[],
        );
        let entity = subject(&output);
        assert!(
            matches!(entity.reference, CandidateEntityRef::Named(_)),
            "{text}: {entity:?}"
        );
        assert_eq!(entity.resolved_name(), Some(name), "{text}");
    }
}

#[test]
fn an_uncited_claim_of_an_offered_entity_is_ignored_and_the_group_kept() {
    // An unoffered key, the speaker's own entity, and an unquoted value
    // citing a real entry: each leaves the speaker's own group, never a
    // refusal.
    let entities = offered(&[("Corvel Labs", "organization"), ("Ana", "person")]);
    for (text, role, words) in [
        (
            "we shipped the fix.",
            json!({"role": "subject", "quote": "we", "description": null, "ref": "speaker_group", "known": "e9"}),
            Some("we"),
        ),
        (
            "our ward closed early.",
            json!({"role": "subject", "quote": "our ward", "description": null, "ref": "speaker_group", "known": "e2"}),
            Some("our ward"),
        ),
        (
            "restocked the pantry.",
            json!({"role": "subject", "value": "", "ref": "speaker_group", "known": "e1"}),
            None,
        ),
    ] {
        let output = compose_offering(text, json!([role]), &entities, &[]);
        assert_eq!(
            subject(&output).reference,
            own_group(words.map(|words| span_of(text, words)), None),
            "{text}"
        );
    }
}

#[test]
fn a_listed_member_the_memory_spells_joins_the_group_by_name() {
    let text = "Dana and I covered the night shift.";
    let output = compose_offering(
        text,
        json!([{"role": "subject", "quote": "Dana and I", "description": null, "ref": "speaker_group",
            "members": ["Dana", "speaker", "Priya"]}]),
        KnownEntities::none(),
        &[],
    );
    let CandidateEntityRef::Group(group) = &subject(&output).reference else {
        panic!("the speaker's group");
    };
    assert_eq!(
        group.members(),
        [GroupMember::Speaker, GroupMember::Named("Dana".into())]
    );
}

#[test]
fn our_possession_cited_as_an_offered_group_is_held_by_that_entity() {
    let entities = offered(&[("Corvel Labs", "organization")]);
    let text = "our build server crashed.";
    let output = compose_offering(
        text,
        json!([{"role": "subject", "quote": "our build server", "description": "build server", "ref": "described",
            "identity": "particular",
            "holder": {"quote": "our", "ref": "speaker_group", "name": null, "known": "e1"}}]),
        &entities,
        &[],
    );
    let holder = holder_of(&output, text, "our build server");
    assert_eq!(holder.resolved_name(), Some("Corvel Labs"));
    assert!(matches!(holder.reference, CandidateEntityRef::Named(_)));
}

#[test]
fn our_possession_is_held_by_the_described_group_the_memory_spells() {
    // Clinical, retail and family notes by Ana.
    for (text, filler, words, description) in [
        (
            "our ward's monitor failed.",
            "our ward's monitor",
            "our ward",
            "ward",
        ),
        (
            "our store team's van broke down.",
            "our store team's van",
            "our store team",
            "store team",
        ),
        (
            "our family's cabin flooded.",
            "our family's cabin",
            "our family",
            "family",
        ),
    ] {
        let output = compose_offering(
            text,
            json!([{"role": "subject", "quote": filler, "description": null, "ref": "described", "identity": "generic",
                "holder": {"quote": words, "ref": "speaker_group", "name": null, "description": description}}]),
            KnownEntities::none(),
            &[],
        );
        assert_eq!(
            holder_of(&output, text, filler).reference,
            own_group(Some(span_of(text, words)), Some(description)),
            "{text}"
        );
    }
}

#[test]
fn a_holder_named_by_a_name_nothing_spells_waits_open_under_its_own_words() {
    // Chat, ops log and legal filing: the composer's name for the possessor
    // is spelled nowhere, so the possessor is kept open under the words that
    // name it, never dropped and never named by the unspelled name.
    for (text, filler, words, name) in [
        (
            "Marisol's bike was stolen.",
            "Marisol's bike",
            "Marisol",
            "Marisol Vega",
        ),
        (
            "db-7's disk filled up.",
            "db-7's disk",
            "db-7",
            "database seven",
        ),
        (
            "Varga's motion was denied.",
            "Varga's motion",
            "Varga",
            "Ilse Varga",
        ),
    ] {
        let output = compose_offering(
            text,
            json!([{"role": "subject", "quote": filler, "description": null, "ref": "described", "identity": "generic",
                "holder": {"quote": words, "ref": "named", "name": name}}]),
            KnownEntities::none(),
            &[],
        );
        let holder = holder_of(&output, text, filler);
        let expected = OpenReferent::new(
            words,
            Some(span_of(text, words)),
            ReferenceLabel::Named,
            Some(ReferentKey::named(words, None).unwrap()),
            None,
        )
        .unwrap();
        assert_eq!(
            holder.reference,
            CandidateEntityRef::Open(expected),
            "{text}"
        );
        assert!(!holder.unnamed, "{text}");
        assert_eq!(holder.resolved_name(), None, "{text}");
    }
}

#[test]
fn a_described_holder_is_one_described_referent_never_a_name() {
    // Lease, clinical note and retail ticket: a description, a name given in
    // the description's place, and words with neither.
    for (text, filler, holder, expected) in [
        (
            "The lessee's deposit was returned.",
            "deposit",
            json!({"quote": "lessee's", "ref": "described", "name": null, "description": "lessee"}),
            ("lessee's", "lessee"),
        ),
        (
            "The patient's chart was updated.",
            "chart",
            json!({"quote": "patient's", "ref": "described", "name": "patient"}),
            ("patient's", "patient"),
        ),
        (
            "The customer's order shipped.",
            "order",
            json!({"quote": "customer", "ref": "described", "name": null}),
            ("customer", "customer"),
        ),
    ] {
        let output = compose_offering(
            text,
            json!([{"role": "subject", "quote": filler, "description": filler, "ref": "described",
                "identity": "particular", "holder": holder}]),
            KnownEntities::none(),
            &[],
        );
        let entity = holder_of(&output, text, filler);
        let (quote, description) = expected;
        let CandidateEntityRef::Described(described) = &entity.reference else {
            panic!("{text}: a described possessor: {entity:?}");
        };
        assert_eq!(described.description(), description, "{text}");
        assert_eq!(described.span(), span_of(text, quote), "{text}");
        assert_eq!(entity.resolved_name(), None, "{text}");
    }
}

#[test]
fn a_pro_form_holder_whose_antecedent_is_only_described_holds_by_that_description() {
    let text = "Her chart was updated.";
    let output = compose_offering(
        text,
        json!([{"role": "subject", "quote": "Her chart", "description": "chart", "ref": "described",
            "identity": "particular",
            "holder": {"quote": "Her", "ref": "pro_form", "name": null, "description": "attending nurse"}}]),
        KnownEntities::none(),
        &["The attending nurse arrived at six."],
    );
    let entity = holder_of(&output, text, "Her chart");
    let CandidateEntityRef::Described(described) = &entity.reference else {
        panic!("a described possessor: {entity:?}");
    };
    assert_eq!(described.description(), "attending nurse");
    assert_eq!(described.label(), ReferenceLabel::ProForm);
}
