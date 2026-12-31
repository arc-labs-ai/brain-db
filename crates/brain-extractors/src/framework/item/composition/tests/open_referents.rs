//! A referring role the placement gate cannot place keeps its fact: its
//! referent waits open under the name the role gives, else its description,
//! else its words. A described role, and a pro-form whose antecedent is only
//! described, carry their description as a described referent. Only a
//! malformed designation refuses its fact; a name or description given to
//! an agent of the utterance is ignored and noted.

use brain_core::nodes::assertion_derivation::DescribedReferent;
use brain_core::nodes::ReferenceLabel;

use super::*;

/// One fact quoting all of `text` with `roles`.
fn compose_fact(text: &str, roles: Value) -> ComposedAssertions {
    compose_after_turns(text, text.trim_end_matches('.'), roles, &[])
}

/// The described referents the decoded fact at `index` holds.
fn described(output: &ComposedAssertions, index: usize) -> Vec<DescribedReferent> {
    decoded(output, index)
        .fields()
        .filter_map(|field| match field.value() {
            CandidateSlot::Entity(CandidateEntity {
                reference: CandidateEntityRef::Described(described),
                ..
            }) => Some(described.clone()),
            _ => None,
        })
        .collect()
}

/// The opening records the decoded fact at `index` carries: the role path,
/// its key kind and the words it records.
fn openings(
    output: &ComposedAssertions,
    index: usize,
) -> Vec<(String, Option<ReferentKeyKind>, Option<String>)> {
    decoded(output, index)
        .openings()
        .map(|opening| {
            (
                opening.path().to_string(),
                opening.key(),
                opening.words().map(|words| words.as_str().to_owned()),
            )
        })
        .collect()
}

#[test]
fn a_named_role_the_gate_cannot_place_keeps_its_fact_open_under_its_name_in_each_domain() {
    // A proper name declared generic contradicts its own label.
    for (text, name) in [
        ("Neria Lopez started metformin.", "Neria Lopez"),
        ("payments-api failed over.", "payments-api"),
        (
            "Northwind Holdings appealed the ruling.",
            "Northwind Holdings",
        ),
    ] {
        let output = compose_fact(
            text,
            json!([{"role": "subject", "quote": name, "name": name, "kind": "thing",
                    "description": null, "ref": "named", "identity": "generic"}]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert!(
            role_names(&output, 0).is_empty(),
            "{text}: no entity is named"
        );
        assert_eq!(
            opened_roles(&output, 0),
            [(name.to_owned(), Some(ReferentKeyKind::Name))],
            "{text}"
        );
        assert_eq!(
            openings(&output, 0),
            [(
                "facts[0].roles[0]".to_owned(),
                Some(ReferentKeyKind::Name),
                Some(name.to_owned())
            )],
            "{text}"
        );
    }
}

#[test]
fn a_description_with_no_declared_identity_keeps_its_fact_open_under_its_description_in_each_domain(
) {
    for (text, quote, description) in [
        (
            "The attending surgeon signed the chart.",
            "The attending surgeon",
            "attending surgeon",
        ),
        (
            "The standby generator tripped twice.",
            "The standby generator",
            "standby generator",
        ),
        (
            "The presiding judge recused herself.",
            "The presiding judge",
            "presiding judge",
        ),
    ] {
        let output = compose_fact(
            text,
            json!([{"role": "subject", "quote": quote, "description": description,
                    "ref": "described"}]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(
            opened_roles(&output, 0),
            [(quote.to_owned(), Some(ReferentKeyKind::Description))],
            "{text}"
        );
        assert_eq!(
            openings(&output, 0),
            [(
                "facts[0].roles[0]".to_owned(),
                Some(ReferentKeyKind::Description),
                Some(description.to_owned())
            )],
            "{text}: the opening records the description it waits under"
        );
    }
}

#[test]
fn a_pro_form_nothing_names_or_describes_is_kept_open_as_its_words_under_no_key_in_each_domain() {
    for (text, words) in [
        ("She tolerates the new dose well.", "She"),
        ("It restarted twice overnight.", "It"),
        ("They appealed within the week.", "They"),
    ] {
        let output = compose_fact(
            text,
            json!([{"role": "subject", "quote": words, "description": null,
                    "ref": "pro_form", "identity": "known"}]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(
            opened_roles(&output, 0),
            [(words.to_owned(), None)],
            "{text}"
        );
        assert_eq!(
            openings(&output, 0),
            [("facts[0].roles[0]".to_owned(), None, Some(words.to_owned()))],
            "{text}"
        );
        // Words kept open under no key are no referent of their own.
        assert!(
            output
                .deictic()
                .iter()
                .any(|span| span.slice(text).ok() == Some(words)),
            "{text}"
        );
    }
}

#[test]
fn a_particular_description_is_carried_as_a_described_referent_never_a_name_in_each_domain() {
    for (text, quote, description) in [
        (
            "The attending surgeon signed the chart.",
            "The attending surgeon",
            "attending surgeon",
        ),
        (
            "The returned blender was refunded.",
            "The returned blender",
            "returned blender",
        ),
        (
            "The defendant appealed the ruling.",
            "The defendant",
            "defendant",
        ),
    ] {
        let output = compose_fact(
            text,
            json!([{"role": "subject", "quote": quote, "description": description,
                    "ref": "described", "identity": "particular"}]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert!(role_names(&output, 0).is_empty(), "{text}: never a name");
        assert!(
            opened_roles(&output, 0).is_empty(),
            "{text}: placed, not open"
        );
        let held = described(&output, 0);
        assert_eq!(held.len(), 1, "{text}: {output:?}");
        assert_eq!(held[0].description(), description, "{text}");
        assert_eq!(held[0].span(), span_of(text, quote), "{text}");
        assert_eq!(held[0].label(), ReferenceLabel::Described, "{text}");
    }
}

#[test]
fn a_pro_form_whose_antecedent_is_only_described_carries_that_description_in_each_domain() {
    for (text, quote, words, description) in [
        (
            "The night nurse checked the drip. She left at six.",
            "She left at six",
            "She",
            "night nurse",
        ),
        (
            "The standby generator was serviced. It tripped again.",
            "It tripped again",
            "It",
            "standby generator",
        ),
        (
            "The defendant was sentenced. He appealed in May.",
            "He appealed in May",
            "He",
            "defendant",
        ),
    ] {
        let output = compose_after_turns(
            text,
            quote,
            json!([{"role": "subject", "quote": words, "description": description,
                    "ref": "pro_form", "identity": "known"}]),
            &[],
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert!(
            opened_roles(&output, 0).is_empty(),
            "{text}: placed, not open"
        );
        let held = described(&output, 0);
        assert_eq!(held.len(), 1, "{text}: {output:?}");
        assert_eq!(held[0].description(), description, "{text}");
        assert_eq!(held[0].span(), span_of(text, words), "{text}");
        assert_eq!(held[0].label(), ReferenceLabel::ProForm, "{text}");
    }
    // The description may be spelled only in an earlier turn of the session.
    let output = compose_after_turns(
        "She left at six.",
        "She left at six",
        json!([{"role": "subject", "quote": "She", "description": "night nurse",
                "ref": "pro_form", "identity": "known"}]),
        &["The night nurse checked the drip."],
    );
    assert_eq!(described(&output, 0)[0].description(), "night nurse");
}

#[test]
fn a_name_and_description_spelled_only_in_an_earlier_turn_place_a_named_referent_in_each_domain() {
    for (text, words, name, description, turn) in [
        (
            "Imre signed it this morning.",
            "Imre",
            "Imre Hal",
            "attending physician",
            "Dr. Imre Hal, the attending physician, reviewed the chart.",
        ),
        (
            "Kestrel restarted the cluster.",
            "Kestrel",
            "Kestrel Ops",
            "on-call team",
            "Kestrel Ops is the on-call team this week.",
        ),
        (
            "Ilse objected again.",
            "Ilse",
            "Ilse Varga",
            "trustee",
            "Ilse Varga, the trustee, filed first.",
        ),
    ] {
        let roles = json!([{"role": "subject", "quote": words, "name": name, "kind": "thing",
                            "description": description, "ref": "named", "identity": "known"}]);
        let output = compose_after_turns(text, text.trim_end_matches('.'), roles.clone(), &[turn]);
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(role_names(&output, 0), [name], "{text}");
        let named = decoded(&output, 0)
            .fields()
            .find_map(|field| match field.value() {
                CandidateSlot::Entity(entity) if entity.resolved_name() == Some(name) => {
                    Some(entity.clone())
                }
                _ => None,
            })
            .expect("the named referent");
        assert_eq!(named.description(), Some(description), "{text}");
        // Spelled nowhere a role may cite them from, the name and the
        // description are dropped with a diagnostic and the role is named by
        // its own words; the fact is kept.
        let output = compose_after_turns(text, text.trim_end_matches('.'), roles, &[]);
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(role_names(&output, 0), [words], "{text}");
        assert!(
            has_diagnostic(
                &output,
                AdmissionDiagnosticKind::AgentDesignationIgnored,
                "facts[0].roles[0]"
            ),
            "{text}"
        );
        // Spelled nowhere, the name alone is ignored with a diagnostic and the
        // role is named by its own words; the fact is kept.
        let roles = json!([{"role": "subject", "quote": words, "name": name, "kind": "thing",
                            "description": null, "ref": "named", "identity": "known"}]);
        let output = compose_after_turns(text, text.trim_end_matches('.'), roles, &[]);
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(role_names(&output, 0), [words], "{text}");
        assert!(
            has_diagnostic(
                &output,
                AdmissionDiagnosticKind::AgentDesignationIgnored,
                "facts[0].roles[0]"
            ),
            "{text}"
        );
    }
}

#[test]
fn an_agent_of_the_utterance_given_a_name_or_description_is_its_agent_and_the_extra_is_noted() {
    for (text, name, description) in [
        ("I adjusted the dose.", Some("Dr. Osei"), None),
        ("I restocked the shelf.", None, Some("store manager")),
        ("I filed the appeal.", Some("Ana"), Some("counsel")),
    ] {
        let mut subject =
            json!({"role": "subject", "quote": "I", "description": description, "ref": "speaker"});
        if let Some(name) = name {
            subject["name"] = json!(name);
            subject["kind"] = json!("person");
        }
        let output = compose_fact(text, json!([subject]));
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        let subject = decoded(&output, 0)
            .fields()
            .find_map(|field| match field.value() {
                CandidateSlot::Entity(entity) => Some(entity.reference.clone()),
                _ => None,
            });
        assert_eq!(
            subject,
            Some(CandidateEntityRef::Source(CandidateSourceRole::Creator)),
            "{text}"
        );
        assert!(
            has_diagnostic(
                &output,
                AdmissionDiagnosticKind::AgentDesignationIgnored,
                "facts[0].roles[0]"
            ),
            "{text}"
        );
    }
    // A bare speaker notes nothing.
    let output = compose_fact(
        "I adjusted the dose.",
        json!([{"role": "subject", "quote": "I", "description": null, "ref": "speaker"}]),
    );
    assert!(!has_diagnostic(
        &output,
        AdmissionDiagnosticKind::AgentDesignationIgnored,
        "facts[0].roles[0]"
    ));
}

#[test]
fn an_opened_role_withholds_nothing_and_only_a_role_without_cited_words_refuses() {
    // The same subject: unplaceable keeps the fact; a name-less named role is
    // named by its quoted words and keeps it; only words cited nowhere refuse
    // and, as an actual subject, withhold its relation and words.
    for (text, words, uncited) in [
        (
            "Neria Lopez started metformin.",
            "Neria Lopez",
            "Odile Brandt",
        ),
        ("payments-api failed over.", "payments-api", "billing-api"),
        (
            "Northwind Holdings appealed the ruling.",
            "Northwind Holdings",
            "Eastgate Partners",
        ),
    ] {
        let opened = compose_fact(
            text,
            json!([{"role": "subject", "quote": words, "description": null,
                    "ref": "pro_form", "identity": "known"}]),
        );
        let [row] = opened.as_slice() else {
            panic!("{text}: one fact: {opened:?}");
        };
        assert!(
            matches!(row.outcome, CandidateOutcome::Decoded(_)),
            "{text}: a pro-form standing for nothing is no refusal: {opened:?}"
        );
        let canonical = compose_fact(
            text,
            json!([{"role": "subject", "quote": words, "description": null,
                    "ref": "named", "identity": "particular"}]),
        );
        assert!(rejections(&canonical).is_empty(), "{text}: {canonical:?}");
        assert_eq!(role_names(&canonical, 0), [words], "{text}");
        let malformed = compose_fact(
            text,
            json!([{"role": "subject", "value": uncited, "ref": "named",
                    "identity": "particular"}]),
        );
        let [row] = malformed.as_slice() else {
            panic!("{text}: one fact: {malformed:?}");
        };
        let CandidateOutcome::Rejected(refusal) = &row.outcome else {
            panic!("{text}: a role without cited words refuses its fact: {malformed:?}");
        };
        assert!(
            refusal.fact().is_some(),
            "{text}: an actual subject withholds"
        );
    }
}

#[test]
fn a_description_past_its_limit_is_ignored_and_the_role_kept_open_by_its_words() {
    use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
    // "é" is two bytes: a description of exactly the limit, and one byte
    // past it.
    let at_limit = "é".repeat(MAX_SLOT_SPAN_BYTES / 2);
    let past_limit = format!("{at_limit}x");
    for (description, fits) in [(at_limit, true), (past_limit, false)] {
        let text = format!("{description}. The unit tripped.");
        let roles = json!([{"role": "subject", "quote": "The unit", "description": description,
                            "ref": "described", "identity": "particular"}]);
        let output = compose_after_turns(&text, "The unit tripped", roles, &[]);
        assert!(rejections(&output).is_empty(), "{fits}: {output:?}");
        let ignored = has_diagnostic(
            &output,
            AdmissionDiagnosticKind::AgentDesignationIgnored,
            "facts[0].roles[0]",
        );
        if fits {
            let kept = described(&output, 0);
            assert_eq!(kept.len(), 1, "the description fits: {kept:?}");
            assert_eq!(kept[0].description(), description);
            assert!(!ignored);
        } else {
            assert!(described(&output, 0).is_empty());
            assert_eq!(
                openings(&output, 0),
                [(
                    "facts[0].roles[0]".to_owned(),
                    None,
                    Some("The unit".to_owned())
                )],
                "the role is kept open by its words"
            );
            assert!(ignored, "the overlong description is noted");
        }
    }
}

#[test]
fn a_possessor_kept_open_is_listed_with_the_roles_kept_open_under_its_holder_path() {
    // The possessor's name is spelled nowhere: it waits open under the words
    // that name it in each domain.
    for (text, filler, described, holder, name) in [
        (
            "Neria's chart was updated.",
            "Neria's chart",
            "chart",
            "Neria",
            "Neria Lopez",
        ),
        (
            "Kestrel's runbook failed.",
            "Kestrel's runbook",
            "runbook",
            "Kestrel",
            "Kestrel Ops",
        ),
        (
            "Ilse's appeal was filed.",
            "Ilse's appeal",
            "appeal",
            "Ilse",
            "Ilse Varga",
        ),
    ] {
        let roles = json!([{"role": "subject", "quote": filler, "description": described,
                            "ref": "described", "identity": "particular",
                            "holder": {"quote": holder, "ref": "named", "name": name}}]);
        let output = compose_fact(text, roles);
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert!(
            openings(&output, 0).contains(&(
                "facts[0].roles[0].holder".to_owned(),
                Some(ReferentKeyKind::Name),
                Some(holder.to_owned())
            )),
            "{text}: {:?}",
            openings(&output, 0)
        );
    }
}
