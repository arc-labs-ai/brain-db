//! A role may state that its quoted words are another name of the referent
//! another filler of its fact denotes. The claim names exactly one other
//! role of the fact; the naming words are then no referent of their own. A
//! claim naming no single other role is dropped and noted, its fact kept.

use brain_core::nodes::assertion_derivation::{CandidateSourceRole, IdentityTarget};

use super::*;

/// One fact quoting all of `text` with `roles`.
fn compose_fact(text: &str, roles: Value) -> ComposedAssertions {
    compose_after_turns(text, text.trim_end_matches('.'), roles, &[])
}

fn span_of(text: &str, words: &str) -> Span {
    let start = text.find(words).unwrap();
    Span::new(start as u32, (start + words.len()) as u32).unwrap()
}

/// A described target and the words naming it, in three domains.
const DESCRIBED: [(&str, &str, &str, &str); 3] = [
    (
        "The night forklift is listed as Unit Nine.",
        "The night forklift",
        "night forklift",
        "Unit Nine",
    ),
    (
        "The oldest greenhouse fern goes by Fernando.",
        "The oldest greenhouse fern",
        "oldest greenhouse fern",
        "Fernando",
    ),
    (
        "The quarterly audit fund trades under QAF.",
        "The quarterly audit fund",
        "quarterly audit fund",
        "QAF",
    ),
];

fn claim_roles(target: &str, description: &str, alias: &str, same_as: &str) -> Value {
    json!([
        {"role": "subject", "quote": target, "description": description,
         "ref": "described", "identity": "particular"},
        {"role": "object", "quote": alias, "description": null, "same_as": same_as},
    ])
}

#[test]
fn words_stated_as_another_name_of_a_filler_claim_that_filler_and_are_no_referent() {
    for (text, target, description, alias) in DESCRIBED {
        let output = compose_fact(text, claim_roles(target, description, alias, "subject"));
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        let candidate = decoded(&output, 0);
        let claims = candidate.identities();
        assert_eq!(claims.len(), 1, "{text}: {claims:?}");
        assert_eq!(claims[0].words, span_of(text, alias), "{text}");
        assert_eq!(
            claims[0].target,
            IdentityTarget::Cited(CitationRef::Text(span_of(text, target))),
            "{text}"
        );
        assert_eq!(claims[0].path.to_string(), "facts[0].roles[1].same_as");
        assert!(
            !role_names(&output, 0).iter().any(|name| name == alias),
            "{text}: the naming words name no entity"
        );
        assert!(
            !opened_roles(&output, 0)
                .iter()
                .any(|(words, _)| words == alias),
            "{text}: the naming words open no referent"
        );
        assert!(diagnostics(&output).is_empty(), "{text}: {output:?}");
    }
}

#[test]
fn naming_words_designated_as_a_referent_of_their_own_still_name_only_the_claimed_filler() {
    for (text, target, description, alias) in DESCRIBED {
        let output = compose_fact(
            text,
            json!([
                {"role": "subject", "quote": target, "description": description,
                 "ref": "described", "identity": "particular"},
                {"role": "object", "quote": alias, "name": alias, "kind": "thing",
                 "description": "label", "ref": "named", "identity": "particular",
                 "same_as": "subject"},
            ]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert_eq!(decoded(&output, 0).identities().len(), 1, "{text}");
        assert!(
            !role_names(&output, 0).iter().any(|name| name == alias),
            "{text}: the naming words name no entity"
        );
        assert!(
            !opened_roles(&output, 0)
                .iter()
                .any(|(words, _)| words == alias),
            "{text}: the naming words open no referent"
        );
    }
}

#[test]
fn words_stated_as_another_name_of_the_speaker_claim_the_speaker() {
    for (text, alias) in [
        ("I sign my reviews as Moss.", "Moss"),
        ("I trade under the handle ledgerhawk.", "ledgerhawk"),
        ("I am logged at the clinic as patient 4471.", "patient 4471"),
    ] {
        let output = compose_fact(
            text,
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": alias, "description": null, "same_as": "subject"},
            ]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        let claims = decoded(&output, 0).identities();
        assert_eq!(claims.len(), 1, "{text}: {claims:?}");
        assert_eq!(
            claims[0].target,
            IdentityTarget::Agent(CandidateSourceRole::Creator),
            "{text}"
        );
        assert_eq!(claims[0].words, span_of(text, alias), "{text}");
    }
}

#[test]
fn a_claim_naming_no_single_other_role_is_dropped_and_noted_and_its_fact_kept() {
    for (text, target, description, alias) in DESCRIBED {
        // No role of that label, the role itself, and a blank label.
        for same_as in ["recipient", "object", " "] {
            let output = compose_fact(text, claim_roles(target, description, alias, same_as));
            assert!(
                rejections(&output).is_empty(),
                "{text} {same_as}: {output:?}"
            );
            assert!(
                decoded(&output, 0).identities().is_empty(),
                "{text} {same_as}"
            );
            assert_eq!(
                diagnostics(&output),
                [(
                    1,
                    AdmissionDiagnosticKind::SameAsMalformed,
                    "facts[0].roles[1].same_as".to_owned()
                )],
                "{text} {same_as}"
            );
        }
        // A label two other roles share names no single filler.
        let output = compose_fact(
            text,
            json!([
                {"role": "participant", "quote": target, "description": description,
                 "ref": "described", "identity": "particular"},
                {"role": "participant", "quote": alias, "description": null,
                 "ref": "named", "name": alias, "kind": "thing", "identity": "particular"},
                {"role": "object", "quote": alias, "description": null, "same_as": "participant"},
            ]),
        );
        assert!(rejections(&output).is_empty(), "{text}: {output:?}");
        assert!(decoded(&output, 0).identities().is_empty(), "{text}");
        assert!(
            diagnostics(&output).contains(&(
                1,
                AdmissionDiagnosticKind::SameAsMalformed,
                "facts[0].roles[2].same_as".to_owned()
            )),
            "{text}: {output:?}"
        );
    }
}
