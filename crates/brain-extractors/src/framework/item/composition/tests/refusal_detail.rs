//! Every unresolved-reference refusal records what it refused: the refused
//! role's relation, slot, label, words and typed designation failure in
//! every position, or the fact link's typed cause. Only an actual fact
//! refused for its subject also withholds its relation and subject words.
//! A role the gate merely cannot place is kept open and refuses nothing.

use brain_core::nodes::assertion_derivation::{
    CandidateLink, DesignationFailure, LinkFailure, RefusalCause, RefusedFact, RefusedLink,
};
use brain_core::nodes::{LinkKind, ReferenceLabel};

use super::*;

/// One fact of relation `base_form` quoting `quote` with `roles`, under
/// `modality`, composed over `text` written by Ana to no declared audience.
fn compose_one(
    text: &str,
    quote: &str,
    base_form: &str,
    modality: &str,
    roles: Value,
) -> ComposedAssertions {
    let mut row = fact(quote);
    row["predicate"] =
        json!({"base_form": base_form, "definition": "fixture sense", "symmetric": false});
    row["modality"] = json!(modality);
    row["roles"] = roles;
    fixture(text, json!({ "assertions": [row] }))
}

/// The refusal of the only fact of `output`.
fn only_refusal(output: &ComposedAssertions) -> &ComposeRefusal {
    let [row] = output.as_slice() else {
        panic!("one composed fact: {output:?}");
    };
    let CandidateOutcome::Rejected(refusal) = &row.outcome else {
        panic!("the fact is refused: {output:?}");
    };
    refusal
}

/// The refused role `refusal` records.
fn refused_role(refusal: &ComposeRefusal) -> &RefusedRole {
    assert_eq!(refusal.reason(), ComposeReason::InvalidReference);
    let Some(RefusalDetail::Role(role)) = refusal.detail() else {
        panic!("a designation refusal records its role: {refusal:?}");
    };
    role
}

struct Malformed {
    domain: &'static str,
    text: &'static str,
    base_form: &'static str,
    roles: Value,
    path: &'static str,
    slot: StructuralSlot,
    label: ReferenceLabel,
    words: Option<&'static str>,
    cause: DesignationFailure,
}

fn malformed() -> Vec<Malformed> {
    vec![
        // A proper name implied by the verb, given no name to cite.
        Malformed {
            domain: "clinical",
            text: "Started metformin this morning",
            base_form: "start",
            roles: json!([
                {"role": "subject", "value": "", "ref": "named", "identity": "known"},
            ]),
            path: "facts[0].roles[0]",
            slot: StructuralSlot::Subject,
            label: ReferenceLabel::Named,
            words: None,
            cause: DesignationFailure::Uncited,
        },
        // A subject whose name and words the memory spells nowhere.
        Malformed {
            domain: "clinical",
            text: "Started warfarin after the scan",
            base_form: "start",
            roles: json!([
                {"role": "subject", "value": "Neria Lopez", "ref": "named",
                 "identity": "known"},
            ]),
            path: "facts[0].roles[0]",
            slot: StructuralSlot::Subject,
            label: ReferenceLabel::Named,
            words: Some("Neria Lopez"),
            cause: DesignationFailure::Uncited,
        },
        // A proper name whose name and words the memory spells nowhere.
        Malformed {
            domain: "retail",
            text: "I refunded the blender",
            base_form: "refund",
            roles: json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "recipient", "value": "Dalia Ferro", "ref": "named",
                 "identity": "particular"},
            ]),
            path: "facts[0].roles[1]",
            slot: StructuralSlot::Recipient,
            label: ReferenceLabel::Named,
            words: Some("Dalia Ferro"),
            cause: DesignationFailure::Uncited,
        },
        // A description whose words the memory text does not spell.
        Malformed {
            domain: "infrastructure",
            text: "I restarted it",
            base_form: "restart",
            roles: json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "value": "the cluster", "ref": "described",
                 "identity": "particular"},
            ]),
            path: "facts[0].roles[1]",
            slot: StructuralSlot::Object,
            label: ReferenceLabel::Described,
            words: Some("the cluster"),
            cause: DesignationFailure::Uncited,
        },
        // A plural qualifier implied by the verb, described by nothing.
        Malformed {
            domain: "legal",
            text: "I filed the motion together",
            base_form: "file",
            roles: json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "companion", "value": "", "ref": "described",
                 "identity": "members", "members": []},
            ]),
            path: "facts[0].roles[1]",
            slot: StructuralSlot::Qualifiers,
            label: ReferenceLabel::Described,
            words: None,
            cause: DesignationFailure::Uncited,
        },
    ]
}

#[test]
fn a_designation_refusal_records_its_role_and_typed_failure_in_every_position() {
    for case in malformed() {
        let output = compose_one(
            case.text,
            case.text,
            case.base_form,
            "actual",
            case.roles.clone(),
        );
        let refusal = only_refusal(&output);
        assert_eq!(
            refusal.path().to_string(),
            case.path,
            "{}: {refusal:?}",
            case.domain
        );
        let role = refused_role(refusal);
        assert_eq!(
            role.relation().map(RefusedWords::as_str),
            Some(case.base_form),
            "{}",
            case.domain
        );
        assert_eq!(role.slot(), case.slot, "{}", case.domain);
        assert_eq!(role.label(), case.label, "{}", case.domain);
        assert_eq!(
            role.words().map(RefusedWords::as_str),
            case.words,
            "{}",
            case.domain
        );
        assert_eq!(role.cause(), case.cause, "{}", case.domain);
        assert_eq!(
            refusal.detail().map(RefusalDetail::cause),
            Some(RefusalCause::Designation(case.cause)),
            "{}",
            case.domain
        );
    }
}

#[test]
fn only_an_actual_fact_refused_for_its_worded_subject_withholds_its_relation_and_subject() {
    for case in malformed() {
        let output = compose_one(
            case.text,
            case.text,
            case.base_form,
            "actual",
            case.roles.clone(),
        );
        let refusal = only_refusal(&output);
        let withheld = match (case.slot, case.words) {
            (StructuralSlot::Subject, Some(words)) => RefusedFact::new(case.base_form, words),
            _ => None,
        };
        assert_eq!(
            refusal.fact(),
            withheld.as_ref(),
            "{}: {refusal:?}",
            case.domain
        );
    }
    // The same malformed subject under another modality records its detail
    // and withholds nothing.
    let case = &malformed()[0];
    let output = compose_one(
        case.text,
        case.text,
        case.base_form,
        "possible",
        case.roles.clone(),
    );
    let refusal = only_refusal(&output);
    assert_eq!(refusal.fact(), None);
    assert_eq!(refused_role(refusal).cause(), DesignationFailure::Uncited);
    assert_eq!(refused_role(refusal).words(), None);
}

#[test]
fn a_role_the_gate_cannot_place_refuses_nothing_and_withholds_nothing_in_each_domain() {
    // A pro-form nothing names, a listener the source declares none of, and
    // a description with no declared identity: each subject or object is
    // kept open and its fact decodes.
    for (text, base_form, roles) in [
        (
            "She started metformin",
            "start",
            json!([{"role": "subject", "quote": "She", "description": null,
                    "ref": "pro_form", "identity": "known"}]),
        ),
        (
            "I refunded you",
            "refund",
            json!([
                {"role": "subject", "quote": "I", "description": null, "ref": "speaker"},
                {"role": "object", "quote": "you", "description": null, "ref": "addressee"},
            ]),
        ),
        (
            "The clerk filed the motion",
            "file",
            json!([{"role": "subject", "quote": "The clerk", "description": "clerk",
                    "ref": "described"}]),
        ),
    ] {
        let output = compose_one(text, text, base_form, "actual", roles);
        let [row] = output.as_slice() else {
            panic!("{text}: one composed fact: {output:?}");
        };
        assert!(
            matches!(row.outcome, CandidateOutcome::Decoded(_)),
            "{text}: an unplaced role keeps its fact: {output:?}"
        );
    }
}

/// Runs `check` with a compose input over `text` written by Ana.
fn with_input(text: &str, check: impl FnOnce(ComposeInput<'_>)) {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::default(),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 512,
        },
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(
                brain_core::nodes::source_context::SourceIdentity::new("Ana".into()).unwrap(),
            ),
            submitter: None,
            audience: Vec::new(),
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
        crate::framework::assertion_stages::MemoryOrigin {
            source: Some(&source),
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
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 32,
                max_roles: 100,
            },
        },
    )
    .unwrap();
    check(input);
}

#[test]
fn a_fact_link_naming_no_fact_records_its_typed_cause() {
    // Clinical, retail and legal facts each linked to a target that names no
    // fact of the window, or no prior fact of a follow-up that carried none.
    for (text, base_form) in [
        ("I adjusted the dose", "adjust"),
        ("I restocked the shelf", "restock"),
        ("I appealed the ruling", "appeal"),
    ] {
        for (target, cause) in [
            (CandidateRef::Local(0), LinkFailure::NoWindowFact),
            (CandidateRef::Carried(7), LinkFailure::NoPriorFact),
        ] {
            with_input(text, |input| {
                let mut row = fact(text);
                row["predicate"] = json!({"base_form": base_form,
                    "definition": "fixture sense", "symmetric": false});
                row["roles"] = json!([{"role": "subject", "quote": "I", "description": null, "ref": "speaker"}]);
                let document = json!({ "assertions": [row] }).to_string();
                let mut rows = decode(input, &document)
                    .unwrap()
                    .into_value()
                    .as_slice()
                    .to_vec();
                let [composed] = rows.as_mut_slice() else {
                    panic!("{text}: one fact");
                };
                let CandidateOutcome::Decoded(candidate) = &mut composed.outcome else {
                    panic!("{text}: the unlinked fact decodes");
                };
                candidate
                    .replace_links(vec![CandidateLink {
                        kind: LinkKind::Corrects,
                        target,
                    }])
                    .unwrap();
                composed.ordinal -= 1;
                let checked = input.complete(document.len(), rows).unwrap().into_value();
                let refusal = only_refusal(&checked);
                assert_eq!(refusal.reason(), ComposeReason::InvalidReference, "{text}");
                assert_eq!(refusal.path().to_string(), "facts[0].links", "{text}");
                assert_eq!(
                    refusal.detail(),
                    Some(&RefusalDetail::Link(RefusedLink::new(
                        RefusedWords::new(base_form),
                        cause,
                    ))),
                    "{text}"
                );
                assert_eq!(refusal.fact(), None, "{text}");
            });
        }
    }
}
