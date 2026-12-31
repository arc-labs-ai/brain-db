//! A role's name and description are validated against its reference label
//! and where its words are spelled, in any domain, before the role is placed.

use super::*;

/// Where `words` are spelled when the memory reads `text` and its earlier
/// turns and source agents' names read `context`.
fn spelled_in<'t>(text: &'t str, context: &'t str) -> impl Fn(&str) -> Spelling + 't {
    move |words: &str| {
        if text.contains(words) {
            Spelling::Memory
        } else if context.contains(words) {
            Spelling::Context
        } else {
            Spelling::Nowhere
        }
    }
}

fn decode_in<'a>(
    text: &str,
    context: &str,
    reference: Reference,
    identity: Option<WireIdentity>,
    name: Option<&'a str>,
    description: Option<&'a str>,
) -> Result<Designation<'a>, DesignationFailure> {
    decode_quoting(text, context, "", reference, identity, name, description)
}

/// The designation of a role quoting `words`.
fn decode_quoting<'a>(
    text: &str,
    context: &str,
    words: &'a str,
    reference: Reference,
    identity: Option<WireIdentity>,
    name: Option<&'a str>,
    description: Option<&'a str>,
) -> Result<Designation<'a>, DesignationFailure> {
    Designation::decode(
        WireDesignation {
            reference,
            words,
            identity,
            name,
            description,
        },
        &spelled_in(text, context),
    )
}

fn decode<'a>(
    text: &str,
    reference: Reference,
    identity: Option<WireIdentity>,
    name: Option<&'a str>,
    description: Option<&'a str>,
) -> Result<Designation<'a>, DesignationFailure> {
    decode_in(text, "", reference, identity, name, description)
}

#[test]
fn a_named_role_with_only_its_name_is_identified_by_the_name_in_each_domain() {
    for (text, name) in [
        ("Neria Lopez started metformin", "Neria Lopez"),
        ("Order R-2207 shipped late", "R-2207"),
        ("node db-7 was drained", "db-7"),
        ("Brightwater LLC filed the motion", "Brightwater LLC"),
    ] {
        let designation = decode(text, Reference::Named, None, Some(name), None).unwrap();
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name,
                description: None
            }),
            "{text}"
        );
        assert_eq!(designation.identity(), None, "{text}");
    }
}

#[test]
fn a_named_role_carries_its_description_beside_its_name_in_each_domain() {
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
        let designation = decode(
            text,
            Reference::Named,
            Some(WireIdentity::Particular),
            Some(name),
            Some(description),
        )
        .unwrap();
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name,
                description: Some(description),
            }),
            "{text}"
        );
        assert_eq!(designation.identity(), Some(WireIdentity::Particular));
    }
}

#[test]
fn a_described_role_with_only_its_description_is_a_description_never_a_name_in_each_domain() {
    for (text, description) in [
        (
            "the attending physician signed the chart",
            "attending physician",
        ),
        ("the returned blender was refunded", "returned blender"),
        ("the standby generator tripped", "standby generator"),
        ("the presiding judge recused", "presiding judge"),
    ] {
        let designation = decode(
            text,
            Reference::Described,
            Some(WireIdentity::Particular),
            None,
            Some(description),
        )
        .unwrap();
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Described { description }),
            "{text}"
        );
    }
}

#[test]
fn a_generic_description_may_omit_its_description_in_each_domain() {
    for (text, description) in [
        ("nurses check the drip hourly", "nurses"),
        ("customers love this blend", "customers"),
        ("replicas lag under load", "replicas"),
        ("tenants must give notice", "tenants"),
    ] {
        for given in [None, Some(description)] {
            let designation = decode(
                text,
                Reference::Described,
                Some(WireIdentity::Generic),
                None,
                given,
            )
            .unwrap();
            assert_eq!(designation.form(), Form::Mention(Mention::Kind), "{text}");
        }
    }
}

#[test]
fn a_role_with_neither_a_name_nor_a_description_is_described_by_its_own_cited_words() {
    for (text, words, identity) in [
        (
            "the surgeon operated",
            "the surgeon",
            Some(WireIdentity::Particular),
        ),
        (
            "the courier arrived",
            "the courier",
            Some(WireIdentity::Known),
        ),
        (
            "both replicas lagged",
            "both replicas",
            Some(WireIdentity::Members),
        ),
        ("the lessor objected", "the lessor", None),
    ] {
        let designation =
            decode_quoting(text, "", words, Reference::Described, identity, None, None)
                .unwrap_or_else(|failure| panic!("{text}: refused: {failure:?}"));
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Described { description: words }),
            "{text}"
        );
        assert!(!designation.ignored(), "{text}: nothing given was dropped");
        // With no cited words of its own, nothing designates the individual.
        assert_eq!(
            decode(text, Reference::Described, identity, None, None),
            Err(DesignationFailure::Uncited),
            "{text}"
        );
    }
}

#[test]
fn a_blank_name_or_description_is_dropped_and_noted_never_refusing_cited_words() {
    let text = "Neria Lopez, the patient, was discharged";
    for blank in ["", "   "] {
        for (reference, words, name, description, form) in [
            (
                Reference::Named,
                "Neria Lopez",
                Some(blank),
                None,
                Mention::Named {
                    name: "Neria Lopez",
                    description: None,
                },
            ),
            (
                Reference::Named,
                "Neria Lopez",
                Some("Neria Lopez"),
                Some(blank),
                Mention::Named {
                    name: "Neria Lopez",
                    description: None,
                },
            ),
            (
                Reference::Described,
                "the patient",
                None,
                Some(blank),
                Mention::Described {
                    description: "the patient",
                },
            ),
            (
                Reference::ProForm,
                "she",
                Some(blank),
                None,
                Mention::ProForm {
                    antecedent: None,
                    description: None,
                },
            ),
        ] {
            let designation = decode_quoting(
                text,
                "",
                words,
                reference,
                Some(WireIdentity::Particular),
                name,
                description,
            )
            .unwrap_or_else(|failure| panic!("{reference:?} {name:?} refused: {failure:?}"));
            assert_eq!(designation.form(), Form::Mention(form), "{reference:?}");
            assert!(
                designation.ignored(),
                "{reference:?}: the blank field is noted"
            );
        }
    }
}

#[test]
fn a_description_spelled_nowhere_is_dropped_and_noted_in_each_domain() {
    for (text, words, name, description) in [
        (
            "Neria Lopez, the CTO, resigned",
            "Neria Lopez",
            "Neria Lopez",
            "chief technology officer",
        ),
        (
            "db-7, the primary, failed over",
            "db-7",
            "db-7",
            "primary database",
        ),
        (
            "the blender shipped",
            "the blender",
            "Vortex 9",
            "kitchen blender",
        ),
    ] {
        let designation = decode_quoting(
            text,
            "",
            words,
            Reference::Named,
            Some(WireIdentity::Particular),
            Some(name),
            Some(description),
        )
        .unwrap_or_else(|failure| panic!("{text}: refused: {failure:?}"));
        let kept = if text.contains(name) { name } else { words };
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name: kept,
                description: None
            }),
            "{text}"
        );
        assert!(designation.ignored(), "{text}");
    }
    // A described role falls back on its own words; with none it is refused.
    let described = |words| {
        decode_quoting(
            "the trustee objected",
            "",
            words,
            Reference::Described,
            Some(WireIdentity::Particular),
            None,
            Some("bankruptcy trustee"),
        )
    };
    let kept = described("the trustee").unwrap();
    assert_eq!(
        kept.form(),
        Form::Mention(Mention::Described {
            description: "the trustee"
        })
    );
    assert!(kept.ignored());
    assert_eq!(described(""), Err(DesignationFailure::Uncited));
}

#[test]
fn a_name_spelled_nowhere_is_ignored_and_the_role_named_by_its_words_in_each_domain() {
    for (text, words, name, description) in [
        (
            "the blender shipped",
            "the blender",
            "Vortex 9",
            Some("blender"),
        ),
        (
            "the trustee objected",
            "the trustee",
            "Ilse Varga",
            Some("trustee"),
        ),
        ("Priya booked the room", "Priya", "Priya Raman", None),
        ("node seven drained", "node seven", "db-7", None),
    ] {
        let designation = decode_quoting(
            text,
            "",
            words,
            Reference::Named,
            Some(WireIdentity::Particular),
            Some(name),
            description,
        )
        .unwrap_or_else(|failure| panic!("{text}: an uncited name refused: {failure:?}"));
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name: words,
                description
            }),
            "{text}"
        );
        assert!(designation.ignored(), "{text}: the ignored name is noted");
    }
    // A role with no words of its own has nothing to be named by.
    assert_eq!(
        decode_quoting(
            "the blender shipped",
            "",
            " ",
            Reference::Named,
            None,
            Some("Vortex 9"),
            None,
        ),
        Err(DesignationFailure::Uncited)
    );
}

#[test]
fn a_named_role_without_a_name_is_named_by_its_own_cited_words_in_each_domain() {
    for (text, words, description) in [
        (
            "Ilse Varga, the trustee, objected",
            "Ilse Varga",
            Some("trustee"),
        ),
        ("Ward 7B is closed tonight", "Ward 7B", None),
        ("the courier left parcel QX-118 outside", "QX-118", None),
        (
            "Corvel, our north warehouse, is full",
            "Corvel",
            Some("north warehouse"),
        ),
    ] {
        let designation = decode_quoting(
            text,
            "",
            words,
            Reference::Named,
            Some(WireIdentity::Particular),
            None,
            description,
        )
        .unwrap_or_else(|failure| panic!("{text}: refused: {failure:?}"));
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name: words,
                description
            }),
            "{text}"
        );
        assert!(!designation.ignored(), "{text}: nothing given was dropped");
    }
    // Words spelled only in an earlier turn may name the referent; words
    // spelled nowhere cannot.
    let earlier = decode_quoting(
        "she signed it",
        "Ilse Varga filed first",
        "Ilse Varga",
        Reference::Named,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        earlier.form(),
        Form::Mention(Mention::Named {
            name: "Ilse Varga",
            description: None
        })
    );
    assert_eq!(
        decode_quoting(
            "she signed it",
            "",
            "Ilse Varga",
            Reference::Named,
            None,
            None,
            None,
        ),
        Err(DesignationFailure::Uncited)
    );
}

#[test]
fn a_described_role_given_a_name_keeps_its_description_and_drops_the_name_whatever_its_identity() {
    // Plant log, warehouse note and court record.
    for (text, words, name, description) in [
        ("pump P-7 lost pressure", "pump P-7", "P-7", "pump"),
        (
            "the north dock flooded",
            "the north dock",
            "Dock 4",
            "north dock",
        ),
        (
            "the presiding judge recused",
            "the presiding judge",
            "Judge Amari",
            "presiding judge",
        ),
    ] {
        for identity in [
            None,
            Some(WireIdentity::Particular),
            Some(WireIdentity::Known),
            Some(WireIdentity::Generic),
            Some(WireIdentity::Members),
        ] {
            for given in [None, Some(description)] {
                let designation = decode_quoting(
                    text,
                    "",
                    words,
                    Reference::Described,
                    identity,
                    Some(name),
                    given,
                )
                .unwrap_or_else(|failure| panic!("{text} {identity:?}: refused: {failure:?}"));
                let expected = if identity == Some(WireIdentity::Generic) {
                    Mention::Kind
                } else {
                    Mention::Described {
                        description: given.unwrap_or(words),
                    }
                };
                assert_eq!(
                    designation.form(),
                    Form::Mention(expected),
                    "{text} {identity:?} {given:?}"
                );
                assert!(
                    designation.ignored(),
                    "{text} {identity:?} {given:?}: the dropped name is noted"
                );
            }
        }
    }
}

#[test]
fn a_name_or_description_spelled_only_in_earlier_turns_or_the_source_is_cited_in_each_domain() {
    // `context` holds the earlier turns and the source agents' names.
    for (text, context, name, description) in [
        (
            "Imre signed it this morning",
            "Dr. Imre Hal, the attending physician, reviewed the chart",
            "Imre Hal",
            "attending physician",
        ),
        (
            "Kestrel restarted the cluster",
            "Kestrel Ops is the on-call team",
            "Kestrel Ops",
            "on-call team",
        ),
        (
            "Ilse objected again",
            "Ilse Varga, the trustee, filed first",
            "Ilse Varga",
            "trustee",
        ),
    ] {
        let designation = decode_in(
            text,
            context,
            Reference::Named,
            Some(WireIdentity::Known),
            Some(name),
            Some(description),
        )
        .unwrap();
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::Named {
                name,
                description: Some(description),
            }),
            "{text}"
        );
        assert!(!designation.ignored(), "{text}");
        // Spelled nowhere it may be cited from, the same name is ignored and
        // the role is named by its own words.
        let words = text.split_whitespace().next().expect("a first word");
        let uncited = decode_quoting(
            text,
            "",
            words,
            Reference::Named,
            Some(WireIdentity::Known),
            Some(name),
            None,
        )
        .unwrap();
        assert_eq!(
            uncited.form(),
            Form::Mention(Mention::Named {
                name: words,
                description: None,
            }),
            "{text}"
        );
        assert!(uncited.ignored(), "{text}");
    }
}

#[test]
fn a_description_of_a_roles_own_words_is_cited_by_the_memory_text_alone() {
    for (text, context, description) in [
        (
            "the surgeon closed",
            "the attending surgeon scrubbed in",
            "attending surgeon",
        ),
        (
            "the unit was returned",
            "the returned blender arrived",
            "returned blender",
        ),
        (
            "the generator tripped",
            "the standby generator was serviced",
            "standby generator",
        ),
    ] {
        assert_eq!(
            decode_in(
                text,
                context,
                Reference::Described,
                Some(WireIdentity::Particular),
                None,
                Some(description),
            ),
            Err(DesignationFailure::Uncited),
            "{text}"
        );
    }
}

#[test]
fn a_pro_form_designates_by_its_antecedent_name_or_else_its_description() {
    // The antecedent may be spelled outside the memory text (its preceding
    // turns), so it is passed on for the gate to check, not cited here.
    let designation = decode(
        "she was discharged",
        Reference::ProForm,
        Some(WireIdentity::Known),
        Some("Mrs. Lind"),
        None,
    )
    .unwrap();
    assert_eq!(
        designation.form(),
        Form::Mention(Mention::ProForm {
            antecedent: Some("Mrs. Lind"),
            description: None,
        })
    );
    let bare = decode("it sold out", Reference::ProForm, None, None, None).unwrap();
    assert_eq!(
        bare.form(),
        Form::Mention(Mention::ProForm {
            antecedent: None,
            description: None,
        })
    );
    // A referent the memory or its earlier turns only describe is designated
    // by that description.
    for (text, context, description) in [
        (
            "The night nurse checked the drip. She left at six.",
            "",
            "night nurse",
        ),
        (
            "It tripped again",
            "the standby generator was serviced",
            "standby generator",
        ),
        (
            "He appealed the ruling",
            "the defendant was sentenced",
            "defendant",
        ),
    ] {
        let designation = decode_in(
            text,
            context,
            Reference::ProForm,
            Some(WireIdentity::Known),
            None,
            Some(description),
        )
        .unwrap();
        assert_eq!(
            designation.form(),
            Form::Mention(Mention::ProForm {
                antecedent: None,
                description: Some(description),
            }),
            "{text}"
        );
    }
    // A description spelled nowhere it may be cited from is dropped and
    // noted; the pro-form is kept for the gate to place or hold open.
    let uncited = decode(
        "it failed over",
        Reference::ProForm,
        Some(WireIdentity::Known),
        None,
        Some("primary database"),
    )
    .unwrap();
    assert_eq!(
        uncited.form(),
        Form::Mention(Mention::ProForm {
            antecedent: None,
            description: None,
        })
    );
    assert!(uncited.ignored());
}

#[test]
fn an_agent_of_the_utterance_is_decided_by_its_label_and_ignores_a_name_or_description() {
    for reference in [
        Reference::Speaker,
        Reference::Addressee,
        Reference::Reader,
        Reference::Narrator,
    ] {
        let text = "Velk, the dispatcher: I rerouted the truck";
        let plain = decode(text, reference, None, None, None).unwrap();
        assert_eq!(plain.form(), Form::Agent(reference), "{reference:?}");
        assert!(!plain.ignored(), "{reference:?}");
        // Neither field is checked: blank or uncited words are ignored too.
        for (name, description) in [
            (Some("Velk"), None),
            (None, Some("dispatcher")),
            (Some("Velk"), Some("dispatcher")),
            (Some("  "), None),
            (None, Some("night-shift supervisor")),
        ] {
            let designation = decode(text, reference, None, name, description).unwrap();
            assert_eq!(
                designation.form(),
                Form::Agent(reference),
                "{reference:?} {name:?} {description:?}"
            );
            assert!(
                designation.ignored(),
                "{reference:?} {name:?} {description:?}"
            );
        }
    }
}

#[test]
fn a_speaker_group_keeps_a_description_the_memory_spells_and_ignores_a_name_in_each_domain() {
    // Clinical handover, retail chat and family note.
    for (text, description) in [
        ("our ward is short-staffed tonight", "ward"),
        ("our store team restocked the shelf", "store team"),
        ("our family moved to Lyon", "family"),
    ] {
        let plain = decode(text, Reference::SpeakerGroup, None, None, None).unwrap();
        assert_eq!(plain.form(), Form::Group { description: None }, "{text}");
        assert!(!plain.ignored(), "{text}");
        let padded = format!("  {description} ");
        let described = decode(text, Reference::SpeakerGroup, None, None, Some(&padded)).unwrap();
        assert_eq!(
            described.form(),
            Form::Group {
                description: Some(description)
            },
            "{text}"
        );
        assert!(!described.ignored(), "{text}");
        // A name is ignored beside a kept description.
        let named = decode(
            text,
            Reference::SpeakerGroup,
            None,
            Some("Velk"),
            Some(description),
        )
        .unwrap();
        assert_eq!(
            named.form(),
            Form::Group {
                description: Some(description)
            },
            "{text}"
        );
        assert!(named.ignored(), "{text}");
    }
}

#[test]
fn a_speaker_group_description_that_is_blank_or_uncited_is_ignored_never_refused() {
    let text = "T told us about the move";
    for description in ["  ", "friends", "the household"] {
        let designation = decode_in(
            text,
            "friends",
            Reference::SpeakerGroup,
            None,
            None,
            Some(description),
        )
        .unwrap();
        assert_eq!(
            designation.form(),
            Form::Group { description: None },
            "{description:?}"
        );
        assert!(designation.ignored(), "{description:?}");
    }
}

#[test]
fn a_name_and_description_are_trimmed_before_they_are_cited() {
    let text = "Ilse Varga, the trustee, objected";
    let designation = decode(
        text,
        Reference::Named,
        None,
        Some("  Ilse Varga "),
        Some(" trustee"),
    )
    .unwrap();
    assert_eq!(
        designation.form(),
        Form::Mention(Mention::Named {
            name: "Ilse Varga",
            description: Some("trustee"),
        })
    );
}

/// What a canonical designation says, given back as composer input.
fn canonical_wire<'a>(designation: &Designation<'a>, words: &'a str) -> WireDesignation<'a> {
    let (reference, name, description) = match designation.form() {
        Form::Agent(reference) => (reference, None, None),
        Form::Group { description } => (Reference::SpeakerGroup, None, description),
        Form::Mention(Mention::Named { name, description }) => {
            (Reference::Named, Some(name), description)
        }
        Form::Mention(Mention::Described { description }) => {
            (Reference::Described, None, Some(description))
        }
        Form::Mention(Mention::Kind) => (Reference::Described, None, None),
        Form::Mention(Mention::ProForm {
            antecedent,
            description,
        }) => (Reference::ProForm, antecedent, description),
    };
    WireDesignation {
        reference,
        words,
        identity: designation.identity(),
        name,
        description,
    }
}

#[test]
fn every_designation_shape_canonicalizes_idempotently_and_is_refused_only_without_cited_words() {
    // Pharmacy note, fleet log and lease file: the memory text, its earlier
    // turns, a name, a description and the role's own words each spelled in
    // the memory, only in the context, or nowhere.
    let domains = [
        (
            "Pharmacist Odile Brandt flagged the warfarin refill",
            "Odile Brandt runs the night counter",
            ["Odile Brandt", "night counter", "Dr. Kessel"],
            ["pharmacist", "night counter", "dispensing lead"],
            ["Pharmacist Odile Brandt", "Odile Brandt", "the courier"],
        ),
        (
            "Truck HX-40 idled at the south depot",
            "the south depot is the overflow yard",
            ["HX-40", "overflow yard", "Unit 9"],
            ["south depot", "overflow yard", "regional hub"],
            ["the south depot", "Truck HX-40", "the ferry"],
        ),
        (
            "the landlord Marek Zielinski renewed the lease",
            "Marek Zielinski owns the building",
            ["Marek Zielinski", "building", "M. Zed"],
            ["landlord", "building", "property manager"],
            ["the landlord", "Marek Zielinski", "the tenant"],
        ),
    ];
    let references = [
        Reference::Speaker,
        Reference::Addressee,
        Reference::Reader,
        Reference::Narrator,
        Reference::SpeakerGroup,
        Reference::Named,
        Reference::ProForm,
        Reference::Described,
    ];
    let identities = [
        None,
        Some(WireIdentity::Known),
        Some(WireIdentity::Members),
        Some(WireIdentity::Particular),
        Some(WireIdentity::Generic),
    ];
    for (text, context, names, descriptions, own_words) in domains {
        let spell = spelled_in(text, context);
        let given_names = [
            None,
            Some(""),
            Some(" "),
            Some(names[0]),
            Some(names[1]),
            Some(names[2]),
        ];
        let given_descriptions = [
            None,
            Some(""),
            Some(descriptions[0]),
            Some(descriptions[1]),
            Some(descriptions[2]),
        ];
        let all_words = [own_words[0], own_words[1], own_words[2], "", "  "];
        for reference in references {
            for identity in identities {
                for name in given_names {
                    for description in given_descriptions {
                        for words in all_words {
                            let wire = WireDesignation {
                                reference,
                                words,
                                identity,
                                name,
                                description,
                            };
                            let case = format!(
                                "{text}: {reference:?} {identity:?} name {name:?} \
                                 description {description:?} words {words:?}"
                            );
                            let Ok(designation) = Designation::decode(wire, &spell) else {
                                // A refusal happens only when the role
                                // designates an individual and no words it
                                // may designate by are cited.
                                let usable = |words: Option<&str>, beyond_memory: bool| {
                                    words.map(str::trim).is_some_and(|words| {
                                        !words.is_empty()
                                            && match spell(words) {
                                                Spelling::Memory => true,
                                                Spelling::Context => beyond_memory,
                                                Spelling::Nowhere => false,
                                            }
                                    })
                                };
                                let designating = match reference {
                                    Reference::Named => {
                                        identity == Some(WireIdentity::Generic)
                                            || usable(name, true)
                                            || usable(Some(words), true)
                                            || usable(description, false)
                                    }
                                    Reference::Described => {
                                        identity == Some(WireIdentity::Generic)
                                            || usable(description, false)
                                            || usable(Some(words), false)
                                    }
                                    _ => true,
                                };
                                assert!(!designating, "{case}: refused with cited words");
                                continue;
                            };
                            let again =
                                Designation::decode(canonical_wire(&designation, words), &spell)
                                    .unwrap_or_else(|failure| {
                                        panic!("{case}: canonical form refused: {failure:?}")
                                    });
                            assert_eq!(again.form(), designation.form(), "{case}: not idempotent");
                            assert!(!again.ignored(), "{case}: canonical form drops a field");
                            // Every given field the canonical form does not
                            // carry is noted as dropped.
                            let canonical = canonical_wire(&designation, words);
                            let carried = |given: Option<&str>, kept: Option<&str>| {
                                given.is_none() || given.map(str::trim) == kept
                            };
                            let kind_description =
                                matches!(designation.form(), Form::Mention(Mention::Kind))
                                    && description.map(str::trim).is_some_and(|description| {
                                        !description.is_empty()
                                            && spell(description) == Spelling::Memory
                                    });
                            let dropped = !carried(name, canonical.name)
                                || !(carried(description, canonical.description)
                                    || kind_description);
                            assert_eq!(designation.ignored(), dropped, "{case}: diagnostic");
                        }
                    }
                }
            }
        }
    }
    // Words cited in the memory text designate whatever else is given.
    for reference in [Reference::Named, Reference::Described] {
        let designation = decode_quoting(
            "the night auditor balanced the ledger",
            "",
            "the night auditor",
            reference,
            Some(WireIdentity::Particular),
            Some(" "),
            Some("nowhere spelled"),
        );
        assert!(designation.is_ok(), "{reference:?}");
    }
}
