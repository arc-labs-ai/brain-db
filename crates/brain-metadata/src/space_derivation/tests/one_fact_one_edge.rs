use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateEntityRef, CandidateRole, CandidateSlot, NamedMention,
};
use brain_core::nodes::{Modality, PropertyValues, StateProperty, StructuralSlot};

fn relations(db: &crate::MetadataDb) -> Vec<brain_core::Relation> {
    let read = db.read_txn().unwrap();
    let table = read.open_table(RELATION_METADATA_TABLE).unwrap();
    table
        .iter()
        .unwrap()
        .map(|entry| {
            let (id, row) = entry.unwrap();
            relation_from_metadata(RelationId::from_bytes(id.value()), &row.value())
        })
        .filter(|relation| !relation.tombstoned && relation.superseded_by.is_none())
        .collect()
}

fn subject_role(value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot {
        slot: StructuralSlot::Subject,
        value,
    }
}

fn object_role(value: CandidateSlot) -> CandidateRole {
    CandidateRole::Slot {
        slot: StructuralSlot::Object,
        value,
    }
}

fn qualifier(label: &str, value: CandidateSlot) -> CandidateRole {
    CandidateRole::Qualifier {
        label: label.into(),
        value,
    }
}

/// One memory, two events at one circumstance, and the noun-phrase
/// association of the same pair.
struct Circumstance {
    text: &'static str,
    subject: (&'static str, &'static str),
    place: (&'static str, &'static str),
    events: [&'static str; 2],
    label: &'static str,
}

/// Distinct predicates can bind the same roles and entities.
#[test]
fn distinct_assertions_about_the_same_endpoints_keep_their_own_senses() {
    let domains = [
        Circumstance {
            text: "Sensor T-12 in Warehouse B read 37.5 C and rose above the threshold.",
            subject: ("Sensor T-12", "thing"),
            place: ("Warehouse B", "place"),
            events: ["read", "rose"],
            label: "location",
        },
        Circumstance {
            text: "Kai Moreno at Ward 3 was examined and then discharged.",
            subject: ("Kai Moreno", "person"),
            place: ("Ward 3", "place"),
            events: ["examined", "discharged"],
            label: "ward",
        },
        Circumstance {
            text: "Novum Ltd at Lisbon Office signed the lease and paid the deposit.",
            subject: ("Novum Ltd", "organization"),
            place: ("Lisbon Office", "place"),
            events: ["signed", "paid"],
            label: "office",
        },
    ];
    for domain in &domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, domain.text, &[domain.subject, domain.place]);
        for event in domain.events {
            let roles = vec![
                subject_role(input.finding(domain.subject.0)),
                qualifier(domain.label, input.finding(domain.place.0)),
            ];
            input.push(AssertionKind::Event, event, roles, Vec::new(), None);
        }
        let roles = vec![
            subject_role(input.finding(domain.subject.0)),
            object_role(input.finding(domain.place.0)),
        ];
        input.push_association(roles);
        input.publish(&db, first, 10);
        let edges = relations(&db);
        assert_eq!(edges.len(), 3, "{}", domain.label);
        let labels: Vec<_> = edges
            .iter()
            .filter_map(|edge| edge.open_label.as_ref())
            .collect();
        assert_eq!(labels.len(), edges.len());
        for surface in domain.events {
            assert!(
                labels.iter().any(|label| {
                    label.text == surface
                        && label.role.as_ref().and_then(|role| role.name()) == Some(domain.label)
                }),
                "{surface}: {labels:?}"
            );
        }
    }
}

/// Reciprocity does not collapse two separately cited edges.
#[test]
fn reciprocal_assertions_keep_each_original_direction_and_source() {
    let domains = [
        (
            ["Tom is Leah's friend.", "Leah is Tom's friend."],
            "friend",
            ("Tom", "Leah"),
            "person",
        ),
        (
            [
                "Pump P-7 pairs with Pump P-8.",
                "Pump P-8 pairs with Pump P-7.",
            ],
            "pairs",
            ("Pump P-7", "Pump P-8"),
            "thing",
        ),
        (
            [
                "Novum Ltd partners Vega Labs.",
                "Vega Labs partners Novum Ltd.",
            ],
            "partners",
            ("Novum Ltd", "Vega Labs"),
            "organization",
        ),
    ];
    for (texts, surface, (left, right), kind) in domains {
        for symmetric in [true, false] {
            let (_dir, db, first) = fixture();
            seed_memory(&db, memory(2), Some(SUBJECT));
            let schema = vocabulary(&db);
            for (slot, (text, (from, to))) in
                texts.iter().zip([(left, right), (right, left)]).enumerate()
            {
                let input = FixtureExtraction::new(&schema, text, &[(from, kind), (to, kind)]);
                let mut input = if symmetric {
                    input.symmetric_senses()
                } else {
                    input
                };
                input.candidate(AssertionKind::State, surface, &[from, to]);
                let memory_id = if slot == 0 { first } else { memory(2) };
                input.publish(&db, memory_id, 10 + slot as u64);
            }
            let edges = relations(&db);
            assert_eq!(edges.len(), 2, "{surface}");
            assert!(edges.iter().all(|edge| edge.is_symmetric == symmetric));
            assert!(edges.iter().any(|edge| edge.evidence == [first]));
            assert!(edges.iter().any(|edge| edge.evidence == [memory(2)]));
            assert_eq!(edges[0].from_entity, edges[1].to_entity);
            assert_eq!(edges[0].to_entity, edges[1].from_entity);
        }
    }
}

/// Both projections are counted when one memory supplies two assertions.
#[test]
fn every_assertion_edge_of_one_memory_is_counted() {
    let domains = [
        (
            "Tom is Leah's friend and Leah is Tom's friend.",
            "friend",
            ("Tom", "Leah"),
            "person",
        ),
        (
            "Pump P-7 pairs with Pump P-8 and Pump P-8 pairs with Pump P-7.",
            "pairs",
            ("Pump P-7", "Pump P-8"),
            "thing",
        ),
        (
            "Novum Ltd partners Vega Labs and Vega Labs partners Novum Ltd.",
            "partners",
            ("Novum Ltd", "Vega Labs"),
            "organization",
        ),
    ];
    for (text, surface, (left, right), kind) in domains {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, text, &[(left, kind), (right, kind)])
            .symmetric_senses();
        input.candidate(AssertionKind::State, surface, &[left, right]);
        input.candidate(AssertionKind::State, surface, &[right, left]);
        let (mut applied, rows) = input.publish(&db, first, 10);
        assert_eq!(rows.assertions().len(), 2, "{surface}: both facts admitted");
        let edges = relations(&db);
        assert_eq!(edges.len(), 2, "{surface}");
        assert!(edges
            .iter()
            .all(|edge| applied.relations().contains(&edge.id)));
        assert_eq!(
            applied.outcome().receipt().counts().relations,
            2,
            "{surface}"
        );
        let created: Vec<_> = applied
            .take_committed()
            .objects()
            .iter()
            .filter(|object| matches!(object, CommittedObject::RelationCreated { .. }))
            .cloned()
            .collect();
        assert_eq!(created.len(), 2, "{surface}: {created:?}");
    }
}

/// Facilities "Priya manages Warehouse B", HR "Neria Chen leads Acme Corp"
/// and clinic "Ravi Kumar takes Amlodipine", with no time stated: the state
/// holds from the instant it was said, exactly as a stated property value of
/// the same memory does.
#[test]
fn a_present_tense_state_starts_when_it_was_said() {
    const SAID: u64 = 1_765_000_000_123_456_789;
    let domains = [
        (
            "Priya manages Warehouse B.",
            "manages",
            ("Priya", "person"),
            ("Warehouse B", "place"),
        ),
        (
            "Neria Chen leads Acme Corp.",
            "leads",
            ("Neria Chen", "person"),
            ("Acme Corp", "organization"),
        ),
        (
            "Ravi Kumar takes Amlodipine.",
            "takes",
            ("Ravi Kumar", "person"),
            ("Amlodipine", "thing"),
        ),
    ];
    for (text, surface, subject, object) in domains {
        for property in [
            None,
            Some(StateProperty::new(surface, PropertyValues::Many).unwrap()),
        ] {
            let (_dir, db, first) = fixture();
            let schema = vocabulary(&db);
            let mut input = FixtureExtraction::new(&schema, text, &[subject, object]);
            input.ingested_at(SAID);
            let roles = vec![
                subject_role(input.finding(subject.0)),
                object_role(input.finding(object.0)),
            ];
            let stated = property.is_some();
            input.push(AssertionKind::State, surface, roles, Vec::new(), property);
            input.publish(&db, first, 10);
            let [edge] = relations(&db).try_into().unwrap();
            assert_eq!(
                edge.valid_from_unix_nanos,
                Some(SAID),
                "{text} (property: {stated})"
            );
            assert_eq!(edge.valid_to_unix_nanos, None);
        }
    }
}

/// Equipment, aviation and pharmacy: a memory names the referent by its
/// longer name and its bare code; a later memory naming only the code means
/// the same entity.
#[test]
fn a_later_memory_naming_only_the_code_means_the_same_entity() {
    let domains = [
        (
            "Sensor T-12 reads 36.1 C.",
            "Sensor T-12",
            "T-12",
            "T-12 was recalibrated.",
        ),
        (
            "Flight UA-917 lands at 9.",
            "Flight UA-917",
            "UA-917",
            "UA-917 was delayed.",
        ),
        (
            "Lot B12-7 passed release.",
            "Lot B12-7",
            "B12-7",
            "B12-7 was shipped.",
        ),
    ];
    for (first_text, name, code, later_text) in domains {
        let (_dir, db, first) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let schema = vocabulary(&db);
        let mut input = FixtureExtraction::new(&schema, first_text, &[(name, "thing")]);
        let CandidateSlot::Entity(mut named) = input.finding(name) else {
            unreachable!()
        };
        named.record_resolved_name(code).unwrap();
        input.push(
            AssertionKind::State,
            first_text.split_whitespace().nth(2).unwrap(),
            vec![subject_role(CandidateSlot::Entity(named))],
            Vec::new(),
            None,
        );
        let (applied, _) = input.publish(&db, first, 10);
        let [entity] = applied.entities() else {
            panic!("{name}: one entity");
        };
        let entity = *entity;

        let mut input = FixtureExtraction::new(&schema, later_text, &[]);
        let mut by_code = CandidateEntity::new(
            CandidateEntityRef::Named(NamedMention {
                span: citation(later_text, code),
                label: None,
            }),
            None,
            false,
        );
        by_code.record_resolved_name(code).unwrap();
        input.push(
            AssertionKind::Event,
            later_text.split_whitespace().nth(2).unwrap(),
            vec![subject_role(CandidateSlot::Entity(by_code))],
            Vec::new(),
            None,
        );
        let (applied, _) = input.publish(&db, memory(2), 11);
        assert_eq!(applied.entities(), [entity], "{code}");
    }
}

/// Contract renewal, a prescription and a trial enrolment, first stated as
/// planned and later as done: one relation whose modality is the later
/// statement's, the earlier kept on record as superseded.
#[test]
fn relation_restatements_keep_each_sources_modality() {
    let domains = [
        (
            [
                "Acme Corp plans to renew Contract 7.",
                "Acme Corp did renew Contract 7.",
            ],
            "renew",
            [("Acme Corp", "organization"), ("Contract 7", "thing")],
        ),
        (
            [
                "Ravi Kumar may start Amlodipine.",
                "Ravi Kumar did start Amlodipine.",
            ],
            "start",
            [("Ravi Kumar", "person"), ("Amlodipine", "thing")],
        ),
        (
            ["Site 4 will enrol Cohort A.", "Site 4 did enrol Cohort A."],
            "enrol",
            [("Site 4", "place"), ("Cohort A", "organization")],
        ),
    ];
    for (texts, surface, names) in domains {
        let (_dir, db, first) = fixture();
        seed_memory(&db, memory(2), Some(SUBJECT));
        let schema = vocabulary(&db);
        for (slot, (text, modality)) in texts
            .iter()
            .zip([Modality::Intended, Modality::Actual])
            .enumerate()
        {
            let mut input = FixtureExtraction::new(&schema, text, &names).with_modality(modality);
            input.candidate(AssertionKind::Event, surface, &[names[0].0, names[1].0]);
            let memory_id = if slot == 0 { first } else { memory(2) };
            input.publish(&db, memory_id, 10 + slot as u64);
        }
        let edges = relations(&db);
        assert_eq!(edges.len(), 2, "{surface}");
        for (source, modality) in [
            (first, brain_core::nodes::assertion::Modality::Planned),
            (memory(2), brain_core::nodes::assertion::Modality::Actual),
        ] {
            assert!(edges
                .iter()
                .any(|edge| edge.evidence == [source] && edge.modality == modality));
        }
    }
}

/// Friendship, paired equipment and a partnership: a sealed derivation reads
/// back with each sense's reciprocity as the composer marked it.
#[test]
fn a_sealed_derivation_keeps_whether_each_sense_reads_both_ways() {
    let domains = [
        ("Tom is Leah's friend.", "friend", ["Tom", "Leah"], "person"),
        (
            "Pump P-7 pairs with Pump P-8.",
            "pairs",
            ["Pump P-7", "Pump P-8"],
            "thing",
        ),
        (
            "Novum Ltd partners Vega Labs.",
            "partners",
            ["Novum Ltd", "Vega Labs"],
            "organization",
        ),
    ];
    for (text, surface, names, kind) in domains {
        for symmetric in [true, false] {
            let (_dir, db, first) = fixture();
            let schema = vocabulary(&db);
            let input =
                FixtureExtraction::new(&schema, text, &[(names[0], kind), (names[1], kind)]);
            let mut input = if symmetric {
                input.symmetric_senses()
            } else {
                input
            };
            input.candidate(AssertionKind::State, surface, &names);
            let derivation = input.prepare(&db, first, AT);
            let sealed = derivation.seal_body(&keys()).unwrap();
            let opened = SpaceDerivation::open(
                identity(),
                NAMESPACE,
                derivation.origin(),
                Some(SUBJECT),
                derivation.stamp(),
                DerivationSeal {
                    bytes: &sealed,
                    source_text: Some(text),
                },
                &keys(),
            )
            .unwrap();
            // The sense, reciprocity included, survives the seal.
            assert_eq!(opened, derivation, "{surface}");
        }
    }
}

/// One replaced-value case: the affirmed fact, the denied one it replaces
/// (or a plain denial without a replacer), and which entity pairs carry a
/// negative edge afterwards.
struct Replacement {
    text: &'static str,
    names: &'static [(&'static str, &'static str)],
    held: Option<(&'static str, &'static str, &'static str, &'static str)>,
    denied: (&'static str, &'static str, &'static str, &'static str),
}

/// The assertion's polarity qualifies every role pair it supplied.
#[test]
fn denied_sources_retain_their_original_role_pairs() {
    use brain_core::nodes::assertion_derivation::{CandidateLink, CandidateRef};
    use brain_core::nodes::{LinkKind, Polarity};
    // (subject, verb, label of the shared qualifier, shared filler), with the
    // object of the held fact first and the denied fact's object last.
    let cases = [
        Replacement {
            text: "Dr. Imani prescribed amlodipine for the patient, not lisinopril.",
            names: &[
                ("Dr. Imani", "person"),
                ("amlodipine", "thing"),
                ("patient", "person"),
                ("lisinopril", "thing"),
            ],
            held: Some(("Dr. Imani", "prescribed", "amlodipine", "patient")),
            denied: ("Dr. Imani", "prescribed", "lisinopril", "patient"),
        },
        Replacement {
            text: "FreightCo delivered the pallets to warehouse B instead of warehouse A.",
            names: &[
                ("FreightCo", "organization"),
                ("warehouse B", "place"),
                ("pallets", "thing"),
                ("warehouse A", "place"),
            ],
            held: Some(("FreightCo", "delivered", "warehouse B", "pallets")),
            denied: ("FreightCo", "delivered", "warehouse A", "pallets"),
        },
        Replacement {
            text: "The tenant never gave notice to the landlord.",
            names: &[
                ("tenant", "person"),
                ("landlord", "person"),
                ("notice", "thing"),
            ],
            held: None,
            denied: ("tenant", "gave", "notice", "landlord"),
        },
        Replacement {
            text: "The truck from Reno, not the truck from Fresno, unloaded at dock 3.",
            names: &[
                ("truck from Reno", "thing"),
                ("dock 3", "place"),
                ("pallets", "thing"),
                ("truck from Fresno", "thing"),
            ],
            held: Some(("truck from Reno", "unloaded", "dock 3", "dock 3")),
            denied: ("truck from Fresno", "unloaded", "dock 3", "dock 3"),
        },
    ];
    for case in &cases {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let names: Vec<(&str, &str)> = case
            .names
            .iter()
            .copied()
            .filter(|(name, _)| case.text.contains(name))
            .collect();
        let mut input = FixtureExtraction::new(&schema, case.text, &names);
        let roles = |input: &FixtureExtraction<'_>,
                     (subject, _, object, shared): (&str, &str, &str, &str)| {
            let mut roles = vec![
                subject_role(input.finding(subject)),
                object_role(input.finding(object)),
            ];
            if shared != object {
                roles.push(qualifier("beneficiary", input.finding(shared)));
            }
            roles
        };
        let denied_ordinal = if case.held.is_some() { 2 } else { 1 };
        if let Some(held) = case.held {
            let held_roles = roles(&input, held);
            input.push_stated(
                held.1,
                held_roles,
                Polarity::Positive,
                vec![CandidateLink {
                    kind: LinkKind::InsteadOf,
                    target: CandidateRef::Local(denied_ordinal),
                }],
            );
        }
        let denied_roles = roles(&input, case.denied);
        input.push_stated(case.denied.1, denied_roles, Polarity::Negative, Vec::new());
        input.publish(&db, first, 10);
        let read = db.read_txn().unwrap();
        let name = |id: EntityId| {
            crate::entity::ops::entity_get(&read, &keys(), id)
                .unwrap()
                .and_then(|entity| entity.canonical_name)
                .unwrap_or_default()
        };
        let mut negative: Vec<(String, String)> = relations(&db)
            .into_iter()
            .filter(|edge| edge.polarity == brain_core::nodes::assertion::Polarity::Denied)
            .map(|edge| (name(edge.from_entity), name(edge.to_entity)))
            .collect();
        negative.sort();
        let (subject, _, object, shared) = case.denied;
        let mut want = vec![(subject.to_owned(), object.to_owned())];
        if shared != object {
            want.push((subject.to_owned(), shared.to_owned()));
            want.push((object.to_owned(), shared.to_owned()));
        }
        want.sort();
        assert_eq!(negative, want, "{}", case.text);
    }
}
